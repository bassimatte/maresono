import { BLOCK_FRAMES } from './convolution.mjs';
import { Ocean, SAMPLE_RATE } from './ocean.mjs';

const LIVE_FRAMES = BLOCK_FRAMES * 8;
const BYTES_PER_FRAME = 4;
const FILE_PREFIX = 'maresono-export-';

async function loadOcean(model, bands, firTaps, intensity) {
  const url = new URL('./models/' + encodeURIComponent(model.file), import.meta.url);
  const response = await fetch(url);
  if (!response.ok) throw new Error('Unable to load the selected sound model.');
  const bytes = await response.arrayBuffer();
  if (bytes.byteLength !== firTaps * 3 * 4 || firTaps > BLOCK_FRAMES) {
    throw new Error('The selected sound model has an invalid filter.');
  }
  const view = new DataView(bytes);
  const impulses = Array.from({ length: 3 }, (_, band) =>
    Float32Array.from({ length: firTaps }, (_, tap) => view.getFloat32(4 * (band * firTaps + tap), true)));
  return new Ocean(model, bands, impulses, intensity);
}

function stream(ocean, port) {
  port.onmessage = ({ data }) => {
    if (data !== 'pull') return;
    try {
      const left = new Float32Array(LIVE_FRAMES);
      const right = new Float32Array(LIVE_FRAMES);
      for (let offset = 0; offset < LIVE_FRAMES; offset += BLOCK_FRAMES) {
        ocean.render(left, right, offset);
      }
      port.postMessage({ left, right }, [left.buffer, right.buffer]);
    } catch (error) {
      self.postMessage({ error: error.message });
      port.close();
    }
  };
}

function wavHeader(frames) {
  const header = new DataView(new ArrayBuffer(44));
  const tag = (offset, value) => {
    for (let index = 0; index < value.length; index++) header.setUint8(offset + index, value.charCodeAt(index));
  };
  tag(0, 'RIFF');
  header.setUint32(4, 36 + frames * BYTES_PER_FRAME, true);
  tag(8, 'WAVE');
  tag(12, 'fmt ');
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 2, true);
  header.setUint32(24, SAMPLE_RATE, true);
  header.setUint32(28, SAMPLE_RATE * BYTES_PER_FRAME, true);
  header.setUint16(32, BYTES_PER_FRAME, true);
  header.setUint16(34, 16, true);
  tag(36, 'data');
  header.setUint32(40, frames * BYTES_PER_FRAME, true);
  return new Uint8Array(header.buffer);
}

async function openWav(frames, temporaryName) {
  const header = wavHeader(frames);
  if (!temporaryName) {
    const parts = [header];
    return {
      write: bytes => parts.push(bytes.slice()),
      finish: () => new Blob(parts, { type: 'audio/wav' }),
      close() {},
    };
  }

  let file;
  let writer;
  const fileSize = header.byteLength + frames * BYTES_PER_FRAME;
  try {
    const root = await navigator.storage.getDirectory();
    // Recover space left by interrupted downloads from earlier sessions.
    const expiry = Date.now() - 24 * 60 * 60 * 1000;
    for await (const name of root.keys()) {
      if (name.startsWith(FILE_PREFIX) && Number(name.split('-')[2]) < expiry) {
        await root.removeEntry(name).catch(() => {});
      }
    }
    file = await root.getFileHandle(temporaryName, { create: true });
    writer = await file.createSyncAccessHandle();
    // Reserve the space before synthesis. Some private storage implementations
    // decline large allocations without throwing an error.
    writer.truncate(fileSize);
    if (writer.getSize() !== fileSize) throw new Error('Unable to allocate browser storage.');
  } catch {
    writer?.close();
    throw new Error('Long exports need more browser storage. Try a regular browser window or choose a shorter duration.');
  }

  let offset = 0;
  function write(bytes) {
    const written = writer.write(bytes, { at: offset });
    if (written !== bytes.byteLength) throw new Error('Browser storage ran out of space during export.');
    offset += written;
  }

  function close() {
    writer?.close();
    writer = null;
  }

  try {
    write(header);
  } catch (error) {
    close();
    throw error;
  }
  return {
    write,
    async finish() {
      close();
      const wav = await file.getFile();
      if (wav.size !== fileSize) throw new Error('The browser could not save the complete WAV.');
      return wav;
    },
    close,
  };
}

async function renderWav(ocean, seconds, temporaryName) {
  const frames = Math.round(seconds * SAMPLE_RATE);
  if (!Number.isSafeInteger(frames) || frames < 1 || frames > SAMPLE_RATE * 7200) {
    throw new Error('The export duration is out of range.');
  }
  const wav = await openWav(frames, temporaryName);
  const left = new Float32Array(BLOCK_FRAMES);
  const right = new Float32Array(BLOCK_FRAMES);
  // Batch disk writes and keep the synthesis working set fixed for long exports.
  const pcm = new DataView(new ArrayBuffer(BLOCK_FRAMES * BYTES_PER_FRAME * 32));
  const bytes = new Uint8Array(pcm.buffer);
  let byteOffset = 0;
  let lastProgress = 0;
  try {
    for (let start = 0; start < frames; start += BLOCK_FRAMES) {
      ocean.render(left, right);
      const count = Math.min(BLOCK_FRAMES, frames - start);
      for (let index = 0; index < count; index++) {
        pcm.setInt16(byteOffset, Math.round(left[index] * 32767), true);
        pcm.setInt16(byteOffset + 2, Math.round(right[index] * 32767), true);
        byteOffset += BYTES_PER_FRAME;
      }
      if (byteOffset === bytes.length || start + count === frames) {
        wav.write(bytes.subarray(0, byteOffset));
        byteOffset = 0;
        if (performance.now() - lastProgress > 250) {
          self.postMessage({ progress: (start + count) / frames });
          lastProgress = performance.now();
        }
      }
    }
    self.postMessage({ wav: await wav.finish() });
  } finally {
    wav.close();
  }
}

self.onmessage = async ({ data }) => {
  try {
    const ocean = await loadOcean(data.model, data.bands, data.firTaps, data.intensity);
    if (data.port) {
      stream(ocean, data.port);
    } else {
      await renderWav(ocean, data.seconds, data.temporaryName);
    }
  } catch (error) {
    self.postMessage({ error: error.name === 'QuotaExceededError'
      ? 'Browser storage ran out of space during export.'
      : error.message });
  }
};
