import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { BLOCK_FRAMES, NoiseConvolver, prepareFilter } from '../docs/audio/convolution.mjs';
import { Ocean, SAMPLE_RATE } from '../docs/audio/ocean.mjs';

const directory = new URL('../docs/audio/models/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('index.json', directory), 'utf8'));

test('FIR overlap adds the prior block’s tail at the correct samples', () => {
  const filter = new NoiseConvolver([prepareFilter([0.25, 0.5, 0.25])]);
  const input = new Float32Array(BLOCK_FRAMES);
  input[BLOCK_FRAMES - 1] = 1;
  const [first] = filter.render(input);
  assert.ok(Math.abs(first[BLOCK_FRAMES - 1] - 0.25) < 1e-6);
  input.fill(0);
  const [second] = filter.render(input);
  assert.ok(Math.abs(second[0] - 0.5) < 1e-6);
  assert.ok(Math.abs(second[1] - 0.25) < 1e-6);
  assert.ok(Math.abs(second[2]) < 1e-6);
});

test('each learned model produces evolving stereo audio within the mastering ceiling', () => {
  assert.equal(manifest.sampleRate, SAMPLE_RATE);
  assert.deepEqual(Object.keys(manifest.models), ['Calma.npz', 'Onda Lunga.npz', 'Profondo.npz', 'Tempesta.npz']);
  const summaries = [];
  for (const model of Object.values(manifest.models)) {
    const bytes = readFileSync(new URL(encodeURIComponent(model.file), directory));
    assert.equal(bytes.length, manifest.firTaps * 3 * 4);
    const impulses = Array.from({ length: 3 }, (_, filter) =>
      Float32Array.from({ length: manifest.firTaps }, (_, tap) =>
        bytes.readFloatLE((filter * manifest.firTaps + tap) * 4)));
    for (const intensity of [0, 0.5, 1]) {
      const ocean = new Ocean(model, manifest.bands, impulses, intensity, 42);
      const left = new Float32Array(BLOCK_FRAMES);
      const right = new Float32Array(BLOCK_FRAMES);
      let energy = 0;
      let stereoDifference = 0;
      let previous;
      const blocks = 100;
      for (let block = 0; block < blocks; block++) {
        ocean.render(left, right);
        if (previous) assert.notEqual(left[0], previous[0]);
        for (let index = 0; index < BLOCK_FRAMES; index++) {
          assert.ok(Math.abs(left[index]) <= 0.980001 && Math.abs(right[index]) <= 0.980001);
          energy += left[index] ** 2 + right[index] ** 2;
          stereoDifference += (left[index] - right[index]) ** 2;
        }
        previous = left.slice(0, 1);
      }
      const rms = Math.sqrt(energy / (2 * BLOCK_FRAMES * blocks));
      assert.ok(rms > 0.025 && rms < 0.22, `${model.file} at ${intensity}: RMS ${rms}`);
      assert.ok(stereoDifference > energy * 0.08);
      if (intensity === 0.5) summaries.push(rms);
    }
  }
  assert.equal(new Set(summaries).size, 4);
});

test('the published page loads browser assets and has no synthesis API origin', () => {
  const html = readFileSync(new URL('../docs/index.html', import.meta.url), 'utf8');
  assert.match(html, /new URL\('\.\/audio\/'/);
  assert.match(html, /new AudioWorkletNode/);
  assert.doesNotMatch(html, /railway\.app|\/api\/(models|preview|render)/);
});
