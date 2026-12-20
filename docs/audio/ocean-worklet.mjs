const SOURCE_RATE = 44100;
const BUFFER_COUNT = 5;
const START_COUNT = 3;

class MaresonoPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.cursor = 0;
    this.rate = SOURCE_RATE / sampleRate;
    this.ready = false;
    this.playing = false;
    this.stopped = false;
    this.port.onmessage = ({ data }) => {
      if (data === 'start') {
        this.playing = true;
        return;
      }
      if (data === 'stop') {
        this.stopped = true;
        this.queue.length = 0;
        this.stream?.close();
        return;
      }

      this.stream = data.stream;
      this.stream.onmessage = ({ data: block }) => {
        this.queue.push(block);
        if (!this.ready && this.queue.length >= START_COUNT) {
          this.ready = true;
          this.port.postMessage('ready');
        }
      };
      for (let index = 0; index < BUFFER_COUNT; index++) this.stream.postMessage('pull');
    };
  }

  process(_inputs, outputs) {
    if (this.stopped) return false;
    if (!this.playing) return true;
    const [left, right] = outputs[0];
    for (let frame = 0; frame < left.length; frame++) {
      const block = this.queue[0];
      if (!block) break;

      const index = Math.floor(this.cursor);
      const fraction = this.cursor - index;
      const next = index + 1;
      const nextLeft = next < block.left.length ? block.left[next] : this.queue[1]?.left[0] ?? block.left[index];
      const nextRight = next < block.right.length ? block.right[next] : this.queue[1]?.right[0] ?? block.right[index];
      left[frame] = block.left[index] + (nextLeft - block.left[index]) * fraction;
      right[frame] = block.right[index] + (nextRight - block.right[index]) * fraction;
      this.cursor += this.rate;
      if (this.cursor >= block.left.length) {
        this.queue.shift();
        this.cursor -= block.left.length;
        // A single output sample can span several source samples at low device rates.
        // Wait at the beginning of the next block if the queue ever underruns.
        if (!this.queue.length) this.cursor = 0;
        this.stream.postMessage('pull');
      }
    }
    return true;
  }
}

registerProcessor('maresono-player', MaresonoPlayer);
