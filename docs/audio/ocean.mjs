import { BLOCK_FRAMES, NoiseConvolver, prepareFilter } from './convolution.mjs';

export const SAMPLE_RATE = 44100;
const CONTROL_FRAMES = 128;
const CONTROL_SECONDS = CONTROL_FRAMES / SAMPLE_RATE;
const TAU = 2 * Math.PI;
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const lerp = (a, b, ratio) => a + (b - a) * ratio;

class Random {
  constructor(seed) {
    this.state = (seed >>> 0) || 1;
  }

  uniform() {
    this.state ^= this.state << 13;
    this.state ^= this.state >>> 17;
    this.state ^= this.state << 5;
    return (this.state >>> 0) / 4294967296;
  }

  between(min, max) {
    return lerp(min, max, this.uniform());
  }

  noise() {
    return 2 * (this.uniform() + this.uniform() + this.uniform() - 1.5);
  }
}

class Bandpass {
  constructor(sections) {
    this.sections = sections;
    this.delay = new Float64Array(sections.length * 2);
  }

  process(sample) {
    for (let index = 0; index < this.sections.length; index++) {
      const [b0, b1, b2, , a1, a2] = this.sections[index];
      const state = 2 * index;
      const output = b0 * sample + this.delay[state];
      this.delay[state] = b1 * sample - a1 * output + this.delay[state + 1];
      this.delay[state + 1] = b2 * sample - a2 * output;
      sample = output;
    }
    return sample;
  }
}

class OceanWaves {
  constructor(model, balance, random, near, offset = 0) {
    const scale = near ? Math.sqrt(model.periodScale) : model.periodScale;
    const variation = clamp(model.std / Math.max(model.mean, 0.05) / 0.5, 0.75, 1.25);
    this.random = random;
    this.near = near;
    this.next = near ? random.between(0.3, 1.5) : random.between(0.2, 1);
    this.periodMin = scale * (near ? balance(3, 2.2, 1.5) : balance(4, 3, 2));
    this.periodMax = scale * (near ? balance(5, 4, 3) : balance(8, 6, 4.5));
    this.floor = near ? balance(0.10, 0.15, 0.20) : balance(0.08, 0.12, 0.18);
    this.riseMin = balance(0.30, 0.25, 0.20);
    this.riseMax = balance(0.42, 0.385, 0.35);
    this.betweenGroups = balance(4, 2.5, 1);
    this.betweenWaves = balance(1, 0.5, 0.15);
    this.height = balance(0.4, 0.7, 0.95) * variation;
    this.ampMin = model.min * balance(0.06, 0.15, 0.22);
    this.ampMax = Math.min(1, model.max * balance(0.72, 1.1, 1.35));
    this.swellFloor = balance(0.16, 0.3, 0.42);
    this.swellDepth = balance(0.42, 0.7, 0.9);
    this.offset = offset;
    this.groupSize = 0;
    this.groupPosition = 0;
    this.phase = 0;
    if (!near) {
      const root = Math.sqrt(scale);
      this.swells = Array.from({ length: Math.round(balance(2, 3, 4)) }, () => ({
        period: root * random.between(balance(10, 8, 6), balance(18, 15, 11)),
        phase: random.between(0, TAU),
        amplitude: random.between(0.22, balance(0.45, 0.6, 0.85)),
      }));
      this.swellWeight = this.swells.reduce((sum, swell) => sum + swell.amplitude, 0);
    }
  }

  schedule() {
    const random = this.random;
    this.start = this.next;
    const period = random.between(this.periodMin, this.periodMax);
    if (this.near) {
      this.duration = period * 0.7;
      this.rise = random.between(0.35, 0.50);
      this.amplitude = random.between(0.3, 0.7);
      this.next += this.duration + random.between(0.2, 0.8);
      return;
    }
    if (this.groupPosition === this.groupSize) {
      this.groupSize = Math.floor(random.between(3, 8));
      this.groupPosition = 0;
    }
    const height = this.height * Math.sqrt(-2 * Math.log(1 - random.uniform()));
    const center = (this.groupPosition - (this.groupSize - 1) / 2) / Math.max(1, this.groupSize / 3);
    this.amplitude = clamp(height, 0.15, 1.4) * (1 + 0.3 * Math.exp(-center * center));
    this.duration = period * (0.8 + 0.4 * this.amplitude / 1.4);
    this.rise = random.between(this.riseMin, this.riseMax);
    this.groupPosition++;
    const pause = this.groupPosition === this.groupSize
      ? this.betweenGroups * random.between(0.7, 1.5)
      : this.betweenWaves * random.between(0.6, 1.4);
    this.next += this.duration + pause;
  }

  sample(time) {
    if (time >= this.next) this.schedule();
    const progress = (time - this.start) / this.duration;
    const rising = progress < this.rise;
    this.phase = progress >= 0 && progress <= 1
      ? (rising ? progress / this.rise : (1 - progress) / (1 - this.rise))
      : 0;
    if (this.near) return Math.max(this.floor, this.phase ** (rising ? 1.2 : 0.9) * (this.amplitude || 0));

    let swell = 0;
    for (const layer of this.swells) {
      swell += layer.amplitude * (0.5 + 0.5 * Math.sin(TAU * (time + this.offset) / layer.period + layer.phase));
    }
    const swellGain = this.swellFloor + this.swellDepth * swell / this.swellWeight;
    const wave = this.phase ** (rising ? 1.5 : 0.7) * (this.amplitude || 0) / 1.82;
    return Math.max(this.floor, this.ampMin + wave * swellGain * (this.ampMax - this.ampMin));
  }
}

class StereoDrift {
  constructor(random, low, high, minTime, maxTime) {
    this.random = random;
    this.low = low;
    this.high = high;
    this.minTime = minTime;
    this.maxTime = maxTime;
    this.end = 0;
    this.to = random.between(low, high);
  }

  sample(time) {
    if (time >= this.end) {
      this.start = this.end;
      this.end += this.random.between(this.minTime, this.maxTime);
      this.from = this.to;
      this.to = this.random.between(this.low, this.high);
    }
    const position = (time - this.start) / (this.end - this.start);
    return lerp(this.from, this.to, 0.5 - 0.5 * Math.cos(Math.PI * position));
  }
}

class WaterTexture {
  constructor(bands, balance, random) {
    this.random = random;
    this.rumble = new Bandpass(bands.rumble);
    this.grain = new Bandpass(bands.grain);
    this.shore = new Bandpass(bands.shore);
    this.undertowRate = TAU / random.between(8, 20);
    this.undertowPhase = random.between(0, TAU);
    this.rumbleGain = balance(0.006, 0.014, 0.025);
    this.bubbleDensity = balance(3, 15, 60);
    this.bubbleGain = balance(0.003, 0.008, 0.016);
    this.rumblePower = 0.002;
    this.laggingPeak = 0;
    this.bubbles = [];
  }

  update(time, envelope) {
    this.undertow = 0.5 + 0.5 * Math.sin(time * this.undertowRate + this.undertowPhase);
    this.laggingPeak += 0.0096 * (envelope * envelope - this.laggingPeak);
    this.rumbleScale = clamp(this.rumbleGain / Math.sqrt(this.rumblePower), 0.05, 20);
    const density = this.bubbleDensity * Math.min(1, envelope / 0.55) ** 2;
    if (this.random.uniform() < density * CONTROL_SECONDS) {
      const radius = 10 ** this.random.between(-3.3, -2);
      const step = TAU * 3.26 / radius / SAMPLE_RATE;
      const damp = Math.exp(-this.random.between(0.08, 0.22) * step);
      this.bubbles.push({
        real: this.bubbleGain * this.random.between(0.3, 1) * (radius / 0.01) ** 0.3,
        imaginary: 0,
        sin: Math.sin(step) * damp,
        cos: Math.cos(step) * damp,
        frames: Math.ceil(-4.6 / Math.log(damp)),
      });
    }
  }

  far(sample, rumbleScale, undertow, laggingPeak) {
    const rumble = this.rumble.process(this.random.noise()) * (0.6 * undertow + 0.4 * laggingPeak);
    this.rumblePower += 0.000025 * (rumble * rumble - this.rumblePower);

    let fizz = 0;
    for (let index = this.bubbles.length - 1; index >= 0; index--) {
      const bubble = this.bubbles[index];
      fizz += bubble.imaginary;
      const previousReal = bubble.real;
      bubble.real = previousReal * bubble.cos - bubble.imaginary * bubble.sin;
      bubble.imaginary = previousReal * bubble.sin + bubble.imaginary * bubble.cos;
      if (--bubble.frames === 0) this.bubbles.splice(index, 1);
    }
    const grain = 1 + 0.1 * Math.tanh(15 * this.grain.process(this.random.noise()));
    return (sample + rumble * rumbleScale + fizz) * grain;
  }
}

export class Ocean {
  constructor(model, bands, impulses, intensity, seed = Math.random() * 2 ** 32) {
    const random = new Random(seed);
    const balance = (low, middle, high) => intensity <= 0.5
      ? lerp(low, middle, intensity * 2)
      : lerp(middle, high, intensity * 2 - 1);
    const filters = impulses.map(prepareFilter);
    const nearImpulse = impulses[1].map((value, index) => 0.6 * value + 0.4 * impulses[2][index]);
    const nearFilter = prepareFilter(nearImpulse);

    this.random = random;
    this.frame = 0;
    this.noise = new Float32Array(BLOCK_FRAMES);
    this.farGain = balance(0.65, 0.70, 0.75);
    this.nearGain = balance(0.30, 0.25, 0.20);
    this.shoreGain = balance(0.06, 0.08, 0.10) * balance(0.18, 0.24, 0.30);
    this.shoreDecay = balance(0.3, 0.5, 0.8) * CONTROL_SECONDS;
    this.bias = [balance(1.45, 1, 0.72), balance(0.55, 1, 1.45), balance(0.5, 1, 1.35)];
    this.targetRms = lerp(0.10, 0.12, intensity);
    this.power = 0.008;
    this.gain = 1;
    this.shoreLevel = 0;
    this.farPan = new StereoDrift(random, 0.15, 0.85, 6, 12);
    this.nearPan = new StereoDrift(random, 0.3, 0.7, 0.8, 2.2);

    this.channels = [0, 3.5].map(offset => ({
      far: new OceanWaves(model, balance, random, false, offset),
      near: new OceanWaves(model, balance, random, true),
      texture: new WaterTexture(bands, balance, random),
      farFilter: new NoiseConvolver(filters),
      nearFilter: new NoiseConvolver([nearFilter]),
      level: 0,
      nearLevel: 0,
      mix: [1, 0, 0],
      undertow: 0,
      laggingPeak: 0,
      rumbleScale: 0,
    }));
  }

  noiseBlock(filter) {
    for (let index = 0; index < BLOCK_FRAMES; index++) this.noise[index] = this.random.noise();
    return filter.render(this.noise);
  }

  updateChannel(channel, time) {
    const previousPhase = channel.far.phase;
    const level = channel.far.sample(time);
    const phase = channel.far.phase;
    const change = Math.tanh(0.8 * (phase - previousPhase) / CONTROL_SECONDS);
    const quiet = Math.max(0.1, 1 - phase) * this.bias[0];
    const bright = (phase * Math.max(0, change) * 0.8 + phase * phase * 0.2) * this.bias[1];
    const wash = phase * Math.max(0, -change) * 0.7 * this.bias[2];
    const sum = quiet + bright + wash;
    channel.texture.update(time, level);
    return {
      level,
      nearLevel: channel.near.sample(time),
      mix: [quiet / sum, bright / sum, wash / sum],
      undertow: channel.texture.undertow,
      laggingPeak: channel.texture.laggingPeak,
      rumbleScale: channel.texture.rumbleScale,
    };
  }

  render(left, right, offset = 0) {
    const channels = this.channels;
    for (const channel of channels) {
      channel.farAudio = this.noiseBlock(channel.farFilter);
      [channel.nearAudio] = this.noiseBlock(channel.nearFilter);
    }

    for (let start = 0; start < BLOCK_FRAMES; start += CONTROL_FRAMES) {
      const time = (this.frame + start + CONTROL_FRAMES) / SAMPLE_RATE;
      const [leftTarget, rightTarget] = channels.map(channel => this.updateChannel(channel, time));
      const farPan = this.farPan.sample(time);
      const nearPan = this.nearPan.sample(time);
      const shore = clamp(Math.max(this.shoreLevel - this.shoreDecay,
        2 * (Math.max(channels[0].far.phase, channels[1].far.phase) - 0.3)), 0, 1);
      const gain = this.gain + 0.0015 * (clamp(this.targetRms / Math.sqrt(this.power), 0.05, 3) - this.gain);
      let energy = 0;

      for (let index = start; index < start + CONTROL_FRAMES; index++) {
        const blend = (index - start + 1) / CONTROL_FRAMES;
        const farLeft = this.sampleFar(channels[0], leftTarget, index, blend);
        const farRight = this.sampleFar(channels[1], rightTarget, index, blend);
        const panning = lerp(this.lastFarPan ?? farPan, farPan, blend);
        const nearPanning = lerp(this.lastNearPan ?? nearPan, nearPan, blend);
        const shoreLevel = this.shoreGain * lerp(this.shoreLevel, shore, blend);
        const leftSample = this.farGain * (farLeft * (1 - panning) + farRight * panning * 0.3) +
          this.nearGain * this.sampleNear(channels[0], leftTarget, index, blend) * (1 - 0.4 * nearPanning) +
          shoreLevel * channels[0].texture.shore.process(this.random.noise());
        const rightSample = this.farGain * (farRight * panning + farLeft * (1 - panning) * 0.3) +
          this.nearGain * this.sampleNear(channels[1], rightTarget, index, blend) * (0.6 + 0.4 * nearPanning) +
          shoreLevel * channels[1].texture.shore.process(this.random.noise());
        energy += leftSample * leftSample + rightSample * rightSample;
        const volume = lerp(this.gain, gain, blend);
        left[offset + index] = limit(leftSample * volume);
        right[offset + index] = limit(rightSample * volume);
      }

      Object.assign(channels[0], leftTarget);
      Object.assign(channels[1], rightTarget);
      this.shoreLevel = shore;
      this.lastFarPan = farPan;
      this.lastNearPan = nearPan;
      this.gain = gain;
      this.power += 0.001 * (energy / (2 * CONTROL_FRAMES) - this.power);
    }
    this.frame += BLOCK_FRAMES;
  }

  sampleFar(channel, target, index, blend) {
    const audio = channel.farAudio[0][index] * lerp(channel.mix[0], target.mix[0], blend) +
      channel.farAudio[1][index] * lerp(channel.mix[1], target.mix[1], blend) +
      channel.farAudio[2][index] * lerp(channel.mix[2], target.mix[2], blend);
    return channel.texture.far(
      audio * lerp(channel.level, target.level, blend),
      lerp(channel.rumbleScale, target.rumbleScale, blend),
      lerp(channel.undertow, target.undertow, blend),
      lerp(channel.laggingPeak, target.laggingPeak, blend),
    );
  }

  sampleNear(channel, target, index, blend) {
    return channel.nearAudio[index] * lerp(channel.nearLevel, target.nearLevel, blend);
  }
}

function limit(sample) {
  const amplitude = Math.abs(sample);
  return amplitude <= 0.82
    ? sample
    : Math.sign(sample) * (0.82 + 0.16 * Math.tanh((amplitude - 0.82) / 0.16));
}
