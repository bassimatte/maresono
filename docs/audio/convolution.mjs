// Overlap-add FIR filtering. The transform of a noise block is shared across
// the quiet, bright and wash filters, whose convolution tails remain separate.
export const BLOCK_FRAMES = 2048;
const FFT_SIZE = 2 * BLOCK_FRAMES;

const reverse = new Uint16Array(FFT_SIZE);
const cosines = new Float64Array(FFT_SIZE / 2);
const sines = new Float64Array(FFT_SIZE / 2);
for (let index = 1; index < FFT_SIZE; index++) {
  reverse[index] = (reverse[index >> 1] >> 1) | ((index & 1) * (FFT_SIZE / 2));
}
for (let index = 0; index < cosines.length; index++) {
  const phase = 2 * Math.PI * index / FFT_SIZE;
  cosines[index] = Math.cos(phase);
  sines[index] = Math.sin(phase);
}

function transform(real, imaginary, inverse = false) {
  for (let index = 0; index < FFT_SIZE; index++) {
    const other = reverse[index];
    if (other <= index) continue;
    const value = real[index];
    real[index] = real[other];
    real[other] = value;
    const phase = imaginary[index];
    imaginary[index] = imaginary[other];
    imaginary[other] = phase;
  }

  for (let half = 1; half < FFT_SIZE; half *= 2) {
    const width = 2 * half;
    const stride = FFT_SIZE / width;
    for (let start = 0; start < FFT_SIZE; start += width) {
      for (let offset = 0; offset < half; offset++) {
        const first = start + offset;
        const second = first + half;
        const bin = offset * stride;
        const cos = cosines[bin];
        const sin = inverse ? sines[bin] : -sines[bin];
        const realPart = real[second] * cos - imaginary[second] * sin;
        const imaginaryPart = real[second] * sin + imaginary[second] * cos;
        real[second] = real[first] - realPart;
        imaginary[second] = imaginary[first] - imaginaryPart;
        real[first] += realPart;
        imaginary[first] += imaginaryPart;
      }
    }
  }
}

export function prepareFilter(impulse) {
  const real = new Float64Array(FFT_SIZE);
  const imaginary = new Float64Array(FFT_SIZE);
  real.set(impulse);
  transform(real, imaginary);
  return { real, imaginary };
}

export class NoiseConvolver {
  constructor(filters) {
    this.filters = filters;
    this.real = new Float64Array(FFT_SIZE);
    this.imaginary = new Float64Array(FFT_SIZE);
    this.filteredReal = new Float64Array(FFT_SIZE);
    this.filteredImaginary = new Float64Array(FFT_SIZE);
    this.tails = filters.map(() => new Float32Array(BLOCK_FRAMES));
    this.output = filters.map(() => new Float32Array(BLOCK_FRAMES));
  }

  render(noise) {
    const { real, imaginary, filteredReal, filteredImaginary } = this;
    real.fill(0);
    real.set(noise);
    imaginary.fill(0);
    transform(real, imaginary);

    for (let filterIndex = 0; filterIndex < this.filters.length; filterIndex++) {
      const kernel = this.filters[filterIndex];
      for (let index = 0; index < FFT_SIZE; index++) {
        filteredReal[index] = real[index] * kernel.real[index] - imaginary[index] * kernel.imaginary[index];
        filteredImaginary[index] = real[index] * kernel.imaginary[index] + imaginary[index] * kernel.real[index];
      }
      transform(filteredReal, filteredImaginary, true);

      const tail = this.tails[filterIndex];
      const output = this.output[filterIndex];
      for (let index = 0; index < BLOCK_FRAMES; index++) {
        output[index] = filteredReal[index] / FFT_SIZE + tail[index];
        tail[index] = filteredReal[index + BLOCK_FRAMES] / FFT_SIZE;
      }
    }
    return this.output;
  }
}
