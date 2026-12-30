// @ts-check
/**
 * Writes how loud the conversation is to CSS custom properties, `--bar0` to
 * `--bar4`, every frame: the assistant's voice while it plays, the visitor's
 * otherwise. The mark on the page reads them from there, so a loud room never
 * re-renders React.
 */

export const FFT_SIZE = 256;
// Speech lives at the bottom of the spectrum, so the bands do too.
const EDGES = [2, 5, 9, 16, 28, 52];
const ATTACK = 0.6;
const RELEASE = 0.18;

export class LevelMeter {
  /** @param {AnalyserNode} mic @param {AnalyserNode} speaker @param {() => boolean} speaking */
  constructor(mic, speaker, speaking) {
    this._mic = mic;
    this._speaker = speaker;
    this._speaking = speaking;
    this._bins = new Uint8Array(mic.frequencyBinCount);
    this._levels = new Float32Array(EDGES.length - 1);
    this._frame = 0;
  }

  start() {
    const tick = () => {
      this._frame = requestAnimationFrame(tick);
      (this._speaking() ? this._speaker : this._mic).getByteFrequencyData(this._bins);
      this._levels.forEach((previous, band) => {
        let sum = 0;
        for (let i = EDGES[band]; i < EDGES[band + 1]; i++) sum += this._bins[i];
        const level = sum / ((EDGES[band + 1] - EDGES[band]) * 255);
        this._levels[band] = previous + (level - previous) * (level > previous ? ATTACK : RELEASE);
        document.documentElement.style.setProperty(`--bar${band}`, this._levels[band].toFixed(3));
      });
    };
    this._frame = requestAnimationFrame(tick);
  }

  stop() {
    cancelAnimationFrame(this._frame);
    this._levels.forEach((_, band) => document.documentElement.style.removeProperty(`--bar${band}`));
  }
}
