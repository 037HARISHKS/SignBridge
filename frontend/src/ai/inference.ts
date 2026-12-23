// Time-based sliding window used during live recognition (runs inside the worker).
import { FEATURE_DIM, SEQ_LEN, WINDOW_MS, frameFeatures, resample } from './features';
import type { RawFrame } from './types';

/**
 * Keeps the last `windowMs` of per-frame features. The model window is always
 * [latest - windowMs, latest] resampled to SEQ_LEN frames -- the same time span
 * as a recorded training sample, independent of the (adaptive) camera FPS.
 */
export class SequenceBuffer {
  private times: number[] = [];
  private feats: Float64Array[] = [];
  private present: boolean[] = [];

  constructor(
    readonly windowMs = WINDOW_MS,
    readonly seqLen = SEQ_LEN,
  ) {}

  push(frame: RawFrame, aspect: number): void {
    if (this.times.length && frame.t < this.times[this.times.length - 1]) this.clear(); // clock reset
    this.times.push(frame.t);
    this.feats.push(frameFeatures(frame, aspect));
    this.present.push(Boolean(frame.lh || frame.rh));
    const cutoff = frame.t - this.windowMs - 500; // keep a little history for edge interpolation
    let drop = 0;
    while (drop < this.times.length && this.times[drop] < cutoff) drop++;
    if (drop) {
      this.times.splice(0, drop);
      this.feats.splice(0, drop);
      this.present.splice(0, drop);
    }
  }

  get latest(): number | null {
    return this.times.length ? this.times[this.times.length - 1] : null;
  }

  get size(): number {
    return this.times.length;
  }

  /** Fraction of frames inside the current window with at least one hand detected. */
  handRatio(): number {
    const end = this.latest;
    if (end === null) return 0;
    let n = 0;
    let p = 0;
    for (let i = 0; i < this.times.length; i++) {
      if (this.times[i] >= end - this.windowMs) {
        n++;
        if (this.present[i]) p++;
      }
    }
    return n ? p / n : 0;
  }

  /** Model input for the window ending at the latest frame (row-major [seqLen, FEATURE_DIM]). */
  window(): Float32Array {
    const end = this.latest;
    if (end === null) return new Float32Array(this.seqLen * FEATURE_DIM);
    return resample(this.times, this.feats, end - this.windowMs, end, this.seqLen);
  }

  clear(): void {
    this.times = [];
    this.feats = [];
    this.present = [];
  }
}

export function topK(probs: ArrayLike<number>, labels: string[], k = 5): { label: string; p: number }[] {
  return Array.from(probs, (p, i) => ({ label: labels[i] ?? `#${i}`, p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, k);
}
