// Turns a stream of model probabilities into discrete, confident sign events.
// Unknown / uncertain input is never forced into a known sign.

export interface DecoderConfig {
  /** minimum top-1 probability (from model metadata or user settings) */
  threshold: number;
  /** minimum gap between top-1 and top-2 probability */
  margin: number;
  /** consecutive agreeing predictions needed before a sign is emitted */
  stabilityFrames: number;
  /** below this fraction of frames with hands, the signer is considered idle */
  minHandRatio: number;
  /** label used for "no sign" training samples, if the model has one */
  backgroundLabel: string | null;
  /** the same sign is not emitted again within this time unless hands went idle */
  cooldownMs: number;
  /** idle time that re-arms repetition of the same sign */
  rearmIdleMs: number;
}

export const DEFAULT_DECODER: DecoderConfig = {
  threshold: 0.7,
  margin: 0.15,
  stabilityFrames: 3,
  minHandRatio: 0.35,
  backgroundLabel: '_background',
  cooldownMs: 2000,
  rearmIdleMs: 400,
};

export type DecoderEvent =
  | { type: 'sign'; label: string; confidence: number; t: number }
  | { type: 'candidate'; label: string; confidence: number; streak: number; t: number }
  | { type: 'uncertain'; label: string; confidence: number; reason: 'low_confidence' | 'ambiguous'; t: number }
  | { type: 'background'; t: number }
  | { type: 'idle'; t: number };

export class SignDecoder {
  private candidate: string | null = null;
  private streak = 0;
  private lastEmitted: string | null = null;
  private lastEmittedAt = -Infinity;
  private idleSince: number | null = null;

  constructor(
    private labels: string[],
    public config: DecoderConfig = DEFAULT_DECODER,
  ) {}

  setConfig(partial: Partial<DecoderConfig>): void {
    this.config = { ...this.config, ...partial };
  }

  reset(): void {
    this.candidate = null;
    this.streak = 0;
    this.lastEmitted = null;
    this.lastEmittedAt = -Infinity;
    this.idleSince = null;
  }

  private goIdle(t: number): void {
    this.candidate = null;
    this.streak = 0;
    if (this.idleSince === null) this.idleSince = t;
    if (t - this.idleSince >= this.config.rearmIdleMs) this.lastEmitted = null;
  }

  update(probs: ArrayLike<number>, handRatio: number, t: number): DecoderEvent {
    const c = this.config;
    if (handRatio < c.minHandRatio) {
      this.goIdle(t);
      return { type: 'idle', t };
    }
    let top = 0;
    let second = -1;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[top]) {
        second = top;
        top = i;
      } else if (second < 0 || probs[i] > probs[second]) {
        second = i;
      }
    }
    const label = this.labels[top];
    const conf = probs[top];
    const gap = second >= 0 ? conf - probs[second] : conf;
    if (c.backgroundLabel && label === c.backgroundLabel) {
      this.goIdle(t);
      return { type: 'background', t };
    }
    this.idleSince = null;
    if (conf < c.threshold || gap < c.margin) {
      this.candidate = null;
      this.streak = 0;
      return { type: 'uncertain', label, confidence: conf, reason: conf < c.threshold ? 'low_confidence' : 'ambiguous', t };
    }
    if (label === this.candidate) this.streak++;
    else {
      this.candidate = label;
      this.streak = 1;
    }
    const repeat = label === this.lastEmitted && t - this.lastEmittedAt < c.cooldownMs;
    if (this.streak >= c.stabilityFrames && !repeat) {
      this.lastEmitted = label;
      this.lastEmittedAt = t;
      this.streak = 0;
      return { type: 'sign', label, confidence: conf, t };
    }
    return { type: 'candidate', label, confidence: conf, streak: this.streak, t };
  }
}
