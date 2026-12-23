// Collects recognised glosses into a sentence and decides when the sentence ends.

export interface GlossItem {
  gloss: string;
  confidence: number;
  t: number;
}

export interface SentenceConfig {
  /** hands down (idle) for this long after at least one gloss ends the sentence */
  pauseMs: number;
  /** a sentence is closed automatically after this many glosses */
  maxGlosses: number;
  /** the same gloss twice within this window counts once (duplicate suppression) */
  duplicateWindowMs: number;
}

export const DEFAULT_SENTENCE: SentenceConfig = { pauseMs: 1500, maxGlosses: 10, duplicateWindowMs: 2500 };

export class SentenceBuilder {
  private items: GlossItem[] = [];
  private lastActivity = 0;

  constructor(public config: SentenceConfig = DEFAULT_SENTENCE) {}

  get glosses(): string[] {
    return this.items.map((i) => i.gloss);
  }

  get current(): readonly GlossItem[] {
    return this.items;
  }

  /** Returns true if the gloss was added (false when suppressed as a duplicate). */
  add(gloss: string, confidence: number, t: number): boolean {
    this.lastActivity = t;
    const last = this.items[this.items.length - 1];
    if (last && last.gloss === gloss && t - last.t < this.config.duplicateWindowMs) return false;
    this.items.push({ gloss, confidence, t });
    return true;
  }

  /** Call regularly; returns true when the current sentence should be finalised. */
  tick(t: number, handsVisible: boolean): boolean {
    if (handsVisible) {
      this.lastActivity = t;
      return false;
    }
    if (!this.items.length) return false;
    return this.items.length >= this.config.maxGlosses || t - this.lastActivity >= this.config.pauseMs;
  }

  shouldCloseNow(): boolean {
    return this.items.length >= this.config.maxGlosses;
  }

  removeLast(): GlossItem | undefined {
    return this.items.pop();
  }

  removeAt(index: number): void {
    this.items.splice(index, 1);
  }

  finalize(): { glosses: string[]; confidence: number } | null {
    if (!this.items.length) return null;
    const glosses = this.glosses;
    const confidence = this.items.reduce((s, i) => s + i.confidence, 0) / this.items.length;
    this.items = [];
    return { glosses, confidence };
  }

  clear(): void {
    this.items = [];
  }
}

/** Deterministic local fallback used only when the backend translator is unreachable. */
export function fallbackSentence(glosses: string[]): string {
  const words = glosses.filter((g) => !g.startsWith('_')).map((g) => (g === 'I' ? 'I' : g.toLowerCase().replace(/-/g, ' ')));
  if (!words.length) return '';
  const text = words.join(' ');
  const question = glosses.some((g) => ['WHAT', 'WHERE', 'HOW', 'WHO', 'WHY', 'WHEN'].includes(g));
  return text.charAt(0).toUpperCase() + text.slice(1) + (question ? '?' : '.');
}
