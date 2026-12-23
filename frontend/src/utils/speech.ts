// Text-to-speech with the browser Web Speech API. Everything degrades to a
// no-op when speech synthesis is unavailable.

export interface SpeechOptions {
  enabled: boolean;
  voiceName: string | null;
  lang: string;
  rate: number;
}

type Synth = Pick<SpeechSynthesis, 'speak' | 'cancel' | 'getVoices'>;
type UtteranceCtor = new (text: string) => SpeechSynthesisUtterance;

export class SpeechManager {
  private spokenIds = new Set<string>();
  private lastText = '';
  private lastAt = -Infinity;

  constructor(
    public options: SpeechOptions,
    private synth: Synth | null = typeof window !== 'undefined' && 'speechSynthesis' in window ? window.speechSynthesis : null,
    private Utterance: UtteranceCtor | null = typeof window !== 'undefined' && 'SpeechSynthesisUtterance' in window ? window.SpeechSynthesisUtterance : null,
    private now: () => number = () => Date.now(),
  ) {}

  get supported(): boolean {
    return Boolean(this.synth && this.Utterance);
  }

  voices(): SpeechSynthesisVoice[] {
    return this.synth?.getVoices() ?? [];
  }

  /**
   * Speak `text` once per caption id. Identical text within 3 s is skipped too
   * (e.g. the same caption arriving over two transports). Returns whether it spoke.
   */
  speak(id: string, text: string): boolean {
    const clean = text.trim();
    if (!this.options.enabled || !this.supported || !clean) return false;
    if (this.spokenIds.has(id)) return false;
    const t = this.now();
    if (clean === this.lastText && t - this.lastAt < 3000) return false;
    this.spokenIds.add(id);
    if (this.spokenIds.size > 500) this.spokenIds = new Set([...this.spokenIds].slice(-250));
    this.lastText = clean;
    this.lastAt = t;
    const u = new this.Utterance!(clean);
    u.lang = this.options.lang;
    u.rate = this.options.rate;
    const voice = this.options.voiceName ? this.voices().find((v) => v.name === this.options.voiceName) : undefined;
    if (voice) u.voice = voice;
    this.synth!.speak(u);
    return true;
  }

  cancel(): void {
    this.synth?.cancel();
  }
}
