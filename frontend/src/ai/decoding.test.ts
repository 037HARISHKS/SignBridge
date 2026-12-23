import { describe, expect, test } from 'vitest';
import { SentenceBuilder, fallbackSentence } from './glossBuffer';
import { DEFAULT_DECODER, SignDecoder } from './postprocess';

const LABELS = ['HELLO', 'YOU', 'NAME', '_background'];
const p = (...v: number[]) => Float32Array.from(v);

describe('SignDecoder (unknown-sign handling)', () => {
  test('emits a sign only after stable, confident predictions', () => {
    const d = new SignDecoder(LABELS, { ...DEFAULT_DECODER, stabilityFrames: 3 });
    expect(d.update(p(0.9, 0.05, 0.03, 0.02), 1, 0).type).toBe('candidate');
    expect(d.update(p(0.9, 0.05, 0.03, 0.02), 1, 200).type).toBe('candidate');
    const e = d.update(p(0.92, 0.04, 0.02, 0.02), 1, 400);
    expect(e).toMatchObject({ type: 'sign', label: 'HELLO' });
  });

  test('low confidence and ambiguous predictions are reported as unknown, never as a sign', () => {
    const d = new SignDecoder(LABELS, { ...DEFAULT_DECODER, stabilityFrames: 1 });
    expect(d.update(p(0.5, 0.3, 0.1, 0.1), 1, 0)).toMatchObject({ type: 'uncertain', reason: 'low_confidence' });
    expect(d.update(p(0.72, 0.68, 0, 0), 1, 100)).toMatchObject({ type: 'uncertain', reason: 'ambiguous' });
    for (let i = 0; i < 20; i++) expect(d.update(p(0.4, 0.3, 0.2, 0.1), 1, 200 + i * 100).type).not.toBe('sign');
  });

  test('an unstable streak is broken by a different label', () => {
    const d = new SignDecoder(LABELS, { ...DEFAULT_DECODER, stabilityFrames: 3 });
    d.update(p(0.9, 0.05, 0.03, 0.02), 1, 0);
    d.update(p(0.05, 0.9, 0.03, 0.02), 1, 100);
    expect(d.update(p(0.9, 0.05, 0.03, 0.02), 1, 200).type).toBe('candidate');
  });

  test('background class and missing hands produce no sign', () => {
    const d = new SignDecoder(LABELS, { ...DEFAULT_DECODER, stabilityFrames: 1 });
    expect(d.update(p(0.01, 0.01, 0.01, 0.97), 1, 0).type).toBe('background');
    expect(d.update(p(0.99, 0, 0, 0.01), 0.1, 100).type).toBe('idle');
  });

  test('holding a sign does not repeat it; idle re-arms repetition', () => {
    const d = new SignDecoder(LABELS, { ...DEFAULT_DECODER, stabilityFrames: 1, cooldownMs: 2000, rearmIdleMs: 400 });
    const hello = p(0.95, 0.02, 0.02, 0.01);
    expect(d.update(hello, 1, 0).type).toBe('sign');
    expect(d.update(hello, 1, 200).type).toBe('candidate');
    expect(d.update(hello, 1, 1500).type).toBe('candidate');
    d.update(hello, 0, 1600); // hands down
    d.update(hello, 0, 2100);
    expect(d.update(hello, 1, 2200).type).toBe('sign');
  });
});

describe('SentenceBuilder', () => {
  test('suppresses duplicates and finalises after a pause', () => {
    const s = new SentenceBuilder({ pauseMs: 1500, maxGlosses: 10, duplicateWindowMs: 2500 });
    expect(s.add('TOMORROW', 0.9, 0)).toBe(true);
    expect(s.add('TOMORROW', 0.9, 500)).toBe(false);
    s.add('MEETING', 0.8, 1000);
    s.add('TIME', 0.85, 2000);
    s.add('WHAT', 0.95, 3000);
    expect(s.tick(3500, true)).toBe(false);
    expect(s.tick(4000, false)).toBe(false);
    expect(s.tick(5100, false)).toBe(true);
    const out = s.finalize()!;
    expect(out.glosses).toEqual(['TOMORROW', 'MEETING', 'TIME', 'WHAT']);
    expect(out.confidence).toBeCloseTo((0.9 + 0.8 + 0.85 + 0.95) / 4);
    expect(s.finalize()).toBeNull();
  });

  test('user correction removes glosses', () => {
    const s = new SentenceBuilder();
    s.add('I', 0.9, 0);
    s.add('WATER', 0.9, 100);
    s.add('HOME', 0.6, 200);
    s.removeLast();
    s.removeAt(0);
    expect(s.glosses).toEqual(['WATER']);
  });

  test('closes after max glosses', () => {
    const s = new SentenceBuilder({ pauseMs: 99999, maxGlosses: 2, duplicateWindowMs: 0 });
    s.add('A', 1, 0);
    s.add('B', 1, 1);
    expect(s.shouldCloseNow()).toBe(true);
    expect(s.tick(2, false)).toBe(true);
  });

  test('fallback sentence when the translator is offline', () => {
    expect(fallbackSentence(['YOU', 'NAME', 'WHAT'])).toBe('You name what?');
    expect(fallbackSentence(['I', 'WANT', 'WATER'])).toBe('I want water.');
    expect(fallbackSentence(['_background'])).toBe('');
  });
});
