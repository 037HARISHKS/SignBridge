import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import { FEATURE_DIM, FEATURE_SPEC_VERSION, SEQ_LEN, frameFeatures, sequenceFeatures } from './features';
import { SequenceBuffer } from './inference';
import type { RawFrame } from './types';

interface Fixture {
  feature_spec: string;
  frames: { name: string; aspect: number; frame: RawFrame; expected: number[] }[];
  sequences: { name: string; aspect: number; t_start: number; t_end: number; frames: RawFrame[]; expected: number[][] }[];
}

const fixture: Fixture = JSON.parse(readFileSync(new URL('../../../shared/fixtures/feature_fixture.json', import.meta.url), 'utf8'));

describe('browser features match the Python training features', () => {
  test('same spec version', () => {
    expect(fixture.feature_spec).toBe(FEATURE_SPEC_VERSION);
    expect(FEATURE_DIM).toBe(147);
    expect(SEQ_LEN).toBe(30);
  });

  for (const c of fixture.frames) {
    test(`frame: ${c.name}`, () => {
      const got = frameFeatures(c.frame, c.aspect);
      expect(got.length).toBe(c.expected.length);
      c.expected.forEach((v, i) => expect(Math.abs(got[i] - v)).toBeLessThan(1e-9));
    });
  }

  for (const c of fixture.sequences) {
    test(`sequence: ${c.name}`, () => {
      const got = sequenceFeatures(c.frames, c.aspect, c.t_start, c.t_end);
      expect(got.length).toBe(SEQ_LEN * FEATURE_DIM);
      let maxDiff = 0;
      c.expected.forEach((row, i) => row.forEach((v, j) => (maxDiff = Math.max(maxDiff, Math.abs(got[i * FEATURE_DIM + j] - v)))));
      expect(maxDiff).toBeLessThan(1e-6);
    });
  }

  test('live sliding window equals the offline window over the same frames', () => {
    const c = fixture.sequences.find((s) => s.name === 'sliding_window_tail')!;
    const buf = new SequenceBuffer();
    for (const f of c.frames) buf.push(f, c.aspect);
    const live = buf.window();
    let maxDiff = 0;
    c.expected.forEach((row, i) => row.forEach((v, j) => (maxDiff = Math.max(maxDiff, Math.abs(live[i * FEATURE_DIM + j] - v)))));
    expect(maxDiff).toBeLessThan(1e-6);
  });

  test('buffer drops old frames and reports hand ratio', () => {
    const buf = new SequenceBuffer(2000);
    const hand = Array.from({ length: 21 }, (_, i) => [0.4 + i * 0.001, 0.5 + i * 0.002, 0]);
    for (let t = 0; t <= 6000; t += 100) buf.push({ t, lh: null, rh: t >= 5000 ? hand : null, pose: null }, 4 / 3);
    expect(buf.size).toBeLessThanOrEqual(26);
    expect(buf.handRatio()).toBeCloseTo(11 / 21, 5);
    buf.push({ t: 10, lh: null, rh: null, pose: null }, 4 / 3); // clock went backwards -> reset
    expect(buf.size).toBe(1);
  });
});
