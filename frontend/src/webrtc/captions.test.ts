import { describe, expect, test, vi } from 'vitest';
import { SpeechManager } from '../utils/speech';
import { applyCaption, makeCaption, parsePeerMessage, type CaptionMessage, type TranscriptEntry } from './captionProtocol';

describe('caption protocol', () => {
  test('round-trips a caption and an ack', () => {
    const c = makeCaption({ id: 'a1', status: 'final', text: 'Hello.', glosses: ['HELLO'], confidence: 0.9, source: 'sign' });
    expect(parsePeerMessage(JSON.stringify(c))).toEqual(c);
    expect(parsePeerMessage({ v: 1, kind: 'ack', id: 'a1', sentAt: 5 })).toEqual({ v: 1, kind: 'ack', id: 'a1', sentAt: 5 });
  });

  test('rejects malformed or oversized messages from the remote peer', () => {
    const base = makeCaption({ id: 'x', status: 'final', text: 'ok', glosses: [], source: 'sign' });
    expect(parsePeerMessage('not json')).toBeNull();
    expect(parsePeerMessage({ ...base, v: 2 })).toBeNull();
    expect(parsePeerMessage({ ...base, status: 'evil' })).toBeNull();
    expect(parsePeerMessage({ ...base, text: 'x'.repeat(501) })).toBeNull();
    expect(parsePeerMessage({ ...base, glosses: [1, 2] })).toBeNull();
    expect(parsePeerMessage({ ...base, sentAt: Number.NaN })).toBeNull();
    expect(parsePeerMessage('x'.repeat(9000))).toBeNull();
    expect((parsePeerMessage({ ...base, confidence: 7 }) as CaptionMessage | null)?.confidence).toBeUndefined();
  });

  test('transcript: partial -> final -> corrected replace in place; retracted removes', () => {
    let list: TranscriptEntry[] = [];
    const msg = (status: 'partial' | 'final' | 'corrected' | 'retracted', text: string) =>
      makeCaption({ id: 'c1', status, text, glosses: [], source: 'sign' });
    list = applyCaption(list, msg('partial', 'HELLO …'), 'received');
    list = applyCaption(list, msg('final', 'Hello.'), 'received');
    expect(list).toHaveLength(1);
    expect(list[0].text).toBe('Hello.');
    list = applyCaption(list, msg('corrected', 'Hello!'), 'received');
    expect(list[0]).toMatchObject({ text: 'Hello!', status: 'corrected' });
    list = applyCaption(list, makeCaption({ id: 'c1', status: 'final', text: 'mine', glosses: [], source: 'typed' }), 'sent');
    expect(list).toHaveLength(2);
    list = applyCaption(list, msg('retracted', ''), 'received');
    expect(list).toHaveLength(1);
    expect(list[0].direction).toBe('sent');
  });
});

describe('speech synthesis', () => {
  class FakeUtterance {
    lang = '';
    rate = 1;
    voice: unknown = null;
    constructor(public text: string) {}
  }

  function setup(enabled = true) {
    const synth = { speak: vi.fn(), cancel: vi.fn(), getVoices: () => [{ name: 'Veena' } as SpeechSynthesisVoice] };
    let now = 0;
    const m = new SpeechManager({ enabled, voiceName: 'Veena', lang: 'en-IN', rate: 1.2 }, synth, FakeUtterance as never, () => now);
    return { m, synth, advance: (ms: number) => (now += ms) };
  }

  test('speaks once per caption and suppresses duplicates', () => {
    const { m, synth, advance } = setup();
    expect(m.speak('1', 'Hello.')).toBe(true);
    expect(m.speak('1', 'Hello.')).toBe(false); // same id
    expect(m.speak('2', 'Hello.')).toBe(false); // same text within 3 s
    advance(3500);
    expect(m.speak('3', 'Hello.')).toBe(true);
    const u = synth.speak.mock.calls[0][0] as FakeUtterance;
    expect(u).toMatchObject({ text: 'Hello.', lang: 'en-IN', rate: 1.2, voice: { name: 'Veena' } });
  });

  test('disabled or unsupported speech is a safe no-op', () => {
    expect(setup(false).m.speak('1', 'Hi')).toBe(false);
    const unsupported = new SpeechManager({ enabled: true, voiceName: null, lang: 'en-IN', rate: 1 }, null, null);
    expect(unsupported.supported).toBe(false);
    expect(unsupported.speak('1', 'Hi')).toBe(false);
  });
});
