// Messages exchanged between peers over the RTCDataChannel (or the Socket.io
// fallback). Everything received is validated: the remote peer is untrusted.

export type CaptionStatus = 'partial' | 'final' | 'corrected' | 'retracted';

export interface CaptionMessage {
  v: 1;
  kind: 'caption';
  id: string;
  status: CaptionStatus;
  text: string;
  glosses: string[];
  confidence?: number;
  source: 'sign' | 'typed';
  sentAt: number;
}

export interface AckMessage {
  v: 1;
  kind: 'ack';
  id: string;
  /** echo of the caption's sentAt so the sender can compute round-trip time on its own clock */
  sentAt: number;
}

export type PeerMessage = CaptionMessage | AckMessage;

const MAX_TEXT = 500;
const MAX_GLOSSES = 30;
const STATUSES: CaptionStatus[] = ['partial', 'final', 'corrected', 'retracted'];

export function newCaptionId(): string {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function makeCaption(partial: Omit<CaptionMessage, 'v' | 'kind' | 'sentAt'> & { sentAt?: number }): CaptionMessage {
  return { v: 1, kind: 'caption', sentAt: Date.now(), ...partial };
}

export function parsePeerMessage(raw: unknown): PeerMessage | null {
  let obj: unknown = raw;
  if (typeof raw === 'string') {
    if (raw.length > 8192) return null;
    try {
      obj = JSON.parse(raw);
    } catch {
      return null;
    }
  }
  if (!obj || typeof obj !== 'object') return null;
  const m = obj as Record<string, unknown>;
  if (m.v !== 1 || typeof m.id !== 'string' || m.id.length > 64 || typeof m.sentAt !== 'number' || !Number.isFinite(m.sentAt)) return null;
  if (m.kind === 'ack') return { v: 1, kind: 'ack', id: m.id, sentAt: m.sentAt };
  if (m.kind !== 'caption') return null;
  if (typeof m.status !== 'string' || !STATUSES.includes(m.status as CaptionStatus)) return null;
  if (typeof m.text !== 'string' || m.text.length > MAX_TEXT) return null;
  if (!Array.isArray(m.glosses) || m.glosses.length > MAX_GLOSSES || !m.glosses.every((g) => typeof g === 'string' && g.length <= 32)) return null;
  const source = m.source === 'typed' ? 'typed' : 'sign';
  const confidence = typeof m.confidence === 'number' && m.confidence >= 0 && m.confidence <= 1 ? m.confidence : undefined;
  return {
    v: 1,
    kind: 'caption',
    id: m.id,
    status: m.status as CaptionStatus,
    text: m.text,
    glosses: m.glosses as string[],
    confidence,
    source,
    sentAt: m.sentAt,
  };
}

/** Caption transcript kept by each peer: updates and corrections replace by id. */
export interface TranscriptEntry extends CaptionMessage {
  direction: 'sent' | 'received';
  receivedAt: number;
}

export function applyCaption(list: TranscriptEntry[], msg: CaptionMessage, direction: 'sent' | 'received', now = Date.now()): TranscriptEntry[] {
  const idx = list.findIndex((e) => e.id === msg.id && e.direction === direction);
  if (msg.status === 'retracted') return idx >= 0 ? list.filter((_, i) => i !== idx) : list;
  const entry: TranscriptEntry = { ...msg, direction, receivedAt: now };
  if (idx >= 0) {
    const next = list.slice();
    next[idx] = entry;
    return next;
  }
  return [...list, entry].slice(-200);
}
