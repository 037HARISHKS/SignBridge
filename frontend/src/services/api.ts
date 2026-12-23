// Small fetch wrapper for the FastAPI backend.
import type { ModelMetadata } from '../ai/types';

const BASE: string = import.meta.env.VITE_API_BASE ?? '';
const TOKEN_KEY = 'sb-token';

let token: string | null = typeof localStorage !== 'undefined' ? localStorage.getItem(TOKEN_KEY) : null;

export function getToken(): string | null {
  return token;
}

export function setToken(t: string | null): void {
  token = t;
  if (t) localStorage.setItem(TOKEN_KEY, t);
  else localStorage.removeItem(TOKEN_KEY);
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

function detailMessage(detail: unknown, fallback: string): string {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d: { msg?: string; loc?: unknown[] }) => {
        const field = Array.isArray(d.loc) ? d.loc.filter((x) => x !== 'body').join('.') : '';
        return field ? `${field}: ${d.msg}` : d.msg;
      })
      .join('; ');
  }
  return fallback;
}

export async function request<T>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set('Authorization', `Bearer ${token}`);
  let body = init.body;
  if (init.json !== undefined) {
    headers.set('Content-Type', 'application/json');
    body = JSON.stringify(init.json);
  }
  let res: Response;
  try {
    res = await fetch(BASE + path, { ...init, headers, body });
  } catch {
    throw new ApiError(0, 'Cannot reach the SignBridge server. Is the backend running?');
  }
  if (res.status === 401 && token) {
    setToken(null);
    window.dispatchEvent(new Event('sb-unauthorized'));
  }
  if (!res.ok) {
    let msg = res.statusText || `HTTP ${res.status}`;
    try {
      msg = detailMessage((await res.json()).detail, msg);
    } catch {
      /* not json */
    }
    throw new ApiError(res.status, msg);
  }
  if (res.status === 204) return undefined as T;
  const type = res.headers.get('content-type') ?? '';
  return (type.includes('application/json') ? res.json() : res.arrayBuffer()) as Promise<T>;
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, json?: unknown) => request<T>(path, { method: 'POST', json: json ?? {} }),
  patch: <T>(path: string, json: unknown) => request<T>(path, { method: 'PATCH', json }),
  del: <T = void>(path: string) => request<T>(path, { method: 'DELETE' }),
};

// ------------------------------------------------------------------ types

export interface User {
  id: number;
  email: string;
  display_name: string;
  created_at: string;
  is_admin: boolean;
}

export interface Preferences {
  theme: 'system' | 'light' | 'dark';
  speech_enabled: boolean;
  speech_voice: string | null;
  speech_lang: string;
  speech_rate: number;
  ai_enabled: boolean;
  target_fps: number;
  adaptive_fps: boolean;
  delegate: 'GPU' | 'CPU';
  use_pose: boolean;
  show_landmarks: boolean;
  confidence_threshold: number | null;
  stability_frames: number;
  sentence_pause_ms: number;
  auto_send_captions: boolean;
  llm_refinement: boolean;
  caption_font_scale: number;
  save_captions: boolean;
}

export const DEFAULT_PREFERENCES: Preferences = {
  theme: 'system',
  speech_enabled: true,
  speech_voice: null,
  speech_lang: 'en-IN',
  speech_rate: 1,
  ai_enabled: true,
  target_fps: 8,
  adaptive_fps: true,
  delegate: 'GPU',
  use_pose: true,
  show_landmarks: true,
  confidence_threshold: null,
  stability_frames: 3,
  sentence_pause_ms: 1500,
  auto_send_captions: true,
  llm_refinement: false,
  caption_font_scale: 1,
  save_captions: false,
};

export interface Room {
  id: string;
  title: string | null;
  created_at: string;
  expires_at: string;
  is_active: boolean;
  created_by: number;
  host_name: string | null;
}

export interface RoomJoin {
  room: Room;
  room_token: string;
  role: 'host' | 'guest';
  signaling_url: string;
  ice_servers: RTCIceServer[];
}

export interface CallStats {
  duration_seconds?: number;
  captions_sent?: number;
  captions_received?: number;
  signs_recognized?: number;
  avg_recognition_fps?: number;
  avg_inference_ms?: number;
  avg_landmark_ms?: number;
  avg_caption_rtt_ms?: number;
  model_version?: string;
  connection?: string;
}

export interface CallSummary {
  id: number;
  room_id: string;
  role: string;
  peer_name: string | null;
  started_at: string;
  ended_at: string | null;
  stats: CallStats;
  caption_count: number;
}

export interface CaptionRecord {
  id: number;
  direction: 'sent' | 'received';
  source: 'sign' | 'typed';
  text: string;
  glosses: string[];
  confidence: number | null;
  created_at: string;
}

export interface TranslateResult {
  text: string;
  glosses: string[];
  tokens: string[];
  rule: string;
  source: 'rules' | 'llm';
  llm_attempted: boolean;
  llm_rejected_reason: string | null;
  unknown_glosses: string[];
}

export interface VocabSign {
  gloss: string;
  english: string;
  pos: string;
  category: string;
  description?: string;
  samples: number;
  participants: number;
  in_active_model: boolean;
}

export interface SampleSummary {
  id: string;
  label: string;
  participant_id: string;
  created_at: string | null;
  num_frames: number;
  duration_ms: number | null;
  hand_presence_ratio: number;
  quality: 'ok' | 'bad' | 'unreviewed';
  notes: string | null;
  recorded_by: number | null;
}

export interface DatasetStats {
  total: number;
  usable: number;
  bad: number;
  per_label: Record<string, number>;
  per_participant: Record<string, number>;
  matrix: Record<string, Record<string, number>>;
}

export interface ModelSummary {
  version: string;
  created_at: string | null;
  num_classes: number;
  labels: string[];
  metrics: Record<string, number>;
  synthetic: boolean;
  is_active: boolean;
}

export interface Health {
  status: string;
  version: string;
  database: string;
  active_model: string | null;
  llm_configured: boolean;
}

export type { ModelMetadata };
