// Fetches the active sign model (metadata + ONNX bytes) from the backend.
// The small metadata request is made every time recognition starts, so a model
// trained or activated while the app is open is picked up without reloading the
// page. "No model" is never cached; the ONNX bytes are cached per version.
import { ApiError, api } from '../services/api';
import { FEATURE_DIM, FEATURE_SPEC_VERSION, SEQ_LEN } from './features';
import type { ModelMetadata } from './types';

export interface LoadedModel {
  meta: ModelMetadata;
  bytes: ArrayBuffer;
  downloadMs: number;
}

let cached: LoadedModel | null = null;
const inflight = new Map<string, Promise<LoadedModel>>();

async function download(meta: ModelMetadata): Promise<LoadedModel> {
  const t0 = performance.now();
  const bytes = await api.get<ArrayBuffer>(`/api/models/${encodeURIComponent(meta.version)}/files/model.onnx`);
  return { meta, bytes, downloadMs: performance.now() - t0 };
}

export async function loadActiveModel(): Promise<LoadedModel | null> {
  let meta: ModelMetadata;
  try {
    meta = await api.get<ModelMetadata>('/api/models/active/metadata');
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      cached = null;
      return null;
    }
    throw err;
  }
  if (meta.feature_spec !== FEATURE_SPEC_VERSION || meta.feature_dim !== FEATURE_DIM || meta.sequence_length !== SEQ_LEN) {
    throw new Error(`Model ${meta.version} was trained for feature spec ${meta.feature_spec} (${meta.feature_dim}x${meta.sequence_length}); ` +
      `this app uses ${FEATURE_SPEC_VERSION} (${FEATURE_DIM}x${SEQ_LEN}). Retrain the model.`);
  }
  if (cached && cached.meta.version === meta.version) return { ...cached, meta };
  let pending = inflight.get(meta.version);
  if (!pending) {
    pending = download(meta).finally(() => inflight.delete(meta.version));
    inflight.set(meta.version, pending);
  }
  cached = await pending;
  return cached;
}
