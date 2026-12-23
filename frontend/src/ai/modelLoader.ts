// Fetches the active sign model (metadata + ONNX bytes) from the backend, once per session.
import { ApiError, api } from '../services/api';
import { FEATURE_DIM, FEATURE_SPEC_VERSION, SEQ_LEN } from './features';
import type { ModelMetadata } from './types';

export interface LoadedModel {
  meta: ModelMetadata;
  bytes: ArrayBuffer;
  downloadMs: number;
}

let cache: Promise<LoadedModel | null> | null = null;

async function load(): Promise<LoadedModel | null> {
  let meta: ModelMetadata;
  try {
    meta = await api.get<ModelMetadata>('/api/models/active/metadata');
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
  if (meta.feature_spec !== FEATURE_SPEC_VERSION || meta.feature_dim !== FEATURE_DIM || meta.sequence_length !== SEQ_LEN) {
    throw new Error(`Model ${meta.version} was trained for feature spec ${meta.feature_spec} (${meta.feature_dim}x${meta.sequence_length}); ` +
      `this app uses ${FEATURE_SPEC_VERSION} (${FEATURE_DIM}x${SEQ_LEN}). Retrain the model.`);
  }
  const t0 = performance.now();
  const bytes = await api.get<ArrayBuffer>(`/api/models/${encodeURIComponent(meta.version)}/files/model.onnx`);
  return { meta, bytes, downloadMs: performance.now() - t0 };
}

export function loadActiveModel(force = false): Promise<LoadedModel | null> {
  if (!cache || force) {
    cache = load().catch((err) => {
      cache = null;
      throw err;
    });
  }
  return cache;
}
