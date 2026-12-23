// Thin wrapper over onnxruntime-web. The `ort` module is injected so the same
// code runs in the inference worker (wasm build) and in Node tests.
import type { InferenceSession, Tensor } from 'onnxruntime-web';

export interface OrtLike {
  InferenceSession: { create(model: Uint8Array | ArrayBuffer, options?: InferenceSession.SessionOptions): Promise<InferenceSession> };
  Tensor: new (type: 'float32', data: Float32Array, dims: readonly number[]) => Tensor;
}

export interface LoadedSession {
  session: InferenceSession;
  inputName: string;
  outputName: string;
  loadMs: number;
}

export async function createSession(ort: OrtLike, bytes: ArrayBuffer | Uint8Array, inputName = 'landmarks', outputName = 'probs'): Promise<LoadedSession> {
  const t0 = performance.now();
  const session = await ort.InferenceSession.create(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return { session, inputName, outputName, loadMs: performance.now() - t0 };
}

export async function runProbs(ort: OrtLike, s: LoadedSession, input: Float32Array, seqLen: number, dim: number, batch = 1): Promise<{ probs: Float32Array; ms: number }> {
  const t0 = performance.now();
  const tensor = new ort.Tensor('float32', input, [batch, seqLen, dim]);
  const out = await s.session.run({ [s.inputName]: tensor });
  const data = out[s.outputName].data as Float32Array;
  return { probs: Float32Array.from(data), ms: performance.now() - t0 };
}
