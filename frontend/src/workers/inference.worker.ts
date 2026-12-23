// Sign recognition worker: feature extraction, the sliding window and ONNX
// inference run here so the UI thread only does camera + MediaPipe.
import * as ort from 'onnxruntime-web/wasm';
import { FEATURE_DIM, SEQ_LEN, WINDOW_MS } from '../ai/features';
import { SequenceBuffer } from '../ai/inference';
import { createSession, runProbs, type LoadedSession } from '../ai/onnxModel';
import type { RawFrame } from '../ai/types';

ort.env.wasm.numThreads = 1; // CPU friendly; also avoids needing cross-origin isolation
// Only the .wasm binary is served from /public; the JS glue stays bundled
// (Vite cannot import modules from /public in dev).
ort.env.wasm.wasmPaths = { wasm: '/vendor/ort/ort-wasm-simd-threaded.wasm' };

export type WorkerIn =
  | { type: 'init'; model: ArrayBuffer | null; inputName?: string; outputName?: string; seqLen?: number; featureDim?: number; windowMs?: number }
  | { type: 'frame'; frame: RawFrame; aspect: number }
  | { type: 'config'; inferEveryMs?: number; minHandRatio?: number }
  | { type: 'benchmark'; runs: number }
  | { type: 'reset' };

export type WorkerOut =
  | { type: 'ready'; hasModel: boolean; loadMs: number }
  | { type: 'prediction'; t: number; probs: Float32Array | null; inferMs: number; handRatio: number }
  | { type: 'benchmark'; runs: number; meanMs: number; p50Ms: number; p95Ms: number }
  | { type: 'error'; message: string };

const ctx = self as unknown as { postMessage(m: WorkerOut, transfer?: Transferable[]): void; onmessage: ((e: MessageEvent<WorkerIn>) => void) | null };

let session: LoadedSession | null = null;
let seqLen = SEQ_LEN;
let dim = FEATURE_DIM;
let buffer = new SequenceBuffer(WINDOW_MS, SEQ_LEN);
let inferEveryMs = 200;
let minHandRatio = 0.35;
let lastInfer = -Infinity;
let busy = false;

async function handle(msg: WorkerIn): Promise<void> {
  switch (msg.type) {
    case 'init': {
      seqLen = msg.seqLen ?? SEQ_LEN;
      dim = msg.featureDim ?? FEATURE_DIM;
      buffer = new SequenceBuffer(msg.windowMs ?? WINDOW_MS, seqLen);
      session = msg.model ? await createSession(ort, msg.model, msg.inputName, msg.outputName) : null;
      if (session) await runProbs(ort, session, new Float32Array(seqLen * dim), seqLen, dim); // warm-up
      ctx.postMessage({ type: 'ready', hasModel: Boolean(session), loadMs: session?.loadMs ?? 0 });
      return;
    }
    case 'config':
      if (msg.inferEveryMs) inferEveryMs = msg.inferEveryMs;
      if (msg.minHandRatio !== undefined) minHandRatio = msg.minHandRatio;
      return;
    case 'reset':
      buffer.clear();
      lastInfer = -Infinity;
      return;
    case 'frame': {
      buffer.push(msg.frame, msg.aspect);
      const t = msg.frame.t;
      if (busy || t - lastInfer < inferEveryMs) return;
      lastInfer = t;
      const handRatio = buffer.handRatio();
      if (!session || handRatio < minHandRatio) {
        ctx.postMessage({ type: 'prediction', t, probs: null, inferMs: 0, handRatio });
        return;
      }
      busy = true;
      try {
        const { probs, ms } = await runProbs(ort, session, buffer.window(), seqLen, dim);
        ctx.postMessage({ type: 'prediction', t, probs, inferMs: ms, handRatio }, [probs.buffer]);
      } finally {
        busy = false;
      }
      return;
    }
    case 'benchmark': {
      if (!session) throw new Error('no model loaded');
      const x = new Float32Array(seqLen * dim).map(() => Math.random() * 2 - 1);
      const times: number[] = [];
      for (let i = 0; i < msg.runs; i++) times.push((await runProbs(ort, session, x, seqLen, dim)).ms);
      times.sort((a, b) => a - b);
      const q = (f: number) => times[Math.min(times.length - 1, Math.floor(f * times.length))];
      ctx.postMessage({ type: 'benchmark', runs: msg.runs, meanMs: times.reduce((a, b) => a + b, 0) / times.length, p50Ms: q(0.5), p95Ms: q(0.95) });
      return;
    }
  }
}

ctx.onmessage = (e) => {
  handle(e.data).catch((err: unknown) => ctx.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) }));
};
