// Measures model load time and inference latency in THIS browser using the
// same worker + ONNX Runtime Web build as live recognition.
import type { WorkerOut } from '../workers/inference.worker';
import type { ModelMetadata } from './types';

export interface BrowserBenchmark {
  loadMs: number;
  runs: number;
  meanMs: number;
  p50Ms: number;
  p95Ms: number;
}

export function benchmarkInBrowser(bytes: ArrayBuffer, meta: ModelMetadata, runs = 200): Promise<BrowserBenchmark> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('../workers/inference.worker.ts', import.meta.url), { type: 'module' });
    let loadMs = 0;
    const done = (fn: () => void) => {
      worker.terminate();
      fn();
    };
    worker.onmessage = (e: MessageEvent<WorkerOut>) => {
      const m = e.data;
      if (m.type === 'ready') {
        loadMs = m.loadMs;
        worker.postMessage({ type: 'benchmark', runs });
      } else if (m.type === 'benchmark') {
        done(() => resolve({ loadMs, runs: m.runs, meanMs: m.meanMs, p50Ms: m.p50Ms, p95Ms: m.p95Ms }));
      } else if (m.type === 'error') {
        done(() => reject(new Error(m.message)));
      }
    };
    worker.onerror = (e) => done(() => reject(new Error(e.message || 'worker failed')));
    const copy = bytes.slice(0);
    worker.postMessage(
      { type: 'init', model: copy, inputName: meta.input_name, outputName: meta.output_name, seqLen: meta.sequence_length, featureDim: meta.feature_dim, windowMs: meta.window_seconds * 1000 },
      [copy],
    );
  });
}
