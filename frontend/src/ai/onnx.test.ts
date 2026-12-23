// Runs the exported GRU graph with onnxruntime-web (wasm backend, as in the
// browser worker) and compares with PyTorch outputs saved by
// `python -m ai.scripts.generate_fixtures`.
import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web';
import { describe, expect, test } from 'vitest';
import { createSession, runProbs } from './onnxModel';

const dir = new URL('../../../shared/fixtures/model_fixture/', import.meta.url);

describe('ONNX Runtime Web inference', () => {
  test('matches PyTorch probabilities for the exported GRU', async () => {
    ort.env.wasm.numThreads = 1;
    const io = JSON.parse(readFileSync(new URL('io.json', dir), 'utf8')) as {
      input_shape: [number, number, number];
      input: number[];
      expected_probs: number[][];
      tolerance: number;
    };
    const bytes = readFileSync(new URL('model.onnx', dir));
    const s = await createSession(ort, new Uint8Array(bytes));
    const [batch, seq, dim] = io.input_shape;
    const { probs, ms } = await runProbs(ort, s, Float32Array.from(io.input), seq, dim, batch);
    expect(probs.length).toBe(batch * io.expected_probs[0].length);
    io.expected_probs.flat().forEach((v, i) => expect(Math.abs(probs[i] - v)).toBeLessThan(io.tolerance));
    for (let b = 0; b < batch; b++) {
      const row = probs.slice(b * 5, b * 5 + 5);
      expect(row.reduce((a, x) => a + x, 0)).toBeCloseTo(1, 5);
    }
    expect(ms).toBeGreaterThan(0);
  });
});
