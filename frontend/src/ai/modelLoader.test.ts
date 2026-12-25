// Regression test: a model trained while the app is open must be picked up
// without reloading the page (the old loader cached "no model" forever).
import { afterEach, describe, expect, test, vi } from 'vitest';
import { loadActiveModel } from './modelLoader';

const META = { version: 'v1', feature_spec: 'fs-1', feature_dim: 147, sequence_length: 30, labels: ['A', 'B'], input_name: 'landmarks', output_name: 'probs' };

function respond(status: number, body: unknown, type = 'application/json'): Response {
  const payload = body instanceof ArrayBuffer ? body : JSON.stringify(body);
  return new Response(payload, { status, headers: { 'content-type': type } });
}

afterEach(() => vi.unstubAllGlobals());

describe('loadActiveModel', () => {
  test('re-checks after "no model" and caches bytes per version', async () => {
    const calls: string[] = [];
    let active: typeof META | null = null;
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      calls.push(url);
      if (url.endsWith('/metadata')) return active ? respond(200, active) : respond(404, { detail: 'No trained model' });
      return respond(200, new Uint8Array([1, 2, 3]).buffer, 'application/octet-stream');
    }));

    expect(await loadActiveModel()).toBeNull(); // nothing trained yet
    active = META; // ...user trains a model while the page stays open
    const first = await loadActiveModel();
    expect(first?.meta.version).toBe('v1');
    expect(new Uint8Array(first!.bytes)).toEqual(new Uint8Array([1, 2, 3]));

    await loadActiveModel(); // same version: metadata checked, bytes not downloaded again
    expect(calls.filter((u) => u.endsWith('model.onnx'))).toHaveLength(1);

    active = { ...META, version: 'v2' }; // a newer model is activated
    expect((await loadActiveModel())?.meta.version).toBe('v2');
    expect(calls.filter((u) => u.endsWith('model.onnx'))).toHaveLength(2);
  });

  test('rejects a model trained for a different feature spec', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => respond(200, { ...META, version: 'old', feature_spec: 'fs-0' })));
    await expect(loadActiveModel()).rejects.toThrow(/Retrain/);
  });
});
