// Performance measurement (not a pass/fail test). Runs only when E2E_PERF_OUT is
// set:  E2E_PERF_OUT=/abs/path/perf.json tests/e2e/run.sh perf.spec.ts
// Records what this browser on this machine actually achieved.
import { writeFileSync } from 'node:fs';
import os from 'node:os';
import { expect, test, type Page } from '@playwright/test';
import { apiToken, registerViaUi, uniqueEmail } from './helpers';

const OUT = process.env.E2E_PERF_OUT;
const HAND = process.env.E2E_HAND_Y4M;
test.skip(!OUT || !HAND, 'set E2E_PERF_OUT (and run through run.sh)');
test.use({
  launchOptions: {
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${HAND}`],
  },
});

async function readMetrics(page: Page): Promise<Record<string, string>> {
  return page.evaluate(() => {
    const out: Record<string, string> = {};
    document.querySelectorAll('dl dt').forEach((dt) => {
      const dd = dt.nextElementSibling;
      if (dd) out[dt.textContent ?? ''] = dd.textContent ?? '';
    });
    return out;
  });
}

const num = (s: string | undefined) => (s ? Number.parseFloat(s) : Number.NaN);

test('measure browser recognition performance', async ({ context, request }) => {
  test.setTimeout(240_000);
  const results: Record<string, unknown> = {
    measured_at: new Date().toISOString(),
    machine: { platform: os.platform(), arch: os.arch(), cpus: os.cpus().length, cpu_model: os.cpus()[0]?.model, ram_gb: Math.round(os.totalmem() / 1e9) },
    browser: `${context.browser()?.browserType().name()} ${context.browser()?.version()} (headless, fake camera = hand photo 640x480)`,
    note: 'Synthetic test model used only to exercise inference timing; accuracy is not measured here.',
  };
  const admin = await apiToken(request, 'e2e-admin@example.com', 'Admin');
  const auth = { Authorization: `Bearer ${admin}` };
  await request.post('/api/models/rescan', { headers: auth });
  await request.post(`/api/models/${process.env.E2E_MODEL_VERSION}/activate`, { headers: auth });
  await context.addInitScript((t) => localStorage.setItem('sb-token', t), admin);
  const page = await context.newPage();

  // in-browser model benchmark
  await page.goto('/model');
  await page.getByRole('button', { name: 'Run benchmark (200 inferences)' }).click();
  await expect(page.getByText('Mean inference')).toBeVisible({ timeout: 60_000 });
  const stat = async (label: string) => page.getByText(label, { exact: true }).locator('xpath=following-sibling::p[1]').textContent();
  results.model_benchmark = {
    download_ms: num((await stat('Download')) ?? ''),
    session_load_ms: num((await stat('Session load')) ?? ''),
    mean_ms: num((await stat('Mean inference')) ?? ''),
    p50_ms: num((await stat('p50')) ?? ''),
    p95_ms: num((await stat('p95')) ?? ''),
  };

  for (const fps of [8, 15]) {
    await request.patch('/api/preferences', { headers: auth, data: { target_fps: fps, adaptive_fps: true } });
    await page.goto('/studio');
    await expect(page.getByText('hands detected')).toBeVisible({ timeout: 60_000 });
    const samples: Record<string, string>[] = [];
    for (let i = 0; i < 15; i++) {
      await page.waitForTimeout(1000);
      samples.push(await readMetrics(page));
    }
    const steady = samples.slice(5);
    const avg = (k: string) => steady.reduce((a, s) => a + num(s[k]), 0) / steady.length;
    results[`recognition_target_${fps}fps`] = {
      achieved_fps_avg: avg('Recognition FPS'),
      landmark_ms_avg: avg('Landmarks (MediaPipe)'),
      inference_ms_avg: avg('Model inference'),
      mediapipe_load_ms: num(samples[0]['MediaPipe load']),
      model_load_ms: num(samples[0]['Model load']),
      delegate: samples[0]['Delegate'],
      cpu_pressure: samples[samples.length - 1]['CPU pressure'],
      js_heap: samples[samples.length - 1]['JS heap'],
    };
  }

  // caption round trip in a real two-peer call
  const b = await (await context.browser()!.newContext()).newPage();
  await b.context().addInitScript(() => localStorage.setItem('sb-use-mic', '0'));
  await page.evaluate(() => localStorage.setItem('sb-use-mic', '0'));
  await page.goto('/dashboard');
  await page.getByRole('button', { name: 'Create meeting' }).click();
  await expect(page).toHaveURL(/\/call\//);
  const url = new URL(page.url()).pathname;
  await page.getByRole('button', { name: 'Join now' }).click({ timeout: 30_000 });
  await registerViaUi(b, 'Peer', uniqueEmail('peer'));
  await b.goto(url);
  await b.getByRole('button', { name: 'Join now' }).click({ timeout: 30_000 });
  await expect(page.getByText('captions P2P')).toBeVisible();
  const t0 = Date.now();
  for (let i = 0; i < 10; i++) {
    await page.getByLabel('Type a caption').fill(`latency probe ${i}`);
    await page.getByLabel('Type a caption').press('Enter');
    await expect(b.getByLabel('Live captions from the other participant')).toContainText(`latency probe ${i}`);
  }
  await page.getByRole('button', { name: 'stats' }).click();
  const m = await readMetrics(page);
  results.call = {
    caption_round_trip_ms_ema: num(m['Caption round trip']),
    network_rtt_ms: num(m['Network RTT']),
    route: m['Route'],
    sending_video: m['Sending video'],
    ten_captions_wall_ms: Date.now() - t0,
  };
  writeFileSync(OUT!, JSON.stringify(results, null, 2));
  console.log(JSON.stringify(results, null, 2));
});
