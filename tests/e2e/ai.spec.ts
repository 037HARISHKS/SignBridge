// Browser AI pipeline on a real hand photo used as the fake webcam.
import { expect, test } from '@playwright/test';
import { apiToken, uniqueEmail } from './helpers';

const HAND = process.env.E2E_HAND_Y4M;
test.skip(!HAND, 'E2E_HAND_Y4M not set (run tests/e2e/run.sh)');
test.use({
  launchOptions: {
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${HAND}`],
  },
});

async function loginPage(context: import('@playwright/test').BrowserContext, token: string) {
  await context.addInitScript((t) => localStorage.setItem('sb-token', t), token);
  return context.newPage();
}

test('MediaPipe extracts real hand landmarks in the browser', async ({ context, request }) => {
  const token = await apiToken(request, uniqueEmail('mp'));
  const page = await loginPage(context, token);
  await page.goto('/studio');
  await expect(page.getByText('hands detected')).toBeVisible({ timeout: 60_000 });
  // the landmark overlay canvas actually has pixels drawn on it
  const drawn = await page.locator('canvas').first().evaluate((c) => {
    const canvas = c as HTMLCanvasElement;
    const ctx = canvas.getContext('2d');
    if (!ctx || !canvas.width) return 0;
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    let n = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i] > 0) n++;
    return n;
  });
  expect(drawn).toBeGreaterThan(100);
});

test('data collection stores a consented landmark sample (no video)', async ({ context, request }) => {
  const token = await apiToken(request, uniqueEmail('collector'));
  const page = await loginPage(context, token);
  await page.goto('/studio');
  await page.getByRole('tab', { name: 'Collect data' }).click();
  await page.getByLabel('Participant ID (pseudonym)').fill('E2E01');
  await page.getByLabel('Sign', { exact: true }).selectOption('HELLO');
  await page.getByLabel('Repetitions').fill('1');
  const record = page.getByRole('button', { name: 'Record 1 sample' });
  await expect(record).toBeDisabled(); // consent not given yet
  await page.getByRole('checkbox').check();
  await expect(record).toBeEnabled({ timeout: 60_000 }); // enabled once landmark detection runs
  await record.click();
  await expect(page.getByText(/HELLO: saved \(\d+ frames, hands \d+%\)/)).toBeVisible({ timeout: 30_000 });

  const res = await request.get('/api/dataset/samples?participant=E2E01', { headers: { Authorization: `Bearer ${token}` } });
  const samples = await res.json();
  expect(samples).toHaveLength(1);
  expect(samples[0].label).toBe('HELLO');
  expect(samples[0].hand_presence_ratio).toBeGreaterThan(0.5);
  const full = await (await request.get(`/api/dataset/samples/${samples[0].id}`, { headers: { Authorization: `Bearer ${token}` } })).json();
  expect(full.consent).toBe(true);
  expect(full.frames[0].rh ?? full.frames[0].lh).toHaveLength(21);
  // Same handedness convention as the Python video extractor, which labels the hand
  // in this (unmirrored) photo as the signer's RIGHT hand.
  const right = full.frames.filter((f: { rh: unknown }) => f.rh).length;
  const left = full.frames.filter((f: { lh: unknown }) => f.lh).length;
  expect(right).toBeGreaterThan(left);
  expect(JSON.stringify(full)).not.toMatch(/data:image|base64/); // landmarks only
});

test('a trained model runs in the browser worker (synthetic test model)', async ({ context, request }) => {
  const version = process.env.E2E_MODEL_VERSION;
  test.skip(!version, 'E2E_MODEL_VERSION not set');
  const admin = await apiToken(request, process.env.E2E_ADMIN_EMAIL ?? 'e2e-admin@example.com', 'Admin');
  const auth = { Authorization: `Bearer ${admin}` };
  const page = await loginPage(context, admin);

  // Regression: open recognition while NO model is active (as when recording data)...
  await page.goto('/studio');
  await expect(page.getByText('No trained model yet')).toBeVisible({ timeout: 60_000 });

  // ...then a model becomes active while the page stays open (e.g. training finished).
  await request.post('/api/models/rescan', { headers: auth });
  const act = await request.post(`/api/models/${version}/activate`, { headers: auth });
  expect(act.ok(), await act.text()).toBeTruthy();

  // The open Studio switches to the new model by itself (periodic check, no reload or restart).
  await expect(page.getByText(/SYNTHETIC test data/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText('No trained model yet')).toBeHidden();

  // In-app navigation only (no reload): the new model must be picked up.
  await page.getByRole('link', { name: 'Model performance' }).click();
  await expect(page.getByText('Synthetic test model')).toBeVisible();
  await page.getByRole('button', { name: 'Run benchmark (200 inferences)' }).click();
  await expect(page.getByText('Mean inference')).toBeVisible({ timeout: 60_000 });
  const mean = await page.getByText('Mean inference').locator('xpath=following-sibling::p[1]').textContent();
  expect(mean).toMatch(/^\d+\.\d{3} ms$/);

  // live recognition with the model: predictions appear for the hand in view
  await page.getByRole('link', { name: 'Recognition Studio' }).click();
  await expect(page.getByText(/SYNTHETIC test data/)).toBeVisible({ timeout: 60_000 });
  await expect(page.getByLabel('Top predictions').locator('li').first()).toBeVisible({ timeout: 60_000 });
});
