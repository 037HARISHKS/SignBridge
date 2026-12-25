// Two real browser sessions, real WebRTC: no simulated connection anywhere.
import { expect, test } from '@playwright/test';
import { registerViaUi, remoteVideoIsPlaying } from './helpers';

// Headless Chrome on macOS never resolves fake microphone capture and then
// queues every later getUserMedia call behind it, so by default the tests join
// with the lobby's "Use microphone" switch off. E2E_EXPECT_AUDIO=1 (headed run
// or Linux CI) keeps the microphone on and also checks the audio track.
// E2E_DEBUG=1 prints the browsers' [peer]/[signal] console lines.
test.beforeEach(async ({ browser }) => {
  if (!process.env.E2E_DEBUG || (browser as unknown as { __sbDebug?: boolean }).__sbDebug) return;
  (browser as unknown as { __sbDebug?: boolean }).__sbDebug = true;
  const orig = browser.newContext.bind(browser);
  browser.newContext = (async (...args: Parameters<typeof orig>) => {
    const ctx = await orig(...args);
    const tag = Math.random().toString(36).slice(2, 5);
    ctx.on('console', (m) => m.text().startsWith('[peer]') && console.log(`  ${tag} ${m.text()}`));
    return ctx;
  }) as typeof browser.newContext;
});

test.beforeEach(async ({ context }) => {
  if (!process.env.E2E_EXPECT_AUDIO) await context.addInitScript(() => localStorage.setItem('sb-use-mic', '0'));
});

test('two users join one meeting: P2P video (+audio when available), captions both ways, media state, hang-up', async ({ browser }) => {
  const ctxA = await browser.newContext();
  const ctxB = await browser.newContext();
  if (!process.env.E2E_EXPECT_AUDIO) for (const c of [ctxA, ctxB]) await c.addInitScript(() => localStorage.setItem('sb-use-mic', '0'));
  const a = await ctxA.newPage();
  const b = await ctxB.newPage();

  await registerViaUi(a, 'Asha');
  await registerViaUi(b, 'Bala');

  // A creates a meeting and joins it
  await a.getByLabel('Title (optional)').fill('E2E call');
  await a.getByRole('button', { name: 'Create meeting' }).click();
  await expect(a).toHaveURL(/\/call\/[a-z]{3}-[a-z]{4}-[a-z]{3}$/);
  const roomUrl = new URL(a.url()).pathname;
  await a.getByRole('button', { name: 'Join now' }).click({ timeout: 30_000 });
  await expect(a.getByText('Waiting for the other participant…')).toBeVisible();

  // B joins with the shared link
  await b.goto(roomUrl);
  await b.getByRole('button', { name: 'Join now' }).click({ timeout: 30_000 });

  for (const p of [a, b]) {
    await expect(p.getByText('connected', { exact: true })).toBeVisible();
    await expect(p.getByText('captions P2P')).toBeVisible(); // RTCDataChannel open
  }
  await expect(a.getByLabel('Video from Bala')).toBeVisible();
  await expect(b.getByLabel('Video from Asha')).toBeVisible();
  expect(await remoteVideoIsPlaying(a)).toBe(true);
  expect(await remoteVideoIsPlaying(b)).toBe(true);

  // Audio: headless Chrome on macOS never resolves fake *audio* capture, so the app's
  // getUserMedia timeout falls back to video-only there. Set E2E_EXPECT_AUDIO=1 for
  // headed runs or Linux CI, where the fake microphone works.
  if (process.env.E2E_EXPECT_AUDIO) {
    const audioTracks = await a.getByLabel('Video from Bala').evaluate((el) => ((el as HTMLVideoElement).srcObject as MediaStream).getAudioTracks().length);
    expect(audioTracks).toBe(1);
  }

  // typed captions travel both ways and show in the live caption overlay
  await b.getByLabel('Type a caption').fill('Hello from Bala');
  await b.getByLabel('Type a caption').press('Enter');
  await expect(a.getByLabel('Live captions from the other participant')).toContainText('Hello from Bala');
  await a.getByLabel('Type a caption').fill('Hi Bala, I can read you');
  await a.getByLabel('Type a caption').press('Enter');
  await expect(b.getByLabel('Live captions from the other participant')).toContainText('Hi Bala, I can read you');

  // caption delivery is acknowledged -> round-trip time is measured
  await a.getByRole('button', { name: 'stats' }).click();
  const rtt = a.locator('dt', { hasText: 'Caption round trip' }).locator('xpath=following-sibling::dd[1]');
  await expect(rtt).toHaveText(/^\d+ ms$/);
  await expect(a.locator('dt', { hasText: 'Peer connection' }).locator('xpath=following-sibling::dd[1]')).toHaveText('connected');

  // the browser-side recognition pipeline (MediaPipe + worker) runs during the call
  const fps = a.locator('dt', { hasText: 'Recognition FPS' }).locator('xpath=following-sibling::dd[1]');
  await expect(fps).toHaveText(/^[1-9]\d* \/ \d+$/, { timeout: 60_000 });

  // media state is signalled to the other side (camera off; mic too when available)
  await a.getByRole('button', { name: 'Turn camera off (V)' }).click();
  await expect(a.getByRole('button', { name: 'Turn camera on (V)' })).toBeVisible();
  const videoEnabled = await a.getByLabel('Your camera').evaluate((el) => ((el as HTMLVideoElement).srcObject as MediaStream).getVideoTracks().every((t) => t.enabled));
  expect(videoEnabled).toBe(false);
  await expect(b.getByText("Asha's camera is off")).toBeVisible(); // peer sees an explicit placeholder, not a black tile
  await a.getByRole('button', { name: 'Turn camera on (V)' }).click();
  await expect(b.getByText("Asha's camera is off")).toBeHidden();
  expect(await remoteVideoIsPlaying(b)).toBe(true);
  if (process.env.E2E_EXPECT_AUDIO) {
    await a.getByRole('button', { name: 'Mute microphone (M)' }).click();
    await expect(b.getByLabel('muted')).toBeVisible();
  }

  // A hangs up: summary for A, B goes back to waiting
  await a.getByRole('button', { name: 'End call' }).click();
  await expect(a.getByRole('heading', { name: 'Call ended' })).toBeVisible();
  await expect(b.getByText('Waiting for the other participant…')).toBeVisible();

  // the call appears in A's history with its measured stats
  await a.getByRole('button', { name: 'View in history' }).click();
  await expect(a.getByRole('heading', { name: 'Call with Bala' })).toBeVisible();

  await ctxA.close();
  await ctxB.close();
});

test('a third participant is refused (rooms are 1:1)', async ({ browser }) => {
  // Contexts are opened one at a time, as real users do.
  const pages: import('@playwright/test').Page[] = [];
  for (let i = 0; i < 3; i++) {
    const ctx = await browser.newContext();
    if (!process.env.E2E_EXPECT_AUDIO) await ctx.addInitScript(() => localStorage.setItem('sb-use-mic', '0'));
    pages.push(await ctx.newPage());
  }
  await registerViaUi(pages[0], 'Host');
  await pages[0].getByRole('button', { name: 'Create meeting' }).click();
  await expect(pages[0]).toHaveURL(/\/call\//);
  const url = new URL(pages[0].url()).pathname;
  await pages[0].getByRole('button', { name: 'Join now' }).click({ timeout: 30_000 });
  await registerViaUi(pages[1], 'Second');
  await pages[1].goto(url);
  await pages[1].getByRole('button', { name: 'Join now' }).click({ timeout: 30_000 });
  // Capacity is enforced at signaling join, so wait until both are in the room
  // (each sees the other's name); media connectivity is covered by the test above.
  await expect(pages[1].getByText('Host', { exact: true })).toBeVisible();
  await expect(pages[0].getByText('Second', { exact: true })).toBeVisible();
  await registerViaUi(pages[2], 'Third');
  await pages[2].goto(url);
  await pages[2].getByRole('button', { name: 'Join now' }).click({ timeout: 30_000 });
  await expect(pages[2].getByText('This meeting already has two participants.')).toBeVisible();
  await Promise.all(pages.map((p) => p.context().close()));
});
