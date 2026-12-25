import { defineConfig } from '@playwright/test';

// Uses the locally installed Google Chrome (no browser download) with fake
// media devices: the default fake camera is a moving test pattern with a beep;
// ai.spec.ts swaps in a real hand photo via --use-file-for-fake-video-capture.
export default defineConfig({
  testDir: '.',
  testMatch: /.*\.spec\.ts/,
  timeout: 120_000,
  expect: { timeout: 30_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: process.env.E2E_BASE_URL ?? 'http://127.0.0.1:5174',
    channel: 'chrome',
    headless: process.env.E2E_HEADED ? false : true,
    viewport: { width: 1366, height: 860 },
    launchOptions: {
      // No autoplay override: real Chrome autoplay rules apply, as for users.
      args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'],
    },
    trace: 'retain-on-failure',
  },
});
