import { expect, type APIRequestContext, type Page } from '@playwright/test';

let n = 0;
export function uniqueEmail(prefix: string): string {
  n += 1;
  return `${prefix}-${Date.now()}-${n}@example.com`;
}

/** Register through the real UI and land on the dashboard. */
export async function registerViaUi(page: Page, name: string, email = uniqueEmail(name.toLowerCase())): Promise<string> {
  await page.goto('/register');
  await page.getByLabel('Display name').fill(name);
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Password', { exact: true }).fill('secret123');
  await page.getByRole('button', { name: 'Create account' }).click();
  await expect(page).toHaveURL(/\/dashboard$/);
  return email;
}

/** Register (or log in) through the API and return a bearer token. */
export async function apiToken(request: APIRequestContext, email: string, name = 'E2E'): Promise<string> {
  let res = await request.post('/api/auth/register', { data: { email, password: 'secret123', display_name: name } });
  if (res.status() === 409) res = await request.post('/api/auth/login', { data: { email, password: 'secret123' } });
  expect(res.ok(), await res.text()).toBeTruthy();
  return (await res.json()).access_token as string;
}

export async function remoteVideoIsPlaying(page: Page): Promise<boolean> {
  return page.getByLabel(/^Video from /).evaluate(async (el) => {
    const v = el as HTMLVideoElement;
    const t0 = v.currentTime;
    await new Promise((r) => setTimeout(r, 1200));
    return v.videoWidth > 0 && v.currentTime > t0;
  });
}
