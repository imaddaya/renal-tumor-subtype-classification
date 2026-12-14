import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
const out = 'docs/screenshots';
await mkdir(out, { recursive: true });
const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, reducedMotion: 'reduce' });
const page = await context.newPage();
const captures = [];
async function shot(name, description) {
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: `${out}/${name}.png`, fullPage: true, animations: 'disabled' });
  captures.push({ file: `${name}.png`, description });
}
try {
  await page.goto('http://127.0.0.1:5173');
  await page.getByRole('heading', { name: 'RCC WSI Patch Inference Demo' }).waitFor();
  await shot('01-workspace', 'The research frontend before an inference run.');
  const selections = page.locator('select');
  await selections.nth(0).selectOption({ index: 1 });
  await selections.nth(1).selectOption({ index: 1 });
  await page.getByPlaceholder('Optional comment').fill('Research demonstration: patches from one WSI sample.');
  await shot('02-model-selection', 'Model and known-label controls in the actual frontend. No inference is simulated.');

  await writeFile(`${out}/capture-manifest.json`, JSON.stringify({ capturedFrom: process.env.GITHUB_SHA || 'local checkout', data: 'Synthetic demonstration data', screens: captures }, null, 2) + '\n');
} finally { await browser.close(); }
