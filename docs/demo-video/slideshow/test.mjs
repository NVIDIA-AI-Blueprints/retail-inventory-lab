// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Run after build.py; set PLAYWRIGHT_CORE if playwright-core is not installed locally.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { mkdtemp, copyFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const directory = await mkdtemp(path.join(os.tmpdir(), 'inventory-slideshow-'));
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM, headless: true });
try {
  const source = fileURLToPath(new URL('../../demo-slideshow.html', import.meta.url));
  const target = path.join(directory, 'demo.html');
  await copyFile(source, target);
  const context = await browser.newContext({ offline: true });
  const page = await context.newPage();
  const errors = [], requests = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', request => { if (/^https?:/.test(request.url())) requests.push(request.url()); });
  // Control only the host animation clock. The embedded scenes still load normally.
  await page.addInitScript(() => {
    if (window !== window.top) return;
    let callback, now = 0;
    window.requestAnimationFrame = next => { callback = next; return 1; };
    window.advance = milliseconds => { now += milliseconds; callback(now); };
  });
  await page.goto(pathToFileURL(target).href);
  await page.waitForFunction(() => [...document.querySelectorAll('iframe')]
    .every(frame => frame.contentWindow.READY), null, { polling: 50 });
  const step = async (milliseconds = 60000) => page.evaluate(ms => { window.advance(0); window.advance(ms); }, milliseconds);
  const at = async value => assert.equal(Number(await page.locator('#progress').inputValue()), value);
  const slide = async number => assert.match(await page.locator('#slide-label').innerText(), new RegExp(`^${number} / 4`));

  for (const [number, points] of [[2, [2, 9.5, 12.8, 18, 27]], [3, [7.8, 15, 22, 31, 44]]]) {
    await page.locator('#next').click();
    await step(number === 2 ? 650 : 60000); await slide(number); await at(points[0]);
    await step(); await at(points[0]); // Never cross a point without presenter input.
    for (let index = 1; index < points.length; index++) {
      if (index % 2) await page.keyboard.press('ArrowRight');
      else await page.locator('#next').click();
      await step(number === 2 ? 650 : 60000); await slide(number); await at(points[index]);
      await step(); await at(points[index]);
    }
    await page.keyboard.press('ArrowLeft'); await at(points.at(-2));
    await page.keyboard.press('PageDown'); await step(); await at(points.at(-1));
  }
  await page.locator('#next').click(); await slide(4);
  await page.keyboard.press('ArrowLeft'); await step(); await slide(3); await at(7.8);
  await page.locator('#restart').click(); await step(); await at(7.8);
  await page.locator('#play').click(); await step(); await at(15);
  await page.locator('#chapters button').filter({ hasText: 'Many futures' }).click();
  await at(31); await step(); await at(31);
  await page.locator('#next').click(); await step(); await at(44);
  assert.deepEqual(errors, []); assert.deepEqual(requests, []);
  console.log('Offline point navigation passed on slides 2 and 3.');
} finally {
  await browser.close();
  await rm(directory, { recursive: true, force: true });
}
