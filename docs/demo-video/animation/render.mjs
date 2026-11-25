#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Renders an animation page that exposes window.renderAt(t), window.DURATION and window.FPS.
//
//   node render.mjs --page section1/index.html --out ../clips/section-1.mp4
//   node render.mjs --page section1/index.html --scale 1 --stills 4,9.5,13 --stills-dir /tmp/stills
//
// --scale 2 (default) renders 3840x2160 from the page's 1920x1080 layout.
// Uses a local playwright-core and a local headless Chromium; nothing is downloaded.
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const require = createRequire(import.meta.url);

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
}

function findPlaywright() {
  const candidates = [process.env.PLAYWRIGHT_CORE, 'playwright-core'];
  const npx = path.join(os.homedir(), '.npm', '_npx');
  if (fs.existsSync(npx)) {
    for (const d of fs.readdirSync(npx)) candidates.push(path.join(npx, d, 'node_modules', 'playwright-core'));
  }
  for (const c of candidates) {
    if (!c) continue;
    try { return require(c); } catch { /* try the next candidate */ }
  }
  throw new Error('playwright-core not found; set PLAYWRIGHT_CORE to its directory');
}

function findChromium() {
  if (process.env.CHROMIUM) return process.env.CHROMIUM;
  const cache = path.join(os.homedir(), 'Library', 'Caches', 'ms-playwright');
  if (!fs.existsSync(cache)) return undefined;
  const dirs = fs.readdirSync(cache).filter((d) => d.startsWith('chromium_headless_shell-')).sort().reverse();
  for (const d of dirs) {
    const p = path.join(cache, d, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell');
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

const pagePath = path.resolve(arg('page'));
const scale = Number(arg('scale', '2'));
const { chromium } = findPlaywright();
const browser = await chromium.launch({ executablePath: findChromium(), headless: true });
const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: scale });
const page = await context.newPage();
page.on('pageerror', (e) => console.error(`page error: ${e.message}`));
await page.goto(pathToFileURL(pagePath).href);
await page.waitForFunction(() => window.READY === true);
const duration = await page.evaluate(() => window.DURATION);
const fps = await page.evaluate(() => window.FPS);

// Optional time warp to fit a scene to recorded narration: --warp "out:scene,out:scene,..."
// maps output seconds to scene seconds piecewise linearly (slope 1 beyond the ends).
const warpPoints = (arg('warp') || '').split(',').filter(Boolean).map((p) => p.split(':').map(Number));
function sceneTime(t) {
  if (warpPoints.length < 2) return t;
  const P = warpPoints;
  if (t <= P[0][0]) return P[0][1] + (t - P[0][0]);
  for (let i = 0; i < P.length - 1; i++) {
    const [a0, b0] = P[i];
    const [a1, b1] = P[i + 1];
    if (t <= a1) return b0 + ((t - a0) / (a1 - a0)) * (b1 - b0);
  }
  const [aN, bN] = P[P.length - 1];
  return bN + (t - aN);
}

async function frameAt(t) {
  await page.evaluate((tt) => window.renderAt(tt), sceneTime(t));
  return page.screenshot({ type: 'png' });
}

const stills = arg('stills');
if (stills) {
  const dir = path.resolve(arg('stills-dir', 'stills'));
  fs.mkdirSync(dir, { recursive: true });
  for (const s of stills.split(',')) {
    const t = Number(s);
    const file = path.join(dir, `t${t.toFixed(2).padStart(5, '0')}.png`);
    fs.writeFileSync(file, await frameAt(t));
    console.log(file);
  }
} else {
  const out = path.resolve(arg('out'));
  // Write to a temporary file and move it into place only when encoding succeeds,
  // so a half-written (unplayable) MP4 never sits at the final path.
  const partial = `${out}.partial`;
  fs.mkdirSync(path.dirname(out), { recursive: true });
  const from = Number(arg('from', '0'));
  // With a warp, --duration sets the output length; otherwise the scene's own duration.
  const to = Number(arg('duration', arg('to', String(duration))));
  const n = Math.round((to - from) * fps);
  const ffmpeg = spawn('ffmpeg', [
    '-y', '-loglevel', 'error',
    '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'png', '-i', '-',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
    '-f', 'mp4', partial,
  ], { stdio: ['pipe', 'inherit', 'inherit'] });
  const finished = new Promise((resolve, reject) => {
    ffmpeg.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg exited with ${code}`))));
  });
  const started = Date.now();
  for (let i = 0; i < n; i++) {
    const buf = await frameAt(from + i / fps);
    if (!ffmpeg.stdin.write(buf)) await new Promise((r) => ffmpeg.stdin.once('drain', r));
    if (i % 60 === 0) console.log(`frame ${i}/${n} after ${((Date.now() - started) / 1000).toFixed(0)}s`);
  }
  ffmpeg.stdin.end();
  await finished;
  fs.renameSync(partial, out);
  console.log(`wrote ${out} (${n} frames in ${((Date.now() - started) / 1000).toFixed(0)}s)`);
}
await browser.close();
