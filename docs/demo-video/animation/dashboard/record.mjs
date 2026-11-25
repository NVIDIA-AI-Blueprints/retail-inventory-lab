#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Records a Dashboard clip frame by frame from the real Arena frontend
// (inventory-arena/inventory_arena/services/api/static) and the scripted backend in timeline.mjs.
//
//   node record.mjs --clip section3 --out ../../clips/section-3b.mp4
//   node record.mjs --clip section5 --scale 0.5 --stills 2,8,14 --stills-dir review
//
// The page is laid out at 1600x900 CSS px; --scale 2 (default) renders 3840x2160.
// Web libraries load from the Dashboard's own CDN links; nothing is vendored.
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { INIT } from './page-init.mjs';
import { startServer } from './server.mjs';
import { BASE, BRANCHES, CLIPS, FOCUS_BRANCH, IDS, substitutionLog, versionAt } from './timeline.mjs';

const require = createRequire(import.meta.url);
const VIEW = { width: 1600, height: 900 };
const FPS = 30;

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
}
function findPlaywright() {
  const candidates = [process.env.PLAYWRIGHT_CORE, 'playwright-core'];
  const npx = path.join(os.homedir(), '.npm', '_npx');
  if (fs.existsSync(npx)) for (const d of fs.readdirSync(npx)) candidates.push(path.join(npx, d, 'node_modules', 'playwright-core'));
  for (const c of candidates) { if (!c) continue; try { return require(c); } catch { /* next */ } }
  throw new Error('playwright-core not found; set PLAYWRIGHT_CORE to its directory');
}
function findChromium() {
  if (process.env.CHROMIUM) return process.env.CHROMIUM;
  const cache = path.join(os.homedir(), 'Library', 'Caches', 'ms-playwright');
  if (!fs.existsSync(cache)) return undefined;
  for (const d of fs.readdirSync(cache).filter((x) => x.startsWith('chromium_headless_shell-')).sort().reverse()) {
    const p = path.join(cache, d, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell');
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const smooth = (u) => { u = clamp(u); return u * u * (3 - 2 * u); };
const easeOut = (u) => 1 - (1 - clamp(u)) ** 3;
const easeIn = (u) => clamp(u) ** 3;


// ------------------------------------------------------------------ setup
const clipName = arg('clip');
const clip = CLIPS[clipName];
if (!clip) throw new Error(`--clip must be one of ${Object.keys(CLIPS).join(', ')}`);
const scale = Number(arg('scale', '2'));
const server = await startServer(clipName);
const { chromium } = findPlaywright();
const browser = await chromium.launch({ executablePath: findChromium(), headless: true });
const context = await browser.newContext({
  viewport: VIEW, deviceScaleFactor: 1.2 * scale, colorScheme: 'dark', reducedMotion: 'reduce',
  locale: 'en-US', timezoneId: 'America/Los_Angeles',
});
await context.addInitScript({ content: INIT });
const page = await context.newPage();
page.on('pageerror', (e) => console.error(`page error: ${e.message}`));

const raf2 = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))));
async function settle() {
  await page.waitForFunction(() => window.__apiPending() === 0, null, { polling: 'raf', timeout: 30000 });
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 40)))));
  await page.waitForFunction(() => window.__apiPending() === 0 && window.__waIdle(), null, { polling: 'raf', timeout: 30000 });
}
const banned = /inventory[\s_-]?lab/i;
async function checkText(t) {
  const hit = await page.evaluate((src) => {
    const re = new RegExp(src, 'i');
    const texts = [document.body.innerText, document.title];
    for (const el of document.querySelectorAll('wa-drawer, wa-dialog')) texts.push(el.label ?? '');
    const found = texts.find((x) => re.test(x));
    return found ? found.match(new RegExp('.{0,40}' + src + '.{0,40}', 'i'))[0] : null;
  }, banned.source);
  if (hit) console.error(`banned text on screen at t=${t.toFixed(2)}: ${hit}`);
}
async function load(route, t) {
  server.setTime(t);
  await page.clock.setFixedTime(new Date(BASE + t * 1000));
  await page.goto(server.url + route);
  await page.waitForFunction(() => document.querySelector('#refresh-status')?.textContent.includes('· Updated')
    && customElements.get('wa-drawer') && customElements.get('wa-button'), null, { timeout: 60000 });
  await settle();
  await checkText(t);
}
async function refresh(t) {
  await page.evaluate(() => document.querySelector('#refresh').click());
  await settle();
  await checkText(t);
}

// --------------------------------------------------------------- targets
const focusNode = BRANCHES[FOCUS_BRANCH].id;
async function resolveTarget(target) {
  if (Array.isArray(target)) return { x: target[0], y: target[1] };
  const [kind, name] = target.split(':');
  return page.evaluate(({ kind, name, ids, focusNode }) => {
    const center = (r) => ({ x: r.left + r.width / 2, y: r.top + r.height / 2 });
    const id = ids[name] ?? name;
    const must = (el) => { if (!el) throw new Error(`cursor target ${kind}:${name} is not on the page`); return el; };
    if (kind === 'card') {
      const r = must(document.querySelector(`[data-experiment-id="${id}"]`)).getBoundingClientRect();
      return { x: r.left + r.width * 0.42, y: r.top + 62 };
    }
    if (kind === 'tab') return center(must(document.querySelector(`a.nav-tab[data-route="${name}"]`)).getBoundingClientRect());
    if (kind === 'close') return center(document.querySelector('#experiment-detail').shadowRoot.querySelector('[part="close-button"]').getBoundingClientRect());
    if (kind === 'node') {
      const cy = document.querySelector('#lineage-graph')._cyreg.cy;
      const p = cy.getElementById(name === 'focus' ? focusNode : id).renderedPosition();
      const box = document.querySelector('#lineage-graph').getBoundingClientRect();
      return { x: box.left + p.x, y: box.top + p.y };
    }
    // Leaderboard table: the experiment name, or its mean total cost or fill rate value.
    if (kind === 'row' || kind === 'cost' || kind === 'fill') {
      const cells = must(document.querySelector(`#leaderboard-view tr[data-experiment-id="${id}"]`)).children;
      const r = cells[{ row: 1, cost: 3, fill: 4 }[kind]].getBoundingClientRect();
      return kind === 'row' ? { x: r.left + 150, y: r.top + r.height * 0.42 } : { x: r.right - 52, y: r.top + r.height * 0.42 };
    }
    // Metrics tab: a row of the ranking beside the chart.
    if (kind === 'rank') {
      const r = must(document.querySelector(`tr[data-metric-evolution-experiment-id="${id}"]`)).getBoundingClientRect();
      return { x: r.left + r.width * 0.45, y: r.top + r.height * 0.4 };
    }
    throw new Error(`unknown target ${kind}`);
  }, { kind, name, ids: IDS, focusNode });
}
const resolved = new Map();
async function cursorAt(t) {
  const K = clip.cursor;
  let i = K.findIndex((k, j) => j === K.length - 1 || (t >= k[0] && t < K[j + 1][0]));
  if (t < K[0][0]) i = 0;
  for (const j of [i, Math.min(i + 1, K.length - 1)]) if (!resolved.has(j)) resolved.set(j, await resolveTarget(K[j][1]));
  const a = resolved.get(i);
  const b = resolved.get(Math.min(i + 1, K.length - 1));
  const span = i + 1 < K.length ? K[i + 1][0] - K[i][0] : 1;
  const u = i + 1 < K.length ? smooth((t - K[i][0]) / span) : 1;
  const pos = { x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u };
  // Click ring: expands and fades for 0.45 s after each click keyframe.
  let ring = 0, ringScale = 0.3;
  for (const k of K) {
    if (k[2] !== 'click') continue;
    const age = t - k[0];
    if (age >= 0 && age < 0.45) { ring = 0.9 * (1 - age / 0.45); ringScale = 0.3 + 0.9 * easeOut(age / 0.45); }
  }
  return { ...pos, ring, ringScale };
}

// ---------------------------------------------------------------- frames
// Optional time warp to fit the clip to recorded narration: --warp "out:clip,out:clip,..."
// maps output seconds to clip seconds piecewise linearly (slope 1 beyond the ends), and
// --duration sets the output length. Stills are given in output seconds when a warp is set.
const warpPoints = (arg('warp') || '').split(',').filter(Boolean).map((p) => p.split(':').map(Number));
function clipTime(t) {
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
const duration = Number(arg('duration', String(clip.duration)));
const hideCursor = process.argv.includes('--hide-cursor');      // for screenshots
const stillTimes = arg('stills') ? arg('stills').split(',').map(Number) : null;
const frameTimes = (stillTimes ?? Array.from({ length: Math.round(duration * FPS) }, (_, f) => f / FPS)).map(clipTime);

let ffmpeg = null, finished = null, partial = null, out = null;
if (!stillTimes) {
  out = path.resolve(arg('out'));
  partial = `${out}.partial`;
  fs.mkdirSync(path.dirname(out), { recursive: true });
  ffmpeg = spawn('ffmpeg', [
    '-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'png', '-i', '-',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-f', 'mp4', partial,
  ], { stdio: ['pipe', 'inherit', 'inherit'] });
  finished = new Promise((resolve, reject) => ffmpeg.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg exited with ${code}`)))));
}
const stillsDir = stillTimes ? path.resolve(arg('stills-dir', 'review')) : null;
if (stillsDir) fs.mkdirSync(stillsDir, { recursive: true });

let route = null;
let version = -1;
let drawerOpenAt = null;
let drawerClosed = false;
const started = Date.now();
for (let f = 0; f < frameTimes.length; f++) {
  const t = frameTimes[f];
  const wantRoute = clip.route(t);
  if (wantRoute !== route) {
    // Stills can jump in time, so rebuild the page whenever the route changes or time goes backwards.
    await load(wantRoute, t);
    route = wantRoute;
    version = versionAt(clipName, t);
    drawerOpenAt = null;
    drawerClosed = false;
    resolved.clear();
  }
  await page.clock.setFixedTime(new Date(BASE + t * 1000));
  server.setTime(t);
  const v = versionAt(clipName, t);
  if (v !== version) { await refresh(t); version = v; }

  // Drawer: open on cue (the Dashboard's own animation finishes between frames), then slide it in ourselves.
  const openT = clip.openDrawer;
  const openRoute = clipName === 'section3' ? '' : 'lineage';
  if (t >= openT && drawerOpenAt == null && route === openRoute && !(clip.closeDrawer && t >= clip.closeDrawer + clip.drawerSlide)) {
    if (clipName === 'section3') {
      await page.evaluate((id) => document.querySelector(`[data-experiment-id="${id}"]`).click(), IDS.cuopt);
    } else {
      await page.evaluate((id) => document.querySelector('#lineage-graph')._cyreg.cy.getElementById(id).emit('tap'), focusNode);
    }
    await settle();
    drawerOpenAt = openT;
  }
  let drawerX = 0, drawerO = 1;
  if (drawerOpenAt != null && !drawerClosed) {
    const u = (t - drawerOpenAt) / clip.drawerSlide;
    drawerX = 100 * (1 - easeOut(u));
    drawerO = clamp(u);
    if (clip.closeDrawer && t >= clip.closeDrawer) {
      const w = (t - clip.closeDrawer) / clip.drawerSlide;
      drawerX = 100 * easeIn(w);
      drawerO = 1 - clamp(w);
      if (w >= 1) {
        await page.evaluate(() => { document.querySelector('#experiment-detail').open = false; });
        await settle();
        drawerClosed = true;
        drawerX = 0; drawerO = 1;
      }
    }
  }

  let cam = null;
  if (clipName === 'section5' && route === 'lineage') {
    const [z0, z1] = clip.lineageZoom;
    cam = { parent: IDS.rl, factor: clip.lineageZoomFactor, u: smooth((t - z0) / (z1 - z0)) };
  }
  let scrollY = 0;
  if (clip.boardScroll && route === '') {
    const [s0, s1, px] = clip.boardScroll;
    scrollY = px * smooth((t - s0) / (s1 - s0));
  }
  // Section 4: fit the lineage above the captions, scroll the leaderboard table up, highlight
  // rows in turn (0.25 s fades), and hover a Metrics ranking row so the Dashboard highlights it.
  const fit = route === 'lineage' && clip.lineageBand ? clip.lineageBand : null;
  let pageY = null;
  if (clip.pageScroll && route === 'leaderboard') {
    const [s0, s1, px] = clip.pageScroll;
    pageY = px * smooth((t - s0) / (s1 - s0));
  }
  const rows = route === 'leaderboard' && clip.highlights
    ? clip.highlights.map(([a, b, key]) => ({ id: IDS[key], a: Math.min(smooth((t - a) / 0.25), 1 - smooth((t - b) / 0.25)) }))
    : null;
  const hover = route === 'metric-evolution' && clip.metricHover && t >= clip.metricHover[0] && t < clip.metricHover[1]
    ? IDS[clip.metricHover[2]] : null;
  // Scroll before resolving cursor targets, so rows resolve where they are drawn in this frame.
  if (pageY != null) await page.evaluate((o) => window.__frame({ ...o, cursor: null }), { t, drawerX, drawerO, pageY });
  const cursor = hideCursor ? null : await cursorAt(t);
  await page.evaluate((o) => window.__frame(o), { t, drawerX, drawerO, cam, cursor, scrollY, fit, pageY, rows, hover });
  await raf2();
  const png = await page.screenshot({ type: 'png' });
  if (stillsDir) {
    const file = path.join(stillsDir, `${clipName}-t${t.toFixed(2).padStart(5, '0')}.png`);
    fs.writeFileSync(file, png);
    console.log(file);
  } else {
    if (!ffmpeg.stdin.write(png)) await new Promise((r) => ffmpeg.stdin.once('drain', r));
    if (f % 60 === 0) console.log(`frame ${f}/${frameTimes.length} after ${((Date.now() - started) / 1000).toFixed(0)}s`);
  }
}
if (ffmpeg) {
  ffmpeg.stdin.end();
  await finished;
  fs.renameSync(partial, out);
  console.log(`wrote ${out} (${frameTimes.length} frames in ${((Date.now() - started) / 1000).toFixed(0)}s)`);
}
console.log('substitutions applied to recorded text:');
for (const [k, n] of substitutionLog) console.log(`  ${k}  (x${n})`);
await browser.close();
server.close();
