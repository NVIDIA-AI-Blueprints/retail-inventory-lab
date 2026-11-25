#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Renders the burned-in captions and the on-screen disclaimer from edit/plan.json.
//
//   node edit/captions.mjs        (from demo-video/)
//
// Writes transparent 3840x400 PNG bands (the bottom 200 CSS px of the 1920x1080 frame) to
// edit/out/captions/, an ffconcat list that plays them on the video timeline, and an SRT file.
// Captions use NVIDIA Sans when it is installed, falling back to Helvetica Neue.
import { createRequire } from 'node:module';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const OUT = path.join(HERE, 'out', 'captions');
const plan = JSON.parse(fs.readFileSync(path.join(HERE, 'plan.json'), 'utf8'));
const BAND = { width: 1920, height: 200 };     // overlaid at y = 880 CSS px (1760 at 4K)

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
function findFont(prefix) {
  for (const dir of ['/Library/Fonts/Managed', '/Library/Fonts', path.join(os.homedir(), 'Library', 'Fonts')]) {
    if (!fs.existsSync(dir)) continue;
    const f = fs.readdirSync(dir).find((x) => x.startsWith(prefix) && x.endsWith('.ttf'));
    if (f) return path.join(dir, f);
  }
  return null;
}
const fontFace = (family, file, style) => (file
  ? `@font-face { font-family: '${family}'; font-style: ${style}; font-weight: 500;
       src: url(data:font/ttf;base64,${fs.readFileSync(file).toString('base64')}) format('truetype'); }`
  : '');
const regular = findFont('NVIDIASans-Medium_') ?? findFont('NVIDIASans-Medium.');
const italic = findFont('NVIDIASans-MediumItalic');
if (!regular) console.warn('NVIDIA Sans not found; captions fall back to Helvetica Neue');

const html = `<!doctype html><html><head><meta charset="utf-8"><style>
  ${fontFace('Caption', regular, 'normal')}
  ${fontFace('Caption', italic, 'italic')}
  html, body { margin: 0; background: transparent; }
  #band { position: relative; width: ${BAND.width}px; height: ${BAND.height}px; overflow: hidden; }
  /* Caption box: bottom edge at y = 1026 of the 1080 frame, centred. */
  #cap { position: absolute; left: 50%; bottom: 54px; transform: translateX(-50%); max-width: 1500px;
    width: max-content; box-sizing: border-box; padding: 8px 24px 10px; border-radius: 10px;
    background: rgba(0, 0, 0, 0.72); color: #fff; text-align: center; text-wrap: balance;
    font: 500 40px/1.28 Caption, 'Helvetica Neue', sans-serif; letter-spacing: 0.1px; }
  /* Disclaimer: a small line under the caption, bottom edge at y = 1070. */
  #disc { position: absolute; left: 50%; bottom: 10px; transform: translateX(-50%); width: max-content;
    padding: 3px 12px 4px; border-radius: 6px; background: rgba(0, 0, 0, 0.62); color: #cfcfcf;
    font: italic 500 17px/1.3 Caption, 'Helvetica Neue', sans-serif; }
  .hidden { display: none; }
</style></head><body><div id="band"><div id="cap" class="hidden"></div><div id="disc" class="hidden"></div></div></body></html>`;

const { chromium } = findPlaywright();
const browser = await chromium.launch({ executablePath: findChromium(), headless: true });
const page = await browser.newPage({ viewport: BAND, deviceScaleFactor: 2 });
await page.setContent(html);
const fontOk = await page.evaluate(async () => {
  const faces = [...(await document.fonts.load('500 40px Caption')), ...(await document.fonts.load('italic 500 17px Caption'))];
  return faces.length > 0 && document.fonts.check('500 40px Caption') && document.fonts.check('italic 500 17px Caption');
});
if (regular && !fontOk) throw new Error('NVIDIA Sans did not load');

fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(OUT, { recursive: true });
async function shoot(file, { cap = null, disc = null } = {}) {
  const info = await page.evaluate(({ cap, disc }) => {
    const c = document.getElementById('cap');
    const d = document.getElementById('disc');
    c.textContent = cap ?? '';
    c.classList.toggle('hidden', cap == null);
    d.textContent = disc ?? '';
    d.classList.toggle('hidden', disc == null);
    const r = c.getBoundingClientRect();
    return { width: Math.round(r.width), lines: cap == null ? 0 : Math.round((r.height - 18) / 51.2) };
  }, { cap, disc });
  await page.screenshot({ path: path.join(OUT, file), omitBackground: true });
  return info;
}

await shoot('blank.png');
await shoot('disclaimer.png', { disc: plan.disclaimer_text });
const entries = [];
for (const [i, c] of plan.captions.entries()) {
  const file = `cap-${String(i).padStart(3, '0')}.png`;
  const info = await shoot(file, { cap: c.text });
  if (info.lines > 1) console.log(`wraps to ${info.lines} lines: ${c.text}`);
  entries.push({ ...c, file, width: info.width });
}
await browser.close();
console.log(`rendered ${entries.length} captions; widest ${Math.max(...entries.map((e) => e.width))} px of 1500`);

// ffconcat timeline: a blank band between captions, so the stream covers 0..duration.
const lines = ['ffconcat version 1.0'];
let t = 0;
const push = (file, d) => { if (d > 0.0005) lines.push(`file '${file}'`, `duration ${d.toFixed(4)}`); };
for (const e of entries) {
  push('blank.png', e.start - t);
  push(e.file, e.end - e.start);
  t = e.end;
}
push('blank.png', plan.duration - t);
lines.push("file 'blank.png'");      // the concat demuxer ignores the last entry's duration
fs.writeFileSync(path.join(OUT, 'captions.ffconcat'), lines.join('\n') + '\n');

// SRT for players and upload sites.
const stamp = (s) => {
  const ms = Math.round(s * 1000);
  const p = (n, w = 2) => String(n).padStart(w, '0');
  return `${p(Math.floor(ms / 3600000))}:${p(Math.floor(ms / 60000) % 60)}:${p(Math.floor(ms / 1000) % 60)},${p(ms % 1000, 3)}`;
};
const srt = entries.map((e, i) => `${i + 1}\n${stamp(e.start)} --> ${stamp(e.end)}\n${e.text}\n`).join('\n');
fs.mkdirSync(path.join(ROOT, 'final'), { recursive: true });
fs.writeFileSync(path.join(ROOT, 'final', 'demo-video.srt'), srt);
console.log('wrote edit/out/captions/captions.ffconcat and final/demo-video.srt');
