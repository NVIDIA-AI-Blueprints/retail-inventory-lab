#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Draws the slide text as transparent 3840x2160 layers, from the strings in TEXT below.
//
//   node slides/build_text.mjs        (from demo-video/)
//
// To change a title, heading or talking point, edit TEXT and run this script, then rebuild the
// video (ASSETS.md, "Final cut"). Line breaks are explicit: each string is one line.
//
// Writes (the names the scenes and edit/assemble.py read):
//   slides/layers/title-text.png, end-card-text.png    card text in white, over separate title/end backgrounds
//   slides/layers/sectionN-heading.png                 section label and title (N = 2, 3)
//   slides/layers/sectionN-bullet-K.png                talking point K, with its green bullet
//   slides/title-card-4k.png, end-card-4k.png          the cards flattened, for previews
//
// The backgrounds (layers/title-base.png, layers/section2-base.png) are plain images with no
// text. Layout follows the original template: coordinates are in slide points (2880x1620).
// Text is NVIDIA Sans, which must be installed.
import { createRequire } from 'node:module';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const TEXT = {
  title: ['Inventory Simulation and', 'Optimization Blueprint'],
  url: 'github.com/NVIDIA-AI-Blueprints/retail-inventory-lab',
  sections: {
    2: {
      label: '02 / The Simulator',
      title: ['A Safe Place to', 'Experiment'],
      titleSize: 88,
      bullets: [
        ['Multi-echelon, multi-SKU supply', 'chain'],
        ['Many randomly sampled', 'futures'],
        ['Validate policies before', 'production'],
      ],
    },
    3: {
      label: '03 / Agents and Verifiers',
      title: ['Agentic Algorithm', 'Discovery'],
      titleSize: 76,
      bullets: [
        ['Manager agent plans and', 'dispatches'],
        ['Developer agents build policies'],
        ['Deterministic verifier scores', 'each one'],
      ],
    },
  },
};

// Template layout, in slide points.
const LAYOUT = {
  card: { x: 1440, baseline: 762, size: 200, step: 240, weight: 500, color: '#ffffff' },
  url: { x: 1440, baseline: 1114.744, size: 75, weight: 500, color: '#ffffff' },
  label: { x: 72, baseline: 210.7, size: 48, weight: 400, color: '#757575' },
  // Section titles sit on a fixed bottom edge, so a smaller size or fewer lines grows upward.
  heading: { x: 72, bottom: 441.5, descent: 0.2216, step: 1.08, weight: 500, color: '#ffffff' },
  bullets: { dotX: 77, x: 108, baseline: 570.5, size: 40, line: 43.2, gap: 75.2, maxWidth: 650,
    weight: 400, color: '#ffffff', dot: '#76b900' },
};

const require = createRequire(import.meta.url);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const LAYERS = path.join(HERE, 'layers');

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
  for (const dir of ['/usr/share/fonts/truetype/nvidia', '/Library/Fonts/Managed', '/Library/Fonts', path.join(os.homedir(), 'Library', 'Fonts')]) {
    if (!fs.existsSync(dir)) continue;
    const linuxNames = { 'NVIDIASans-Regular': 'NVIDIASans_Rg.ttf',
      'NVIDIASans-Medium_': 'NVIDIASans_Md.ttf', 'NVIDIASans-Bold_': 'NVIDIASans_Bd.ttf' };
    const linux = path.join(dir, linuxNames[prefix] ?? '');
    if (fs.existsSync(linux) && fs.statSync(linux).isFile()) return linux;
    const f = fs.readdirSync(dir).find((x) => x.startsWith(prefix) && x.endsWith('.ttf'));
    if (f) return path.join(dir, f);
  }
  throw new Error(`${prefix} not found; install NVIDIA Sans`);
}
const face = (weight, file) => `@font-face { font-family: 'NV'; font-weight: ${weight};
  src: url(data:font/ttf;base64,${fs.readFileSync(file).toString('base64')}) format('truetype'); }`;
const FONTS = [face(400, findFont('NVIDIASans-Regular')), face(500, findFont('NVIDIASans-Medium_')),
  face(700, findFont('NVIDIASans-Bold_'))].join('\n');

const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const text = (x, y, size, weight, color, s) =>
  `<text x="${x}" y="${y.toFixed(2)}" font-size="${size}" font-weight="${weight}" fill="${color}">${esc(s)}</text>`;

// Each layer is a list of SVG text elements in slide points.
function cardText(withUrl) {
  const { card, url } = LAYOUT;
  const centered = (x, y, size, weight, color, value) =>
    text(x, y, size, weight, color, value).replace('<text ', '<text text-anchor="middle" ');
  const lines = withUrl
    ? [centered(url.x, url.baseline, url.size, url.weight, url.color, TEXT.url)]
    : TEXT.title.map((s, i) => centered(card.x, card.baseline + i * card.step,
      card.size, card.weight, card.color, s));
  return lines;
}
function headingText(sec) {
  const { label, heading } = LAYOUT;
  const { titleSize: size, title } = TEXT.sections[sec];
  const last = heading.bottom - heading.descent * size;
  return [text(label.x, label.baseline, label.size, label.weight, label.color, TEXT.sections[sec].label),
    ...title.map((s, i) => text(heading.x, last - (title.length - 1 - i) * heading.step * size, size, heading.weight, heading.color, s))];
}
function bulletText(sec, k) {
  const b = LAYOUT.bullets;
  let y = b.baseline;
  for (const lines of TEXT.sections[sec].bullets.slice(0, k)) y += (lines.length - 1) * b.line + b.gap;
  const lines = TEXT.sections[sec].bullets[k];
  return [text(b.dotX, y, b.size, b.weight, b.dot, '•'),
    ...lines.map((s, i) => text(b.x, y + i * b.line, b.size, b.weight, b.color, s))];
}

const { chromium } = findPlaywright();
const browser = await chromium.launch({ executablePath: findChromium(), headless: true });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 2 });
// limit: right edge of the template's text column, in slide points; longer lines are reported.
async function shoot(file, elements, background = null, limit = null) {
  const bg = background ? `<img src="data:image/png;base64,${fs.readFileSync(background).toString('base64')}"
    style="position:absolute;inset:0;width:1920px;height:1080px">` : '';
  await page.setContent(`<!doctype html><html><head><meta charset="utf-8"><style>${FONTS}
    html, body { margin: 0; background: transparent; }
    svg { position: absolute; inset: 0; font-family: 'NV'; font-kerning: normal; }</style></head>
    <body>${bg}<svg width="1920" height="1080" viewBox="0 0 2880 1620">${elements.join('')}</svg></body></html>`);
  await page.evaluate(async () => { await document.fonts.ready; for (const w of [400, 500, 700]) await document.fonts.load(`${w} 40px NV`); });
  const long = await page.evaluate((limit) => [...document.querySelectorAll('text')]
    .filter((t) => limit && t.x.baseVal[0].value + t.getComputedTextLength() > limit).map((t) => t.textContent), limit);
  for (const s of long) console.warn(`  line runs past the text column; break it earlier: "${s}"`);
  await page.screenshot({ path: file, omitBackground: !background });
  console.log(path.relative(path.dirname(HERE), file));
}

const COLUMN = LAYOUT.bullets.x + LAYOUT.bullets.maxWidth;
await shoot(path.join(LAYERS, 'title-text.png'), cardText(false));
await shoot(path.join(LAYERS, 'end-card-text.png'), cardText(true));
for (const sec of Object.keys(TEXT.sections)) {
  await shoot(path.join(LAYERS, `section${sec}-heading.png`), headingText(sec), null, COLUMN);
  for (let k = 0; k < TEXT.sections[sec].bullets.length; k++) {
    await shoot(path.join(LAYERS, `section${sec}-bullet-${k + 1}.png`), bulletText(sec, k), null, COLUMN);
  }
}
await shoot(path.join(HERE, 'title-card-4k.png'), cardText(false), path.join(LAYERS, 'title-base.png'));
await shoot(path.join(HERE, 'end-card-4k.png'), cardText(true), path.join(LAYERS, 'end-base.png'));
await browser.close();
