// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use strict';
// Section 1 animation: a multi-echelon supply chain under uncertainty.
// Every frame is a pure function of time: window.renderAt(t) draws second t.
// Open index.html?play to watch in real time, or index.html?t=9.5 for a still.
(() => {
  const FPS = 30;

  // Timeline in seconds. Retime these to match the recorded voice-over.
  const BEATS = {
    duration: 30.0,
    // "Every day, a supply chain has to decide how much to order, and where to send it."
    build: [0.0, 1.8],
    // "Order too little, and shelves go empty."
    stockoutFocus: [7.2, 10.9],
    drainStart: 6.0,
    stockoutAt: 9.0,
    restockOrderAt: 11.0,
    // "Order too much, and cash sits in a warehouse."
    overstockFocus: [10.9, 14.6],
    overstockOrders: [8.4, 9.0, 9.6],
    overstockArrivals: [11.3, 12.1, 12.9],
    // "Demand and lead times are uncertain, and standard reordering rules break down when conditions shift."
    chaos: [14.6, 22.0],
    // "Supply chains need policies that stay robust when the future doesn't match the forecast."
    forecast: [22.0, 30.0],
  };

  const C = {
    green: '#76B900',
    amber: '#F9C300',
    red: '#FF4B3E',
    white: '#FFFFFF',
    edge: 'rgba(255,255,255,0.20)',
    edgeAlt: 'rgba(255,255,255,0.11)',
    header: '#8C8C8C',
    track: 'rgba(255,255,255,0.13)',
    panel: '#0A0A0A',
    panelLine: 'rgba(255,255,255,0.16)',
  };

  const SEED = 20261124;
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, u) => a + (b - a) * u;
  const smooth = (u) => { u = clamp(u); return u * u * u * (u * (u * 6 - 15) + 10); };
  const ramp = (t, a, b) => smooth((t - a) / (b - a));
  const focusWindow = (t, [a, b], fade) => Math.min(ramp(t, a, a + fade), 1 - ramp(t, b, b + fade));
  const easeTravel = (u) => 0.5 - 0.5 * Math.cos(Math.PI * clamp(u));

  // ---------------------------------------------------------------- layout
  // Same structure as the benchmark scenario (primary and alternate suppliers,
  // regional DCs, stores with a cross-region backup DC), scaled up.
  const SUPPLIERS = [
    { x: 230, y: 220, primary: true },
    { x: 230, y: 380, primary: false },
    { x: 230, y: 540, primary: true },
    { x: 230, y: 700, primary: false },
  ];
  const DCS = [{ x: 800, y: 245 }, { x: 800, y: 460 }, { x: 800, y: 675 }];
  const STORE_X = 1390;
  const ALT_DC = [1, 1, 1, 1, 1, 0, 0, 2, 2, 2, 1, 1, 1, 1, 1];
  const STORES = ALT_DC.map((alt, k) => ({ x: STORE_X, y: 130 + k * 47, dc: Math.floor(k / 5), alt }));
  const FOCUS_STORE = 3;
  const FOCUS_DC = 1;
  const DOT_X = 1532;

  const EDGES = {};
  function addEdge(key, x0, y0, x3, y3, alt) {
    const dx = x3 - x0;
    EDGES[key] = { x0, y0, x1: x0 + dx * 0.45, y1: y0, x2: x3 - dx * 0.45, y2: y3, x3, y3, alt };
  }
  SUPPLIERS.forEach((s, i) => DCS.forEach((d, j) => addEdge(`s${i}-d${j}`, s.x + 36, s.y, d.x - 40, d.y, !s.primary)));
  STORES.forEach((st, k) => {
    addEdge(`d${st.dc}-r${k}`, DCS[st.dc].x + 40, DCS[st.dc].y, st.x - 22, st.y, false);
    addEdge(`d${st.alt}-r${k}`, DCS[st.alt].x + 40, DCS[st.alt].y, st.x - 22, st.y, true);
  });
  function bez(e, p) {
    const q = 1 - p;
    return [
      q * q * q * e.x0 + 3 * q * q * p * e.x1 + 3 * q * p * p * e.x2 + p * p * p * e.x3,
      q * q * q * e.y0 + 3 * q * q * p * e.y1 + 3 * q * p * p * e.y2 + p * p * p * e.y3,
    ];
  }

  // Lead-time distributions from the benchmark scenario, in days, mapped to seconds.
  const LANES = {
    supP: { pmf: [[5, 0.10], [7, 0.60], [10, 0.25], [14, 0.05]], mode: 7, sec: 0.5 },
    supA: { pmf: [[3, 0.20], [5, 0.65], [8, 0.15]], mode: 5, sec: 0.5 },
    local: { pmf: [[1, 0.15], [2, 0.70], [4, 0.15]], mode: 2, sec: 0.6 },
    cross: { pmf: [[2, 0.20], [3, 0.65], [5, 0.15]], mode: 3, sec: 0.6 },
  };

  // ------------------------------------------------------------ simulation
  function simulate() {
    const rng = mulberry32(SEED);
    const dt = 1 / 120;
    const STEPS_PER_FRAME = 4;
    const tStart = -16;
    const nFrames = Math.round(BEATS.duration * FPS) + 1;
    const inChaos = (t) => t >= BEATS.chaos[0] && t < BEATS.chaos[1];
    const UNITS_PER_DOT = 3;

    const stores = STORES.map(() => ({
      stock: 55 + 40 * rng(), onOrder: 0, base: 9 + 5 * rng(),
      ph1: rng() * 6.283, ph2: rng() * 6.283, cooldown: -99, soldAcc: 0, lostAcc: 0,
    }));
    const dcs = DCS.map(() => ({ stock: 950 + 250 * rng(), onOrder: 0, altOnOrder: 0, cooldown: -99, nextGroup: 0 }));
    const ships = [], orders = [], dots = [], pending = [];
    const storeStock = new Float32Array(nFrames * STORES.length);
    const dcStock = new Float32Array(nFrames * DCS.length);

    const shuffled = [...STORES.keys()];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const spikeSpan = BEATS.chaos[1] - BEATS.chaos[0] - 2.6;
    const spikes = shuffled.slice(0, 12).map((k) => ({
      k, t0: BEATS.chaos[0] + 0.4 + rng() * spikeSpan, dur: 1.8 + rng() * 1.4, mul: 3.0 + rng() * 1.4,
    }));

    function demandRate(k, t) {
      const s = stores[k];
      let r = s.base * (1 + 0.12 * Math.sin(0.9 * t + s.ph1) + 0.08 * Math.sin(2.3 * t + s.ph2));
      for (const sp of spikes) if (sp.k === k && t >= sp.t0 && t < sp.t0 + sp.dur) r *= sp.mul;
      return r;
    }

    function lead(type, t) {
      const L = LANES[type];
      const nominal = L.mode * L.sec;
      if (!inChaos(t)) return { dur: nominal * (0.93 + 0.14 * rng()), late: false };
      let r = rng(), acc = 0, day = L.pmf[L.pmf.length - 1][0];
      for (const [d, p] of L.pmf) { acc += p; if (r < acc) { day = d; break; } }
      const dur = day * L.sec * 1.7;
      return { dur, late: dur > 2.2 * nominal };
    }

    function dcFulfill(j, k, Q, t, cross) {
      const d = dcs[j], s = stores[k];
      const ship = Math.min(Q, Math.floor(d.stock));
      if (ship < 5) { s.onOrder -= Q; return; }
      d.stock -= ship;
      s.onOrder -= Q - ship;
      const L = lead(cross ? 'cross' : 'local', t);
      const n = Math.max(1, Math.min(4, Math.round(ship / 18)));
      const gap = 0.11;
      ships.push({ edge: `d${j}-r${k}`, t0: t, dur: L.dur, n, gap, size: ship < 20 ? 6 : 9, late: L.late, kind: 'ship', label: null });
      const each = Math.floor(ship / n);
      for (let i = 0; i < n; i++) {
        const part = i === n - 1 ? ship - each * (n - 1) : each;
        pending.push({
          t: t + i * gap + L.dur,
          run: (ta) => {
            s.onOrder -= part;
            s.stock += part;
            if (k === FOCUS_STORE && ta >= BEATS.drainStart && ta < BEATS.stockoutAt) {
              s.anchorT = ta;
              s.anchorStock = s.stock;
            }
          },
        });
      }
    }

    function placeStoreOrder(k, Q, t, forcePrimary) {
      const st = STORES[k], s = stores[k];
      let j = st.dc, cross = false;
      if (!forcePrimary) {
        if (dcs[j].stock < Q * 2 && dcs[st.alt].stock > Q * 4) { j = st.alt; cross = true; }
        else if (!inChaos(t) && rng() < 0.07) { j = st.alt; cross = true; }
      }
      s.onOrder += Q;
      s.cooldown = t + 0.8;
      orders.push({ edge: `d${j}-r${k}`, t0: t, dur: 0.45 });
      pending.push({ t: t + 0.45, run: (ta) => dcFulfill(j, k, Q, ta, cross) });
    }

    function placeDcOrder(j, sup, Q, t, isAlt, arrival) {
      const d = dcs[j];
      d.onOrder += Q;
      if (isAlt) d.altOnOrder += Q;
      const edge = `s${sup}-d${j}`;
      orders.push({ edge, t0: t, dur: 0.6 });
      const tShip = t + 0.75;
      const n = 4, gap = 0.15;
      let L;
      if (arrival !== undefined) {
        L = { dur: arrival - tShip - (n - 1) * gap, late: false };
      } else {
        L = lead(SUPPLIERS[sup].primary ? 'supP' : 'supA', tShip);
        // Disrupted primary suppliers during the uncertainty beat.
        if (SUPPLIERS[sup].primary && inChaos(tShip) && tShip < BEATS.chaos[0] + 5.5) L = { dur: L.dur + 4.0, late: true };
      }
      ships.push({ edge, t0: tShip, dur: L.dur, n, gap, size: 13, late: L.late, kind: 'bulk', label: null });
      for (let i = 0; i < n; i++) {
        pending.push({
          t: tShip + i * gap + L.dur,
          run: () => { d.onOrder -= Q / n; if (isAlt) d.altOnOrder -= Q / n; d.stock += Q / n; },
        });
      }
    }

    // Scripted overstock: one DC orders far too much.
    BEATS.overstockOrders.forEach((tOrder, i) => {
      pending.push({ t: tOrder, run: (ta) => placeDcOrder(FOCUS_DC, [0, 1, 2][i], 500, ta, i === 1, BEATS.overstockArrivals[i]) });
    });

    const steps = Math.round((BEATS.duration + 0.5 - tStart) / dt);
    const frame0 = Math.round(-tStart / dt);
    for (let i = 0; i <= steps; i++) {
      const t = tStart + i * dt;

      if (pending.length) {
        const due = [];
        for (let p = pending.length - 1; p >= 0; p--) {
          if (pending[p].t <= t) { due.push(pending[p]); pending.splice(p, 1); }
        }
        due.sort((a, b) => a.t - b.t).forEach((ev) => ev.run(ev.t));
      }

      stores.forEach((s, k) => {
        let rate = demandRate(k, t);
        if (k === FOCUS_STORE && t >= BEATS.drainStart && t < BEATS.stockoutAt) {
          // Scripted stockout: shelves drain to empty exactly at BEATS.stockoutAt.
          if (s.anchorT === undefined) { s.anchorT = t; s.anchorStock = s.stock; }
          const target = s.anchorStock * Math.max(0, (BEATS.stockoutAt - (t + dt)) / (BEATS.stockoutAt - s.anchorT));
          rate = Math.max(0, (s.stock - target) / dt);
        }
        const want = rate * dt;
        const sold = Math.min(want, s.stock);
        s.stock -= sold;
        s.soldAcc += sold;
        s.lostAcc += want - sold;
        while (s.soldAcc >= UNITS_PER_DOT) { s.soldAcc -= UNITS_PER_DOT; dots.push({ k, t, lost: false, jy: (rng() - 0.5) * 16, sp: 0.85 + 0.3 * rng() }); }
        while (s.lostAcc >= UNITS_PER_DOT) { s.lostAcc -= UNITS_PER_DOT; dots.push({ k, t, lost: true, jy: (rng() - 0.5) * 16, sp: 0.85 + 0.3 * rng() }); }
      });

      stores.forEach((s, k) => {
        if (t < s.cooldown) return;
        if (k === FOCUS_STORE && t >= BEATS.drainStart - 1 && t < BEATS.restockOrderAt) {
          // "Order too little": one token-sized order, then nothing until the restock.
          if (!s.tinyDone && t >= 7.0) { s.tinyDone = true; placeStoreOrder(k, 10, t, true); }
          return;
        }
        const ip = s.stock + s.onOrder;
        if (ip < 50) placeStoreOrder(k, Math.round(100 - ip), t, k === FOCUS_STORE);
      });

      dcs.forEach((d, j) => {
        if (t < d.cooldown) return;
        const ip = d.stock + d.onOrder;
        if (ip < 700) {
          const g = d.nextGroup;
          d.nextGroup ^= 1;
          placeDcOrder(j, g * 2, 600, t, false);
          d.cooldown = t + 0.5;
        } else if (d.stock < 300 && d.altOnOrder <= 0) {
          placeDcOrder(j, d.nextGroup * 2 + 1, 400, t, true);
          d.cooldown = t + 0.5;
        }
      });

      if (i >= frame0 && (i - frame0) % STEPS_PER_FRAME === 0) {
        const f = (i - frame0) / STEPS_PER_FRAME;
        if (f < nFrames) {
          stores.forEach((s, k) => { storeStock[f * STORES.length + k] = s.stock; });
          dcs.forEach((d, j) => { dcStock[f * DCS.length + j] = d.stock; });
        }
      }
    }

    const late = ships.find((s) => s.kind === 'ship' && s.late && s.t0 >= BEATS.chaos[0] + 0.8 && s.t0 < BEATS.chaos[1] - 3)
      || ships.find((s) => s.late && s.t0 >= BEATS.chaos[0] && s.t0 < BEATS.chaos[1] - 3);
    if (late) late.label = 'Late';

    return { storeStock, dcStock, ships, orders, dots, spikes, nFrames };
  }

  const SIM = simulate();

  // ------------------------------------------------------------------- DOM
  const NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function set(e, attrs) { for (const k in attrs) e.setAttribute(k, attrs[k]); }

  const svg = document.getElementById('stage');
  const defs = el('defs', null, svg);
  const glow = el('filter', { id: 'glow', filterUnits: 'userSpaceOnUse', x: -600, y: -600, width: 3200, height: 2400 }, defs);
  el('feGaussianBlur', { stdDeviation: 2.6, result: 'b' }, glow);
  const merge = el('feMerge', null, glow);
  el('feMergeNode', { in: 'b' }, merge);
  el('feMergeNode', { in: 'SourceGraphic' }, merge);
  el('rect', { x: 0, y: 0, width: 1920, height: 1080, fill: '#000' }, svg);

  const world = el('g', null, svg);
  const edgeLayer = el('g', null, world);
  const orderLayer = el('g', null, world);
  const tokenLayer = el('g', { filter: 'url(#glow)' }, world);
  const nodeLayer = el('g', null, world);
  const dotLayer = el('g', null, world);
  const rippleLayer = el('g', null, world);
  const labelLayer = el('g', null, world);
  const headerLayer = el('g', null, world);

  const edgeEls = {};
  for (const [key, e] of Object.entries(EDGES)) {
    edgeEls[key] = el('path', {
      d: `M${e.x0} ${e.y0} C${e.x1} ${e.y1} ${e.x2} ${e.y2} ${e.x3} ${e.y3}`,
      fill: 'none',
      stroke: e.alt ? C.edgeAlt : C.edge,
      'stroke-width': e.alt ? 1.4 : 1.8,
      'stroke-dasharray': e.alt ? '5 7' : 'none',
    }, edgeLayer);
  }

  function iconGroup(parent, strokeWidth) {
    return el('g', { color: C.green, stroke: 'currentColor', 'stroke-width': strokeWidth, 'stroke-linejoin': 'round', fill: 'none' }, parent);
  }
  const BODY = { fill: 'currentColor', 'fill-opacity': 0.14 };
  const SOLID = { fill: 'currentColor', stroke: 'none' };
  function drawFactory(g) {
    el('path', { d: 'M-28 24 V-2 L-14 -12 V-2 L0 -12 V-2 L14 -12 V-26 H24 V24 Z', ...BODY }, g);
    [-22, -8, 6].forEach((x) => el('rect', { x, y: 6, width: 8, height: 8, ...SOLID }, g));
  }
  function drawWarehouse(g) {
    el('path', { d: 'M-30 24 V-5 L0 -23 L30 -5 V24 Z', ...BODY }, g);
    el('rect', { x: -15, y: 1, width: 30, height: 23 }, g);
    el('rect', { x: -11, y: 13, width: 10, height: 10, ...SOLID }, g);
    el('rect', { x: 1, y: 13, width: 10, height: 10, ...SOLID }, g);
    el('rect', { x: -5, y: 3, width: 10, height: 9, ...SOLID }, g);
  }
  function drawStore(g) {
    el('rect', { x: -13, y: -3, width: 26, height: 18, ...BODY }, g);
    el('path', { d: 'M-16 -3 L-13 -14 H13 L16 -3 Q13.3 2 10.7 -3 Q8 2 5.3 -3 Q2.7 2 0 -3 Q-2.7 2 -5.3 -3 Q-8 2 -10.7 -3 Q-13.3 2 -16 -3 Z', ...BODY }, g);
    el('rect', { x: -4, y: 5, width: 8, height: 10, ...SOLID }, g);
  }

  const supplierEls = SUPPLIERS.map((s) => {
    const g = el('g', { transform: `translate(${s.x} ${s.y})` }, nodeLayer);
    drawFactory(iconGroup(g, 3));
    return g;
  });

  const dcEls = DCS.map((d) => {
    const g = el('g', { transform: `translate(${d.x} ${d.y})` }, nodeLayer);
    const ring = el('circle', { r: 46, fill: 'none', stroke: C.red, 'stroke-width': 3, opacity: 0 }, g);
    const icon = iconGroup(g, 3);
    drawWarehouse(icon);
    const boxes = [];
    for (let b = 0; b < 40; b++) {
      boxes.push(el('rect', { x: -50 + (b % 8) * 13, y: 44 + Math.floor(b / 8) * 13, width: 10, height: 10, rx: 1.5, fill: C.green, opacity: 0 }, g));
    }
    return { g, ring, icon, boxes };
  });

  const storeEls = STORES.map((st) => {
    const g = el('g', { transform: `translate(${st.x} ${st.y})` }, nodeLayer);
    const ring = el('circle', { r: 25, fill: 'none', stroke: C.red, 'stroke-width': 2.5, opacity: 0 }, g);
    const icon = iconGroup(g, 2.4);
    drawStore(icon);
    const track = el('rect', { x: 24, y: -4, width: 100, height: 8, rx: 4, fill: C.track }, g);
    const bar = el('rect', { x: 24, y: -4, width: 0, height: 8, rx: 4, fill: C.green }, g);
    return { g, ring, icon, track, bar };
  });

  function pool(n, make) { const a = []; for (let i = 0; i < n; i++) a.push(make()); return a; }
  const tokenPool = pool(260, () => el('rect', { rx: 2, opacity: 0 }, tokenLayer));
  const orderPool = pool(120, () => el('circle', { r: 2.6, fill: C.white, opacity: 0 }, orderLayer));
  const dotPool = pool(320, () => el('circle', { r: 3, opacity: 0 }, dotLayer));
  const ripplePool = pool(40, () => el('circle', { fill: 'none', stroke: C.amber, 'stroke-width': 2.5, opacity: 0 }, rippleLayer));

  function pill(text, color, parent) {
    const g = el('g', { opacity: 0 }, parent);
    const rect = el('rect', { x: 0, y: -17, height: 34, rx: 17, fill: '#0A0A0A', stroke: color, 'stroke-width': 2 }, g);
    const label = el('text', { x: 18, y: 7, fill: color, 'font-size': 20, 'font-weight': 600, 'letter-spacing': 0.5 }, g);
    label.textContent = text;
    set(rect, { width: label.getComputedTextLength() + 36 });
    return { g, width: label.getComputedTextLength() + 36 };
  }
  const stockoutPill = pill('Stockout', C.red, labelLayer);
  const overstockPill = pill('Overstock', C.amber, labelLayer);
  const latePill = pill('Late', C.amber, labelLayer);

  const headers = [
    ['SUPPLIERS', 230],
    ['DISTRIBUTION CENTERS', 800],
    ['STORES', 1452],
  ].map(([text, x]) => {
    const t = el('text', { x, y: 72, 'text-anchor': 'middle', fill: C.header, 'font-size': 17, 'font-weight': 600, 'letter-spacing': 3, opacity: 0 }, headerLayer);
    t.textContent = text;
    return t;
  });

  // ------------------------------------------------------- forecast chart
  const chart = el('g', { opacity: 0 }, svg);
  const PX0 = 480, PX1 = 1440, PY0 = 260, PY1 = 610;
  el('rect', { x: 420, y: 150, width: 1080, height: 520, rx: 14, fill: C.panel, stroke: C.panelLine, 'stroke-width': 1.5 }, chart);
  [0.25, 0.5, 0.75].forEach((g) => {
    const y = PY1 - (PY1 - PY0) * g;
    el('line', { x1: PX0, x2: PX1, y1: y, y2: y, stroke: 'rgba(255,255,255,0.07)', 'stroke-width': 1.5 }, chart);
  });
  el('line', { x1: PX0, y1: PY1, x2: PX1, y2: PY1, stroke: 'rgba(255,255,255,0.35)', 'stroke-width': 1.5 }, chart);
  el('line', { x1: PX0, y1: PY0 - 20, x2: PX0, y2: PY1, stroke: 'rgba(255,255,255,0.35)', 'stroke-width': 1.5 }, chart);

  const FORECAST_V = 0.42;
  const series = (() => {
    const r = mulberry32(SEED + 7);
    const out = [];
    let n = 0;
    for (let i = 0; i < 64; i++) {
      n = 0.55 * n + (r() - 0.5) * 0.13;
      let v = FORECAST_V + n;
      v += 0.30 * Math.exp(-((i - 24) ** 2) / 6);
      v -= 0.20 * Math.exp(-((i - 37) ** 2) / 10);
      v += 0.16 * smooth((i - 46) / 6);
      out.push(clamp(v, 0.04, 0.96));
    }
    return out;
  })();
  const xAt = (i) => PX0 + ((PX1 - PX0) * i) / (series.length - 1);
  const yAt = (v) => PY1 - v * (PY1 - PY0);
  const clipF = el('clipPath', { id: 'clipF' }, defs);
  const clipFRect = el('rect', { x: PX0 - 4, y: PY0 - 40, width: 0, height: PY1 - PY0 + 80 }, clipF);
  const clipA = el('clipPath', { id: 'clipA' }, defs);
  const clipARect = el('rect', { x: PX0 - 4, y: PY0 - 40, width: 0, height: PY1 - PY0 + 80 }, clipA);
  const actualPts = series.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`);
  el('polygon', {
    points: actualPts.concat([`${PX1},${yAt(FORECAST_V)}`, `${PX0},${yAt(FORECAST_V)}`]).join(' '),
    fill: C.amber, 'fill-opacity': 0.13, 'fill-rule': 'evenodd', 'clip-path': 'url(#clipA)',
  }, chart);
  el('line', {
    x1: PX0, x2: PX1, y1: yAt(FORECAST_V), y2: yAt(FORECAST_V),
    stroke: 'rgba(255,255,255,0.85)', 'stroke-width': 3, 'stroke-dasharray': '12 10', 'clip-path': 'url(#clipF)',
  }, chart);
  el('polyline', {
    points: actualPts.join(' '), fill: 'none', stroke: C.green, 'stroke-width': 4,
    'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'clip-path': 'url(#clipA)',
  }, chart);
  const legendF = el('g', { opacity: 0 }, chart);
  el('line', { x1: PX0, x2: PX0 + 44, y1: 205, y2: 205, stroke: 'rgba(255,255,255,0.85)', 'stroke-width': 3, 'stroke-dasharray': '12 8' }, legendF);
  el('text', { x: PX0 + 58, y: 212, fill: '#D0D0D0', 'font-size': 22 }, legendF).textContent = 'Forecast';
  const legendA = el('g', { opacity: 0 }, chart);
  el('line', { x1: PX0 + 210, x2: PX0 + 254, y1: 205, y2: 205, stroke: C.green, 'stroke-width': 4 }, legendA);
  el('text', { x: PX0 + 268, y: 212, fill: '#D0D0D0', 'font-size': 22 }, legendA).textContent = 'Actual demand';

  // ---------------------------------------------------------------- camera
  const CAMS = {
    id: { cx: 960, cy: 540, sx: 960, sy: 540, s: 1 },
    store: { cx: STORE_X + 40, cy: STORES[FOCUS_STORE].y, sx: 1160, sy: 420, s: 1.32 },
    dc: { cx: DCS[FOCUS_DC].x, cy: DCS[FOCUS_DC].y + 10, sx: 860, sy: 450, s: 1.26 },
  };
  function mixCam(a, b, u) { const o = {}; for (const k in a) o[k] = lerp(a[k], b[k], u); return o; }
  function cameraAt(t) {
    let c = mixCam(CAMS.id, CAMS.store, ramp(t, BEATS.stockoutFocus[0], BEATS.stockoutFocus[0] + 0.9));
    c = mixCam(c, CAMS.dc, ramp(t, BEATS.overstockFocus[0], BEATS.overstockFocus[0] + 0.9));
    c = mixCam(c, CAMS.id, ramp(t, BEATS.overstockFocus[1], BEATS.overstockFocus[1] + 1.0));
    return c;
  }

  // ---------------------------------------------------------------- render
  const focusEdgeStore = `d${STORES[FOCUS_STORE].dc}-r${FOCUS_STORE}`;
  const isOverstockEdge = (key) => key.startsWith('s') && key.endsWith(`-d${FOCUS_DC}`);

  function renderAt(t) {
    const f = Math.min(SIM.nFrames - 1, Math.max(0, Math.round(t * FPS)));
    const cam = cameraAt(t);
    const worldFade = 1 - 0.84 * ramp(t, BEATS.forecast[0], BEATS.forecast[0] + 0.8);
    set(world, {
      transform: `translate(${cam.sx} ${cam.sy}) scale(${cam.s}) translate(${-cam.cx} ${-cam.cy})`,
      opacity: worldFade,
    });

    const fS = focusWindow(t, BEATS.stockoutFocus, 0.7);
    const fO = focusWindow(t, BEATS.overstockFocus, 0.7);
    const dim = (inS, inO) => (1 - 0.72 * fS * (inS ? 0 : 1)) * (1 - 0.72 * fO * (inO ? 0 : 1));
    const motionIn = ramp(t, 1.0, 1.6);

    headers.forEach((h) => set(h, { opacity: ramp(t, 0, 0.7) * dim(false, false) }));

    for (const [key, e] of Object.entries(edgeEls)) {
      const inbound = key.startsWith('s');
      const build = inbound ? ramp(t, 0.3, 0.9) : ramp(t, 0.7, 1.3);
      set(e, { opacity: build * dim(key === focusEdgeStore, isOverstockEdge(key)) });
    }

    supplierEls.forEach((g) => set(g, { opacity: ramp(t, 0.1, 0.6) * dim(false, true) }));

    DCS.forEach((d, j) => {
      const v = dcEls[j];
      const stock = SIM.dcStock[f * DCS.length + j];
      const empty = stock <= 0.5;
      const over = stock > 1500;
      set(v.g, { opacity: ramp(t, 0.45, 1.0) * dim(j === STORES[FOCUS_STORE].dc, j === FOCUS_DC) });
      set(v.icon, { color: empty ? C.red : C.green });
      set(v.ring, { opacity: empty ? 0.45 + 0.35 * Math.sin(t * 8.8) : 0 });
      const n = Math.min(40, Math.ceil(stock / 60));
      v.boxes.forEach((b, i) => set(b, { opacity: i < n ? 0.92 : 0, fill: over ? C.amber : C.green }));
    });

    STORES.forEach((st, k) => {
      const v = storeEls[k];
      const stock = SIM.storeStock[f * STORES.length + k];
      const empty = stock <= 0.5;
      const ratio = clamp(stock / 100);
      set(v.g, { opacity: ramp(t, 0.85 + k * 0.03, 1.35 + k * 0.03) * dim(k === FOCUS_STORE, false) });
      set(v.icon, { color: empty ? C.red : C.green });
      set(v.bar, { width: (100 * ratio).toFixed(2), fill: stock < 25 ? C.amber : C.green });
      set(v.track, empty
        ? { fill: 'rgba(255,75,62,0.12)', stroke: C.red, 'stroke-width': 1.5 }
        : { fill: C.track, stroke: 'none' });
      set(v.ring, { opacity: empty ? 0.4 + 0.35 * Math.sin(t * 8.8) : 0, r: 25 + 2.5 * Math.sin(t * 8.8) });
    });

    // Shipments (downstream), drawn as small convoys with short trails.
    let ti = 0;
    for (const s of SIM.ships) {
      const end = s.t0 + (s.n - 1) * s.gap + s.dur;
      if (t < s.t0 || t >= end) continue;
      const e = EDGES[s.edge];
      const a = motionIn * dim(s.edge === focusEdgeStore, isOverstockEdge(s.edge));
      const color = s.late ? C.amber : C.green;
      for (let i = 0; i < s.n; i++) {
        const u = (t - (s.t0 + i * s.gap)) / s.dur;
        if (u < 0 || u >= 1) continue;
        for (const [lag, alpha] of [[0.06, 0.18], [0.03, 0.4], [0, 1]]) {
          const ul = u - lag;
          if (ul < 0 || ti >= tokenPool.length) continue;
          const [x, y] = bez(e, easeTravel(ul));
          const sz = s.size;
          set(tokenPool[ti++], { x: (x - sz / 2).toFixed(1), y: (y - sz / 2).toFixed(1), width: sz, height: sz, fill: color, opacity: (a * alpha).toFixed(3) });
        }
        if (s.label && i === 0) {
          const [x, y] = bez(e, easeTravel(u));
          const la = ramp(u, 0.05, 0.15) * (1 - ramp(u, 0.85, 0.97)) * a;
          set(latePill.g, { opacity: la, transform: `translate(${(x - latePill.width / 2).toFixed(1)} ${(y - 30).toFixed(1)})` });
        }
      }
    }
    for (; ti < tokenPool.length; ti++) set(tokenPool[ti], { opacity: 0 });
    const lateActive = SIM.ships.some((s) => s.label && t >= s.t0 && t < s.t0 + s.dur);
    if (!lateActive) set(latePill.g, { opacity: 0 });

    // Orders (upstream signals).
    let oi = 0;
    for (const o of SIM.orders) {
      const u = (t - o.t0) / o.dur;
      if (u < 0 || u >= 1 || oi >= orderPool.length) continue;
      const [x, y] = bez(EDGES[o.edge], 1 - u);
      const a = motionIn * dim(o.edge === focusEdgeStore, isOverstockEdge(o.edge));
      set(orderPool[oi++], { cx: x.toFixed(1), cy: y.toFixed(1), opacity: (0.85 * a).toFixed(3) });
    }
    for (; oi < orderPool.length; oi++) set(orderPool[oi], { opacity: 0 });

    // Customer demand leaving each store: white is a sale, red is a lost sale.
    let di = 0;
    for (const d of SIM.dots) {
      const life = d.lost ? 0.95 : 1.15;
      const age = t - d.t;
      if (age < 0 || age >= life || di >= dotPool.length) continue;
      const u = age / life;
      const x = DOT_X + u * (d.lost ? 120 : 200) * d.sp;
      const y = STORES[d.k].y + d.jy * u;
      const a = Math.min(1, age / 0.12) * (1 - ramp(u, 0.55, 1)) * (d.lost ? 1 : 0.55) * motionIn * dim(d.k === FOCUS_STORE, false);
      set(dotPool[di++], { cx: x.toFixed(1), cy: y.toFixed(1), r: d.lost ? 3.6 : 3, fill: d.lost ? C.red : C.white, opacity: a.toFixed(3) });
    }
    for (; di < dotPool.length; di++) set(dotPool[di], { opacity: 0 });

    // Demand spikes.
    let ri = 0;
    for (const sp of SIM.spikes) {
      for (let ts = sp.t0; ts < sp.t0 + sp.dur; ts += 0.55) {
        const age = t - ts;
        if (age < 0 || age >= 0.9 || ri >= ripplePool.length) continue;
        const st = STORES[sp.k];
        set(ripplePool[ri++], { cx: st.x, cy: st.y, r: (18 + age * 46).toFixed(1), opacity: ((1 - age / 0.9) * 0.85).toFixed(3) });
      }
    }
    for (; ri < ripplePool.length; ri++) set(ripplePool[ri], { opacity: 0 });

    const fs = STORES[FOCUS_STORE];
    set(stockoutPill.g, {
      opacity: ramp(t, BEATS.stockoutAt + 0.1, BEATS.stockoutAt + 0.45) * (1 - ramp(t, BEATS.overstockFocus[0] + 0.5, BEATS.overstockFocus[0] + 0.9)),
      transform: `translate(${DOT_X + 150} ${fs.y})`,
    });
    const od = DCS[FOCUS_DC];
    set(overstockPill.g, {
      opacity: ramp(t, BEATS.overstockFocus[0] + 0.8, BEATS.overstockFocus[0] + 1.2) * (1 - ramp(t, BEATS.overstockFocus[1] - 0.2, BEATS.overstockFocus[1] + 0.3)),
      transform: `translate(${od.x - overstockPill.width / 2} ${od.y + 140})`,
    });

    // Forecast versus actual demand.
    const fc = BEATS.forecast[0];
    const ca = ramp(t, fc + 0.3, fc + 1.0);
    set(chart, { opacity: ca, transform: `translate(0 ${((1 - ca) * 20).toFixed(1)})` });
    set(clipFRect, { width: (ramp(t, fc + 0.9, fc + 1.7) * (PX1 - PX0 + 8)).toFixed(1) });
    set(clipARect, { width: (smooth((t - (fc + 1.6)) / 4.2) * (PX1 - PX0 + 8)).toFixed(1) });
    set(legendF, { opacity: ramp(t, fc + 0.9, fc + 1.4) });
    set(legendA, { opacity: ramp(t, fc + 1.6, fc + 2.1) });
  }

  window.BEATS = BEATS;
  window.SIM = SIM;
  window.DURATION = BEATS.duration;
  window.FPS = FPS;
  window.renderAt = renderAt;

  const params = new URLSearchParams(location.search);
  if (params.has('play')) {
    const start = performance.now();
    const loop = () => { renderAt(((performance.now() - start) / 1000) % BEATS.duration); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  } else {
    renderAt(Number(params.get('t') || 0));
  }
  window.READY = true;
})();
