// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use strict';
// Section 2: the simulator diagram builds up in five stages on template slide 2.
// window.renderAt(t) draws second t. Open index.html?play to watch, or ?t=30 for a still.
(() => {
  const FPS = 30;

  // Timeline in seconds. Retime these to match the recorded voice-over.
  const BEATS = {
    duration: 51.0,
    // Stage reveals:
    // 1 simulator      "...includes a simulator built for exactly this problem."
    // 2 configuration  "You describe your network, products, demand, lead times, and costs."
    // 3 policy loop    "A decision-making policy places orders every simulated day..."
    // 4 futures        "Instead, we randomly simulate many potential futures..."
    // 5 performance    "Every policy is judged across all of them."
    stages: [0.3, 13.2, 18.1, 28.1, 35.4],
    stageFade: 0.7,
    // Talking points:
    // 1 "It models a multi-echelon, multi-SKU supply chain..."
    // 2 "...many potential futures..."
    // 3 "That makes the simulator a safe place to test and train new ideas..."
    bullets: [6.9, 28.1, 39.0],
    bulletFade: 0.6,
    // Camera keyframes: [time, zoom, centre x, centre y, easing to the next keyframe].
    // Centre is a fraction of the diagram image. Zoom 1.2 shows the Lucid export at native
    // resolution, so it stays at or near 1.2 at most. 'lin' segments are slow drifts during holds.
    camera: [
      [0.0, 1.17, 0.249, 0.400, 'lin'],     // simulator
      [13.0, 1.20, 0.249, 0.400, 'smooth'],
      [14.4, 1.18, 0.249, 0.536, 'lin'],    // plus configuration
      [17.9, 1.20, 0.249, 0.536, 'smooth'],
      [19.3, 1.17, 0.270, 0.408, 'lin'],    // plus policy loop
      [27.9, 1.20, 0.270, 0.408, 'smooth'],
      [29.4, 1.18, 0.399, 0.513, 'lin'],    // plus futures
      [33.9, 1.20, 0.399, 0.513, 'smooth'],
      [35.3, 1.00, 0.500, 0.500, 'lin'],    // full diagram
      [51.0, 1.035, 0.500, 0.500, 'lin'],
    ],
    // White veil over everything except the futures panel while they are described.
    veil: [28.8, 29.6, 33.9, 34.7],
    veilOpacity: 0.62,
  };

  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const smooth = (u) => { u = clamp(u); return u * u * u * (u * (u * 6 - 15) + 10); };
  const ramp = (t, a, b) => smooth((t - a) / (b - a));

  const bgs = [...document.querySelectorAll('img.bg')];
  const bullets = [...document.querySelectorAll('img.bullet')];
  const stages = [...document.querySelectorAll('img.stage')];
  const diagram = document.getElementById('diagram');
  const veil = document.getElementById('veil');

  // Diagram is 1237x600 inside a 1308.5x738 box, placed at (35.5, 69).
  const DW = 1237, DH = 600, DX = 35.5, DY = 69, BOX_W = 1308.5, BOX_H = 738;

  function cameraAt(t) {
    const K = BEATS.camera;
    if (t <= K[0][0]) return { z: K[0][1], cx: K[0][2], cy: K[0][3] };
    for (let i = 0; i < K.length - 1; i++) {
      const [t0, z0, x0, y0, ease] = K[i];
      const [t1, z1, x1, y1] = K[i + 1];
      if (t <= t1) {
        const u = ease === 'smooth' ? ramp(t, t0, t1) : clamp((t - t0) / (t1 - t0));
        return { z: z0 + (z1 - z0) * u, cx: x0 + (x1 - x0) * u, cy: y0 + (y1 - y0) * u };
      }
    }
    const last = K[K.length - 1];
    return { z: last[1], cx: last[2], cy: last[3] };
  }

  function renderAt(t) {
    bullets.forEach((img, i) => {
      img.style.opacity = ramp(t, BEATS.bullets[i], BEATS.bullets[i] + BEATS.bulletFade);
    });
    stages.forEach((img, i) => {
      img.style.opacity = ramp(t, BEATS.stages[i], BEATS.stages[i] + BEATS.stageFade);
    });
    // Put diagram point (cx, cy) at the centre of the box, scaled by z.
    const { z, cx, cy } = cameraAt(t);
    const tx = BOX_W / 2 - DX - z * cx * DW;
    const ty = BOX_H / 2 - DY - z * cy * DH;
    diagram.style.transform = `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${z.toFixed(4)})`;
    const [v0, v1, v2, v3] = BEATS.veil;
    veil.style.opacity = (BEATS.veilOpacity * ramp(t, v0, v1) * (1 - ramp(t, v2, v3))).toFixed(3);
  }

  window.BEATS = BEATS;
  window.DURATION = BEATS.duration;
  window.FPS = FPS;
  window.renderAt = renderAt;

  // decode() can reject a good image when memory is tight (several 4K renders at once);
  // fall back to the load event, so READY waits for every image either way.
  const loaded = (img) => img.decode().catch(() => (img.complete && img.naturalWidth > 0 ? undefined
    : new Promise((resolve, reject) => { img.addEventListener('load', resolve); img.addEventListener('error', reject); })));
  Promise.all([...bgs, ...bullets, ...stages].map(loaded)).then(() => {
    const params = new URLSearchParams(location.search);
    if (params.has('play')) {
      const start = performance.now();
      const loop = () => { renderAt(((performance.now() - start) / 1000) % BEATS.duration); requestAnimationFrame(loop); };
      requestAnimationFrame(loop);
    } else {
      renderAt(Number(params.get('t') || 0));
    }
    window.READY = true;
  });
})();
