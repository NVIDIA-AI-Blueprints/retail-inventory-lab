// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use strict';
// Section 3, first half: the agent workflow diagram on the slide 2 format, with a spotlight
// that follows the narration. The second half of the section is the Dashboard clip.
// window.renderAt(t) draws second t. Open index.html?play to watch, or ?t=10 for a still.
(() => {
  const FPS = 30;

  // Timeline in seconds. Retime these to match the recorded voice-over.
  const BEATS = {
    duration: 22.5,
    // Talking points:
    // 1 "A manager agent takes your goal and dispatches developer agents..."
    // 2 "...and each one builds a candidate policy."
    // 3 "You need a deterministic verifier."
    bullets: [2.0, 6.0, 14.0],
    bulletFade: 0.6,
    // Spotlights [start, end]; each fades in and out over `veilFade`.
    // 1 manager: Propose Strategy and Plan Policy Experiment
    // 2 developer agents and their tools ("...each one builds a candidate policy. But how do you know...")
    // 3 the verifier ("You need a deterministic verifier.")
    // The last spotlight clears as the camera zooms out, so the whole workflow is visible
    // for "In the simulator, the verifier scores every candidate...".
    veils: [[1.9, 6.0], [6.0, 13.2], [13.2, 16.3]],
    veilFade: 0.6,
    veilOpacity: 0.62,
    // Camera keyframes: [time, zoom, centre x, centre y, easing to the next keyframe].
    // Centre is a fraction of the diagram image; zoom 1.76 would be the export's native resolution.
    camera: [
      [0.0, 1.00, 0.500, 0.500, 'smooth'],
      [2.6, 1.30, 0.420, 0.390, 'lin'],     // manager
      [5.8, 1.33, 0.420, 0.390, 'smooth'],
      [7.0, 1.22, 0.400, 0.560, 'lin'],     // developer agents
      [12.8, 1.25, 0.400, 0.560, 'smooth'],
      [14.2, 1.30, 0.450, 0.380, 'lin'],    // verifier
      [16.1, 1.32, 0.450, 0.380, 'smooth'],
      [17.6, 1.00, 0.500, 0.500, 'lin'],    // whole loop
      [22.5, 1.03, 0.500, 0.500, 'lin'],
    ],
  };

  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const smooth = (u) => { u = clamp(u); return u * u * u * (u * (u * 6 - 15) + 10); };
  const ramp = (t, a, b) => smooth((t - a) / (b - a));

  const bullets = [...document.querySelectorAll('img.bullet')];
  const veils = [...document.querySelectorAll('svg.veil')];
  const diagram = document.getElementById('diagram');
  const DW = 1005.2, DH = 690, DX = 151.65, DY = 24, BOX_W = 1308.5, BOX_H = 738;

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
    veils.forEach((v, i) => {
      const [a, b] = BEATS.veils[i];
      const f = BEATS.veilFade;
      v.style.opacity = (BEATS.veilOpacity * ramp(t, a, a + f) * (1 - ramp(t, b, b + f))).toFixed(3);
    });
    const { z, cx, cy } = cameraAt(t);
    const tx = BOX_W / 2 - DX - z * cx * DW;
    const ty = BOX_H / 2 - DY - z * cy * DH;
    diagram.style.transform = `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${z.toFixed(4)})`;
  }

  window.BEATS = BEATS;
  window.DURATION = BEATS.duration;
  window.FPS = FPS;
  window.renderAt = renderAt;

  // decode() can reject a good image when memory is tight (several 4K renders at once);
  // fall back to the load event, so READY waits for every image either way.
  const loaded = (img) => img.decode().catch(() => (img.complete && img.naturalWidth > 0 ? undefined
    : new Promise((resolve, reject) => { img.addEventListener('load', resolve); img.addEventListener('error', reject); })));
  Promise.all([...document.images].map(loaded)).then(() => {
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
