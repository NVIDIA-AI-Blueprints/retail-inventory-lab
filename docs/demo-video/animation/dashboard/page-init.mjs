// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// In-page helpers for record.mjs. Runs in every document before the Dashboard's own scripts.
export const INIT = `(() => {
  // Count Dashboard API requests until their JSON has been read, so the recorder knows when rendering is done.
  let pending = 0;
  const fetch0 = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const isApi = String(input && input.url ? input.url : input).includes('/api/');
    if (isApi) pending++;
    const p = fetch0(input, init);
    if (isApi) p.catch(() => { pending--; });
    return p;
  };
  const json0 = Response.prototype.json;
  Response.prototype.json = function () {
    const isApi = this.url.includes('/api/');
    return json0.call(this).finally(() => { if (isApi) pending--; });
  };
  window.__apiPending = () => pending;
  window.__waIdle = () => [...document.querySelectorAll('wa-drawer, wa-dialog')]
    .every((el) => !el.shadowRoot || [...el.shadowRoot.querySelectorAll('*')].every((n) => n.getAnimations().length === 0));
  // The recorder refreshes on cue; ignore the Dashboard's 60-second polling refresh.
  const setInterval0 = window.setInterval;
  window.setInterval = (fn, ms, ...rest) => (ms === 60000 ? 0 : setInterval0(fn, ms, ...rest));
  document.addEventListener('DOMContentLoaded', () => {
    // Freeze CSS motion; the recorder drives spinners, LEDs and the drawer slide per frame.
    const style = document.createElement('style');
    style.textContent = \`
      *, *::before, *::after { animation: none !important; transition: none !important; caret-color: transparent !important; }
      #experiment-detail::part(dialog) { transform: translateX(var(--fx-x, 0%)); }
      #experiment-detail::part(dialog)::backdrop { opacity: var(--fx-o, 1); }
      #__cursor { position: fixed; inset: 0 auto auto 0; margin: 0; padding: 0; border: 0; background: transparent;
        overflow: visible; width: 1px; height: 1px; pointer-events: none; color: inherit; }
      #__cursor .ring { position: absolute; left: 0; top: 0; width: 44px; height: 44px; margin: -22px 0 0 -22px;
        border-radius: 50%; border: 3px solid #76b900; opacity: 0; }
      /* Metrics tab at 1600x900: keep the ranking values in view (the ids truncate, as intended)
         and drop the y-axis title, which overlaps the eight-digit tick labels. */
      .metric-evolution-ranking table { table-layout: fixed; }
      .metric-evolution-ranking th:first-child { width: 3.25rem; }
      .metric-evolution-ranking th:last-child { width: 7.5rem; }
      #metric-evolution-chart text.axis-label[transform] { display: none; }
      /* Keep the Metrics chart above the callout box and the captions (lowest point at about 60%). */
      .metric-evolution-view-layout { height: 470px !important; }
    \`;
    document.head.appendChild(style);
    const cursor = document.createElement('div');
    cursor.id = '__cursor';
    cursor.setAttribute('popover', 'manual');
    cursor.innerHTML = '<div class="ring"></div><svg width="30" height="30" viewBox="0 0 30 30" style="position:absolute;left:-3px;top:-2px;width:30px;height:30px;max-width:none;max-height:none;filter:drop-shadow(0 2px 3px rgba(0,0,0,.55))"><path d="M4 3 L4 24 L9.6 18.8 L13.6 27.6 L17.4 26 L13.4 17.2 L21.2 17.2 Z" fill="#ffffff" stroke="#111111" stroke-width="1.5" stroke-linejoin="round"/></svg>';
    document.body.appendChild(cursor);
  });
  window.__frame = (o) => {
    const wave = (p) => 0.5 - 0.5 * Math.cos(2 * Math.PI * p);
    for (const s of document.querySelectorAll('.conversation-message__spinner')) s.style.transform = 'rotate(' + ((o.t * 450) % 360).toFixed(1) + 'deg)';
    const k = wave((o.t % 2) / 2);
    for (const led of document.querySelectorAll('.activity-led--active')) {
      led.style.boxShadow = '0 0 0 ' + (4 * k).toFixed(2) + 'px rgb(118 185 0 / ' + (0.1 + 0.08 * k).toFixed(3) + '), 0 0 ' + (4 + 4 * k).toFixed(2) + 'px rgb(118 185 0 / ' + (0.35 + 0.2 * k).toFixed(3) + ')';
    }
    for (const d of document.querySelectorAll('.animate-pulse')) d.style.opacity = (1 - 0.5 * k).toFixed(3);
    // Cards scroll inside each board column; scroll the active columns, keep Success still.
    for (const list of document.querySelectorAll('#kanban-board > section[data-drop-status] > div')) list.scrollTop = o.scrollY;
    const drawer = document.querySelector('#experiment-detail');
    if (drawer) { drawer.style.setProperty('--fx-x', o.drawerX.toFixed(2) + '%'); drawer.style.setProperty('--fx-o', o.drawerO.toFixed(3)); }
    if (o.cam) {
      const cy = document.querySelector('#lineage-graph')?._cyreg?.cy;
      if (cy) {
        if (window.__camCy !== cy) {
          // Start from the Dashboard's fitted view; end zoomed in on the best experiment and its new branches.
          const parent = cy.getElementById(o.cam.parent);
          const kids = parent.outgoers('node');
          const p = parent.position();
          const kidsY = kids.length ? kids.map((n) => n.position('y')).reduce((a, b) => a + b, 0) / kids.length : p.y;
          const z0 = cy.zoom();
          const pan = cy.pan();
          window.__cam0 = { z0, start: { x: (cy.width() / 2 - pan.x) / z0, y: (cy.height() / 2 - pan.y) / z0 }, end: { x: p.x, y: (p.y + kidsY) / 2 } };
          window.__camCy = cy;
        }
        const c0 = window.__cam0;
        const u = o.cam.u;
        const z = c0.z0 * (1 + (o.cam.factor - 1) * u);
        const cx = c0.start.x + (c0.end.x - c0.start.x) * u;
        const cyy = c0.start.y + (c0.end.y - c0.start.y) * u;
        cy.viewport({ zoom: z, pan: { x: cy.width() / 2 - z * cx, y: cy.height() / 2 - z * cyy } });
      }
    }
    if (o.fit) {
      // Fit the lineage graph into a band of its container (CSS px), clear of the captions.
      const cy = document.querySelector('#lineage-graph')?._cyreg?.cy;
      if (cy && window.__fitCy !== cy) {
        const bb = cy.elements().boundingBox();
        const [top, bottom] = o.fit;
        const z = Math.min(cy.zoom(), (bottom - top) / bb.h, (cy.width() - 160) / bb.w);
        cy.viewport({ zoom: z, pan: { x: cy.width() / 2 - z * (bb.x1 + bb.w / 2), y: (top + bottom) / 2 - z * (bb.y1 + bb.h / 2) } });
        window.__fitCy = cy;
      }
    }
    if (o.pageY != null) {
      // Room below the leaderboard so the table can scroll up above the captions.
      if (!document.body.style.paddingBottom) document.body.style.paddingBottom = '480px';
      window.scrollTo(0, o.pageY);
    }
    if (o.rows) {
      for (const r of o.rows) {
        const row = document.querySelector('#leaderboard-view tr[data-experiment-id="' + r.id + '"]');
        if (!row) continue;
        row.style.background = r.a > 0 ? 'rgb(118 185 0 / ' + (0.13 * r.a).toFixed(3) + ')' : '';
        row.style.boxShadow = r.a > 0 ? 'inset 4px 0 0 rgb(118 185 0 / ' + r.a.toFixed(3) + ')' : '';
      }
    }
    if (o.hover !== undefined && window.__hover !== o.hover) {
      // The Dashboard's own linked highlight: hovering a ranking row highlights its point.
      for (const row of document.querySelectorAll('tr[data-metric-evolution-experiment-id]')) {
        row.dispatchEvent(new Event(row.dataset.metricEvolutionExperimentId === o.hover ? 'mouseenter' : 'mouseleave'));
      }
      if (o.hover) document.querySelector('tr[data-metric-evolution-experiment-id="' + o.hover + '"]')?.dispatchEvent(new Event('mouseenter'));
      window.__hover = o.hover;
    }
    const c = document.getElementById('__cursor');
    if (c) {
      if (c.matches(':popover-open')) c.hidePopover();
      if (o.cursor) {
        c.showPopover();
        c.style.transform = 'translate(' + o.cursor.x.toFixed(1) + 'px,' + o.cursor.y.toFixed(1) + 'px)';
        const ring = c.querySelector('.ring');
        ring.style.opacity = o.cursor.ring.toFixed(3);
        ring.style.transform = 'scale(' + o.cursor.ringScale.toFixed(3) + ')';
      }
    }
  };
})();`;
