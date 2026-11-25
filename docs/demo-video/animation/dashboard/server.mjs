// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Serves the real Dashboard static files with a scripted API from timeline.mjs.
// The /events stream stays open so the Dashboard shows "Live"; the recorder refreshes on cue.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { api } from './timeline.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const STATIC = path.resolve(HERE, '../../../../inventory-arena/inventory_arena/services/api/static');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.svg': 'image/svg+xml', '.css': 'text/css' };
const PAGE_ROUTES = new Set(['/', '/leaderboard', '/lineage', '/metric-evolution', '/cost-evolution']);

export function startServer(clip) {
  let now = 0;
  const streams = new Set();
  const server = http.createServer((req, res) => {
    const pathname = new URL(req.url, 'http://localhost').pathname;
    if (pathname === '/events') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' });
      res.write(': connected\n\n');
      streams.add(res);
      req.on('close', () => streams.delete(res));
      return;
    }
    if (pathname.startsWith('/api/')) {
      const body = api(clip, now, pathname);
      res.writeHead(body == null ? 404 : 200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(body ?? { detail: 'Not found.' }));
      return;
    }
    const route = pathname.replace(/\/$/, '') || '/';
    const file = PAGE_ROUTES.has(route) ? 'index.html' : pathname.slice(1);
    const full = path.resolve(STATIC, file);
    if (!full.startsWith(STATIC + path.sep)) { res.writeHead(404); res.end(); return; }
    fs.readFile(full, (err, data) => {
      if (err) { res.writeHead(404); res.end(); return; }
      res.writeHead(200, { 'Content-Type': TYPES[path.extname(full)] ?? 'application/octet-stream' });
      res.end(data);
    });
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve({
      url: `http://127.0.0.1:${server.address().port}/`,
      setTime(t) { now = t; },
      close() { for (const s of streams) s.end(); server.close(); },
    }));
  });
}
