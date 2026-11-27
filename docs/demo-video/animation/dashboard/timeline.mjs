// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Scripted backend for the Dashboard clips.
// stateAt(clip, t) is a pure function of time: the fake API serves it and the recorder
// refreshes the real Dashboard whenever versionAt(clip, t) changes.
// All clip timings live in CLIPS below; retime them to match the voice-over.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '../../../..');
const EXAMPLES = path.join(REPO, 'examples');

// Virtual "now" at t = 0. The browser clock is pinned to BASE + t.
export const BASE = Date.parse('2026-11-24T21:30:00Z');
const at = (t) => new Date(BASE + t * 1000).toISOString();

export const CLIPS = {
  section3: {
    duration: 24,
    route: (t) => (t < 19.6 ? '' : 'leaderboard'),
    // Keep the leaderboard rows above the callout box (and the captions): [start, end, px].
    pageScroll: [19.6, 19.95, 225],
    // Data beats (seconds).
    managerMessage: 2.5,
    developDispatch: 3.5,
    developerReport: 8.0,
    evaluateDispatch: 8.8,
    evaluatorResult: 12.2,
    judgeVerdict: 15.2,
    // UI beats.
    openDrawer: 1.25,
    closeDrawer: 17.5,
    drawerSlide: 0.45,
    // Cursor keyframes: [time, target, click?]. A target is [x, y] in CSS px of the 1600x900
    // viewport or a named element resolved from the live page: card:<id>, tab:<view>, close, node:<id>.
    cursor: [
      [0.0, [1250, 700]],
      [0.25, [1250, 700]],
      [1.05, 'card:cuopt'],
      [1.25, 'card:cuopt', 'click'],
      [2.3, [1460, 860]],
      [16.7, [1460, 860]],
      [17.35, 'close', 'click'],
      [18.5, [1250, 420]],
      [19.25, 'tab:leaderboard'],
      [19.45, 'tab:leaderboard', 'click'],
      [20.6, [1300, 600]],
      [24.0, [1320, 620]],
    ],
  },
  // The example solutions that ship with the blueprint: their lineage on the intro sentence, the
  // leaderboard row by row as each solution is described, then the Metrics tab's cost curve.
  section4: {
    duration: 44.5,
    route: (t) => (t < 7.5 ? 'lineage' : t < 35.4 ? 'leaderboard' : 'metric-evolution'),
    // Keep what the narration points at above the callout box and the captions.
    lineageBand: [20, 450],                 // fit the lineage into this band of its container (CSS px)
    pageScroll: [7.7, 8.5, 240],            // scroll the leaderboard rows up: [start, end, px]
    // Leaderboard rows highlighted in turn: [from, to, experiment].
    highlights: [[8.6, 16.6, 'baseline'], [16.6, 22.7, 'tuned'], [22.7, 35.4, 'cuopt']],
    // Metrics tab: hover the RL ranking row so the Dashboard highlights its point: [from, to, experiment].
    metricHover: [36.15, 40.6, 'rl'],
    // Cursor targets also include row:<key>, cost:<key>, fill:<key> (leaderboard) and rank:<key> (Metrics).
    // A keyframe right after a route change must be a fixed point: targets resolve when their segment starts.
    cursor: [
      [0.0, [1330, 560]],
      [3.6, [1330, 560]],
      [4.6, 'node:baseline'],
      [5.1, 'node:baseline'],
      [6.5, 'node:rl'],
      [6.8, 'node:rl'],
      [7.2, 'tab:leaderboard'],
      [7.35, 'tab:leaderboard', 'click'],
      [8.6, [700, 420]],
      [9.3, 'row:baseline'],
      [13.6, 'row:baseline'],
      [14.3, 'cost:baseline'],
      [16.5, 'cost:baseline'],
      [17.2, 'row:tuned'],
      [20.0, 'row:tuned'],
      [20.6, 'cost:tuned'],
      [22.6, 'cost:tuned'],
      [23.3, 'row:cuopt'],
      [29.9, 'row:cuopt'],
      [30.4, 'cost:cuopt'],
      [31.7, 'cost:cuopt'],
      [32.3, 'fill:cuopt'],
      [34.5, 'fill:cuopt'],
      [35.1, 'tab:metric-evolution'],
      [35.25, 'tab:metric-evolution', 'click'],
      [35.6, [1150, 300]],
      [36.2, 'rank:rl'],
      [40.6, 'rank:rl'],
      [41.4, [1180, 640]],
      [44.5, [1190, 650]],
    ],
  },
  section5: {
    duration: 22,
    route: (t) => (t < 11.8 ? '' : 'lineage'),
    createStart: 0.6,
    createEvery: 0.7,
    developStart: 5.0,
    developEvery: 0.8,
    evaluateAt: [9.4, 10.2],
    evaluateBranches: [0, 2],
    // Slow scroll down the board to show more running experiments: [start, end, pixels], or null.
    boardScroll: null,
    openDrawer: 17.3,
    drawerSlide: 0.45,
    lineageZoom: [12.3, 16.3],
    lineageZoomFactor: 1.9,
    cursor: [
      [0.0, [1250, 640]],
      [10.3, [1250, 640]],
      [11.1, 'tab:lineage'],
      [11.6, 'tab:lineage', 'click'],
      [12.6, [1300, 720]],
      [16.4, [1300, 720]],
      [17.1, 'node:focus'],
      [17.3, 'node:focus', 'click'],
      [18.3, [1460, 860]],
      [22.0, [1470, 865]],
    ],
  },
};

// Text that must never reach the screen, and what replaces it.
const SUBSTITUTIONS = [
  [/evaluation\/evaluate_inventory_lab\.py/g, 'evaluation/evaluate_policy.py'],
  [/"evaluator": "inventory-lab"/g, '"evaluator": "simulator"'],
  [/Inventory Lab/g, 'The simulator'],
  [/inventory[-_ ]lab/gi, 'simulator'],
];
export const substitutionLog = new Map();
function sanitize(text) {
  if (typeof text !== 'string') return text;
  let out = text;
  for (const [pattern, replacement] of SUBSTITUTIONS) {
    out = out.replace(pattern, (match) => {
      const key = `${match} -> ${replacement}`;
      substitutionLog.set(key, (substitutionLog.get(key) ?? 0) + 1);
      return replacement;
    });
  }
  return out;
}
const readText = (rel) => {
  try { return sanitize(fs.readFileSync(path.join(EXAMPLES, rel), 'utf8')); } catch { return null; }
};
// The Dashboard renders only evaluator messages as markdown and shows every other message as
// literal text, so strip bold markers, link syntax and backticks from those (wording unchanged).
function plainText(text) {
  if (typeof text !== 'string') return text;
  return text
    .replace(/\*\*(.+?)\*\*/gs, '$1')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/`([^`]+)`/g, '$1');
}
const displayText = (author, text) => (author === 'evaluator' ? text : plainText(text));

// ------------------------------------------------------------ real records
const REAL = Object.fromEntries(
  fs.readdirSync(path.join(EXAMPLES, '.arena/experiments'))
    .filter((f) => f.endsWith('.json'))
    .map((f) => {
      const e = JSON.parse(fs.readFileSync(path.join(EXAMPLES, '.arena/experiments', f), 'utf8'));
      e.messages = e.messages.map((m) => ({ ...m, content: displayText(m.author, sanitize(m.content)) }));
      e.plan_markdown = readText(e.plan_md_path);
      e.report_markdown = readText(e.report_md_path);
      return [e.id, e];
    }),
);
export const IDS = {
  baseline: 'experiment-62612b8b-d42f-4f9f-9cc5-e93b639c1b73',
  tuned: 'experiment-841c1418-8d23-47ad-89de-0c7e51722979',
  cuopt: 'experiment-e5e6a0ac-84ad-4000-b2f1-230c2b71bd61',
  rl: 'experiment-646d4d09-732d-49aa-8770-730c9d8ff3e6',
};
const realMessage = (key, author) => REAL[IDS[key]].messages.find((m) => m.author === author);

// Metric catalog with the short labels used in the project's own Dashboard screenshot.
export const DEFINITIONS = [
  { key: 'mean_total_cost', label: 'Mean total cost', format: 'number', minimum: 0, direction: 'minimize', display_order: 0, leaderboard_priority: 1 },
  { key: 'mean_fill_rate_percentage', label: 'Fill rate', format: 'percentage', minimum: 0, maximum: 100, direction: 'maximize', display_order: 1, leaderboard_priority: 2 },
  { key: 'mean_service_level_percentage', label: 'Service level', format: 'percentage', minimum: 0, maximum: 100, direction: 'maximize', display_order: 2, leaderboard_priority: 3 },
  { key: 'total_cost_std', label: 'Cost std', format: 'number', minimum: 0, direction: 'minimize', display_order: 3 },
  { key: 'cvar_95_total_cost', label: 'CVaR 95', format: 'number', minimum: 0, direction: 'minimize', display_order: 4 },
].map((d) => ({ description: null, unit: null, maximum: null, leaderboard_priority: null, ...d }));

export const STATUSES = [
  ['DRAFT', 'Plan the experiment goal, approach, evaluation criteria, and expected artifacts.', 'neutral', false],
  ['DEVELOP', 'Implement or train the approach described by the experiment plan.', 'warning', false],
  ['EVALUATE', 'Evaluate the frozen candidate with the configured runner and persist its results.', 'info', false],
  ['SUCCESS', 'Terminal state: the experiment goal was met and the final report is written.', 'success', true],
  ['FAIL', 'Terminal state: the experiment goal was not met and the final report is written.', 'danger', true],
].map(([status, description, tone, terminal]) => ({
  status, label: status.charAt(0) + status.slice(1).toLowerCase(), description, tone, terminal,
  subagent: null, requires_evaluation: false, clears_results: false, resets_counters: false,
  ...{
    DRAFT: { clears_results: true, resets_counters: true },
    DEVELOP: { subagent: 'developer', clears_results: true },
    EVALUATE: { subagent: 'evaluator', clears_results: true },
    SUCCESS: { requires_evaluation: true },
  }[status],
}));

// --------------------------------------------------------------- builders
function record(e, overrides = {}) {
  return {
    exp: {
      id: e.id, name: e.name, status: e.status, created_at: e.created_at, updated_at: e.updated_at,
      parent_id: e.parent_id ?? null, plan_md_path: e.plan_md_path ?? null, src_dir_path: e.src_dir_path ?? null,
      run_dir_path: e.run_dir_path ?? null, report_md_path: e.report_md_path ?? null,
      metrics: { ...(e.metrics ?? {}) }, evaluation: null,
    },
    messages: [...(e.messages ?? [])],
    jobs: [],
    flags: { is_running: false, is_judging: false },
    plan_markdown: e.plan_markdown ?? null,
    report_markdown: e.report_markdown ?? null,
    ...overrides,
  };
}

function job(runId, role, experimentId, status, t) {
  return {
    subagent: role, thread_id: `thread-${runId.slice(-12)}`, run_id: runId, status,
    created_at: at(t), updated_at: at(t), started_at: at(t), finished_at: null,
    submission_started: true, prompt: '', messages: [], response: null,
    launch_metadata: { experiment_id: experimentId, experiment_job_role: role },
    parent_run_id: null, resolution_run_id: null, remote_job_id: null, response_path: null,
  };
}

function message(author, content, t, id) {
  return { id: id ?? `message-${author}-${Math.round(t * 1000)}`, author, content: displayText(author, content), created_at: at(t), run_id: null };
}

function setStatus(r, status, t) { r.exp.status = status; r.exp.updated_at = at(t); }
function finishJobs(r, t) {
  for (const j of r.jobs) if (j.status === 'RUNNING') { j.status = 'DONE'; j.finished_at = at(t); j.updated_at = at(t); }
}

// ------------------------------------------------------------ section 3
// Live replay of the real cuOpt experiment: goal, plan and dispatch, the developer's
// report, the verifier's evaluation, the judge's verdict. All agent text is the recorded text.
const CUOPT_GOAL = 'branch from the tuned (s,S) thresholds and try a daily cuOpt LP across all routes and shared dispatch pools. '
  + 'goal: mean total cost at least 10% below the tuned parent (<= 19,463,663 CU) without giving up fill rate.';
const CUOPT_PLAN = 'Plan recorded. Each day, solve one linear program with NVIDIA cuOpt over every eligible route and shared '
  + 'dispatch pool, with the tuned policy as a fallback. Success: mean total cost at least 10% below the tuned parent on the '
  + 'verifier\'s fixed protocol. Dispatching a developer agent.';

function section3Events() {
  const c = CLIPS.section3;
  const id = IDS.cuopt;
  const devRun = 'subagent-run-bf9f024b-61d5-4039-af3d-bf17c9205a6d';
  const evalRun = 'subagent-run-acc3b96a-1c65-4f41-8b67-aada57da7860';
  return {
    initial() {
      const cuopt = record(REAL[id], { messages: [message('user', CUOPT_GOAL, -95)], plan_markdown: REAL[id].plan_markdown, report_markdown: null });
      cuopt.exp.status = 'DRAFT';
      cuopt.exp.metrics = {};
      cuopt.exp.created_at = at(-120);
      cuopt.exp.updated_at = at(-95);
      return { order: [IDS.baseline, IDS.tuned, id], records: { [IDS.baseline]: record(REAL[IDS.baseline]), [IDS.tuned]: record(REAL[IDS.tuned]), [id]: cuopt } };
    },
    events: [
      [c.managerMessage, (s, t) => { s.records[id].messages.push(message('manager', CUOPT_PLAN, t)); s.records[id].exp.updated_at = at(t); }],
      [c.developDispatch, (s, t) => { const r = s.records[id]; setStatus(r, 'DEVELOP', t); r.jobs.push(job(devRun, 'developer', id, 'RUNNING', t)); r.flags.is_running = true; }],
      [c.developerReport, (s, t) => { const r = s.records[id]; finishJobs(r, t); r.flags.is_running = false; r.messages.push(message('developer', realMessage('cuopt', 'developer').content, t)); r.report_markdown = REAL[id].report_markdown; r.exp.updated_at = at(t); }],
      [c.evaluateDispatch, (s, t) => { const r = s.records[id]; setStatus(r, 'EVALUATE', t); r.jobs.push(job(evalRun, 'evaluator', id, 'RUNNING', t)); r.flags.is_running = true; }],
      [c.evaluatorResult, (s, t) => { const r = s.records[id]; finishJobs(r, t); r.flags.is_running = false; r.flags.is_judging = true; r.messages.push(message('evaluator', realMessage('cuopt', 'evaluator').content, t)); r.exp.updated_at = at(t); }],
      [c.judgeVerdict, (s, t) => { const r = s.records[id]; r.flags.is_judging = false; r.messages.push(message('judge', realMessage('cuopt', 'judge').content, t)); r.exp.metrics = { ...REAL[id].metrics }; setStatus(r, 'SUCCESS', t); }],
    ],
  };
}

// ------------------------------------------------------------ section 5
// Made-up branches from the best result so far, running at once. None finishes and none has results.
// More ideas to swap in: Cross-region rebalancing heuristic, Alternate-supplier trigger tuning,
// Weekly capacity calendar lookahead, Imitation learning from cuOpt decisions, Per-class reward shaping,
// Rolling-horizon LP with stochastic lead times, Ensemble of PPO with an LP fallback.
const BRANCH_NAMES = [
  'PPO refinement with a demand-spike curriculum',
  'Risk-averse PPO with a CVaR objective',
  'Class-specific safety buffers on the RL policy',
  'cuOpt warm start for PPO actions',
];
function seededHex(seed) {
  let a = seed >>> 0;
  return (n) => {
    let s = '';
    for (let i = 0; i < n; i++) {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      s += (((t ^ (t >>> 14)) >>> 0) % 16).toString(16);
    }
    return s;
  };
}
const hex = seededHex(20261124);
export const BRANCHES = BRANCH_NAMES.map((name) => ({
  id: `experiment-${hex(8)}-${hex(4)}-4${hex(3)}-a${hex(3)}-${hex(12)}`,
  name,
  run: `subagent-run-${hex(8)}-${hex(4)}-4${hex(3)}-b${hex(3)}-${hex(12)}`,
  evalRun: `subagent-run-${hex(8)}-${hex(4)}-4${hex(3)}-9${hex(3)}-${hex(12)}`,
}));
export const FOCUS_BRANCH = 1; // the branch whose conversation opens at the end
const branchDispatch = (name) => `Branched from the PPO refinement, the best result so far. Idea: ${name}. `
  + 'Success means a lower mean total cost than the parent on the same verifier protocol. Dispatching a developer agent.';

function section5Events() {
  const c = CLIPS.section5;
  const events = [];
  BRANCHES.forEach((b, i) => {
    const tCreate = c.createStart + i * c.createEvery;
    events.push([tCreate, (s, t) => {
      const r = record({
        id: b.id, name: b.name, status: 'DRAFT', created_at: at(t), updated_at: at(t), parent_id: IDS.rl,
        plan_md_path: `plans/${b.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')}.md`, metrics: {},
      });
      r.messages.push(message('manager', branchDispatch(b.name), t));
      s.records[b.id] = r;
      s.order.push(b.id);
    }]);
    const tDevelop = c.developStart + i * c.developEvery;
    events.push([tDevelop, (s, t) => {
      const r = s.records[b.id];
      setStatus(r, 'DEVELOP', t);
      r.jobs.push(job(b.run, 'developer', b.id, 'RUNNING', t));
      r.flags.is_running = true;
    }]);
  });
  c.evaluateAt.forEach((tEval, i) => {
    const b = BRANCHES[c.evaluateBranches[i]];
    events.push([tEval, (s, t) => {
      const r = s.records[b.id];
      finishJobs(r, t);
      setStatus(r, 'EVALUATE', t);
      r.jobs.push(job(b.evalRun, 'evaluator', b.id, 'RUNNING', t));
      r.flags.is_running = true;
    }]);
  });
  return {
    initial() {
      const rl = record(REAL[IDS.rl]);
      rl.exp.updated_at = at(-300);
      return {
        order: [IDS.baseline, IDS.tuned, IDS.cuopt, IDS.rl],
        records: {
          [IDS.baseline]: record(REAL[IDS.baseline]), [IDS.tuned]: record(REAL[IDS.tuned]),
          [IDS.cuopt]: record(REAL[IDS.cuopt]), [IDS.rl]: rl,
        },
      };
    },
    events,
  };
}

// ------------------------------------------------------------ section 4
// The example solutions that ship with the blueprint, all finished, with their recorded results.
function section4Events() {
  return {
    initial() {
      const keys = ['baseline', 'tuned', 'cuopt', 'rl'];
      return { order: keys.map((k) => IDS[k]), records: Object.fromEntries(keys.map((k) => [IDS[k], record(REAL[IDS[k]])])) };
    },
    events: [],
  };
}

const SCRIPTS = { section3: section3Events(), section4: section4Events(), section5: section5Events() };
for (const script of Object.values(SCRIPTS)) script.events.sort((a, b) => a[0] - b[0]);

/** Number of data events applied by time t; the recorder refreshes when it changes. */
export function versionAt(clip, t) {
  return SCRIPTS[clip].events.filter(([te]) => te <= t).length;
}

/** Full backend state at time t. */
export function stateAt(clip, t) {
  const script = SCRIPTS[clip];
  const s = script.initial();
  for (const [te, apply] of script.events) if (te <= t) apply(s, te);
  return s;
}

// ------------------------------------------------------------ API views
export function summary(r) {
  return { ...r.exp, messages: r.messages, is_running: r.flags.is_running, is_judging: r.flags.is_judging, is_blocked: false, is_awaiting_approval: false };
}

export function api(clip, t, pathname) {
  const s = stateAt(clip, t);
  if (pathname === '/api/experiment-metrics') return DEFINITIONS;
  if (pathname === '/api/experiment-statuses') return STATUSES;
  if (pathname === '/api/experiments') return s.order.map((id) => summary(s.records[id]));
  let m = pathname.match(/^\/api\/experiments\/([^/]+)$/);
  if (m) {
    const r = s.records[decodeURIComponent(m[1])];
    if (!r) return null;
    return {
      experiment: summary(r),
      messages: r.messages,
      developer_jobs: r.jobs.filter((j) => j.launch_metadata.experiment_job_role === 'developer'),
      evaluator_jobs: r.jobs.filter((j) => j.launch_metadata.experiment_job_role === 'evaluator'),
      blocked_judge_items: [],
      plan_markdown: r.plan_markdown,
      report_markdown: r.report_markdown,
    };
  }
  m = pathname.match(/^\/api\/subagent-jobs\/([^/]+)$/);
  if (m) {
    for (const r of Object.values(s.records)) {
      const j = r.jobs.find((x) => x.run_id === decodeURIComponent(m[1]));
      if (j) return { job: j, judge: null, activity: [], pending_permissions: [] };
    }
    return null;
  }
  if (/^\/api\/subagent-jobs\/[^/]+\/activity$/.test(pathname)) return [];
  return null;
}
