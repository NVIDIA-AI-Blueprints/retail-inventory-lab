// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Judge column, stage blocks and retries, pending-review metrics, Arena notices, and live steering. */

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { inspect } = require("node:util");
const vm = require("node:vm");
const metrics = require("../inventory_arena/services/api/static/metrics.js");

const staticDirectory = path.join(__dirname, "../inventory_arena/services/api/static");
const source = fs.readFileSync(path.join(staticDirectory, "dashboard.js"), "utf8");
const boardRules = vm.createContext({ setTimeout });
vm.runInContext(
  fs.readFileSync(path.join(staticDirectory, "board.js"), "utf8").replace(/\bexport\s+/g, ""),
  boardRules,
);

function between(start, end) {
  const from = source.indexOf(start);
  const to = source.indexOf(end, from);
  assert.ok(from >= 0 && to > from, `${start} precedes ${end}`);
  return source.slice(from, to);
}

// Everything the board, leaderboard, experiment drawer, job dialog, and event stream need.
const dashboardSource = [
  between("const REFRESH_EVENTS = [", "const state = {"),
  between("const TONE_CLASSES = {", "const APP_BASE_URL"),
  between("function toneClass(", "function metricMarkup("),
  between("function metricMarkup(", "function buildLineageHierarchy("),
  between("function emptyState(", "function renderCurrentView("),
  between("function renderMarkdown(", "function renderArtifactActions("),
  between("function jobRoleLabel(", "async function moveExperiment("),
  between("async function resolvePermission(", "function showEarlierJobActivity("),
  between("function showBlockedToast(", "function appUrl("),
].join("\n");

/* A small DOM: markup is parsed into elements so delegated handlers, focus, and form controls behave as in a browser. */

const VOID_TAGS = new Set(["area", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"]);
const ENTITIES = { amp: "&", lt: "<", gt: ">", quot: '"', "#39": "'" };
const decode = (text) => text.replace(/&(amp|lt|gt|quot|#39);/g, (_, name) => ENTITIES[name]);
const encodeText = (text) => text.replace(/[&<>]/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[character]);

class FakeText {
  constructor(data) {
    this.data = data;
    this.parentNode = null;
  }

  get textContent() { return this.data; }

  get outerHTML() { return encodeText(this.data); }

  [inspect.custom]() { return `#text ${JSON.stringify(this.data)}`; }
}

function splitSelectorList(selector) {
  const parts = [];
  let current = "";
  let quoted = false;
  for (let index = 0; index < selector.length; index++) {
    const character = selector[index];
    if (character === "\\") {
      current += character + selector[++index];
      continue;
    }
    if (character === '"') quoted = !quoted;
    if (character === "," && !quoted) {
      parts.push(current.trim());
      current = "";
      continue;
    }
    current += character;
  }
  parts.push(current.trim());
  return parts;
}

function parseCompound(selector) {
  const compound = { tag: null, id: null, classes: [], attributes: [] };
  const pattern = /([a-zA-Z][\w-]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:="((?:[^"\\]|\\.)*)")?\]/y;
  let index = 0;
  while (index < selector.length) {
    pattern.lastIndex = index;
    const match = pattern.exec(selector);
    assert.ok(match, `The test DOM supports selector ${selector}`);
    const [, tag, id, className, attribute, value] = match;
    if (tag) compound.tag = tag.toUpperCase();
    else if (id) compound.id = id;
    else if (className) compound.classes.push(className);
    else compound.attributes.push([attribute, value === undefined ? undefined : value.replace(/\\(.)/g, "$1")]);
    index = pattern.lastIndex;
  }
  return compound;
}

/** Split a selector on descendant combinators, outside attribute values. */
function parseComplex(selector) {
  const compounds = [];
  let current = "";
  let quoted = false;
  for (let index = 0; index < selector.length; index++) {
    const character = selector[index];
    if (character === "\\") {
      current += character + selector[++index];
      continue;
    }
    if (character === '"') quoted = !quoted;
    if (/\s/.test(character) && !quoted) {
      if (current) compounds.push(parseCompound(current));
      current = "";
      continue;
    }
    current += character;
  }
  if (current) compounds.push(parseCompound(current));
  return compounds;
}

function matchesCompound(element, { tag, id, classes, attributes }) {
  if (tag && element.tagName !== tag) return false;
  if (id && element.getAttribute("id") !== id) return false;
  const names = element.className.split(/\s+/);
  if (!classes.every((name) => names.includes(name))) return false;
  return attributes.every(([name, value]) => element.hasAttribute(name)
    && (value === undefined || element.getAttribute(name) === value));
}

function matchesComplex(element, compounds) {
  if (!matchesCompound(element, compounds.at(-1))) return false;
  let ancestor = element.parentNode;
  for (let index = compounds.length - 2; index >= 0; index--) {
    while (ancestor instanceof FakeElement && !matchesCompound(ancestor, compounds[index])) ancestor = ancestor.parentNode;
    if (!(ancestor instanceof FakeElement)) return false;
    ancestor = ancestor.parentNode;
  }
  return true;
}

class FakeElement {
  constructor(document, tagName, attributes = []) {
    this.ownerDocument = document;
    this.tagName = tagName.toUpperCase();
    this.attributeMap = new Map(attributes);
    this.childNodes = [];
    this.parentNode = null;
    this.listeners = {};
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 0;
    this.selectionStart = 0;
    this.selectionEnd = 0;
    // The exact markup assigned last, for checks on escaping.
    this.rawHTML = "";
  }

  get parentElement() { return this.parentNode; }

  get children() { return this.childNodes.filter((node) => node instanceof FakeElement); }

  get lastElementChild() { return this.children.at(-1) ?? null; }

  getAttribute(name) { return this.attributeMap.has(name) ? this.attributeMap.get(name) : null; }

  setAttribute(name, value) { this.attributeMap.set(name, String(value)); }

  removeAttribute(name) { this.attributeMap.delete(name); }

  hasAttribute(name) { return this.attributeMap.has(name); }

  get className() { return this.getAttribute("class") ?? ""; }

  set className(value) { this.setAttribute("class", value); }

  get disabled() { return this.hasAttribute("disabled"); }

  set disabled(value) {
    if (!value) {
      this.removeAttribute("disabled");
      return;
    }
    this.setAttribute("disabled", "");
    // A control that becomes disabled loses focus, as in a browser.
    if (this.ownerDocument.activeElement === this) this.ownerDocument.activeElement = this.ownerDocument.body;
  }

  get hidden() { return this.hasAttribute("hidden"); }

  set hidden(value) {
    if (value) this.setAttribute("hidden", "");
    else this.removeAttribute("hidden");
  }

  get dataset() {
    const element = this;
    const attribute = (key) => `data-${key.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)}`;
    return new Proxy({}, {
      get: (_target, key) => (typeof key === "string" ? element.getAttribute(attribute(key)) ?? undefined : undefined),
      set: (_target, key, value) => {
        element.setAttribute(attribute(key), value);
        return true;
      },
      has: (_target, key) => typeof key === "string" && element.hasAttribute(attribute(key)),
    });
  }

  get value() {
    return this.tagName === "TEXTAREA" ? this.currentValue ?? this.textContent : this.getAttribute("value") ?? "";
  }

  set value(value) { this.currentValue = String(value); }

  get textContent() { return this.childNodes.map((node) => node.textContent).join(""); }

  set textContent(value) {
    const text = String(value);
    this.replaceChildren(...(text ? [new FakeText(text)] : []));
  }

  get innerHTML() { return this.childNodes.map((node) => node.outerHTML).join(""); }

  set innerHTML(html) {
    this.rawHTML = html;
    this.replaceChildren(...parseHtml(this.ownerDocument, html));
  }

  get outerHTML() {
    const attributes = [...this.attributeMap]
      .map(([name, value]) => (value === "" ? ` ${name}` : ` ${name}="${encodeText(value).replace(/"/g, "&quot;")}"`))
      .join("");
    const tag = this.tagName.toLowerCase();
    return VOID_TAGS.has(tag) ? `<${tag}${attributes}>` : `<${tag}${attributes}>${this.innerHTML}</${tag}>`;
  }

  get elements() { return this.querySelectorAll("textarea, button, input, select"); }

  replaceChildren(...nodes) {
    const active = this.ownerDocument.activeElement;
    const removesFocus = active !== this && this.contains(active);
    for (const node of this.childNodes) node.parentNode = null;
    this.childNodes = [];
    this.append(...nodes);
    // Removing the focused element moves focus to the body, as in a browser.
    if (removesFocus) this.ownerDocument.activeElement = this.ownerDocument.body;
  }

  append(...nodes) {
    for (const node of nodes) {
      node.parentNode?.removeChild(node);
      node.parentNode = this;
      this.childNodes.push(node);
    }
  }

  prepend(node) {
    node.parentNode?.removeChild(node);
    node.parentNode = this;
    this.childNodes.unshift(node);
  }

  removeChild(node) {
    this.childNodes = this.childNodes.filter((child) => child !== node);
    node.parentNode = null;
  }

  remove() { this.parentNode?.removeChild(this); }

  contains(node) {
    for (let current = node; current; current = current.parentNode) if (current === this) return true;
    return false;
  }

  matches(selector) {
    return splitSelectorList(selector).some((part) => matchesComplex(this, parseComplex(part)));
  }

  closest(selector) {
    for (let current = this; current instanceof FakeElement; current = current.parentNode) {
      if (current.matches(selector)) return current;
    }
    return null;
  }

  querySelectorAll(selector) {
    const found = [];
    const visit = (element) => {
      for (const child of element.children) {
        if (child.matches(selector)) found.push(child);
        visit(child);
      }
    };
    visit(this);
    return found;
  }

  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }

  focus() {
    if (!this.disabled) this.ownerDocument.activeElement = this;
  }

  setSelectionRange(start, end) {
    this.selectionStart = Math.min(start, this.value.length);
    this.selectionEnd = Math.min(end, this.value.length);
  }

  getBoundingClientRect() { return { top: 0, bottom: 0 }; }

  addEventListener(type, listener) { (this.listeners[type] ??= []).push(listener); }

  // Assertion messages describe the element, not the whole connected document.
  [inspect.custom]() {
    const attributes = [...this.attributeMap].map(([name, value]) => (value ? `${name}="${value}"` : name));
    return `<${[this.tagName.toLowerCase(), ...attributes].join(" ")}>`;
  }
}

function parseHtml(document, html) {
  const root = new FakeElement(document, "#fragment");
  const stack = [root];
  const token = /<\/([a-zA-Z][\w-]*)\s*>|<([a-zA-Z][\w-]*)((?:\s+[^\s"'>/=]+(?:\s*=\s*"[^"]*")?)*)\s*(\/?)>|([^<]+)/g;
  let consumed = 0;
  for (const match of html.matchAll(token)) {
    assert.equal(match.index, consumed, `Well-formed markup near: ${html.slice(consumed, consumed + 80)}`);
    consumed = match.index + match[0].length;
    const [, closing, opening, attributeText, selfClosing, text] = match;
    const parent = stack.at(-1);
    if (text !== undefined) {
      parent.append(new FakeText(decode(text)));
    } else if (opening) {
      const attributes = [...attributeText.matchAll(/([^\s"'>/=]+)(?:\s*=\s*"([^"]*)")?/g)]
        .map(([, name, value = ""]) => [name.toLowerCase(), decode(value)]);
      const element = new FakeElement(document, opening, attributes);
      parent.append(element);
      if (!selfClosing && !VOID_TAGS.has(opening.toLowerCase())) stack.push(element);
    } else {
      const index = stack.findLastIndex((element) => element.tagName === closing.toUpperCase());
      assert.ok(index > 0, `Matching <${closing}> for its closing tag`);
      stack.length = index;
    }
  }
  assert.equal(consumed, html.length, `Well-formed markup near: ${html.slice(consumed, consumed + 80)}`);
  assert.equal(stack.length, 1, `Closed <${stack.at(-1).tagName.toLowerCase()}>`);
  return [...root.childNodes];
}

class FakeDocument {
  constructor() {
    this.body = new FakeElement(this, "body");
    this.activeElement = this.body;
  }

  createElement(tagName) { return new FakeElement(this, tagName); }

  querySelector(selector) { return this.body.querySelector(selector); }

  [inspect.custom]() { return "#document"; }
}

/** Deliver an event to the listeners registered on one element, as a delegated handler receives it. */
function fire(element, type, target = element, fields = {}) {
  const event = {
    type,
    target,
    defaultPrevented: false,
    preventDefault() { this.defaultPrevented = true; },
    stopPropagation() {},
    stopImmediatePropagation() {},
    ...fields,
  };
  for (const listener of element.listeners[type] ?? []) listener(event);
  return event;
}

async function settle(rounds = 10) {
  for (let index = 0; index < rounds; index++) await new Promise((resolve) => setImmediate(resolve));
}

const clone = (value) => (value === undefined ? undefined : JSON.parse(JSON.stringify(value)));

/* Records shaped like the Arena REST contract. */

const STATUSES = [
  ["DRAFT", "neutral"], ["DEVELOP", "warning"], ["EVALUATE", "info"], ["JUDGE", "info"],
  ["SUCCESS", "success"], ["FAIL", "danger"],
].map(([status, tone]) => ({
  status,
  label: status.charAt(0) + status.slice(1).toLowerCase(),
  description: `Experiments in ${status}`,
  terminal: ["SUCCESS", "FAIL"].includes(status),
  tone,
}));

const REWARD = {
  key: "reward", label: "Reward", format: "number", direction: "maximize",
  display_order: 0, leaderboard_priority: 1, unit: "points",
};

const EXPERIMENT_ID = "experiment/a b";
const RUN_ID = "run/1";

function experimentRecord(fields = {}) {
  return {
    id: EXPERIMENT_ID,
    name: "Candidate policy",
    status: "JUDGE",
    created_at: "2026-11-20T00:00:00Z",
    updated_at: "2026-11-20T00:05:00Z",
    metrics: {},
    provisional_metrics: {},
    block: null,
    is_running: false,
    is_judging: false,
    is_blocked: false,
    is_awaiting_approval: false,
    current_run_id: null,
    evaluation_send_backs: 0,
    review_send_backs: 0,
    judge_reruns: 0,
    judge_action: null,
    messages: [],
    ...fields,
  };
}

function blockRecord(stage, role, fields = {}) {
  return { stage, reason: "The run failed.", retry_role: role, created_at: "2026-11-20T00:06:00Z", ...fields };
}

function activityRecord(experiment, fields = {}) {
  return {
    experiment,
    messages: [{
      id: "arena-1", author: "arena", content: "Arena sent the experiment back to the developer.",
      created_at: "2026-11-20T00:04:00Z", run_id: null,
    }],
    developer_jobs: [],
    evaluator_jobs: [],
    plan_markdown: null,
    report_markdown: null,
    ...fields,
  };
}

function jobRecord({ role = "developer", ...fields } = {}) {
  return {
    subagent: role,
    thread_id: "thread-1",
    run_id: RUN_ID,
    status: "RUNNING",
    created_at: "2026-11-20T00:01:00Z",
    updated_at: "2026-11-20T00:01:00Z",
    started_at: "2026-11-20T00:01:01Z",
    finished_at: null,
    prompt: "Review the evaluated candidate.",
    messages: [],
    response: null,
    launch_metadata: { experiment_id: EXPERIMENT_ID, experiment_job_role: role },
    steering: [],
    ...fields,
  };
}

function deliveryRecord(fields = {}) {
  return {
    message_id: "message-1",
    content: "Check the holdout seeds.",
    outcome: "injected",
    reason: null,
    connection_generation: 1,
    created_at: "2026-11-20T00:02:00Z",
    updated_at: "2026-11-20T00:02:01Z",
    ...fields,
  };
}

const SUPPORTED = { supported: true, connection_generation: 1, reason: null };

function harness({ experiments = [], definitions = [REWARD] } = {}) {
  const document = new FakeDocument();
  const element = (tag, id) => {
    const node = new FakeElement(document, tag, [["id", id]]);
    document.body.append(node);
    return node;
  };
  const view = {
    document,
    board: element("div", "kanban-board"),
    leaderboardView: element("section", "leaderboard-view"),
    detailContent: element("div", "detail-content"),
    detailDrawer: element("wa-drawer", "experiment-detail"),
    jobContent: element("div", "job-content"),
    jobDialog: element("wa-dialog", "job-detail"),
    toastRegion: element("div", "toast-region"),
    server: { experiments, activities: {}, jobs: {}, handlers: {} },
    requests: [],
    confirmations: [],
    confirmAnswer: true,
    refreshes: 0,
    scheduledRefreshes: 0,
    eventSources: [],
  };
  view.detailDrawer.open = false;
  view.jobDialog.open = false;
  let messageIds = 0;
  view.state = {
    view: "kanban",
    definitions,
    statuses: STATUSES,
    experiments: clone(experiments),
    selectedExperimentId: null,
    selectedActivity: null,
    selectedJobId: null,
    selectedJobDetail: null,
    selectedJobActivity: [],
    selectedJobActivityHistory: null,
    collapsedStatuses: new Set(),
    leaderboardSortKey: "rank",
    leaderboardSortDirection: "asc",
    movingExperimentId: null,
    conversationDrafts: {},
    expandedConversationMessages: new Set(),
    submittingMessageFor: null,
    retryingExperimentId: null,
    retryFeedback: null,
    steeringDrafts: {},
    steeringFeedback: {},
    submittingSteeringFor: null,
  };
  const context = vm.createContext({
    state: view.state,
    metrics,
    escapeHtml: metrics.escapeHtml,
    formatDate: (value) => `on ${value}`,
    relativeTime: () => "just now",
    appUrl: (suffix) => new URL(suffix, "http://dashboard.test/proxy/8081/"),
    CSS: { escape: (value) => String(value).replace(/["\\]/g, "\\$&") },
    document,
    window: { setTimeout: () => 0, clearTimeout() {} },
    getComputedStyle: () => ({ lineHeight: "20px" }),
    customElements: { whenDefined: async () => {} },
    crypto: { randomUUID: () => `message-id-${++messageIds}` },
    board: view.board,
    boardFeedback: element("p", "board-feedback"),
    boardControls: null,
    leaderboardView: view.leaderboardView,
    detailContent: view.detailContent,
    detailDrawer: view.detailDrawer,
    jobContent: view.jobContent,
    jobDialog: view.jobDialog,
    toastRegion: view.toastRegion,
    connectionDot: {},
    connectionLabel: {},
    isDropStatus: boardRules.isDropStatus,
    canMoveExperiment: boardRules.canMoveExperiment,
    renderArtifactActions: () => "",
    confirmAction: async (title, message, actionLabel) => {
      view.confirmations.push({ title, message, actionLabel });
      return view.confirmAnswer;
    },
    scheduleRefresh: () => { view.scheduledRefreshes++; },
    EventSource: class {
      constructor(url) {
        this.url = String(url);
        this.listeners = {};
        view.eventSources.push(this);
      }

      addEventListener(type, listener) { (this.listeners[type] ??= []).push(listener); }
    },
    fetch: async (url, options = {}) => {
      const target = new URL(String(url));
      const request = {
        method: options.method ?? "GET",
        path: target.pathname.replace("/proxy/8081/", "/"),
        body: options.body === undefined ? undefined : JSON.parse(options.body),
      };
      view.requests.push(request);
      const route = `${request.method} ${request.path}`;
      let [status, payload] = [404, { detail: `Unexpected ${route}` }];
      if (view.server.handlers[route]) {
        [status, payload] = await view.server.handlers[route](request.body);
      } else if (request.method === "GET") {
        const [, kind, id] = /^\/api\/(experiments|subagent-jobs)\/([^/]+)$/.exec(request.path) ?? [];
        const record = kind === "experiments" ? view.server.activities[decodeURIComponent(id)]
          : kind ? view.server.jobs[decodeURIComponent(id)] : undefined;
        if (record) [status, payload] = [200, record];
      }
      return { ok: status >= 200 && status < 300, status, json: async () => clone(payload) };
    },
  });
  // Like the Dashboard refresh, this reloads the board and re-renders open details in place.
  context.refresh = async () => {
    view.refreshes++;
    view.state.experiments = clone(view.server.experiments);
    if (view.state.selectedExperimentId && view.detailDrawer.open) {
      await context.showExperimentDetail(view.state.selectedExperimentId, { preserveScroll: true });
    }
    if (view.state.selectedJobId && view.jobDialog.open) {
      await context.showJobDetail(view.state.selectedJobId, { preserveScroll: true });
    }
  };
  vm.runInContext(dashboardSource, context);
  view.context = context;
  view.mutations = () => view.requests.filter((request) => request.method !== "GET");
  view.steering = () => view.jobContent.querySelector("[data-steering-form]");
  view.field = () => view.jobContent.querySelector("[data-steering-message]");
  view.feedback = () => view.jobContent.querySelector("[data-steering-feedback]");
  view.deliveries = () => view.jobContent.querySelectorAll("[data-steering-message-id]").map((item) => ({
    id: item.dataset.steeringMessageId,
    label: item.querySelector("[data-steering-outcome-label]").textContent,
  }));
  view.type = (text) => {
    const field = view.field();
    field.value = text;
    fire(view.jobContent, "input", field);
  };
  /** Hold the next response for a route until the returned function delivers it. */
  view.hold = (route, response) => {
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    view.server.handlers[route] = async (body) => {
      await held;
      return response(body);
    };
    return release;
  };
  return view;
}

async function openExperiment(view, experiment, fields = {}) {
  view.server.activities[experiment.id] = activityRecord(experiment, fields);
  await view.context.showExperimentDetail(experiment.id);
  return view.server.activities[experiment.id];
}

/** Open a run's details; a null steering status omits the field. */
async function openJob(view, job, { steeringStatus = SUPPORTED, activity = [] } = {}) {
  view.server.jobs[job.run_id] = {
    job, activity, pending_permissions: [], ...(steeringStatus === null ? {} : { steering_status: steeringStatus }),
  };
  await view.context.showJobDetail(job.run_id);
  return view.server.jobs[job.run_id];
}

/** Answer steering requests like Arena: the delivery is saved on the job and returned. */
function answerSteering(view, runId, outcome, reason = null) {
  view.server.handlers[`POST /api/subagent-jobs/${encodeURIComponent(runId)}/steer`] = ({ content, message_id }) => {
    const delivery = deliveryRecord({ message_id, content, outcome, reason });
    const job = view.server.jobs[runId].job;
    job.steering = [...job.steering.filter((item) => item.message_id !== message_id), delivery];
    return [200, delivery];
  };
}

/* Board */

test("the Judge column follows Evaluation and never accepts a drop", () => {
  const view = harness({
    experiments: [
      experimentRecord({ id: "reviewing", is_judging: true, current_run_id: "judge-run" }),
      experimentRecord({ id: "developing", status: "DEVELOP", is_running: true }),
    ],
  });

  view.context.renderKanban();

  const columns = view.board.querySelectorAll("section");
  assert.deepEqual(columns.map((column) => column.querySelector("h2").textContent),
    ["Draft", "Develop", "Evaluate", "Judge", "Success", "Fail"]);
  assert.equal(columns[3].hasAttribute("data-drop-status"), false);
  assert.ok(columns[3].querySelector('[data-experiment-id="reviewing"]'));
  assert.deepEqual(view.board.querySelectorAll("[data-drop-status]").map((column) => column.dataset.dropStatus),
    ["DRAFT", "DEVELOP", "EVALUATE", "FAIL"]);
  assert.equal(boardRules.isDropStatus("JUDGE"), false);
  for (const status of STATUSES.map((item) => item.status)) {
    assert.equal(boardRules.canMoveExperiment({ status }, "JUDGE"), false, status);
  }
  // An experiment under review keeps its manual lifecycle moves.
  for (const target of ["DRAFT", "DEVELOP", "EVALUATE", "FAIL"]) {
    assert.equal(boardRules.canMoveExperiment({ status: "JUDGE" }, target), true, target);
  }
});

test("board cards spell out a blocked stage with its reason and a running review", () => {
  const reason = 'Evaluation output was altered <img src=x onerror="alert(1)">';
  const view = harness({
    experiments: [
      experimentRecord({ id: "blocked", is_blocked: true, block: blockRecord("JUDGE", "judge", { reason }) }),
      experimentRecord({ id: "reviewing", is_judging: true, is_running: true }),
      experimentRecord({ id: "approval", is_judging: true, is_awaiting_approval: true }),
      experimentRecord({ id: "idle", status: "DEVELOP" }),
    ],
  });

  view.context.renderKanban();

  const card = (id) => view.board.querySelector(`[data-experiment-id="${id}"]`);
  const blocked = card("blocked").querySelector("[data-card-blocked]");
  assert.equal(blocked.textContent, `Blocked in Judge: ${reason}`);
  assert.equal(blocked.getAttribute("title"), `Blocked in Judge: ${reason}`);
  const blockedLed = card("blocked").querySelector(".activity-led");
  assert.match(blockedLed.className, /activity-led--blocked/);
  // The visible text names the block, so the LED is not announced twice.
  assert.equal(blockedLed.getAttribute("aria-hidden"), "true");
  assert.equal(blockedLed.getAttribute("title"), `Blocked in Judge: ${reason}`);
  assert.equal(view.board.querySelectorAll("img").length, 0);
  assert.doesNotMatch(view.board.rawHTML, /<img/);

  assert.equal(card("reviewing").querySelector("[data-card-judging]").textContent, "Judge reviewing…");
  // A judge run can also count as running work; the review is what the LED reports.
  assert.match(card("reviewing").querySelector(".activity-led").className, /activity-led--judging/);
  assert.match(card("approval").querySelector(".activity-led").className, /activity-led--approval/);

  const idle = card("idle");
  assert.equal(idle.querySelector("[data-card-blocked], [data-card-judging]"), null);
  const idleLed = idle.querySelector(".activity-led");
  assert.equal(idleLed.getAttribute("role"), "img");
  assert.equal(idleLed.getAttribute("aria-label"), "No active work");
  assert.equal(view.context.experimentActivity({ is_judging: true }).label, "Judge reviewing");
});

/* Experiment details */

for (const [role, stage, label, message] of [
  ["developer", "DEVELOP", "Retry development", /resume the developer/],
  ["evaluator", "EVALUATE", "Retry evaluation", /run the configured evaluation/],
  ["judge", "JUDGE", "Retry review", /new judge review with a fresh action allowance/],
]) {
  test(`a ${stage} block explains itself and ${label} retries only after confirmation`, async () => {
    const experiment = experimentRecord({ status: stage, is_blocked: true, block: blockRecord(stage, role) });
    const view = harness({ experiments: [experiment] });
    const activity = await openExperiment(view, experiment);

    const banner = view.detailContent.querySelector("[data-experiment-block]");
    const stageLabel = STATUSES.find((item) => item.status === stage).label;
    assert.equal(banner.querySelector("p").textContent, `Blocked in ${stageLabel}: The run failed.`);
    const button = banner.querySelector("[data-retry-experiment-id]");
    assert.equal(button.tagName, "BUTTON");
    assert.equal(button.getAttribute("type"), "button");
    assert.equal(button.textContent, label);
    assert.equal(banner.querySelector("[data-retry-feedback]").getAttribute("aria-live"), "polite");

    view.confirmAnswer = false;
    fire(view.detailContent, "click", button);
    await settle();
    assert.equal(view.confirmations.length, 1);
    assert.equal(view.confirmations[0].title, `${label}?`);
    assert.equal(view.confirmations[0].actionLabel, label);
    assert.match(view.confirmations[0].message, message);
    assert.equal(view.mutations().length, 0);

    view.confirmAnswer = true;
    view.server.handlers["POST /api/experiments/experiment%2Fa%20b/retry"] = () => {
      activity.experiment = { ...activity.experiment, block: null, is_blocked: false, is_running: true };
      return [200, jobRecord({ role, run_id: "retried-run" })];
    };
    button.focus();
    fire(view.detailContent, "click", button);
    await settle();

    // The confirmed block travels with the request, so Arena rejects a retry of a block that changed.
    assert.deepEqual(view.mutations(), [{
      method: "POST", path: "/api/experiments/experiment%2Fa%20b/retry",
      body: { expected_block_created_at: "2026-11-20T00:06:00Z" },
    }]);
    assert.equal(view.refreshes, 1);
    assert.equal(view.detailContent.querySelector("[data-experiment-block]"), null);
    // Keyboard focus moves to the conversation, where the retried work appears.
    assert.equal(view.document.activeElement, view.detailContent.querySelector("[data-conversation-log]"));
  });
}

test("a rejected retry keeps the block, reports the error, and refocuses Retry", async () => {
  const experiment = experimentRecord({ is_blocked: true, block: blockRecord("JUDGE", "judge") });
  const view = harness({ experiments: [experiment] });
  const activity = await openExperiment(view, experiment);
  view.server.handlers["POST /api/experiments/experiment%2Fa%20b/retry"] = () => [
    409, { detail: "Experiment <experiment/a b> is not blocked." },
  ];
  const button = view.detailContent.querySelector("[data-retry-experiment-id]");
  button.focus();

  fire(view.detailContent, "click", button);
  await settle();

  const current = view.detailContent.querySelector("[data-retry-experiment-id]");
  const feedback = view.detailContent.querySelector("[data-retry-feedback]");
  assert.equal(feedback.textContent, "Experiment <experiment/a b> is not blocked.");
  assert.equal(current.disabled, false);
  assert.equal(current.hasAttribute("aria-busy"), false);
  assert.equal(current.textContent, "Retry review");
  assert.equal(view.document.activeElement, current);
  // A conflict refreshes the experiment; the same block is still shown, so the server's reason stays.
  assert.equal(view.refreshes, 1);

  // Rendering the same block again keeps the error; a new block does not inherit it.
  activity.experiment = { ...activity.experiment, updated_at: "2026-11-20T00:07:00Z" };
  await view.context.showExperimentDetail(experiment.id, { preserveScroll: true });
  assert.equal(view.detailContent.querySelector("[data-retry-feedback]").textContent,
    "Experiment <experiment/a b> is not blocked.");
  assert.doesNotMatch(view.detailContent.rawHTML, /<experiment\/a b>/);
  activity.experiment = {
    ...activity.experiment, block: blockRecord("JUDGE", "judge", { created_at: "2026-11-20T00:08:00Z" }),
  };
  await view.context.showExperimentDetail(experiment.id, { preserveScroll: true });
  assert.equal(view.detailContent.querySelector("[data-retry-feedback]").textContent, "");
});

test("a pending retry stays busy through refreshes and is never sent twice", async () => {
  const experiment = experimentRecord({ is_blocked: true, block: blockRecord("JUDGE", "judge") });
  const view = harness({ experiments: [experiment] });
  const activity = await openExperiment(view, experiment);
  const release = view.hold("POST /api/experiments/experiment%2Fa%20b/retry", () => [409, { detail: "Busy." }]);

  fire(view.detailContent, "click", view.detailContent.querySelector("[data-retry-experiment-id]"));
  await settle();
  activity.experiment = { ...activity.experiment, updated_at: "2026-11-20T00:07:00Z" };
  await view.context.showExperimentDetail(experiment.id, { preserveScroll: true });
  const pending = view.detailContent.querySelector("[data-retry-experiment-id]");
  assert.equal(pending.disabled, true);
  assert.equal(pending.getAttribute("aria-busy"), "true");
  assert.equal(pending.textContent, "Retrying…");
  const repeated = view.context.retryExperimentStage(pending);

  release();
  await repeated;
  await settle();
  assert.equal(view.confirmations.length, 1);
  assert.equal(view.mutations().length, 1);
  assert.equal(view.detailContent.querySelector("[data-retry-experiment-id]").disabled, false);
});

test("send-back counts show the automatic budget while it applies", async () => {
  const counts = async (fields) => {
    const view = harness();
    await openExperiment(view, experimentRecord(fields));
    return view.detailContent.querySelectorAll("[data-send-back-counts] li").map((item) => ({
      text: item.textContent.trim(), atLimit: item.className.includes("amber"),
    }));
  };

  assert.deepEqual(await counts({ evaluation_send_backs: 1, review_send_backs: 3, judge_reruns: 1 }), [
    { text: "Evaluation send-backs 1/3", atLimit: false },
    { text: "Review send-backs 3/3", atLimit: true },
    { text: "Judge reruns 1/1", atLimit: true },
  ]);
  assert.deepEqual(await counts({ status: "DEVELOP" }), [
    { text: "Evaluation send-backs 0/3", atLimit: false },
    { text: "Review send-backs 0/3", atLimit: false },
  ]);
  assert.deepEqual(await counts({ status: "DRAFT" }), []);
  assert.deepEqual((await counts({ status: "FAIL", review_send_backs: 3 })).map((item) => item.text),
    ["Evaluation send-backs 0/3", "Review send-backs 3/3"]);
});

test("pending-review metrics are labelled apart from official metrics on cards and in details", async () => {
  const view = harness({
    experiments: [
      experimentRecord({ id: "reviewing", provisional_metrics: { reward: 12.5 } }),
      experimentRecord({ id: "failed", status: "FAIL", provisional_metrics: { reward: 9 } }),
      experimentRecord({ id: "official", status: "SUCCESS", metrics: { reward: 7 } }),
    ],
  });
  view.context.renderKanban();
  const card = (id) => view.board.querySelector(`[data-experiment-id="${id}"]`);

  assert.equal(card("reviewing").querySelector("[data-metric-pending-label]").textContent, "Pending review");
  const pending = card("reviewing").querySelector('[data-metric-key="reward"]');
  assert.equal(pending.hasAttribute("data-metric-provisional"), true);
  assert.match(pending.className, /metric--provisional/);
  assert.equal(pending.querySelector("strong").textContent, metrics.formatMetric(12.5, REWARD));
  // A failed experiment's metrics will never be reviewed.
  assert.equal(card("failed").querySelector("[data-metric-pending-label]").textContent, "Not approved");
  assert.equal(card("official").querySelector("[data-metric-pending-label]"), null);
  assert.equal(card("official").querySelector("[data-metric-provisional]"), null);
  assert.equal(card("official").querySelector('[data-metric-key="reward"] strong').textContent,
    metrics.formatMetric(7, REWARD));

  await openExperiment(view, view.state.experiments[0]);
  const official = view.detailContent.querySelector('[aria-labelledby="official-metrics-heading"]');
  assert.equal(official.querySelector("h2").textContent, "Official metrics");
  assert.equal(official.querySelector('[data-metric-key="reward"] strong').textContent, "—");
  assert.equal(official.querySelector("[data-metric-provisional]"), null);
  const provisional = view.detailContent.querySelector("[data-provisional-metrics]");
  assert.equal(provisional.querySelector("h2").textContent, "Pending review");
  assert.match(provisional.textContent, /leaderboard and metric evolution do not use them/);
  assert.equal(provisional.querySelector('[data-metric-provisional] strong').textContent, metrics.formatMetric(12.5, REWARD));
});

test("pending-review metrics never reach leaderboard ranking or metric evolution", () => {
  const official = experimentRecord({ id: "official", status: "SUCCESS", metrics: { reward: 5 } });
  const better = experimentRecord({ id: "better", status: "SUCCESS", metrics: { reward: 7 } });
  const pending = experimentRecord({ id: "pending", provisional_metrics: { reward: 100 } });
  const view = harness({ experiments: [official, pending, better] });

  view.context.renderLeaderboard();

  assert.deepEqual(view.leaderboardView.querySelectorAll("tr[data-experiment-id]").map((row) => row.dataset.experimentId),
    ["better", "official"]);
  assert.equal(view.leaderboardView.querySelector('[data-experiment-id="pending"]'), null);
  assert.doesNotMatch(view.leaderboardView.textContent, /100/);
  assert.equal(metrics.eligible(pending, [REWARD]), false);
  assert.equal(metrics.hasMetricValues(pending, [REWARD]), false);
  assert.equal(metrics.hasProvisionalMetrics(pending, [REWARD]), true);
  assert.deepEqual([pending, official, better].sort((left, right) => metrics.compareRank(left, right, [REWARD]))
    .map((item) => item.id), ["better", "official", "pending"]);

  const plot = metrics.preparePlot([official, pending, better].map((data) => ({ data, depth: 1 })), [], [REWARD]);
  assert.deepEqual(plot.points.map((node) => node.data.id), ["official", "better"]);
  assert.equal(plot.winner.data.id, "better");
  assert.ok(plot.yDomain[1] < 100);

  view.state.experiments = [pending];
  view.context.renderLeaderboard();
  assert.match(view.leaderboardView.textContent, /No ranked results yet/);
});

test("Arena notices have their own label, avatar, and safe text", async () => {
  const view = harness();
  const container = new FakeElement(view.document, "ol");
  container.innerHTML = view.context.renderConversationMessage({
    id: "arena-2", author: "arena", content: "Evaluation failed: <script>alert(1)</script>",
    created_at: "2026-11-20T00:04:00Z", run_id: "evaluation-run",
  });

  const message = container.querySelector("li");
  assert.equal(message.dataset.author, "arena");
  assert.ok(message.querySelector("img").getAttribute("src").endsWith("/avatar-arena.svg"));
  assert.equal(message.querySelector(".conversation-message__author").textContent, "Arena");
  assert.equal(message.querySelector(".conversation-message__content").textContent,
    "Evaluation failed: <script>alert(1)</script>");
  assert.equal(container.querySelectorAll("script").length, 0);
  const link = message.querySelector("[data-job-run-id]");
  assert.equal(link.dataset.jobRunId, "evaluation-run");
  assert.equal(link.getAttribute("aria-label"), "View related run details");
  assert.ok(fs.existsSync(path.join(staticDirectory, "avatar-arena.svg")));

  await openExperiment(view, experimentRecord(), {
    messages: [
      { id: "user-1", author: "user", content: "Train it.", created_at: "2026-11-20T00:01:00Z" },
      { id: "arena-1", author: "arena", content: "Sent back.", created_at: "2026-11-20T00:02:00Z" },
    ],
  });
  assert.deepEqual(view.detailContent.querySelectorAll(".conversation-message__author").map((label) => label.textContent),
    ["User", "Arena"]);
});

test("a running review links its run from the conversation and the composer", async () => {
  const view = harness();
  await openExperiment(view, experimentRecord({ is_judging: true, current_run_id: "judge-run" }));

  const placeholder = view.detailContent.querySelector('[data-author="judge"] [data-job-run-id]');
  assert.equal(placeholder.dataset.jobRunId, "judge-run");
  assert.match(placeholder.textContent, /Reviewing…/);
  const link = view.detailContent.querySelector("[data-experiment-conversation] [data-job-run-id]");
  assert.equal(link.textContent, "Message the running Judge now");
  assert.equal(view.detailContent.querySelector("[data-send-developer]").disabled, true);

  view.server.jobs["judge-run"] = {
    job: jobRecord({ role: "judge", run_id: "judge-run" }), activity: [], steering_status: SUPPORTED,
  };
  fire(view.detailContent, "click", link);
  await settle();
  assert.equal(view.state.selectedJobId, "judge-run");
  assert.equal(view.steering().dataset.steeringRunId, "judge-run");

  // Listed judge jobs are used when Arena provides them.
  await openExperiment(view, experimentRecord({ id: "listed", is_judging: true, current_run_id: "other" }), {
    judge_jobs: [jobRecord({ role: "judge", run_id: "listed-run", status: "WAITING" })],
  });
  const listed = view.detailContent.querySelector('[data-author="judge"] [data-job-run-id]');
  assert.equal(listed.dataset.jobRunId, "listed-run");
  assert.match(listed.textContent, /Waiting for approval…/);
});

/* Job details and live steering */

test("judge runs show their review stage and recorded lifecycle action without inbox details", async () => {
  const view = harness({
    experiments: [experimentRecord({
      judge_action: { run_id: RUN_ID, tool: "dispatch_experiment", applied_at: "2026-11-20T00:03:00Z" },
    })],
  });
  await openJob(view, jobRecord({ role: "judge", status: "DONE" }));

  assert.equal(view.jobDialog.label, "Judge job");
  const terms = Object.fromEntries(view.jobContent.querySelectorAll("dl div").map((item) => [
    item.querySelector("dt").textContent, item.querySelector("dd").textContent,
  ]));
  assert.equal(terms.Stage, "Review");
  assert.equal(terms["Lifecycle action"], "Sent the experiment back to the developer · on 2026-11-20T00:03:00Z");
  assert.doesNotMatch(view.jobContent.textContent, /Judge lifecycle|Judge:|judge inbox/i);

  await openJob(view, jobRecord({ role: "judge", run_id: "older-run", status: "DONE" }));
  assert.equal(view.jobContent.textContent.includes("Lifecycle action"), false);
});

for (const [name, job, steeringStatus, expected] of [
  ["a running developer", { role: "developer" }, SUPPORTED, "Send to Developer"],
  ["a judge waiting for approval", { role: "judge", status: "WAITING" }, SUPPORTED, "Send to Judge"],
  ["a queued judge", { role: "judge", status: "PENDING" }, { supported: false, reason: "The run is not running." },
    "Stop and send"],
  ["a developer without steering status", { role: "developer" }, null, "Stop and send"],
  ["a running evaluation", { role: "evaluator" }, SUPPORTED, null],
  ["a finished developer", { role: "developer", status: "DONE" }, SUPPORTED, null],
  ["a failed judge", { role: "judge", status: "FAIL" }, SUPPORTED, null],
]) {
  test(`${name} ${expected ? `offers ${expected}` : "has no live composer"}`, async () => {
    const view = harness();
    await openJob(view, jobRecord(job), { steeringStatus });
    const form = view.steering();
    const section = view.jobContent.querySelector("#job-steering");
    if (!expected) {
      assert.equal(form, null);
      assert.equal(section.hidden, true);
      return;
    }
    assert.equal(section.hidden, false);
    const recipient = job.role === "judge" ? "Judge" : "Developer";
    const field = view.field();
    assert.equal(view.jobContent.querySelector(`label[for="${field.getAttribute("id")}"]`).textContent,
      `Message the running ${recipient}`);
    const send = form.querySelector("[data-steer-run]");
    const stop = form.querySelector("[data-stop-and-send]");
    assert.equal((send ?? stop).textContent, expected);
    assert.equal((send ?? stop).tagName, "BUTTON");
    if (send) {
      assert.equal(send.getAttribute("type"), "submit");
      assert.equal(stop, null);
      assert.equal(form.dataset.steeringMode, "steer");
    } else {
      assert.equal(stop.getAttribute("type"), "button");
      assert.equal(form.dataset.steeringMode, "stop-and-send");
      const unavailable = form.querySelector("[data-steering-unavailable]").textContent;
      assert.match(unavailable, /^Live messages are unavailable for this run/);
      assert.match(unavailable, /Stop and send stops the current turn/);
      if (steeringStatus?.reason) assert.ok(unavailable.includes(steeringStatus.reason));
    }
  });
}

test("a live message is sent once with a new message ID and its acceptance is labelled honestly", async () => {
  const view = harness();
  await openJob(view, jobRecord({ role: "judge" }));
  answerSteering(view, RUN_ID, "injected");
  view.type("Check <the> seeds & splits.");
  view.field().focus();

  const click = fire(view.jobContent, "click", view.steering().querySelector("[data-steer-run]"));
  await settle();

  // The explicit click handles the send, so the native form submission is not also used.
  assert.equal(click.defaultPrevented, true);
  assert.deepEqual(view.mutations(), [{
    method: "POST",
    path: "/api/subagent-jobs/run%2F1/steer",
    body: { content: "Check <the> seeds & splits.", message_id: "message-id-1" },
  }]);
  assert.deepEqual(view.deliveries(), [{ id: "message-id-1", label: "Accepted by the running agent" }]);
  assert.equal(view.jobContent.querySelector("[data-steering-message-id] p").textContent, "Check <the> seeds & splits.");
  assert.doesNotMatch(view.jobContent.rawHTML, /<the>/);
  assert.equal(view.field().value, "");
  assert.equal(view.state.steeringDrafts[RUN_ID], undefined);
  assert.equal(view.feedback().textContent, "");
  assert.equal(view.document.activeElement, view.field());

  // Implicit submission sends a live message too, and an empty one is never sent.
  fire(view.jobContent, "submit", view.steering());
  await settle();
  assert.equal(view.mutations().length, 1);
  assert.equal(view.feedback().textContent, "Enter a message to send.");
});

test("delivery outcomes are labelled without claiming that the agent read the message", async () => {
  const view = harness();
  const outcomes = [
    ["pending", null, "Sending…"],
    ["injected", null, "Accepted by the running agent"],
    ["promptRequired", "noRunningTurn", "Not delivered to this run"],
    ["failed", "The adapter rejected <steering>.", "Not delivered: The adapter rejected <steering>."],
    ["unconfirmed", "Arena restarted before the agent confirmed delivery.", "Delivery unconfirmed"],
    ["startedNewTurn", null, "The agent started a turn Arena did not request"],
  ];
  const steering = outcomes.map(([outcome, reason], index) => deliveryRecord({
    message_id: `message-${index}`, outcome, reason, content: `<b>Message ${index}</b>`,
    // Records arrive out of order and are shown in the order they were sent.
    created_at: `2026-11-20T00:0${outcomes.length - index}:00Z`,
  }));
  await openJob(view, jobRecord({ status: "DONE", steering }));

  const rendered = view.deliveries();
  assert.deepEqual(rendered.map((item) => item.id), steering.map((item) => item.message_id).reverse());
  for (const [index, [outcome, reason, label]] of outcomes.entries()) {
    const item = view.jobContent.querySelector(`[data-steering-message-id="message-${index}"]`);
    assert.equal(item.dataset.steeringOutcome, outcome);
    assert.equal(item.querySelector("[data-steering-outcome-label]").textContent, label);
    assert.doesNotMatch(label, /\bread\b|follow/i);
    // Other outcomes show their reason as detail; a failure includes it in its label.
    if (reason && outcome !== "failed") assert.ok(item.textContent.includes(reason));
  }
  assert.equal(view.jobContent.querySelectorAll("b").length, 0);
  assert.equal(view.steering(), null);
  assert.equal(view.jobContent.querySelector("#job-steering").hidden, false);
});

test("an undelivered message is not sent again because the conversation already holds it for the next run", async () => {
  for (const [outcome, reason, label] of [
    ["failed", "The adapter rejected the request.", "Not delivered: The adapter rejected the request."],
    ["promptRequired", null, "Not delivered to this run"],
  ]) {
    const view = harness();
    await openJob(view, jobRecord());
    answerSteering(view, RUN_ID, outcome, reason);
    view.type("Keep the public API.");
    view.field().focus();

    await view.context.sendSteeringMessage(view.steering());

    // Arena recorded the message before delivery, so the composer is cleared instead of offering a duplicate.
    assert.equal(view.field().value, "", outcome);
    assert.equal(view.state.steeringDrafts[RUN_ID], undefined);
    assert.equal(view.feedback().textContent,
      `${label.replace(/\.$/, "")}. Your message stays in the experiment conversation and will reach the next run.`);
    assert.deepEqual(view.deliveries(), [{ id: "message-id-1", label }]);

    // Neither Send nor Stop and send can record the same text again without it being typed anew.
    await view.context.sendSteeringMessage(view.steering());
    view.server.jobs[RUN_ID].steering_status = { supported: false, reason: "The run is not running." };
    await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
    assert.equal(view.field().value, "");
    await view.context.stopAndSendSteeringMessage(view.steering());
    assert.equal(view.mutations().length, 1);
    assert.equal(view.feedback().textContent, "Enter a message to send.");
  }

  // A rejected request records nothing, so its text stays; a retry that may have reached Arena keeps its ID.
  const view = harness();
  await openJob(view, jobRecord());
  view.type("Keep the public API stable.");
  view.server.handlers["POST /api/subagent-jobs/run%2F1/steer"] = () => [409, { detail: "The run is not running." }];
  await view.context.sendSteeringMessage(view.steering());
  assert.equal(view.feedback().textContent, "The run is not running.");
  assert.equal(view.field().value, "Keep the public API stable.");
  assert.equal(view.field().disabled, false);
  answerSteering(view, RUN_ID, "injected");
  await view.context.sendSteeringMessage(view.steering());
  assert.deepEqual(view.mutations().map((request) => request.body.message_id), ["message-id-1", "message-id-1"]);
  // Edited text is a new message.
  view.type("Keep the public API frozen.");
  await view.context.sendSteeringMessage(view.steering());
  assert.equal(view.mutations()[2].body.message_id, "message-id-2");
});

test("switching an unsent draft to Stop and send keeps its message ID so Arena records it once", async () => {
  const view = harness();
  await openJob(view, jobRecord());
  view.server.handlers["POST /api/subagent-jobs/run%2F1/steer"] = () => [409, { detail: "The run is not running." }];
  view.type("Use the holdout split.");
  await view.context.sendSteeringMessage(view.steering());

  // The turn ended, so the composer now offers Stop and send for the same text.
  view.server.jobs[RUN_ID].steering_status = { supported: false, reason: "The run is not running." };
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.equal(view.field().value, "Use the holdout split.");
  view.server.handlers["POST /api/subagent-jobs/run%2F1/stop-and-send"] = () => [409, { detail: "Run run/1 is not running." }];
  await view.context.stopAndSendSteeringMessage(view.steering());

  assert.deepEqual(view.mutations().map((request) => [request.path, request.body.message_id]), [
    ["/api/subagent-jobs/run%2F1/steer", "message-id-1"],
    ["/api/subagent-jobs/run%2F1/stop-and-send", "message-id-1"],
  ]);
  assert.equal(view.feedback().textContent, "Run run/1 is not running.");
});

test("a pending live message keeps the composer busy through a refresh and is not sent twice", async () => {
  const view = harness();
  const detail = await openJob(view, jobRecord({ role: "judge" }));
  const release = view.hold("POST /api/subagent-jobs/run%2F1/steer", ({ content, message_id }) => [
    200, deliveryRecord({ content, message_id }),
  ]);
  view.type("Compare against the baseline.");

  const sending = view.context.sendSteeringMessage(view.steering());
  await settle();
  detail.activity = [{
    run_id: RUN_ID, thread_id: "thread-1", sequence: 1, kind: "assistant", message: "Reading the report.",
    created_at: "2026-11-20T00:03:00Z",
  }];
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.equal(view.field().disabled, true);
  assert.equal(view.steering().querySelector("[data-steer-run]").disabled, true);
  assert.equal(view.steering().getAttribute("aria-busy"), "true");
  assert.equal(view.feedback().textContent, "Sending…");
  assert.equal(view.field().value, "Compare against the baseline.");
  const repeated = view.context.sendSteeringMessage(view.steering());

  release();
  await Promise.all([sending, repeated]);
  assert.equal(view.mutations().length, 1);
  assert.equal(view.field().disabled, false);
  assert.deepEqual(view.deliveries(), [{ id: "message-id-1", label: "Accepted by the running agent" }]);
});

test("Stop and send confirms that it stops the current turn, then opens the new run", async () => {
  const view = harness();
  await openJob(view, jobRecord(), {
    steeringStatus: { supported: false, connection_generation: 2, reason: "The agent connection does not advertise steering." },
  });
  view.type("Use the validated configuration.");
  const stop = () => view.steering().querySelector("[data-stop-and-send]");

  view.confirmAnswer = false;
  fire(view.jobContent, "click", stop());
  await settle();
  assert.equal(view.confirmations.length, 1);
  assert.equal(view.confirmations[0].title, "Stop and send?");
  assert.equal(view.confirmations[0].actionLabel, "Stop and send");
  assert.match(view.confirmations[0].message, /stops the Developer's current turn/);
  assert.equal(view.mutations().length, 0);
  // Without steering, a form submission never stops a turn.
  fire(view.jobContent, "submit", view.steering());
  await settle();
  assert.equal(view.confirmations.length, 1);
  assert.equal(view.mutations().length, 0);

  view.confirmAnswer = true;
  view.server.handlers["POST /api/subagent-jobs/run%2F1/stop-and-send"] = () => [409, { detail: "The judge already acted." }];
  fire(view.jobContent, "click", stop());
  await settle();
  assert.equal(view.feedback().textContent, "The judge already acted.");
  assert.equal(view.field().value, "Use the validated configuration.");
  assert.equal(view.state.selectedJobId, RUN_ID);

  const replacement = jobRecord({ run_id: "run-2", status: "PENDING", started_at: null });
  view.server.jobs["run-2"] = { job: replacement, activity: [], steering_status: { supported: false, reason: null } };
  view.server.handlers["POST /api/subagent-jobs/run%2F1/stop-and-send"] = () => [200, { job: replacement }];
  fire(view.jobContent, "click", stop());
  await settle();

  // The rejected attempt and its retry share one message ID, so Arena records the message once.
  assert.deepEqual(view.mutations().map((request) => request.body), [
    { content: "Use the validated configuration.", message_id: "message-id-1" },
    { content: "Use the validated configuration.", message_id: "message-id-1" },
  ]);
  assert.equal(view.mutations()[1].path, "/api/subagent-jobs/run%2F1/stop-and-send");
  assert.equal(view.state.selectedJobId, "run-2");
  assert.equal(view.steering().dataset.steeringRunId, "run-2");
  assert.ok(view.jobContent.textContent.includes("run-2"));
  assert.equal(view.state.steeringDrafts[RUN_ID], undefined);
  assert.equal(view.refreshes, 1);

  const judge = harness();
  await openJob(judge, jobRecord({ role: "judge" }), { steeringStatus: { supported: false, reason: null } });
  judge.type("Re-read the receipt.");
  judge.confirmAnswer = false;
  await judge.context.stopAndSendSteeringMessage(judge.steering());
  assert.match(judge.confirmations[0].message, /stops the Judge's current turn and starts a new review/);
});

test("live delivery events update the open run without disturbing the draft being typed", async () => {
  const view = harness();
  const pending = deliveryRecord({ outcome: "pending", updated_at: "2026-11-20T00:02:00Z" });
  await openJob(view, jobRecord({ role: "judge", steering: [pending] }));
  view.type("Next question");
  const field = view.field();
  field.focus();
  field.setSelectionRange(2, 6);
  const event = (payload) => ({ data: JSON.stringify({ topic: "subagents.job-steering", payload }) });
  const steeringEvent = (delivery, runId = RUN_ID) => event({
    run_id: runId, subagent: "judge", thread_id: "thread-1", experiment_id: EXPERIMENT_ID, delivery,
  });

  assert.deepEqual(view.deliveries(), [{ id: "message-1", label: "Sending…" }]);
  view.context.showJobSteering(steeringEvent(deliveryRecord({ updated_at: "2026-11-20T00:02:05Z" })));
  assert.deepEqual(view.deliveries(), [{ id: "message-1", label: "Accepted by the running agent" }]);
  assert.equal(view.field(), field);
  assert.equal(view.document.activeElement, field);
  assert.equal([field.value, field.selectionStart, field.selectionEnd].join(), "Next question,2,6");

  // Older, foreign, and malformed events change nothing.
  view.context.showJobSteering(steeringEvent(pending));
  view.context.showJobSteering(steeringEvent(deliveryRecord({ message_id: "other", outcome: "failed" }), "run-2"));
  view.context.showJobSteering({ data: "{" });
  view.context.showJobSteering(event({ run_id: RUN_ID }));
  assert.deepEqual(view.deliveries(), [{ id: "message-1", label: "Accepted by the running agent" }]);

  // A refresh computed before the event does not bring back the earlier state.
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.deepEqual(view.deliveries(), [{ id: "message-1", label: "Accepted by the running agent" }]);

  // A late answer for a run that ended still appears.
  const ended = harness();
  await openJob(ended, jobRecord({ status: "DONE" }));
  assert.equal(ended.jobContent.querySelector("#job-steering").hidden, true);
  ended.context.showJobSteering(steeringEvent(deliveryRecord({ outcome: "unconfirmed" })));
  assert.equal(ended.jobContent.querySelector("#job-steering").hidden, false);
  assert.deepEqual(ended.deliveries(), [{ id: "message-1", label: "Delivery unconfirmed" }]);
  ended.jobDialog.open = false;
  ended.context.showJobSteering(steeringEvent(deliveryRecord({ outcome: "failed", updated_at: "2026-11-20T00:09:00Z" })));
  assert.deepEqual(ended.deliveries(), [{ id: "message-1", label: "Delivery unconfirmed" }]);
});

test("a steering draft, focus, and selection survive re-rendering and reopening the run", async () => {
  const view = harness();
  const detail = await openJob(view, jobRecord());
  view.type("Draft <guidance>");
  view.field().focus();
  view.field().setSelectionRange(1, 5);

  detail.activity = [{
    run_id: RUN_ID, thread_id: "thread-1", sequence: 1, kind: "assistant", message: "Training.",
    created_at: "2026-11-20T00:03:00Z",
  }];
  const previous = view.field();
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });

  assert.notEqual(view.field(), previous);
  assert.equal(view.field().value, "Draft <guidance>");
  assert.equal(view.document.activeElement, view.field());
  assert.equal([view.field().selectionStart, view.field().selectionEnd].join(), "1,5");

  // A refresh that changes support switches the action and keeps the text.
  view.server.jobs[RUN_ID].steering_status = { supported: false, reason: "The session is not open on the current agent connection." };
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.ok(view.steering().querySelector("[data-stop-and-send]"));
  assert.equal(view.field().value, "Draft <guidance>");
  view.server.handlers["POST /api/subagent-jobs/run%2F1/stop-and-send"] = () => [409, { detail: "The run already ended." }];
  await view.context.stopAndSendSteeringMessage(view.steering());
  assert.equal(view.feedback().textContent, "The run already ended.");

  // Reopening restores the draft; the earlier error is not shown again.
  view.jobDialog.open = false;
  fire(view.jobDialog, "wa-after-hide");
  assert.equal(view.state.selectedJobDetail, null);
  await view.context.showJobDetail(RUN_ID);
  assert.equal(view.field().value, "Draft <guidance>");
  assert.equal(view.feedback().textContent, "");
  assert.doesNotMatch(view.jobContent.rawHTML, /<guidance>/);
});

test("steering reasons and error details are escaped", async () => {
  const view = harness();
  await openJob(view, jobRecord(), { steeringStatus: { supported: false, reason: '<img src=x onerror="alert(1)">' } });
  assert.equal(view.jobContent.querySelectorAll("img").length, 0);
  assert.match(view.steering().querySelector("[data-steering-unavailable]").textContent, /<img src=x onerror="alert\(1\)">/);

  view.type("Stop here.");
  view.server.handlers["POST /api/subagent-jobs/run%2F1/stop-and-send"] = () => [409, { detail: "<script>bad()</script>" }];
  await view.context.stopAndSendSteeringMessage(view.steering());
  assert.equal(view.feedback().textContent, "<script>bad()</script>");
  assert.equal(view.jobContent.querySelectorAll("script").length, 0);
});

/* Live updates */

test("blocked-stage events refresh the board and announce the block", async () => {
  const view = harness();
  view.context.connectEventStream();
  const [eventSource] = view.eventSources;
  const refreshEvents = vm.runInContext("REFRESH_EVENTS", view.context);

  assert.ok(refreshEvents.includes("experiments.blocked"));
  assert.equal(refreshEvents.some((topic) => topic.startsWith("experiments.judge-")), false);
  assert.equal(Object.keys(eventSource.listeners).some((topic) => topic.startsWith("experiments.judge-")), false);
  assert.deepEqual(eventSource.listeners["subagents.job-steering"], [view.context.showJobSteering]);

  const experiment = experimentRecord({
    name: "<b>Candidate</b>", is_blocked: true,
    block: blockRecord("JUDGE", "judge", { reason: "Seeds <leaked>." }),
  });
  for (const listener of eventSource.listeners["experiments.blocked"]) {
    listener({ data: JSON.stringify({ topic: "experiments.blocked", payload: experiment }) });
  }

  assert.equal(view.scheduledRefreshes, 1);
  const toast = view.toastRegion.querySelector(".blocked-toast");
  assert.equal(toast.getAttribute("role"), "alert");
  assert.equal(toast.querySelector(".blocked-toast__title").textContent, "Blocked in Judge");
  assert.equal(toast.querySelector(".blocked-toast__message").textContent, "<b>Candidate</b>: Seeds <leaked>.");
  assert.equal(view.toastRegion.querySelectorAll("b").length, 0);

  view.server.activities[experiment.id] = activityRecord(experiment);
  const open = toast.querySelector(".blocked-toast__open");
  fire(open, "click", open);
  await settle();
  assert.equal(view.toastRegion.querySelector(".blocked-toast"), null);
  assert.equal(view.state.selectedExperimentId, EXPERIMENT_ID);
  assert.ok(view.detailContent.querySelector("[data-experiment-block]"));
});

/* Review findings: queued reviews, approval names, long reasons, retries, labels, and kept drafts */

test("a review queued behind other work is shown on the card and in the drawer and guards actions", async () => {
  const queued = experimentRecord({ id: "queued", is_review_queued: true, current_run_id: "judge-run" });
  const view = harness({ experiments: [queued] });
  view.context.renderKanban();

  const card = view.board.querySelector('[data-experiment-id="queued"]');
  assert.equal(card.querySelector("[data-card-review-queued]").textContent, "Review queued…");
  const led = card.querySelector(".activity-led");
  assert.match(led.className, /activity-led--judging/);
  assert.equal(led.getAttribute("aria-hidden"), "true");
  assert.equal(led.getAttribute("title"), "Review queued");
  assert.equal(view.context.experimentActivity({ is_review_queued: true }).label, "Review queued");
  // A running review is reported before a queued one.
  assert.equal(view.context.experimentActivity({ is_judging: true, is_review_queued: true }).label, "Judge reviewing");

  await openExperiment(view, queued);
  assert.equal(view.detailContent.querySelector("[data-review-queued]").textContent, "Review queued");
  assert.equal(view.detailContent.querySelector("[data-send-developer]").disabled, true);
  assert.equal(Boolean(view.detailContent.querySelector("[data-delete-experiment-id]")), false);
  const placeholder = view.detailContent.querySelector('[data-author="judge"] [data-job-run-id]');
  assert.equal(placeholder.dataset.jobRunId, "judge-run");
  assert.match(placeholder.textContent, /Queued…/);
  // A queued review cannot take live messages yet, so the composer does not offer to message it.
  assert.equal(Boolean(view.detailContent.querySelector("[data-experiment-conversation] [data-job-run-id]")), false);
  assert.match(view.detailContent.querySelector("[data-experiment-conversation]").textContent,
    /New messages are saved for the next run\./);
});

test("a judge waiting for approval keeps User approval required in the card's accessible name", () => {
  const view = harness({
    experiments: [
      experimentRecord({ id: "approval", is_judging: true, is_awaiting_approval: true }),
      experimentRecord({ id: "queued-approval", is_review_queued: true, is_awaiting_approval: true }),
      experimentRecord({ id: "reviewing", is_judging: true }),
    ],
  });
  view.context.renderKanban();
  const led = (id) => view.board.querySelector(`[data-experiment-id="${id}"] .activity-led`);

  for (const id of ["approval", "queued-approval"]) {
    assert.equal(led(id).getAttribute("role"), "img", id);
    assert.equal(led(id).getAttribute("aria-label"), "User approval required", id);
    assert.equal(led(id).hasAttribute("aria-hidden"), false, id);
  }
  // Without a pending approval the card text says the same as the LED, so the LED stays decorative.
  assert.equal(led("reviewing").getAttribute("aria-hidden"), "true");
  assert.equal(led("reviewing").getAttribute("role"), null);
});

test("long block reasons are shortened in toasts and card names and kept in full in the banner and tooltip", async () => {
  const reason = `The developer run failed. ${"stderr line with details\n".repeat(80)}End.`;
  const experiment = experimentRecord({
    id: "long", is_blocked: true, block: blockRecord("DEVELOP", "developer", { reason }), status: "DEVELOP",
  });
  const view = harness({ experiments: [experiment] });
  view.context.renderKanban();

  const card = view.board.querySelector('[data-experiment-id="long"]');
  const state = card.querySelector("[data-card-blocked]");
  assert.ok(state.textContent.length <= 220, `${state.textContent.length} characters`);
  assert.ok(state.textContent.startsWith("Blocked in Develop: The developer run failed. stderr line"));
  assert.ok(state.textContent.endsWith("…"));
  assert.doesNotMatch(state.textContent, /\n/);
  assert.equal(state.getAttribute("title"), `Blocked in Develop: ${reason}`);
  assert.equal(card.querySelector(".activity-led").getAttribute("title"), `Blocked in Develop: ${reason}`);
  // Where the LED is announced, its name is the preview.
  assert.ok(view.context.experimentActivity(experiment).label.length <= 220);
  // A short reason is shown unchanged.
  assert.equal(view.context.previewReason("The run failed."), "The run failed.");

  view.context.showBlockedToast({ data: JSON.stringify({ topic: "experiments.blocked", payload: experiment }) });
  const message = view.toastRegion.querySelector(".blocked-toast__message").textContent;
  assert.ok(message.length <= 240, `${message.length} characters`);
  assert.ok(message.endsWith("…"));

  await openExperiment(view, experiment);
  assert.equal(view.detailContent.querySelector("[data-experiment-block] p").textContent, `Blocked in Develop: ${reason}`);
});

test("a retry confirmed for a block that changed while the dialog was open is not sent", async () => {
  const experiment = experimentRecord({ is_blocked: true, block: blockRecord("JUDGE", "judge") });
  const view = harness({ experiments: [experiment] });
  const activity = await openExperiment(view, experiment);
  const changed = { ...experiment, status: "DEVELOP", block: blockRecord("DEVELOP", "developer", { created_at: "2026-11-20T00:09:00Z" }) };
  // Another actor replaces the block while the confirmation is open.
  view.context.confirmAction = async (title, message, actionLabel) => {
    view.confirmations.push({ title, message, actionLabel });
    activity.experiment = changed;
    await view.context.showExperimentDetail(experiment.id, { preserveScroll: true });
    return true;
  };

  fire(view.detailContent, "click", view.detailContent.querySelector("[data-retry-experiment-id]"));
  await settle();

  assert.equal(view.confirmations[0].title, "Retry review?");
  assert.equal(view.mutations().length, 0);
  const banner = view.detailContent.querySelector("[data-experiment-block]");
  assert.equal(banner.querySelector("[data-retry-experiment-id]").textContent, "Retry development");
  assert.equal(banner.querySelector("[data-retry-feedback]").textContent, "The block changed. Review it before retrying.");
});

test("a retry that Arena rejects because the block changed refreshes and reports the new block", async () => {
  const experiment = experimentRecord({ is_blocked: true, block: blockRecord("JUDGE", "judge") });
  const view = harness({ experiments: [experiment] });
  const activity = await openExperiment(view, experiment);
  view.server.handlers["POST /api/experiments/experiment%2Fa%20b/retry"] = (body) => {
    assert.deepEqual(body, { expected_block_created_at: "2026-11-20T00:06:00Z" });
    activity.experiment = {
      ...experiment, status: "DEVELOP", block: blockRecord("DEVELOP", "developer", { created_at: "2026-11-20T00:09:00Z" }),
    };
    return [409, { detail: "The experiment's block changed; review it before retrying." }];
  };

  fire(view.detailContent, "click", view.detailContent.querySelector("[data-retry-experiment-id]"));
  await settle();

  assert.equal(view.refreshes, 1);
  const banner = view.detailContent.querySelector("[data-experiment-block]");
  assert.equal(banner.querySelector("[data-retry-experiment-id]").textContent, "Retry development");
  assert.equal(banner.querySelector("[data-retry-experiment-id]").disabled, false);
  assert.equal(banner.querySelector("[data-retry-feedback]").textContent, "The block changed. Review it before retrying.");

  // Other failures keep the block on screen with Arena's reason and do not refresh.
  view.server.handlers["POST /api/experiments/experiment%2Fa%20b/retry"] = () => [503, { detail: "Arena is shutting down." }];
  fire(view.detailContent, "click", banner.querySelector("[data-retry-experiment-id]"));
  await settle();
  assert.equal(view.refreshes, 1);
  assert.equal(view.detailContent.querySelector("[data-retry-feedback]").textContent, "Arena is shutting down.");
});

test("messages sent to a running agent name their recipient in the conversation", async () => {
  const view = harness();
  await openExperiment(view, experimentRecord(), {
    messages: [
      { id: "user-1", author: "user", content: "Train it.", created_at: "2026-11-20T00:01:00Z", recipient: null },
      { id: "user-2", author: "user", content: "Skip the plot.", created_at: "2026-11-20T00:02:00Z", recipient: "judge" },
      { id: "user-3", author: "user", content: "Use seeds.", created_at: "2026-11-20T00:03:00Z", recipient: "developer" },
      { id: "user-4", author: "user", content: "Older.", created_at: "2026-11-20T00:04:00Z" },
      { id: "user-5", author: "user", content: "Odd.", created_at: "2026-11-20T00:05:00Z", recipient: "evaluator" },
    ],
  });
  assert.deepEqual(view.detailContent.querySelectorAll(".conversation-message__author").map((label) => label.textContent),
    ["User", "User → Judge", "User → Developer", "User", "User"]);
});

test("a judge send-back past the limit is not labelled as sending the experiment back", async () => {
  const action = { run_id: RUN_ID, tool: "dispatch_experiment", applied_at: "2026-11-20T00:03:00Z" };
  const lifecycle = async (fields, activityFields = null) => {
    const experiment = experimentRecord({ status: "FAIL", review_send_backs: 3, judge_action: action, ...fields });
    const view = harness({ experiments: [experiment] });
    if (activityFields) await openExperiment(view, experiment, activityFields);
    await openJob(view, jobRecord({ role: "judge", status: "DONE" }));
    return Object.fromEntries(view.jobContent.querySelectorAll("dl div").map((item) => [
      item.querySelector("dt").textContent, item.querySelector("dd").textContent,
    ]))["Lifecycle action"];
  };
  const failed = "Requested another development round; the send-back limit failed the experiment · on 2026-11-20T00:03:00Z";
  const sentBack = "Sent the experiment back to the developer · on 2026-11-20T00:03:00Z";

  // A saved outcome decides.
  assert.equal(await lifecycle({ judge_action: { ...action, outcome: "failed" } }), failed);
  assert.equal(await lifecycle({ judge_action: { ...action, outcome: "sent_back" } }), sentBack);
  // Without one, the loaded runs show whether development followed the send-back.
  assert.equal(await lifecycle({}, { developer_jobs: [jobRecord({ run_id: "dev-0", status: "DONE", created_at: "2026-11-20T00:00:30Z" })] }), failed);
  assert.equal(await lifecycle({}, {
    developer_jobs: [jobRecord({ run_id: "dev-1", status: "DONE", created_at: "2026-11-20T00:03:00Z" })],
  }), sentBack);
  assert.equal(await lifecycle({}), "Requested another development round · on 2026-11-20T00:03:00Z");
  // Send-backs left, or an experiment that did not fail, mean the developer received the experiment.
  assert.equal(await lifecycle({ review_send_backs: 2 }), sentBack);
  assert.equal(await lifecycle({ status: "DEVELOP" }), sentBack);
});

test("provisional metrics are pending review only in Judge", async () => {
  const view = harness({
    experiments: [
      experimentRecord({ id: "paused", status: "DRAFT", provisional_metrics: { reward: 12.5 } }),
      experimentRecord({
        id: "blocked-review", is_blocked: true, block: blockRecord("JUDGE", "judge"), provisional_metrics: { reward: 3 },
      }),
      experimentRecord({ id: "developing", status: "DEVELOP", provisional_metrics: { reward: 4 } }),
    ],
  });
  view.context.renderKanban();
  const label = (id) => view.board.querySelector(`[data-experiment-id="${id}"] [data-metric-pending-label]`).textContent;
  assert.equal(label("paused"), "Not reviewed");
  assert.equal(label("developing"), "Not reviewed");
  assert.equal(label("blocked-review"), "Pending review");

  await openExperiment(view, view.state.experiments[0]);
  const provisional = view.detailContent.querySelector("[data-provisional-metrics]");
  assert.equal(provisional.querySelector("h2").textContent, "Not reviewed");
  assert.match(provisional.textContent, /cannot become official/);
  assert.doesNotMatch(provisional.textContent, /become official only if/);
});

test("a live message still being written when its run ends is kept and can be added to the conversation", async () => {
  const view = harness();
  const detail = await openJob(view, jobRecord());
  view.type("Also <compare> the baseline.");
  view.field().focus();

  detail.job = { ...detail.job, status: "DONE", finished_at: "2026-11-20T00:05:00Z" };
  await view.context.refresh();

  assert.equal(Boolean(view.field()), false);
  const unsent = view.jobContent.querySelector("[data-steering-unsent]");
  assert.equal(unsent.querySelector("[data-steering-unsent-content]").textContent, "Also <compare> the baseline.");
  assert.doesNotMatch(view.jobContent.rawHTML, /<compare>/);
  assert.equal(view.jobContent.querySelector("#job-steering").hidden, false);
  const add = () => view.jobContent.querySelector("[data-add-unsent-steering]");
  assert.equal(add().textContent, "Add to experiment conversation");
  // Keyboard focus moves from the replaced composer to the kept message's action.
  assert.equal(view.document.activeElement, add());

  // Reopening the run still shows the kept message.
  view.jobDialog.open = false;
  fire(view.jobDialog, "wa-after-hide");
  await view.context.showJobDetail(RUN_ID);
  assert.ok(view.jobContent.querySelector("[data-steering-unsent]"));

  const route = "POST /api/experiments/experiment%2Fa%20b/messages";
  view.server.handlers[route] = () => [503, { detail: "Arena is shutting down." }];
  fire(view.jobContent, "click", add());
  await settle();
  assert.equal(view.jobContent.querySelector("[data-steering-feedback]").textContent, "Arena is shutting down.");
  assert.equal(view.state.steeringDrafts[RUN_ID].content, "Also <compare> the baseline.");

  view.server.handlers[route] = () => [200, { id: "message-id-1" }];
  fire(view.jobContent, "click", add());
  await settle();
  // Both attempts share one message ID, so Arena records the message once.
  assert.deepEqual(view.mutations().map((request) => [request.path, request.body]), [
    ["/api/experiments/experiment%2Fa%20b/messages", { content: "Also <compare> the baseline.", message_id: "message-id-1" }],
    ["/api/experiments/experiment%2Fa%20b/messages", { content: "Also <compare> the baseline.", message_id: "message-id-1" }],
  ]);
  assert.equal(view.state.steeringDrafts[RUN_ID], undefined);
  assert.equal(Boolean(view.jobContent.querySelector("[data-steering-unsent]")), false);
  assert.equal(view.refreshes, 2);

  // A kept message can also be discarded without a request.
  const other = harness();
  const otherDetail = await openJob(other, jobRecord({ role: "judge" }));
  other.type("Never mind.");
  otherDetail.job = { ...otherDetail.job, status: "FAIL" };
  await other.context.refresh();
  fire(other.jobContent, "click", other.jobContent.querySelector("[data-discard-unsent-steering]"));
  assert.equal(Boolean(other.jobContent.querySelector("[data-steering-unsent]")), false);
  assert.equal(other.state.steeringDrafts[RUN_ID], undefined);
  assert.equal(other.mutations().length, 0);
});
