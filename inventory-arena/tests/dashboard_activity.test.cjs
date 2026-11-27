// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const metrics = require("../inventory_arena/services/api/static/metrics.js");

const source = fs.readFileSync(
  path.join(__dirname, "../inventory_arena/services/api/static/dashboard.js"),
  "utf8",
);

function between(start, end) {
  const from = source.indexOf(start);
  const to = source.indexOf(end, from);
  assert.ok(from >= 0 && to > from, `${start} precedes ${end}`);
  return source.slice(from, to);
}

// The job dialog's activity rendering, actions, and live-update handling.
const activitySource = [
  between("const TONE_CLASSES = {", "const APP_BASE_URL"),
  between("function jobStatusTone(", "function metricMarkup("),
  between("function conversationAuthorLabel(", "/** Render final messages"),
  between("function recordActivityRetention(", "async function showExperimentDetail("),
  between('jobContent.addEventListener("click"', "async function fetchJson("),
  between("async function resolvePermission(", "async function refresh("),
  between("function showSubagentActivity(", "function appUrl("),
].join("\n");

const RUN_ID = "run/1";
const ROW_HEIGHT = 20;
const LIVE_STATUSES = ["PENDING", "RUNNING", "WAITING"];
const TERMINAL_STATUSES = ["DONE", "FAIL", "CANCELLED", "INTERRUPTED"];
const OPTIONS = [
  { option_id: "allow", name: "Allow", kind: "allow_once" },
  { option_id: "reject", name: "Reject", kind: "reject_once" },
];

function entry(sequence, fields = {}, runId = RUN_ID) {
  return {
    run_id: runId,
    thread_id: "thread-1",
    sequence,
    kind: "assistant",
    message: `Update ${sequence}`,
    tool_call_id: null,
    tool_status: null,
    permission_id: null,
    permission_options: [],
    created_at: "2026-11-18T00:00:00Z",
    ...fields,
  };
}

function entries(first, last, fields = {}, runId = RUN_ID) {
  return sequences(first, last).map((sequence) => entry(sequence, fields[sequence] ?? {}, runId));
}

function sequences(first, last) {
  return Array.from({ length: last - first + 1 }, (_, index) => first + index);
}

function assertOrder(html, ...needles) {
  const positions = needles.map((needle) => html.indexOf(needle));
  needles.forEach((needle, index) => assert.ok(positions[index] >= 0, `${needle} is rendered`));
  assert.deepEqual(positions, [...positions].sort((left, right) => left - right), needles.join(" < "));
}

function selectorAttributes(selector) {
  return [...selector.matchAll(/\[([a-z-]+)(?:="([^"]*)")?\]/g)].map(([, name, value]) => [name, value]);
}

/** A rendered button that supports the selectors and focus calls the Dashboard uses. */
function control(owner, attributes) {
  const dataset = Object.fromEntries(Object.entries(attributes)
    .filter(([name]) => name.startsWith("data-"))
    .map(([name, value]) => [name.slice(5).replace(/-([a-z])/g, (_, letter) => letter.toUpperCase()), value]));
  const element = {
    owner,
    attributes,
    dataset,
    disabled: false,
    matches: (selector) => selectorAttributes(selector)
      .every(([name, value]) => name in attributes && (value === undefined || attributes[name] === value)),
    closest: (selector) => (element.matches(selector) ? element : null),
    focus: () => { owner.dom.document.activeElement = element; },
  };
  return element;
}

/** A rendered activity row whose position follows the list's scroll offset. */
function row(owner, index, sequence) {
  const attributes = { "data-activity-sequence": sequence };
  const element = control(owner, attributes);
  element.getBoundingClientRect = () => {
    const top = index * ROW_HEIGHT - owner.scrollTop;
    return { top, bottom: top + ROW_HEIGHT };
  };
  return element;
}

/** The scrollable activity list; each rendered list item is one row high. */
class ActivityContent {
  constructor(dom, html) {
    this.dom = dom;
    this.html = html;
    this.top = 0;
    this.clientHeight = 10 * ROW_HEIGHT;
    this.controls = null;
  }

  get innerHTML() { return this.html; }

  set innerHTML(value) {
    // Replacing markup removes the focused control, as in a browser.
    if (this.dom.document.activeElement?.owner === this) this.dom.document.activeElement = this.dom.document.body;
    this.html = value;
    this.controls = null;
  }

  get scrollHeight() { return Math.max(this.clientHeight, (this.html.match(/<li\b/g) ?? []).length * ROW_HEIGHT); }

  get scrollTop() { return this.top; }

  set scrollTop(value) { this.top = Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight)); }

  elements() {
    this.controls ??= [
      ...[...this.html.matchAll(/<button\b([^>]*)>/g)].map(([, markup]) => control(
        this,
        Object.fromEntries([...markup.matchAll(/([a-z-]+)(?:="([^"]*)")?/g)].map(([, name, value = ""]) => [name, value])),
      )),
      ...this.html.split(/<li\b/).slice(1).flatMap((markup, index) => {
        const sequence = /^[^>]*data-activity-sequence="([^"]*)"/.exec(markup)?.[1];
        return sequence === undefined ? [] : [row(this, index, sequence)];
      }),
    ];
    return this.controls;
  }

  /** Match the attribute selectors the Dashboard uses, including comma-separated alternatives. */
  querySelectorAll(selector) {
    const alternatives = selector.split(",").map((part) => part.trim());
    return this.elements().filter((element) => alternatives.some((part) => element.matches(part)));
  }

  querySelector(selector) {
    for (const part of selector.split(",").map((alternative) => alternative.trim())) {
      const match = this.elements().find((element) => element.matches(part));
      if (match) return match;
    }
    return null;
  }

  getBoundingClientRect() { return { top: 0, bottom: this.clientHeight }; }

  get dataset() { return {}; }

  matches() { return false; }

  contains(node) { return node === this || node?.owner === this; }

  focus() { this.dom.document.activeElement = this; }

  offsetOf(sequence) {
    const rows = this.html.split(/<li\b/).slice(1);
    const index = rows.findIndex((row) => row.includes(`data-activity-sequence="${sequence}"`));
    assert.ok(index >= 0, `row ${sequence} is rendered`);
    return index * ROW_HEIGHT;
  }

  atBottom() { return this.scrollTop === this.scrollHeight - this.clientHeight; }
}

function settle() {
  return new Promise((resolve) => setImmediate(resolve));
}

/** Evaluate the job dialog against a fake API that pages like the subagent service. */
function harness(jobs) {
  const dom = { activity: null, renders: 0 };
  dom.document = {
    body: { tagName: "BODY" },
    activeElement: null,
    querySelector: (selector) => (selector === "#job-activity-content" ? dom.activity : null),
  };
  dom.document.activeElement = dom.document.body;
  const listeners = {};
  const jobContent = {
    html: "",
    scrollTop: 0,
    get innerHTML() { return this.html; },
    set innerHTML(value) {
      if (dom.activity?.contains(dom.document.activeElement)) dom.document.activeElement = dom.document.body;
      this.html = value;
      dom.renders++;
      const marker = value.indexOf('id="job-activity-content"');
      if (marker < 0) {
        dom.activity = null;
        return;
      }
      const start = value.indexOf(">", marker) + 1;
      dom.activity = new ActivityContent(dom, value.slice(start, value.lastIndexOf("</div>", value.indexOf("</section>", start))));
    },
    querySelector: (selector) => (selector.startsWith("[data-permission-feedback") ? { textContent: "" } : null),
    querySelectorAll: (selector) => dom.activity?.querySelectorAll(selector) ?? [],
    addEventListener: (type, listener) => { listeners[type] = listener; },
  };
  for (const [runId, record] of Object.entries(jobs)) {
    record.job = {
      run_id: runId,
      subagent: "developer",
      prompt: "Train the candidate.",
      created_at: "2026-11-18T00:00:00Z",
      started_at: "started_at" in record ? record.started_at : "2026-11-18T00:00:01Z",
      launch_metadata: {},
    };
    record.resolved = new Set();
  }
  const requests = [];
  const refreshes = [];
  const dialogListeners = {};
  const eventSources = [];
  let nextHold = null;
  const context = vm.createContext({
    state: {
      selectedJobId: null,
      selectedJobDetail: null,
      selectedJobActivity: [],
      selectedJobStatus: null,
      selectedJobActivityHistory: null,
    },
    document: dom.document,
    jobContent,
    jobDialog: {
      open: false,
      label: "",
      addEventListener: (type, listener) => { dialogListeners[type] = listener; },
    },
    REFRESH_EVENTS: [],
    connectionDot: {},
    connectionLabel: {},
    showBlockedToast: () => {},
    EventSource: class {
      constructor(url) {
        this.url = url;
        this.listeners = {};
        eventSources.push(this);
      }

      addEventListener(type, listener) { this.listeners[type] = listener; }
    },
    customElements: { whenDefined: async () => {} },
    appUrl: (suffix) => `/proxy/8081/${suffix}`,
    escapeHtml: metrics.escapeHtml,
    formatDate: (value) => value,
    CSS: { escape: (value) => String(value).replace(/["\\]/g, "\\$&") },
    scheduleRefresh: () => { refreshes.push(true); },
    fetchJson: async (url, options = {}) => {
      const target = new URL(String(url), "http://dashboard.test");
      requests.push({ url: `${target.pathname}${target.search}`, method: options.method ?? "GET" });
      const [, encodedRunId, resource] = /\/api\/subagent-jobs\/([^/]+)(\/activity|\/permissions\/.+)?$/.exec(target.pathname);
      const record = jobs[decodeURIComponent(encodedRunId)];
      const saved = [...record.activity].sort((left, right) => left.sequence - right.sequence);
      // The server computes its response on arrival; a held response is delivered later.
      let response;
      if (resource === "/activity") {
        const before = Number(target.searchParams.get("before"));
        response = saved.filter((item) => item.sequence < before).slice(-Number(target.searchParams.get("limit")));
      } else if (resource) {
        record.resolved.add(decodeURIComponent(resource.split("/").at(-1)));
        response = {};
      } else {
        const answered = new Set(saved.filter((item) => item.permission_id && item.tool_status !== "pending")
          .map((item) => item.permission_id));
        response = {
          job: { ...record.job, status: record.status },
          activity: saved.slice(-100),
          pending_permissions: saved.filter((item) => item.kind === "permission" && item.tool_status === "pending"
            && !answered.has(item.permission_id) && !record.resolved.has(item.permission_id)),
        };
      }
      const hold = nextHold;
      nextHold = null;
      await hold;
      if (record.error) throw new Error(record.error);
      return JSON.parse(JSON.stringify(response));
    },
  });
  vm.runInContext(activitySource, context);
  return {
    context,
    dom,
    jobs,
    requests,
    refreshes,
    eventSources,
    dialogListeners,
    content: () => dom.activity,
    html: () => dom.activity?.innerHTML ?? "",
    // Copy into this realm so strict deep equality compares array contents, not prototypes.
    rows: () => [...context.state.selectedJobActivity],
    /** Deliver the next request's response only after the returned release function is called. */
    holdNext() {
      let release;
      nextHold = new Promise((resolve) => { release = resolve; });
      return release;
    },
    async click(target) {
      listeners.click({ target: typeof target === "string" ? dom.activity.querySelector(target) : target });
      await settle();
    },
    live(activity, runId = RUN_ID) {
      jobs[runId].activity.push(...activity);
      context.showSubagentActivity({ data: JSON.stringify({ payload: { run_id: runId, activity } }) });
    },
  };
}

test("an older page merged underneath keeps newer tool and permission states", async () => {
  const view = harness({
    [RUN_ID]: {
      status: "RUNNING",
      activity: entries(1, 200, {
        95: { kind: "tool", message: "Run tests", tool_call_id: "tool-tests", tool_status: "pending" },
        98: { kind: "tool", message: "Edit policy", tool_call_id: "tool-edit", tool_status: "pending" },
        99: {
          kind: "permission", message: "Edit policy", tool_call_id: "tool-edit", tool_status: "pending",
          permission_id: "permission-1", permission_options: OPTIONS,
        },
        150: { kind: "tool", message: "Use tool", tool_call_id: "tool-tests", tool_status: "completed" },
        160: {
          kind: "permission", message: "Edit policy", tool_call_id: "tool-edit", tool_status: "allow_once",
          permission_id: "permission-1",
        },
      }),
    },
  });
  await view.context.showJobDetail(RUN_ID);
  assert.deepEqual(view.rows().map((item) => item.sequence), sequences(101, 200));
  assert.match(view.html(), /<button type="button" data-load-earlier-activity aria-disabled="false"[^>]*>Load earlier</);

  await view.click("[data-load-earlier-activity]");

  assert.deepEqual(view.requests.at(-1), {
    url: "/proxy/8081/api/subagent-jobs/run%2F1/activity?before=101&limit=100", method: "GET",
  });
  const rows = new Map(view.rows().map((item) => [item.sequence, item]));
  assert.equal(rows.size, 197);
  assert.equal(rows.get(95).kind, "tool");
  assert.equal(rows.get(95).tool_status, "completed");
  assert.equal(rows.get(95).message, "Run tests");
  assert.equal(rows.get(98).kind, "permission");
  assert.equal(rows.get(98).tool_status, "allow_once");
  assert.equal(rows.get(98).permission_options.length, 0);
  for (const merged of [99, 150, 160]) assert.equal(rows.has(merged), false, merged);
  assert.doesNotMatch(view.html(), /data-permission-option-id/);
  assert.doesNotMatch(view.html(), />pending</);
  assert.match(view.html(), />completed</);
  assert.match(view.html(), />allow_once</);
  assert.doesNotMatch(view.html(), /data-load-earlier-activity|not retained/);
});

test("an Arena notice about where the run executes is labelled and stands out from the agent's updates", async () => {
  const notice = "OpenShell is installed but unusable (<gateway> unreachable); this run executes on the host without a sandbox.";
  const view = harness({
    [RUN_ID]: { status: "RUNNING", activity: [entry(1, { kind: "notice", message: notice }), entry(2)] },
  });
  await view.context.showJobDetail(RUN_ID);

  const [first, second] = view.html().split(/<li\b/).slice(1);
  assert.match(first, /data-activity-sequence="1"/);
  assert.match(first, />Notice</);
  assert.match(first, /bg-amber-500/);
  assert.match(first, /text-amber-700 dark:text-amber-300/);
  assert.ok(first.includes(notice.replace("<gateway>", "&lt;gateway&gt;")), "the message is shown, escaped");
  assert.match(second, /data-activity-sequence="2"/);
  assert.match(second, />Assistant</);
  assert.match(second, /bg-nvidia/);
  assert.doesNotMatch(second, /amber/);
});

test("permission requests without tool calls are resolved by their permission ID", () => {
  const view = harness({});
  const request = entry(4, {
    kind: "permission", message: "Run command", tool_status: "pending", permission_id: "permission-2",
    permission_options: OPTIONS,
  });
  const resolution = entry(9, {
    kind: "permission", message: "Run command", tool_status: "reject_once", permission_id: "permission-2",
  });

  const merged = view.context.mergeJobActivity(view.context.mergeJobActivity([], [request]), [resolution]);

  assert.equal(merged.length, 1);
  assert.equal(merged[0].sequence, 4);
  assert.equal(merged[0].tool_status, "reject_once");
  assert.equal(merged[0].permission_options.length, 0);
});

test("loaded rows are never dropped; only the newest rows are rendered until earlier rows are shown", async () => {
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 200) } });
  await view.context.showJobDetail(RUN_ID);

  view.live(entries(201, 350));
  assert.deepEqual(view.rows().map((item) => item.sequence), sequences(101, 350));
  assert.equal(view.content().querySelectorAll("[data-activity-sequence]").length, 200);
  assert.doesNotMatch(view.html(), /data-activity-sequence="150"/);
  assert.match(view.html(), /data-activity-sequence="151"/);
  // Loaded rows are revealed before any earlier page is requested.
  assert.match(view.html(), /<button type="button" data-show-earlier-activity[^>]*>Show 50 earlier rows</);
  assert.doesNotMatch(view.html(), /data-load-earlier-activity/);

  const requests = view.requests.length;
  view.content().querySelector("[data-show-earlier-activity]").focus();
  await view.click("[data-show-earlier-activity]");
  assert.equal(view.requests.length, requests);
  // Keyboard focus moves to the control that now loads earlier pages.
  assert.equal(view.dom.document.activeElement, view.content().querySelector("[data-load-earlier-activity]"));
  assert.equal(view.content().querySelectorAll("[data-activity-sequence]").length, 250);
  assert.doesNotMatch(view.html(), /data-show-earlier-activity/);

  // Once every loaded row is shown, the earlier-page control continues from the oldest one.
  await view.click("[data-load-earlier-activity]");
  assert.equal(view.requests.at(-1).url, "/proxy/8081/api/subagent-jobs/run%2F1/activity?before=101&limit=100");
  assert.deepEqual(view.rows().map((item) => item.sequence), sequences(1, 350));
  view.live([entry(351)]);
  assert.equal(view.content().querySelectorAll("[data-activity-sequence]").length, 351);
  assert.doesNotMatch(view.html(), /data-load-earlier-activity|data-show-earlier-activity|not retained/);
});

test("a permission resolved by a later update stays resolved when its earlier rows are loaded", async () => {
  const request = {
    kind: "permission", message: "Edit policy", tool_call_id: "tool-edit", tool_status: "pending",
    permission_id: "permission-1", permission_options: OPTIONS,
  };
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 150, { 60: request }) } });
  await view.context.showJobDetail(RUN_ID);
  assert.equal(view.rows()[0].sequence, 51);

  view.live([
    ...entries(151, 300),
    entry(301, { ...request, message: "Use tool", tool_status: "allow_once", permission_options: [] }),
  ]);
  const resolved = view.rows().find((item) => item.permission_id === "permission-1");
  assert.equal(resolved.sequence, 60);
  assert.equal(resolved.tool_status, "allow_once");
  assert.doesNotMatch(view.html(), /data-permission-option-id/);

  await view.click("[data-show-earlier-activity]");
  await view.click("[data-load-earlier-activity]");
  assert.equal(view.requests.at(-1).url, "/proxy/8081/api/subagent-jobs/run%2F1/activity?before=51&limit=100");
  assert.deepEqual(view.rows().map((item) => item.sequence), sequences(1, 300));
  assert.equal(view.rows()[59].tool_status, "allow_once");
  assert.equal(view.rows()[59].message, "Edit policy");
  assert.doesNotMatch(view.html(), /data-permission-option-id|>pending</);
  assert.match(view.html(), />allow_once</);
});

test("a refresh merges the latest page and keeps loaded pages and newer live updates", async () => {
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 200) } });
  await view.context.showJobDetail(RUN_ID);
  await view.context.loadEarlierJobActivity();
  assert.equal(view.rows().length, 200);

  view.jobs[RUN_ID].activity.push(...entries(201, 205));
  // A live update can arrive before a refresh response that was computed without it.
  view.context.showSubagentActivity({
    data: JSON.stringify({ payload: { run_id: RUN_ID, activity: [entry(206)] } }),
  });
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });

  assert.deepEqual(view.rows().map((item) => item.sequence), sequences(1, 206));
  assert.equal(view.context.state.selectedJobDetail.activity, view.context.state.selectedJobActivity);
  assert.match(view.html(), /data-activity-sequence="1"/);
  assert.match(view.html(), /data-activity-sequence="206"/);

  view.jobs[RUN_ID].activity.push(entry(206));
  const renders = view.dom.renders;
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.equal(view.dom.renders, renders, "an unchanged refresh leaves the dialog in place");
  assert.equal(view.rows().length, 206);
});

test("permission choices appear only while the job is live", async () => {
  const activity = () => [
    entry(1, { kind: "tool", message: "Edit policy", tool_call_id: "tool-edit", tool_status: "pending" }),
    entry(2, {
      kind: "permission", message: "Edit policy", tool_call_id: "tool-edit", tool_status: "pending",
      permission_id: "permission-1", permission_options: OPTIONS,
    }),
  ];
  for (const status of [...LIVE_STATUSES, ...TERMINAL_STATUSES]) {
    const view = harness({ [RUN_ID]: { status, activity: activity() } });
    await view.context.showJobDetail(RUN_ID);
    const live = LIVE_STATUSES.includes(status);
    assert.equal(/data-permission-option-id="allow"/.test(view.html()), live, status);
    assert.equal(view.html().includes(">Not resolved<"), !live, status);
    assert.equal(view.html().includes(">pending<"), live, status);
  }

  const view = harness({ [RUN_ID]: { status: "WAITING", activity: activity() } });
  await view.context.showJobDetail(RUN_ID);
  view.jobs[RUN_ID].status = "CANCELLED";
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.doesNotMatch(view.html(), /data-permission-option-id/);
  assert.match(view.html(), />Not resolved</);
});

test("empty, missing, earlier, and interrupted activity is labelled honestly", async () => {
  for (const [status, text] of [["DONE", "No activity was retained for this job."], ["RUNNING", "Waiting for live activity…"]]) {
    const view = harness({ [RUN_ID]: { status, activity: [] } });
    await view.context.showJobDetail(RUN_ID);
    assert.ok(view.html().includes(text), status);
    assert.doesNotMatch(view.html(), /No live activity was captured|data-load-earlier-activity/);
  }

  const gaps = harness({
    [RUN_ID]: { status: "DONE", activity: entries(1, 20).filter((item) => ![5, 6, 7, 12].includes(item.sequence)) },
  });
  await gaps.context.showJobDetail(RUN_ID);
  assertOrder(
    gaps.html(),
    'data-activity-sequence="4"', "3 updates were not retained.", 'data-activity-sequence="8"',
    'data-activity-sequence="11"', "1 update was not retained.", 'data-activity-sequence="13"',
  );

  const lost = harness({ [RUN_ID]: { status: "DONE", activity: entries(151, 200) } });
  await lost.context.showJobDetail(RUN_ID);
  assert.match(lost.html(), /data-load-earlier-activity/);
  await lost.context.loadEarlierJobActivity();
  assert.equal(lost.requests.at(-1).url, "/proxy/8081/api/subagent-jobs/run%2F1/activity?before=151&limit=100");
  assert.match(lost.html(), /Earlier activity was not retained\./);
  assert.doesNotMatch(lost.html(), /data-load-earlier-activity|updates? (?:was|were) not retained/);

  // Entries between an earlier page and the loaded list were not retained.
  const boundary = harness({ [RUN_ID]: { status: "DONE", activity: [...entries(1, 89), ...entries(100, 199)] } });
  await boundary.context.showJobDetail(RUN_ID);
  await boundary.context.loadEarlierJobActivity();
  assertOrder(
    boundary.html(), 'data-activity-sequence="89"', "10 updates were not retained.", 'data-activity-sequence="100"',
  );
  assert.doesNotMatch(boundary.html(), /Earlier activity was not retained|data-load-earlier-activity/);

  // A page shorter than its limit shows that nothing older was retained, without another request.
  const short = harness({ [RUN_ID]: { status: "DONE", activity: entries(40, 160) } });
  await short.context.showJobDetail(RUN_ID);
  await short.context.loadEarlierJobActivity();
  assert.equal(short.rows()[0].sequence, 40);
  assert.match(short.html(), /Earlier activity was not retained\./);
  assert.doesNotMatch(short.html(), /data-load-earlier-activity/);

  for (const activity of [[], entries(1, 3)]) {
    const interrupted = harness({ [RUN_ID]: { status: "INTERRUPTED", activity } });
    await interrupted.context.showJobDetail(RUN_ID);
    assert.match(interrupted.html(), /Updates from the last second before this job was interrupted may be missing\./);
  }
  const done = harness({ [RUN_ID]: { status: "DONE", activity: entries(1, 3) } });
  await done.context.showJobDetail(RUN_ID);
  assert.doesNotMatch(done.html(), /interrupted|not retained/);
});

test("activity text and earlier-page errors are escaped and the control can retry", async () => {
  const view = harness({
    [RUN_ID]: { status: "RUNNING", activity: entries(1, 150, { 150: { message: "<script>alert(1)</script>" } }) },
  });
  await view.context.showJobDetail(RUN_ID);
  assert.match(view.html(), /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);

  view.jobs[RUN_ID].error = '<img src=x onerror="alert(1)">';
  await view.context.loadEarlierJobActivity();
  assert.match(view.html(), /&lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;/);
  assert.doesNotMatch(view.html(), /<img|<script/);
  assert.match(view.html(), /data-load-earlier-activity aria-disabled="false"[^>]*>Load earlier</);

  delete view.jobs[RUN_ID].error;
  await view.context.loadEarlierJobActivity();
  assert.equal(view.rows()[0].sequence, 1);
  assert.doesNotMatch(view.html(), /onerror/);
});

test("live updates follow the latest entry only when the reader is already there", async () => {
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 200) } });
  await view.context.showJobDetail(RUN_ID);
  assert.ok(view.content().atBottom());

  view.live([entry(201)]);
  assert.ok(view.content().atBottom());

  view.content().scrollTop = 500;
  view.live([entry(202)]);
  assert.equal(view.content().scrollTop, 500);

  // The existing 24px rule treats a reader just above the end as following.
  view.content().scrollTop = view.content().scrollHeight - view.content().clientHeight - 20;
  view.live([entry(203)]);
  assert.ok(view.content().atBottom());

  // Loading earlier entries keeps the previously oldest entry where the reader left it.
  view.content().scrollTop = 0;
  const oldest = view.rows()[0].sequence;
  await view.click("[data-load-earlier-activity]");
  assert.equal(view.rows().length, 203);
  assert.equal(view.content().scrollTop, view.content().offsetOf(oldest));

  const reading = view.content().scrollTop;
  view.live([entry(204)]);
  assert.equal(view.content().scrollTop, reading);
});

test("resolving a permission keeps the reader's place", async () => {
  const view = harness({
    [RUN_ID]: {
      status: "WAITING",
      activity: entries(1, 60, {
        30: {
          kind: "permission", message: "Edit policy", tool_call_id: "tool-edit", tool_status: "pending",
          permission_id: "permission-1", permission_options: OPTIONS,
        },
      }),
    },
  });
  await view.context.showJobDetail(RUN_ID);
  view.content().scrollTop = view.content().offsetOf(30);
  const reading = view.content().scrollTop;

  await view.click('[data-permission-option-id="allow"]');

  assert.deepEqual(view.requests.at(-1), {
    url: "/proxy/8081/api/subagent-jobs/run%2F1/permissions/permission-1", method: "POST",
  });
  assert.doesNotMatch(view.html(), /data-permission-option-id/);
  assert.match(view.html(), />allow_once</);
  assert.equal(view.content().scrollTop, reading);

  // A refresh that redelivers the request before its decision is saved does not reopen it.
  view.jobs[RUN_ID].activity.push(entry(61));
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.match(view.html(), /data-activity-sequence="61"/);
  assert.doesNotMatch(view.html(), /data-permission-option-id/);
});

test("responses for a job that is no longer open are ignored", async () => {
  const view = harness({
    "run-a": { status: "RUNNING", activity: entries(1, 200, {}, "run-a") },
    "run-b": { status: "RUNNING", activity: entries(1, 3, {}, "run-b") },
  });
  await view.context.showJobDetail("run-a");

  const releasePage = view.holdNext();
  const loading = view.context.loadEarlierJobActivity();
  assert.match(view.html(), /aria-disabled="true"[^>]*>Loading earlier…</);
  await view.context.loadEarlierJobActivity();
  assert.equal(view.requests.filter((request) => request.url.includes("/activity?")).length, 1);

  await view.context.showJobDetail("run-b");
  releasePage();
  await loading;
  assert.deepEqual(view.rows().map((item) => item.run_id), ["run-b", "run-b", "run-b"]);
  assert.doesNotMatch(view.html(), /data-load-earlier-activity|Loading earlier/);

  // A slow first opening cannot replace a job that was opened after it.
  const releaseDetail = view.holdNext();
  const opening = view.context.showJobDetail("run-a");
  await view.context.showJobDetail("run-b");
  releaseDetail();
  await opening;
  assert.equal(view.context.state.selectedJobId, "run-b");
  assert.deepEqual(view.rows().map((item) => item.run_id), ["run-b", "run-b", "run-b"]);
  view.live([entry(4, {}, "run-b")], "run-b");
  assert.deepEqual(view.rows().map((item) => item.sequence), [1, 2, 3, 4]);
});

test("Load earlier is a native button that keeps keyboard focus through updates", async () => {
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 150) } });
  await view.context.showJobDetail(RUN_ID);
  assert.match(
    view.context.jobContent.innerHTML,
    /<div id="job-activity-content"[^>]* role="log" tabindex="0" aria-labelledby="job-activity-heading"/,
  );
  assert.match(view.html(), /<button type="button" data-load-earlier-activity/);
  const button = view.content().querySelector("[data-load-earlier-activity]");
  button.focus();

  view.live([entry(151)]);
  const replacement = view.content().querySelector("[data-load-earlier-activity]");
  assert.notEqual(replacement, button);
  assert.equal(view.dom.document.activeElement, replacement);

  view.jobs[RUN_ID].status = "WAITING";
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.equal(view.dom.document.activeElement, view.content().querySelector("[data-load-earlier-activity]"));

  // Enter and Space activate native buttons through the delegated click handler.
  await view.click(view.dom.document.activeElement);
  assert.deepEqual(view.rows().map((item) => item.sequence), sequences(1, 151));
  assert.equal(view.dom.document.activeElement, view.content());
});

test("pending permissions outside the loaded or rendered rows can still be answered", async () => {
  const request = {
    kind: "permission", message: "Run <command>", tool_status: "pending", permission_id: "permission-1",
    permission_options: OPTIONS,
  };
  const view = harness({ [RUN_ID]: { status: "WAITING", activity: entries(1, 300, { 50: request }) } });
  await view.context.showJobDetail(RUN_ID);
  assert.equal(view.rows()[0].sequence, 201);
  assert.match(view.html(), /data-activity-pending[\s\S]*Waiting for approval[\s\S]*Run &lt;command&gt;/);
  assert.equal(view.content().querySelectorAll('[data-permission-option-id="allow"]').length, 1);

  await view.click('[data-permission-option-id="allow"]');
  assert.deepEqual(view.requests.at(-1), {
    url: "/proxy/8081/api/subagent-jobs/run%2F1/permissions/permission-1", method: "POST",
  });
  assert.doesNotMatch(view.html(), /data-activity-pending|data-permission-option-id/);
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.doesNotMatch(view.html(), /data-activity-pending/);

  // A loaded request that is not rendered is shown once, apart from the rows, until its row is shown.
  const hidden = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 100, { 60: request }) } });
  await hidden.context.showJobDetail(RUN_ID);
  assert.doesNotMatch(hidden.html(), /data-activity-pending/);
  assert.equal(hidden.content().querySelectorAll('[data-permission-option-id="allow"]').length, 1);
  hidden.live(entries(101, 300));
  assert.doesNotMatch(hidden.html(), /data-activity-sequence="60"/);
  assert.match(hidden.html(), /data-activity-pending/);
  assert.equal(hidden.content().querySelectorAll('[data-permission-option-id="allow"]').length, 1);
  await hidden.click("[data-show-earlier-activity]");
  assert.doesNotMatch(hidden.html(), /data-activity-pending/);
  assert.equal(hidden.content().querySelectorAll('[data-permission-option-id="allow"]').length, 1);

  // A finished job lists the request without choices.
  const done = harness({ [RUN_ID]: { status: "FAIL", activity: entries(1, 300, { 50: request }) } });
  await done.context.showJobDetail(RUN_ID);
  assert.match(done.html(), /data-activity-pending[\s\S]*Not resolved/);
  assert.doesNotMatch(done.html(), /data-permission-option-id|Waiting for approval/);
});

test("live rows that move the rendered window keep the first visible row in place", async () => {
  const sliding = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 100) } });
  await sliding.context.showJobDetail(RUN_ID);
  sliding.live(entries(101, 250));
  sliding.content().scrollTop = sliding.content().offsetOf(100) + 5;
  sliding.live(entries(251, 260));
  assert.match(sliding.html(), /data-activity-sequence="61"/);
  assert.doesNotMatch(sliding.html(), /data-activity-sequence="60"/);
  assert.equal(sliding.content().scrollTop, sliding.content().offsetOf(100) + 5);
});

test("a gap note revealed above the reader does not move the first visible row", async () => {
  const gap = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 100) } });
  await gap.context.showJobDetail(RUN_ID);
  gap.live([entry(101), ...entries(103, 130)]);
  gap.content().scrollTop = gap.content().offsetOf(110);
  await gap.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assertOrder(gap.html(), 'data-activity-sequence="101"', "1 update was not retained.", 'data-activity-sequence="103"');
  assert.equal(gap.content().scrollTop, gap.content().offsetOf(110));
});

test("when the first visible row is merged into an earlier request, the next row keeps its place", async () => {
  const merged = harness({
    [RUN_ID]: {
      status: "DONE",
      activity: entries(1, 200, {
        98: {
          kind: "permission", message: "Edit policy", tool_status: "pending", permission_id: "permission-1",
          permission_options: OPTIONS,
        },
        150: { kind: "permission", message: "Edit policy", tool_status: "allow_once", permission_id: "permission-1" },
      }),
    },
  });
  await merged.context.showJobDetail(RUN_ID);
  merged.content().scrollTop = merged.content().offsetOf(150);
  await merged.click("[data-load-earlier-activity]");
  assert.doesNotMatch(merged.html(), /data-activity-sequence="150"/);
  assert.equal(merged.content().scrollTop, merged.content().offsetOf(151));
});

test("a live batch after missed batches reads the missing range from saved activity", async () => {
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 100) } });
  await view.context.showJobDetail(RUN_ID);
  view.jobs[RUN_ID].activity.push(...entries(101, 150));
  view.live([entry(151)]);
  await settle();
  assert.equal(view.requests.at(-1).url, "/proxy/8081/api/subagent-jobs/run%2F1/activity?before=151&limit=50");
  assert.deepEqual(view.rows().map((item) => item.sequence), sequences(1, 151));
  assert.match(view.html(), /data-activity-sequence="120"/);

  // Ranges larger than one page are read page by page; entries the server lacks are shown as not retained.
  view.jobs[RUN_ID].activity.push(...entries(152, 400).filter((item) => item.sequence !== 160));
  view.live([entry(401)]);
  for (let index = 0; index < 5; index++) await settle();
  assert.deepEqual(view.requests.slice(-3).map((request) => request.url.split("?")[1]), [
    "before=401&limit=100", "before=301&limit=100", "before=201&limit=49",
  ]);
  assert.equal(view.rows().length, 400);
  assert.deepEqual([...view.context.state.selectedJobActivityHistory.missing], [160]);
});

test("a missed request read after its newer decision keeps the decision", async () => {
  const request = {
    kind: "permission", message: "Edit policy", tool_call_id: "tool-edit", tool_status: "pending",
    permission_id: "permission-1", permission_options: OPTIONS,
  };
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 100) } });
  await view.context.showJobDetail(RUN_ID);
  view.jobs[RUN_ID].activity.push(...entries(101, 150, { 120: request }));
  view.live([entry(151, { ...request, message: "Use tool", tool_status: "allow_once", permission_options: [] })]);
  await settle();
  const row = view.rows().find((item) => item.permission_id === "permission-1");
  assert.equal(row.sequence, 120);
  assert.equal(row.tool_status, "allow_once");
  assert.equal(row.message, "Edit policy");
  assert.doesNotMatch(view.html(), /data-permission-option-id|data-activity-pending/);

  // The same request delivered again by a refresh does not reopen it.
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.equal(view.rows().find((item) => item.permission_id === "permission-1").tool_status, "allow_once");
  assert.doesNotMatch(view.html(), /data-permission-option-id/);
});

test("reconnecting refreshes the board and merges activity missed while disconnected", async () => {
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 100) } });
  await view.context.showJobDetail(RUN_ID);
  view.context.connectEventStream();
  const [eventSource] = view.eventSources;
  eventSource.onopen();
  assert.equal(view.refreshes.length, 0, "the first connection needs no refresh");

  eventSource.onerror();
  view.jobs[RUN_ID].activity.push(...entries(101, 350));
  eventSource.onopen();
  assert.equal(view.refreshes.length, 1);
  eventSource.onopen();
  assert.equal(view.refreshes.length, 1, "only a reconnection refreshes");

  // The Dashboard refresh merges the open job's latest page and reads the entries before it.
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.deepEqual(view.requests.slice(-2).map((request) => request.url.split("?")[1]), [
    "before=251&limit=100", "before=151&limit=50",
  ]);
  assert.deepEqual(view.rows().map((item) => item.sequence), sequences(1, 350));
  assert.doesNotMatch(view.html(), /not retained/);
});

test("a job that never started is not described as missing activity", async () => {
  for (const status of TERMINAL_STATUSES) {
    const view = harness({ [RUN_ID]: { status, started_at: null, activity: [] } });
    await view.context.showJobDetail(RUN_ID);
    assert.match(view.html(), /This job did not start\./, status);
    assert.doesNotMatch(view.html(), /No activity was retained|interrupted/, status);
  }
  const pending = harness({ [RUN_ID]: { status: "PENDING", started_at: null, activity: [] } });
  await pending.context.showJobDetail(RUN_ID);
  assert.match(pending.html(), /Waiting for live activity…/);
  assert.doesNotMatch(pending.html(), /did not start/);
});

test("a focused permission choice keeps focus when the activity is rendered again", async () => {
  const view = harness({
    [RUN_ID]: {
      status: "WAITING",
      activity: entries(1, 5, {
        3: {
          kind: "permission", message: "Edit policy", tool_status: "pending", permission_id: "permission-1",
          permission_options: OPTIONS,
        },
      }),
    },
  });
  await view.context.showJobDetail(RUN_ID);
  const allow = view.content().querySelector('[data-permission-option-id="allow"]');
  allow.focus();
  view.live([entry(6)]);
  const replacement = view.content().querySelector('[data-permission-option-id="allow"]');
  assert.notEqual(replacement, allow);
  assert.equal(view.dom.document.activeElement, replacement);

  view.jobs[RUN_ID].activity.push(entry(7));
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.equal(view.dom.document.activeElement, view.content().querySelector('[data-permission-option-id="allow"]'));
});

test("a slow failing opening of one job leaves a job opened after it intact", async () => {
  const view = harness({
    "run-a": { status: "RUNNING", activity: entries(1, 3, {}, "run-a"), error: "Job A failed to load" },
    "run-b": { status: "RUNNING", activity: entries(1, 3, {}, "run-b") },
  });
  const release = view.holdNext();
  const opening = view.context.showJobDetail("run-a");
  await view.context.showJobDetail("run-b");
  release();
  await opening;
  assert.equal(view.context.state.selectedJobId, "run-b");
  assert.doesNotMatch(view.context.jobContent.innerHTML, /Job A failed to load/);
  assert.match(view.html(), /data-activity-sequence="3"/);
  assert.deepEqual(view.rows().map((item) => item.run_id), ["run-b", "run-b", "run-b"]);
});

test("a refresh that only reveals a gap shows it", async () => {
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 100) } });
  await view.context.showJobDetail(RUN_ID);
  // One live batch carries entries on both sides of an entry that was never saved.
  view.live([entry(101), entry(103)]);
  await settle();
  assert.doesNotMatch(view.html(), /not retained/);
  const renders = view.dom.renders;
  await view.context.showJobDetail(RUN_ID, { preserveScroll: true });
  assert.equal(view.dom.renders, renders + 1);
  assertOrder(view.html(), 'data-activity-sequence="101"', "1 update was not retained.", 'data-activity-sequence="103"');
});

test("closing the dialog discards the open job's activity and ignores late responses", async () => {
  const view = harness({ [RUN_ID]: { status: "RUNNING", activity: entries(1, 200) } });
  await view.context.showJobDetail(RUN_ID);
  const release = view.holdNext();
  const loading = view.context.loadEarlierJobActivity();
  view.dialogListeners["wa-after-hide"]({ target: {} });
  assert.equal(view.rows().length, 100, "hide events from nested components are ignored");
  view.dialogListeners["wa-after-hide"]({ target: view.context.jobDialog });
  release();
  await loading;
  assert.equal(view.context.state.selectedJobId, null);
  assert.equal(view.context.state.selectedJobActivityHistory, null);
  assert.deepEqual(view.rows(), []);
});
