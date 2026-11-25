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
const statusLabelSource = source.slice(
  source.indexOf("function statusLabel("),
  source.indexOf("function jobStatusTone("),
);
const blockSource = source.slice(
  source.indexOf("function blockedSummary("),
  source.indexOf("function renderExperimentCard("),
);
const toastSource = source.slice(
  source.indexOf("function showBlockedToast("),
  source.indexOf("function showSubagentActivity("),
);
const boardSource = source.slice(
  source.indexOf("function blockedSummary("),
  source.indexOf("function overallLeaderboardSort("),
);
const detailSource = source.slice(
  source.indexOf("function jobRoleLabel("),
  source.indexOf('detailContent.addEventListener("input"'),
);
const markdownSource = source.slice(
  source.indexOf("function renderMarkdown("),
  source.indexOf("function renderArtifactActions("),
);
const statuses = ["DRAFT", "DEVELOP", "EVALUATE", "JUDGE", "SUCCESS", "FAIL"].map((status) => ({
  status,
  label: status.charAt(0) + status.slice(1).toLowerCase(),
  description: `Experiments in ${status}`,
  tone: "info",
}));
const experiment = {
  id: "experiment-1",
  name: "Frozen policy evaluation",
  status: "EVALUATE",
  created_at: "2026-11-18T00:00:00Z",
  updated_at: "2026-11-18T00:01:00Z",
};

function boardHarness(experiments, collapsedStatuses = new Set()) {
  const board = { innerHTML: "" };
  const context = vm.createContext({
    state: { statuses, experiments, collapsedStatuses, movingExperimentId: null },
    board,
    boardControls: null,
    escapeHtml: metrics.escapeHtml,
    statusPill: (status) => `<span>${metrics.escapeHtml(status.label)}</span>`,
    experimentActivity: () => ({ className: "activity-led--active", label: "Active subagent" }),
    metricMarkup: () => "",
    formatDate: (value) => value,
    relativeTime: () => "just now",
  });
  vm.runInContext(statusLabelSource, context);
  vm.runInContext(boardSource, context);
  context.renderKanban();
  return { board, context, sections: board.innerHTML.split("<section ").slice(1) };
}

test("every column, including Judge and Success, is a drop target and keeps cards when collapsed", () => {
  const { board, context, sections } = boardHarness([experiment], new Set(["SUCCESS", "FAIL"]));

  assert.equal(sections.length, 6);
  assert.deepEqual(sections.map((section) => /data-drop-status="([A-Z]+)"/.exec(section)?.[1]), statuses.map(({ status }) => status));
  const judge = sections[3];
  assert.match(judge, /id="JUDGE-heading"[^>]*>Judge</);
  assert.match(judge, /data-drop-label="Judge"/);
  const evaluation = sections.find((section) => section.includes('aria-labelledby="EVALUATE-heading"'));
  assert.match(evaluation, /id="EVALUATE-heading"[^>]*>Evaluate</);
  assert.match(evaluation, /data-kanban-toggle="EVALUATE" aria-expanded="true"/);
  assert.match(evaluation, /data-experiment-id="experiment-1"/);
  assert.match(evaluation, /draggable="true"/);
  assert.match(evaluation, /Frozen policy evaluation/);
  assert.equal(evaluation.includes("kanban-column--collapsed"), false);
  assert.doesNotMatch(evaluation, /experiment-card__blocked/);

  context.toggleKanbanColumn("EVALUATE");
  assert.equal(context.state.collapsedStatuses.has("EVALUATE"), true);
  assert.match(board.innerHTML, /data-kanban-toggle="EVALUATE" aria-expanded="false"/);
  context.toggleKanbanColumn("EVALUATE");
  assert.equal(context.state.collapsedStatuses.has("EVALUATE"), false);
  assert.match(board.innerHTML, /data-kanban-toggle="EVALUATE" aria-expanded="true"/);
});

test("a blocked card names its stage and previews the escaped reason", () => {
  const reason = `Seeds <leaked> into the policy.\n${"Long evidence. ".repeat(20)}`;
  const blocked = {
    ...experiment, status: "JUDGE", is_blocked: true,
    block: { stage: "JUDGE", reason, created_at: "2026-11-18T00:02:00Z" },
  };
  const { sections } = boardHarness([blocked]);
  const judge = sections[3];

  const card = /<span class="experiment-card__blocked" title="([^"]*)">([^<]*)<\/span>/.exec(judge);
  assert.ok(card, "the card shows the block");
  assert.equal(card[1], metrics.escapeHtml(`Blocked in Judge: ${reason}`));
  assert.ok(card[2].startsWith("Blocked in Judge: Seeds &lt;leaked&gt; into the policy. Long evidence."));
  assert.ok(card[2].endsWith("…"));
  assert.doesNotMatch(card[2], /\n/);
  assert.doesNotMatch(judge, /<leaked>/);

  const { sections: withoutReason } = boardHarness([{ ...blocked, block: { stage: "JUDGE", reason: "" } }]);
  assert.match(withoutReason[3], /<span class="experiment-card__blocked" title="Blocked in Judge">Blocked in Judge<\/span>/);
});

test("a blocked notification names the stage, previews the reason, and opens the experiment", () => {
  const toasts = [];
  const opened = [];
  const toastRegion = {
    children: toasts,
    prepend(toast) { toasts.unshift(toast); },
    get lastElementChild() { return toasts.at(-1); },
  };
  const createElement = () => {
    const toast = {
      attributes: {},
      listeners: {},
      setAttribute(name, value) { this.attributes[name] = value; },
      querySelector: (selector) => ({ addEventListener: (_type, handler) => { toast.listeners[selector] = handler; } }),
      remove() { toasts.splice(toasts.indexOf(toast), 1); },
    };
    return toast;
  };
  // Statuses have not loaded yet, so the label comes from the status itself.
  const context = vm.createContext({
    state: { statuses: [] },
    toastRegion,
    escapeHtml: metrics.escapeHtml,
    showExperimentDetail: (id) => { opened.push(id); },
    window: { setTimeout: () => {} },
    document: { createElement },
  });
  vm.runInContext(statusLabelSource, context);
  vm.runInContext(blockSource, context);
  vm.runInContext(toastSource, context);
  const record = { id: "experiment-1", name: "Seeded <policy>", block: { stage: "JUDGE", reason: `Leaked\nseeds ${"x".repeat(200)}` } };

  context.showBlockedToast({ data: JSON.stringify({ topic: "experiments.blocked", payload: record }) });

  const [toast] = toasts;
  assert.equal(toast.className, "blocked-toast");
  assert.equal(toast.attributes.role, "alert");
  assert.match(toast.innerHTML, /blocked-toast__title">Blocked in Judge</);
  assert.match(toast.innerHTML, /<strong>Seeded &lt;policy&gt;<\/strong>: Leaked seeds x+…</);
  assert.match(toast.innerHTML, /aria-label="Open blocked experiment Seeded &lt;policy&gt;"/);
  assert.doesNotMatch(toast.innerHTML, /disabled/);
  toast.listeners[".blocked-toast__open"]();
  assert.deepEqual(opened, ["experiment-1"]);
  assert.equal(toasts.length, 0);

  context.showBlockedToast({ data: "not json" });
  assert.match(toasts[0].innerHTML, /blocked-toast__title">Experiment blocked</);
  assert.match(toasts[0].innerHTML, /Unknown experiment<\/strong>: Retry the stage or move the experiment\./);
  assert.match(toasts[0].innerHTML, /class="blocked-toast__open" disabled/);
});

function detailHarness(activity, jobDetail) {
  const requests = [];
  const context = vm.createContext({
    state: { statuses, definitions: [] },
    detailDrawer: { open: false },
    detailContent: { innerHTML: "", querySelector: () => null, querySelectorAll: () => [] },
    jobDialog: { open: false },
    jobContent: { innerHTML: "" },
    customElements: { whenDefined: async () => {} },
    fetchJson: async (url) => {
      requests.push(url);
      return url.includes("subagent-jobs/") ? jobDetail : activity;
    },
    appUrl: (suffix) => `/proxy/8081/${suffix}`,
    metrics,
    escapeHtml: metrics.escapeHtml,
    formatDate: (value) => value,
    statusPill: (status) => `<span>${metrics.escapeHtml(status.label)}</span>`,
    jobStatusTone: () => "done",
    LIVE_JOB_STATUSES: ["PENDING", "RUNNING", "WAITING"],
    renderArtifactActions: () => "",
    mergeJobActivity: (_existing, activityItems) => activityItems,
    renderJobActivity: () => "",
    scrollJobActivityToBottom: () => {},
    detailBlock: (value) => metrics.escapeHtml(value ?? ""),
    jsonDetailBlock: (value) => metrics.escapeHtml(JSON.stringify(value)),
    window: {},
  });
  vm.runInContext(markdownSource, context);
  vm.runInContext(statusLabelSource, context);
  vm.runInContext(blockSource, context);
  vm.runInContext(detailSource, context);
  return { context, requests };
}

test("conversation shows active evaluation and preserves run details", async () => {
  const developerJob = {
    run_id: "development-run",
    subagent: "developer",
    status: "DONE",
    prompt: "Implement a policy",
    created_at: experiment.created_at,
    launch_metadata: { experiment_job_role: "developer" },
  };
  const evaluationJob = {
    ...developerJob,
    run_id: "evaluation/run 1",
    subagent: "evaluator",
    status: "RUNNING",
    prompt: JSON.stringify({
      schema_version: 1,
      request_id: "request-1",
      evaluation_path: "evaluation",
      inputs: { predictions: "data/predictions.csv" },
      input_hashes: { "evaluation/run.sh": "a".repeat(64), "data/predictions.csv": "b".repeat(64) },
      runner: ["bash", "evaluation/run.sh"],
      result_path: "runs/example/evaluation-request-1/evaluation.json",
      log_path: "runs/example/evaluation-request-1.log",
    }),
    launch_metadata: {
      experiment_job_role: "evaluator",
      evaluation_request_id: "request-1",
      evaluation_result_path: "runs/example/evaluation-request-1/evaluation.json",
      evaluation_log_path: "runs/example/evaluation-request-1.log",
    },
  };
  const { context, requests } = detailHarness({
    experiment,
    developer_jobs: [developerJob],
    evaluator_jobs: [evaluationJob],
  }, { job: evaluationJob, activity: [] });

  await context.showExperimentDetail(experiment.id);

  assert.doesNotMatch(context.detailContent.innerHTML, /Experiment details and runs|Development jobs|Evaluation jobs/);
  assert.match(context.detailContent.innerHTML, /data-job-run-id="evaluation\/run 1"/);
  assert.match(context.detailContent.innerHTML, /View Evaluation run details/);
  assert.match(context.detailContent.innerHTML, /conversation-message__spinner/);
  assert.match(context.detailContent.innerHTML, /Working…/);
  assert.equal((context.detailContent.innerHTML.match(/data-job-run-id=/g) ?? []).length, 1);
  assert.match(context.detailContent.innerHTML, /data-delete-experiment-id="experiment-1"/);
  assert.doesNotMatch(context.detailContent.innerHTML, /data-(?:stop|restart)-experiment-id/);

  await context.showJobDetail(evaluationJob.run_id);

  assert.equal(context.jobDialog.label, "Evaluation job");
  assert.match(context.jobContent.innerHTML, /Backend<\/dt><dd[^>]*>evaluator<\/dd>/);
  assert.match(context.jobContent.innerHTML, />Execution request<\/p>/);
  assert.match(context.jobContent.innerHTML, /evaluation_path/);
  assert.match(context.jobContent.innerHTML, /evaluation\/run.sh/);
  assert.match(context.jobContent.innerHTML, /data\/predictions.csv/);
  assert.match(context.jobContent.innerHTML, /runs\/example\/evaluation-request-1\/evaluation.json/);
  assert.match(context.jobContent.innerHTML, /runs\/example\/evaluation-request-1.log/);
  assert.equal(requests[1], "/proxy/8081/api/subagent-jobs/evaluation%2Frun%201");
});

test("older experiment activity without evaluation jobs still renders", async () => {
  const { context } = detailHarness({ experiment, developer_jobs: [] });

  await context.showExperimentDetail(experiment.id);

  assert.match(context.detailContent.innerHTML, /Frozen policy evaluation|experiment-1/);
  assert.equal(context.detailContent.innerHTML.includes("Evaluation jobs"), false);
});

test("older evaluator agent jobs preserve their original prompt and backend", async () => {
  const legacyJob = {
    run_id: "legacy-evaluation-run",
    subagent: "developer",
    status: "DONE",
    prompt: "Evaluate the frozen policy bundle",
    created_at: experiment.created_at,
    launch_metadata: { experiment_job_role: "evaluator" },
  };
  const { context } = detailHarness({}, { job: legacyJob, activity: [] });

  await context.showJobDetail(legacyJob.run_id);

  assert.equal(context.jobDialog.label, "Evaluation job");
  assert.match(context.jobContent.innerHTML, /Backend<\/dt><dd[^>]*>developer<\/dd>/);
  assert.match(context.jobContent.innerHTML, />Prompt<\/p>/);
  assert.match(context.jobContent.innerHTML, /Evaluate the frozen policy bundle/);
});

test("conversation orders final messages, labels authors, and escapes their contents", async () => {
  const { context } = detailHarness({
    experiment,
    developer_jobs: [],
    messages: [
      { id: "judge-1", author: "judge", content: "Run official evaluation.", created_at: "2026-11-18T00:03:00Z", run_id: "run-1" },
      { id: "user-1", author: "user", content: "Train <script>alert(1)</script>", created_at: "2026-11-18T00:01:00Z" },
      { id: "developer-1", author: "developer", content: "The policy is ready.", created_at: "2026-11-18T00:02:00Z", run_id: "run-1" },
    ],
  });

  await context.showExperimentDetail(experiment.id);

  const html = context.detailContent.innerHTML;
  assert.ok(html.indexOf("Train &lt;script&gt;") < html.indexOf("The policy is ready."));
  assert.ok(html.indexOf("The policy is ready.") < html.indexOf("Run official evaluation."));
  assert.match(html, /User<\/span>/);
  assert.match(html, /Developer<\/span>/);
  assert.match(html, /Judge<\/span>/);
  assert.match(html, /conversation-message--user/);
  assert.match(html, /View Developer run details/);
  assert.match(html, /View Judge run details/);
  assert.doesNotMatch(html, /<script\b/i);
  assert.doesNotMatch(html, /conversation-message__spinner/);
});

test("evaluation replies use the sanitized Markdown renderer for JSON code blocks", () => {
  const { context } = detailHarness({ experiment });
  const content = 'The evaluation completed successfully:\n\n```json\n{\n  "metrics": {\n    "score": 2\n  }\n}\n```';
  const rendered = '<p>The evaluation completed successfully:</p><pre><code class="language-json">{\n  "metrics": {\n    "score": 2\n  }\n}\n</code></pre>';
  const calls = [];
  context.window.marked = { parse: (markdown) => { calls.push(markdown); return rendered; } };
  context.window.DOMPurify = { sanitize: (html) => { calls.push(html); return html; } };

  const html = context.renderConversationMessage({ author: "evaluator", content, run_id: "evaluation-1" });

  assert.deepEqual(calls, [content, rendered]);
  assert.match(html, /<pre><code class="language-json">/);
  assert.match(html, /\n    "score": 2\n/);
  assert.match(html, /data-job-run-id="evaluation-1"/);
  assert.doesNotMatch(html, /```/);
});

test("conversation participants have distinct local avatars and safe role styling", () => {
  const { context } = detailHarness({ experiment });
  for (const author of ["user", "developer", "evaluator", "judge", "arena"]) {
    const html = context.renderConversationMessage({ author, content: "Ready." });
    assert.ok(html.includes(`src="/proxy/8081/avatar-${author}.svg"`));
    assert.ok(html.includes(`data-author="${author}"`));
    assert.match(html, /width="36" height="36" alt=""/);
  }
  const unknown = context.renderConversationMessage({ author: "custom-worker", content: "Ready." });
  assert.match(unknown, /avatar-agent\.svg/);
  assert.match(unknown, /data-author="agent"/);
  assert.doesNotMatch(unknown, /avatar-custom-worker/);
});

test("evaluation failures escape stderr when Markdown dependencies are unavailable", () => {
  const { context } = detailHarness({ experiment });
  const html = context.renderConversationMessage({
    author: "evaluator", content: 'The evaluation failed:\n\n```text\n<ScRiPt>alert("stderr")</ScRiPt>\n```',
    run_id: "evaluation-1",
  });

  assert.match(html, /The evaluation failed:/);
  assert.match(html, /&lt;script&gt;/i);
  assert.doesNotMatch(html, /<script\b/i);
});

test("a running judge appears in the conversation like other workers, and a draft survives refresh", async () => {
  const judgeJob = {
    run_id: "judge/run 1",
    subagent: "judge",
    status: "RUNNING",
    prompt: "Review the experiment.",
    created_at: "2026-11-18T00:02:00Z",
    started_at: "2026-11-18T00:02:01Z",
    launch_metadata: { experiment_id: experiment.id, experiment_job_role: "judge" },
  };
  const { context } = detailHarness({
    experiment: { ...experiment, status: "JUDGE", is_judging: true },
    developer_jobs: [],
    evaluator_jobs: [],
    judge_jobs: [judgeJob],
    messages: [],
  });
  context.state.conversationDrafts = { [experiment.id]: { content: "Review the service level." } };

  await context.showExperimentDetail(experiment.id);

  const html = context.detailContent.innerHTML;
  assert.match(html, /data-author="judge"/);
  assert.match(html, /Judge<\/span>/);
  assert.match(html, /Working…/);
  assert.match(html, /conversation-message__spinner/);
  assert.match(html, /data-job-run-id="judge\/run 1"/);
  assert.match(html, /View Judge run details/);
  assert.doesNotMatch(html, /Reviewing…/);
  assert.match(html, />Running<\/span>/);
  assert.match(html, /Review the service level\.<\/textarea>/);
  assert.match(html, /New messages are saved for the next run/);
  assert.match(html, /data-send-developer[^>]* disabled/);
  assert.doesNotMatch(html, /data-save-message[^>]* disabled/);
  assert.doesNotMatch(html, /data-delete-experiment-id/);
});

test("a judge job's details render like other worker jobs", async () => {
  const judgeJob = {
    run_id: "judge-run", subagent: "judge", status: "DONE", prompt: "Review the experiment.",
    created_at: experiment.created_at, response: "Moved the experiment to Success.",
    launch_metadata: { experiment_id: experiment.id, experiment_job_role: "judge" },
  };
  const { context } = detailHarness({}, { job: judgeJob, activity: [], pending_permissions: [] });

  await context.showJobDetail(judgeJob.run_id);

  assert.equal(context.jobDialog.label, "Judge job");
  assert.match(context.jobContent.innerHTML, /Backend<\/dt><dd[^>]*>judge<\/dd>/);
  assert.match(context.jobContent.innerHTML, />Prompt<\/p>/);
  assert.match(context.jobContent.innerHTML, /Moved the experiment to Success\./);
  assert.doesNotMatch(context.jobContent.innerHTML, /Judge lifecycle|Judge:|judge evaluation has been queued/);
});

test("Arena notices have their own label, avatar, and related run link", async () => {
  const { context } = detailHarness({
    experiment,
    developer_jobs: [],
    messages: [{
      id: "arena-1", author: "arena", content: "The evaluation failed <stderr>; returning to Develop.",
      created_at: "2026-11-18T00:03:00Z", run_id: "evaluation-run",
    }],
  });

  await context.showExperimentDetail(experiment.id);

  const html = context.detailContent.innerHTML;
  assert.match(html, /data-author="arena"/);
  assert.match(html, /avatar-arena\.svg/);
  assert.match(html, /conversation-message__author[^>]*>Arena<\/span>/);
  assert.match(html, /aria-label="View related run details"/);
  assert.match(html, /&lt;stderr&gt;/);
});

test("a blocked experiment explains its stage and offers to retry it", async () => {
  const blocked = {
    ...experiment,
    status: "EVALUATE",
    is_blocked: true,
    block: { stage: "EVALUATE", reason: "The runner exited <1>.\nSee the log.", created_at: "2026-11-18T00:04:00Z" },
  };
  const { context } = detailHarness({ experiment: blocked, developer_jobs: [], messages: [] });

  await context.showExperimentDetail(experiment.id);

  const banner = /<section[^>]*data-experiment-block[\s\S]*?<\/section>/.exec(context.detailContent.innerHTML)?.[0];
  assert.ok(banner, "the block is shown");
  assert.match(banner, /Blocked in Evaluate: The runner exited &lt;1&gt;\.\nSee the log\./);
  assert.match(banner, /<time datetime="2026-11-18T00:04:00Z">/);
  assert.match(banner, /data-retry-experiment-id="experiment-1"[^>]*>Retry</);
  assert.match(banner, /data-retry-feedback/);
  assert.match(context.detailContent.innerHTML, />Blocked<\/span>/);
  assert.doesNotMatch(context.detailContent.innerHTML, /Rerun judge|data-resume-judge/);

  const unblocked = detailHarness({ experiment, developer_jobs: [], messages: [] });
  await unblocked.context.showExperimentDetail(experiment.id);
  assert.doesNotMatch(unblocked.context.detailContent.innerHTML, /data-experiment-block|data-retry-experiment-id/);
});

test("developer job details omit the sidebar conversation and retain execution output", async () => {
  const job = {
    run_id: "run-1", subagent: "developer", status: "DONE", prompt: "",
    created_at: experiment.created_at, launch_metadata: {}, response: "Policy exported.",
    messages: [{ id: "user-1", author: "user", content: "Train this policy.", created_at: experiment.created_at }],
  };
  const { context } = detailHarness({}, { job, activity: [] });

  await context.showJobDetail(job.run_id);

  assert.doesNotMatch(context.jobContent.innerHTML, />Conversation<\/p>/);
  assert.doesNotMatch(context.jobContent.innerHTML, /Train this policy\./);
  assert.match(context.jobContent.innerHTML, /Policy exported\./);
  assert.match(context.jobContent.innerHTML, /Launch metadata/);
});

test("long messages expand independently and keep their state when rendered again", () => {
  const { context } = detailHarness({ experiment });
  const content = { scrollHeight: 260, dataset: { expanded: "false" } };
  const shortContent = { scrollHeight: 40 };
  const attributes = new Map([["aria-expanded", "false"]]);
  const button = {
    hidden: true,
    getAttribute: (name) => attributes.get(name),
    setAttribute: (name, value) => attributes.set(name, value),
    closest: () => entry,
  };
  const shortButton = { hidden: true };
  const entry = {
    dataset: { conversationMessageId: ":long-message" },
    querySelector: (selector) => selector === "[data-toggle-message]" ? button : content,
  };
  const shortEntry = {
    querySelector: (selector) => selector === "[data-toggle-message]" ? shortButton : shortContent,
  };
  context.getComputedStyle = () => ({ lineHeight: "20px" });
  context.detailContent.querySelectorAll = () => [entry, shortEntry];

  context.updateConversationMessageLimits();
  assert.equal(button.hidden, false);
  assert.equal(shortButton.hidden, true);

  context.toggleConversationMessage(button);
  assert.equal(content.dataset.expanded, "true");
  assert.equal(attributes.get("aria-expanded"), "true");
  assert.equal(button.textContent, "Less");
  assert.match(context.renderConversationMessage({
    id: "long-message", author: "developer", content: "Long response", run_id: "run-1",
  }), /data-expanded="true"/);

  context.toggleConversationMessage(button);
  assert.equal(content.dataset.expanded, "false");
  assert.equal(attributes.get("aria-expanded"), "false");
  assert.equal(button.textContent, "More");
  assert.equal(context.state.expandedConversationMessages.size, 0);
});

function composerHarness(content, { running = false } = {}) {
  const activity = { experiment: { ...experiment, is_running: running }, developer_jobs: [], messages: [] };
  const { context } = detailHarness(activity);
  const requests = [];
  const field = { value: content, focus() {} };
  const feedback = { textContent: "" };
  const sendButton = { disabled: running };
  const form = {
    dataset: { experimentConversation: experiment.id },
    elements: [field, sendButton, {}],
    setAttribute() {},
    removeAttribute() {},
    querySelector(selector) {
      return {
        "[data-experiment-message]": field,
        "[data-conversation-feedback]": feedback,
        "[data-send-developer]": sendButton,
      }[selector];
    },
  };
  context.state.selectedExperimentId = experiment.id;
  context.state.selectedActivity = activity;
  context.detailContent.querySelector = () => form;
  context.crypto = { randomUUID: () => "user-message-1" };
  context.refresh = async () => {};
  context.fetchJson = async (url, options) => requests.push({ url, payload: JSON.parse(options.body) });
  return { context, form, field, feedback, sendButton, requests };
}

test("saving during an active run records a message without moving the experiment", async () => {
  const view = composerHarness("  Check the validation split.  ", { running: true });

  await view.context.sendConversationMessage(view.form);

  assert.deepEqual(view.requests, [{
    url: "/proxy/8081/api/experiments/experiment-1/messages",
    payload: { content: "  Check the validation split.  ", message_id: "user-message-1" },
  }]);
  assert.equal(view.context.state.conversationDrafts[experiment.id], undefined);
  assert.equal(view.field.disabled, false);
  assert.equal(view.sendButton.disabled, true);
});

test("sending to the developer moves the experiment to Develop with a new message or the saved conversation", async () => {
  for (const content of ["  Improve the policy.  ", ""]) {
    const view = composerHarness(content);

    await view.context.sendConversationMessage(view.form, true);

    assert.equal(view.requests[0].url, "/proxy/8081/api/experiments/experiment-1/move");
    assert.deepEqual(view.requests[0].payload, content
      ? { column: "DEVELOP", message: "  Improve the policy.  ", message_id: "user-message-1" }
      : { column: "DEVELOP" });
  }
});

test("a rejected send retains the draft and reuses its message id on retry", async () => {
  const view = composerHarness("Try a different learning rate.");
  const payloads = [];
  view.context.fetchJson = async (_url, options) => {
    payloads.push(JSON.parse(options.body));
    if (payloads.length === 1) throw new Error("Another job is running.");
  };

  await view.context.sendConversationMessage(view.form, true);

  assert.equal(view.feedback.textContent, "Another job is running.");
  assert.equal(view.context.state.conversationDrafts[experiment.id].content, view.field.value);
  assert.equal(view.field.disabled, false);
  await view.context.sendConversationMessage(view.form, true);
  assert.equal(payloads.length, 2);
  assert.deepEqual(payloads[0], payloads[1]);
});

test("empty saves do not submit and a pending send prevents a second send", async () => {
  const empty = composerHarness("   ");
  await empty.context.sendConversationMessage(empty.form);
  assert.equal(empty.requests.length, 0);
  assert.equal(empty.feedback.textContent, "Enter a message to save.");

  const view = composerHarness("Train the candidate.");
  let release;
  let submissions = 0;
  view.context.fetchJson = async () => {
    submissions++;
    await new Promise((resolve) => { release = resolve; });
  };
  const pending = view.context.sendConversationMessage(view.form, true);
  await view.context.sendConversationMessage(view.form, true);
  assert.equal(submissions, 1);
  assert.equal(view.form.elements.every((control) => control.disabled), true);
  release();
  await pending;
});
