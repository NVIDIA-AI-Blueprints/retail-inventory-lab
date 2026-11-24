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
const boardSource = source.slice(
  source.indexOf("function renderExperimentCard("),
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
const boardRules = vm.createContext({});
vm.runInContext(
  fs.readFileSync(path.join(__dirname, "../inventory_arena/services/api/static/board.js"), "utf8")
    .replace(/\bexport\s+/g, ""),
  boardRules,
);
const statuses = ["DRAFT", "DEVELOP", "EVALUATE", "JUDGE", "SUCCESS", "FAIL"].map((status) => ({
  status,
  label: { EVALUATE: "Evaluation", JUDGE: "Judge" }[status] ?? status,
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

test("evaluation has its own column and retains cards when terminal columns are collapsed", () => {
  const board = { innerHTML: "" };
  const context = vm.createContext({
    state: {
      statuses,
      experiments: [experiment],
      collapsedStatuses: new Set(["SUCCESS", "FAIL"]),
      movingExperimentId: null,
    },
    board,
    boardControls: null,
    isDropStatus: boardRules.isDropStatus,
    escapeHtml: metrics.escapeHtml,
    statusPill: (status) => `<span>${metrics.escapeHtml(status.label)}</span>`,
    experimentActivity: () => ({ className: "activity-led--active", label: "Active subagent" }),
    metricMarkup: () => "",
    formatDate: (value) => value,
    relativeTime: () => "just now",
  });
  vm.runInContext(boardSource, context);

  context.renderKanban();

  assert.equal((board.innerHTML.match(/<section /g) ?? []).length, 6);
  const sections = board.innerHTML.split("<section ");
  const evaluation = sections.find((section) => section.includes('aria-labelledby="EVALUATE-heading"'));
  assert.match(evaluation, /id="EVALUATE-heading"[^>]*>Evaluation</);
  assert.match(evaluation, /data-kanban-toggle="EVALUATE" aria-expanded="true"/);
  assert.match(evaluation, /data-experiment-id="experiment-1"/);
  assert.match(evaluation, /draggable="true"/);
  assert.match(evaluation, /Frozen policy evaluation/);
  assert.equal(evaluation.includes("kanban-column--collapsed"), false);
  for (const status of ["DRAFT", "DEVELOP", "EVALUATE", "FAIL"]) {
    assert.match(board.innerHTML, new RegExp(`data-drop-status="${status}"`));
  }
  assert.doesNotMatch(board.innerHTML, /data-drop-status="(?:SUCCESS|JUDGE)"/);

  context.toggleKanbanColumn("EVALUATE");
  assert.equal(context.state.collapsedStatuses.has("EVALUATE"), true);
  assert.match(board.innerHTML, /data-kanban-toggle="EVALUATE" aria-expanded="false"/);
  context.toggleKanbanColumn("EVALUATE");
  assert.equal(context.state.collapsedStatuses.has("EVALUATE"), false);
  assert.match(board.innerHTML, /data-kanban-toggle="EVALUATE" aria-expanded="true"/);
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
    TONE_CLASSES: { neutral: "neutral", info: "info", warning: "warning", success: "success", danger: "danger" },
    ACTIVITY_TONE_CLASSES: { running: "running", done: "done", failed: "failed", judging: "judging" },
    renderArtifactActions: () => "",
    mergeJobActivity: (_existing, activityItems) => activityItems,
    renderJobActivity: () => "",
    scrollJobActivityToBottom: () => {},
    detailBlock: (value) => metrics.escapeHtml(value ?? ""),
    jsonDetailBlock: (value) => metrics.escapeHtml(JSON.stringify(value)),
    window: {},
  });
  vm.runInContext(markdownSource, context);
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
  assert.match(context.jobContent.innerHTML, /Stage<\/dt><dd[^>]*>Evaluation<\/dd>/);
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
  for (const author of ["user", "developer", "evaluator", "judge"]) {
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

test("judge activity appears in the conversation and a draft survives refresh", async () => {
  const { context } = detailHarness({
    experiment: { ...experiment, is_judging: true },
    developer_jobs: [],
    messages: [],
  });
  context.state.conversationDrafts = { [experiment.id]: { content: "Review the service level." } };

  await context.showExperimentDetail(experiment.id);

  assert.match(context.detailContent.innerHTML, /Judge<\/span>/);
  assert.match(context.detailContent.innerHTML, /Reviewing…/);
  assert.match(context.detailContent.innerHTML, /conversation-message__spinner/);
  assert.match(context.detailContent.innerHTML, /Review the service level\.<\/textarea>/);
  assert.match(context.detailContent.innerHTML, /New messages are saved for the next run/);
  assert.match(context.detailContent.innerHTML, /data-send-developer[^>]* disabled/);
  assert.doesNotMatch(context.detailContent.innerHTML, /data-save-message[^>]* disabled/);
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

test("saving during an active run records a message without dispatch or steering", async () => {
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

test("sending to development submits a new message or uses the saved conversation", async () => {
  for (const content of ["  Improve the policy.  ", ""]) {
    const view = composerHarness(content);

    await view.context.sendConversationMessage(view.form, true);

    assert.equal(view.requests[0].url, "/proxy/8081/api/experiments/experiment-1/dispatch");
    assert.deepEqual(view.requests[0].payload, content
      ? { subagent: "developer", message: "  Improve the policy.  ", message_id: "user-message-1" }
      : { subagent: "developer" });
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

test("empty saves do not submit and a pending send prevents double dispatch", async () => {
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
