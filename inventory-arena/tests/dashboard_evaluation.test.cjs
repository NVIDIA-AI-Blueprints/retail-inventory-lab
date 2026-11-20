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
  source.indexOf('detailContent.addEventListener("click"'),
);
const statuses = ["DRAFT", "DEVELOP", "EVALUATE", "SUCCESS", "FAIL"].map((status) => ({
  status,
  label: status === "EVALUATE" ? "Evaluation" : status,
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
    escapeHtml: metrics.escapeHtml,
    statusPill: (status) => `<span>${metrics.escapeHtml(status.label)}</span>`,
    experimentActivity: () => ({ className: "activity-led--active", label: "Active subagent" }),
    metricMarkup: () => "",
    formatDate: (value) => value,
    relativeTime: () => "just now",
  });
  vm.runInContext(boardSource, context);

  context.renderKanban();

  assert.equal((board.innerHTML.match(/<section /g) ?? []).length, 5);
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
  assert.doesNotMatch(board.innerHTML, /data-drop-status="SUCCESS"/);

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
    detailContent: { innerHTML: "" },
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
    ACTIVITY_TONE_CLASSES: { done: "done", failed: "failed", judging: "judging" },
    renderArtifactActions: () => "",
    mergeJobActivity: (_existing, activityItems) => activityItems,
    renderJobActivity: () => "",
    scrollJobActivityToBottom: () => {},
    detailBlock: (value) => metrics.escapeHtml(value ?? ""),
    jsonDetailBlock: (value) => metrics.escapeHtml(JSON.stringify(value)),
  });
  vm.runInContext(detailSource, context);
  return { context, requests };
}

test("evaluation jobs appear separately and expose their stage in job details", async () => {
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
  }, { job: evaluationJob, activity: [], judge: null });

  await context.showExperimentDetail(experiment.id);

  assert.match(context.detailContent.innerHTML, /Development jobs/);
  assert.match(context.detailContent.innerHTML, /Evaluation jobs/);
  assert.match(context.detailContent.innerHTML, /data-job-run-id="evaluation\/run 1"/);
  assert.match(context.detailContent.innerHTML, /View details for Evaluation job evaluation\/run 1/);
  assert.equal((context.detailContent.innerHTML.match(/data-job-run-id=/g) ?? []).length, 2);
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
  const { context } = detailHarness({}, { job: legacyJob, activity: [], judge: null });

  await context.showJobDetail(legacyJob.run_id);

  assert.equal(context.jobDialog.label, "Evaluation job");
  assert.match(context.jobContent.innerHTML, /Backend<\/dt><dd[^>]*>developer<\/dd>/);
  assert.match(context.jobContent.innerHTML, />Prompt<\/p>/);
  assert.match(context.jobContent.innerHTML, /Evaluate the frozen policy bundle/);
});
