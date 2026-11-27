// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const staticDirectory = path.join(__dirname, "../inventory_arena/services/api/static");
// The status list Arena serves, generated from its stage table and checked against it by test_dashboard_stages.
const STAGES = Object.fromEntries(
  JSON.parse(fs.readFileSync(path.join(__dirname, "dashboard_stages.json"), "utf8")).map((stage) => [stage.status, stage]),
);
const COLUMNS = Object.keys(STAGES);

function boardModule() {
  const source = fs.readFileSync(path.join(staticDirectory, "board.js"), "utf8");
  const context = vm.createContext({ setTimeout });
  vm.runInContext(source.replace(/\bexport\s+/g, ""), context);
  return context;
}

function interactionHarness(status = "DEVELOP", { evaluated = true } = {}) {
  const listeners = new Map();
  const moves = [];
  const feedback = [];
  const endedIds = [];
  let busy = false;
  let ended = 0;
  const experiment = { id: "experiment-1", status, evaluation: evaluated ? { request_id: "request-1" } : null };
  const element = (dataset = {}, parent = null) => ({
    dataset,
    parent,
    classes: new Set(),
    classList: {
      toggle(name, force) { this.owner.classes[force ? "add" : "delete"](name); },
    },
    closest(selector) {
      if (selector === "[data-experiment-id]" && this.dataset.experimentId) return this;
      if (selector === "[data-drop-status]" && this.dataset.dropStatus) return this;
      return this.parent?.closest(selector) ?? null;
    },
    scrollIntoView() { this.scrolled = true; },
  });
  const columns = COLUMNS.map((column) => element({ dropStatus: column, dropLabel: column }));
  const card = element({ experimentId: experiment.id });
  // The board's space between columns is not a drop target.
  const outside = element();
  for (const node of [...columns, card, outside]) node.classList.owner = node;
  // The board spans the viewport from x=0 to x=1000; animation frames run when the test calls runFrame.
  const frames = [];
  const view = {
    innerWidth: 1000,
    requestAnimationFrame: (callback) => frames.push(callback),
    cancelAnimationFrame: (id) => { frames[id - 1] = null; },
  };
  const pageListeners = new Map();
  const board = {
    scrollLeft: 0,
    style: { scrollSnapType: "" },
    ownerDocument: { defaultView: view, addEventListener: (name, handler) => { pageListeners.set(name, handler); } },
    getBoundingClientRect: () => ({ left: 0, right: 1000 }),
    querySelectorAll: () => columns,
    contains: (target) => [...columns, card, outside].includes(target),
    addEventListener: (name, handler) => { listeners.set(name, handler); },
  };
  const dragPointer = (clientX) => pageListeners.get("dragover")({ clientX });
  const runFrame = () => {
    const pending = frames.splice(0).filter(Boolean);
    for (const callback of pending) callback();
    return pending.length;
  };
  const controller = boardModule().attachExperimentBoard({
    board,
    getExperiment: (id) => id === experiment.id ? experiment : null,
    getStage: (status) => STAGES[status],
    onMove: (...args) => { moves.push(args); },
    onFeedback: (message) => { feedback.push(message); },
    isBusy: () => busy,
    onInteractionEnd: (id) => { ended++; endedIds.push(id); },
  });
  const transfer = {
    values: new Map(),
    setData(type, value) { this.values.set(type, value); },
    getData(type) { return this.values.get(type) ?? ""; },
  };
  const emit = (name, target = card, options = {}) => {
    const event = {
      target,
      dataTransfer: transfer,
      prevented: false,
      stopped: false,
      preventDefault() { this.prevented = true; },
      stopImmediatePropagation() { this.stopped = true; },
      ...options,
    };
    listeners.get(name)(event);
    return event;
  };
  const column = (name) => columns.find((item) => item.dataset.dropStatus === name);
  return {
    controller, experiment, columns, column, card, outside, moves, feedback, endedIds, emit, transfer, board,
    dragPointer, runFrame,
    setBusy: (value) => { busy = value; }, ended: () => ended,
  };
}

function actionHarness({
  status = "DEVELOP", blocked = false, evaluated = true, move = null, requestError = null, receipt = null,
} = {}) {
  const dashboard = fs.readFileSync(path.join(staticDirectory, "dashboard.js"), "utf8");
  const source = [
    ["function blockedSummary(", "function renderExperimentCard("],
    ["async function moveExperiment(", "async function deleteExperiment("],
  ].map(([start, end]) => dashboard.slice(dashboard.indexOf(start), dashboard.indexOf(end))).join("\n");
  const experiment = {
    id: "experiment/a b", name: "Candidate", status, is_blocked: blocked, evaluation: evaluated ? {} : null,
  };
  const requests = [];
  const prompts = [];
  const focusedSelectors = [];
  let refreshes = 0;
  const context = vm.createContext({
    state: { experiments: [experiment], movingExperimentId: null, selectedActivity: { experiment } },
    boardFeedback: { textContent: "" },
    board: {
      querySelector: (selector) => ({ focus: () => { focusedSelectors.push(selector); } }),
    },
    CSS: { escape: (value) => value },
    canMoveExperiment: boardModule().canMoveExperiment,
    stageOf: (column) => STAGES[column],
    statusLabel: (column) => STAGES[column].label,
    // The stage's confirmation or message dialog resolves to Arena's receipt, or null when cancelled.
    // By default the move is confirmed without a message.
    requestMove: async (record, stage, submit) => {
      prompts.push({ experiment: record, column: stage.status, label: stage.label });
      return move ? move(record, stage.status, submit) : submit({ column: stage.status });
    },
    appUrl: (suffix) => `/proxy/8081/${suffix}`,
    fetchJson: async (url, options) => {
      requests.push({ url, method: options.method, body: JSON.parse(options.body) });
      if (requestError) throw requestError;
      return receipt ?? { experiment, job: null };
    },
    renderKanban() {},
    refresh: async () => { refreshes += 1; },
  });
  vm.runInContext(source, context);
  return { context, experiment, requests, prompts, focusedSelectors, refreshes: () => refreshes };
}

test("every other column accepts a drop, and a blocked experiment's own column retries it", () => {
  const { canMoveExperiment } = boardModule();
  const evaluation = { request_id: "request-1" };
  for (const status of COLUMNS) {
    for (const target of COLUMNS) {
      assert.equal(
        canMoveExperiment({ status, evaluation }, target, STAGES[target]), status !== target, `${status} to ${target}`,
      );
    }
    assert.equal(canMoveExperiment({ status, is_blocked: true, evaluation }, status, STAGES[status]), true, `${status} retry`);
  }
  assert.equal(canMoveExperiment(null, "DEVELOP", STAGES.DEVELOP), false);
  assert.equal(canMoveExperiment({ status: "DEVELOP" }, undefined), false);
});

test("a stage that requires an evaluation refuses an experiment without one", () => {
  const { canMoveExperiment, moveBlocker } = boardModule();
  const unevaluated = { status: "DEVELOP", evaluation: null };
  for (const column of COLUMNS.filter((item) => item !== "DEVELOP")) {
    const required = STAGES[column].requires_evaluation;
    assert.equal(canMoveExperiment(unevaluated, column, STAGES[column]), !required, column);
    assert.equal(
      moveBlocker(unevaluated, STAGES[column]),
      required ? `${STAGES[column].label} needs the evaluation of this experiment run first.` : null,
    );
  }
  assert.deepEqual(COLUMNS.filter((column) => STAGES[column].requires_evaluation), ["JUDGE", "SUCCESS"]);
  assert.equal(moveBlocker({ evaluation: { request_id: "request-1" } }, STAGES.JUDGE), null);
});

test("dragging an unevaluated card explains why Judge and Success will not take it", () => {
  const board = interactionHarness("DEVELOP", { evaluated: false });
  board.emit("dragstart");
  for (const column of board.columns) {
    const name = column.dataset.dropStatus;
    assert.equal(column.classes.has("kanban-column--available"), !["DEVELOP", "JUDGE", "SUCCESS"].includes(name), name);
  }

  const judge = board.column("JUDGE");
  assert.equal(board.emit("dragover", judge).prevented, false);
  assert.equal(board.feedback.at(-1), "Judge needs the evaluation of this experiment run first.");
  const messages = board.feedback.length;
  board.emit("dragover", judge);
  assert.equal(board.feedback.length, messages, "an unchanged reason is reported once");

  board.emit("dragover", board.column("EVALUATE"));
  assert.match(board.feedback.at(-1), /Drop in a highlighted column/);
  board.emit("drop", judge);
  assert.equal(board.moves.length, 0);
});

test("dragging delegates valid drops to the move action without changing experiment status", () => {
  const board = interactionHarness();
  board.emit("dragstart");
  assert.equal(board.controller.isInteracting(), true);
  assert.equal(board.transfer.getData("text/plain"), "experiment-1");
  assert.match(board.feedback.at(-1), /Drop in a highlighted column/);
  for (const column of board.columns) {
    assert.equal(column.classes.has("kanban-column--available"), column.dataset.dropStatus !== "DEVELOP");
  }
  const judge = board.column("JUDGE");
  assert.equal(board.emit("dragover", judge).prevented, true);
  assert.equal(judge.classes.has("kanban-column--drop"), true);

  board.emit("drop", judge);

  assert.deepEqual(board.moves, [["experiment-1", "JUDGE"]]);
  assert.equal(board.experiment.status, "DEVELOP");
  assert.equal(board.controller.isInteracting(), false);
  assert.equal(board.ended(), 1);
  assert.equal(board.columns.some((column) => column.classes.size), false);
  assert.equal(board.emit("click").stopped, true);
});

test("dragging a card near the board's left or right edge scrolls the columns until it leaves the edge", () => {
  const harness = interactionHarness();
  harness.dragPointer(990);
  assert.equal(harness.runFrame(), 0, "no drag is active, so the pointer scrolls nothing");

  harness.emit("dragstart");
  assert.equal(harness.board.style.scrollSnapType, "none");
  harness.dragPointer(500);
  assert.equal(harness.runFrame(), 0, "the middle of the board does not scroll");

  harness.dragPointer(990);
  harness.runFrame();
  harness.runFrame();
  const scrolledRight = harness.board.scrollLeft;
  assert.ok(scrolledRight > 0);
  harness.dragPointer(1000);
  harness.runFrame();
  assert.ok(harness.board.scrollLeft - scrolledRight > scrolledRight / 2, "the very edge scrolls fastest");

  harness.dragPointer(5);
  harness.runFrame();
  assert.ok(harness.board.scrollLeft < scrolledRight * 2, "the left edge scrolls back");

  harness.emit("dragend");
  assert.equal(harness.board.style.scrollSnapType, "");
  const settled = harness.board.scrollLeft;
  harness.runFrame();
  assert.equal(harness.board.scrollLeft, settled, "the drop stops scrolling");
});

test("the own column, the space between columns, and a busy board never move", () => {
  const board = interactionHarness("DRAFT");
  const draft = board.column("DRAFT");
  board.emit("dragstart");
  assert.equal(board.emit("dragover", draft).prevented, false);
  assert.equal(board.transfer.dropEffect, "none");
  board.emit("drop", draft);
  assert.equal(board.moves.length, 0);
  board.emit("dragstart");
  board.emit("drop", board.outside);
  assert.equal(board.moves.length, 0);
  board.setBusy(true);
  assert.equal(board.emit("dragstart").prevented, true);
  assert.equal(board.controller.isInteracting(), false);
});

test("keyboard movement uses the same allowed columns and Escape cancels without moving", () => {
  const board = interactionHarness("DRAFT");
  assert.equal(board.emit("keydown", board.card, { key: " " }).prevented, true);
  assert.equal(board.controller.isInteracting(), true);
  board.emit("keydown", board.card, { key: "ArrowRight" });
  const selected = board.columns.find((column) => column.classes.has("kanban-column--drop"));
  assert.equal(selected.dataset.dropStatus, "DEVELOP");
  assert.equal(selected.scrolled, true);
  board.emit("keydown", board.card, { key: "Enter" });
  assert.deepEqual(board.moves, [["experiment-1", "DEVELOP"]]);
  assert.equal(board.controller.isInteracting(), false);

  board.emit("keydown", board.card, { key: " " });
  board.emit("keydown", board.card, { key: "ArrowLeft" });
  assert.equal(board.columns.find((column) => column.classes.has("kanban-column--drop")).dataset.dropStatus, "FAIL");
  board.emit("keydown", board.card, { key: "Escape" });
  assert.equal(board.moves.length, 1);
  assert.equal(board.controller.isInteracting(), false);
  assert.match(board.feedback.at(-1), /cancelled/);
});

for (const shiftKey of [false, true]) {
  test(`${shiftKey ? "Shift+Tab" : "Tab"} cancels keyboard movement without blocking focus navigation`, () => {
    const board = interactionHarness();
    board.emit("keydown", board.card, { key: " " });
    board.emit("keydown", board.card, { key: "ArrowRight" });

    const navigation = board.emit("keydown", board.card, { key: "Tab", shiftKey });

    assert.equal(navigation.prevented, false);
    assert.equal(navigation.stopped, false);
    assert.equal(board.controller.isInteracting(), false);
    assert.equal(board.columns.some((column) => column.classes.size), false);
    assert.equal(board.ended(), 1);
    assert.equal(board.moves.length, 0);
    assert.match(board.feedback.at(-1), /cancelled/);
  });
}

test("leaving the board cancels keyboard movement without restoring card focus", () => {
  for (const outsideTarget of [null, {}]) {
    const board = interactionHarness();
    board.emit("keydown", board.card, { key: " " });
    board.emit("focusout", board.card, { relatedTarget: board.columns[0] });
    assert.equal(board.controller.isInteracting(), true);
    assert.equal(board.ended(), 0);

    board.emit("focusout", board.card, { relatedTarget: outsideTarget });

    assert.equal(board.controller.isInteracting(), false);
    assert.deepEqual(board.endedIds, [null]);
    assert.equal(board.columns.some((column) => column.classes.size), false);
    assert.equal(board.moves.length, 0);
  }
});

test("a pointer click cancels keyboard movement and does not open the experiment", () => {
  const board = interactionHarness();
  board.emit("keydown", board.card, { key: " " });

  const click = board.emit("click");

  assert.equal(click.prevented, true);
  assert.equal(click.stopped, true);
  assert.equal(board.controller.isInteracting(), false);
  assert.equal(board.moves.length, 0);
  assert.equal(board.ended(), 1);
  assert.equal(board.emit("click").stopped, false);
});

for (const column of ["DRAFT", "EVALUATE", "JUDGE", "SUCCESS", "FAIL"]) {
  test(`moving to ${column} asks for that column's move and posts it to the generic move endpoint`, async () => {
    const harness = actionHarness();

    await harness.context.moveExperiment(harness.experiment.id, column);

    assert.equal(harness.prompts.length, 1);
    assert.equal(harness.prompts[0].experiment, harness.experiment);
    assert.equal(harness.prompts[0].column, column);
    assert.equal(harness.prompts[0].label, `${column.charAt(0)}${column.slice(1).toLowerCase()}`);
    assert.deepEqual(harness.requests, [{
      url: "/proxy/8081/api/experiments/experiment%2Fa%20b/move", method: "POST", body: { column },
    }]);
    assert.equal(harness.context.boardFeedback.textContent, "Experiment moved.");
    assert.equal(harness.refreshes(), 1);
    assert.equal(harness.context.state.movingExperimentId, null);
    assert.equal(harness.focusedSelectors.length, 1);
  });
}

test("a move keeps the optional message and its id", async () => {
  const payload = { column: "DEVELOP", message: "Fix the reorder point.", message_id: "message-1" };
  const harness = actionHarness({
    status: "JUDGE",
    move: (_experiment, _column, submit) => submit(payload),
  });

  await harness.context.moveExperiment(harness.experiment.id, "DEVELOP");

  assert.deepEqual(harness.requests.map((request) => request.body), [payload]);
});

test("a declined move and unsupported drops perform no mutation", async () => {
  const harness = actionHarness({ move: async () => null });
  await harness.context.moveExperiment(harness.experiment.id, "FAIL");
  assert.equal(harness.context.boardFeedback.textContent, "Move cancelled.");
  for (const column of ["DEVELOP", undefined]) {
    await harness.context.moveExperiment(harness.experiment.id, column);
  }
  await harness.context.moveExperiment("missing-experiment", "FAIL");

  assert.equal(harness.prompts.length, 1);
  assert.equal(harness.requests.length, 0);
  assert.equal(harness.refreshes(), 0);
  assert.equal(harness.experiment.status, "DEVELOP");
  assert.equal(harness.context.state.movingExperimentId, null);
});

test("an unevaluated experiment is not offered Judge or Success", async () => {
  const harness = actionHarness({ evaluated: false });
  for (const column of ["JUDGE", "SUCCESS"]) await harness.context.moveExperiment(harness.experiment.id, column);

  assert.equal(harness.prompts.length, 0);
  assert.equal(harness.requests.length, 0);
  await harness.context.moveExperiment(harness.experiment.id, "FAIL");
  assert.equal(harness.prompts.length, 1);
});

test("one pending board move blocks duplicate moves", async () => {
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  const harness = actionHarness({
    move: async (_experiment, column, submit) => {
      await pending;
      return submit({ column });
    },
  });

  const first = harness.context.moveExperiment(harness.experiment.id, "EVALUATE");
  await harness.context.moveExperiment(harness.experiment.id, "FAIL");
  assert.equal(harness.prompts.length, 1);
  assert.equal(harness.requests.length, 0);
  release();
  await first;

  assert.equal(harness.requests.length, 1);
  assert.equal(harness.context.state.movingExperimentId, null);
});

test("a move into a column whose run cannot start reports the block and its reason", async () => {
  const reason = "The developer run could not start: developer agent is not connected.";
  const harness = actionHarness({
    status: "DRAFT",
    receipt: { experiment: { status: "DEVELOP", is_blocked: true, block: { stage: "DEVELOP", reason } }, job: null },
  });

  await harness.context.moveExperiment(harness.experiment.id, "DEVELOP");

  assert.equal(harness.context.boardFeedback.textContent, `Experiment moved. Blocked in Develop: ${reason}`);
  assert.equal(harness.refreshes(), 1);
  assert.equal(harness.context.state.movingExperimentId, null);
});

test("a rejected move preserves the experiment and clears its busy state", async () => {
  const harness = actionHarness({ requestError: new Error("The experiment has no metrics from this run.") });

  await harness.context.moveExperiment(harness.experiment.id, "SUCCESS");

  assert.equal(harness.experiment.status, "DEVELOP");
  assert.equal(harness.refreshes(), 0);
  assert.match(harness.context.boardFeedback.textContent, /no metrics from this run/);
  assert.equal(harness.context.state.movingExperimentId, null);
});

function retryButton(experimentId) {
  const feedback = { textContent: "Earlier failure" };
  return {
    feedback,
    dataset: { retryExperimentId: experimentId },
    parentElement: { querySelector: (selector) => (selector === "[data-retry-feedback]" ? feedback : null) },
  };
}

test("Retry moves a blocked experiment into its own column", async () => {
  const harness = actionHarness({ status: "JUDGE", blocked: true });
  const button = retryButton(harness.experiment.id);

  await harness.context.retryExperiment(button);

  assert.deepEqual(harness.prompts.map(({ column, label }) => [column, label]), [["JUDGE", "Judge"]]);
  assert.deepEqual(harness.requests, [{
    url: "/proxy/8081/api/experiments/experiment%2Fa%20b/move", method: "POST", body: { column: "JUDGE" },
  }]);
  assert.equal(harness.refreshes(), 1);
  assert.equal(button.feedback.textContent, "");
});

test("Retry ignores experiments that are not blocked or not shown, and reports a rejection", async () => {
  const unblocked = actionHarness({ status: "DEVELOP" });
  await unblocked.context.retryExperiment(retryButton(unblocked.experiment.id));
  const other = actionHarness({ status: "DEVELOP", blocked: true });
  await other.context.retryExperiment(retryButton("another-experiment"));
  assert.equal(unblocked.prompts.length + other.prompts.length, 0);

  const rejected = actionHarness({
    status: "DEVELOP", blocked: true, requestError: new Error("Arena is shutting down."),
  });
  const button = retryButton(rejected.experiment.id);
  await rejected.context.retryExperiment(button);
  assert.equal(button.feedback.textContent, "Arena is shutting down.");
  assert.equal(rejected.refreshes(), 0);

  const declined = actionHarness({ status: "DEVELOP", blocked: true, move: async () => null });
  await declined.context.retryExperiment(retryButton(declined.experiment.id));
  assert.equal(declined.refreshes(), 0);
});
