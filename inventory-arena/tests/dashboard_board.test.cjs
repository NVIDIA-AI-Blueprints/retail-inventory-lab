// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const staticDirectory = path.join(__dirname, "../inventory_arena/services/api/static");

function boardModule() {
  const source = fs.readFileSync(path.join(staticDirectory, "board.js"), "utf8");
  const context = vm.createContext({ setTimeout });
  vm.runInContext(source.replace(/\bexport\s+/g, ""), context);
  return context;
}

function interactionHarness(status = "DEVELOP") {
  const listeners = new Map();
  const moves = [];
  const feedback = [];
  const endedIds = [];
  let busy = false;
  let ended = 0;
  const experiment = { id: "experiment-1", status };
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
  const columns = ["DRAFT", "DEVELOP", "EVALUATE", "FAIL"].map((status) => element({
    dropStatus: status, dropLabel: status,
  }));
  const card = element({ experimentId: experiment.id });
  const successColumn = element();
  for (const node of [...columns, card, successColumn]) node.classList.owner = node;
  const board = {
    querySelectorAll: () => columns,
    contains: (target) => [...columns, card, successColumn].includes(target),
    addEventListener: (name, handler) => { listeners.set(name, handler); },
  };
  const controller = boardModule().attachExperimentBoard({
    board,
    getExperiment: (id) => id === experiment.id ? experiment : null,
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
  return {
    controller, columns, card, successColumn, moves, feedback, endedIds, emit, transfer,
    setBusy: (value) => { busy = value; }, ended: () => ended,
  };
}

function actionHarness({ status = "DEVELOP", confirmed = true, dispatch = null, requestError = null } = {}) {
  const dashboard = fs.readFileSync(path.join(staticDirectory, "dashboard.js"), "utf8");
  const source = dashboard.slice(
    dashboard.indexOf("async function moveExperiment("),
    dashboard.indexOf("async function deleteExperiment("),
  );
  const experiment = {
    id: "experiment/a b",
    name: "Candidate",
    status,
    evaluation: { inputs: { candidate: "runs/previous/model.bin" } },
  };
  const requests = [];
  const confirmations = [];
  const dispatches = [];
  const focusedSelectors = [];
  let refreshes = 0;
  const context = vm.createContext({
    state: { experiments: [experiment], movingExperimentId: null },
    boardFeedback: { textContent: "" },
    board: {
      querySelector: (selector) => ({ focus: () => { focusedSelectors.push(selector); } }),
    },
    CSS: { escape: (value) => value },
    canMoveExperiment: boardModule().canMoveExperiment,
    confirmAction: async (...args) => { confirmations.push(args); return confirmed; },
    requestDispatch: async (record, subagent, submit) => {
      dispatches.push({ experiment: record, subagent });
      return dispatch ? dispatch(record, subagent, submit) : false;
    },
    appUrl: (suffix) => `/proxy/8081/${suffix}`,
    fetchJson: async (url, options) => {
      requests.push({ url, method: options.method, body: options.body ? JSON.parse(options.body) : null });
      if (requestError) throw requestError;
      return {};
    },
    renderKanban() {},
    refresh: async () => { refreshes += 1; },
  });
  vm.runInContext(source, context);
  return { context, experiment, requests, confirmations, dispatches, focusedSelectors, refreshes: () => refreshes };
}

test("board moves reject unchanged, unknown, Success, and Draft-to-Evaluation targets", () => {
  const { canMoveExperiment } = boardModule();
  assert.equal(canMoveExperiment({ status: "DEVELOP" }, "DEVELOP"), false);
  assert.equal(canMoveExperiment({ status: "DEVELOP" }, "SUCCESS"), false);
  assert.equal(canMoveExperiment({ status: "DEVELOP" }, "UNKNOWN"), false);
  assert.equal(canMoveExperiment({ status: "DRAFT" }, "EVALUATE"), false);
  assert.equal(canMoveExperiment(null, "DEVELOP"), false);
  for (const target of ["DRAFT", "EVALUATE", "FAIL"]) {
    assert.equal(canMoveExperiment({ status: "DEVELOP" }, target), true, target);
  }
  for (const target of ["DRAFT", "DEVELOP", "EVALUATE", "FAIL"]) {
    assert.equal(canMoveExperiment({ status: "SUCCESS" }, target), true, target);
  }
});

test("dragging delegates valid drops to the lifecycle action without changing experiment status", () => {
  const board = interactionHarness();
  board.emit("dragstart");
  assert.equal(board.controller.isInteracting(), true);
  assert.equal(board.transfer.getData("text/plain"), "experiment-1");
  const evaluation = board.columns.find((column) => column.dataset.dropStatus === "EVALUATE");
  const development = board.columns.find((column) => column.dataset.dropStatus === "DEVELOP");
  assert.equal(evaluation.classes.has("kanban-column--available"), true);
  assert.equal(development.classes.has("kanban-column--available"), false);
  assert.equal(board.emit("dragover", evaluation).prevented, true);
  assert.equal(evaluation.classes.has("kanban-column--drop"), true);

  board.emit("drop", evaluation);

  assert.deepEqual(board.moves, [["experiment-1", "EVALUATE"]]);
  assert.equal(board.controller.isInteracting(), false);
  assert.equal(board.ended(), 1);
  assert.equal(board.columns.some((column) => column.classes.size), false);
  assert.equal(board.emit("click").stopped, true);
});

test("unsupported and busy drag targets never dispatch", () => {
  const board = interactionHarness("DRAFT");
  const evaluation = board.columns.find((column) => column.dataset.dropStatus === "EVALUATE");
  board.emit("dragstart");
  assert.equal(board.emit("dragover", evaluation).prevented, false);
  assert.equal(board.transfer.dropEffect, "none");
  board.emit("drop", evaluation);
  assert.equal(board.moves.length, 0);
  board.emit("dragstart");
  board.emit("drop", board.successColumn);
  assert.equal(board.moves.length, 0);
  board.setBusy(true);
  assert.equal(board.emit("dragstart").prevented, true);
  assert.equal(board.controller.isInteracting(), false);
});

test("keyboard movement uses the same allowed columns and Escape cancels without dispatch", () => {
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

for (const [target, suffix] of [["DRAFT", "/restart"], ["FAIL", "/cancel"]]) {
  test(`moving to ${target} waits for confirmation and uses its lifecycle endpoint`, async () => {
    const cancelled = actionHarness({ confirmed: false });
    await cancelled.context.moveExperiment(cancelled.experiment.id, target);
    assert.equal(cancelled.confirmations.length, 1);
    assert.equal(cancelled.requests.length, 0);
    assert.equal(cancelled.experiment.status, "DEVELOP");
    assert.equal(cancelled.context.state.movingExperimentId, null);

    const accepted = actionHarness();
    await accepted.context.moveExperiment(accepted.experiment.id, target);
    assert.deepEqual(accepted.requests, [{
      url: `/proxy/8081/api/experiments/experiment%2Fa%20b${suffix}`, method: "POST", body: null,
    }]);
    assert.equal(accepted.refreshes(), 1);
    assert.equal(accepted.context.state.movingExperimentId, null);
    assert.equal(accepted.focusedSelectors.length, 1);
  });
}

for (const [target, subagent, status, payload] of [
  ["DEVELOP", "developer", "DRAFT", { subagent: "developer", prompt: "Train the candidate." }],
  ["EVALUATE", "evaluator", "DEVELOP", { subagent: "evaluator", inputs: { candidate: "runs/frozen/model.bin" } }],
]) {
  test(`moving to ${target} dispatches only the submitted ${subagent} payload`, async () => {
    const harness = actionHarness({
      status,
      dispatch: async (_experiment, role, submit) => {
        assert.equal(role, subagent);
        await submit(payload);
        return true;
      },
    });

    await harness.context.moveExperiment(harness.experiment.id, target);

    assert.equal(harness.confirmations.length, 0);
    assert.equal(harness.dispatches.length, 1);
    assert.equal(harness.dispatches[0].experiment, harness.experiment);
    assert.deepEqual(harness.requests, [{
      url: "/proxy/8081/api/experiments/experiment%2Fa%20b/dispatch", method: "POST", body: payload,
    }]);
    assert.equal(harness.refreshes(), 1);
    assert.equal(harness.context.state.movingExperimentId, null);
  });
}

test("cancelled dispatch and unsupported drops perform no mutation", async () => {
  const harness = actionHarness();
  for (const target of ["DEVELOP", "SUCCESS", "UNKNOWN", "EVALUATE"]) {
    await harness.context.moveExperiment(harness.experiment.id, target);
  }
  await harness.context.moveExperiment("missing-experiment", "FAIL");

  assert.equal(harness.requests.length, 0);
  assert.equal(harness.dispatches.length, 1);
  assert.equal(harness.refreshes(), 0);
  assert.equal(harness.experiment.status, "DEVELOP");
});

test("one pending board move blocks duplicate lifecycle requests", async () => {
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  const harness = actionHarness({
    dispatch: async (_experiment, _role, submit) => {
      await pending;
      await submit({ subagent: "evaluator", inputs: {} });
      return true;
    },
  });

  const first = harness.context.moveExperiment(harness.experiment.id, "EVALUATE");
  await harness.context.moveExperiment(harness.experiment.id, "FAIL");
  assert.equal(harness.dispatches.length, 1);
  assert.equal(harness.confirmations.length, 0);
  assert.equal(harness.requests.length, 0);
  release();
  await first;

  assert.equal(harness.requests.length, 1);
  assert.equal(harness.context.state.movingExperimentId, null);
});

test("a rejected board transition preserves the experiment and clears its busy state", async () => {
  const harness = actionHarness({ requestError: new Error("Active work must finish first.") });

  await harness.context.moveExperiment(harness.experiment.id, "DRAFT");

  assert.equal(harness.experiment.status, "DEVELOP");
  assert.equal(harness.refreshes(), 0);
  assert.match(harness.context.boardFeedback.textContent, /Active work must finish first/);
  assert.equal(harness.context.state.movingExperimentId, null);
});
