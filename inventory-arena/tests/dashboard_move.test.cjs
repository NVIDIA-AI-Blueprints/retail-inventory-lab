// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

// The status list Arena serves, generated from its stage table and checked against it by test_dashboard_stages.
const STAGES = Object.fromEntries(
  JSON.parse(fs.readFileSync(path.join(__dirname, "dashboard_stages.json"), "utf8")).map((stage) => [stage.status, stage]),
);

const source = fs.readFileSync(
  path.join(__dirname, "../inventory_arena/services/api/static/move.js"), "utf8",
).replace(/^import .*$/gm, "").replace(/\bexport\s+/g, "");

class Element extends EventTarget {
  constructor(tag) {
    super();
    this.tag = tag;
    this.children = [];
    this.dataset = {};
    this.value = "";
    this.disabled = false;
    this.attributes = new Map();
  }

  append(...children) {
    for (const child of children) {
      child.parentElement = this;
      this.children.push(child);
    }
  }

  setAttribute(name, value) { this.attributes.set(name, value); }
  removeAttribute(name) { this.attributes.delete(name); }
  focus() { this.focused = true; }

  matches(selector) {
    if (selector === "[name=message]") return this.name === "message";
    if (selector === "[type=submit]") return this.type === "submit";
    const data = /^\[data-([a-z-]+)\]$/.exec(selector);
    if (data) {
      const key = data[1].replace(/-([a-z])/g, (_match, letter) => letter.toUpperCase());
      return Object.hasOwn(this.dataset, key);
    }
    return this.tag === selector;
  }

  querySelector(selector) {
    for (const child of this.children) {
      if (child.matches(selector)) return child;
      const match = child.querySelector(selector);
      if (match) return match;
    }
    return null;
  }

  get elements() {
    return this.children.flatMap((child) => [
      ...(["input", "textarea", "button"].includes(child.tag) ? [child] : []), ...child.elements,
    ]);
  }
}

function harness({ confirmed = true } = {}) {
  const dialog = new Element("dialog");
  dialog.open = false;
  dialog.showModal = function () { this.open = true; };
  dialog.close = function () {
    if (!this.open) return;
    this.open = false;
    queueMicrotask(() => this.dispatchEvent(new Event("close")));
  };
  const field = (tag, name) => {
    const element = new Element(tag);
    if (name) element.dataset[name] = "";
    return element;
  };
  const title = field("h2");
  const form = field("form");
  const messageSection = field("div");
  const message = field("textarea");
  message.name = "message";
  messageSection.append(message);
  const note = field("p", "moveNote");
  const cancel = field("button", "cancelMove");
  const submit = field("button");
  submit.type = "submit";
  const feedback = field("p", "moveFeedback");
  form.append(messageSection, note, feedback, cancel, submit);
  dialog.append(title, field("p", "moveExperiment"), form);
  const confirmations = [];
  let messageCount = 0;
  const context = vm.createContext({
    AbortController,
    crypto: { randomUUID: () => `message-${++messageCount}` },
    document: { querySelector: () => dialog },
    confirmAction: async (...args) => { confirmations.push(args); return confirmed; },
  });
  vm.runInContext(source, context);
  return {
    context, dialog, title, form, message, note, feedback, cancel, submitButton: submit, confirmations,
    submit: () => form.dispatchEvent(new Event("submit", { cancelable: true })),
    clickSubmit: () => submit.dispatchEvent(new Event("click", { cancelable: true })),
    escape: () => dialog.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Escape" })),
  };
}

function nextTask() {
  return new Promise((resolve) => setImmediate(resolve));
}

// Arena's response to a move; a cancelled move resolves to null instead.
const RECEIPT = { experiment: { name: "Candidate" }, job: null };

test("a Develop move keeps an optional conversation message", async () => {
  const view = harness();
  const payloads = [];
  const pending = view.context.requestMove({ name: "Candidate", status: "DRAFT" }, STAGES.DEVELOP, async (payload) => {
    payloads.push({ ...payload });
    return RECEIPT;
  });
  assert.equal(view.dialog.open, true);
  assert.equal(view.title.textContent, "Move to Develop");
  assert.equal(view.submitButton.textContent, "Start developer");
  assert.equal(view.note.textContent, STAGES.DEVELOP.description);
  view.message.value = "  Train and validate the candidate.  ";
  view.submit();

  assert.equal(await pending, RECEIPT);
  assert.deepEqual(payloads, [{ column: "DEVELOP", message: "  Train and validate the candidate.  ", message_id: "message-1" }]);
  assert.equal(view.confirmations.length, 0);
});

test("a move without a message submits only its column", async () => {
  const view = harness();
  const payloads = [];
  const pending = view.context.requestMove({ name: "Candidate" }, STAGES.DEVELOP, async (payload) => {
    payloads.push({ ...payload });
    return RECEIPT;
  });

  view.submit();

  assert.equal(await pending, RECEIPT);
  assert.deepEqual(payloads, [{ column: "DEVELOP" }]);
});

test("a rejected move stays open with Arena's reason, and its retry reuses the message id", async () => {
  const view = harness();
  const payloads = [];
  const rejections = [
    "Moving to Judge requires metrics from this run's evaluation.", "Arena is starting or shutting down; move it later.",
  ];
  // A column whose run cannot start is still entered, so its blocked receipt closes the dialog.
  const blocked = { experiment: { name: "Candidate", status: "JUDGE", is_blocked: true }, job: null };
  const pending = view.context.requestMove({ name: "Candidate" }, STAGES.JUDGE, async (payload) => {
    payloads.push({ ...payload });
    if (payloads.length <= rejections.length) throw new Error(rejections[payloads.length - 1]);
    return blocked;
  });
  view.message.value = "Check the reported fill rate.";

  for (const reason of rejections) {
    view.submit();
    await nextTask();
    assert.equal(view.dialog.open, true);
    assert.equal(view.feedback.textContent, reason);
    assert.equal(view.form.elements.every((control) => !control.disabled), true);
  }
  view.submit();

  assert.equal(await pending, blocked);
  assert.equal(view.dialog.open, false);
  const sent = { column: "JUDGE", message: "Check the reported fill rate.", message_id: "message-1" };
  assert.deepEqual(payloads, [sent, sent, sent]);
});

test("agent moves describe their stage and that active work stops first", async () => {
  for (const status of ["DEVELOP", "EVALUATE", "JUDGE"]) {
    for (const running of [false, true]) {
      const stage = STAGES[status];
      const view = harness();
      const pending = view.context.requestMove({ name: "Candidate", is_running: running }, stage, async () => {});
      assert.equal(view.title.textContent, `Move to ${stage.label}`);
      assert.equal(view.submitButton.textContent, `Start ${stage.subagent}`);
      assert.equal(view.note.hidden, false);
      assert.equal(
        view.note.textContent, running ? `${stage.description} Active work will stop first.` : stage.description,
      );
      view.cancel.dispatchEvent(new Event("click"));
      assert.equal(await pending, null);
    }
  }
});

test("moving a blocked experiment into its own column is titled as a retry", async () => {
  const view = harness();
  const payloads = [];
  const experiment = { name: "Candidate", status: "JUDGE", is_blocked: true };
  const pending = view.context.requestMove(experiment, STAGES.JUDGE, async (payload) => {
    payloads.push(payload);
    return RECEIPT;
  });

  assert.equal(view.title.textContent, "Retry Judge");
  view.submit();

  assert.equal(await pending, RECEIPT);
  assert.deepEqual(payloads.map((payload) => ({ ...payload })), [{ column: "JUDGE" }]);
  const other = harness();
  const moving = other.context.requestMove(experiment, STAGES.DEVELOP, async () => {});
  assert.equal(other.title.textContent, "Move to Develop");
  other.cancel.dispatchEvent(new Event("click"));
  assert.equal(await moving, null);
});

for (const operation of ["cancel", "escape"]) {
  test(`${operation} dismisses a move without submitting it`, async () => {
    const view = harness();
    let submissions = 0;
    const pending = view.context.requestMove({ name: "Candidate" }, STAGES.EVALUATE, async () => { submissions++; });
    if (operation === "cancel") view.cancel.dispatchEvent(new Event("click"));
    else view.escape();

    assert.equal(await pending, null);
    assert.equal(submissions, 0);
    assert.equal(view.dialog.open, false);
  });
}

test("a pending move blocks repeated submissions, Escape, and overlapping move dialogs", async () => {
  const view = harness();
  let release;
  let submissions = 0;
  const response = new Promise((resolve) => { release = resolve; });
  const pending = view.context.requestMove({ name: "Candidate" }, STAGES.DEVELOP, async () => {
    submissions++;
    await response;
    return RECEIPT;
  });
  view.message.value = "Train the candidate.";
  view.submit();
  view.submit();
  view.escape();

  assert.equal(submissions, 1);
  assert.equal(view.dialog.open, true);
  assert.equal(await view.context.requestMove({ name: "Other" }, STAGES.EVALUATE, async () => {}), null);
  assert.equal(view.message.value, "Train the candidate.");
  release();
  assert.equal(await pending, RECEIPT);
});

for (const column of ["DEVELOP", "EVALUATE", "JUDGE"]) {
  test(`the ${column} move button submits once without requiring native form submission`, async () => {
    const view = harness();
    const payloads = [];
    let release;
    const response = new Promise((resolve) => { release = resolve; });
    const pending = view.context.requestMove({ name: "Candidate" }, STAGES[column], async (payload) => {
      payloads.push({ ...payload });
      await response;
      return RECEIPT;
    });
    view.message.value = "Train the candidate.";

    assert.equal(view.clickSubmit(), false);
    // Some embeds block native form submission; others may still emit submit.
    view.submit();
    view.clickSubmit();

    assert.equal(payloads.length, 1);
    assert.equal(view.dialog.open, true);
    assert.deepEqual(payloads[0], { column, message: "Train the candidate.", message_id: "message-1" });
    release();
    assert.equal(await pending, RECEIPT);
  });
}

for (const column of ["DRAFT", "SUCCESS", "FAIL"]) {
  const { label } = STAGES[column];
  test(`a ${label} move is confirmed instead of asking for a message`, async () => {
    const declined = harness({ confirmed: false });
    let submissions = 0;
    assert.equal(await declined.context.requestMove({ name: "Candidate" }, STAGES[column], async () => { submissions++; }), null);
    assert.equal(submissions, 0);
    assert.equal(declined.dialog.open, false);
    assert.equal(declined.confirmations.length, 1);
    const [title, message, action] = declined.confirmations[0];
    assert.equal(title, `Move to ${label}?`);
    assert.match(message, /^Active work will stop/);
    assert.equal(action, `Move to ${label}`);

    const accepted = harness();
    const payloads = [];
    assert.equal(await accepted.context.requestMove({ name: "Candidate" }, STAGES[column], async (payload) => {
      payloads.push({ ...payload });
      return RECEIPT;
    }), RECEIPT);
    assert.deepEqual(payloads, [{ column }]);
    assert.equal(accepted.dialog.open, false);

    const rejected = harness();
    await assert.rejects(
      rejected.context.requestMove({ name: "Candidate" }, STAGES[column], async () => { throw new Error("Arena is shutting down."); }),
      /shutting down/,
    );
  });
}

test("a confirmation says what the stage's rules do to the experiment", async () => {
  const messages = {};
  for (const column of ["DRAFT", "SUCCESS", "FAIL"]) {
    const view = harness({ confirmed: false });
    await view.context.requestMove({ name: "Candidate" }, STAGES[column], async () => {});
    messages[column] = view.confirmations[0][1];
  }

  assert.match(messages.DRAFT, /will wait in Draft\./);
  assert.match(messages.DRAFT, /metrics, evaluation, and any block will be cleared/);
  assert.match(messages.DRAFT, /return and rerun counts start over/);
  for (const column of ["SUCCESS", "FAIL"]) {
    assert.match(messages[column], /will finish\./);
    assert.doesNotMatch(messages[column], /cleared|start over/);
  }
});
