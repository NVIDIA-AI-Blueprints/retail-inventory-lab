// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(
  path.join(__dirname, "../inventory_arena/services/api/static/dispatch.js"), "utf8",
).replace(/\bexport\s+/g, "");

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

  replaceChildren() { this.children = []; }
  remove() { this.parentElement.children = this.parentElement.children.filter((child) => child !== this); }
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

function harness() {
  const dialog = new Element("dialog");
  dialog.open = false;
  dialog.showModal = function () { this.open = true; };
  dialog.close = function (value) {
    if (!this.open) return;
    this.open = false;
    this.returnValue = value;
    queueMicrotask(() => this.dispatchEvent(new Event("close")));
  };
  const field = (tag, name) => {
    const element = new Element(tag);
    if (name) element.dataset[name] = "";
    return element;
  };
  const form = field("form");
  const messageSection = field("div", "dispatchMessage");
  const message = field("textarea");
  message.name = "message";
  messageSection.append(message);
  const policySection = field("p", "evaluationPolicy");
  const cancel = field("button", "cancelDispatch");
  const submit = field("button");
  submit.type = "submit";
  const feedback = field("p", "dispatchFeedback");
  form.append(messageSection, policySection, feedback, cancel, submit);
  dialog.append(field("h2"), field("p", "dispatchExperiment"), form);
  let messageCount = 0;
  const context = vm.createContext({
    AbortController,
    crypto: { randomUUID: () => `message-${++messageCount}` },
    document: { querySelector: () => dialog, createElement: (tag) => new Element(tag) },
  });
  vm.runInContext(source, context);
  return {
    context, dialog, form, message, messageSection, policySection, feedback, cancel,
    submit: () => form.dispatchEvent(new Event("submit", { cancelable: true })),
    clickSubmit: () => submit.dispatchEvent(new Event("click", { cancelable: true })),
    escape: () => dialog.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Escape" })),
  };
}

function nextTask() {
  return new Promise((resolve) => setImmediate(resolve));
}

test("developer dispatch preserves an optional conversation message", async () => {
  const view = harness();
  const payloads = [];
  const pending = view.context.requestDispatch({ name: "Candidate" }, "developer", async (payload) => {
    payloads.push({ ...payload });
  });
  assert.equal(view.dialog.open, true);
  assert.equal(view.policySection.hidden, true);
  view.message.value = "  Train and validate the candidate.  ";
  view.submit();

  assert.equal(await pending, true);
  assert.deepEqual(payloads, [{ subagent: "developer", message: "  Train and validate the candidate.  ", message_id: "message-1" }]);
});

test("developer dispatch can use the saved conversation without a new message", async () => {
  const view = harness();
  const payloads = [];
  const pending = view.context.requestDispatch({ name: "Candidate" }, "developer", async (payload) => {
    payloads.push({ ...payload });
  });

  view.submit();

  assert.equal(await pending, true);
  assert.deepEqual(payloads, [{ subagent: "developer" }]);
});

test("evaluation accepts a conversation message and reuses its id after scheduling fails", async () => {
  const view = harness();
  const payloads = [];
  const pending = view.context.requestDispatch({ name: "Candidate" }, "evaluator", async (payload) => {
    payloads.push({ ...payload });
    if (payloads.length === 1) throw new Error("The policy is not ready.");
  });
  // The dialog says that a valid evaluation leads to a judge review.
  assert.equal(view.policySection.textContent,
    "Evaluate this experiment’s final policy bundle. A valid evaluation is followed by a judge review.");
  view.message.value = "Evaluate the latest policy.";

  view.submit();
  await nextTask();
  view.submit();

  assert.equal(await pending, true);
  assert.deepEqual(payloads, [
    { subagent: "evaluator", message: "Evaluate the latest policy.", message_id: "message-1" },
    { subagent: "evaluator", message: "Evaluate the latest policy.", message_id: "message-1" },
  ]);
});

test("evaluation uses the experiment policy folder and retains scheduling errors", async () => {
  const view = harness();
  const payloads = [];
  const pending = view.context.requestDispatch({
    name: "Candidate", run_dir_path: "runs/candidate",
    evaluation: { inputs: { policy_bundle: "runs/old-policy" } },
  }, "evaluator", async (payload) => {
    payloads.push({ ...payload });
    if (payloads.length === 1) throw new Error("Active development must finish first.");
  });
  assert.equal(view.policySection.hidden, false);
  assert.equal(view.policySection.textContent,
    "Evaluate runs/candidate/policy-bundle. A valid evaluation is followed by a judge review.");
  view.submit();
  await nextTask();

  assert.equal(view.dialog.open, true);
  assert.match(view.feedback.textContent, /Active development must finish first/);
  assert.equal(view.form.elements.every((control) => !control.disabled), true);

  view.submit();
  assert.equal(await pending, true);
  assert.deepEqual(payloads, [{ subagent: "evaluator" }, { subagent: "evaluator" }]);
});

for (const operation of ["cancel", "escape"]) {
  test(`${operation} dismisses dispatch without scheduling work`, async () => {
    const view = harness();
    let submissions = 0;
    const pending = view.context.requestDispatch({ name: "Candidate" }, "evaluator", async () => { submissions++; });
    if (operation === "cancel") view.cancel.dispatchEvent(new Event("click"));
    else view.escape();

    assert.equal(await pending, false);
    assert.equal(submissions, 0);
    assert.equal(view.dialog.open, false);
  });
}

test("pending scheduling blocks repeated submissions, Escape, and overlapping dispatch dialogs", async () => {
  const view = harness();
  let release;
  let submissions = 0;
  const response = new Promise((resolve) => { release = resolve; });
  const pending = view.context.requestDispatch({ name: "Candidate" }, "developer", async () => {
    submissions++;
    await response;
  });
  view.message.value = "Train the candidate.";
  view.submit();
  view.submit();
  view.escape();

  assert.equal(submissions, 1);
  assert.equal(view.dialog.open, true);
  assert.equal(await view.context.requestDispatch({ name: "Other" }, "evaluator", async () => {}), false);
  assert.equal(view.message.value, "Train the candidate.");
  release();
  assert.equal(await pending, true);
});

for (const subagent of ["developer", "evaluator"]) {
  test(`${subagent} dispatch button schedules once without requiring native form submission`, async () => {
    const view = harness();
    const payloads = [];
    let release;
    const response = new Promise((resolve) => { release = resolve; });
    const pending = view.context.requestDispatch({
      name: "Candidate", evaluation: { inputs: { predictions: "data/frozen.csv" } },
    }, subagent, async (payload) => {
      payloads.push({ ...payload });
      await response;
    });
    view.message.value = "Train the candidate.";

    assert.equal(view.clickSubmit(), false);
    // Some embeds block native form submission; others may still emit submit.
    view.submit();
    view.clickSubmit();

    assert.equal(payloads.length, 1);
    assert.equal(view.dialog.open, true);
    assert.deepEqual(payloads[0], {
      subagent, message: "Train the candidate.", message_id: "message-1",
    });
    release();
    assert.equal(await pending, true);
  });
}
