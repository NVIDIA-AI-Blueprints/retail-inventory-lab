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
    if (selector === "[name=prompt]") return this.name === "prompt";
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
  const promptSection = field("div", "developerPrompt");
  const prompt = field("textarea");
  prompt.name = "prompt";
  promptSection.append(prompt);
  const inputSection = field("div", "evaluationInputs");
  const rows = field("div", "inputRows");
  const add = field("button", "addInput");
  const cancel = field("button", "cancelDispatch");
  const submit = field("button");
  submit.type = "submit";
  const feedback = field("p", "dispatchFeedback");
  inputSection.append(rows, add);
  form.append(promptSection, inputSection, feedback, cancel, submit);
  dialog.append(field("h2"), field("p", "dispatchExperiment"), form);
  const context = vm.createContext({
    AbortController,
    document: { querySelector: () => dialog, createElement: (tag) => new Element(tag) },
  });
  vm.runInContext(source, context);
  return {
    context, dialog, form, prompt, promptSection, inputSection, rows, feedback, add, cancel,
    submit: () => form.dispatchEvent(new Event("submit", { cancelable: true })),
    clickSubmit: () => submit.dispatchEvent(new Event("click", { cancelable: true })),
    escape: () => dialog.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Escape" })),
  };
}

function readRows(rows) {
  return rows.children.map((row) => ({
    name: row.querySelector("[data-input-name]").value,
    path: row.querySelector("[data-input-path]").value,
  }));
}

function nextTask() {
  return new Promise((resolve) => setImmediate(resolve));
}

test("evaluation input rows preserve generic names and literal paths", () => {
  const { context } = harness();
  const inputs = context.readEvaluationInputs([
    { name: "   ", path: " " },
    { name: " predictions ", path: " data/predictions.csv " },
    { name: "arbitrary name[1]", path: "runs/frozen policy" },
    { name: "__proto__", path: "data/prototype.json" },
  ]);

  assert.deepEqual({ ...inputs }, {
    predictions: "data/predictions.csv",
    "arbitrary name[1]": "runs/frozen policy",
    ["__proto__"]: "data/prototype.json",
  });
  assert.equal(Object.getPrototypeOf(inputs), null);
});

for (const rows of [
  [{ name: "candidate", path: "" }],
  [{ name: "", path: "data/checkpoint.bin" }],
  [{ name: "candidate", path: "one" }, { name: " candidate ", path: "two" }],
]) {
  test(`incomplete or duplicate evaluation rows are rejected: ${JSON.stringify(rows)}`, () => {
    const { context } = harness();
    assert.throws(() => context.readEvaluationInputs(rows), /needs a name|repeated/);
  });
}

test("developer dispatch requires instructions and submits a trimmed prompt", async () => {
  const view = harness();
  const payloads = [];
  const pending = view.context.requestDispatch({ name: "Candidate" }, "developer", async (payload) => {
    payloads.push({ ...payload });
  });
  assert.equal(view.dialog.open, true);
  assert.equal(view.promptSection.hidden, false);
  assert.equal(view.inputSection.hidden, true);
  view.prompt.value = "   ";
  view.submit();
  await nextTask();
  assert.equal(payloads.length, 0);
  assert.match(view.feedback.textContent, /Enter instructions/);
  assert.equal(view.dialog.open, true);

  view.prompt.value = "  Train and validate the candidate.  ";
  view.submit();

  assert.equal(await pending, true);
  assert.deepEqual(payloads, [{ subagent: "developer", prompt: "Train and validate the candidate." }]);
});

test("evaluation dispatch prefills prior inputs and preserves edited rows after scheduling errors", async () => {
  const view = harness();
  const payloads = [];
  const pending = view.context.requestDispatch({
    name: "Candidate", evaluation: { inputs: { predictions: "data/previous.csv" } },
  }, "evaluator", async (payload) => {
    payloads.push({ subagent: payload.subagent, inputs: { ...payload.inputs } });
    if (payloads.length === 1) throw new Error("Active development must finish first.");
  });
  assert.equal(view.promptSection.hidden, true);
  assert.equal(view.inputSection.hidden, false);
  assert.deepEqual(readRows(view.rows), [{ name: "predictions", path: "data/previous.csv" }]);
  view.rows.children[0].querySelector("[data-input-path]").value = "data/frozen.csv";
  view.submit();
  await nextTask();

  assert.equal(view.dialog.open, true);
  assert.deepEqual(readRows(view.rows), [{ name: "predictions", path: "data/frozen.csv" }]);
  assert.match(view.feedback.textContent, /Active development must finish first/);
  assert.equal(view.form.elements.every((control) => !control.disabled), true);

  view.submit();
  assert.equal(await pending, true);
  assert.deepEqual(payloads, [
    { subagent: "evaluator", inputs: { predictions: "data/frozen.csv" } },
    { subagent: "evaluator", inputs: { predictions: "data/frozen.csv" } },
  ]);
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
  view.prompt.value = "Train the candidate.";
  view.submit();
  view.submit();
  view.escape();

  assert.equal(submissions, 1);
  assert.equal(view.dialog.open, true);
  assert.equal(await view.context.requestDispatch({ name: "Other" }, "evaluator", async () => {}), false);
  assert.equal(view.prompt.value, "Train the candidate.");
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
      payloads.push(subagent === "developer"
        ? { ...payload } : { subagent: payload.subagent, inputs: { ...payload.inputs } });
      await response;
    });
    view.prompt.value = "Train the candidate.";

    assert.equal(view.clickSubmit(), false);
    // Some embeds block native form submission; others may still emit submit.
    view.submit();
    view.clickSubmit();

    assert.equal(payloads.length, 1);
    assert.equal(view.dialog.open, true);
    assert.deepEqual(payloads[0], subagent === "developer"
      ? { subagent, prompt: "Train the candidate." }
      : { subagent, inputs: { predictions: "data/frozen.csv" } });
    release();
    assert.equal(await pending, true);
  });
}
