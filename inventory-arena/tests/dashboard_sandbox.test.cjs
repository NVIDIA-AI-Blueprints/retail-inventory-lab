// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

// The browser loads sandbox.js as a strict ES module; the tests run its text without `export` as a strict script.
const source = fs.readFileSync(path.join(__dirname, "../inventory_arena/services/api/static/sandbox.js"), "utf8");
const { describeColumn } = vm.runInNewContext(
  `"use strict";\n${source.replace(/\bexport\s+/g, "")}\n({ describeColumn });`,
);
const column = (agents, subagent) => JSON.parse(JSON.stringify(describeColumn({ agents }, subagent)));

test("each agent column shows where its agent runs; evaluation shows the host", () => {
  const agents = [
    { name: "developer", state: "sandbox", reason: null },
    { name: "judge", state: "host", reason: "gateway down" },
  ];
  assert.deepEqual(column(agents, "developer"), {
    tone: "success", label: "Sandboxed", sandboxed: true, title: "The developer runs in an OpenShell sandbox.",
  });
  assert.deepEqual(column(agents, "judge"), {
    tone: "warning",
    label: "Sandbox unavailable",
    sandboxed: false,
    title: "The judge runs on the host without a sandbox (gateway down).",
  });
  assert.deepEqual(column(agents, "evaluator"), {
    tone: "neutral", label: "Runs on the host", sandboxed: false, title: "The evaluator runs on the host.",
  });
  assert.equal(column([{ name: "judge", state: "refused", reason: "no CLI" }], "judge").tone, "danger");
});

test("columns show no icon without an agent or when OpenShell is not involved", () => {
  const sandboxed = { agents: [{ name: "developer", state: "sandbox" }] };
  for (const subagent of [null, undefined, "", 4]) assert.equal(describeColumn(sandboxed, subagent), null);
  assert.equal(describeColumn({ agents: [{ name: "developer", state: "host", reason: null }] }, "developer"), null);
  for (const summary of [null, undefined, {}, { agents: "x" }]) assert.equal(describeColumn(summary, "developer"), null);
});

test("an unavailable sandbox shows a failure with the OpenShell reason", () => {
  const agents = [{ name: "developer", state: "sandbox", ready: false, reason: "OpenShell phase: Error" }];
  assert.deepEqual(column(agents, "developer"), {
    tone: "danger",
    label: "Sandbox unavailable",
    sandboxed: false,
    title: "The developer cannot start runs in its OpenShell sandbox (OpenShell phase: Error).",
  });
});

test("a fallback alone shows OpenShell is involved, and Arena's text is read as bounded text", () => {
  const view = column([{ name: "judge", state: "host", reason: `gateway\n${"x".repeat(400)}` }], "judge");
  assert.equal(view.tone, "warning");
  assert.match(view.title, /^The judge runs on the host without a sandbox \(gateway x+\)\.$/);
  assert.ok(view.title.length < 360);
  assert.equal(describeColumn({ agents: [{ name: { toString: 1 }, state: "sandbox" }] }, "developer").tone, "neutral");
});
