// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const staticDirectory = path.join(__dirname, "../inventory_arena/services/api/static");
const confirmationSource = fs.readFileSync(path.join(staticDirectory, "confirmation.js"), "utf8");
const dashboardSource = fs.readFileSync(path.join(staticDirectory, "dashboard.js"), "utf8");
const actionSource = dashboardSource.slice(
  dashboardSource.indexOf("async function stopExperiment("),
  dashboardSource.indexOf("async function resolvePermission("),
);

function harness() {
  const elements = Object.fromEntries(
    ["h2", "p", "[data-confirm-action]", "[data-cancel-action]"].map((selector) => [selector, new EventTarget()]),
  );
  const dialog = Object.assign(new EventTarget(), {
    open: false,
    returnValue: "",
    querySelector: (selector) => elements[selector],
    showModal() { this.open = true; },
    close(value) {
      if (!this.open) return;
      this.open = false;
      if (value !== undefined) this.returnValue = value;
      // Browsers dispatch close after the dialog has already been dismissed.
      queueMicrotask(() => this.dispatchEvent(new Event("close")));
    },
  });
  const requests = [];
  const context = vm.createContext({
    document: { querySelector: () => dialog },
    appUrl: (suffix) => `/proxy/8081/${suffix}`,
    fetchJson: async (url, options) => { requests.push({ url, method: options.method }); },
    refresh: async () => {},
    state: { selectedExperimentId: "experiment", selectedActivity: {} },
    detailDrawer: { open: true },
  });
  vm.runInContext(confirmationSource.replace("export function", "function"), context);
  vm.runInContext(actionSource, context);
  return {
    context, dialog, elements, requests,
    click: (selector) => elements[selector].dispatchEvent(new Event("click")),
  };
}

test("confirmation displays its context and only accepts the explicit action", async () => {
  const { context, dialog, elements, click } = harness();
  const accepted = context.confirmAction("Stop experiment?", "Active jobs will be cancelled.", "Stop experiment");
  assert.equal(dialog.open, true);
  assert.equal(elements.h2.textContent, "Stop experiment?");
  assert.equal(elements.p.textContent, "Active jobs will be cancelled.");
  assert.equal(elements["[data-confirm-action]"].textContent, "Stop experiment");
  click("[data-confirm-action]");
  assert.equal(await accepted, true);

  const cancelled = context.confirmAction("Delete experiment?", "Files will be kept.", "Delete experiment");
  click("[data-cancel-action]");
  assert.equal(await cancelled, false);

  const escaped = context.confirmAction("Restart experiment?", "Metrics will be cleared.", "Restart experiment");
  const escape = Object.assign(new Event("keydown", { cancelable: true }), { key: "Escape" });
  dialog.dispatchEvent(escape);
  assert.equal(await escaped, false);
  assert.equal(escape.defaultPrevented, true);
});

test("repeated requests cannot overwrite or reuse a pending decision", async () => {
  const { context, dialog, elements, click } = harness();
  const first = context.confirmAction("Stop experiment?", "Stop work.", "Stop experiment");
  assert.equal(await context.confirmAction("Delete experiment?", "Delete work.", "Delete experiment"), false);
  assert.equal(elements.h2.textContent, "Stop experiment?");
  click("[data-confirm-action]");
  // The dialog is closed, but its close event has not settled the first caller.
  assert.equal(dialog.open, false);
  const overlapping = context.confirmAction("Restart experiment?", "Clear metrics.", "Restart experiment");
  assert.equal(await first, true);
  assert.equal(await overlapping, false);

  const next = context.confirmAction("Delete experiment?", "Files will be kept.", "Delete experiment");
  dialog.close();
  assert.equal(await next, false);
});

for (const [handler, datasetKey, suffix, method] of [
  ["stopExperiment", "stopExperimentId", "/cancel", "POST"],
  ["restartExperiment", "restartExperimentId", "/restart", "POST"],
  ["deleteExperiment", "deleteExperimentId", "", "DELETE"],
]) {
  test(`${handler} waits for confirmation and never mutates on Cancel or Escape`, async () => {
    const { context, dialog, requests, click } = harness();
    const button = {
      dataset: { [datasetKey]: "experiment/a b" },
      closest: () => null,
      setAttribute() {},
      removeAttribute() {},
    };
    const cancelled = context[handler](button);
    assert.equal(requests.length, 0);
    click("[data-cancel-action]");
    await cancelled;
    assert.equal(requests.length, 0);

    const escaped = context[handler](button);
    dialog.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Escape" }));
    await escaped;
    assert.equal(requests.length, 0);

    const accepted = context[handler](button);
    const repeated = context[handler](button);
    await repeated;
    assert.equal(requests.length, 0);
    click("[data-confirm-action]");
    click("[data-confirm-action]");
    await accepted;
    assert.deepEqual(requests, [{ url: `/proxy/8081/api/experiments/experiment%2Fa%20b${suffix}`, method }]);
  });
}

test("Dashboard scripts do not use browser popup dialogs", () => {
  for (const filename of fs.readdirSync(staticDirectory).filter((name) => name.endsWith(".js"))) {
    const source = fs.readFileSync(path.join(staticDirectory, filename), "utf8");
    assert.doesNotMatch(source, /\b(?:window\.)?(?:alert|confirm|prompt)\s*\(/, filename);
  }
});
