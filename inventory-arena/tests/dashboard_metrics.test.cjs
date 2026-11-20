// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const metrics = require("../inventory_arena/services/api/static/metrics.js");

const reward = {
  key: "reward",
  label: "Reward",
  format: "number",
  direction: "maximize",
  display_order: 1,
  leaderboard_priority: 1,
  unit: "points",
};
const latency = {
  key: "latency",
  label: "Latency",
  format: "number",
  direction: "minimize",
  display_order: 0,
  leaderboard_priority: 2,
  unit: "ms",
};
const display = {
  key: "observations",
  label: "Observations",
  format: "number",
  direction: "none",
  display_order: 2,
  leaderboard_priority: null,
};
const definitions = [reward, display, latency];
const record = (id, values = {}) => ({ id, name: id, metrics: values });

test("metric formatting preserves percentages, units, zero, and missing values", () => {
  assert.equal(metrics.formatMetric(98.7, { format: "percentage" }, "en-US"), "98.70%");
  assert.equal(metrics.formatMetric(1234.567, latency, "en-US"), "1,234.57 ms");
  assert.equal(metrics.formatMetric(0, reward, "en-US"), "0.00 points");
  for (const missing of [undefined, null, NaN, Infinity]) {
    assert.equal(metrics.formatMetric(missing, reward), "—");
  }
  assert.deepEqual(metrics.orderedDefinitions(definitions).map((definition) => definition.key), [
    "latency",
    "reward",
    "observations",
  ]);
});

test("ranking follows configured priorities and optimization directions", () => {
  const records = [
    record("slow", { reward: 9, latency: 3 }),
    record("best", { reward: 9, latency: 1 }),
    record("lower-reward", { reward: 8, latency: 0 }),
    record("missing", { latency: 0 }),
  ];

  assert.deepEqual(
    [...records].sort((left, right) => metrics.compareRank(left, right, definitions)).map((item) => item.id),
    ["best", "slow", "lower-reward", "missing"],
  );
  assert.equal(metrics.primaryDefinition(definitions).key, "reward");
  assert.equal(metrics.eligible(record("display-only", { observations: 1 }), definitions), false);
});

test("metric markup escapes configured labels and descriptions", () => {
  const hostile = {
    ...reward,
    key: '"<key>',
    label: "<img src=x>",
    description: '" onmouseover="bad',
    unit: "<script>",
  };

  const markup = metrics.metricMarkup(record("experiment", { [hostile.key]: 1 }), [hostile]);

  assert.equal(markup.includes("<img"), false);
  assert.equal(markup.includes("<script>"), false);
  assert.equal(markup.includes("&quot;&lt;key&gt;"), true);
});


test("metrics redraw after data refresh and theme changes", () => {
  const source = fs.readFileSync(path.join(__dirname, "../inventory_arena/services/api/static/dashboard.js"), "utf8");
  // Exercise the page's actual refresh hooks without requiring chart libraries or a browser.
  const render = source.slice(source.indexOf("function renderCurrentView()"), source.indexOf("function renderMarkdown("));
  const theme = source.slice(source.indexOf("function applyTheme("), source.indexOf("boardControls = attachExperimentBoard("));
  for (const view of ["lineage", "evolution", "kanban", "leaderboard"]) {
    let redraws = 0;
    const context = {
      state: { view, experiments: [{ id: "completed", status: "SUCCESS" }] },
      renderKanban() {},
      renderLeaderboard() {},
      renderLineage() { redraws++; },
      document: { documentElement: { classList: { toggle() {} } } },
      themeToggle: { setAttribute() {} },
    };
    vm.runInNewContext(render + theme + "\nrenderCurrentView(); applyTheme(true);", context);
    assert.equal(redraws, ["lineage", "evolution"].includes(view) ? 2 : 0, view);
  }
});
