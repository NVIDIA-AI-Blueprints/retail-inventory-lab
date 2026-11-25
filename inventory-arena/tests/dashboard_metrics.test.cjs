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
const record = (id, values = {}, status = "SUCCESS") => ({ id, name: id, status, metrics: values });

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

test("only successful experiments are ranked", () => {
  for (const status of ["DRAFT", "DEVELOP", "EVALUATE", "JUDGE", "FAIL"]) {
    assert.equal(metrics.eligible(record("candidate", { reward: 9 }, status), definitions), false, status);
  }
  assert.equal(metrics.eligible(record("candidate", { reward: 9 }), definitions), true);
});

test("metric evolution plots only successful experiments with the primary metric", () => {
  const node = (id, depth, values, status) => ({ depth, data: record(id, values, status) });
  const root = node("root", 1, { reward: 5 });
  const judged = node("judged", 2, { reward: 8 }, "JUDGE");
  const child = node("child", 2, { reward: 7 });
  const unmeasured = node("unmeasured", 3, {});
  const failed = node("failed", 3, { reward: 9 }, "FAIL");
  const links = [[root, judged], [root, child], [child, unmeasured], [child, failed]]
    .map(([source, target]) => ({ source, target }));

  const plot = metrics.preparePlot([root, judged, child, unmeasured, failed], links, definitions);

  assert.deepEqual(plot.points.map((point) => point.data.id), ["root", "child"]);
  assert.deepEqual(plot.ranked.map((point) => point.data.id), ["child", "root"]);
  assert.deepEqual(plot.links.map((link) => [link.source.data.id, link.target.data.id]), [["root", "child"]]);
  assert.equal(plot.omitted, 1, "only successful experiments without the metric are counted as omitted");
  assert.equal(plot.maximumGeneration, 2);
  assert.equal(plot.yDomain[0] < 5 && plot.yDomain[1] > 7, true);

  const empty = metrics.preparePlot([judged, failed], [], definitions);
  assert.equal(empty.points.length, 0);
  assert.equal(empty.emptyTitle, "No successful Reward results yet");
});

test("the leaderboard ranks only successful experiments and omits the constant status column", () => {
  const source = fs.readFileSync(path.join(__dirname, "../inventory_arena/services/api/static/dashboard.js"), "utf8");
  const leaderboard = source.slice(source.indexOf("function overallLeaderboardSort("), source.indexOf("function buildLineageHierarchy("));
  const leaderboardView = { innerHTML: "" };
  const context = vm.createContext({
    state: {
      definitions: metrics.orderedDefinitions(definitions),
      experiments: [
        record("runner-up", { reward: 8, latency: 2 }),
        record("judging", { reward: 99, latency: 1 }, "JUDGE"),
        record("failed", { reward: 50, latency: 1 }, "FAIL"),
        record("winner", { reward: 9, latency: 3 }),
      ],
      leaderboardSortKey: "rank",
      leaderboardSortDirection: "asc",
    },
    leaderboardView,
    metrics,
    escapeHtml: metrics.escapeHtml,
    emptyState: (title) => `<empty>${title}</empty>`,
  });
  vm.runInContext(leaderboard, context);

  context.renderLeaderboard();

  const rows = [...leaderboardView.innerHTML.matchAll(/<tr data-experiment-id="([^"]+)"/g)].map(([, id]) => id);
  assert.deepEqual(rows, ["winner", "runner-up"]);
  assert.doesNotMatch(leaderboardView.innerHTML, /data-leaderboard-sort="status"|>\s*Status\s*</);

  context.state.leaderboardSortKey = "name";
  context.renderLeaderboard();
  assert.deepEqual([...leaderboardView.innerHTML.matchAll(/<tr data-experiment-id="([^"]+)"/g)].map(([, id]) => id), [
    "runner-up", "winner",
  ]);

  context.state.experiments = [record("judging", { reward: 99 }, "JUDGE")];
  context.renderLeaderboard();
  assert.equal(leaderboardView.innerHTML, "<empty>No ranked results yet</empty>");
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
