// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Shared by the browser Dashboard and dependency-free Node behavior tests. */
(function (root) {
  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (character) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[character]);
  }

  const orderedDefinitions = (definitions) => [...definitions]
    .sort((left, right) => left.display_order - right.display_order);

  const rankedDefinitions = (definitions) => definitions
    .filter((definition) => definition.leaderboard_priority != null && definition.direction !== "none")
    .sort((left, right) => left.leaderboard_priority - right.leaderboard_priority);

  const primaryDefinition = (definitions) => rankedDefinitions(definitions)
    .find((definition) => definition.leaderboard_priority === 1) ?? null;

  const hasValue = (experiment, key) => typeof experiment.metrics?.[key] === "number"
    && Number.isFinite(experiment.metrics[key]);

  function formatMetric(value, definition, locale) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "—";
    const number = new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value);
    if (definition.format === "percentage") return `${number}%`;
    return `${number}${definition.unit ? ` ${definition.unit}` : ""}`;
  }

  const compareIds = (left, right) => left.id < right.id ? -1 : left.id > right.id ? 1 : 0;

  function compareMetric(left, right, definition, reverse = false) {
    const leftPresent = hasValue(left, definition.key);
    const rightPresent = hasValue(right, definition.key);
    if (leftPresent !== rightPresent) return leftPresent ? -1 : 1;
    if (!leftPresent) return 0;
    const result = left.metrics[definition.key] - right.metrics[definition.key];
    return result * (definition.direction === "maximize" ? -1 : 1) * (reverse ? -1 : 1);
  }

  function compareRank(left, right, definitions, reverse = false) {
    for (const definition of rankedDefinitions(definitions)) {
      const result = compareMetric(left, right, definition, reverse);
      if (result) return result;
    }
    return compareIds(left, right);
  }

  // Only experiments that finished in Success are ranked and plotted.
  const isSuccessful = (experiment) => experiment.status === "SUCCESS";

  const eligible = (experiment, definitions) => isSuccessful(experiment) && rankedDefinitions(definitions)
    .some((definition) => hasValue(experiment, definition.key));

  function metricMarkup(experiment, definitions) {
    return orderedDefinitions(definitions).map((definition) => `
      <span class="metric" title="${escapeHtml(definition.description ?? definition.label)}" data-metric-key="${escapeHtml(definition.key)}">
        <span class="block text-xs text-slate-400">${escapeHtml(definition.label)}</span>
        <strong class="mt-1 block">${escapeHtml(formatMetric(experiment.metrics?.[definition.key], definition))}</strong>
      </span>`).join("");
  }

  const directionHint = (definition) => definition.direction === "maximize" ? "Higher is better" : "Lower is better";
  const axisLabel = (definition) => `${definition.label}${definition.format === "percentage" ? " (%)" : definition.unit ? ` (${definition.unit})` : ""}`;
  const pointLabel = (node, definition) => `${node.data.name}, generation ${node.depth - 1}, ${definition.label}: ${formatMetric(node.data.metrics[definition.key], definition)}`;

  function preparePlot(nodes, links, definitions) {
    const definition = primaryDefinition(definitions);
    const successful = nodes.filter((node) => isSuccessful(node.data));
    const points = definition ? successful.filter((node) => hasValue(node.data, definition.key)) : [];
    const ids = new Set(points.map((node) => node.data.id));
    const ranked = definition
      ? [...points].sort((left, right) => compareMetric(left.data, right.data, definition) || compareIds(left.data, right.data))
      : [];
    const values = points.map((node) => node.data.metrics[definition.key]);
    const minimum = values.length ? Math.min(...values) : 0;
    const maximum = values.length ? Math.max(...values) : 0;
    const padding = maximum !== minimum ? (maximum - minimum) * 0.12 : Math.max(Math.abs(maximum) * 0.05, 1);
    const maximumGeneration = Math.max(0, ...nodes.map((node) => node.depth - 1));
    return {
      definition,
      points,
      // Successful experiments without the primary metric.
      omitted: successful.length - points.length,
      ranked,
      winner: ranked[0] ?? null,
      links: links.filter((link) => ids.has(link.source.data.id) && ids.has(link.target.data.id)),
      maximumGeneration,
      xDomain: maximumGeneration ? [0, maximumGeneration] : [-0.5, 0.5],
      yDomain: [minimum - padding, maximum + padding],
      accessibleName: definition
        ? `${axisLabel(definition)} by experiment generation. ${directionHint(definition)}.`
        : "Unranked metric evolution",
      emptyTitle: definition ? `No successful ${definition.label} results yet` : "No primary metric configured",
      emptyDescription: definition
        ? `Experiments appear on the evolution plot once they finish in Success with ${definition.label} recorded.`
        : "Experiments are unranked while the metric catalog is empty.",
    };
  }

  const api = {
    escapeHtml,
    orderedDefinitions,
    rankedDefinitions,
    primaryDefinition,
    hasValue,
    formatMetric,
    compareIds,
    compareMetric,
    compareRank,
    eligible,
    metricMarkup,
    directionHint,
    axisLabel,
    pointLabel,
    preparePlot,
  };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.DashboardMetrics = api;
})(globalThis);
