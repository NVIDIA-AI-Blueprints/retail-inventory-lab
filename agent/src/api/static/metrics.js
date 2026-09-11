/* Shared by the browser Dashboard and dependency-free Node behavior tests. */
(function (root) {
  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (character) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[character]);
  }
  const orderedDefinitions = (definitions) => [...definitions].sort((a, b) => a.display_order - b.display_order);
  const rankedDefinitions = (definitions) => definitions.filter((definition) => definition.leaderboard_priority != null && definition.direction !== 'none').sort((a, b) => a.leaderboard_priority - b.leaderboard_priority);
  const primaryDefinition = (definitions) => rankedDefinitions(definitions).find((definition) => definition.leaderboard_priority === 1) ?? null;
  const hasValue = (experiment, key) => typeof experiment.metrics?.[key] === 'number' && Number.isFinite(experiment.metrics[key]);
  function formatMetric(value, definition, locale) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
    const number = new Intl.NumberFormat(locale, { maximumFractionDigits: 2 }).format(value);
    return definition.format === 'percentage' ? `${number}%` : `${number}${definition.unit ? ` ${definition.unit}` : ''}`;
  }
  const compareIds = (a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  function compareMetric(a, b, definition, reverse = false) {
    const aPresent = hasValue(a, definition.key), bPresent = hasValue(b, definition.key);
    if (aPresent !== bPresent) return aPresent ? -1 : 1;
    if (!aPresent) return 0;
    const result = a.metrics[definition.key] - b.metrics[definition.key];
    return result * (definition.direction === 'maximize' ? -1 : 1) * (reverse ? -1 : 1);
  }
  function compareRank(a, b, definitions, reverse = false) {
    for (const definition of rankedDefinitions(definitions)) {
      const result = compareMetric(a, b, definition, reverse);
      if (result) return result;
    }
    return compareIds(a, b);
  }
  const eligible = (experiment, definitions) => rankedDefinitions(definitions).some((definition) => hasValue(experiment, definition.key));
  function metricMarkup(experiment, definitions) {
    return orderedDefinitions(definitions).map((definition) => `<span class="metric" title="${escapeHtml(definition.description ?? definition.label)}" data-metric-key="${escapeHtml(definition.key)}"><span class="block text-xs text-slate-400">${escapeHtml(definition.label)}</span><strong class="mt-1 block">${escapeHtml(formatMetric(experiment.metrics?.[definition.key], definition))}</strong></span>`).join('');
  }
  const directionHint = (definition) => definition.direction === 'maximize' ? 'Higher is better' : 'Lower is better';
  const axisLabel = (definition) => `${definition.label}${definition.format === 'percentage' ? ' (%)' : definition.unit ? ` (${definition.unit})` : ''}`;
  const pointLabel = (node, definition) => `${node.data.name}, generation ${node.depth - 1}, ${definition.label}: ${formatMetric(node.data.metrics[definition.key], definition)}`;
  function preparePlot(nodes, links, definitions) {
    const definition = primaryDefinition(definitions);
    const points = definition ? nodes.filter((node) => hasValue(node.data, definition.key)) : [];
    const ids = new Set(points.map((node) => node.data.id));
    const ranked = definition ? [...points].sort((a, b) => compareMetric(a.data, b.data, definition) || compareIds(a.data, b.data)) : [];
    const values = points.map((node) => node.data.metrics[definition.key]);
    const minimum = values.length ? Math.min(...values) : 0;
    const maximum = values.length ? Math.max(...values) : 0;
    const padding = maximum !== minimum ? (maximum - minimum) * 0.12 : Math.max(Math.abs(maximum) * 0.05, 1);
    const maximumGeneration = Math.max(0, ...nodes.map((node) => node.depth - 1));
    return {
      definition, points, ranked, winner: ranked[0] ?? null,
      links: links.filter((link) => ids.has(link.source.data.id) && ids.has(link.target.data.id)),
      maximumGeneration, xDomain: maximumGeneration ? [0, maximumGeneration] : [-0.5, 0.5],
      yDomain: [minimum - padding, maximum + padding],
      accessibleName: definition ? `${axisLabel(definition)} by experiment generation. ${directionHint(definition)}.` : 'Unranked metric evolution',
      emptyTitle: definition ? `No ${definition.label} results yet` : 'No primary metric configured',
      emptyDescription: definition ? `Record ${definition.label} on an experiment to place it on the evolution plot.` : 'Experiments are unranked while the metric catalog is empty.',
    };
  }
  const api = { escapeHtml, orderedDefinitions, rankedDefinitions, primaryDefinition, hasValue, formatMetric, compareIds, compareMetric, compareRank, eligible, metricMarkup, directionHint, axisLabel, pointLabel, preparePlot };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.DashboardMetrics = api;
})(globalThis);
