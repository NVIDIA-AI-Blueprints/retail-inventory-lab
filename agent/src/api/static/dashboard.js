const metrics = window.DashboardMetrics;

const TONE_CLASSES = {
  neutral: "bg-slate-100 text-slate-600 dark:bg-white/10 dark:text-slate-300",
  info: "bg-blue-50 text-blue-700 dark:bg-blue-500/15 dark:text-blue-300",
  warning: "bg-amber-50 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300",
  success: "bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300",
  danger: "bg-red-50 text-red-700 dark:bg-red-500/15 dark:text-red-300",
};

const TONE_COLORS = {
  neutral: "#64748b",
  info: "#2563eb",
  warning: "#d97706",
  success: "#059669",
  danger: "#dc2626",
};

const VIEW_COPY = {
  kanban: ["Experiment board", "Current work across the experiment lifecycle."],
  leaderboard: ["Leaderboard", "Compare experiments with recorded evaluation results."],
  lineage: ["Experiment lineage", "Trace the decisions and descendants behind every experiment."],
  evolution: ["Metric evolution", "Compare the primary metric across experiment generations and branches."],
};

const ROUTE_VIEWS = {
  "/": "kanban",
  "/leaderboard": "leaderboard",
  "/lineage": "lineage",
  "/metric-evolution": "evolution",
  "/cost-evolution": "evolution",
};

const REFRESH_EVENTS = [
  "experiments.created",
  "experiments.status-changed",
  "experiments.results-changed",
  "subagents.job-scheduled",
  "subagents.job-start",
  "subagents.job-end",
  "subagents.job-stop",
];

const state = {
  view: "kanban",
  definitions: [],
  statuses: [],
  experiments: [],
  selectedExperimentId: null,
  selectedActivity: null,
  collapsedStatuses: new Set(),
  leaderboardSortKey: "rank",
  leaderboardSortDirection: "asc",
  lineageGraph: null,
  lineageResizeTimer: null,
  refreshTimer: null,
};

const artifactContent = document.querySelector("#artifact-content");
const artifactDialog = document.querySelector("#artifact-detail");
const board = document.querySelector("#kanban-board");
const connectionDot = document.querySelector("#connection-dot");
const connectionLabel = document.querySelector("#connection-label");
const detailContent = document.querySelector("#detail-content");
const detailDrawer = document.querySelector("#experiment-detail");
const error = document.querySelector("#error");
const leaderboardView = document.querySelector("#leaderboard-view");
const lineageContent = document.querySelector("#lineage-content");
const lineageSummary = document.querySelector("#lineage-summary");
const lineageView = document.querySelector("#lineage-view");
const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
let themeOverride = null;
const refreshButton = document.querySelector("#refresh");
const refreshStatus = document.querySelector("#refresh-status");
const themeToggle = document.querySelector("#theme-toggle");
const viewDescription = document.querySelector("#view-description");
const viewTitle = document.querySelector("#view-title");

const escapeHtml = metrics.escapeHtml;

function formatDate(value) {
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
}

function relativeTime(value) {
  const elapsedSeconds = Math.round((new Date(value).getTime() - Date.now()) / 1000);
  const ranges = [
    [60, "second"],
    [60, "minute"],
    [24, "hour"],
    [7, "day"],
  ];
  let duration = elapsedSeconds;
  let unit = "second";
  for (const [limit, nextUnit] of ranges) {
    unit = nextUnit;
    if (Math.abs(duration) < limit) break;
    duration = Math.round(duration / limit);
  }
  if (Math.abs(duration) >= 7 && unit === "day") {
    return formatDate(value);
  }
  return new Intl.RelativeTimeFormat(undefined, { numeric: "auto" }).format(duration, unit);
}

function toneClass(tone) {
  return TONE_CLASSES[tone] ?? TONE_CLASSES.neutral;
}

function statusPill(status) {
  return `<span class="status-pill ${toneClass(status.tone)}">${escapeHtml(status.label)}</span>`;
}

function metricMarkup(experiment) {
  return `<div class="mt-3 flex flex-wrap gap-3">${metrics.metricMarkup(experiment, state.definitions)}</div>`;
}

function renderExperimentCard(experiment, status) {
  const activityLabel = experiment.is_running ? "Active subagent" : "No active subagents";
  const activityLed = `<span class="activity-led ${experiment.is_running ? "activity-led--active" : ""}" role="img" aria-label="${activityLabel}" title="${activityLabel}"></span>`;
  return `
    <button
      type="button"
      data-experiment-id="${escapeHtml(experiment.id)}"
      class="group w-full rounded-lg border border-slate-200 bg-white p-4 text-left shadow-sm transition duration-150 hover:-translate-y-0.5 hover:border-nvidia/70 hover:shadow-md dark:border-white/10 dark:bg-[#1e1e1e] dark:hover:border-nvidia/70"
    >
      <span class="mb-3 flex items-center justify-between gap-3">
        ${statusPill(status)}
        ${activityLed}
      </span>
      <span class="block text-sm font-semibold leading-5 text-[#1e1e1e] group-hover:text-nvidia-dark dark:text-white dark:group-hover:text-nvidia">
        ${escapeHtml(experiment.name)}
      </span>
      <span class="mt-2 block truncate font-mono text-[11px] text-slate-400" title="${escapeHtml(experiment.id)}">
        ${escapeHtml(experiment.id)}
      </span>
      ${metricMarkup(experiment)}
      <span class="mt-3 block text-xs text-slate-400" title="${escapeHtml(formatDate(experiment.updated_at))}">
        Updated ${escapeHtml(relativeTime(experiment.updated_at))}
      </span>
    </button>`;
}

function renderKanban() {
  const experimentsByStatus = state.experiments.reduce((grouped, experiment) => {
    const statusExperiments = grouped.get(experiment.status) ?? [];
    statusExperiments.push(experiment);
    grouped.set(experiment.status, statusExperiments);
    return grouped;
  }, new Map());

  board.innerHTML = state.statuses.map((status) => {
    const experiments = experimentsByStatus.get(status.status) ?? [];
    const collapsed = state.collapsedStatuses.has(status.status);
    experiments.sort((left, right) => new Date(right.updated_at) - new Date(left.updated_at));
    const cards = experiments.length
      ? experiments.map((experiment) => renderExperimentCard(experiment, status)).join("")
      : '<p class="rounded-lg border border-dashed border-slate-300 px-4 py-8 text-center text-xs text-slate-400 dark:border-white/10 dark:text-slate-500">No experiments</p>';
    return `
      <section class="kanban-column ${collapsed ? "kanban-column--collapsed" : ""} min-h-[24rem] rounded-xl bg-slate-100/80 p-3 dark:bg-white/[0.035]" aria-labelledby="${escapeHtml(status.status)}-heading">
        <header class="mb-3 px-1 pb-1">
          <div class="flex items-center justify-between gap-2">
            <h2 id="${escapeHtml(status.status)}-heading" class="text-sm font-semibold">${escapeHtml(status.label)}</h2>
            <span class="grid min-w-6 place-items-center rounded-full bg-white px-1.5 py-0.5 text-[11px] font-semibold text-slate-500 shadow-sm dark:bg-white/10 dark:text-slate-300">${experiments.length}</span>
            <button type="button" class="kanban-toggle" data-kanban-toggle="${escapeHtml(status.status)}" aria-expanded="${!collapsed}" aria-label="${collapsed ? "Expand" : "Collapse"} ${escapeHtml(status.label)} column" title="${collapsed ? "Expand" : "Collapse"} column">${collapsed ? "›" : "‹"}</button>
          </div>
          <p class="mt-1 line-clamp-2 min-h-8 text-xs leading-4 text-slate-500 dark:text-slate-500">${escapeHtml(status.description)}</p>
        </header>
        <div class="flex flex-col gap-3">${cards}</div>
      </section>`;
  }).join("");
}

function toggleKanbanColumn(status) {
  if (state.collapsedStatuses.has(status)) state.collapsedStatuses.delete(status);
  else state.collapsedStatuses.add(status);
  renderKanban();
}

function overallLeaderboardSort(left, right) {
  return metrics.compareRank(left, right, state.definitions);
}

function leaderboardSort(left, right) {
  const { leaderboardSortKey: key, leaderboardSortDirection: direction } = state;
  if (key === "rank") return metrics.compareRank(left, right, state.definitions, direction === "desc");
  const definition = state.definitions.find((item) => `metric:${item.key}` === key);
  if (definition) {
    const reverse = direction !== (definition.direction === "maximize" ? "desc" : "asc");
    return metrics.compareMetric(left, right, definition, reverse) || overallLeaderboardSort(left, right);
  }
  const result = key === "name" ? left.name.localeCompare(right.name)
    : state.statuses.findIndex((item) => item.status === left.status) - state.statuses.findIndex((item) => item.status === right.status);
  return (direction === "asc" ? result : -result) || overallLeaderboardSort(left, right);
}

function leaderboardSortHeader(label, key, alignment = "left") {
  const active = state.leaderboardSortKey === key;
  const direction = state.leaderboardSortDirection;
  const ariaSort = active ? `${direction}ending` : "none";
  const indicator = active ? (direction === "asc" ? "↑" : "↓") : "↕";
  return `
    <th class="px-5 py-3 ${alignment === "right" ? "text-right" : "text-left"}" aria-sort="${ariaSort}">
      <button type="button" data-leaderboard-sort="${escapeHtml(key)}" class="inline-flex w-full items-center gap-1.5 hover:text-slate-700 dark:hover:text-slate-200 ${alignment === "right" ? "justify-end" : "justify-start"}">
        ${escapeHtml(label)} <span aria-hidden="true">${indicator}</span>
      </button>
    </th>`;
}

function setLeaderboardSort(key) {
  if (state.leaderboardSortKey === key) {
    state.leaderboardSortDirection = state.leaderboardSortDirection === "asc" ? "desc" : "asc";
  } else {
    state.leaderboardSortKey = key;
    state.leaderboardSortDirection = state.definitions.find((item) => `metric:${item.key}` === key)?.direction === "maximize"
      ? "desc"
      : "asc";
  }
  renderLeaderboard();
}

function renderLeaderboard() {
  const ranked = state.experiments
    .filter((experiment) => metrics.eligible(experiment, state.definitions))
    .sort(leaderboardSort);
  if (!ranked.length) {
    leaderboardView.innerHTML = emptyState(
      state.definitions.length ? "No ranked results yet" : "No metrics configured",
      "Experiments are unranked until a configured ranking metric has a recorded value.",
    );
    return;
  }

  const overall = [...ranked].sort(overallLeaderboardSort);
  const ranks = new Map(overall.map((experiment, index) => [experiment.id, index + 1]));
  const topCards = overall.slice(0, 3).map((experiment, index) => `
    <button type="button" data-experiment-id="${escapeHtml(experiment.id)}" class="rounded-xl border ${index === 0 ? "border-nvidia bg-nvidia/5" : "border-slate-200 bg-white dark:border-white/10 dark:bg-[#1e1e1e]"} p-5 text-left transition hover:-translate-y-0.5 hover:shadow-md">
      <span class="text-xs font-semibold uppercase tracking-wider text-slate-400">${index === 0 ? "🏆 " : ""}Rank ${index + 1}</span>
      <span class="mt-2 block text-base font-semibold">${escapeHtml(experiment.name)}</span>
      <span class="mt-4 grid grid-cols-2 gap-3">
        ${metrics.metricMarkup(experiment, state.definitions)}
      </span>
    </button>`).join("");

  const rows = ranked.map((experiment) => {
    const rank = ranks.get(experiment.id);
    const status = state.statuses.find((item) => item.status === experiment.status);
    return `
      <tr data-experiment-id="${escapeHtml(experiment.id)}" tabindex="0" class="cursor-pointer border-t border-slate-100 transition hover:bg-slate-50 dark:border-white/10 dark:hover:bg-white/5">
        <td class="px-5 py-4 text-sm font-semibold text-slate-400">${rank === 1 ? '<span aria-label="Winner">🏆</span> ' : ""}${rank}</td>
        <td class="px-5 py-4"><span class="block text-sm font-medium">${escapeHtml(experiment.name)}</span><span class="mt-1 block font-mono text-[11px] text-slate-400">${escapeHtml(experiment.id)}</span></td>
        <td class="px-5 py-4">${status ? statusPill(status) : escapeHtml(experiment.status)}</td>
        ${state.definitions.map((definition) => `<td class="px-5 py-4 text-right text-sm font-medium">${escapeHtml(metrics.formatMetric(experiment.metrics[definition.key], definition))}</td>`).join("")}
      </tr>`;
  }).join("");

  leaderboardView.innerHTML = `
    <div class="grid gap-4 md:grid-cols-3">${topCards}</div>
    <div class="mt-6 overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-white/10 dark:bg-[#1e1e1e]">
      <div class="overflow-x-auto">
        <table class="w-full border-collapse">
          <thead class="bg-slate-50 text-left text-xs font-semibold uppercase tracking-wider text-slate-400 dark:bg-white/5">
            <tr>
              ${leaderboardSortHeader("Rank", "rank")}
              ${leaderboardSortHeader("Experiment", "name")}
              ${leaderboardSortHeader("Status", "status")}
              ${state.definitions.map((definition) => definition.leaderboard_priority == null
                ? `<th class="px-5 py-3 text-right">${escapeHtml(definition.label)}</th>`
                : leaderboardSortHeader(definition.label, `metric:${definition.key}`, "right")).join("")}
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
}

function buildLineageHierarchy() {
  const records = new Map(state.experiments.map((experiment) => [experiment.id, { ...experiment, children: [] }]));
  const roots = [];
  for (const experiment of records.values()) {
    const parent = experiment.parent_id ? records.get(experiment.parent_id) : null;
    if (parent) parent.children.push(experiment);
    else roots.push(experiment);
  }
  return window.d3.hierarchy({ id: "lineage-root", children: roots });
}

function renderLineage() {
  if (state.lineageGraph) {
    state.lineageGraph.destroy();
    state.lineageGraph = null;
  }
  if (!state.experiments.length) {
    lineageSummary.textContent = "";
    lineageContent.innerHTML = emptyState("No experiment lineage yet", "Create an experiment to begin the family tree.");
    return;
  }
  if (state.view === "lineage" && !window.cytoscape) {
    lineageSummary.textContent = "";
    lineageContent.innerHTML = emptyState("Lineage library unavailable", "Check the network connection and refresh the page.");
    return;
  }
  if (state.view === "evolution" && !window.d3) {
    lineageSummary.textContent = "";
    lineageContent.innerHTML = emptyState("Chart library unavailable", "Check the network connection and refresh the page.");
    return;
  }
  if (state.view === "evolution") renderMetricEvolution(buildLineageHierarchy());
  else renderFamilyTree();
}

function renderFamilyTree() {
  const experimentIds = new Set(state.experiments.map((experiment) => experiment.id));
  const rootCount = state.experiments.filter((experiment) => !experiment.parent_id || !experimentIds.has(experiment.parent_id)).length;
  lineageSummary.textContent = `${state.experiments.length} experiment${state.experiments.length === 1 ? "" : "s"} · ${rootCount} root${rootCount === 1 ? "" : "s"} · Drag to pan · Scroll to zoom`;
  const cards = state.experiments.map((experiment) => {
    const status = state.statuses.find((item) => item.status === experiment.status);
    const activityLabel = experiment.is_running ? "Active subagent" : "No active subagents";
    const activityLed = `<span class="activity-led ${experiment.is_running ? "activity-led--active" : ""}" role="img" aria-label="${activityLabel}" title="${activityLabel}"></span>`;
    return `
      <article
        class="lineage-card"
        data-lineage-card="${escapeHtml(experiment.id)}"
        style="--lineage-status-color:${TONE_COLORS[status?.tone] ?? TONE_COLORS.neutral}"
      >
        <div class="lineage-card__header">${status ? statusPill(status) : escapeHtml(experiment.status)}${activityLed}</div>
        <div class="lineage-card__name">${escapeHtml(experiment.name)}</div>
        <div class="lineage-card__id">${escapeHtml(experiment.id)}</div>
      </article>`;
  }).join("");
  lineageContent.innerHTML = `
    <div class="lineage-graph-shell">
      <div id="lineage-graph" role="img" aria-label="Interactive experiment lineage graph"></div>
      <div class="lineage-card-layer" aria-hidden="true">${cards}</div>
      <div class="lineage-controls" aria-label="Lineage viewport controls">
        <button type="button" data-lineage-control="zoom-out" aria-label="Zoom out" title="Zoom out">−</button>
        <button type="button" data-lineage-control="fit" aria-label="Fit graph" title="Fit graph">⌂</button>
        <button type="button" data-lineage-control="zoom-in" aria-label="Zoom in" title="Zoom in">+</button>
      </div>
    </div>`;

  const dark = document.documentElement.classList.contains("dark");
  const nodes = state.experiments.map((experiment) => ({ data: { id: experiment.id } }));
  const edges = state.experiments
    .filter((experiment) => experiment.parent_id && experimentIds.has(experiment.parent_id))
    .map((experiment) => ({
      data: {
        id: `lineage-${experiment.parent_id}-${experiment.id}`,
        source: experiment.parent_id,
        target: experiment.id,
      },
    }));

  const graph = window.cytoscape({
    container: document.querySelector("#lineage-graph"),
    elements: [...nodes, ...edges],
    autoungrabify: true,
    boxSelectionEnabled: false,
    minZoom: 0.25,
    maxZoom: 2.5,
    style: [
      {
        selector: "node",
        style: {
          width: 228,
          height: 120,
          shape: "round-rectangle",
          "background-opacity": 0.001,
          "border-width": 0,
          "overlay-opacity": 0,
        },
      },
      {
        selector: "edge",
        style: {
          width: 1.5,
          "line-color": dark ? "#475569" : "#cbd5e1",
          "target-arrow-color": dark ? "#64748b" : "#94a3b8",
          "target-arrow-shape": "triangle",
          "curve-style": "bezier",
          "arrow-scale": 0.8,
        },
      },
    ],
    layout: {
      name: "dagre",
      rankDir: "TB",
      nodeSep: 48,
      rankSep: 84,
      padding: 48,
      fit: true,
      animate: false,
    },
  });
  state.lineageGraph = graph;
  graph.on("tap", "node", (event) => showExperimentDetail(event.target.id()));

  const graphElement = document.querySelector("#lineage-graph");
  const cardsById = new Map(
    [...lineageContent.querySelectorAll("[data-lineage-card]")].map((card) => [card.dataset.lineageCard, card]),
  );
  const syncCards = () => {
    const zoom = graph.zoom();
    for (const node of graph.nodes()) {
      const card = cardsById.get(node.id());
      const position = node.renderedPosition();
      card.style.left = `${position.x}px`;
      card.style.top = `${position.y}px`;
      card.style.transform = `translate(-50%, -50%) scale(${zoom})`;
      card.classList.toggle("lineage-card--selected", node.selected());
    }
  };
  graph.on("render select unselect", syncCards);
  syncCards();
  graph.on("mouseover", "node", () => { graphElement.style.cursor = "pointer"; });
  graph.on("mouseout", "node", () => { graphElement.style.cursor = "grab"; });
  const zoomAtCenter = (factor) => graph.zoom({
    level: Math.max(graph.minZoom(), Math.min(graph.maxZoom(), graph.zoom() * factor)),
    renderedPosition: { x: graph.width() / 2, y: graph.height() / 2 },
  });
  lineageContent.querySelector("[data-lineage-control='zoom-out']").addEventListener("click", () => zoomAtCenter(0.8));
  lineageContent.querySelector("[data-lineage-control='zoom-in']").addEventListener("click", () => zoomAtCenter(1.25));
  lineageContent.querySelector("[data-lineage-control='fit']").addEventListener("click", () => graph.fit(undefined, 48));
}

function renderMetricEvolution(hierarchy) {
  const nodes = hierarchy.descendants().slice(1);
  const plot = metrics.preparePlot(nodes, hierarchy.links(), state.definitions);
  const definition = plot.definition;
  const metricNodes = plot.points;
  const omitted = nodes.length - metricNodes.length;
  lineageSummary.textContent = definition ? `${metricNodes.length} plotted${omitted ? ` · ${omitted} without ${definition.label}` : ""} · ${metrics.directionHint(definition)}` : "Unranked";
  if (!metricNodes.length) {
    lineageContent.innerHTML = emptyState(plot.emptyTitle, plot.emptyDescription);
    return;
  }
  const rankedMetricNodes = plot.ranked;
  const rankingRows = rankedMetricNodes.map((node, index) => `
    <tr tabindex="0" data-experiment-id="${escapeHtml(node.data.id)}" data-metric-evolution-experiment-id="${escapeHtml(node.data.id)}">
      <td class="w-10 text-sm font-semibold text-slate-400">${index === 0 ? "🏆 " : ""}${index + 1}</td>
      <td><span class="block text-xs font-medium text-slate-700 dark:text-slate-200">${escapeHtml(node.data.name)}</span><span class="mt-1 block truncate font-mono text-[9px] text-slate-400">${escapeHtml(node.data.id)}</span></td>
      <td class="text-right text-xs font-semibold text-slate-600 dark:text-slate-300">${escapeHtml(metrics.formatMetric(node.data.metrics[definition.key], definition))}</td>
    </tr>`).join("");
  lineageContent.innerHTML = `
    <div class="metric-evolution-view-layout">
      <div class="metric-evolution-chart-shell">
        <svg id="metric-evolution-chart" class="metric-evolution-chart" role="img" aria-label="${escapeHtml(plot.accessibleName)}"></svg>
      </div>
      <aside class="metric-evolution-ranking" aria-label="${escapeHtml(definition.label)} ranking">
        <div class="metric-evolution-ranking__header"><h2 class="text-sm font-semibold">${escapeHtml(definition.label)} ranking</h2><p class="mt-1 text-xs text-slate-400">${escapeHtml(metrics.directionHint(definition))}.</p></div>
        <div class="metric-evolution-ranking__scroll">
          <table>
            <thead><tr><th>Rank</th><th>Experiment</th><th class="text-right">${escapeHtml(metrics.axisLabel(definition))}</th></tr></thead>
            <tbody>${rankingRows}</tbody>
          </table>
        </div>
      </aside>
    </div>`;

  const chartShell = lineageContent.querySelector(".metric-evolution-chart-shell");
  const width = Math.max(320, chartShell.clientWidth || 1200);
  const height = Math.max(320, chartShell.clientHeight || 560);
  const margin = { top: 62, right: 72, bottom: 72, left: 104 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const maximumGeneration = plot.maximumGeneration;
  const xScale = window.d3.scaleLinear()
    .domain(plot.xDomain)
    .range([margin.left, margin.left + innerWidth]);
  const yScale = window.d3.scaleLinear()
    .domain(plot.yDomain)
    .nice()
    .range([margin.top + innerHeight, margin.top]);

  const svg = window.d3.select("#metric-evolution-chart")
    .attr("width", width)
    .attr("height", height)
    .attr("viewBox", `0 0 ${width} ${height}`);
  const generationTicks = window.d3.range(maximumGeneration + 1);

  svg.append("g")
    .attr("class", "grid")
    .attr("transform", `translate(${margin.left},0)`)
    .call(window.d3.axisLeft(yScale).ticks(7).tickSize(-innerWidth).tickFormat(""));
  svg.append("g")
    .attr("class", "axis")
    .attr("transform", `translate(0,${margin.top + innerHeight})`)
    .call(window.d3.axisBottom(xScale).tickValues(generationTicks).tickFormat(window.d3.format("d")));
  svg.append("g")
    .attr("class", "axis")
    .attr("transform", `translate(${margin.left},0)`)
    .call(window.d3.axisLeft(yScale).ticks(7).tickFormat((value) => metrics.formatMetric(value, definition)));

  svg.append("text")
    .attr("class", "axis-label")
    .attr("x", margin.left + innerWidth / 2)
    .attr("y", height - 22)
    .attr("text-anchor", "middle")
    .text("Generation");
  svg.append("text")
    .attr("class", "axis-label")
    .attr("transform", "rotate(-90)")
    .attr("x", -(margin.top + innerHeight / 2))
    .attr("y", 28)
    .attr("text-anchor", "middle")
    .text(metrics.axisLabel(definition));

  const links = plot.links;
  svg.append("g")
    .selectAll("path")
    .data(links)
    .join("path")
    .attr("class", "ancestry-link")
    .attr("d", (link) => {
      const sourceX = xScale(link.source.depth - 1);
      const sourceY = yScale(link.source.data.metrics[definition.key]);
      const targetX = xScale(link.target.depth - 1);
      const targetY = yScale(link.target.data.metrics[definition.key]);
      const middleX = (sourceX + targetX) / 2;
      return `M ${sourceX} ${sourceY} C ${middleX} ${sourceY}, ${middleX} ${targetY}, ${targetX} ${targetY}`;
    });

  const points = svg.append("g")
    .selectAll("g")
    .data(metricNodes)
    .join("g")
    .attr("class", "experiment-point")
    .attr("data-experiment-id", (node) => node.data.id)
    .attr("role", "button")
    .attr("tabindex", 0)
    .attr("aria-label", (node) => metrics.pointLabel(node, definition))
    .attr("transform", (node) => `translate(${xScale(node.depth - 1)},${yScale(node.data.metrics[definition.key])})`);

  points.filter((node) => node.data.is_running)
    .append("circle")
    .attr("class", "running-halo")
    .attr("r", 15);
  points.append("circle")
    .attr("class", "point-core")
    .attr("r", 8)
    .attr("fill", (node) => {
      const status = state.statuses.find((item) => item.status === node.data.status);
      return TONE_COLORS[status?.tone] ?? TONE_COLORS.neutral;
    });
  points.append("text")
    .attr("class", "point-label")
    .attr("x", (node) => node.depth - 1 === maximumGeneration ? -13 : 13)
    .attr("y", -12)
    .attr("text-anchor", (node) => node.depth - 1 === maximumGeneration ? "end" : "start")
    .text((node) => node.data.name.length > 28 ? `${node.data.name.slice(0, 27)}…` : node.data.name);
  points.append("title").text((node) => metrics.pointLabel(node, definition));

  const rankingElements = [...lineageContent.querySelectorAll("[data-metric-evolution-experiment-id]")];
  const highlightExperiment = (experimentId) => {
    points
      .classed("is-highlighted", (node) => node.data.id === experimentId)
      .classed("is-dimmed", (node) => experimentId !== null && node.data.id !== experimentId);
    for (const row of rankingElements) {
      row.classList.toggle("is-highlighted", row.dataset.metricEvolutionExperimentId === experimentId);
    }
  };
  points
    .on("mouseenter.linked-highlight focus.linked-highlight", (_, node) => highlightExperiment(node.data.id))
    .on("mouseleave.linked-highlight blur.linked-highlight", () => highlightExperiment(null));
  for (const row of rankingElements) {
    row.addEventListener("mouseenter", () => highlightExperiment(row.dataset.metricEvolutionExperimentId));
    row.addEventListener("mouseleave", () => highlightExperiment(null));
    row.addEventListener("focus", () => highlightExperiment(row.dataset.metricEvolutionExperimentId));
    row.addEventListener("blur", () => highlightExperiment(null));
  }

  const presentStatuses = state.statuses.filter((status) => metricNodes.some((node) => node.data.status === status.status));
  const legend = svg.append("g").attr("transform", `translate(${margin.left},24)`);
  const legendItems = legend.selectAll("g")
    .data(presentStatuses)
    .join("g")
    .attr("transform", (_, index) => `translate(${index * 104},0)`);
  legendItems.append("circle")
    .attr("r", 4)
    .attr("fill", (status) => TONE_COLORS[status.tone] ?? TONE_COLORS.neutral);
  legendItems.append("text")
    .attr("class", "axis-label")
    .attr("x", 9)
    .attr("y", 4)
    .text((status) => status.label);
}

function emptyState(title, description) {
  return `<div class="grid min-h-80 place-items-center rounded-xl border border-dashed border-slate-300 bg-white/50 p-8 text-center dark:border-white/10 dark:bg-white/[0.02]"><div><h2 class="font-semibold">${escapeHtml(title)}</h2><p class="mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">${escapeHtml(description)}</p></div></div>`;
}

function renderCurrentView() {
  renderKanban();
  renderLeaderboard();
  if (["lineage", "evolution"].includes(state.view)) renderLineage();
}

function renderMarkdown(markdown) {
  if (!markdown) return '<p class="text-sm text-slate-400">Not available.</p>';
  if (!window.marked || !window.DOMPurify) return `<pre class="whitespace-pre-wrap text-sm">${escapeHtml(markdown)}</pre>`;
  return `<div class="markdown">${window.DOMPurify.sanitize(window.marked.parse(markdown))}</div>`;
}

function renderArtifactActions(activity) {
  const actions = [
    ["plan", "Plan", activity.plan_markdown],
    ["report", "Report", activity.report_markdown],
  ].filter(([, , markdown]) => markdown);
  if (!actions.length) return "";
  return `
    <section class="mt-8">
      <h2 class="mb-3 border-b border-slate-200 pb-2 text-sm font-semibold dark:border-white/10">Documents</h2>
      <div class="flex flex-wrap gap-2">${actions.map(([kind, label]) => `
        <wa-button type="button" variant="neutral" size="small" data-artifact-kind="${kind}">
          View ${label.toLowerCase()}
        </wa-button>`).join("")}</div>
    </section>`;
}

async function showArtifact(kind) {
  const activity = state.selectedActivity;
  const markdown = activity?.[`${kind}_markdown`];
  if (!markdown) return;
  await customElements.whenDefined("wa-dialog");
  const label = kind === "plan" ? "Plan" : "Report";
  artifactDialog.label = `${activity.experiment.name} - ${label}`;
  artifactContent.innerHTML = renderMarkdown(markdown);
  artifactDialog.open = true;
}

function renderJobs(title, jobs) {
  if (!jobs.length) return "";
  return `
    <section class="mt-7">
      <h3 class="mb-3 text-sm font-semibold">${escapeHtml(title)}</h3>
      <div class="space-y-2">${jobs.map((job) => `
        <div class="rounded-lg border border-slate-200 p-3 dark:border-white/10">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <span class="font-mono text-[11px] text-slate-400">${escapeHtml(job.run_id)}</span>
            <span class="status-pill ${job.status === "RUNNING" || job.status === "PENDING" ? TONE_CLASSES.success : TONE_CLASSES.neutral}">${escapeHtml(job.status)}</span>
          </div>
          <p class="mt-2 line-clamp-2 text-sm text-slate-600 dark:text-slate-300">${escapeHtml(job.prompt)}</p>
        </div>`).join("")}</div>
    </section>`;
}

async function showExperimentDetail(experimentId) {
  state.selectedExperimentId = experimentId;
  state.selectedActivity = null;
  await customElements.whenDefined("wa-drawer");
  detailContent.innerHTML = '<div class="grid min-h-72 place-items-center text-sm text-slate-400">Loading experiment…</div>';
  detailDrawer.label = "Experiment details";
  detailDrawer.open = true;
  try {
    const activity = await fetchJson(`/api/experiments/${encodeURIComponent(experimentId)}`);
    state.selectedActivity = activity;
    const experiment = activity.experiment;
    const status = state.statuses.find((item) => item.status === experiment.status);
    detailDrawer.label = experiment.name;
    detailContent.innerHTML = `
      <article class="pb-8">
        <div class="flex flex-wrap items-center gap-2">${status ? statusPill(status) : ""}${[...activity.researcher_jobs, ...activity.developer_jobs].some((job) => ["PENDING", "RUNNING"].includes(job.status)) ? '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-nvidia-dark dark:text-nvidia"><span class="h-2 w-2 animate-pulse rounded-full bg-nvidia"></span>Running</span>' : ""}</div>
        <p class="mt-3 font-mono text-xs text-slate-400">${escapeHtml(experiment.id)}</p>
        <div class="mt-5 grid grid-cols-2 gap-3">
          ${metrics.metricMarkup(experiment, state.definitions)}
        </div>
        <dl class="mt-5 grid gap-3 text-sm sm:grid-cols-2">
          <div><dt class="text-xs text-slate-400">Created</dt><dd class="mt-1">${escapeHtml(formatDate(experiment.created_at))}</dd></div>
          <div><dt class="text-xs text-slate-400">Updated</dt><dd class="mt-1">${escapeHtml(formatDate(experiment.updated_at))}</dd></div>
          <div class="sm:col-span-2"><dt class="text-xs text-slate-400">Parent experiment</dt><dd class="mt-1 font-mono text-xs">${escapeHtml(experiment.parent_id ?? "None")}</dd></div>
        </dl>
        ${renderArtifactActions(activity)}
        ${renderJobs("Research jobs", activity.researcher_jobs)}
        ${renderJobs("Development jobs", activity.developer_jobs)}
      </article>`;
  } catch (requestError) {
    detailContent.innerHTML = `<p class="rounded-lg bg-red-50 p-4 text-sm text-red-700 dark:bg-red-500/10 dark:text-red-300">${escapeHtml(requestError.message)}</p>`;
  }
}

detailContent.addEventListener("click", (event) => {
  const target = event.target.closest("[data-artifact-kind]");
  if (target) showArtifact(target.dataset.artifactKind);
});

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Request failed: ${response.status}`);
  return response.json();
}

async function refresh() {
  refreshButton.setAttribute("loading", "");
  error.classList.add("hidden");
  try {
    const [definitions, statuses, experiments] = await Promise.all([
      fetchJson("/api/experiment-metrics"),
      fetchJson("/api/experiment-statuses"),
      fetchJson("/api/experiments"),
    ]);
    state.definitions = metrics.orderedDefinitions(definitions);
    state.statuses = statuses;
    state.experiments = experiments;
    renderCurrentView();
    refreshStatus.textContent = `${experiments.length} experiment${experiments.length === 1 ? "" : "s"} · Updated ${new Date().toLocaleTimeString()}`;
    if (state.selectedExperimentId && detailDrawer.open) {
      await showExperimentDetail(state.selectedExperimentId);
    }
  } catch (requestError) {
    error.textContent = requestError instanceof Error ? requestError.message : "Unable to load experiments.";
    error.className = "mb-5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-500/20 dark:bg-red-500/10 dark:text-red-300";
    refreshStatus.textContent = "Refresh failed";
  } finally {
    refreshButton.removeAttribute("loading");
  }
}

function scheduleRefresh() {
  window.clearTimeout(state.refreshTimer);
  state.refreshTimer = window.setTimeout(refresh, 250);
}

function connectEventStream() {
  const eventSource = new EventSource("/events");
  eventSource.onopen = () => {
    connectionDot.className = "h-2 w-2 rounded-full bg-nvidia";
    connectionLabel.textContent = "Live";
  };
  eventSource.onerror = () => {
    connectionDot.className = "h-2 w-2 rounded-full bg-amber-400";
    connectionLabel.textContent = "Reconnecting";
  };
  for (const eventName of REFRESH_EVENTS) {
    eventSource.addEventListener(eventName, scheduleRefresh);
  }
}

function selectView(view) {
  state.view = view;
  document.body.classList.toggle("kanban-active", view === "kanban");
  document.body.classList.toggle("lineage-active", ["lineage", "evolution"].includes(view));
  for (const tab of document.querySelectorAll("[data-view]")) {
    if (tab.dataset.view === view) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  const sectionView = view === "evolution" ? "lineage" : view;
  for (const section of document.querySelectorAll("[data-dashboard-view]")) {
    section.classList.toggle("hidden", section.dataset.dashboardView !== sectionView);
  }
  [viewTitle.textContent, viewDescription.textContent] = VIEW_COPY[view];
  if (["lineage", "evolution"].includes(view)) renderLineage();
}

function applyTheme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  document.documentElement.classList.toggle("light", !dark);
  document.documentElement.classList.toggle("wa-dark", dark);
  document.documentElement.classList.toggle("wa-light", !dark);
  themeToggle.innerHTML = dark
    ? '<svg viewBox="0 0 24 24" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.42-1.42M17.66 6.34l1.41-1.41"></path></svg>'
    : '<svg viewBox="0 0 24 24" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M20.5 14.4A8 8 0 0 1 9.6 3.5a8.5 8.5 0 1 0 10.9 10.9Z"></path></svg>';
  themeToggle.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  if (["lineage", "evolution"].includes(state.view)) renderLineage();
}

for (const container of [board, leaderboardView, lineageView]) {
  container.addEventListener("click", (event) => {
    const target = event.target.closest("[data-experiment-id]");
    if (target) showExperimentDetail(target.dataset.experimentId);
  });
  container.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const target = event.target.closest("[data-experiment-id]");
    if (target) showExperimentDetail(target.dataset.experimentId);
  });
}

leaderboardView.addEventListener("click", (event) => {
  const target = event.target.closest("[data-leaderboard-sort]");
  if (target) setLeaderboardSort(target.dataset.leaderboardSort);
});

board.addEventListener("click", (event) => {
  const target = event.target.closest("[data-kanban-toggle]");
  if (target) toggleKanbanColumn(target.dataset.kanbanToggle);
});

refreshButton.addEventListener("click", refresh);
themeToggle.addEventListener("click", () => {
  themeOverride = !document.documentElement.classList.contains("dark");
  applyTheme(themeOverride);
});
systemTheme.addEventListener("change", (event) => {
  if (themeOverride === null) applyTheme(event.matches);
});
window.addEventListener("resize", () => {
  window.clearTimeout(state.lineageResizeTimer);
  state.lineageResizeTimer = window.setTimeout(() => {
    if (state.view === "lineage" && state.lineageGraph) {
      state.lineageGraph.resize();
      state.lineageGraph.fit(undefined, 48);
    } else if (state.view === "evolution") {
      renderLineage();
    }
  }, 120);
});

const routePath = window.location.pathname.replace(/\/$/, "") || "/";
selectView(ROUTE_VIEWS[routePath] ?? "kanban");
applyTheme(systemTheme.matches);
refresh();
connectEventStream();
window.setInterval(refresh, 60000);
