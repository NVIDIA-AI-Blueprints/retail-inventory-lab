const TONE_CLASSES = {
  neutral: "bg-slate-100 text-slate-600 dark:bg-white/10 dark:text-slate-300",
  info: "bg-blue-50 text-blue-700 dark:bg-blue-500/15 dark:text-blue-300",
  warning: "bg-amber-50 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300",
  success: "bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300",
  danger: "bg-red-50 text-red-700 dark:bg-red-500/15 dark:text-red-300",
};

const VIEW_COPY = {
  kanban: ["Experiment board", "Current work across the experiment lifecycle."],
  leaderboard: ["Leaderboard", "Compare experiments with recorded evaluation results."],
  lineage: ["Experiment lineage", "Trace the decisions and descendants behind every experiment."],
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
  statuses: [],
  experiments: [],
  selectedExperimentId: null,
  refreshTimer: null,
};

const board = document.querySelector("#kanban-board");
const connectionDot = document.querySelector("#connection-dot");
const connectionLabel = document.querySelector("#connection-label");
const detailContent = document.querySelector("#detail-content");
const detailDrawer = document.querySelector("#experiment-detail");
const error = document.querySelector("#error");
const leaderboardView = document.querySelector("#leaderboard-view");
const lineageView = document.querySelector("#lineage-view");
const refreshButton = document.querySelector("#refresh");
const refreshStatus = document.querySelector("#refresh-status");
const themeToggle = document.querySelector("#theme-toggle");
const viewDescription = document.querySelector("#view-description");
const viewTitle = document.querySelector("#view-title");

function escapeHtml(value) {
  const element = document.createElement("span");
  element.textContent = String(value);
  return element.innerHTML;
}

function formatNumber(value, options = {}) {
  return new Intl.NumberFormat(undefined, options).format(value);
}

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
  const metrics = [];
  if (experiment.total_cost !== null) {
    metrics.push(`<span><strong class="font-semibold text-slate-700 dark:text-slate-200">${formatNumber(experiment.total_cost, { maximumFractionDigits: 2 })}</strong> cost</span>`);
  }
  if (experiment.fill_rate_percentage !== null) {
    metrics.push(`<span><strong class="font-semibold text-slate-700 dark:text-slate-200">${formatNumber(experiment.fill_rate_percentage, { maximumFractionDigits: 2 })}%</strong> fill</span>`);
  }
  if (!metrics.length) return "";
  return `<div class="mt-3 flex flex-wrap gap-x-3 gap-y-1 border-t border-slate-100 pt-3 text-xs text-slate-500 dark:border-white/10 dark:text-slate-400">${metrics.join("")}</div>`;
}

function renderExperimentCard(experiment, status) {
  const running = experiment.is_running
    ? '<span class="inline-flex items-center gap-1.5 text-[11px] font-medium text-nvidia-dark dark:text-nvidia"><span class="h-1.5 w-1.5 animate-pulse rounded-full bg-nvidia"></span>Running</span>'
    : "";
  return `
    <button
      type="button"
      data-experiment-id="${escapeHtml(experiment.id)}"
      class="group w-full rounded-lg border border-slate-200 bg-white p-4 text-left shadow-sm transition duration-150 hover:-translate-y-0.5 hover:border-nvidia/70 hover:shadow-md dark:border-white/10 dark:bg-[#1e1e1e] dark:hover:border-nvidia/70"
    >
      <span class="mb-3 flex items-center justify-between gap-3">
        ${statusPill(status)}
        ${running}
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
    experiments.sort((left, right) => new Date(right.updated_at) - new Date(left.updated_at));
    const cards = experiments.length
      ? experiments.map((experiment) => renderExperimentCard(experiment, status)).join("")
      : '<p class="rounded-lg border border-dashed border-slate-300 px-4 py-8 text-center text-xs text-slate-400 dark:border-white/10 dark:text-slate-500">No experiments</p>';
    return `
      <section class="min-h-[24rem] rounded-xl bg-slate-100/80 p-3 dark:bg-white/[0.035]" aria-labelledby="${escapeHtml(status.status)}-heading">
        <header class="mb-3 px-1 pb-1">
          <div class="flex items-center justify-between gap-2">
            <h2 id="${escapeHtml(status.status)}-heading" class="text-sm font-semibold">${escapeHtml(status.label)}</h2>
            <span class="grid min-w-6 place-items-center rounded-full bg-white px-1.5 py-0.5 text-[11px] font-semibold text-slate-500 shadow-sm dark:bg-white/10 dark:text-slate-300">${experiments.length}</span>
          </div>
          <p class="mt-1 line-clamp-2 min-h-8 text-xs leading-4 text-slate-500 dark:text-slate-500">${escapeHtml(status.description)}</p>
        </header>
        <div class="flex flex-col gap-3">${cards}</div>
      </section>`;
  }).join("");
}

function leaderboardSort(left, right) {
  const leftTerminal = left.status === "SUCCESS" ? 1 : 0;
  const rightTerminal = right.status === "SUCCESS" ? 1 : 0;
  if (leftTerminal !== rightTerminal) return rightTerminal - leftTerminal;
  const fillDifference = (right.fill_rate_percentage ?? -1) - (left.fill_rate_percentage ?? -1);
  if (fillDifference) return fillDifference;
  return (left.total_cost ?? Number.POSITIVE_INFINITY) - (right.total_cost ?? Number.POSITIVE_INFINITY);
}

function renderLeaderboard() {
  const ranked = state.experiments
    .filter((experiment) => experiment.total_cost !== null || experiment.fill_rate_percentage !== null)
    .sort(leaderboardSort);
  if (!ranked.length) {
    leaderboardView.innerHTML = emptyState(
      "No evaluation results yet",
      "Record total cost or fill-rate percentage on an experiment to add it to the leaderboard.",
    );
    return;
  }

  const topCards = ranked.slice(0, 3).map((experiment, index) => `
    <button type="button" data-experiment-id="${escapeHtml(experiment.id)}" class="rounded-xl border ${index === 0 ? "border-nvidia bg-nvidia/5" : "border-slate-200 bg-white dark:border-white/10 dark:bg-[#1e1e1e]"} p-5 text-left transition hover:-translate-y-0.5 hover:shadow-md">
      <span class="text-xs font-semibold uppercase tracking-wider text-slate-400">Rank ${index + 1}</span>
      <span class="mt-2 block text-base font-semibold">${escapeHtml(experiment.name)}</span>
      <span class="mt-4 grid grid-cols-2 gap-3">
        <span class="metric"><span class="block text-xs text-slate-400">Total cost</span><strong class="mt-1 block text-lg">${experiment.total_cost === null ? "—" : formatNumber(experiment.total_cost, { maximumFractionDigits: 2 })}</strong></span>
        <span class="metric"><span class="block text-xs text-slate-400">Fill rate</span><strong class="mt-1 block text-lg">${experiment.fill_rate_percentage === null ? "—" : `${formatNumber(experiment.fill_rate_percentage, { maximumFractionDigits: 2 })}%`}</strong></span>
      </span>
    </button>`).join("");

  const rows = ranked.map((experiment, index) => {
    const status = state.statuses.find((item) => item.status === experiment.status);
    return `
      <tr data-experiment-id="${escapeHtml(experiment.id)}" tabindex="0" class="cursor-pointer border-t border-slate-100 transition hover:bg-slate-50 dark:border-white/10 dark:hover:bg-white/5">
        <td class="px-5 py-4 text-sm font-semibold text-slate-400">${index + 1}</td>
        <td class="px-5 py-4"><span class="block text-sm font-medium">${escapeHtml(experiment.name)}</span><span class="mt-1 block font-mono text-[11px] text-slate-400">${escapeHtml(experiment.id)}</span></td>
        <td class="px-5 py-4">${status ? statusPill(status) : escapeHtml(experiment.status)}</td>
        <td class="px-5 py-4 text-right text-sm font-medium">${experiment.total_cost === null ? "—" : formatNumber(experiment.total_cost, { maximumFractionDigits: 2 })}</td>
        <td class="px-5 py-4 text-right text-sm font-medium">${experiment.fill_rate_percentage === null ? "—" : `${formatNumber(experiment.fill_rate_percentage, { maximumFractionDigits: 2 })}%`}</td>
      </tr>`;
  }).join("");

  leaderboardView.innerHTML = `
    <div class="grid gap-4 md:grid-cols-3">${topCards}</div>
    <div class="mt-6 overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-white/10 dark:bg-[#1e1e1e]">
      <div class="overflow-x-auto">
        <table class="w-full border-collapse">
          <thead class="bg-slate-50 text-left text-xs font-semibold uppercase tracking-wider text-slate-400 dark:bg-white/5">
            <tr><th class="px-5 py-3">Rank</th><th class="px-5 py-3">Experiment</th><th class="px-5 py-3">Status</th><th class="px-5 py-3 text-right">Total cost</th><th class="px-5 py-3 text-right">Fill rate</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
}

function renderLineage() {
  if (!state.experiments.length) {
    lineageView.innerHTML = emptyState("No experiment lineage yet", "Create an experiment to begin the family tree.");
    return;
  }
  if (!window.d3) {
    lineageView.innerHTML = emptyState("Lineage library unavailable", "Check the network connection and refresh the page.");
    return;
  }

  const records = new Map(state.experiments.map((experiment) => [experiment.id, { ...experiment, children: [] }]));
  const roots = [];
  for (const experiment of records.values()) {
    const parent = experiment.parent_id ? records.get(experiment.parent_id) : null;
    if (parent) parent.children.push(experiment);
    else roots.push(experiment);
  }
  const hierarchy = window.d3.hierarchy({ id: "lineage-root", children: roots });
  window.d3.tree().nodeSize([240, 154])(hierarchy);
  const nodes = hierarchy.descendants().slice(1);
  const links = hierarchy.links().filter((link) => link.source.depth > 0);
  const minimumX = Math.min(...nodes.map((node) => node.x));
  const maximumX = Math.max(...nodes.map((node) => node.x));
  const maximumDepth = Math.max(...nodes.map((node) => node.depth));
  const canvasWidth = Math.max(900, maximumX - minimumX + 300);
  const canvasHeight = Math.max(420, maximumDepth * 154 + 60);
  const position = (node) => ({ x: node.x - minimumX + 40, y: (node.depth - 1) * 154 + 30 });

  const paths = links.map((link) => {
    const source = position(link.source);
    const target = position(link.target);
    const middleY = (source.y + 106 + target.y) / 2;
    return `<path d="M ${source.x + 105} ${source.y + 106} C ${source.x + 105} ${middleY}, ${target.x + 105} ${middleY}, ${target.x + 105} ${target.y}" fill="none" stroke="currentColor" stroke-width="1.5" />`;
  }).join("");

  const cards = nodes.map((node) => {
    const experiment = node.data;
    const status = state.statuses.find((item) => item.status === experiment.status);
    const point = position(node);
    return `
      <button
        type="button"
        data-experiment-id="${escapeHtml(experiment.id)}"
        class="absolute w-[210px] rounded-lg border border-slate-200 bg-white p-3 text-left shadow-sm transition hover:-translate-y-0.5 hover:border-nvidia hover:shadow-md dark:border-white/10 dark:bg-[#1e1e1e]"
        style="left:${point.x}px;top:${point.y}px"
      >
        <span class="flex items-center justify-between gap-2">${status ? statusPill(status) : ""}${experiment.is_running ? '<span class="h-2 w-2 animate-pulse rounded-full bg-nvidia" title="Running"></span>' : ""}</span>
        <span class="mt-2 line-clamp-2 block text-sm font-semibold leading-5">${escapeHtml(experiment.name)}</span>
        <span class="mt-2 block truncate font-mono text-[10px] text-slate-400">${escapeHtml(experiment.id)}</span>
      </button>`;
  }).join("");

  lineageView.innerHTML = `
    <div class="overflow-auto rounded-xl border border-slate-200 bg-[radial-gradient(circle_at_center,_rgba(148,163,184,0.16)_1px,_transparent_1px)] bg-[length:20px_20px] dark:border-white/10 dark:bg-[radial-gradient(circle_at_center,_rgba(255,255,255,0.07)_1px,_transparent_1px)]">
      <div class="relative" style="width:${canvasWidth}px;height:${canvasHeight}px">
        <svg class="absolute inset-0 text-slate-300 dark:text-slate-700" width="${canvasWidth}" height="${canvasHeight}" aria-hidden="true">${paths}</svg>
        ${cards}
      </div>
    </div>`;
}

function emptyState(title, description) {
  return `<div class="grid min-h-80 place-items-center rounded-xl border border-dashed border-slate-300 bg-white/50 p-8 text-center dark:border-white/10 dark:bg-white/[0.02]"><div><h2 class="font-semibold">${escapeHtml(title)}</h2><p class="mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">${escapeHtml(description)}</p></div></div>`;
}

function renderCurrentView() {
  renderKanban();
  renderLeaderboard();
  renderLineage();
}

function renderMarkdown(markdown) {
  if (!markdown) return '<p class="text-sm text-slate-400">Not available.</p>';
  if (!window.marked || !window.DOMPurify) return `<pre class="whitespace-pre-wrap text-sm">${escapeHtml(markdown)}</pre>`;
  return `<div class="markdown">${window.DOMPurify.sanitize(window.marked.parse(markdown))}</div>`;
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
  await customElements.whenDefined("wa-drawer");
  detailContent.innerHTML = '<div class="grid min-h-72 place-items-center text-sm text-slate-400">Loading experiment…</div>';
  detailDrawer.label = "Experiment details";
  detailDrawer.open = true;
  try {
    const activity = await fetchJson(`/api/experiments/${encodeURIComponent(experimentId)}`);
    const experiment = activity.experiment;
    const status = state.statuses.find((item) => item.status === experiment.status);
    detailDrawer.label = experiment.name;
    detailContent.innerHTML = `
      <article class="pb-8">
        <div class="flex flex-wrap items-center gap-2">${status ? statusPill(status) : ""}${[...activity.researcher_jobs, ...activity.developer_jobs].some((job) => ["PENDING", "RUNNING"].includes(job.status)) ? '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-nvidia-dark dark:text-nvidia"><span class="h-2 w-2 animate-pulse rounded-full bg-nvidia"></span>Running</span>' : ""}</div>
        <p class="mt-3 font-mono text-xs text-slate-400">${escapeHtml(experiment.id)}</p>
        <div class="mt-5 grid grid-cols-2 gap-3">
          <div class="metric"><span class="block text-xs text-slate-400">Total cost</span><strong class="mt-1 block text-xl">${experiment.total_cost === null ? "—" : formatNumber(experiment.total_cost, { maximumFractionDigits: 2 })}</strong></div>
          <div class="metric"><span class="block text-xs text-slate-400">Fill rate</span><strong class="mt-1 block text-xl">${experiment.fill_rate_percentage === null ? "—" : `${formatNumber(experiment.fill_rate_percentage, { maximumFractionDigits: 2 })}%`}</strong></div>
        </div>
        <dl class="mt-5 grid gap-3 text-sm sm:grid-cols-2">
          <div><dt class="text-xs text-slate-400">Created</dt><dd class="mt-1">${escapeHtml(formatDate(experiment.created_at))}</dd></div>
          <div><dt class="text-xs text-slate-400">Updated</dt><dd class="mt-1">${escapeHtml(formatDate(experiment.updated_at))}</dd></div>
          <div class="sm:col-span-2"><dt class="text-xs text-slate-400">Parent experiment</dt><dd class="mt-1 font-mono text-xs">${escapeHtml(experiment.parent_id ?? "None")}</dd></div>
        </dl>
        <section class="mt-8"><h2 class="mb-3 border-b border-slate-200 pb-2 text-sm font-semibold dark:border-white/10">Plan</h2>${renderMarkdown(activity.plan_markdown)}</section>
        <section class="mt-8"><h2 class="mb-3 border-b border-slate-200 pb-2 text-sm font-semibold dark:border-white/10">Report</h2>${renderMarkdown(activity.report_markdown)}</section>
        ${renderJobs("Research jobs", activity.researcher_jobs)}
        ${renderJobs("Development jobs", activity.developer_jobs)}
      </article>`;
  } catch (requestError) {
    detailContent.innerHTML = `<p class="rounded-lg bg-red-50 p-4 text-sm text-red-700 dark:bg-red-500/10 dark:text-red-300">${escapeHtml(requestError.message)}</p>`;
  }
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Request failed: ${response.status}`);
  return response.json();
}

async function refresh() {
  refreshButton.setAttribute("loading", "");
  error.classList.add("hidden");
  try {
    const [statuses, experiments] = await Promise.all([
      fetchJson("/api/experiment-statuses"),
      fetchJson("/api/experiments"),
    ]);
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
  for (const tab of document.querySelectorAll("[data-view]")) {
    tab.setAttribute("aria-selected", String(tab.dataset.view === view));
  }
  for (const section of document.querySelectorAll("[data-dashboard-view]")) {
    section.classList.toggle("hidden", section.dataset.dashboardView !== view);
  }
  [viewTitle.textContent, viewDescription.textContent] = VIEW_COPY[view];
  if (view === "lineage") renderLineage();
}

function applyTheme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  document.documentElement.classList.toggle("light", !dark);
  document.documentElement.classList.toggle("wa-dark", dark);
  document.documentElement.classList.toggle("wa-light", !dark);
  localStorage.setItem("inventory-lab-theme", dark ? "dark" : "light");
  themeToggle.innerHTML = dark
    ? '<svg viewBox="0 0 24 24" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.42-1.42M17.66 6.34l1.41-1.41"></path></svg>'
    : '<svg viewBox="0 0 24 24" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M20.5 14.4A8 8 0 0 1 9.6 3.5a8.5 8.5 0 1 0 10.9 10.9Z"></path></svg>';
  themeToggle.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  if (state.view === "lineage") renderLineage();
}

for (const tab of document.querySelectorAll("[data-view]")) {
  tab.addEventListener("click", () => selectView(tab.dataset.view));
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

refreshButton.addEventListener("click", refresh);
themeToggle.addEventListener("click", () => applyTheme(!document.documentElement.classList.contains("dark")));

const requestedView = new URLSearchParams(window.location.search).get("view");
if (requestedView && Object.hasOwn(VIEW_COPY, requestedView)) selectView(requestedView);
applyTheme(document.documentElement.classList.contains("dark"));
refresh();
connectEventStream();
window.setInterval(refresh, 60000);
