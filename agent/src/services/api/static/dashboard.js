const TONE_CLASSES = {
  neutral: "bg-slate-100 text-slate-600 dark:bg-white/10 dark:text-slate-300",
  info: "bg-blue-50 text-blue-700 dark:bg-blue-500/15 dark:text-blue-300",
  warning: "bg-amber-50 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300",
  success: "bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300",
  danger: "bg-red-50 text-red-700 dark:bg-red-500/15 dark:text-red-300",
};

const ACTIVITY_TONE_CLASSES = {
  running: "bg-nvidia/15 text-nvidia-dark dark:bg-nvidia/15 dark:text-nvidia",
  judging: TONE_CLASSES.info,
  done: TONE_CLASSES.neutral,
  failed: TONE_CLASSES.danger,
};

const APP_BASE_URL = new URL(".", import.meta.url);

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
  cost: ["Cost evolution", "Compare mean total cost across experiment generations and branches."],
};

const ROUTE_VIEWS = {
  "/": "kanban",
  "/leaderboard": "leaderboard",
  "/lineage": "lineage",
  "/cost-evolution": "cost",
};

const REFRESH_EVENTS = [
  "experiments.created",
  "experiments.deleted",
  "experiments.updated",
  "experiments.status-changed",
  "experiments.results-changed",
  "experiments.judge-blocked",
  "experiments.judge-resumed",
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
  selectedActivity: null,
  selectedJobId: null,
  selectedJobDetail: null,
  selectedJobActivity: [],
  selectedJobStatus: null,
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
const jobContent = document.querySelector("#job-content");
const jobDialog = document.querySelector("#job-detail");
const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
let themeOverride = null;
const refreshButton = document.querySelector("#refresh");
const refreshStatus = document.querySelector("#refresh-status");
const themeToggle = document.querySelector("#theme-toggle");
const toastRegion = document.querySelector("#toast-region");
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

function jobStatusTone(status) {
  if (status === "DONE") return ACTIVITY_TONE_CLASSES.done;
  if (["FAIL", "CANCELLED", "INTERRUPTED"].includes(status)) return ACTIVITY_TONE_CLASSES.failed;
  if (status === "WAITING") return TONE_CLASSES.warning;
  if (status === "RUNNING" || status === "PENDING") return ACTIVITY_TONE_CLASSES.running;
  return ACTIVITY_TONE_CLASSES.done;
}

function activityStatusTone(status) {
  if (status === "pending" || status === "in_progress") return ACTIVITY_TONE_CLASSES.running;
  if (["failed", "denied", "reject_once", "reject_always"].includes(status)) return ACTIVITY_TONE_CLASSES.failed;
  return ACTIVITY_TONE_CLASSES.done;
}

function detailBlock(value, emptyText = "Not recorded") {
  const text = value === null || value === undefined || value === "" ? emptyText : value;
  return `<pre class="mt-2 max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-slate-100 p-3 text-xs leading-5 text-slate-700 dark:bg-white/[0.06] dark:text-slate-200">${escapeHtml(text)}</pre>`;
}

function jsonDetailBlock(value) {
  return detailBlock(JSON.stringify(value ?? {}, null, 2));
}

function activityKindLabel(kind) {
  return {
    assistant: "Assistant",
    progress: "Progress",
    tool: "Tool",
    permission: "Permission",
  }[kind] ?? "Activity";
}

function mergeJobActivity(existing, updates) {
  const merged = [...existing];
  for (const update of updates) {
    const toolIndex = update.tool_call_id
      ? merged.findIndex((item) => item.tool_call_id === update.tool_call_id)
      : -1;
    if (toolIndex >= 0) {
      const previous = merged[toolIndex];
      merged[toolIndex] = {
        ...previous,
        ...update,
        sequence: previous.sequence,
        message: update.message === "Use tool" ? previous.message : update.message,
      };
      continue;
    }
    const sequenceIndex = merged.findIndex((item) => item.sequence === update.sequence);
    if (sequenceIndex >= 0) merged[sequenceIndex] = update;
    else merged.push(update);
  }
  merged.sort((left, right) => left.sequence - right.sequence);
  return merged.slice(-100);
}

function renderActivityItem(item) {
  const status = item.tool_status
    ? `<span class="rounded px-1.5 py-0.5 font-mono text-[10px] ${activityStatusTone(item.tool_status)}">${escapeHtml(item.tool_status)}</span>`
    : "";
  const permissionActions = item.kind === "permission" && item.tool_status === "pending"
    ? `<div class="mt-3 flex flex-wrap gap-2" role="group" aria-label="Permission choices">
        ${(item.permission_options ?? []).map((option) => {
          const reject = option.kind.startsWith("reject");
          const classes = reject
            ? "border-red-300 text-red-700 hover:bg-red-50 dark:border-red-500/40 dark:text-red-300 dark:hover:bg-red-500/10"
            : "border-nvidia/50 text-nvidia-dark hover:bg-nvidia/10 dark:text-nvidia";
          return `<button type="button" data-permission-id="${escapeHtml(item.permission_id)}" data-permission-option-id="${escapeHtml(option.option_id)}" class="rounded-md border px-3 py-1.5 text-xs font-semibold disabled:cursor-wait disabled:opacity-50 ${classes}">${escapeHtml(option.name)}</button>`;
        }).join("")}
      </div>
      <p data-permission-feedback="${escapeHtml(item.permission_id)}" class="mt-2 text-xs text-slate-500 dark:text-slate-400" aria-live="polite"></p>`
    : "";
  return `
    <li data-activity-sequence="${escapeHtml(item.sequence)}" class="relative border-l border-slate-200 pb-4 pl-4 last:pb-0 dark:border-white/10">
      <span class="absolute -left-1 top-1 h-2 w-2 rounded-full bg-nvidia"></span>
      <div class="flex flex-wrap items-center gap-2">
        <span class="text-[10px] font-semibold uppercase tracking-wide text-slate-400">${escapeHtml(activityKindLabel(item.kind))}</span>
        ${status}
        <time class="text-[10px] text-slate-400">${escapeHtml(new Date(item.created_at).toLocaleTimeString())}</time>
      </div>
      <p class="mt-1 whitespace-pre-wrap break-words text-xs leading-5 text-slate-700 dark:text-slate-200">${escapeHtml(item.message)}</p>
      ${permissionActions}
    </li>`;
}

function renderJobActivity(activity, jobStatus) {
  const live = ["PENDING", "RUNNING", "WAITING"].includes(jobStatus);
  const content = activity.length
    ? `<ol id="job-activity-list">${activity.map(renderActivityItem).join("")}</ol>`
    : `<p class="rounded-lg border border-dashed border-slate-300 p-4 text-sm text-slate-500 dark:border-white/15 dark:text-slate-400">${live ? "Waiting for live activity…" : "No live activity was captured for this job."}</p>`;
  return `
    <section id="job-activity">
      <div class="mb-3 flex items-center justify-between gap-3">
        <h3 class="text-sm font-semibold">Activity</h3>
        <span class="inline-flex items-center gap-1.5 text-xs text-slate-400">
          ${live ? '<span class="h-2 w-2 animate-pulse rounded-full bg-nvidia"></span>Live' : "Completed"}
        </span>
      </div>
      <div id="job-activity-content" class="max-h-80 overflow-auto pr-2" aria-live="polite">${content}</div>
    </section>`;
}

function scrollJobActivityToBottom() {
  const content = document.querySelector("#job-activity-content");
  if (content) content.scrollTop = content.scrollHeight;
}

function metricMarkup(experiment) {
  const metrics = [];
  if (experiment.kpis.mean_total_cost !== null) {
    metrics.push(`<span><strong class="font-semibold text-slate-700 dark:text-slate-200">${formatNumber(experiment.kpis.mean_total_cost, { maximumFractionDigits: 2 })}</strong> mean total cost</span>`);
  }
  if (experiment.kpis.mean_fill_rate_percentage !== null) {
    metrics.push(`<span><strong class="font-semibold text-slate-700 dark:text-slate-200">${formatNumber(experiment.kpis.mean_fill_rate_percentage, { maximumFractionDigits: 2 })}%</strong> fill</span>`);
  }
  if (!metrics.length) return "";
  return `<div class="mt-3 flex flex-wrap gap-x-3 gap-y-1 border-t border-slate-100 pt-3 text-xs text-slate-500 dark:border-white/10 dark:text-slate-400">${metrics.join("")}</div>`;
}

function experimentActivity(experiment) {
  if (experiment.is_blocked) return { className: "activity-led--blocked", label: "Judge action blocked" };
  if (experiment.is_awaiting_approval) return { className: "activity-led--approval", label: "User approval required" };
  if (experiment.is_running) return { className: "activity-led--active", label: "Active subagent" };
  if (experiment.is_judging) return { className: "activity-led--judging", label: "Judge evaluating" };
  return { className: "", label: "No active work" };
}

function renderExperimentCard(experiment, status) {
  const activity = experimentActivity(experiment);
  const activityLed = `<span class="activity-led ${activity.className}" role="img" aria-label="${activity.label}" title="${activity.label}"></span>`;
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
  const leftTerminal = left.status === "SUCCESS" ? 1 : 0;
  const rightTerminal = right.status === "SUCCESS" ? 1 : 0;
  if (leftTerminal !== rightTerminal) return rightTerminal - leftTerminal;
  const costDifference = (left.kpis.mean_total_cost ?? Number.POSITIVE_INFINITY) - (right.kpis.mean_total_cost ?? Number.POSITIVE_INFINITY);
  if (costDifference) return costDifference;
  const fillDifference = (right.kpis.mean_fill_rate_percentage ?? -1) - (left.kpis.mean_fill_rate_percentage ?? -1);
  if (fillDifference) return fillDifference;
  return (right.kpis.mean_service_level_percentage ?? -1) - (left.kpis.mean_service_level_percentage ?? -1);
}

function leaderboardSort(left, right) {
  const { leaderboardSortKey: key, leaderboardSortDirection: direction } = state;
  if (key === "rank") {
    const result = overallLeaderboardSort(left, right);
    return direction === "asc" ? result : -result;
  }

  let result;
  if (key === "name") {
    result = left.name.localeCompare(right.name);
  } else if (key === "status") {
    result = state.statuses.findIndex((item) => item.status === left.status)
      - state.statuses.findIndex((item) => item.status === right.status);
  } else {
    const leftValue = left.kpis[key];
    const rightValue = right.kpis[key];
    if (leftValue === null && rightValue !== null) return 1;
    if (leftValue !== null && rightValue === null) return -1;
    result = leftValue === null ? 0 : leftValue - rightValue;
  }
  const directedResult = direction === "asc" ? result : -result;
  return directedResult || left.name.localeCompare(right.name);
}

function leaderboardSortHeader(label, key, alignment = "left") {
  const active = state.leaderboardSortKey === key;
  const direction = state.leaderboardSortDirection;
  const ariaSort = active ? `${direction}ending` : "none";
  const indicator = active ? (direction === "asc" ? "↑" : "↓") : "↕";
  return `
    <th class="px-5 py-3 ${alignment === "right" ? "text-right" : "text-left"}" aria-sort="${ariaSort}">
      <button type="button" data-leaderboard-sort="${key}" class="inline-flex w-full items-center gap-1.5 hover:text-slate-700 dark:hover:text-slate-200 ${alignment === "right" ? "justify-end" : "justify-start"}">
        ${escapeHtml(label)} <span aria-hidden="true">${indicator}</span>
      </button>
    </th>`;
}

function setLeaderboardSort(key) {
  if (state.leaderboardSortKey === key) {
    state.leaderboardSortDirection = state.leaderboardSortDirection === "asc" ? "desc" : "asc";
  } else {
    state.leaderboardSortKey = key;
    state.leaderboardSortDirection = ["mean_fill_rate_percentage", "mean_service_level_percentage"].includes(key)
      ? "desc"
      : "asc";
  }
  renderLeaderboard();
}

function renderLeaderboard() {
  const ranked = state.experiments
    .filter((experiment) => experiment.kpis.mean_total_cost !== null || experiment.kpis.mean_fill_rate_percentage !== null)
    .sort(leaderboardSort);
  if (!ranked.length) {
    leaderboardView.innerHTML = emptyState(
      "No evaluation results yet",
      "Finalize an evaluated experiment to add it to the leaderboard.",
    );
    return;
  }

  const topCards = ranked.slice(0, 3).map((experiment, index) => `
    <button type="button" data-experiment-id="${escapeHtml(experiment.id)}" class="rounded-xl border ${index === 0 ? "border-nvidia bg-nvidia/5" : "border-slate-200 bg-white dark:border-white/10 dark:bg-[#1e1e1e]"} p-5 text-left transition hover:-translate-y-0.5 hover:shadow-md">
      <span class="text-xs font-semibold uppercase tracking-wider text-slate-400">${index === 0 ? "🏆 " : ""}Rank ${index + 1}</span>
      <span class="mt-2 block text-base font-semibold">${escapeHtml(experiment.name)}</span>
      <span class="mt-4 grid grid-cols-2 gap-3">
        <span class="metric"><span class="block text-xs text-slate-400">Mean total cost</span><strong class="mt-1 block text-lg">${experiment.kpis.mean_total_cost === null ? "—" : formatNumber(experiment.kpis.mean_total_cost, { maximumFractionDigits: 2 })}</strong></span>
        <span class="metric"><span class="block text-xs text-slate-400">Mean fill rate</span><strong class="mt-1 block text-lg">${experiment.kpis.mean_fill_rate_percentage === null ? "—" : `${formatNumber(experiment.kpis.mean_fill_rate_percentage, { maximumFractionDigits: 2 })}%`}</strong></span>
      </span>
    </button>`).join("");

  const rows = ranked.map((experiment, index) => {
    const status = state.statuses.find((item) => item.status === experiment.status);
    return `
      <tr data-experiment-id="${escapeHtml(experiment.id)}" tabindex="0" class="cursor-pointer border-t border-slate-100 transition hover:bg-slate-50 dark:border-white/10 dark:hover:bg-white/5">
        <td class="px-5 py-4 text-sm font-semibold text-slate-400">${index === 0 ? '<span aria-label="Winner">🏆</span> ' : ""}${index + 1}</td>
        <td class="px-5 py-4"><span class="block text-sm font-medium">${escapeHtml(experiment.name)}</span><span class="mt-1 block font-mono text-[11px] text-slate-400">${escapeHtml(experiment.id)}</span></td>
        <td class="px-5 py-4">${status ? statusPill(status) : escapeHtml(experiment.status)}</td>
        <td class="px-5 py-4 text-right text-sm font-medium">${experiment.kpis.mean_total_cost === null ? "—" : formatNumber(experiment.kpis.mean_total_cost, { maximumFractionDigits: 2 })}</td>
        <td class="px-5 py-4 text-right text-sm font-medium">${experiment.kpis.mean_fill_rate_percentage === null ? "—" : `${formatNumber(experiment.kpis.mean_fill_rate_percentage, { maximumFractionDigits: 2 })}%`}</td>
        <td class="px-5 py-4 text-right text-sm font-medium">${experiment.kpis.mean_service_level_percentage === null ? "—" : `${formatNumber(experiment.kpis.mean_service_level_percentage, { maximumFractionDigits: 2 })}%`}</td>
        <td class="px-5 py-4 text-right text-sm font-medium">${experiment.kpis.total_cost_std === null ? "—" : formatNumber(experiment.kpis.total_cost_std, { maximumFractionDigits: 2 })}</td>
        <td class="px-5 py-4 text-right text-sm font-medium">${experiment.kpis.cvar_95_total_cost === null ? "—" : formatNumber(experiment.kpis.cvar_95_total_cost, { maximumFractionDigits: 2 })}</td>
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
              ${leaderboardSortHeader("Mean total cost", "mean_total_cost", "right")}
              ${leaderboardSortHeader("Mean fill", "mean_fill_rate_percentage", "right")}
              ${leaderboardSortHeader("Service", "mean_service_level_percentage", "right")}
              ${leaderboardSortHeader("Cost std", "total_cost_std", "right")}
              ${leaderboardSortHeader("CVaR 95", "cvar_95_total_cost", "right")}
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
  if (state.view === "cost" && !window.d3) {
    lineageSummary.textContent = "";
    lineageContent.innerHTML = emptyState("Chart library unavailable", "Check the network connection and refresh the page.");
    return;
  }
  if (state.view === "cost") renderCostEvolution(buildLineageHierarchy());
  else renderFamilyTree();
}

function renderFamilyTree() {
  const experimentIds = new Set(state.experiments.map((experiment) => experiment.id));
  const rootCount = state.experiments.filter((experiment) => !experiment.parent_id || !experimentIds.has(experiment.parent_id)).length;
  lineageSummary.textContent = `${state.experiments.length} experiment${state.experiments.length === 1 ? "" : "s"} · ${rootCount} root${rootCount === 1 ? "" : "s"} · Drag to pan · Scroll to zoom`;
  const cards = state.experiments.map((experiment) => {
    const status = state.statuses.find((item) => item.status === experiment.status);
    const activity = experimentActivity(experiment);
    const activityLed = `<span class="activity-led ${activity.className}" role="img" aria-label="${activity.label}" title="${activity.label}"></span>`;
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

function renderCostEvolution(hierarchy) {
  const nodes = hierarchy.descendants().slice(1);
  const costNodes = nodes.filter((node) => node.data.kpis.mean_total_cost !== null);
  const omitted = nodes.length - costNodes.length;
  lineageSummary.textContent = `${costNodes.length} plotted${omitted ? ` · ${omitted} without cost` : ""} · Lower is better`;
  if (!costNodes.length) {
    lineageContent.innerHTML = emptyState(
      "No cost results yet",
      "Record mean total cost on an experiment to place it on the evolution plot.",
    );
    return;
  }

  const rankedCostNodes = [...costNodes].sort(
    (left, right) => left.data.kpis.mean_total_cost - right.data.kpis.mean_total_cost,
  );
  const rankingRows = rankedCostNodes.map((node, index) => `
    <tr tabindex="0" data-experiment-id="${escapeHtml(node.data.id)}" data-cost-experiment-id="${escapeHtml(node.data.id)}">
      <td class="w-10 text-sm font-semibold text-slate-400">${index === 0 ? "🏆 " : ""}${index + 1}</td>
      <td><span class="block text-xs font-medium text-slate-700 dark:text-slate-200">${escapeHtml(node.data.name)}</span><span class="mt-1 block truncate font-mono text-[9px] text-slate-400">${escapeHtml(node.data.id)}</span></td>
      <td class="text-right text-xs font-semibold text-slate-600 dark:text-slate-300">${formatNumber(node.data.kpis.mean_total_cost, { maximumFractionDigits: 0 })}</td>
    </tr>`).join("");
  lineageContent.innerHTML = `
    <div class="cost-view-layout">
      <div class="cost-chart-shell">
        <svg id="cost-evolution-chart" class="cost-chart" role="img" aria-label="Experiment mean total cost by generation"></svg>
      </div>
      <aside class="cost-ranking" aria-label="Cost leaderboard">
        <div class="cost-ranking__header"><h2 class="text-sm font-semibold">Cost ranking</h2><p class="mt-1 text-xs text-slate-400">Lower mean total cost ranks higher.</p></div>
        <div class="cost-ranking__scroll">
          <table>
            <thead><tr><th>Rank</th><th>Experiment</th><th class="text-right">Mean total cost</th></tr></thead>
            <tbody>${rankingRows}</tbody>
          </table>
        </div>
      </aside>
    </div>`;

  const chartShell = lineageContent.querySelector(".cost-chart-shell");
  const width = Math.max(320, chartShell.clientWidth || 1200);
  const height = Math.max(320, chartShell.clientHeight || 560);
  const margin = { top: 62, right: 72, bottom: 72, left: 104 };
  const innerWidth = width - margin.left - margin.right;
  const innerHeight = height - margin.top - margin.bottom;
  const maximumGeneration = Math.max(...nodes.map((node) => node.depth - 1));
  const [minimumCost, maximumCost] = window.d3.extent(costNodes, (node) => node.data.kpis.mean_total_cost);
  const costRange = maximumCost - minimumCost;
  const costPadding = costRange ? costRange * 0.12 : Math.max(maximumCost * 0.05, 1);
  const xScale = window.d3.scaleLinear()
    .domain(maximumGeneration ? [0, maximumGeneration] : [-0.5, 0.5])
    .range([margin.left, margin.left + innerWidth]);
  const yScale = window.d3.scaleLinear()
    .domain([minimumCost - costPadding, maximumCost + costPadding])
    .nice()
    .range([margin.top + innerHeight, margin.top]);

  const svg = window.d3.select("#cost-evolution-chart")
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
    .call(window.d3.axisLeft(yScale).ticks(7).tickFormat(window.d3.format(",.0f")));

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
    .text("Mean total cost");

  const costNodeIds = new Set(costNodes.map((node) => node.data.id));
  const links = hierarchy.links().filter(
    (link) => link.source.depth > 0 && costNodeIds.has(link.source.data.id) && costNodeIds.has(link.target.data.id),
  );
  svg.append("g")
    .selectAll("path")
    .data(links)
    .join("path")
    .attr("class", "ancestry-link")
    .attr("d", (link) => {
      const sourceX = xScale(link.source.depth - 1);
      const sourceY = yScale(link.source.data.kpis.mean_total_cost);
      const targetX = xScale(link.target.depth - 1);
      const targetY = yScale(link.target.data.kpis.mean_total_cost);
      const middleX = (sourceX + targetX) / 2;
      return `M ${sourceX} ${sourceY} C ${middleX} ${sourceY}, ${middleX} ${targetY}, ${targetX} ${targetY}`;
    });

  const points = svg.append("g")
    .selectAll("g")
    .data(costNodes)
    .join("g")
    .attr("class", "experiment-point")
    .attr("data-experiment-id", (node) => node.data.id)
    .attr("role", "button")
    .attr("tabindex", 0)
    .attr("aria-label", (node) => `${node.data.name}, generation ${node.depth - 1}, mean total cost ${formatNumber(node.data.kpis.mean_total_cost)}`)
    .attr("transform", (node) => `translate(${xScale(node.depth - 1)},${yScale(node.data.kpis.mean_total_cost)})`);

  points.filter((node) => node.data.is_running && !node.data.is_blocked)
    .append("circle")
    .attr("class", "running-halo")
    .attr("r", 15);
  points.filter((node) => node.data.is_judging && !node.data.is_running && !node.data.is_blocked)
    .append("circle")
    .attr("class", "judging-halo")
    .attr("r", 15);
  points.filter((node) => node.data.is_blocked)
    .append("circle")
    .attr("class", "blocked-halo")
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
  points.append("title").text((node) => {
    const fillRate = node.data.kpis.mean_fill_rate_percentage === null ? "Not recorded" : `${formatNumber(node.data.kpis.mean_fill_rate_percentage)}%`;
    return `${node.data.name}\nGeneration ${node.depth - 1}\nMean total cost: ${formatNumber(node.data.kpis.mean_total_cost)}\nMean fill rate: ${fillRate}`;
  });

  const rankingElements = [...lineageContent.querySelectorAll("[data-cost-experiment-id]")];
  const highlightExperiment = (experimentId) => {
    points
      .classed("is-highlighted", (node) => node.data.id === experimentId)
      .classed("is-dimmed", (node) => experimentId !== null && node.data.id !== experimentId);
    for (const row of rankingElements) {
      row.classList.toggle("is-highlighted", row.dataset.costExperimentId === experimentId);
    }
  };
  points
    .on("mouseenter.linked-highlight focus.linked-highlight", (_, node) => highlightExperiment(node.data.id))
    .on("mouseleave.linked-highlight blur.linked-highlight", () => highlightExperiment(null));
  for (const row of rankingElements) {
    row.addEventListener("mouseenter", () => highlightExperiment(row.dataset.costExperimentId));
    row.addEventListener("mouseleave", () => highlightExperiment(null));
    row.addEventListener("focus", () => highlightExperiment(row.dataset.costExperimentId));
    row.addEventListener("blur", () => highlightExperiment(null));
  }

  const presentStatuses = state.statuses.filter((status) => costNodes.some((node) => node.data.status === status.status));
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
  if (["lineage", "cost"].includes(state.view)) renderLineage();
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
  const newestFirst = [...jobs].sort((left, right) => new Date(right.created_at) - new Date(left.created_at));
  return `
    <section class="mt-7">
      <h3 class="mb-3 text-sm font-semibold">${escapeHtml(title)}</h3>
      <div class="space-y-2">${newestFirst.map((job) => `
        <button type="button" data-job-run-id="${escapeHtml(job.run_id)}" class="subagent-job-card group w-full flex-col items-stretch rounded-lg border border-slate-200 p-3 text-left transition hover:border-nvidia/70 hover:bg-slate-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-nvidia dark:border-white/10 dark:hover:border-nvidia/70 dark:hover:bg-white/[0.04]" aria-label="View details for ${escapeHtml(job.subagent)} job ${escapeHtml(job.run_id)}">
          <div class="flex min-w-0 items-center gap-2">
            <span class="min-w-0 flex-1 truncate text-left font-mono text-[11px] leading-4 text-slate-400">${escapeHtml(job.run_id)}</span>
            <span class="status-pill shrink-0 ${jobStatusTone(job.status)}">${escapeHtml(job.status)}</span>
          </div>
          <p class="mt-1 line-clamp-2 text-left text-sm leading-4 text-slate-600 dark:text-slate-300">${escapeHtml(job.prompt)}</p>
        </button>`).join("")}</div>
    </section>`;
}

function judgeState(judge) {
  if (!judge) return { label: "Not queued", tone: ACTIVITY_TONE_CLASSES.done };
  if (judge.block) return { label: "Blocked", tone: ACTIVITY_TONE_CLASSES.failed };
  if (!judge.decision) return { label: "Queued", tone: ACTIVITY_TONE_CLASSES.judging };
  if (judge.consumed_at) return { label: "Applied", tone: ACTIVITY_TONE_CLASSES.done };
  return { label: "Decision pending application", tone: ACTIVITY_TONE_CLASSES.judging };
}

function renderBlockedJudgeItems(items) {
  if (!items.length) return "";
  const blockedItem = items[0];
  const kindLabels = {
    judge_requested: "Judge requested human attention",
    judge_error: "Judge execution failed",
    decision_rejected: "Judge correction repeatedly rejected",
    apply_error: "Judge decision could not be applied",
  };
  const recoveryLabel = blockedItem.block?.kind === "apply_error" ? "Retry action" : "Rerun judge";
  return `
    <section class="mt-5 rounded-xl border border-red-200 bg-red-50 p-4 dark:border-red-500/25 dark:bg-red-500/10">
      <div class="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div class="flex items-start gap-3">
          <span class="mt-1 h-3 w-3 shrink-0 rounded-full bg-red-500 shadow-[0_0_7px_rgb(239_68_68/0.55)]" aria-hidden="true"></span>
          <div>
            <h2 class="font-semibold text-red-800 dark:text-red-300">Experiment blocked</h2>
            <p class="mt-1 text-sm text-red-700 dark:text-red-300/80">Progress is paused. Resolve the underlying issue, then rerun the judge.</p>
          </div>
        </div>
        <div class="shrink-0 sm:text-right">
          <wa-button type="button" variant="danger" size="small" data-resume-judge-event-id="${escapeHtml(blockedItem.event_id)}">${recoveryLabel}</wa-button>
          <p class="mt-1 min-h-4 text-xs text-red-700 dark:text-red-300" data-resume-judge-feedback role="status" aria-live="polite"></p>
        </div>
      </div>
      <div class="mt-4 space-y-3">${items.map((item) => {
        const block = item.block;
        const subagent = item.payload?.subagent ?? "subagent";
        return `
          <article class="rounded-lg border border-red-200 bg-white p-3 dark:border-red-500/20 dark:bg-[#1e1e1e]">
            <p class="text-xs font-semibold uppercase tracking-wide text-red-600 dark:text-red-400">${escapeHtml(kindLabels[block.kind] ?? "Manual recovery required")}</p>
            <p class="mt-2 text-sm font-medium text-slate-900 dark:text-white">${escapeHtml(block.message)}</p>
            <dl class="mt-3 grid gap-2 text-xs text-slate-500 sm:grid-cols-2 dark:text-slate-400">
              <div><dt class="font-medium text-slate-400">Affected job</dt><dd class="mt-0.5">${escapeHtml(subagent)}</dd></div>
              <div><dt class="font-medium text-slate-400">Blocked at</dt><dd class="mt-0.5">${escapeHtml(formatDate(block.blocked_at))}</dd></div>
              ${block.error_type ? `<div><dt class="font-medium text-slate-400">Error</dt><dd class="mt-0.5 font-mono">${escapeHtml(block.error_type)}</dd></div>` : ""}
              ${block.action_index !== null ? `<div><dt class="font-medium text-slate-400">Action index</dt><dd class="mt-0.5 font-mono">${escapeHtml(block.action_index)}</dd></div>` : ""}
            </dl>
            <button type="button" data-job-run-id="${escapeHtml(item.event_id)}" class="mt-3 text-xs font-semibold text-red-700 underline underline-offset-2 hover:text-red-900 dark:text-red-300 dark:hover:text-red-200">View affected job · ${escapeHtml(item.event_id)}</button>
          </article>`;
      }).join("")}</div>
    </section>`;
}

async function showJobDetail(runId, { preserveScroll = false } = {}) {
  const refreshInPlace = preserveScroll && jobDialog.open && state.selectedJobId === runId;
  const previousDetail = state.selectedJobDetail;
  state.selectedJobId = runId;
  await customElements.whenDefined("wa-dialog");
  if (!refreshInPlace) {
    state.selectedJobDetail = null;
    jobDialog.label = "Subagent job details";
    jobContent.innerHTML = '<div class="grid min-h-72 place-items-center text-sm text-slate-400">Loading job…</div>';
    jobDialog.open = true;
  }
  try {
    const detail = await fetchJson(appUrl(`api/subagent-jobs/${encodeURIComponent(runId)}`));
    const normalizedDetail = { ...detail, activity: mergeJobActivity([], detail.activity ?? []) };
    if (refreshInPlace && JSON.stringify(normalizedDetail) === JSON.stringify(previousDetail)) return;
    const scrollTop = refreshInPlace ? jobContent.scrollTop : 0;
    const { job, judge, activity } = normalizedDetail;
    state.selectedJobDetail = normalizedDetail;
    state.selectedJobActivity = activity;
    state.selectedJobStatus = job.status;
    const judgeStatus = judgeState(judge);
    const judgeActions = Array.isArray(judge?.decision?.actions)
      ? judge.decision.actions
      : judge?.decision?.action
        ? [judge.decision.action]
        : [];
    jobDialog.label = `${job.subagent} job`;
    jobContent.innerHTML = `
      <article class="space-y-7 pb-2">
        <header>
          <div class="flex flex-wrap items-center gap-2">
            <span class="status-pill ${jobStatusTone(job.status)}">${escapeHtml(job.status)}</span>
            <span class="status-pill ${judgeStatus.tone}">Judge: ${escapeHtml(judgeStatus.label)}</span>
          </div>
          <p class="mt-3 break-all font-mono text-xs text-slate-400">${escapeHtml(job.run_id)}</p>
        </header>
        <dl class="grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-3">
          <div><dt class="text-xs text-slate-400">Subagent</dt><dd class="mt-1">${escapeHtml(job.subagent)}</dd></div>
          <div><dt class="text-xs text-slate-400">Thread</dt><dd class="mt-1 break-all font-mono text-xs">${escapeHtml(job.thread_id ?? "None")}</dd></div>
          <div><dt class="text-xs text-slate-400">Remote job</dt><dd class="mt-1 break-all font-mono text-xs">${escapeHtml(job.remote_job_id ?? "None")}</dd></div>
          <div><dt class="text-xs text-slate-400">Created</dt><dd class="mt-1">${escapeHtml(formatDate(job.created_at))}</dd></div>
          <div><dt class="text-xs text-slate-400">Started</dt><dd class="mt-1">${job.started_at ? escapeHtml(formatDate(job.started_at)) : "—"}</dd></div>
          <div><dt class="text-xs text-slate-400">Finished</dt><dd class="mt-1">${job.finished_at ? escapeHtml(formatDate(job.finished_at)) : "—"}</dd></div>
        </dl>
        ${renderJobActivity(state.selectedJobActivity, job.status)}
        <section>
          <h3 class="text-sm font-semibold">Input</h3>
          <p class="mt-3 text-xs font-medium uppercase tracking-wide text-slate-400">Prompt</p>
          ${detailBlock(job.prompt)}
          <p class="mt-4 text-xs font-medium uppercase tracking-wide text-slate-400">Launch metadata</p>
          ${jsonDetailBlock(job.launch_metadata)}
        </section>
        <section>
          <h3 class="text-sm font-semibold">Output</h3>
          ${detailBlock(job.response, "No response recorded")}
          <dl class="mt-4 grid gap-3 text-sm sm:grid-cols-2">
            <div><dt class="text-xs text-slate-400">Response path</dt><dd class="mt-1 break-all font-mono text-xs">${escapeHtml(job.response_path ?? "None")}</dd></div>
            <div><dt class="text-xs text-slate-400">Parent / resolution run</dt><dd class="mt-1 break-all font-mono text-xs">${escapeHtml(job.parent_run_id ?? "None")} / ${escapeHtml(job.resolution_run_id ?? "None")}</dd></div>
          </dl>
        </section>
        <section>
          <h3 class="text-sm font-semibold">Judge result</h3>
          ${judge?.decision ? `
            <p class="mt-3 text-xs font-medium uppercase tracking-wide text-slate-400">Rationale</p>
            ${detailBlock(judge.decision.rationale)}
            <p class="mt-4 text-xs font-medium uppercase tracking-wide text-slate-400">Actions</p>
            ${jsonDetailBlock(judgeActions)}
            <dl class="mt-4 grid gap-3 text-sm sm:grid-cols-3">
              <div><dt class="text-xs text-slate-400">Applied actions</dt><dd class="mt-1">${escapeHtml(judge.applied_action_count)} / ${escapeHtml(judgeActions.length)}</dd></div>
              <div><dt class="text-xs text-slate-400">Queued</dt><dd class="mt-1">${escapeHtml(formatDate(judge.queued_at))}</dd></div>
              <div><dt class="text-xs text-slate-400">Consumed</dt><dd class="mt-1">${judge.consumed_at ? escapeHtml(formatDate(judge.consumed_at)) : "—"}</dd></div>
            </dl>
            ${judge.block ? `
              <p class="mt-4 text-xs font-medium uppercase tracking-wide text-red-500">Blocked reason</p>
              ${jsonDetailBlock(judge.block)}` : ""}
            <details class="mt-4 rounded-lg border border-slate-200 p-3 dark:border-white/10">
              <summary class="cursor-pointer text-sm font-medium">Completion event input</summary>
              ${jsonDetailBlock(judge.payload)}
            </details>` : '<p class="mt-3 rounded-lg border border-dashed border-slate-300 p-4 text-sm text-slate-500 dark:border-white/15 dark:text-slate-400">No judge decision has been recorded for this job.</p>'}
        </section>
      </article>`;
    if (refreshInPlace) jobContent.scrollTop = scrollTop;
    scrollJobActivityToBottom();
  } catch (requestError) {
    if (refreshInPlace) throw requestError;
    jobContent.innerHTML = `<p class="rounded-lg bg-red-50 p-4 text-sm text-red-700 dark:bg-red-500/10 dark:text-red-300">${escapeHtml(requestError.message)}</p>`;
  }
}

async function showExperimentDetail(experimentId, { preserveScroll = false } = {}) {
  const refreshInPlace = preserveScroll && detailDrawer.open && state.selectedExperimentId === experimentId;
  const previousActivity = state.selectedActivity;
  state.selectedExperimentId = experimentId;
  await customElements.whenDefined("wa-drawer");
  const scrollContainer = refreshInPlace ? detailDrawer.shadowRoot?.querySelector('[part="body"]') : null;
  const scrollTop = scrollContainer?.scrollTop ?? 0;
  if (!refreshInPlace) {
    state.selectedActivity = null;
    detailContent.innerHTML = '<div class="grid min-h-72 place-items-center text-sm text-slate-400">Loading experiment…</div>';
    detailDrawer.label = "Experiment details";
    detailDrawer.open = true;
  }
  try {
    const activity = await fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}`));
    if (refreshInPlace && JSON.stringify(activity) === JSON.stringify(previousActivity)) return;
    state.selectedActivity = activity;
    const experiment = activity.experiment;
    const status = state.statuses.find((item) => item.status === experiment.status);
    const canStop = !["SUCCESS", "FAIL"].includes(experiment.status);
    const canRestart = ["SUCCESS", "FAIL"].includes(experiment.status);
    const canDelete = !experiment.is_running && !experiment.is_judging;
    detailDrawer.label = experiment.name;
    detailContent.innerHTML = `
      <article class="pb-8">
        <div class="flex flex-wrap items-start justify-between gap-3">
          <div class="flex flex-wrap items-center gap-2">${status ? statusPill(status) : ""}${experiment.is_blocked ? '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-red-600 dark:text-red-400"><span class="h-2 w-2 rounded-full bg-red-500"></span>Blocked</span>' : experiment.is_running ? '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-nvidia-dark dark:text-nvidia"><span class="h-2 w-2 animate-pulse rounded-full bg-nvidia"></span>Running</span>' : experiment.is_judging ? '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-blue-600 dark:text-blue-400"><span class="h-2 w-2 rounded-full bg-blue-500"></span>Judging</span>' : ""}</div>
          ${(canStop || canRestart || canDelete) ? `<div class="shrink-0 text-right">
            <div class="flex flex-wrap justify-end gap-2">
              ${canStop ? `<wa-button type="button" variant="danger" size="small" data-stop-experiment-id="${escapeHtml(experiment.id)}">Stop experiment</wa-button>` : ""}
              ${canRestart ? `<wa-button type="button" variant="brand" size="small" data-restart-experiment-id="${escapeHtml(experiment.id)}">Restart experiment</wa-button>` : ""}
              ${canDelete ? `<wa-button type="button" variant="danger" appearance="outlined" size="small" data-delete-experiment-id="${escapeHtml(experiment.id)}">Delete experiment</wa-button>` : ""}
            </div>
            <p class="mt-1 min-h-4 text-xs text-red-600 dark:text-red-400" data-experiment-action-feedback role="status" aria-live="polite"></p>
          </div>` : ""}
        </div>
        <p class="mt-3 font-mono text-xs text-slate-400">${escapeHtml(experiment.id)}</p>
        ${renderBlockedJudgeItems(activity.blocked_judge_items ?? [])}
        <div class="mt-5 grid grid-cols-2 gap-3">
          <div class="metric"><span class="block text-xs text-slate-400">Mean total cost</span><strong class="mt-1 block text-xl">${experiment.kpis.mean_total_cost === null ? "—" : formatNumber(experiment.kpis.mean_total_cost, { maximumFractionDigits: 2 })}</strong></div>
          <div class="metric"><span class="block text-xs text-slate-400">Mean fill rate</span><strong class="mt-1 block text-xl">${experiment.kpis.mean_fill_rate_percentage === null ? "—" : `${formatNumber(experiment.kpis.mean_fill_rate_percentage, { maximumFractionDigits: 2 })}%`}</strong></div>
          <div class="metric"><span class="block text-xs text-slate-400">Mean service level</span><strong class="mt-1 block text-xl">${experiment.kpis.mean_service_level_percentage === null ? "—" : `${formatNumber(experiment.kpis.mean_service_level_percentage, { maximumFractionDigits: 2 })}%`}</strong></div>
          <div class="metric"><span class="block text-xs text-slate-400">Total cost std</span><strong class="mt-1 block text-xl">${experiment.kpis.total_cost_std === null ? "—" : formatNumber(experiment.kpis.total_cost_std, { maximumFractionDigits: 2 })}</strong></div>
          <div class="metric"><span class="block text-xs text-slate-400">CVaR 95 total cost</span><strong class="mt-1 block text-xl">${experiment.kpis.cvar_95_total_cost === null ? "—" : formatNumber(experiment.kpis.cvar_95_total_cost, { maximumFractionDigits: 2 })}</strong></div>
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
    if (scrollContainer) scrollContainer.scrollTop = scrollTop;
  } catch (requestError) {
    if (refreshInPlace) throw requestError;
    detailContent.innerHTML = `<p class="rounded-lg bg-red-50 p-4 text-sm text-red-700 dark:bg-red-500/10 dark:text-red-300">${escapeHtml(requestError.message)}</p>`;
  }
}

detailContent.addEventListener("click", (event) => {
  const restartTarget = event.target.closest("[data-restart-experiment-id]");
  if (restartTarget) {
    restartExperiment(restartTarget);
    return;
  }
  const deleteTarget = event.target.closest("[data-delete-experiment-id]");
  if (deleteTarget) {
    deleteExperiment(deleteTarget);
    return;
  }
  const stopTarget = event.target.closest("[data-stop-experiment-id]");
  if (stopTarget) {
    stopExperiment(stopTarget);
    return;
  }
  const resumeTarget = event.target.closest("[data-resume-judge-event-id]");
  if (resumeTarget) {
    resumeJudgeItem(resumeTarget);
    return;
  }
  const artifactTarget = event.target.closest("[data-artifact-kind]");
  if (artifactTarget) {
    showArtifact(artifactTarget.dataset.artifactKind);
    return;
  }
  const jobTarget = event.target.closest("[data-job-run-id]");
  if (jobTarget) showJobDetail(jobTarget.dataset.jobRunId);
});

jobContent.addEventListener("click", (event) => {
  const permissionTarget = event.target.closest("[data-permission-option-id]");
  if (permissionTarget) resolvePermission(permissionTarget);
});

async function fetchJson(url, options = undefined) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed: ${response.status}`);
  }
  return response.json();
}

async function resumeJudgeItem(button) {
  const eventId = button.dataset.resumeJudgeEventId;
  const feedback = button.parentElement?.querySelector("[data-resume-judge-feedback]");
  button.disabled = true;
  button.setAttribute("loading", "");
  if (feedback) feedback.textContent = "Requeueing…";
  try {
    await fetchJson(appUrl(`api/judge-inbox/${encodeURIComponent(eventId)}/resume`), { method: "POST" });
    if (feedback) feedback.textContent = "Requeued.";
    await refresh();
  } catch (requestError) {
    button.disabled = false;
    if (feedback) feedback.textContent = requestError.message;
  } finally {
    button.removeAttribute("loading");
  }
}

async function stopExperiment(button) {
  const experimentId = button.dataset.stopExperimentId;
  const confirmed = window.confirm(
    "Stop this experiment? All active subagent jobs will be cancelled and the experiment will move to Failed.",
  );
  if (!confirmed) return;

  const feedback = button.closest(".shrink-0")?.querySelector("[data-experiment-action-feedback]");
  button.disabled = true;
  button.setAttribute("loading", "");
  if (feedback) feedback.textContent = "Stopping…";
  try {
    await fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}/cancel`), { method: "POST" });
    if (feedback) feedback.textContent = "Stopped.";
    await refresh();
  } catch (requestError) {
    button.disabled = false;
    if (feedback) feedback.textContent = requestError.message;
  } finally {
    button.removeAttribute("loading");
  }
}

async function restartExperiment(button) {
  const experimentId = button.dataset.restartExperimentId;
  const confirmed = window.confirm(
    "Restart this experiment? It will move to Draft and its recorded KPIs will be cleared. Associated files will be kept.",
  );
  if (!confirmed) return;

  const feedback = button.closest(".shrink-0")?.querySelector("[data-experiment-action-feedback]");
  button.disabled = true;
  button.setAttribute("loading", "");
  if (feedback) feedback.textContent = "Restarting…";
  try {
    await fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}/restart`), { method: "POST" });
    if (feedback) feedback.textContent = "Restarted.";
    await refresh();
  } catch (requestError) {
    button.disabled = false;
    if (feedback) feedback.textContent = requestError.message;
  } finally {
    button.removeAttribute("loading");
  }
}

async function deleteExperiment(button) {
  const experimentId = button.dataset.deleteExperimentId;
  const confirmed = window.confirm(
    "Delete this experiment from Arena? Associated files and job history will be kept.",
  );
  if (!confirmed) return;

  const feedback = button.closest(".shrink-0")?.querySelector("[data-experiment-action-feedback]");
  button.disabled = true;
  button.setAttribute("loading", "");
  if (feedback) feedback.textContent = "Deleting…";
  try {
    await fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}`), { method: "DELETE" });
    state.selectedExperimentId = null;
    state.selectedActivity = null;
    detailDrawer.open = false;
    await refresh();
  } catch (requestError) {
    button.disabled = false;
    if (feedback) feedback.textContent = requestError.message;
  } finally {
    button.removeAttribute("loading");
  }
}

async function resolvePermission(button) {
  const permissionId = button.dataset.permissionId;
  const optionId = button.dataset.permissionOptionId;
  const selector = `[data-permission-id="${CSS.escape(permissionId)}"]`;
  const buttons = [...jobContent.querySelectorAll(selector)];
  const feedback = jobContent.querySelector(`[data-permission-feedback="${CSS.escape(permissionId)}"]`);
  for (const choice of buttons) choice.disabled = true;
  if (feedback) feedback.textContent = "Sending decision…";
  try {
    await fetchJson(
      appUrl(`api/subagent-jobs/${encodeURIComponent(state.selectedJobId)}/permissions/${encodeURIComponent(permissionId)}`),
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ option_id: optionId }),
      },
    );
    const selected = state.selectedJobActivity
      .flatMap((item) => item.permission_options ?? [])
      .find((option) => option.option_id === optionId);
    state.selectedJobActivity = state.selectedJobActivity.map((item) => item.permission_id === permissionId
      ? { ...item, tool_status: selected?.kind ?? "resolved", permission_options: [] }
      : item);
    if (state.selectedJobDetail) state.selectedJobDetail = { ...state.selectedJobDetail, activity: state.selectedJobActivity };
    const content = document.querySelector("#job-activity-content");
    if (content) content.innerHTML = `<ol id="job-activity-list">${state.selectedJobActivity.map(renderActivityItem).join("")}</ol>`;
    scrollJobActivityToBottom();
  } catch (requestError) {
    for (const choice of buttons) choice.disabled = false;
    if (feedback) feedback.textContent = requestError.message;
  }
}

async function refresh() {
  refreshButton.setAttribute("loading", "");
  error.classList.add("hidden");
  try {
    const [statuses, experiments] = await Promise.all([
      fetchJson(appUrl("api/experiment-statuses")),
      fetchJson(appUrl("api/experiments")),
    ]);
    state.statuses = statuses;
    state.experiments = experiments;
    renderCurrentView();
    refreshStatus.textContent = `${experiments.length} experiment${experiments.length === 1 ? "" : "s"} · Updated ${new Date().toLocaleTimeString()}`;
    if (state.selectedExperimentId && detailDrawer.open) {
      await showExperimentDetail(state.selectedExperimentId, { preserveScroll: true });
    }
    if (state.selectedJobId && jobDialog.open) {
      await showJobDetail(state.selectedJobId, { preserveScroll: true });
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

function showJudgeBlockedToast(event) {
  let experimentId = null;
  let message = "Manual recovery is required.";
  try {
    const data = JSON.parse(event.data);
    if (data?.payload?.experiment_id) experimentId = data.payload.experiment_id;
    if (data?.payload?.message) message = data.payload.message;
  } catch {
    // A malformed notification should still raise a useful generic toast.
  }

  const toast = document.createElement("div");
  toast.className = "judge-blocked-toast";
  toast.setAttribute("role", "alert");
  const displayExperimentId = experimentId ?? "Unknown experiment";
  toast.innerHTML = `
    <button type="button" class="judge-blocked-toast__open" ${experimentId ? "" : "disabled"} aria-label="Open blocked experiment ${escapeHtml(displayExperimentId)}">
      <span class="judge-blocked-toast__indicator" aria-hidden="true"></span>
      <span>
        <span class="judge-blocked-toast__title">Judge action blocked</span>
        <span class="judge-blocked-toast__message"><strong>${escapeHtml(displayExperimentId)}</strong>: ${escapeHtml(message)}</span>
      </span>
    </button>
    <button type="button" class="judge-blocked-toast__close" aria-label="Dismiss notification">×</button>`;
  if (experimentId) {
    toast.querySelector(".judge-blocked-toast__open").addEventListener("click", () => {
      toast.remove();
      showExperimentDetail(experimentId);
    });
  }
  toast.querySelector(".judge-blocked-toast__close").addEventListener("click", () => toast.remove());
  toastRegion.prepend(toast);

  // Keep bursts readable without letting notifications cover the Dashboard.
  while (toastRegion.children.length > 3) toastRegion.lastElementChild.remove();
  window.setTimeout(() => toast.remove(), 10000);
}

function showSubagentActivity(event) {
  let payload;
  try {
    payload = JSON.parse(event.data)?.payload;
  } catch {
    return;
  }
  if (payload?.activity?.some((item) => item.kind === "permission")) scheduleRefresh();
  if (!payload || payload.run_id !== state.selectedJobId || !jobDialog.open) return;

  state.selectedJobActivity = mergeJobActivity(state.selectedJobActivity, payload.activity ?? []);
  if (state.selectedJobDetail) state.selectedJobDetail = { ...state.selectedJobDetail, activity: state.selectedJobActivity };

  const content = document.querySelector("#job-activity-content");
  if (!content) return;
  content.innerHTML = `<ol id="job-activity-list">${state.selectedJobActivity.map(renderActivityItem).join("")}</ol>`;
  scrollJobActivityToBottom();
}

function connectEventStream() {
  const eventSource = new EventSource(appUrl("events"));
  eventSource.onopen = () => {
    connectionDot.className = "h-2 w-2 rounded-full bg-nvidia";
    connectionLabel.textContent = "Live";
  };
  eventSource.onerror = () => {
    connectionDot.className = "h-2 w-2 rounded-full bg-red-500";
    connectionLabel.textContent = "Reconnecting";
  };
  for (const eventName of REFRESH_EVENTS) {
    eventSource.addEventListener(eventName, scheduleRefresh);
  }
  eventSource.addEventListener("experiments.judge-blocked", showJudgeBlockedToast);
  eventSource.addEventListener("subagents.activity", showSubagentActivity);
}

function appUrl(path = "") {
  return new URL(path, APP_BASE_URL);
}

function currentRoutePath() {
  const currentPath = window.location.pathname;
  if (!currentPath.startsWith(APP_BASE_URL.pathname)) return "/";
  const relativePath = currentPath.slice(APP_BASE_URL.pathname.length).replace(/\/$/, "");
  return relativePath ? `/${relativePath}` : "/";
}

function selectView(view) {
  state.view = view;
  document.body.classList.toggle("kanban-active", view === "kanban");
  document.body.classList.toggle("lineage-active", ["lineage", "cost"].includes(view));
  for (const tab of document.querySelectorAll("[data-view]")) {
    if (tab.dataset.view === view) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  const sectionView = view === "cost" ? "lineage" : view;
  for (const section of document.querySelectorAll("[data-dashboard-view]")) {
    section.classList.toggle("hidden", section.dataset.dashboardView !== sectionView);
  }
  [viewTitle.textContent, viewDescription.textContent] = VIEW_COPY[view];
  if (["lineage", "cost"].includes(view)) renderLineage();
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
  if (["lineage", "cost"].includes(state.view)) renderLineage();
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
    } else if (state.view === "cost") {
      renderLineage();
    }
  }, 120);
});

for (const link of document.querySelectorAll("[data-route]")) {
  link.href = appUrl(link.dataset.route).href;
}
selectView(ROUTE_VIEWS[currentRoutePath()] ?? "kanban");
applyTheme(systemTheme.matches);
refresh();
connectEventStream();
window.setInterval(refresh, 60000);
