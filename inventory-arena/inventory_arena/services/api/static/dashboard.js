// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { confirmAction } from "./confirmation.js";
import { attachExperimentBoard, canMoveExperiment, isDropStatus } from "./board.js";
import { requestDispatch } from "./dispatch.js";

const metrics = window.DashboardMetrics;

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
  "experiments.deleted",
  "experiments.updated",
  "experiments.status-changed",
  "experiments.results-changed",
  "experiments.blocked",
  "subagents.job-scheduled",
  "subagents.job-start",
  "subagents.job-end",
  "subagents.job-cancelled",
  "subagents.job-stop",
];

const state = {
  view: "kanban",
  definitions: [],
  statuses: [],
  experiments: [],
  selectedExperimentId: null,
  selectedActivity: null,
  selectedJobId: null,
  selectedJobDetail: null,
  selectedJobActivity: [],
  selectedJobActivityHistory: null,
  collapsedStatuses: new Set(),
  leaderboardSortKey: "rank",
  leaderboardSortDirection: "asc",
  lineageGraph: null,
  lineageResizeTimer: null,
  refreshTimer: null,
  movingExperimentId: null,
  conversationDrafts: {},
  expandedConversationMessages: new Set(),
  submittingMessageFor: null,
  retryingExperimentId: null,
  // The latest failed retry, shown until its block is replaced.
  retryFeedback: null,
  // Live-message drafts, feedback, and the pending request, by run ID.
  steeringDrafts: {},
  steeringFeedback: {},
  submittingSteeringFor: null,
};

let boardControls;

const artifactContent = document.querySelector("#artifact-content");
const artifactDialog = document.querySelector("#artifact-detail");
const board = document.querySelector("#kanban-board");
const boardFeedback = document.querySelector("#board-feedback");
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

/** Return a lifecycle status's column label, such as "Judge" for JUDGE. */
function statusLabel(status) {
  const value = String(status ?? "");
  return state.statuses.find((item) => item.status === value)?.label
    ?? value.charAt(0) + value.slice(1).toLowerCase();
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
  const text = value == null || value === undefined || value === "" ? emptyText : value;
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

const LIVE_JOB_STATUSES = ["PENDING", "RUNNING", "WAITING"];
// Loaded activity is kept in full for the open job; only this many of the newest rows are rendered at first.
const ACTIVITY_RENDER_LIMIT = 200;
const ACTIVITY_PAGE_SIZE = 100;

/**
 * Merge activity updates into loaded rows, in any arrival order.
 *
 * Updates to a tool call or permission request fold into one row that keeps the
 * request's sequence and the state of its newest update (`latest_sequence`).
 */
function mergeJobActivity(existing, updates) {
  const merged = [...existing];
  for (const update of updates) {
    const requestIndex = merged.findIndex((item) => (update.tool_call_id && item.tool_call_id === update.tool_call_id)
      || (update.permission_id && item.permission_id === update.permission_id));
    if (requestIndex >= 0) {
      const previous = merged[requestIndex];
      const previousLatest = previous.latest_sequence ?? previous.sequence;
      const updateLatest = update.latest_sequence ?? update.sequence;
      // A redelivered or older update never replaces a newer state, including a decision made here.
      const [base, overlay] = updateLatest > previousLatest ? [previous, update] : [update, previous];
      merged[requestIndex] = {
        ...base,
        ...overlay,
        sequence: Math.min(previous.sequence, update.sequence),
        latest_sequence: Math.max(previousLatest, updateLatest),
        message: overlay.message === "Use tool" ? base.message : overlay.message,
      };
      continue;
    }
    const sequenceIndex = merged.findIndex((item) => item.sequence === update.sequence);
    if (sequenceIndex >= 0) merged[sequenceIndex] = update;
    else merged.push(update);
  }
  merged.sort((left, right) => left.sequence - right.sequence);
  return merged;
}

/** Return the rows to render: the newest rows, or every row from the earliest one the reader revealed. */
function renderedJobActivity(activity, activityHistory) {
  const from = activityHistory?.renderFrom;
  return from == null
    ? activity.slice(-ACTIVITY_RENDER_LIMIT)
    : activity.filter((item) => item.sequence >= from);
}

/** Group sequence numbers that were not retained after the oldest loaded entry into ascending ranges. */
function activityGaps(missing, oldest) {
  const gaps = [];
  for (const sequence of [...missing].filter((value) => value > oldest).sort((left, right) => left - right)) {
    const gap = gaps.at(-1);
    if (gap?.end === sequence - 1) gap.end = sequence;
    else gaps.push({ start: sequence, end: sequence });
  }
  return gaps;
}

function renderActivityGap(gap) {
  const count = gap.end - gap.start + 1;
  return `<li data-activity-gap="${escapeHtml(gap.start)}" class="border-l border-dashed border-slate-300 pb-4 pl-4 text-xs italic text-slate-500 last:pb-0 dark:border-white/15 dark:text-slate-400">${count === 1 ? "1 update was" : `${escapeHtml(count)} updates were`} not retained.</li>`;
}

function renderPermissionChoices(item) {
  return `<div class="mt-3 flex flex-wrap gap-2" role="group" aria-label="Permission choices">
      ${(item.permission_options ?? []).map((option) => {
        const reject = option.kind.startsWith("reject");
        const classes = reject
          ? "border-red-300 text-red-700 hover:bg-red-50 dark:border-red-500/40 dark:text-red-300 dark:hover:bg-red-500/10"
          : "border-nvidia/50 text-nvidia-dark hover:bg-nvidia/10 dark:text-nvidia";
        return `<button type="button" data-permission-id="${escapeHtml(item.permission_id)}" data-permission-option-id="${escapeHtml(option.option_id)}" class="rounded-md border px-3 py-1.5 text-xs font-semibold disabled:cursor-wait disabled:opacity-50 ${classes}">${escapeHtml(option.name)}</button>`;
      }).join("")}
    </div>
    <p data-permission-feedback="${escapeHtml(item.permission_id)}" class="mt-2 text-xs text-slate-500 dark:text-slate-400" aria-live="polite"></p>`;
}

/**
 * Render unanswered permission requests whose rows are not shown.
 *
 * A request can be older than the loaded activity, or outside the rendered rows;
 * a request that is rendered, or that loaded activity shows was answered, is skipped.
 */
function renderPendingPermissions(activity, rendered, activityHistory, live) {
  const renderedIds = new Set(rendered.map((item) => item.permission_id).filter(Boolean));
  const loaded = new Map(activity.filter((item) => item.permission_id).map((item) => [item.permission_id, item]));
  const pending = (activityHistory?.pendingPermissions ?? []).filter((request) => !renderedIds.has(request.permission_id)
    && (loaded.get(request.permission_id)?.tool_status ?? "pending") === "pending");
  if (!pending.length) return "";
  return `
    <div data-activity-pending class="mt-3 rounded-lg border border-amber-300 p-3 dark:border-amber-500/40" role="group" aria-labelledby="job-activity-pending-heading">
      <p id="job-activity-pending-heading" class="text-xs font-semibold text-amber-700 dark:text-amber-300">${live ? "Waiting for approval" : "Approval requests not resolved"}</p>
      ${pending.map((request) => `
        <div data-pending-permission="${escapeHtml(request.permission_id)}" class="mt-3">
          <div class="flex flex-wrap items-center gap-2">
            <span class="text-[10px] font-semibold uppercase tracking-wide text-slate-400">${escapeHtml(activityKindLabel(request.kind))}</span>
            ${live ? "" : `<span class="rounded px-1.5 py-0.5 font-mono text-[10px] ${ACTIVITY_TONE_CLASSES.done}">Not resolved</span>`}
            <time class="text-[10px] text-slate-400">${escapeHtml(new Date(request.created_at).toLocaleTimeString())}</time>
          </div>
          <p class="mt-1 whitespace-pre-wrap break-words text-xs leading-5 text-slate-700 dark:text-slate-200">${escapeHtml(request.message)}</p>
          ${live ? renderPermissionChoices(request) : ""}
        </div>`).join("")}
    </div>`;
}

function renderActivityItem(item, live) {
  // A finished job can no longer act on a permission request that was never answered.
  const unresolved = item.kind === "permission" && item.tool_status === "pending" && !live;
  const status = item.tool_status
    ? `<span class="rounded px-1.5 py-0.5 font-mono text-[10px] ${unresolved ? ACTIVITY_TONE_CLASSES.done : activityStatusTone(item.tool_status)}">${escapeHtml(unresolved ? "Not resolved" : item.tool_status)}</span>`
    : "";
  const permissionActions = item.kind === "permission" && item.tool_status === "pending" && live
    ? renderPermissionChoices(item)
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

/** Render loaded activity with its earlier-row controls and notes about updates that were not retained. */
function renderJobActivityContent(activity, job, activityHistory) {
  const live = LIVE_JOB_STATUSES.includes(job?.status);
  // A job that never started produced no activity, so nothing about it can be missing.
  const started = Boolean(job?.started_at);
  // Activity is saved in batches, so an interruption can lose the final unsaved batch.
  const interrupted = job?.status === "INTERRUPTED" && started
    ? '<p data-activity-interrupted class="mt-3 text-xs text-slate-500 dark:text-slate-400">Updates from the last second before this job was interrupted may be missing.</p>'
    : "";
  const rendered = renderedJobActivity(activity, activityHistory);
  const pending = renderPendingPermissions(activity, rendered, activityHistory, live);
  if (!activity.length) {
    let empty = "No activity was retained for this job.";
    if (live) empty = "Waiting for live activity…";
    else if (!started) empty = "This job did not start.";
    return `<p class="rounded-lg border border-dashed border-slate-300 p-4 text-sm text-slate-500 dark:border-white/15 dark:text-slate-400">${empty}</p>${pending}${interrupted}`;
  }
  const oldest = rendered[0].sequence;
  const hidden = activity.length - rendered.length;
  let earlier = "";
  if (hidden > 0) {
    // Rows that are already loaded are revealed before any earlier page is requested.
    const count = Math.min(hidden, ACTIVITY_RENDER_LIMIT);
    earlier = `
      <div data-activity-earlier class="mb-3 text-center">
        <button type="button" data-show-earlier-activity class="rounded-md border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 dark:border-white/20 dark:text-slate-300 dark:hover:bg-white/10">Show ${escapeHtml(count)} earlier ${count === 1 ? "row" : "rows"}</button>
      </div>`;
  } else if (activityHistory?.earlierNotRetained) {
    earlier = '<p data-activity-earlier class="mb-3 text-center text-xs text-slate-500 dark:text-slate-400">Earlier activity was not retained.</p>';
  } else if (oldest > 1) {
    const loading = Boolean(activityHistory?.loadingEarlier);
    earlier = `
      <div data-activity-earlier class="mb-3 text-center">
        <button type="button" data-load-earlier-activity aria-disabled="${loading}" class="rounded-md border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 aria-disabled:cursor-wait aria-disabled:opacity-50 dark:border-white/20 dark:text-slate-300 dark:hover:bg-white/10">${loading ? "Loading earlier…" : "Load earlier"}</button>
        ${activityHistory?.earlierError ? `<p class="mt-1 text-xs text-red-600 dark:text-red-400">${escapeHtml(activityHistory.earlierError)}</p>` : ""}
      </div>`;
  }
  const gaps = activityGaps(activityHistory?.missing ?? [], oldest);
  const items = [];
  let gapIndex = 0;
  for (const item of rendered) {
    while (gaps[gapIndex]?.start < item.sequence) items.push(renderActivityGap(gaps[gapIndex++]));
    items.push(renderActivityItem(item, live));
  }
  items.push(...gaps.slice(gapIndex).map(renderActivityGap));
  return `${earlier}<ol id="job-activity-list">${items.join("")}</ol>${pending}${interrupted}`;
}

function renderJobActivity(activity, job, activityHistory) {
  const live = LIVE_JOB_STATUSES.includes(job?.status);
  return `
    <section id="job-activity">
      <div class="mb-3 flex items-center justify-between gap-3">
        <h3 id="job-activity-heading" class="text-sm font-semibold">Activity</h3>
        <span class="inline-flex items-center gap-1.5 text-xs text-slate-400">
          ${live ? '<span class="h-2 w-2 animate-pulse rounded-full bg-nvidia"></span>Live' : "Completed"}
        </span>
      </div>
      <div id="job-activity-content" class="max-h-80 overflow-auto pr-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-nvidia" role="log" tabindex="0" aria-labelledby="job-activity-heading" aria-live="polite">${renderJobActivityContent(activity, job, activityHistory)}</div>
    </section>`;
}

function scrollJobActivityToBottom() {
  const content = document.querySelector("#job-activity-content");
  if (content) content.scrollTop = content.scrollHeight;
}

/** Return a selector for a focused activity control so a new rendering can focus its replacement. */
function activityFocusSelector(element) {
  if (element.matches("[data-load-earlier-activity]")) return "[data-load-earlier-activity]";
  // Once every loaded row is shown, the earlier-rows control becomes the earlier-page control.
  if (element.matches("[data-show-earlier-activity]")) return "[data-show-earlier-activity], [data-load-earlier-activity]";
  const { permissionId, permissionOptionId } = element.dataset;
  return permissionOptionId
    ? `[data-permission-id="${CSS.escape(permissionId)}"][data-permission-option-id="${CSS.escape(permissionOptionId)}"]`
    : "";
}

/** Return each rendered activity row with its offset from the top of the visible list. */
function activityRowOffsets(content) {
  const top = content.getBoundingClientRect().top;
  return [...content.querySelectorAll("[data-activity-sequence]")].map((row) => {
    const bounds = row.getBoundingClientRect();
    return { sequence: Number(row.dataset.activitySequence), top: bounds.top - top, bottom: bounds.bottom - top };
  });
}

/** Capture the activity list's position and focused control before it is rendered again. */
function captureJobActivityView() {
  const content = document.querySelector("#job-activity-content");
  if (!content) return null;
  const focused = document.activeElement;
  // The first row still visible at the top anchors the reader's place.
  const anchor = activityRowOffsets(content).find((row) => row.bottom > 0);
  return {
    scrollTop: content.scrollTop,
    anchor: anchor ? { sequence: anchor.sequence, offset: anchor.top } : null,
    // Follow new entries only while the reader is already at the latest one.
    follow: content.scrollHeight - content.clientHeight - content.scrollTop <= 24,
    focus: focused && content.contains(focused) ? activityFocusSelector(focused) : null,
  };
}

function restoreJobActivityView(view, { prepended = false } = {}) {
  const content = document.querySelector("#job-activity-content");
  if (!content) return;
  // Rows revealed above the reader do not count as reaching the latest entry.
  if (view.follow && !prepended) {
    scrollJobActivityToBottom();
  } else {
    content.scrollTop = view.scrollTop;
    // Keep the anchor row, or the nearest later row if it was merged away, at the same visible offset.
    const row = view.anchor && activityRowOffsets(content).find((item) => item.sequence >= view.anchor.sequence);
    if (row) content.scrollTop += row.top - view.anchor.offset;
  }
  if (view.focus != null) ((view.focus && content.querySelector(view.focus)) || content).focus({ preventScroll: true });
}

/** Render the open job's activity again without moving the reader or losing keyboard focus. */
function updateJobActivityContent(options) {
  const view = captureJobActivityView();
  if (!view) return;
  document.querySelector("#job-activity-content").innerHTML = renderJobActivityContent(
    state.selectedJobActivity, state.selectedJobDetail?.job, state.selectedJobActivityHistory,
  );
  restoreJobActivityView(view, options);
}

function metricMarkup(experiment) {
  // Metrics pending review fill a card only while it has no official metrics.
  const provisional = !metrics.hasMetricValues(experiment, state.definitions)
    && metrics.hasProvisionalMetrics(experiment, state.definitions);
  const markup = metrics.metricMarkup(experiment, state.definitions, { provisional });
  const label = provisional
    ? `<span class="metric-pending-label" data-metric-pending-label>${escapeHtml(provisionalMetricsLabel(experiment))}</span>`
    : "";
  return markup
    ? `<div class="mt-3 flex flex-wrap gap-3 border-t border-slate-100 pt-3 text-xs text-slate-500 dark:border-white/10 dark:text-slate-400">${label}${markup}</div>`
    : "";
}

/** Name unofficial metrics honestly: only a Judge-stage evaluation awaits review. */
function provisionalMetricsLabel(experiment) {
  if (experiment.status === "JUDGE") return "Pending review";
  return experiment.status === "FAIL" ? "Not approved" : "Not reviewed";
}

// Block reasons can hold long agent output; previews keep toasts and card names short.
const BLOCK_REASON_PREVIEW_CHARS = 200;

/** Return a one-line preview of a block reason, ending with an ellipsis when shortened. */
function previewReason(reason) {
  const text = String(reason ?? "").replace(/\s+/g, " ").trim();
  return text.length > BLOCK_REASON_PREVIEW_CHARS
    ? `${text.slice(0, BLOCK_REASON_PREVIEW_CHARS - 1).trimEnd()}…`
    : text;
}

/**
 * Describe a stage block, such as "Blocked in Judge: The evaluation was altered."
 *
 * With `preview`, a long reason is shortened; the drawer banner and tooltips keep the full text.
 */
function blockedSummary(experiment, { preview = false } = {}) {
  const block = experiment.block;
  const summary = `Blocked in ${statusLabel(block?.stage ?? experiment.status)}`;
  if (!block?.reason) return summary;
  return `${summary}: ${preview ? previewReason(block.reason) : block.reason}`;
}

/** Return the activity LED class, its accessible label, and an optional full-text tooltip. */
function experimentActivity(experiment) {
  if (experiment.is_blocked) {
    return {
      className: "activity-led--blocked",
      label: blockedSummary(experiment, { preview: true }),
      title: blockedSummary(experiment),
    };
  }
  if (experiment.is_awaiting_approval) return { className: "activity-led--approval", label: "User approval required" };
  // A judge run can also count as active work, so review is reported first.
  if (experiment.is_judging) return { className: "activity-led--judging", label: "Judge reviewing" };
  // A review queued behind other subagent work has not started yet.
  if (experiment.is_review_queued) return { className: "activity-led--judging", label: "Review queued" };
  if (experiment.is_running) return { className: "activity-led--active", label: "Active work" };
  return { className: "", label: "No active work" };
}

function renderExperimentCard(experiment, status) {
  const cardState = renderCardState(experiment);
  const activity = experimentActivity(experiment);
  // The LED is decorative only when the card text restates it; a pending approval outranks the review text.
  const restated = Boolean(cardState) && activity.className !== "activity-led--approval";
  const activityLed = activityLedMarkup(activity, { decorative: restated });
  return `
    <button
      type="button"
      data-experiment-id="${escapeHtml(experiment.id)}"
      draggable="${!state.movingExperimentId}"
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
      ${cardState}
      ${metricMarkup(experiment)}
      <span class="mt-3 block text-xs text-slate-400" title="${escapeHtml(formatDate(experiment.updated_at))}">
        Updated ${escapeHtml(relativeTime(experiment.updated_at))}
      </span>
    </button>`;
}

/** Render an activity LED; when visible text states the same thing, the LED is decorative. */
function activityLedMarkup(activity, { decorative = false } = {}) {
  const label = escapeHtml(activity.label);
  const name = decorative ? 'aria-hidden="true"' : `role="img" aria-label="${label}"`;
  return `<span class="activity-led ${activity.className}" ${name} title="${escapeHtml(activity.title ?? activity.label)}"></span>`;
}

/** Spell out a blocked stage, with a preview of its reason, or a running or queued judge review on a board card. */
function renderCardState(experiment) {
  if (experiment.is_blocked) {
    // The card's text is part of its button's accessible name, so it holds a preview; the tooltip has the full reason.
    const preview = escapeHtml(blockedSummary(experiment, { preview: true }));
    return `<span class="experiment-card__state experiment-card__state--blocked" data-card-blocked title="${escapeHtml(blockedSummary(experiment))}">${preview}</span>`;
  }
  if (experiment.is_judging) {
    return '<span class="experiment-card__state experiment-card__state--judging" data-card-judging>Judge reviewing…</span>';
  }
  if (experiment.is_review_queued) {
    return '<span class="experiment-card__state experiment-card__state--judging" data-card-review-queued>Review queued…</span>';
  }
  return "";
}

function renderKanban() {
  // Keep the source card in the DOM while a drag or keyboard move is active.
  if (boardControls?.isInteracting()) return;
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
    // Columns reached only through automatic progression, such as Judge, are not drop targets.
    const dropTarget = isDropStatus(status.status)
      ? `data-drop-status="${escapeHtml(status.status)}" data-drop-label="${escapeHtml(status.label)}"`
      : "";
    return `
      <section class="kanban-column ${collapsed ? "kanban-column--collapsed" : ""} min-h-[24rem] rounded-xl bg-slate-100/80 p-3 dark:bg-white/[0.035]" ${dropTarget} aria-labelledby="${escapeHtml(status.status)}-heading">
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
    : state.statuses.findIndex((item) => item.status === left.status)
      - state.statuses.findIndex((item) => item.status === right.status);
  return (direction === "asc" ? result : -result) || overallLeaderboardSort(left, right);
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
      <span class="mt-4 grid grid-cols-2 gap-3">${metrics.metricMarkup(experiment, state.definitions)}</span>
    </button>`).join("");

  const rows = ranked.map((experiment) => {
    const rank = ranks.get(experiment.id);
    const status = state.statuses.find((item) => item.status === experiment.status);
    return `
      <tr data-experiment-id="${escapeHtml(experiment.id)}" tabindex="0" class="cursor-pointer border-t border-slate-100 transition hover:bg-slate-50 dark:border-white/10 dark:hover:bg-white/5">
        <td class="px-5 py-4 text-right tabular-nums text-sm font-semibold text-slate-400">${rank === 1 ? '<span aria-label="Winner">🏆</span> ' : ""}${rank}</td>
        <td class="px-5 py-4"><span class="block text-sm font-medium">${escapeHtml(experiment.name)}</span><span class="mt-1 block font-mono text-[11px] text-slate-400">${escapeHtml(experiment.id)}</span></td>
        <td class="px-5 py-4">${status ? statusPill(status) : escapeHtml(experiment.status)}</td>
        ${state.definitions.map((definition) => `<td class="px-5 py-4 text-right tabular-nums text-sm font-medium">${escapeHtml(metrics.formatMetric(experiment.metrics[definition.key], definition))}</td>`).join("")}
      </tr>`;
  }).join("");

  leaderboardView.innerHTML = `
    <div class="grid gap-4 md:grid-cols-3">${topCards}</div>
    <div class="mt-6 overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-white/10 dark:bg-[#1e1e1e]">
      <div class="overflow-x-auto">
        <table class="w-full border-collapse">
          <thead class="bg-slate-50 text-left text-xs font-semibold uppercase tracking-wider text-slate-400 dark:bg-white/5">
            <tr>
              ${leaderboardSortHeader("Rank", "rank", "right")}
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
    const activityLed = activityLedMarkup(experimentActivity(experiment));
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
  lineageSummary.textContent = definition
    ? `${metricNodes.length} plotted${omitted ? ` · ${omitted} without ${definition.label}` : ""} · ${metrics.directionHint(definition)}`
    : "Unranked";
  if (!metricNodes.length) {
    lineageContent.innerHTML = emptyState(plot.emptyTitle, plot.emptyDescription);
    return;
  }

  const rankingRows = plot.ranked.map((node, index) => `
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

  points.filter((node) => node.data.is_running && !node.data.is_judging && !node.data.is_blocked)
    .append("circle")
    .attr("class", "running-halo")
    .attr("r", 15);
  points.filter((node) => node.data.is_judging && !node.data.is_blocked)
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
  points.append("title").text((node) => metrics.pointLabel(node, definition));

  const rankingElements = [...lineageContent.querySelectorAll("[data-metric-evolution-experiment-id]")];
  const highlightExperiment = (experimentId) => {
    points
      .classed("is-highlighted", (node) => node.data.id === experimentId)
      .classed("is-dimmed", (node) => experimentId != null && node.data.id !== experimentId);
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
  return actions.map(([kind, label]) => `
    <wa-button type="button" variant="neutral" size="small" data-artifact-kind="${kind}">
      View ${label.toLowerCase()}
    </wa-button>`).join("");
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

function jobRoleLabel(job) {
  // Persisted jobs retain their lifecycle role across backend changes.
  const role = job.launch_metadata?.experiment_job_role;
  if (role === "evaluator") return "Evaluation";
  return role === "judge" ? "Judge" : job.subagent;
}

function conversationAuthorLabel(author) {
  return { user: "User", developer: "Developer", evaluator: "Evaluation", judge: "Judge", arena: "Arena" }[author]
    ?? author.charAt(0).toUpperCase() + author.slice(1);
}

/** Label a message's author and, for a message sent to a running agent, its recipient, such as "User → Judge". */
function conversationMessageLabel(message) {
  const author = conversationAuthorLabel(message.author);
  const recipient = steeringRecipientLabel(message.recipient);
  return recipient ? `${author} → ${recipient}` : author;
}

/** Render final messages and active-worker placeholders in the same conversation. */
function renderConversationMessage(message, pending = false) {
  const label = conversationMessageLabel(message);
  // Arena authors automatic notices, such as send-backs and failures.
  const avatar = ["user", "developer", "evaluator", "judge", "arena"].includes(message.author) ? message.author : "agent";
  const messageKey = `${state.selectedExperimentId ?? ""}:${message.id ?? message.run_id ?? `pending:${message.author}`}`;
  const contentId = `message-content-${encodeURIComponent(messageKey)}`;
  const expanded = state.expandedConversationMessages?.has(messageKey) ?? false;
  const content = message.author === "evaluator" && !pending
    ? renderMarkdown(message.content) : escapeHtml(message.content);
  const tag = message.run_id ? "button" : "div";
  const runLabel = message.author === "arena"
    ? "View related run details" : `View ${conversationAuthorLabel(message.author)} run details`;
  const attributes = message.run_id
    ? `type="button" data-job-run-id="${escapeHtml(message.run_id)}" aria-label="${escapeHtml(runLabel)}"`
    : "";
  return `
    <li class="conversation-message${message.author === "user" ? " conversation-message--user" : ""}" data-author="${avatar}">
      <img class="conversation-message__avatar" src="${appUrl(`avatar-${avatar}.svg`)}" width="36" height="36" alt="">
      <div class="conversation-message__entry" data-conversation-message-id="${escapeHtml(messageKey)}">
        <${tag} ${attributes} class="conversation-message__bubble">
          <span class="flex flex-wrap items-center gap-2">
            <span class="conversation-message__author text-xs font-semibold">${escapeHtml(label)}</span>
            ${pending ? '<span class="conversation-message__spinner" aria-hidden="true"></span>' : ""}
            ${message.created_at ? `<time class="ml-auto text-[10px] text-slate-400" datetime="${escapeHtml(message.created_at)}">${escapeHtml(formatDate(message.created_at))}</time>` : ""}
          </span>
          <div id="${escapeHtml(contentId)}" class="conversation-message__content" data-expanded="${expanded}">${content}</div>
          ${message.run_id ? '<span class="mt-2 block text-[10px] text-slate-400">View run details ↗</span>' : ""}
        </${tag}>
        <button type="button" data-toggle-message aria-controls="${escapeHtml(contentId)}" aria-expanded="${expanded}" class="conversation-message__toggle" hidden>${expanded ? "Less" : "More"}</button>
      </div>
    </li>`;
}

/** Offer expansion only when a message exceeds its ten-line preview. */
function updateConversationMessageLimits() {
  for (const entry of detailContent.querySelectorAll("[data-conversation-message-id]")) {
    const content = entry.querySelector(".conversation-message__content");
    const limit = parseFloat(getComputedStyle(content).lineHeight) * 10;
    entry.querySelector("[data-toggle-message]").hidden = content.scrollHeight <= limit + 1;
  }
}

/** Expand a message independently of its linked run-detail action. */
function toggleConversationMessage(button) {
  const entry = button.closest("[data-conversation-message-id]");
  const expanded = button.getAttribute("aria-expanded") !== "true";
  state.expandedConversationMessages ??= new Set();
  if (expanded) state.expandedConversationMessages.add(entry.dataset.conversationMessageId);
  else state.expandedConversationMessages.delete(entry.dataset.conversationMessageId);
  entry.querySelector(".conversation-message__content").dataset.expanded = String(expanded);
  button.setAttribute("aria-expanded", String(expanded));
  button.textContent = expanded ? "Less" : "More";
}

/** Report whether a judge review is running or queued as the experiment's current run. */
function hasCurrentReview(experiment) {
  return Boolean(experiment?.is_judging || experiment?.is_review_queued);
}

/**
 * Return the experiment's live developer, evaluation, and judge runs, oldest first, with their roles.
 *
 * Without listed judge jobs, a running or queued review is represented by the experiment's current run.
 */
function activeExperimentRuns(activity) {
  const jobs = [...(activity.developer_jobs ?? []), ...(activity.evaluator_jobs ?? []), ...(activity.judge_jobs ?? [])];
  const runs = jobs.filter((job) => ["PENDING", "RUNNING", "WAITING"].includes(job.status))
    .sort((left, right) => new Date(left.created_at) - new Date(right.created_at))
    .map((job) => ({ job, role: job.launch_metadata?.experiment_job_role ?? job.subagent }));
  const experiment = activity.experiment ?? {};
  if (hasCurrentReview(experiment) && !experiment.is_blocked && !runs.some(({ role }) => role === "judge")) {
    const listed = runs.some(({ job }) => job.run_id === experiment.current_run_id);
    const status = experiment.is_judging ? "RUNNING" : "PENDING";
    runs.push({ job: { run_id: listed ? null : experiment.current_run_id ?? null, status }, role: "judge" });
  }
  return runs;
}

function renderConversation(activity) {
  const messages = [...(activity.messages ?? [])]
    .sort((left, right) => new Date(left.created_at) - new Date(right.created_at));
  const rendered = messages.map((message) => renderConversationMessage(message));
  for (const { job, role } of activeExperimentRuns(activity)) {
    let content = role === "judge" ? "Reviewing…" : "Working…";
    if (job.status === "WAITING") content = "Waiting for approval…";
    else if (job.status === "PENDING") content = "Queued…";
    rendered.push(renderConversationMessage({
      author: role,
      content,
      created_at: job.started_at ?? job.created_at,
      run_id: job.run_id,
    }, true));
  }
  return `
    <section class="mt-6" aria-labelledby="conversation-heading">
      <h2 id="conversation-heading" class="mb-4 text-sm font-semibold">Conversation</h2>
      ${rendered.length ? `<ol class="conversation-log space-y-4" data-conversation-log role="log" tabindex="0" aria-label="Experiment conversation" aria-live="polite" aria-relevant="additions text">${rendered.join("")}</ol>`
        : '<p class="rounded-lg border border-dashed border-slate-300 p-4 text-sm text-slate-500 dark:border-white/15 dark:text-slate-400">Add a message to start the conversation.</p>'}
    </section>`;
}

function renderConversationComposer(experiment, activity = { experiment }) {
  const draft = state.conversationDrafts?.[experiment.id]?.content ?? "";
  const submitting = state.submittingMessageFor === experiment.id;
  const canDispatch = !experiment.is_running && !hasCurrentReview(experiment);
  // A running developer or judge accepts live messages from its run details; a queued run has not started.
  const agentRun = canDispatch ? null : activeExperimentRuns(activity)
    .find(({ job, role }) => job.run_id && ["RUNNING", "WAITING"].includes(job.status) && steeringRecipientLabel(role));
  const runLink = agentRun
    ? ` <button type="button" data-job-run-id="${escapeHtml(agentRun.job.run_id)}" class="font-semibold text-nvidia-dark underline underline-offset-2 hover:text-nvidia dark:text-nvidia">Message the running ${escapeHtml(steeringRecipientLabel(agentRun.role))} now</button>`
    : "";
  return `
    <form class="conversation-composer" data-experiment-conversation="${escapeHtml(experiment.id)}"${submitting ? ' aria-busy="true"' : ""}>
      <label for="experiment-message" class="mb-2 block text-sm font-medium">Message</label>
      <textarea id="experiment-message" data-experiment-message rows="4" placeholder="Add instructions, feedback, or a question."${submitting ? " disabled" : ""}>${escapeHtml(draft)}</textarea>
      <div class="mt-3 flex flex-wrap justify-end gap-2">
        <button type="submit" data-save-message class="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-100 dark:border-white/20 dark:hover:bg-white/10"${submitting ? " disabled" : ""}>Save message</button>
        <button type="button" data-send-developer class="rounded-lg bg-nvidia px-3 py-2 text-sm font-semibold text-black hover:bg-nvidia/80"${submitting || !canDispatch ? " disabled" : ""}>Send to developer</button>
      </div>
      ${canDispatch ? "" : `<p class="mt-2 text-xs text-slate-500 dark:text-slate-400">New messages are saved for the next run.${runLink}</p>`}
      <p data-conversation-feedback class="mt-2 min-h-4 text-xs text-red-600 dark:text-red-400" role="status" aria-live="polite"></p>
    </form>`;
}

// Mirrors the per-generation limits that ExperimentService applies to automatic progression.
const PROGRESSION_LIMITS = { evaluationSendBacks: 3, reviewSendBacks: 3, judgeReruns: 1 };

/** Show the automatic send-backs used in this generation while they can apply, or once any was used. */
function renderSendBackCounts(experiment) {
  const counts = [
    ["Evaluation send-backs", experiment.evaluation_send_backs ?? 0, PROGRESSION_LIMITS.evaluationSendBacks,
      "Failed or invalid evaluations returned to the developer in this generation."],
    ["Review send-backs", experiment.review_send_backs ?? 0, PROGRESSION_LIMITS.reviewSendBacks,
      "Judge reviews that returned the experiment to the developer in this generation."],
  ];
  if (experiment.judge_reruns) {
    counts.push(["Judge reruns", experiment.judge_reruns, PROGRESSION_LIMITS.judgeReruns,
      "Reviews restarted because the previous judge run ended without a lifecycle action."]);
  }
  const progressing = ["DEVELOP", "EVALUATE", "JUDGE"].includes(experiment.status);
  if (!progressing && counts.every(([, count]) => !count)) return "";
  return `
    <ul class="mt-3 flex flex-wrap gap-2" aria-label="Automatic send-backs" data-send-back-counts>${counts.map(([label, count, limit, description]) => `
      <li class="status-pill ${count >= limit ? TONE_CLASSES.warning : TONE_CLASSES.neutral}" title="${escapeHtml(description)}">${escapeHtml(label)} ${escapeHtml(count)}/${escapeHtml(limit)}</li>`).join("")}
    </ul>`;
}

const RETRY_ACTIONS = {
  developer: {
    label: "Retry development",
    message: "Arena will clear the block and resume the developer with the experiment conversation.",
  },
  evaluator: {
    label: "Retry evaluation",
    message: "Arena will clear the block and run the configured evaluation on the current policy bundle again.",
  },
  judge: {
    label: "Retry review",
    message: "Arena will clear the block and start a new judge review with a fresh action allowance.",
  },
};

/** Identify one block so a retry error is not shown for a later block. */
function retryBlockKey(experiment) {
  return `${experiment.id}:${experiment.block?.stage ?? ""}:${experiment.block?.created_at ?? ""}`;
}

/** Explain why automatic progression stopped and offer the retry that the blocked stage needs. */
function renderExperimentBlock(experiment) {
  const block = experiment.block ?? (experiment.is_blocked ? { stage: experiment.status, reason: "" } : null);
  if (!block) return "";
  const retry = RETRY_ACTIONS[block.retry_role];
  const retrying = state.retryingExperimentId === experiment.id;
  const feedback = state.retryFeedback?.key === retryBlockKey(experiment) ? state.retryFeedback.message : "";
  const reason = block.reason
    ? ` <span class="whitespace-pre-wrap break-words">${escapeHtml(block.reason)}</span>`
    : "";
  return `
    <section class="mt-5 rounded-xl border border-red-200 bg-red-50 p-4 dark:border-red-500/25 dark:bg-red-500/10" data-experiment-block aria-labelledby="experiment-block-title">
      <div class="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div class="flex min-w-0 items-start gap-3">
          <span class="mt-1 h-3 w-3 shrink-0 rounded-full bg-red-500 shadow-[0_0_7px_rgb(239_68_68/0.55)]" aria-hidden="true"></span>
          <div class="min-w-0">
            <p class="text-sm text-red-800 dark:text-red-200"><strong id="experiment-block-title" class="font-semibold">Blocked in ${escapeHtml(statusLabel(block.stage))}${reason ? ":" : ""}</strong>${reason}</p>
            <p class="mt-1 text-xs text-red-700 dark:text-red-300/80">Automatic progression is paused until this stage is retried or another action replaces it.</p>
            ${block.created_at ? `<p class="mt-1 text-xs text-red-700/80 dark:text-red-300/70">Blocked <time datetime="${escapeHtml(block.created_at)}">${escapeHtml(formatDate(block.created_at))}</time></p>` : ""}
          </div>
        </div>
        ${retry ? `
          <div class="shrink-0 sm:text-right">
            <button type="button" data-retry-experiment-id="${escapeHtml(experiment.id)}" class="rounded-lg bg-red-600 px-3 py-1.5 text-sm font-semibold text-white hover:bg-red-700 disabled:cursor-wait disabled:opacity-60"${retrying ? ' disabled aria-busy="true"' : ""}>${retrying ? "Retrying…" : escapeHtml(retry.label)}</button>
            <p class="mt-1 min-h-4 text-xs text-red-700 dark:text-red-300" data-retry-feedback role="status" aria-live="polite">${escapeHtml(feedback)}</p>
          </div>` : ""}
      </div>
    </section>`;
}

/** Show official metrics, then metrics from the latest valid evaluation that are not official. */
function renderExperimentMetrics(experiment) {
  if (!state.definitions.length) return "";
  const official = `
    <section class="mt-6" aria-labelledby="official-metrics-heading">
      <h2 id="official-metrics-heading" class="mb-3 text-sm font-semibold">Official metrics</h2>
      <div class="grid grid-cols-2 gap-3">${metrics.metricMarkup(experiment, state.definitions)}</div>
    </section>`;
  if (!metrics.hasProvisionalMetrics(experiment, state.definitions)) return official;
  const label = provisionalMetricsLabel(experiment);
  const note = {
    JUDGE: "From the latest valid evaluation. They become official only if the experiment finishes successfully; until then the leaderboard and metric evolution do not use them.",
    FAIL: "From the latest valid evaluation. The experiment ended without approving them, so the leaderboard and metric evolution do not use them.",
  }[experiment.status]
    ?? "From the latest valid evaluation. Their review stopped, so they cannot become official; the next development run replaces them. The leaderboard and metric evolution do not use them.";
  return `${official}
    <section class="mt-6" data-provisional-metrics aria-labelledby="provisional-metrics-heading">
      <h2 id="provisional-metrics-heading" class="text-sm font-semibold">${escapeHtml(label)}</h2>
      <p class="mb-3 mt-1 text-xs text-slate-500 dark:text-slate-400">${note}</p>
      <div class="grid grid-cols-2 gap-3">${metrics.metricMarkup(experiment, state.definitions, { provisional: true })}</div>
    </section>`;
}

/** Show whether the experiment is blocked or has a judge review running or queued, or other work running. */
function experimentStateIndicator(experiment) {
  if (experiment.is_blocked) {
    return '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-red-600 dark:text-red-400"><span class="h-2 w-2 rounded-full bg-red-500"></span>Blocked</span>';
  }
  // A judge run can also count as active work, so review is reported first.
  if (experiment.is_judging) {
    return '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-blue-600 dark:text-blue-400"><span class="h-2 w-2 rounded-full bg-blue-500"></span>Judge reviewing</span>';
  }
  if (experiment.is_review_queued) {
    return '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-blue-600 dark:text-blue-400" data-review-queued><span class="h-2 w-2 rounded-full bg-blue-500"></span>Review queued</span>';
  }
  if (experiment.is_running) {
    return '<span class="inline-flex items-center gap-1.5 text-xs font-medium text-nvidia-dark dark:text-nvidia"><span class="h-2 w-2 animate-pulse rounded-full bg-nvidia"></span>Running</span>';
  }
  return "";
}

/**
 * Record a fetched activity page's sequence numbers and report whether new gaps were found.
 *
 * A page holds every retained entry from its first sequence to its last, or up
 * to `before` for an earlier page, so other numbers in that range were not retained.
 */
function recordActivityRetention(activityHistory, page, before = null) {
  let changed = false;
  for (const item of page) {
    activityHistory.seen.add(item.sequence);
    changed = activityHistory.missing.delete(item.sequence) || changed;
  }
  if (!page.length) return changed;
  const sequences = page.map((item) => item.sequence);
  const end = before ?? Math.max(...sequences);
  for (let sequence = Math.min(...sequences) + 1; sequence < end; sequence++) {
    if (activityHistory.seen.has(sequence) || activityHistory.missing.has(sequence)) continue;
    activityHistory.missing.add(sequence);
    changed = true;
  }
  return changed;
}

/** Return the highest sequence received for the open job, or 0 before any activity was received. */
function highestSeenSequence(activityHistory) {
  let highest = 0;
  for (const sequence of activityHistory.seen) highest = Math.max(highest, sequence);
  return highest;
}

/**
 * Fetch activity between the highest sequence received before an update and the
 * lowest sequence that update delivered, such as batches missed while disconnected.
 *
 * Returns whether the open job's activity changed.
 */
async function fillJobActivityGap(activityHistory, highest, lowest) {
  let before = lowest;
  let changed = false;
  while (before > highest + 1) {
    const limit = Math.min(before - highest - 1, ACTIVITY_PAGE_SIZE);
    const response = await fetchJson(appUrl(
      `api/subagent-jobs/${encodeURIComponent(state.selectedJobId)}/activity?before=${before}&limit=${limit}`,
    ));
    if (state.selectedJobActivityHistory !== activityHistory) return false;
    const page = response.filter((item) => item.sequence > highest && item.sequence < before);
    recordActivityRetention(activityHistory, page, before);
    const pageStart = page.length ? Math.min(...page.map((item) => item.sequence)) : before;
    if (page.length < limit) {
      // A short page holds every retained entry in the range, so the rest of it was not retained.
      for (let sequence = highest + 1; sequence < pageStart; sequence++) {
        if (!activityHistory.seen.has(sequence)) activityHistory.missing.add(sequence);
      }
    }
    if (page.length) state.selectedJobActivity = mergeJobActivity(state.selectedJobActivity, page);
    changed = true;
    if (page.length < limit) break;
    before = pageStart;
  }
  if (changed && state.selectedJobDetail) {
    state.selectedJobDetail = { ...state.selectedJobDetail, activity: state.selectedJobActivity };
  }
  return changed;
}

function newJobActivityHistory() {
  return {
    seen: new Set(),
    missing: new Set(),
    // Sequence of the earliest rendered row once the reader reveals earlier rows; null renders the newest rows.
    renderFrom: null,
    pendingPermissions: [],
    loadingEarlier: false,
    earlierNotRetained: false,
    earlierError: "",
  };
}

// Live messages reach ACP agent runs only; the process evaluator has no session to steer.
const STEERING_RECIPIENTS = { developer: "Developer", judge: "Judge" };

const STEERING_OUTCOME_LABELS = {
  pending: "Sending…",
  // The agent reports only that it accepted the message, not that it read or followed it.
  injected: "Accepted by the running agent",
  promptRequired: "Not delivered to this run",
  unconfirmed: "Delivery unconfirmed",
  startedNewTurn: "The agent started a turn Arena did not request",
};

const JUDGE_ACTION_LABELS = {
  finish_experiment: "Finished the experiment",
  cancel_experiment: "Cancelled the experiment",
  dispatch_experiment: "Sent the experiment back to the developer",
  block_experiment: "Blocked the experiment",
};

/** End text with exactly one sentence mark so reasons can be followed by more guidance. */
function asSentence(text) {
  return /[.!?]$/.test(text) ? text : `${text}.`;
}

/** Return the recipient label for a developer or judge role, or null for roles that cannot be steered. */
function steeringRecipientLabel(role) {
  return Object.hasOwn(STEERING_RECIPIENTS, role ?? "") ? STEERING_RECIPIENTS[role] : null;
}

function jobStageLabel(job) {
  const role = job.launch_metadata?.experiment_job_role;
  if (role === "evaluator") return "Evaluation";
  return role === "judge" ? "Review" : "Development";
}

const JUDGE_SEND_BACK_FAILED_LABEL = "Requested another development round; the send-back limit failed the experiment";
const JUDGE_SEND_BACK_REQUESTED_LABEL = "Requested another development round";

/**
 * Label a judge send-back by what it did: past the send-back limit, Arena fails the experiment instead.
 *
 * A saved `outcome` decides. Without it, a failed experiment whose send-backs are used and whose loaded runs
 * show no development after the action was failed by the limit; when the runs are not loaded, only the request
 * is certain.
 */
function judgeSendBackLabel(experiment, action) {
  if (action.outcome === "failed") return JUDGE_SEND_BACK_FAILED_LABEL;
  if (action.outcome || experiment.status !== "FAIL") return JUDGE_ACTION_LABELS.dispatch_experiment;
  if ((experiment.review_send_backs ?? 0) < PROGRESSION_LIMITS.reviewSendBacks) return JUDGE_ACTION_LABELS.dispatch_experiment;
  const activity = state.selectedActivity?.experiment?.id === experiment.id ? state.selectedActivity : null;
  if (!activity) return JUDGE_SEND_BACK_REQUESTED_LABEL;
  const appliedAt = Date.parse(action.applied_at);
  const developedAfter = (activity.developer_jobs ?? []).some((job) => Date.parse(job.created_at) >= appliedAt);
  return developedAfter ? JUDGE_ACTION_LABELS.dispatch_experiment : JUDGE_SEND_BACK_FAILED_LABEL;
}

/** Show a judge run's lifecycle action while it is the experiment's latest recorded action. */
function renderJudgeAction(job) {
  if (job.launch_metadata?.experiment_job_role !== "judge") return "";
  const experiment = state.experiments?.find((item) => item.id === job.launch_metadata?.experiment_id);
  const action = experiment?.judge_action;
  if (!action || action.run_id !== job.run_id) return "";
  let label = Object.hasOwn(JUDGE_ACTION_LABELS, action.tool) ? JUDGE_ACTION_LABELS[action.tool] : action.tool;
  if (action.tool === "dispatch_experiment") label = judgeSendBackLabel(experiment, action);
  const time = action.applied_at ? ` · ${escapeHtml(formatDate(action.applied_at))}` : "";
  return `<div><dt class="text-xs text-slate-400">Lifecycle action</dt><dd class="mt-1">${escapeHtml(label)}${time}</dd></div>`;
}

/** Label a delivery outcome without claiming that the agent read or followed the message. */
function steeringOutcomeLabel(delivery) {
  if (delivery.outcome === "failed") return delivery.reason ? `Not delivered: ${delivery.reason}` : "Not delivered";
  return Object.hasOwn(STEERING_OUTCOME_LABELS, delivery.outcome ?? "")
    ? STEERING_OUTCOME_LABELS[delivery.outcome]
    : "Delivery unconfirmed";
}

function steeringOutcomeTone(outcome) {
  if (outcome === "pending") return ACTIVITY_TONE_CLASSES.running;
  if (outcome === "injected") return TONE_CLASSES.success;
  if (outcome === "failed" || outcome === "startedNewTurn") return TONE_CLASSES.danger;
  return TONE_CLASSES.warning;
}

/** Merge delivery records by message ID, keeping each one's newest state, in the order they were sent. */
function mergeSteeringDeliveries(existing, updates) {
  const time = (value) => {
    const parsed = Date.parse(value);
    return Number.isNaN(parsed) ? -Infinity : parsed;
  };
  const merged = new Map(existing.map((delivery) => [delivery.message_id, delivery]));
  for (const update of updates) {
    const current = merged.get(update.message_id);
    // A redelivered or older state never replaces a newer one; a settled state replaces a pending one.
    const newer = !current || time(update.updated_at) > time(current.updated_at)
      || (time(update.updated_at) === time(current.updated_at) && current.outcome === "pending");
    if (newer) merged.set(update.message_id, update);
  }
  return [...merged.values()].sort((left, right) => time(left.created_at) - time(right.created_at));
}

function renderSteeringDelivery(delivery) {
  // A failed delivery's reason is part of its label; other outcomes show theirs as detail.
  const detail = delivery.outcome !== "failed" && delivery.reason
    ? `<p class="mt-1 text-xs text-slate-500 dark:text-slate-400">${escapeHtml(delivery.reason)}</p>`
    : "";
  return `
    <li class="rounded-lg border border-slate-200 p-3 dark:border-white/10" data-steering-message-id="${escapeHtml(delivery.message_id)}" data-steering-outcome="${escapeHtml(delivery.outcome)}">
      <p class="whitespace-pre-wrap break-words text-sm text-slate-700 dark:text-slate-200">${escapeHtml(delivery.content)}</p>
      <div class="mt-2 flex flex-wrap items-center gap-2">
        <span class="inline-flex max-w-full rounded-md px-2 py-0.5 text-[11px] font-semibold break-words ${steeringOutcomeTone(delivery.outcome)}" data-steering-outcome-label>${escapeHtml(steeringOutcomeLabel(delivery))}</span>
        ${delivery.created_at ? `<time class="text-[10px] text-slate-400" datetime="${escapeHtml(delivery.created_at)}">${escapeHtml(formatDate(delivery.created_at))}</time>` : ""}
      </div>
      ${detail}
    </li>`;
}

/** Render a live run's composer, or an explicit Stop and send when the run cannot be steered. */
function renderSteeringComposer(job, recipient, steeringStatus) {
  const runId = job.run_id;
  const supported = steeringStatus?.supported === true;
  const submitting = state.submittingSteeringFor === runId;
  const draft = state.steeringDrafts?.[runId]?.content ?? "";
  const feedback = submitting ? "Sending…" : state.steeringFeedback?.[runId] ?? "";
  const disabled = submitting ? " disabled" : "";
  const reason = steeringStatus?.reason?.trim();
  const unavailable = reason ? `: ${escapeHtml(asSentence(reason))}` : ".";
  const help = supported
    ? '<p id="job-steering-help" class="mt-2 text-xs text-slate-500 dark:text-slate-400">Arena sends this to the current turn without stopping it. The agent decides when to act on it.</p>'
    : `<p id="job-steering-help" data-steering-unavailable class="mt-2 text-xs text-amber-700 dark:text-amber-300">Live messages are unavailable for this run${unavailable} Stop and send stops the current turn and sends your message in a new one.</p>`;
  const action = supported
    ? `<button type="submit" data-steer-run class="rounded-lg bg-nvidia px-3 py-2 text-sm font-semibold text-black hover:bg-nvidia/80"${disabled}>Send to ${escapeHtml(recipient)}</button>`
    : `<button type="button" data-stop-and-send class="rounded-lg border border-red-300 px-3 py-2 text-sm font-semibold text-red-700 hover:bg-red-50 dark:border-red-500/40 dark:text-red-300 dark:hover:bg-red-500/10"${disabled}>Stop and send</button>`;
  return `
    <form class="conversation-composer" data-steering-form data-steering-run-id="${escapeHtml(runId)}" data-steering-mode="${supported ? "steer" : "stop-and-send"}"${submitting ? ' aria-busy="true"' : ""}>
      <label for="job-steering-message" class="mb-2 block text-sm font-medium">Message the running ${escapeHtml(recipient)}</label>
      <textarea id="job-steering-message" data-steering-message rows="3" placeholder="Add guidance for the agent." aria-describedby="job-steering-help"${disabled}>${escapeHtml(draft)}</textarea>
      ${help}
      <div class="mt-3 flex flex-wrap justify-end gap-2">${action}</div>
      <p data-steering-feedback class="mt-2 min-h-4 text-xs text-red-600 dark:text-red-400" role="status" aria-live="polite">${escapeHtml(feedback)}</p>
    </form>`;
}

/**
 * Keep a message that was still being written when its run ended, and offer to add it to the experiment
 * conversation, which the next run receives.
 */
function renderUnsentSteeringDraft(job) {
  const runId = job.run_id;
  const content = state.steeringDrafts?.[runId]?.content ?? "";
  if (!content.trim() || !job.launch_metadata?.experiment_id) return "";
  const submitting = state.submittingSteeringFor === runId;
  const disabled = submitting ? " disabled" : "";
  const feedback = submitting ? "Adding…" : state.steeringFeedback?.[runId] ?? "";
  return `
    <section class="conversation-composer" data-steering-unsent="${escapeHtml(runId)}" aria-labelledby="job-steering-unsent-heading"${submitting ? ' aria-busy="true"' : ""}>
      <h4 id="job-steering-unsent-heading" class="text-sm font-medium">Unsent message</h4>
      <p class="mt-1 text-xs text-slate-500 dark:text-slate-400">This run ended before your message was sent. Add it to the experiment conversation so the next run receives it.</p>
      <p class="mt-2 whitespace-pre-wrap break-words rounded-lg border border-slate-200 p-3 text-sm text-slate-700 dark:border-white/10 dark:text-slate-200" data-steering-unsent-content>${escapeHtml(content)}</p>
      <div class="mt-3 flex flex-wrap justify-end gap-2">
        <button type="button" data-discard-unsent-steering class="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-100 dark:border-white/20 dark:hover:bg-white/10"${disabled}>Discard</button>
        <button type="button" data-add-unsent-steering class="rounded-lg bg-nvidia px-3 py-2 text-sm font-semibold text-black hover:bg-nvidia/80"${disabled}>Add to experiment conversation</button>
      </div>
      <p data-steering-feedback class="mt-2 min-h-4 text-xs text-red-600 dark:text-red-400" role="status" aria-live="polite">${escapeHtml(feedback)}</p>
    </section>`;
}

/** Render the messages sent to a run and, while a developer or judge run is live, a composer for more. */
function renderJobSteeringContent(detail) {
  const job = detail?.job;
  if (!job) return "";
  const recipient = steeringRecipientLabel(job.launch_metadata?.experiment_job_role);
  const composer = Boolean(recipient) && LIVE_JOB_STATUSES.includes(job.status);
  const unsent = recipient && !composer ? renderUnsentSteeringDraft(job) : "";
  const deliveries = job.steering ?? [];
  if (!composer && !unsent && !deliveries.length) return "";
  const list = deliveries.length
    ? `<ol id="job-steering-deliveries" class="mt-3 space-y-3" aria-label="Messages sent to this run" aria-live="polite">${deliveries.map(renderSteeringDelivery).join("")}</ol>`
    : "";
  return `
    <h3 id="job-steering-heading" class="text-sm font-semibold">Live messages</h3>
    ${list}
    ${composer ? renderSteeringComposer(job, recipient, detail.steering_status) : unsent}`;
}

/** Return a selector for a focused steering control so a new rendering can focus its replacement. */
function steeringFocusSelector(element) {
  return ["[data-steer-run]", "[data-stop-and-send]"].find((selector) => element.matches?.(selector))
    ?? "[data-steering-message]";
}

/** Capture the steering composer's focus, selection, and scroll position before it is rendered again. */
function captureSteeringView() {
  const form = jobContent.querySelector?.("[data-steering-form]");
  const field = form?.querySelector("[data-steering-message]");
  if (!field) return null;
  const focused = globalThis.document?.activeElement;
  return {
    runId: form.dataset.steeringRunId,
    focus: focused && form.contains(focused) ? steeringFocusSelector(focused) : null,
    selectionStart: field.selectionStart,
    selectionEnd: field.selectionEnd,
    scrollTop: field.scrollTop,
  };
}

/** Restore the composer's view; with `focusComposer`, focus the message field even if focus was lost. */
function restoreSteeringView(view, { focusComposer = false } = {}) {
  const form = jobContent.querySelector?.("[data-steering-form]");
  const field = form?.querySelector("[data-steering-message]");
  if (!field) {
    // When the run ends while its composer has focus, focus moves to the kept message's action.
    if (view?.focus) jobContent.querySelector?.("[data-steering-unsent] [data-add-unsent-steering]")?.focus({ preventScroll: true });
    return;
  }
  const sameRun = view?.runId === form.dataset.steeringRunId;
  if (sameRun) field.scrollTop = view.scrollTop;
  let selector = null;
  if (sameRun && view.focus) selector = view.focus;
  else if (focusComposer) selector = "[data-steering-message]";
  if (!selector) return;
  const target = form.querySelector(selector) ?? field;
  if (target.disabled) return;
  target.focus({ preventScroll: true });
  if (target === field && sameRun && view.selectionStart != null) {
    field.setSelectionRange(view.selectionStart, view.selectionEnd);
  }
}

/** Render the open run's live messages again without losing the composer's draft, focus, or selection. */
function updateJobSteering(options) {
  const section = jobContent.querySelector?.("#job-steering");
  if (!section || !state.selectedJobDetail) return;
  const view = captureSteeringView();
  const content = renderJobSteeringContent(state.selectedJobDetail);
  section.hidden = !content;
  section.innerHTML = content;
  restoreSteeringView(view, options);
}

/** Show updated delivery states and leave the composer, and any text being typed, untouched. */
function updateJobSteeringDeliveries() {
  const list = jobContent.querySelector?.("#job-steering-deliveries");
  const deliveries = state.selectedJobDetail?.job?.steering ?? [];
  if (list && deliveries.length) list.innerHTML = deliveries.map(renderSteeringDelivery).join("");
  else updateJobSteering();
}

/** Save a delivery's newest state on the open run, and return whether the open run changed. */
function recordSteeringDelivery(runId, delivery) {
  const detail = state.selectedJobDetail;
  if (!delivery?.message_id || !detail?.job || detail.job.run_id !== runId) return false;
  const steering = mergeSteeringDeliveries(detail.job.steering ?? [], [delivery]);
  state.selectedJobDetail = { ...detail, job: { ...detail.job, steering } };
  return true;
}

async function showJobDetail(runId, { preserveScroll = false } = {}) {
  const refreshInPlace = preserveScroll && jobDialog.open && state.selectedJobId === runId;
  state.selectedJobId = runId;
  if (!refreshInPlace) {
    // Each opening starts its own activity history; responses for an earlier opening are ignored.
    state.selectedJobDetail = null;
    state.selectedJobActivity = [];
    state.selectedJobActivityHistory = newJobActivityHistory();
  }
  const activityHistory = state.selectedJobActivityHistory;
  await customElements.whenDefined("wa-dialog");
  if (!refreshInPlace) {
    jobDialog.label = "Subagent job details";
    jobContent.innerHTML = '<div class="grid min-h-72 place-items-center text-sm text-slate-400">Loading job…</div>';
    jobDialog.open = true;
  }
  try {
    const detail = await fetchJson(appUrl(`api/subagent-jobs/${encodeURIComponent(runId)}`));
    if (state.selectedJobActivityHistory !== activityHistory) return;
    const previousDetail = state.selectedJobDetail;
    const latestPage = detail.activity ?? [];
    const highest = highestSeenSequence(activityHistory);
    const retentionChanged = recordActivityRetention(activityHistory, latestPage);
    // Entries between those already received and this page were missed, for example while disconnected.
    const pageStart = latestPage.length ? Math.min(...latestPage.map((item) => item.sequence)) : 0;
    const missedBefore = highest && pageStart > highest + 1 ? pageStart : null;
    // Live delivery states can be newer than a response computed before they arrived.
    const previousSteering = refreshInPlace && previousDetail?.job?.run_id === runId
      ? previousDetail.job.steering ?? [] : [];
    // Merge the latest page so loaded earlier pages and live updates survive refreshes.
    const normalizedDetail = {
      ...detail,
      job: detail.job && {
        ...detail.job, steering: mergeSteeringDeliveries(previousSteering, detail.job.steering ?? []),
      },
      activity: mergeJobActivity(state.selectedJobActivity, latestPage),
    };
    if (refreshInPlace && !retentionChanged && JSON.stringify(normalizedDetail) === JSON.stringify(previousDetail)) return;
    const scrollTop = refreshInPlace ? jobContent.scrollTop : 0;
    const activityView = refreshInPlace ? captureJobActivityView() : null;
    const steeringView = refreshInPlace ? captureSteeringView() : null;
    const { job, activity } = normalizedDetail;
    state.selectedJobDetail = normalizedDetail;
    state.selectedJobActivity = activity;
    activityHistory.pendingPermissions = detail.pending_permissions ?? [];
    const steering = renderJobSteeringContent(normalizedDetail);
    jobDialog.label = `${jobRoleLabel(job)} job`;
    jobContent.innerHTML = `
      <article class="space-y-7 pb-2">
        <header>
          <div class="flex flex-wrap items-center gap-2">
            <span class="status-pill ${jobStatusTone(job.status)}">${escapeHtml(job.status)}</span>
          </div>
          <p class="mt-3 break-all font-mono text-xs text-slate-400">${escapeHtml(job.run_id)}</p>
        </header>
        <dl class="grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-3">
          <div><dt class="text-xs text-slate-400">Stage</dt><dd class="mt-1">${jobStageLabel(job)}</dd></div>
          <div><dt class="text-xs text-slate-400">Backend</dt><dd class="mt-1">${escapeHtml(job.subagent)}</dd></div>
          <div><dt class="text-xs text-slate-400">Thread</dt><dd class="mt-1 break-all font-mono text-xs">${escapeHtml(job.thread_id ?? "None")}</dd></div>
          <div><dt class="text-xs text-slate-400">Remote job</dt><dd class="mt-1 break-all font-mono text-xs">${escapeHtml(job.remote_job_id ?? "None")}</dd></div>
          <div><dt class="text-xs text-slate-400">Created</dt><dd class="mt-1">${escapeHtml(formatDate(job.created_at))}</dd></div>
          <div><dt class="text-xs text-slate-400">Started</dt><dd class="mt-1">${job.started_at ? escapeHtml(formatDate(job.started_at)) : "—"}</dd></div>
          <div><dt class="text-xs text-slate-400">Finished</dt><dd class="mt-1">${job.finished_at ? escapeHtml(formatDate(job.finished_at)) : "—"}</dd></div>
          ${renderJudgeAction(job)}
        </dl>
        ${renderJobActivity(state.selectedJobActivity, job, activityHistory)}
        <section id="job-steering" aria-labelledby="job-steering-heading"${steering ? "" : " hidden"}>${steering}</section>
        <section>
          <h3 class="text-sm font-semibold">Input</h3>
          ${job.prompt ? `<p class="mt-3 text-xs font-medium uppercase tracking-wide text-slate-400">${job.subagent === "evaluator" ? "Execution request" : "Prompt"}</p>${detailBlock(job.prompt)}` : ""}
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
      </article>`;
    if (refreshInPlace) jobContent.scrollTop = scrollTop;
    if (activityView) restoreJobActivityView(activityView);
    else scrollJobActivityToBottom();
    if (steeringView) restoreSteeringView(steeringView);
    if (missedBefore && await fillJobActivityGap(activityHistory, highest, missedBefore)) updateJobActivityContent();
  } catch (requestError) {
    if (state.selectedJobActivityHistory !== activityHistory) return;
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
  const previousLog = refreshInPlace ? detailContent.querySelector("[data-conversation-log]") : null;
  const logScrollTop = previousLog?.scrollTop ?? 0;
  const followReplies = !previousLog || previousLog.scrollHeight - previousLog.clientHeight - logScrollTop <= 24;
  const composer = refreshInPlace ? detailContent.querySelector?.("[data-experiment-message]") : null;
  const composerHadFocus = composer != null && composer === globalThis.document?.activeElement;
  const selectionStart = composer?.selectionStart;
  const selectionEnd = composer?.selectionEnd;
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
    const canDelete = !experiment.is_running && !hasCurrentReview(experiment);
    detailDrawer.label = experiment.name;
    detailContent.innerHTML = `
      <article class="pb-8">
        <div class="flex flex-wrap items-start justify-between gap-3">
          <div class="flex flex-wrap items-center gap-2">${status ? statusPill(status) : ""}${experimentStateIndicator(experiment)}</div>
          <div class="text-right">
            <div class="flex flex-wrap justify-end gap-2">
              ${renderArtifactActions(activity)}
              ${canDelete ? `<wa-button type="button" variant="danger" appearance="outlined" size="small" data-delete-experiment-id="${escapeHtml(experiment.id)}">Delete experiment</wa-button>` : ""}
            </div>
            ${canDelete ? '<p class="mt-1 min-h-4 text-xs text-red-600 dark:text-red-400" data-experiment-action-feedback role="status" aria-live="polite"></p>' : ""}
          </div>
        </div>
        <p class="mt-3 font-mono text-xs text-slate-400">${escapeHtml(experiment.id)}</p>
        ${renderSendBackCounts(experiment)}
        ${renderExperimentBlock(experiment)}
        ${renderConversation(activity)}
        ${renderConversationComposer(experiment, activity)}
        ${renderExperimentMetrics(experiment)}
      </article>`;
    updateConversationMessageLimits();
    const conversationLog = detailContent.querySelector("[data-conversation-log]");
    if (conversationLog) conversationLog.scrollTop = followReplies ? conversationLog.scrollHeight : logScrollTop;
    if (scrollContainer) scrollContainer.scrollTop = scrollTop;
    if (composerHadFocus) {
      const refreshedComposer = detailContent.querySelector("[data-experiment-message]");
      refreshedComposer?.focus({ preventScroll: true });
      refreshedComposer?.setSelectionRange(selectionStart, selectionEnd);
    }
  } catch (requestError) {
    if (refreshInPlace) throw requestError;
    detailContent.innerHTML = `<p class="rounded-lg bg-red-50 p-4 text-sm text-red-700 dark:bg-red-500/10 dark:text-red-300">${escapeHtml(requestError.message)}</p>`;
  }
}

/** Save a user entry, optionally using the updated conversation for development. */
async function sendConversationMessage(form, dispatchDeveloper = false) {
  const experimentId = form.dataset.experimentConversation;
  if (state.submittingMessageFor) return;
  const field = form.querySelector("[data-experiment-message]");
  const feedback = form.querySelector("[data-conversation-feedback]");
  const content = field.value;
  const hasMessage = Boolean(content.trim());
  if (!hasMessage && !dispatchDeveloper) {
    feedback.textContent = "Enter a message to save.";
    field.focus();
    return;
  }
  state.conversationDrafts ??= {};
  let draft = state.conversationDrafts[experimentId];
  if (!draft || draft.content !== field.value) {
    draft = { content: field.value };
    state.conversationDrafts[experimentId] = draft;
  }
  draft.messageId ??= globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const payload = dispatchDeveloper ? { subagent: "developer" } : { content };
  if (hasMessage) {
    if (dispatchDeveloper) payload.message = content;
    payload.message_id = draft.messageId;
  }
  state.submittingMessageFor = experimentId;
  form.setAttribute("aria-busy", "true");
  for (const control of form.elements) control.disabled = true;
  feedback.textContent = dispatchDeveloper ? "Dispatching…" : "Saving…";
  let failureMessage = "";
  try {
    const action = dispatchDeveloper ? "dispatch" : "messages";
    await fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}/${action}`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    delete state.conversationDrafts[experimentId];
    await refresh();
  } catch (requestError) {
    failureMessage = requestError.message;
  } finally {
    state.submittingMessageFor = null;
    const currentForm = state.selectedExperimentId === experimentId
      ? detailContent.querySelector("[data-experiment-conversation]") : null;
    if (currentForm) {
      currentForm.removeAttribute("aria-busy");
      for (const control of currentForm.elements) control.disabled = false;
      currentForm.querySelector("[data-conversation-feedback]").textContent = failureMessage;
      const experiment = state.selectedActivity?.experiment;
      const sendButton = currentForm.querySelector("[data-send-developer]");
      if (sendButton) sendButton.disabled = Boolean(experiment?.is_running || hasCurrentReview(experiment));
    }
  }
}

detailContent.addEventListener("input", (event) => {
  const field = event.target.closest("[data-experiment-message]");
  if (!field) return;
  const form = field.closest("[data-experiment-conversation]");
  state.conversationDrafts[form.dataset.experimentConversation] = {
    content: field.value,
  };
});

detailContent.addEventListener("submit", (event) => {
  const form = event.target.closest("[data-experiment-conversation]");
  if (!form) return;
  event.preventDefault();
  sendConversationMessage(form);
});

detailContent.addEventListener("click", (event) => {
  const toggleTarget = event.target.closest("[data-toggle-message]");
  if (toggleTarget) {
    toggleConversationMessage(toggleTarget);
    return;
  }
  const messageButton = event.target.closest("[data-save-message], [data-send-developer]");
  if (messageButton) {
    event.preventDefault();
    sendConversationMessage(
      messageButton.closest("[data-experiment-conversation]"),
      messageButton.hasAttribute("data-send-developer"),
    );
    return;
  }
  const deleteTarget = event.target.closest("[data-delete-experiment-id]");
  if (deleteTarget) {
    deleteExperiment(deleteTarget);
    return;
  }
  const retryTarget = event.target.closest("[data-retry-experiment-id]");
  if (retryTarget) {
    retryExperimentStage(retryTarget);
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

detailDrawer.addEventListener("wa-after-show", updateConversationMessageLimits);

jobContent.addEventListener("click", (event) => {
  // Explicit buttons also work in embeds that disable native form submission.
  const steerTarget = event.target.closest("[data-steer-run]");
  if (steerTarget) {
    event.preventDefault();
    sendSteeringMessage(steerTarget.closest("[data-steering-form]"));
    return;
  }
  const stopTarget = event.target.closest("[data-stop-and-send]");
  if (stopTarget) {
    event.preventDefault();
    stopAndSendSteeringMessage(stopTarget.closest("[data-steering-form]"));
    return;
  }
  const addUnsentTarget = event.target.closest("[data-add-unsent-steering]");
  if (addUnsentTarget) {
    addUnsentSteeringDraft(addUnsentTarget.closest("[data-steering-unsent]")?.dataset.steeringUnsent);
    return;
  }
  const discardUnsentTarget = event.target.closest("[data-discard-unsent-steering]");
  if (discardUnsentTarget) {
    discardUnsentSteeringDraft(discardUnsentTarget.closest("[data-steering-unsent]")?.dataset.steeringUnsent);
    return;
  }
  const permissionTarget = event.target.closest("[data-permission-option-id]");
  if (permissionTarget) {
    resolvePermission(permissionTarget);
    return;
  }
  if (event.target.closest("[data-show-earlier-activity]")) showEarlierJobActivity();
  else if (event.target.closest("[data-load-earlier-activity]")) loadEarlierJobActivity();
});

jobContent.addEventListener("submit", (event) => {
  const form = event.target.closest("[data-steering-form]");
  if (!form) return;
  event.preventDefault();
  // Stop and send always asks for confirmation, so only live steering submits a form.
  if (form.dataset.steeringMode === "steer") sendSteeringMessage(form);
});

jobContent.addEventListener("input", (event) => {
  const field = event.target.closest("[data-steering-message]");
  const runId = field?.closest("[data-steering-form]")?.dataset.steeringRunId;
  if (!runId) return;
  state.steeringDrafts ??= {};
  // Edited text is a new message, so it receives a new message ID when sent.
  state.steeringDrafts[runId] = { content: field.value };
});

jobDialog.addEventListener("wa-after-hide", (event) => {
  // Nested components emit their own hide events.
  if (event.target !== jobDialog) return;
  // Loaded activity is kept only for the open job; late responses for it are ignored.
  state.selectedJobId = null;
  state.selectedJobDetail = null;
  state.selectedJobActivity = [];
  state.selectedJobActivityHistory = null;
  // Drafts wait for the next opening; delivery outcomes stay listed with the run's messages.
  state.steeringFeedback = {};
});

async function fetchJson(url, options = undefined) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = body.detail;
    const message = typeof detail === "string" ? detail
      : detail?.error ?? (Array.isArray(detail) ? detail.map((item) => item.msg).join("; ") : null);
    const error = new Error(message ?? `Request failed: ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

const RETRY_BLOCK_CHANGED_MESSAGE = "The block changed. Review it before retrying.";

/** Report on the experiment's current block that it changed since the user confirmed a retry. */
function showRetryBlockChanged(experimentId) {
  const latest = state.selectedActivity?.experiment;
  if (latest?.id !== experimentId || !latest.block) return;
  state.retryFeedback = { key: retryBlockKey(latest), message: RETRY_BLOCK_CHANGED_MESSAGE };
  const feedback = detailContent.querySelector?.("[data-retry-feedback]");
  if (feedback) feedback.textContent = RETRY_BLOCK_CHANGED_MESSAGE;
}

/** After confirmation, clear a stage block and dispatch the role that the blocked stage needs. */
async function retryExperimentStage(button) {
  const experimentId = button.dataset.retryExperimentId;
  const experiment = state.selectedActivity?.experiment;
  const retry = experiment?.id === experimentId ? RETRY_ACTIONS[experiment.block?.retry_role] : null;
  if (!retry || state.retryingExperimentId) return;
  const key = retryBlockKey(experiment);
  const confirmed = await confirmAction(`${retry.label}?`, retry.message, retry.label);
  if (!confirmed || state.retryingExperimentId) return;
  // A refresh while the dialog was open may show a different block, which needs its own confirmation.
  const latest = state.selectedActivity?.experiment;
  if (latest?.id !== experimentId || retryBlockKey(latest) !== key) {
    showRetryBlockChanged(experimentId);
    return;
  }
  const hadFocus = button === globalThis.document?.activeElement;
  state.retryingExperimentId = experimentId;
  state.retryFeedback = null;
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  button.textContent = "Retrying…";
  let failure = "";
  let blockChanged = false;
  // Arena rejects the retry with 409 when the block it would clear is no longer the confirmed one.
  const expected = experiment.block?.created_at;
  const options = expected
    ? {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ expected_block_created_at: expected }),
    }
    : { method: "POST" };
  try {
    await fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}/retry`), options);
  } catch (requestError) {
    failure = requestError.message;
    blockChanged = requestError.status === 409;
    state.retryFeedback = { key, message: failure };
  } finally {
    state.retryingExperimentId = null;
  }
  if (!failure || blockChanged) await refresh();
  // A conflict whose refresh shows another block reports the change on that block instead of the old error.
  const refreshed = state.selectedActivity?.experiment;
  if (blockChanged && refreshed?.id === experimentId && refreshed.block && retryBlockKey(refreshed) !== key) {
    state.retryFeedback = { key: retryBlockKey(refreshed), message: RETRY_BLOCK_CHANGED_MESSAGE };
  }
  // A refresh may have replaced the banner, or removed it once the block cleared.
  const current = detailContent.querySelector?.("[data-retry-experiment-id]");
  const shown = state.selectedActivity?.experiment;
  if (current && shown?.id === experimentId && current.dataset.retryExperimentId === experimentId) {
    current.disabled = false;
    current.removeAttribute("aria-busy");
    current.textContent = (RETRY_ACTIONS[shown.block?.retry_role] ?? retry).label;
    const feedback = current.parentElement?.querySelector("[data-retry-feedback]");
    if (feedback) feedback.textContent = state.retryFeedback?.key === retryBlockKey(shown) ? state.retryFeedback.message : "";
    if (hadFocus) current.focus();
  } else if (hadFocus) {
    // The retried work appears in the conversation once the block clears.
    detailContent.querySelector?.("[data-conversation-log]")?.focus();
  }
}

/** Apply a board move through Arena's lifecycle and worker dispatch operations. */
async function moveExperiment(experimentId, targetStatus) {
  const experiment = state.experiments.find((item) => item.id === experimentId);
  if (state.movingExperimentId || !canMoveExperiment(experiment, targetStatus)) return;
  state.movingExperimentId = experimentId;
  renderKanban();
  boardFeedback.textContent = "";
  try {
    if (targetStatus === "DEVELOP" || targetStatus === "EVALUATE") {
      const dispatched = await requestDispatch(
        experiment,
        targetStatus === "DEVELOP" ? "developer" : "evaluator",
        (payload) => fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}/dispatch`), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }),
      );
      if (!dispatched) {
        boardFeedback.textContent = "Move cancelled.";
        return;
      }
    } else {
      const restarting = targetStatus === "DRAFT";
      const confirmed = await confirmAction(
        restarting ? "Restart experiment?" : "Cancel experiment?",
        restarting
          ? "Active jobs will stop, official and pending-review metrics, the evaluation, and send-back counts will be cleared, and the experiment will move to Draft. Associated files will be kept."
          : "All active development, evaluation, and judge review jobs will be cancelled and the experiment will move to Failed.",
        restarting ? "Restart experiment" : "Cancel experiment",
      );
      if (!confirmed) {
        boardFeedback.textContent = "Move cancelled.";
        return;
      }
      boardFeedback.textContent = restarting ? "Restarting…" : "Cancelling…";
      const action = restarting ? "restart" : "cancel";
      await fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}/${action}`), { method: "POST" });
    }
    boardFeedback.textContent = "Experiment moved.";
    await refresh();
  } catch (requestError) {
    boardFeedback.textContent = requestError.message;
  } finally {
    state.movingExperimentId = null;
    renderKanban();
    board.querySelector(`[data-experiment-id="${CSS.escape(experimentId)}"]`)?.focus();
  }
}

async function deleteExperiment(button) {
  const experimentId = button.dataset.deleteExperimentId;
  const confirmed = await confirmAction(
    "Delete experiment?",
    "This experiment will be removed from Arena. Associated files and job history will be kept.",
    "Delete experiment",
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
    const activityHistory = state.selectedJobActivityHistory;
    const pendingPermissions = activityHistory?.pendingPermissions ?? [];
    const selected = [...state.selectedJobActivity, ...pendingPermissions]
      .filter((item) => item.permission_id === permissionId)
      .flatMap((item) => item.permission_options ?? [])
      .find((option) => option.option_id === optionId);
    state.selectedJobActivity = state.selectedJobActivity.map((item) => item.permission_id === permissionId
      ? { ...item, tool_status: selected?.kind ?? "resolved", permission_options: [] }
      : item);
    // A request shown apart from the loaded rows is answered once it is removed from the pending list.
    if (activityHistory) {
      activityHistory.pendingPermissions = pendingPermissions.filter((item) => item.permission_id !== permissionId);
    }
    if (state.selectedJobDetail) {
      state.selectedJobDetail = {
        ...state.selectedJobDetail,
        activity: state.selectedJobActivity,
        pending_permissions: activityHistory?.pendingPermissions ?? [],
      };
    }
    updateJobActivityContent();
  } catch (requestError) {
    for (const choice of buttons) choice.disabled = false;
    if (feedback) feedback.textContent = requestError.message;
  }
}

// These outcomes leave the message undelivered; it is already in the experiment conversation for the next run.
const UNDELIVERED_STEERING_OUTCOMES = new Set(["failed", "promptRequired"]);
const UNDELIVERED_STEERING_NOTE = "Your message stays in the experiment conversation and will reach the next run.";

const STOP_AND_SEND_MESSAGES = {
  developer: "This stops the Developer's current turn and resumes its thread with your message. Work in progress in the current turn is interrupted.",
  judge: "This stops the Judge's current turn and starts a new review with your message. Work in progress in the current turn is interrupted.",
};

/** Keep a steering error or result for the run so it survives the composer being rendered again. */
function setSteeringFeedback(runId, message) {
  state.steeringFeedback ??= {};
  state.steeringFeedback[runId] = message;
  const form = jobContent.querySelector?.("[data-steering-form]");
  const feedback = form?.dataset.steeringRunId === runId ? form.querySelector("[data-steering-feedback]") : null;
  if (feedback) feedback.textContent = message;
}

/** Return the composer's run, text, and focus, or null when nothing should be sent. */
function steeringRequest(form) {
  const runId = form?.dataset.steeringRunId;
  if (!runId || state.submittingSteeringFor) return null;
  const field = form.querySelector("[data-steering-message]");
  const content = field?.value ?? "";
  if (!content.trim()) {
    setSteeringFeedback(runId, "Enter a message to send.");
    field?.focus();
    return null;
  }
  return { runId, content, focused: form.contains(globalThis.document?.activeElement) };
}

/**
 * Return the draft for a request. An unchanged draft keeps its message ID across retries and a switch to
 * Stop and send, so Arena records the message once.
 */
function steeringDraft(runId, content) {
  state.steeringDrafts ??= {};
  let draft = state.steeringDrafts[runId];
  if (!draft || draft.content !== content) {
    draft = { content };
    state.steeringDrafts[runId] = draft;
  }
  draft.messageId ??= globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  return draft;
}

/** Disable the composer while its request is pending; the submitting state also survives a new rendering. */
function startSteeringRequest(runId) {
  state.submittingSteeringFor = runId;
  setSteeringFeedback(runId, "");
  if (state.selectedJobId === runId) updateJobSteering();
}

function finishSteeringRequest(runId, message, focusComposer) {
  state.submittingSteeringFor = null;
  setSteeringFeedback(runId, message);
  if (state.selectedJobId === runId) updateJobSteering({ focusComposer });
}

/** Send a message to the running agent's current turn without stopping it. */
async function sendSteeringMessage(form) {
  const request = steeringRequest(form);
  if (!request) return;
  const { runId, content, focused } = request;
  const draft = steeringDraft(runId, content);
  startSteeringRequest(runId);
  let message = "";
  try {
    const delivery = await fetchJson(appUrl(`api/subagent-jobs/${encodeURIComponent(runId)}/steer`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, message_id: draft.messageId }),
    });
    recordSteeringDelivery(runId, delivery);
    // Arena recorded the message in the experiment conversation before delivery, so it is never sent again.
    delete state.steeringDrafts[runId];
    if (UNDELIVERED_STEERING_OUTCOMES.has(delivery?.outcome)) {
      message = `${asSentence(steeringOutcomeLabel(delivery))} ${UNDELIVERED_STEERING_NOTE}`;
    }
  } catch (requestError) {
    // The draft keeps its message ID, so retrying a request that did reach Arena does not send it twice.
    message = requestError.message;
  } finally {
    finishSteeringRequest(runId, message, focused);
  }
}

/** After confirmation, stop the run's current turn and send the message in a new run, then open that run. */
async function stopAndSendSteeringMessage(form) {
  const request = steeringRequest(form);
  if (!request) return;
  const { runId, content, focused } = request;
  const role = state.selectedJobDetail?.job?.launch_metadata?.experiment_job_role;
  const confirmed = await confirmAction(
    "Stop and send?",
    STOP_AND_SEND_MESSAGES[role] ?? STOP_AND_SEND_MESSAGES.developer,
    "Stop and send",
  );
  if (!confirmed || state.submittingSteeringFor) return;
  const draft = steeringDraft(runId, content);
  startSteeringRequest(runId);
  let message = "";
  let replacementRunId = null;
  try {
    const response = await fetchJson(appUrl(`api/subagent-jobs/${encodeURIComponent(runId)}/stop-and-send`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, message_id: draft.messageId }),
    });
    replacementRunId = response?.job?.run_id ?? null;
    delete state.steeringDrafts[runId];
  } catch (requestError) {
    message = requestError.message;
  }
  // Open the new run only while its predecessor is still the one on screen.
  const showReplacement = replacementRunId && jobDialog.open && state.selectedJobId === runId;
  state.submittingSteeringFor = null;
  setSteeringFeedback(runId, message);
  if (showReplacement) await showJobDetail(replacementRunId);
  else if (state.selectedJobId === runId) updateJobSteering({ focusComposer: focused });
  if (replacementRunId) await refresh();
}

/** Add a message kept from an ended run to the experiment conversation, where the next run receives it. */
async function addUnsentSteeringDraft(runId) {
  const job = state.selectedJobDetail?.job;
  const experimentId = job?.launch_metadata?.experiment_id;
  const content = state.steeringDrafts?.[runId]?.content ?? "";
  if (!runId || job.run_id !== runId || !experimentId || !content.trim() || state.submittingSteeringFor) return;
  // A draft whose earlier request may have reached Arena keeps its message ID, so Arena records it once.
  const draft = steeringDraft(runId, content);
  startSteeringRequest(runId);
  let message = "";
  let added = false;
  try {
    await fetchJson(appUrl(`api/experiments/${encodeURIComponent(experimentId)}/messages`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, message_id: draft.messageId }),
    });
    delete state.steeringDrafts[runId];
    added = true;
  } catch (requestError) {
    message = requestError.message;
  }
  finishSteeringRequest(runId, message, false);
  // The added message appears in the experiment conversation after the refresh.
  if (added) await refresh();
  else jobContent.querySelector?.("[data-steering-unsent] [data-add-unsent-steering]")?.focus({ preventScroll: true });
}

/** Drop a message kept from an ended run without recording it. */
function discardUnsentSteeringDraft(runId) {
  if (!runId || state.submittingSteeringFor === runId) return;
  delete state.steeringDrafts?.[runId];
  setSteeringFeedback(runId, "");
  if (state.selectedJobId === runId) updateJobSteering();
}

/** Render up to one more batch of loaded rows above the earliest rendered row. */
function showEarlierJobActivity() {
  const activityHistory = state.selectedJobActivityHistory;
  const activity = state.selectedJobActivity;
  if (!activityHistory || !activity.length) return;
  const rendered = renderedJobActivity(activity, activityHistory);
  const start = activity.length - rendered.length;
  activityHistory.renderFrom = activity[Math.max(0, start - ACTIVITY_RENDER_LIMIT)].sequence;
  updateJobActivityContent({ prepended: true });
}

/** Load the page before the oldest loaded entry and merge it underneath the current activity. */
async function loadEarlierJobActivity() {
  const activityHistory = state.selectedJobActivityHistory;
  const before = state.selectedJobActivity[0]?.sequence;
  if (!activityHistory || activityHistory.loadingEarlier || !(before > 1)) return;
  activityHistory.loadingEarlier = true;
  activityHistory.earlierError = "";
  updateJobActivityContent();
  const pageSize = ACTIVITY_PAGE_SIZE;
  const url = appUrl(`api/subagent-jobs/${encodeURIComponent(state.selectedJobId)}/activity?before=${before}&limit=${pageSize}`);
  let prepended = false;
  try {
    const page = await fetchJson(url);
    // Another job, or a new opening of this one, replaced the view while the page loaded.
    if (state.selectedJobActivityHistory !== activityHistory) return;
    recordActivityRetention(activityHistory, page, before);
    // A page shorter than its limit holds every retained entry before `before`.
    activityHistory.earlierNotRetained = !page.length
      || (page.length < pageSize && Math.min(...page.map((item) => item.sequence)) > 1);
    if (page.length) {
      // Older entries form the base so newer tool and permission states replace them, never the reverse.
      state.selectedJobActivity = mergeJobActivity(mergeJobActivity([], page), state.selectedJobActivity);
      // The reader asked for these rows, so render every loaded row from the new oldest one.
      activityHistory.renderFrom = state.selectedJobActivity[0].sequence;
      if (state.selectedJobDetail) state.selectedJobDetail = { ...state.selectedJobDetail, activity: state.selectedJobActivity };
      prepended = true;
    }
  } catch (requestError) {
    if (state.selectedJobActivityHistory !== activityHistory) return;
    activityHistory.earlierError = requestError.message;
  } finally {
    activityHistory.loadingEarlier = false;
  }
  updateJobActivityContent({ prepended });
}

async function refresh() {
  refreshButton.setAttribute("loading", "");
  error.classList.add("hidden");
  try {
    const [definitions, statuses, experiments] = await Promise.all([
      fetchJson(appUrl("api/experiment-metrics")),
      fetchJson(appUrl("api/experiment-statuses")),
      fetchJson(appUrl("api/experiments")),
    ]);
    state.definitions = metrics.orderedDefinitions(definitions);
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

/** Announce a blocked stage; the event carries the experiment with its block. */
function showBlockedToast(event) {
  let experiment = null;
  try {
    experiment = JSON.parse(event.data)?.payload ?? null;
  } catch {
    // A malformed notification should still raise a useful generic toast.
  }
  const experimentId = typeof experiment?.id === "string" && experiment.id ? experiment.id : null;
  const block = experiment?.block;
  const title = block?.stage ? `Blocked in ${statusLabel(block.stage)}` : "Experiment blocked";
  // The drawer banner shows the full reason; an alert announces only a preview.
  const message = previewReason(block?.reason) || "Retry the stage or take another action.";
  const name = experiment?.name || experimentId || "Unknown experiment";

  const toast = document.createElement("div");
  toast.className = "blocked-toast";
  toast.setAttribute("role", "alert");
  toast.innerHTML = `
    <button type="button" class="blocked-toast__open" ${experimentId ? "" : "disabled"} aria-label="Open blocked experiment ${escapeHtml(name)}">
      <span class="blocked-toast__indicator" aria-hidden="true"></span>
      <span>
        <span class="blocked-toast__title">${escapeHtml(title)}</span>
        <span class="blocked-toast__message"><strong>${escapeHtml(name)}</strong>: ${escapeHtml(message)}</span>
      </span>
    </button>
    <button type="button" class="blocked-toast__close" aria-label="Dismiss notification">×</button>`;
  if (experimentId) {
    toast.querySelector(".blocked-toast__open").addEventListener("click", () => {
      toast.remove();
      showExperimentDetail(experimentId);
    });
  }
  toast.querySelector(".blocked-toast__close").addEventListener("click", () => toast.remove());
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

  const updates = payload.activity ?? [];
  const activityHistory = state.selectedJobActivityHistory;
  if (!activityHistory) return;
  const highest = highestSeenSequence(activityHistory);
  const received = updates.map((item) => item.sequence).filter((sequence) => !activityHistory.seen.has(sequence));
  // Live batches carry only changed entries, so they mark entries as received without revealing gaps.
  for (const item of updates) {
    activityHistory.seen.add(item.sequence);
    activityHistory.missing.delete(item.sequence);
  }
  state.selectedJobActivity = mergeJobActivity(state.selectedJobActivity, updates);
  if (state.selectedJobDetail) state.selectedJobDetail = { ...state.selectedJobDetail, activity: state.selectedJobActivity };
  updateJobActivityContent();
  // A batch that skips sequences means earlier batches were missed, so read them from saved activity.
  const lowest = received.length ? Math.min(...received) : 0;
  if (highest && lowest > highest + 1) {
    fillJobActivityGap(activityHistory, highest, lowest)
      .then((changed) => { if (changed) updateJobActivityContent(); })
      .catch(() => {});
  }
}

/** Show a live delivery update for the open run; the job record keeps the durable state. */
function showJobSteering(event) {
  let payload;
  try {
    payload = JSON.parse(event.data)?.payload;
  } catch {
    return;
  }
  if (!payload || payload.run_id !== state.selectedJobId || !jobDialog.open) return;
  if (recordSteeringDelivery(payload.run_id, payload.delivery)) updateJobSteeringDeliveries();
}

function connectEventStream() {
  const eventSource = new EventSource(appUrl("events"));
  let disconnected = false;
  eventSource.onopen = () => {
    connectionDot.className = "h-2 w-2 rounded-full bg-nvidia";
    connectionLabel.textContent = "Live";
    // Events published while disconnected are not replayed, so reload the board and merge the open job's activity.
    if (disconnected) scheduleRefresh();
    disconnected = false;
  };
  eventSource.onerror = () => {
    disconnected = true;
    connectionDot.className = "h-2 w-2 rounded-full bg-red-500";
    connectionLabel.textContent = "Reconnecting";
  };
  for (const eventName of REFRESH_EVENTS) {
    eventSource.addEventListener(eventName, scheduleRefresh);
  }
  eventSource.addEventListener("experiments.blocked", showBlockedToast);
  eventSource.addEventListener("subagents.activity", showSubagentActivity);
  eventSource.addEventListener("subagents.job-steering", showJobSteering);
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

boardControls = attachExperimentBoard({
  board,
  getExperiment: (id) => state.experiments.find((experiment) => experiment.id === id),
  onMove: moveExperiment,
  onFeedback: (message) => { boardFeedback.textContent = message; },
  isBusy: () => Boolean(state.movingExperimentId),
  onInteractionEnd: (id) => {
    renderKanban();
    if (id) board.querySelector(`[data-experiment-id="${CSS.escape(id)}"]`)?.focus();
  },
});

for (const container of [board, leaderboardView, lineageView]) {
  container.addEventListener("click", (event) => {
    const target = event.target.closest("[data-experiment-id]");
    if (target) showExperimentDetail(target.dataset.experimentId);
  });
  // Board cards are native buttons; their default Enter action opens details.
  if (container === board) continue;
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
  if (themeOverride == null) applyTheme(event.matches);
});
window.addEventListener("resize", () => {
  updateConversationMessageLimits();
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

for (const link of document.querySelectorAll("[data-route]")) {
  link.href = appUrl(link.dataset.route).href;
}
selectView(ROUTE_VIEWS[currentRoutePath()] ?? "kanban");
applyTheme(systemTheme.matches);
refresh();
connectEventStream();
window.setInterval(refresh, 60000);
