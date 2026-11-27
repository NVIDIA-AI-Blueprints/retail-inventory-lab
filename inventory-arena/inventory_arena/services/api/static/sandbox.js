// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The menu-bar indicator for where Arena's agents run.
//
// Contract: Arena serves one execution summary at GET /api/subagent-execution and publishes the same JSON body with
// the `subagents.execution-changed` event whenever it changes. The Dashboard reads the route on every refresh, since
// events are not replayed to a tab that opens later.
//
//   {
//     "state": "sandboxed" | "partial" | "fallback" | "unavailable" | "host",
//     "openshell_version": "0.1.8" | null,
//     "checked_at": "2026-11-26T22:00:00Z" | null,
//     "agents": [{
//       "name": "developer", "type": "acp" | "process", "requested": "auto" | "host" | "openshell" | null,
//       "state": "sandboxed" | "host" | "fallback" | "unavailable",
//       "gpus": "all" | "none" | 1, 2, ... | null,
//       "image": "registry.example.com/arena/agent@sha256:..." | null, "gateway": "openshell" | null,
//       "reason_code": "gateway_unreachable" | null, "reason": "The OpenShell gateway is unreachable." | null
//     }]
//   }
//
// `image` and `gateway` name the sandbox of a sandboxed agent, and only its row shows them: the full image reference,
// and the OpenShell gateway, which is null for the default one. Arena always lists the evaluator as well, with type
// "process" and state "host", because its row is how the panel tells a reader that evaluation never runs in a sandbox.
// Fields that are not listed here are ignored.
//
// What the indicator shows. The overall `state` picks the look. Arena derives it from the agents, so the agents agree
// with it; one that does not, such as an agent on the host under "sandboxed", raises the look to the one that agent
// asks for, so that the indicator is never calmer than the worst agent other than evaluation.
//   sandboxed    A green dot and muted text, "Sandboxed", with no pill: agents run in OpenShell sandboxes.
//   partial      An amber pill, "Partly sandboxed": some agents run in sandboxes and the rest on the host without one.
//                Developer and judge follow one setting, so this is reported only when they unexpectedly differ.
//   fallback     An amber pill, "Sandbox unavailable": `openshell: auto` found OpenShell installed but unusable, so
//                agents run on the host without a sandbox.
//   unavailable  A red pill, "Sandbox required": `openshell: true` cannot be met, so agent runs are refused.
//   anything else  Nothing. That covers "host" (OpenShell was never involved), "checking", an unknown state, and a
//                missing summary, except that an agent other than evaluation that says "fallback" or "unavailable"
//                still gets that look, since a problem is never hidden. An agent on the host does not: that is what a
//                host summary says.
// The Dashboard reads a 404, which is what an Arena without the route answers, as {"state": "host"}, so that a tab that
// showed a state stops showing it. Any other failed read changes nothing, and so does `update(null)`.
// A warning is a shape and words, never color or a tooltip alone. `requested` is informational and not used.
// Each agent's `state` fills its row in the details panel. The row of every "process" agent ends with the note that
// evaluation always runs on the host, after any `reason` Arena gives for it.
// Text from Arena is read as text and never coerced: an agent's `name`, `reason`, `image` and `gateway`, and the
// version, are each bounded to one short line, and whatever is rendered as markup is escaped. `reason` is one fixed
// sentence.
//
// Run activity: a run that Arena moves to the host records a note in its activity with kind "notice". The Dashboard
// labels it Notice, with an amber bullet and kind text (activityKindLabel and renderActivityItem in dashboard.js).

const LINE_LIMIT = 300;
const DEFAULT_TOOLTIP = "Agent sandbox details";
const EVALUATION_NOTE = "Evaluation always runs on the host.";
const PARTS = ["toggle", "label", "panel", "headline", "agents", "checked"];
const SEVERITY = { success: 0, warning: 1, danger: 2 };

/**
 * How each overall state looks. Any other state, such as "host", shows nothing of its own, and neither does no summary;
 * describeSandbox says when an agent's problem is shown anyway. `someHeadline` is for when only some of the agents are
 * in that state.
 */
const LOOKS = {
  sandboxed: { tone: "success", label: "Sandboxed", headline: "Agents run in OpenShell sandboxes." },
  partial: {
    tone: "warning",
    label: "Partly sandboxed",
    headline: "Some agents run in OpenShell sandboxes and the rest run on the host without a sandbox.",
  },
  fallback: {
    tone: "warning",
    label: "Sandbox unavailable",
    headline: "OpenShell is installed but unusable, so agents run on the host without a sandbox.",
    someHeadline: "OpenShell is installed but unusable, so some agents run on the host without a sandbox.",
  },
  unavailable: {
    tone: "danger",
    label: "Sandbox required",
    headline: "A sandbox is required (openshell: true) but unavailable, so agent runs are refused.",
    someHeadline: "A sandbox is required (openshell: true) but unavailable, so some agent runs are refused.",
  },
};

/** Where one agent's runs go, by its state in the summary. A state this page does not know is not called the host. */
const MODES = {
  sandboxed: "OpenShell sandbox",
  host: "Host",
  fallback: "Host, no sandbox",
  unavailable: "Runs refused",
  unknown: "Unknown",
};

/** The look that an agent in each state other than sandboxed asks for, whatever the overall state says. */
const AGENT_LOOKS = { host: "partial", unknown: "partial", fallback: "fallback", unavailable: "unavailable" };

/** The looks that are a problem on their own, so that an agent asking for one is shown under any overall state. */
const PROBLEMS = ["fallback", "unavailable"];

const known = (table, key) => typeof key === "string" && Object.hasOwn(table, key);

function gpuLabel(gpus) {
  if (gpus === "all") return "All GPUs";
  if (gpus === "none") return "No GPUs";
  return Number.isInteger(gpus) && gpus > 0 ? `${gpus} GPU${gpus === 1 ? "" : "s"}` : "";
}

/** Bound text from Arena to one short line; anything but a string is nothing. Callers escape it. */
function oneLine(text) {
  const line = typeof text === "string" ? text.replace(/\s+/g, " ").trim() : "";
  return line.length > LINE_LIMIT ? `${line.slice(0, LINE_LIMIT - 1)}…` : line;
}

/** An image reference with its digest cut to twelve characters, which is enough to tell images apart. */
const shortImage = (image) => image.replace(/(@sha256:[0-9a-f]{12})[0-9a-f]+/i, "$1…");

/** The image and gateway of a sandboxed agent as one line, and in full for hover text when the line cuts a digest. */
function describeIdentity(agent) {
  const image = oneLine(agent.image);
  const gateway = oneLine(agent.gateway);
  if (!image && !gateway) return { identity: "", identityTitle: "" };
  // A gateway that Arena does not name is OpenShell's default one. The whole line is bounded, not only its parts.
  const line = (shownImage) => oneLine(
    [image && `Image ${shownImage}`, `Gateway ${gateway || "default"}`].filter(Boolean).join(" · "),
  );
  const identity = line(shortImage(image));
  const full = line(image);
  return { identity, identityTitle: full === identity ? "" : full };
}

/** Describe one agent's entry for its row in the panel. */
export function describeAgent(agent) {
  // Read as text, never coerced: String() throws on an object whose own `toString` is not a function.
  const name = oneLine(agent.name);
  const state = known(MODES, agent.state) ? agent.state : "unknown";
  const evaluation = agent.type === "process";
  return {
    key: name,
    name: name.charAt(0).toUpperCase() + name.slice(1),
    state,
    // Evaluation never runs in a sandbox, so its row always says so, after any reason Arena gives for it, instead of
    // leaving a Host row unexplained. It never counts against the look.
    evaluation,
    mode: MODES[state],
    gpus: state === "sandboxed" ? gpuLabel(agent.gpus) : "",
    detail: [oneLine(agent.reason), evaluation && EVALUATION_NOTE].filter(Boolean).join(" "),
    ...(state === "sandboxed" ? describeIdentity(agent) : { identity: "", identityTitle: "" }),
  };
}

/** Describe an execution summary for the indicator, or return null when nothing is shown. */
export function describeSandbox(summary) {
  // Arena's summary is typed, but an odd entry must not take the board down with it.
  const entries = Array.isArray(summary?.agents)
    ? summary.agents.filter((agent) => agent && typeof agent === "object")
    : [];
  const agents = entries.map(describeAgent);
  // Arena derives the overall state from these agents, so they agree with it. If they ever do not, the indicator takes
  // the most serious look that either asks for, rather than the overall state's alone. That holds when the overall
  // state shows nothing too: an agent that reports a problem is shown, while one on the host, or one in a state this
  // page does not know, is what such a summary legitimately holds and is not.
  const hosted = agents.filter((agent) => !agent.evaluation);
  let state = known(LOOKS, summary?.state) ? summary.state : null;
  for (const agent of hosted) {
    const asked = AGENT_LOOKS[agent.state];
    if (!asked || (state === null && !PROBLEMS.includes(asked))) continue;
    if (state === null || SEVERITY[LOOKS[asked].tone] > SEVERITY[LOOKS[state].tone]) state = asked;
  }
  if (state === null) return null;
  // A headline about the agents that are not sandboxed must not read as if it covered the ones that are.
  const sandboxed = hosted.filter((agent) => agent.state === "sandboxed").length;
  const some = sandboxed > 0 && sandboxed < hosted.length;
  const look = LOOKS[state];
  const checkedAt = typeof summary.checked_at === "string" && Number.isFinite(Date.parse(summary.checked_at))
    ? summary.checked_at : null;
  return {
    tone: look.tone,
    label: look.label,
    headline: some && look.someHeadline ? look.someHeadline : look.headline,
    state,
    agents,
    // The button's hover text: one line naming each agent's mode. The panel has the same facts and the reasons.
    tooltip: agents.map((agent) => `${agent.name}: ${agent.mode}`).join(" · "),
    checkedAt,
    version: oneLine(summary.openshell_version) || null,
  };
}

/** Render the panel's rows; every value from Arena is escaped. */
export function renderSandboxAgents(agents, escapeHtml) {
  return agents.map((agent) => {
    const mode = agent.gpus ? `${agent.mode} · ${agent.gpus}` : agent.mode;
    const title = agent.identityTitle ? ` title="${escapeHtml(agent.identityTitle)}"` : "";
    const identity = agent.identity
      ? `<span class="sandbox-agent__detail" data-sandbox-identity${title}>${escapeHtml(agent.identity)}</span>`
      : "";
    return `
    <li class="sandbox-agent" data-agent="${escapeHtml(agent.key)}" data-state="${escapeHtml(agent.state)}">
      <span class="sandbox-agent__name">${escapeHtml(agent.name)}</span>
      <span class="sandbox-agent__mode">${escapeHtml(mode)}</span>
      ${agent.detail ? `<span class="sandbox-agent__detail">${escapeHtml(agent.detail)}</span>` : ""}
      ${identity}
    </li>`;
  }).join("");
}

/**
 * Connect the indicator's markup to the summaries Arena serves.
 *
 * `update(summary)` shows, changes, or hides the indicator, and `update(null)`, for a summary that could not be
 * read, keeps what is shown. A summary that differs from the last only by its check time or version changes only the
 * panel's footer. The details panel is a disclosure: its button toggles it, and Escape, a click outside, or tabbing
 * away closes it. A change of the overall state is announced through `announcer`, a polite live region outside the
 * indicator so that it still exists while the indicator is hidden. A healthy sandbox is not announced when it first
 * appears, but a warning is, and so is every later change of state.
 */
export function attachSandboxIndicator({ root, announcer, escapeHtml, relativeTime }) {
  const parts = Object.fromEntries(PARTS.map((name) => [name, root?.querySelector(`[data-sandbox-${name}]`)]));
  // A cached page from before the indicator existed lacks its markup; the rest of the Dashboard must still load.
  if (!root || !Object.values(parts).every(Boolean)) return { update() {} };
  const { toggle: button, label, panel, headline, agents, checked } = parts;
  const page = root.ownerDocument;
  let view = null;
  let signature = "";
  let open = false;

  function showChecked() {
    const when = view.checkedAt && `Checked ${relativeTime(view.checkedAt)}`;
    const version = view.version && `OpenShell ${view.version}`;
    checked.textContent = [when, version].filter(Boolean).join(" · ");
  }

  function setOpen(next) {
    open = next && view !== null;
    panel.hidden = !open;
    button.setAttribute("aria-expanded", String(open));
    if (open) showChecked();
  }

  button.addEventListener("click", () => setOpen(!open));
  // Some browsers do not focus a button when it is clicked, so Escape is heard on the page, not only on the indicator.
  page.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !open) return;
    const focusInside = root.contains(page.activeElement);
    setOpen(false);
    if (focusInside) button.focus();
  });
  root.addEventListener("focusout", (event) => {
    if (open && event.relatedTarget && !root.contains(event.relatedTarget)) setOpen(false);
  });
  page.addEventListener("pointerdown", (event) => {
    if (open && !root.contains(event.target)) setOpen(false);
  });

  return {
    update(summary) {
      if (summary == null) return;
      const previous = view;
      view = describeSandbox(summary);
      // The check time and version are not part of what is shown, only of the footer. Leave the rest of the panel
      // alone, with any text a reader selected, when a refresh brings nothing else, and keep the footer's age current.
      const next = JSON.stringify(view && { ...view, checkedAt: null, version: null });
      const changed = next !== signature;
      signature = next;
      if (!view) {
        if (changed) {
          root.hidden = true;
          setOpen(false);
          // Clear the note so that the same warning, if it returns, is a change a screen reader announces again.
          if (announcer) announcer.textContent = "";
        }
        return;
      }
      if (changed) {
        root.hidden = false;
        root.dataset.tone = view.tone;
        root.dataset.state = view.state;
        label.textContent = view.label;
        button.title = view.tooltip || DEFAULT_TOOLTIP;
        headline.textContent = view.headline;
        agents.innerHTML = renderSandboxAgents(view.agents, escapeHtml);
        // A healthy sandbox that appears for the first time is not news; a warning, or any later change, is.
        const news = previous?.state !== view.state && (previous !== null || view.tone !== "success");
        if (news && announcer) announcer.textContent = `${view.label}. ${view.headline}`;
      }
      if (open) showChecked();
    },
  };
}
