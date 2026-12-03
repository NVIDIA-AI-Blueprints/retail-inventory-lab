// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The Board's column icons for where Arena's agents run.
//
// GET /api/subagent-execution answers {"agents": [{"name": "developer", "state": "sandbox" | "host" | "refused",
// "reason": "..." | null}]}. Arena decides where each ACP agent runs once, at startup. An agent on the host with a
// reason fell back from an OpenShell sandbox that could not be created; one without a reason never used OpenShell.
// Each column whose stage runs a subagent shows that subagent's state as an icon; the evaluator is not listed, so its
// column shows the host. No icon appears when OpenShell is not involved.

const COLUMN_LOOKS = {
  sandbox: { tone: "success", label: "Sandboxed", sandboxed: true, says: "runs in an OpenShell sandbox" },
  fallback: { tone: "warning", label: "Sandbox unavailable", sandboxed: false, says: "runs on the host without a sandbox" },
  refused: { tone: "danger", label: "Sandbox required", sandboxed: false, says: "has its runs refused" },
  host: { tone: "neutral", label: "Runs on the host", sandboxed: false, says: "runs on the host" },
};

const text = (value) => (typeof value === "string" ? value.replace(/\s+/g, " ").trim().slice(0, 300) : "");

/** Return whether OpenShell is involved: an agent is sandboxed, refused, or fell back to the host with a reason. */
function involved(agents) {
  return agents.some((agent) => agent.state === "sandbox" || agent.state === "refused" || text(agent.reason));
}

/** Return the icon look for a column whose stage runs ``subagent``, or null when the column shows no icon. */
export function describeColumn(summary, subagent) {
  const name = text(subagent);
  const agents = Array.isArray(summary?.agents)
    ? summary.agents.filter((agent) => agent && typeof agent === "object")
    : [];
  if (!name || !involved(agents)) return null;
  const agent = agents.find((item) => item.name === name);
  const reason = text(agent?.reason);
  const look = agent?.state === "sandbox" ? "sandbox"
    : agent?.state === "refused" ? "refused" : reason ? "fallback" : "host";
  const { says, ...view } = COLUMN_LOOKS[look];
  return { ...view, title: `The ${name} ${says}${reason ? ` (${reason})` : ""}.` };
}
