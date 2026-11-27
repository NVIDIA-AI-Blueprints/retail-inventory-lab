// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const metrics = require("../inventory_arena/services/api/static/metrics.js");

const staticDirectory = path.join(__dirname, "../inventory_arena/services/api/static");
const read = (name) => fs.readFileSync(path.join(staticDirectory, name), "utf8");
// The browser loads sandbox.js as a strict ES module. The tests run its text without the `export` keywords as a strict
// script, so that a strict-mode error fails them; one test imports the file itself, as a module.
const sandboxScript = `"use strict";\n${read("sandbox.js").replace(/\bexport\s+/g, "")}`;
const PARTS = ["toggle", "label", "panel", "headline", "agents", "checked"];
const settle = () => new Promise((resolve) => setImmediate(resolve));
// Copy into this realm so strict deep equality compares contents, not the prototypes of another realm's objects.
const plain = (value) => JSON.parse(JSON.stringify(value));

/** An element that records its listeners; `emit` calls them like the browser would. */
class FakeElement {
  constructor(page) {
    this.ownerDocument = page;
    this.hidden = false;
    this.dataset = {};
    this.attributes = new Map();
    this.listeners = new Map();
    this.children = [];
    this.textContent = "";
    this.title = "";
    this.writes = 0;
  }

  set innerHTML(value) { this.html = value; this.writes++; }

  get innerHTML() { return this.html ?? ""; }

  setAttribute(name, value) { this.attributes.set(name, String(value)); }

  addEventListener(type, listener) { this.listeners.set(type, listener); }

  contains(node) { return node === this || this.children.some((child) => child.contains(node)); }

  focus() { this.ownerDocument.activeElement = this; }

  emit(type, fields = {}) {
    this.listeners.get(type)?.({ type, ...fields });
  }
}

/** The indicator's markup as fake elements, on a page; `omit` leaves one part out, as in a stale page. */
function markup({ omit = null } = {}) {
  const page = new FakeElement(null);
  page.ownerDocument = page;
  const root = new FakeElement(page);
  root.hidden = true;
  const parts = Object.fromEntries(PARTS.filter((name) => name !== omit).map((name) => [name, new FakeElement(page)]));
  if (parts.panel) parts.panel.hidden = true;
  parts.toggle?.setAttribute("aria-expanded", "false");
  root.children = Object.values(parts);
  root.querySelector = (selector) => parts[/^\[data-sandbox-([a-z]+)\]$/.exec(selector)?.[1]] ?? null;
  return { page, root, parts, announcer: new FakeElement(page) };
}

/** The indicator attached to fake markup; `relativeTime` stands in for the Dashboard's clock. */
function harness({ omit = null, relativeTime = (value) => `at ${value}` } = {}) {
  const { page, root, parts, announcer } = markup({ omit });
  const context = vm.createContext({});
  vm.runInContext(sandboxScript, context);
  const indicator = context.attachSandboxIndicator({ root, announcer, escapeHtml: metrics.escapeHtml, relativeTime });
  const expanded = () => parts.toggle.attributes.get("aria-expanded");
  return { page, root, ...parts, announcer, indicator, context, expanded };
}

/** The panel's rows as one string each, by agent. */
const rowsOf = (html) => Object.fromEntries(
  html.split(/<li\b/).slice(1).map((row) => [/data-agent="([^"]*)"/.exec(row)[1], row]),
);

// The agents in the order Arena lists them, which is by name.
const AGENTS = {
  developer: { name: "developer", type: "acp", requested: "auto", state: "sandboxed", reason: null, gpus: "all" },
  evaluator: { name: "evaluator", type: "process", requested: null, state: "host", reason: null, gpus: null },
  judge: { name: "judge", type: "acp", requested: "auto", state: "sandboxed", reason: null, gpus: "all" },
};
const summary = (state, agents = AGENTS, extra = {}) => ({
  state, agents: Object.values(agents), checked_at: "2026-11-26T22:00:00Z", openshell_version: "0.1.8", ...extra,
});
const onHost = (agent, fields = {}) => ({ ...agent, state: "host", gpus: null, ...fields });
const fallback = (reason = "The OpenShell gateway is unreachable.") => summary("fallback", {
  ...AGENTS,
  developer: onHost(AGENTS.developer, { state: "fallback", reason }),
  judge: onHost(AGENTS.judge, { state: "fallback", reason }),
});
const refused = (reason = "No agent image is installed.") => summary("unavailable", {
  ...AGENTS,
  developer: onHost(AGENTS.developer, { state: "unavailable", reason }),
  judge: onHost(AGENTS.judge, { state: "unavailable", reason }),
});

test("an install without OpenShell, or with every agent on the host, shows nothing", () => {
  const view = harness();
  const hosts = { developer: onHost(AGENTS.developer), evaluator: AGENTS.evaluator, judge: onHost(AGENTS.judge) };
  const inputs = [summary("host", hosts), summary("checking"), summary("surprise"), summary(["fallback"]), summary(null), {}, []];
  for (const input of inputs) {
    view.indicator.update(input);
    assert.equal(view.root.hidden, true, JSON.stringify(input.state));
  }
  assert.equal(view.announcer.textContent, "");
  assert.equal(view.agents.writes, 0, "nothing is rendered for a hidden indicator");
});

test("an agent that reports a problem is shown even when the overall state shows nothing", () => {
  const look = (input) => {
    const view = harness();
    view.indicator.update(input);
    return view.root.hidden ? null : {
      tone: view.root.dataset.tone, state: view.root.dataset.state, label: view.label.textContent,
      announced: view.announcer.textContent,
    };
  };
  const problem = (state) => onHost(AGENTS.developer, { state, reason: "The OpenShell gateway is unreachable." });
  const agents = (developer, judge = onHost(AGENTS.judge)) => [developer, AGENTS.evaluator, judge];

  // An overall state that shows nothing of its own: host, checking, one this page does not know, or none.
  for (const state of ["host", "checking", "soon", "constructor", ["fallback"], undefined, null]) {
    const name = JSON.stringify(state) ?? "no state";
    const fell = look({ state, agents: agents(problem("fallback")) });
    assert.deepEqual(
      [fell?.tone, fell?.state, fell?.label], ["warning", "fallback", "Sandbox unavailable"], `${name}: a fallback`,
    );
    assert.match(fell.announced, /^Sandbox unavailable\. /, `${name}: is announced when it first appears`);
    const refusal = look({ state, agents: agents(problem("unavailable")) });
    assert.deepEqual([refusal?.tone, refusal?.state], ["danger", "unavailable"], `${name}: a refusal`);
    const worst = look({ state, agents: agents(problem("fallback"), problem("unavailable")) });
    assert.deepEqual([worst?.tone, worst?.state], ["danger", "unavailable"], `${name}: the worst of them`);

    // What a host summary legitimately holds is not a problem: agents on the host, sandboxed, or in an unknown state.
    for (const quiet of ["host", "sandboxed", "checking", "soon"]) {
      const developer = onHost(AGENTS.developer, { state: quiet });
      assert.equal(look({ state, agents: agents(developer) }), null, `${name}: ${quiet}`);
    }
    // The evaluator is on the host by design and never raises the look, whatever its row says.
    const evaluator = (row) => ({ state, agents: [onHost(AGENTS.developer), row, onHost(AGENTS.judge)] });
    for (const reported of ["fallback", "unavailable"]) {
      assert.equal(look(evaluator({ ...AGENTS.evaluator, state: reported })), null, `${name}: evaluator ${reported}`);
    }
  }

  // Once shown, the indicator follows the summary: a recovery to the host hides it again.
  const view = harness();
  view.indicator.update({ state: "host", agents: agents(problem("fallback")) });
  assert.equal(view.root.hidden, false);
  view.indicator.update({ state: "host", agents: agents(onHost(AGENTS.developer)) });
  assert.equal(view.root.hidden, true);
});

test("sandboxed agents show a calm indicator with each agent's mode, GPUs, and the evaluator's host", () => {
  const view = harness();
  view.indicator.update(summary("sandboxed"));

  assert.equal(view.root.hidden, false);
  assert.deepEqual({ ...view.root.dataset }, { tone: "success", state: "sandboxed" });
  assert.equal(view.label.textContent, "Sandboxed");
  assert.equal(view.headline.textContent, "Agents run in OpenShell sandboxes.");
  assert.equal(view.toggle.title, "Developer: OpenShell sandbox · Evaluator: Host · Judge: OpenShell sandbox");
  assert.match(view.agents.innerHTML, /data-agent="developer" data-state="sandboxed"[\s\S]*OpenShell sandbox · All GPUs/);
  assert.match(view.agents.innerHTML, /data-agent="evaluator" data-state="host"[\s\S]*Evaluation always runs on the host\./);
  assert.equal(view.announcer.textContent, "", "a healthy sandbox is not announced when it first appears");
  const rows = [...view.agents.innerHTML.matchAll(/data-agent="([^"]*)"/g)].map(([, name]) => name);
  assert.deepEqual(rows, ["developer", "evaluator", "judge"], "rows keep the order Arena sends");
});

test("only the evaluation row says that evaluation runs on the host, in every look and whatever the row is named", () => {
  const note = /Evaluation always runs on the host\./;
  const inputs = {
    sandboxed: summary("sandboxed"),
    partial: summary("partial", { ...AGENTS, judge: onHost(AGENTS.judge) }),
    fallback: fallback(),
    unavailable: refused(),
  };
  for (const [name, input] of Object.entries(inputs)) {
    const view = harness();
    view.indicator.update(input);
    const rows = rowsOf(view.agents.innerHTML);
    assert.deepEqual(Object.keys(rows), ["developer", "evaluator", "judge"], name);
    assert.match(rows.evaluator, note, name);
    assert.doesNotMatch(rows.developer, note, `${name}: developer`);
    assert.doesNotMatch(rows.judge, note, `${name}: judge`);
  }

  // The type decides, not the name: an agent called evaluator that is not the process backend has no such note.
  const view = harness();
  view.indicator.update(summary("sandboxed", {
    evaluator: { ...AGENTS.evaluator, type: "acp", state: "sandboxed" },
    scorer: { ...AGENTS.evaluator, name: "scorer" },
  }));
  const rows = rowsOf(view.agents.innerHTML);
  assert.doesNotMatch(rows.evaluator, note);
  assert.match(rows.scorer, note);
});

test("a reason that Arena gives for the evaluation row does not replace the note that evaluation runs on the host", () => {
  const view = harness();
  view.indicator.update(summary("sandboxed", {
    ...AGENTS, evaluator: { ...AGENTS.evaluator, reason: "Candidates are not isolated.  <b>here</b>" },
  }));
  const row = rowsOf(view.agents.innerHTML).evaluator;
  assert.match(
    row,
    /Candidates are not isolated\. &lt;b&gt;here&lt;\/b&gt; Evaluation always runs on the host\.</,
    "the reason, then the note",
  );
  assert.doesNotMatch(row, /<b>/);

  // Any other agent's reason is its own and carries no note.
  view.indicator.update(fallback("Gateway down."));
  const rows = rowsOf(view.agents.innerHTML);
  assert.match(rows.developer, />Gateway down\.</);
  assert.doesNotMatch(rows.developer, /Evaluation always runs/);
  assert.match(rows.evaluator, />Evaluation always runs on the host\.</, "and a row with no reason has just the note");
});

test("some agents on the host read as partly sandboxed, which is a warning and is announced", () => {
  const view = harness();
  view.indicator.update(summary("partial", { ...AGENTS, judge: onHost(AGENTS.judge) }));
  assert.equal(view.root.hidden, false);
  assert.equal(view.label.textContent, "Partly sandboxed");
  assert.deepEqual({ ...view.root.dataset }, { tone: "warning", state: "partial" });
  assert.match(view.headline.textContent, /rest run on the host without a sandbox/);
  assert.match(view.agents.innerHTML, /data-agent="judge" data-state="host"[\s\S]*>Host</);
  assert.match(view.announcer.textContent, /^Partly sandboxed\. Some agents run in OpenShell sandboxes/);
});

test("an overall state that its agents contradict is never calmer than the worst of them", () => {
  const look = (input) => {
    const view = harness();
    view.indicator.update(input);
    return {
      tone: view.root.dataset.tone, state: view.root.dataset.state, label: view.label.textContent,
      headline: view.headline.textContent, announced: view.announcer.textContent,
    };
  };
  const gateway = "The OpenShell gateway is unreachable.";

  // Sandboxed overall, but the judge fell back: a warning about some agents, not a calm green dot.
  const fell = look(summary("sandboxed", { ...AGENTS, judge: onHost(AGENTS.judge, { state: "fallback", reason: gateway }) }));
  assert.deepEqual([fell.tone, fell.state, fell.label], ["warning", "fallback", "Sandbox unavailable"]);
  assert.match(fell.headline, /^OpenShell is installed but unusable, so some agents run on the host without a sandbox\.$/);
  assert.match(fell.announced, /^Sandbox unavailable\./, "and the warning is announced when it first appears");

  // An agent on the host, or in a state this page does not know, under a sandboxed overall state.
  for (const state of ["host", "soon"]) {
    const odd = look(summary("sandboxed", { ...AGENTS, judge: onHost(AGENTS.judge, { state }) }));
    assert.deepEqual([odd.tone, odd.state, odd.label], ["warning", "partial", "Partly sandboxed"], state);
  }

  // A refused agent under a sandboxed or a fallback overall state is a danger.
  const refusedJudge = onHost(AGENTS.judge, { state: "unavailable", reason: "No agent image is installed." });
  const danger = look(summary("sandboxed", { ...AGENTS, judge: refusedJudge }));
  assert.deepEqual([danger.tone, danger.state, danger.label], ["danger", "unavailable", "Sandbox required"]);
  assert.match(danger.headline, /so some agent runs are refused\.$/);
  const worse = look(summary("fallback", { ...AGENTS, developer: onHost(AGENTS.developer, { state: "fallback" }), judge: refusedJudge }));
  assert.deepEqual([worse.tone, worse.state], ["danger", "unavailable"]);

  // When only some agents fell back, the headline does not claim that all of them did.
  const some = look(summary("fallback", { ...AGENTS, judge: onHost(AGENTS.judge, { state: "fallback", reason: gateway }) }));
  assert.deepEqual([some.tone, some.state], ["warning", "fallback"]);
  assert.match(some.headline, /so some agents run on the host/);
  assert.match(look(fallback()).headline, /so agents run on the host without a sandbox\.$/, "all of them: no qualifier");
  assert.match(look(refused()).headline, /so agent runs are refused\.$/);

  // The evaluator is on the host by design and never raises the look; with no agent listed there is nothing to contradict.
  assert.equal(look(summary("sandboxed")).tone, "success");
  assert.equal(look({ state: "sandboxed", agents: [] }).tone, "success");
  assert.equal(look({ state: "sandboxed" }).state, "sandboxed");
  // The overall state is never lowered: a refusal stays a refusal even when the rows look healthy.
  assert.equal(look(summary("unavailable")).tone, "danger");
});

test("the requested mode is informational: it changes nothing that is shown", () => {
  const render = (requested) => {
    const view = harness();
    const agents = fallback().agents.map(({ requested: _, ...agent }) => (
      requested === undefined ? agent : { ...agent, requested }
    ));
    view.indicator.update({ ...fallback(), agents });
    return [view.label.textContent, view.toggle.title, view.agents.innerHTML];
  };
  const expected = render(undefined);
  for (const requested of ["auto", "host", "openshell", null]) {
    assert.deepEqual(render(requested), expected, String(requested));
  }
});

test("GPU counts read naturally and only sandboxed agents list them", () => {
  const { describeAgent } = harness().context;
  assert.equal(describeAgent({ name: "developer", state: "sandboxed", gpus: 1 }).gpus, "1 GPU");
  assert.equal(describeAgent({ name: "developer", state: "sandboxed", gpus: 4 }).gpus, "4 GPUs");
  assert.equal(describeAgent({ name: "developer", state: "sandboxed", gpus: "all" }).gpus, "All GPUs");
  assert.equal(describeAgent({ name: "developer", state: "sandboxed", gpus: "none" }).gpus, "No GPUs");
  assert.equal(describeAgent({ name: "developer", state: "fallback", gpus: "all" }).gpus, "");
  for (const odd of [0, -1, 1.5, "some", null, undefined]) {
    assert.equal(describeAgent({ name: "developer", state: "sandboxed", gpus: odd }).gpus, "", String(odd));
  }
});

const DIGEST = "0123456789abcdef".repeat(4);
const IMAGE = `registry.example.com/arena/agent@sha256:${DIGEST}`;

test("a sandboxed agent's row names its image and gateway, with the full reference on hover", () => {
  const view = harness();
  view.indicator.update(summary("sandboxed", {
    ...AGENTS,
    developer: { ...AGENTS.developer, image: IMAGE, gateway: "openshell" },
    judge: { ...AGENTS.judge, image: "registry.example.com/arena/agent:1.2", gateway: null },
  }));
  const rows = rowsOf(view.agents.innerHTML);

  // A digest is cut to twelve characters on the line, and the reference is whole in the hover text.
  const shown = "Image registry.example.com/arena/agent@sha256:0123456789ab… · Gateway openshell";
  const full = `Image ${IMAGE} · Gateway openshell`;
  assert.ok(rows.developer.includes(`<span class="sandbox-agent__detail" data-sandbox-identity title="${full}">${shown}</span>`));
  // A gateway Arena does not name is OpenShell's default, and a line that loses nothing needs no hover text.
  assert.ok(rows.judge.includes(
    '<span class="sandbox-agent__detail" data-sandbox-identity>Image registry.example.com/arena/agent:1.2 · Gateway default</span>',
  ));
  assert.doesNotMatch(rows.evaluator, /data-sandbox-identity|Image|Gateway/, "evaluation runs in no sandbox");
  // The mode and the GPUs stay on their own line, and the image does not enter the hover text of the button.
  assert.match(rows.developer, /sandbox-agent__mode">OpenShell sandbox · All GPUs</);
  assert.equal(view.toggle.title, "Developer: OpenShell sandbox · Evaluator: Host · Judge: OpenShell sandbox");
});

test("image and gateway are for sandboxed rows that report them, bounded, and ignored when they are not text", () => {
  const { describeAgent } = harness().context;
  const identity = (fields) => describeAgent({ name: "developer", state: "sandboxed", ...fields }).identity;
  assert.equal(identity({ image: "agent:1", gateway: "openshell" }), "Image agent:1 · Gateway openshell");
  assert.equal(identity({ gateway: "openshell" }), "Gateway openshell", "a gateway alone");
  assert.equal(identity({ image: "agent:1" }), "Image agent:1 · Gateway default");
  assert.equal(identity({ image: null, gateway: null }), "", "an Arena that reports neither shows no line");
  assert.equal(identity({}), "");
  assert.equal(identity({ image: 5, gateway: { name: "x" } }), "", "values that are not text are ignored");
  assert.equal(identity({ image: "  agent:1 \n\t ", gateway: "  " }), "Image agent:1 · Gateway default", "one clean line");
  const bounded = describeAgent({ name: "developer", state: "sandboxed", image: "x".repeat(400), gateway: "g".repeat(400) });
  assert.ok(bounded.identity.length <= 300 && bounded.identityTitle.length <= 300, "the whole line is bounded");
  assert.ok(bounded.identity.endsWith("…"));
  assert.match(identity({ image: `repo/agent@sha256:${"a".repeat(12)}` }), /@sha256:a{12} · /, "a short digest is whole");

  // The hover text is the same line with the whole digest, only when the line cut one.
  const described = (fields) => describeAgent({ name: "developer", state: "sandboxed", ...fields });
  assert.equal(described({ image: IMAGE }).identityTitle, `Image ${IMAGE} · Gateway default`);
  assert.equal(described({ image: "agent:1" }).identityTitle, "");

  // Only a sandboxed agent runs in an image, so no other row names one, even if Arena sent it.
  for (const state of ["host", "fallback", "unavailable", "soon"]) {
    const row = describeAgent({ name: "developer", state, image: "agent:1", gateway: "openshell" });
    assert.deepEqual([row.identity, row.identityTitle], ["", ""], state);
  }
});

test("a hostile image or gateway is escaped in the line and in the hover text", () => {
  const view = harness();
  const hostile = '"><img src=x onerror=alert(1)>';
  view.indicator.update(summary("sandboxed", {
    ...AGENTS, developer: { ...AGENTS.developer, image: `${hostile}@sha256:${DIGEST}`, gateway: hostile },
  }));
  const row = rowsOf(view.agents.innerHTML).developer;
  assert.doesNotMatch(row, /<img/);
  assert.match(row, /title="Image &quot;&gt;&lt;img src=x onerror=alert\(1\)&gt;@sha256:0123456789abcdef/);
  assert.match(row, /data-sandbox-identity title="[^"]*">Image &quot;&gt;&lt;img/);
  assert.equal([...row.matchAll(/ title="/g)].length, 1, "the hover text stays inside its attribute");
});

test("a fallback to the host is a warning that is announced, explained, bounded, and escaped", () => {
  const view = harness();
  view.indicator.update(fallback(`<img src=x onerror=alert(1)>\n  gateway   unreachable ${"x".repeat(400)}`));

  assert.deepEqual({ ...view.root.dataset }, { tone: "warning", state: "fallback" });
  assert.equal(view.label.textContent, "Sandbox unavailable");
  assert.equal(view.headline.textContent, "OpenShell is installed but unusable, so agents run on the host without a sandbox.");
  assert.equal(view.toggle.title, "Developer: Host, no sandbox · Evaluator: Host · Judge: Host, no sandbox");
  assert.match(view.announcer.textContent, /^Sandbox unavailable\. OpenShell is installed but unusable/);
  assert.match(view.agents.innerHTML, /data-agent="judge" data-state="fallback"[\s\S]*Host, no sandbox/);
  assert.match(view.agents.innerHTML, /&lt;img src=x onerror=alert\(1\)&gt; gateway unreachable x+…/);
  assert.doesNotMatch(view.agents.innerHTML, /<img/);
  const reason = /sandbox-agent__detail">([^<]*)</.exec(view.agents.innerHTML.split('data-agent="judge"')[1])[1];
  assert.ok(reason.length <= 300 + 20, "the reason is cut to one short line");
});

test("a required sandbox that is unavailable is a danger and says runs are refused", () => {
  const view = harness();
  view.indicator.update(refused());

  assert.deepEqual({ ...view.root.dataset }, { tone: "danger", state: "unavailable" });
  assert.equal(view.label.textContent, "Sandbox required");
  assert.match(view.headline.textContent, /\(openshell: true\) but unavailable, so agent runs are refused/);
  assert.match(view.agents.innerHTML, /data-state="unavailable"[\s\S]*Runs refused[\s\S]*No agent image is installed\./);
  assert.match(view.announcer.textContent, /^Sandbox required\./);
});

test("every string from Arena is escaped, and a state this page does not know is not called the host", () => {
  const view = harness();
  view.indicator.update(summary("sandboxed", {
    odd: { name: `"><script>alert(1)</script>`, type: "acp", state: "<b>soon</b>", gpus: "all", reason: "<i>why</i>" },
  }, { openshell_version: "<u>1</u>", checked_at: "2026-11-26T22:00:00Z" }));

  assert.doesNotMatch(view.agents.innerHTML, /<(script|b|i|u)\b/);
  assert.match(view.agents.innerHTML, /data-agent="&quot;&gt;&lt;script&gt;[^"]*&lt;\/script&gt;" data-state="unknown"/);
  assert.match(view.agents.innerHTML, /Unknown<\/span>/);
  assert.doesNotMatch(view.agents.innerHTML, /Host/);
  assert.match(view.agents.innerHTML, /&lt;i&gt;why&lt;\/i&gt;/);
  assert.doesNotMatch(view.agents.innerHTML, /All GPUs/, "GPUs are listed for sandboxed agents only");
  // Text set through textContent is not parsed as markup, so the version needs no escaping of its own.
  view.toggle.emit("click");
  assert.equal(view.checked.textContent, "Checked at 2026-11-26T22:00:00Z · OpenShell <u>1</u>");
});

// Keys that every plain object inherits. A state is looked up in tables by name, so a state called one of these must be
// an unknown state and not the inherited property it names.
const INHERITED = ["constructor", "toString", "valueOf", "hasOwnProperty", "isPrototypeOf", "__proto__"];

test("a state named like an inherited property is an unknown state, as the overall state and as an agent's", () => {
  const { describeAgent, describeSandbox } = harness().context;
  for (const key of INHERITED) {
    // The overall state shows nothing, with agents that are sandboxed or none.
    assert.equal(describeSandbox({ state: key, agents: [] }), null, `overall ${key}`);
    assert.equal(describeSandbox(summary(key)), null, `overall ${key}, with sandboxed agents`);
    // An agent's state reads as Unknown, not as the table entry or property that it names.
    const row = describeAgent({ name: "developer", state: key });
    assert.deepEqual([row.state, row.mode], ["unknown", "Unknown"], `agent ${key}`);
    // Nor does it look like a problem to report under a summary that shows nothing.
    const under = { state: "host", agents: [{ name: "developer", state: key }] };
    assert.equal(describeSandbox(under), null, `${key} under host`);
  }

  // In the panel, and through JSON as Arena's answer arrives, where "__proto__" is an ordinary own property.
  const view = harness();
  view.indicator.update(summary("sandboxed", { ...AGENTS, judge: { ...AGENTS.judge, state: "toString" } }));
  assert.match(rowsOf(view.agents.innerHTML).judge, /data-state="unknown"[\s\S]*>Unknown</);
  assert.doesNotMatch(view.agents.innerHTML, /native code|function|\[object/);
  const parsed = JSON.parse('{"state":"__proto__","agents":[{"name":"developer","state":"__proto__"}]}');
  assert.equal(describeSandbox(parsed), null);
});

test("the row renderer escapes every field it is given, whatever produced it", () => {
  const { renderSandboxAgents } = harness().context;
  const hostile = '"><svg onload=x>';
  const html = renderSandboxAgents(
    [{
      key: hostile, name: hostile, state: hostile, mode: hostile, gpus: hostile, detail: hostile,
      identity: hostile, identityTitle: hostile,
    }],
    metrics.escapeHtml,
  );
  assert.doesNotMatch(html, /<svg/);
  assert.equal(html.split("&quot;&gt;&lt;svg onload=x&gt;").length - 1, 8, "all eight fields are escaped");
  assert.equal(renderSandboxAgents([], metrics.escapeHtml), "");
});

test("a change is announced once, and a refresh that brings nothing new leaves the panel alone", () => {
  const view = harness();
  view.indicator.update(summary("sandboxed"));
  assert.equal(view.announcer.textContent, "");

  view.indicator.update(fallback());
  assert.match(view.announcer.textContent, /^Sandbox unavailable\./);
  const writes = view.agents.writes;
  view.announcer.textContent = "";
  view.indicator.update(fallback());
  assert.equal(view.agents.writes, writes, "an identical summary is not rendered again");
  assert.equal(view.announcer.textContent, "", "and is not announced again");

  view.indicator.update(summary("sandboxed"));
  assert.match(view.announcer.textContent, /^Sandboxed\. Agents run in OpenShell sandboxes\./, "recovery is announced");

  view.indicator.update(summary("host"));
  assert.equal(view.root.hidden, true);
  assert.equal(view.announcer.textContent, "", "a hidden indicator leaves nothing to repeat");
  view.indicator.update(summary("sandboxed"));
  assert.equal(view.root.hidden, false);
  assert.equal(view.announcer.textContent, "", "a healthy sandbox that reappears from nothing is not announced");
  view.indicator.update(summary("host"));
  view.indicator.update(fallback());
  assert.match(view.announcer.textContent, /^Sandbox unavailable\./, "a warning is announced even when it first appears");
});

test("only a change of state is announced, not a new reason, check time, or version", () => {
  const view = harness();
  view.indicator.update(fallback());
  assert.match(view.announcer.textContent, /^Sandbox unavailable\./);
  view.announcer.textContent = "";

  view.indicator.update({ ...fallback(), checked_at: "2026-11-26T23:00:00Z" });
  view.indicator.update(fallback("The OpenShell gateway is not running."));
  view.indicator.update({ ...fallback("No agent image is installed."), openshell_version: "0.1.9" });
  assert.match(view.agents.innerHTML, /No agent image is installed/, "the new reason was shown");
  assert.equal(view.announcer.textContent, "", "and nothing was announced for it");

  view.indicator.update(refused());
  assert.match(view.announcer.textContent, /^Sandbox required\./, "a change of state still is");
});

test("a summary that differs only by its check time leaves the rows alone, and the footer stays current", () => {
  let age = "5 minutes ago";
  const view = harness({ relativeTime: () => age });
  view.indicator.update(fallback());
  view.toggle.emit("click");
  assert.equal(view.checked.textContent, "Checked 5 minutes ago · OpenShell 0.1.8");
  const writes = view.agents.writes;

  // The same summary again, long after the panel was opened: the age moves on, the rows are not written again.
  age = "10 minutes ago";
  view.indicator.update(fallback());
  assert.equal(view.checked.textContent, "Checked 10 minutes ago · OpenShell 0.1.8");
  assert.equal(view.agents.writes, writes, "an identical summary does not touch the rows");

  // A re-check that changed only when it ran and which version answered.
  age = "1 minute ago";
  view.indicator.update({ ...fallback(), checked_at: "2026-11-26T22:30:00Z", openshell_version: "0.1.9" });
  assert.equal(view.checked.textContent, "Checked 1 minute ago · OpenShell 0.1.9");
  assert.equal(view.agents.writes, writes, "a new check time does not rewrite the rows, or drop a reader's selection");

  // A closed panel shows the newest time when it opens.
  view.toggle.emit("click");
  age = "2 minutes ago";
  view.indicator.update({ ...fallback(), checked_at: "2026-11-26T22:31:00Z" });
  assert.equal(view.agents.writes, writes);
  view.toggle.emit("click");
  assert.equal(view.checked.textContent, "Checked 2 minutes ago · OpenShell 0.1.8");

  // Anything that is shown still rewrites the rows.
  view.indicator.update(fallback("The OpenShell gateway is not running."));
  assert.equal(view.agents.writes, writes + 1);
});

test("a page without the indicator's markup, or an odd summary, never breaks the Dashboard", () => {
  const { context } = harness();
  const inert = context.attachSandboxIndicator({
    root: null, announcer: null, escapeHtml: metrics.escapeHtml, relativeTime: String,
  });
  assert.equal(inert.update(fallback()), undefined);

  // A page whose markup lacks a part is as stale as one without it.
  for (const omit of PARTS) {
    const stale = harness({ omit });
    assert.equal(stale.indicator.update(fallback()), undefined, omit);
    assert.equal(stale.root.hidden, true, `${omit}: the indicator stays hidden`);
  }

  const view = harness();
  view.indicator.update({ state: "fallback", agents: "oops" });
  assert.equal(view.root.hidden, false);
  assert.equal(view.toggle.title, "Agent sandbox details", "without agents the button keeps its generic hover text");
  view.indicator.update({ state: "fallback", agents: [null, 3, { name: "judge", state: "fallback" }] });
  assert.equal(view.toggle.title, "Judge: Host, no sandbox");
  view.indicator.update({
    state: "fallback", agents: [{ name: "judge", state: "fallback" }], checked_at: "not a date", openshell_version: 8,
  });
  view.toggle.emit("click");
  assert.equal(view.panel.hidden, false, "an unreadable time does not stop the panel from opening");
  assert.equal(view.checked.textContent, "");
});

test("whatever JSON value Arena sends in a field, the indicator updates without throwing", () => {
  // A JSON object can name a `toString` that is not a function, and coercing it to text throws, so no value from Arena
  // may be coerced. One that throws would leave the previous look on screen, with a warning missing.
  const odd = [
    null, true, 0, 7, -1.5, 1e308, "", "text", "x".repeat(1000), [], ["a"], [[]], {}, { toString: 1 }, { valueOf: 1 },
    { toString: null, valueOf: null }, { name: "n" }, [{ toString: 1 }],
  ];
  const label = (value) => JSON.stringify(value).slice(0, 40);
  const view = harness();
  const show = (input, why) => {
    assert.doesNotThrow(() => view.indicator.update(input), why);
    view.toggle.emit("click");
    view.toggle.emit("click");
  };
  const row = (fields) => ({
    name: "developer", type: "acp", requested: "auto", state: "fallback", reason: "Down.", ...fields,
  });
  for (const value of odd) {
    for (const field of ["name", "type", "requested", "state", "gpus", "image", "gateway", "reason_code", "reason"]) {
      for (const overall of ["sandboxed", "fallback", "host"]) {
        const why = `${overall}, agent ${field}: ${label(value)}`;
        show({ state: overall, agents: [row({ [field]: value }), AGENTS.judge] }, why);
        show({ state: overall, agents: [row({ [field]: value, state: "sandboxed" }), AGENTS.judge] }, `${why}, sandboxed`);
      }
    }
    for (const field of ["state", "openshell_version", "checked_at", "agents"]) {
      show({ ...fallback(), [field]: value }, `summary ${field}: ${label(value)}`);
    }
    show({ state: "fallback", agents: [value] }, `an agent entry: ${label(value)}`);
    show(value, `the summary itself: ${label(value)}`);
  }

  // What the page does show of such a value is bounded text, never a coerced one.
  view.indicator.update({ state: "fallback", agents: [row({ name: { toString: 1 } }), row({ name: "judge" })] });
  assert.equal(view.root.hidden, false, "the warning is still shown");
  assert.equal(view.root.dataset.tone, "warning");
  assert.deepEqual(Object.keys(rowsOf(view.agents.innerHTML)), ["", "judge"], "an unreadable name is no name");
  const long = harness();
  long.indicator.update({
    ...fallback(), agents: [row({ name: "n".repeat(500) })], openshell_version: "v".repeat(500),
  });
  long.toggle.emit("click");
  assert.ok(long.checked.textContent.length < 400, "the version is bounded to one short line");
  assert.ok(/data-agent="n+…"/.test(long.agents.innerHTML), "and so is a name");
});

test("a summary that cannot be read keeps what is shown, and one that says host hides it", () => {
  const view = harness();
  view.indicator.update(fallback());
  view.indicator.update(null);
  view.indicator.update(undefined);
  assert.equal(view.root.hidden, false);
  assert.equal(view.root.dataset.tone, "warning");

  // What the Dashboard makes of a 404: an Arena that cannot report is an Arena with nothing to show.
  view.toggle.emit("click");
  view.indicator.update({ state: "host" });
  assert.deepEqual([view.root.hidden, view.panel.hidden, view.expanded()], [true, true, "false"]);
});

test("the panel is a disclosure that Escape, an outside click, and tabbing away close", () => {
  const view = harness();
  view.indicator.update(fallback());
  assert.equal(view.panel.hidden, true);
  assert.equal(view.expanded(), "false");

  view.toggle.emit("click");
  assert.equal(view.panel.hidden, false);
  assert.equal(view.expanded(), "true");
  assert.equal(view.checked.textContent, "Checked at 2026-11-26T22:00:00Z · OpenShell 0.1.8");

  view.toggle.emit("click");
  assert.equal(view.panel.hidden, true);
  assert.equal(view.expanded(), "false");

  // A click that did not focus the button, as in Safari, leaves focus elsewhere; Escape still closes the panel.
  view.toggle.emit("click");
  view.page.activeElement = null;
  view.page.emit("keydown", { key: "Escape" });
  assert.deepEqual([view.panel.hidden, view.expanded(), view.page.activeElement], [true, "false", null]);

  view.toggle.emit("click");
  view.page.activeElement = view.panel;
  view.page.emit("keydown", { key: "Enter" });
  assert.equal(view.panel.hidden, false, "other keys leave it open");
  view.page.emit("keydown", { key: "Escape" });
  assert.deepEqual([view.panel.hidden, view.expanded()], [true, "false"]);
  assert.equal(view.page.activeElement, view.toggle, "focus inside the panel returns to the button");
  view.page.activeElement = view.label;
  view.page.emit("keydown", { key: "Escape" });
  assert.equal(view.page.activeElement, view.label, "a closed panel leaves Escape and focus alone");

  view.toggle.emit("click");
  view.page.emit("pointerdown", { target: view.panel });
  assert.equal(view.panel.hidden, false, "a click inside keeps it open");
  view.root.emit("focusout", { relatedTarget: view.panel });
  assert.equal(view.panel.hidden, false, "moving focus inside keeps it open");
  view.root.emit("focusout", { relatedTarget: null });
  assert.equal(view.panel.hidden, false, "leaving the window keeps it open");
  view.page.emit("pointerdown", { target: {} });
  assert.equal(view.panel.hidden, true, "a click outside closes it");

  view.toggle.emit("click");
  view.root.emit("focusout", { relatedTarget: {} });
  assert.equal(view.panel.hidden, true, "tabbing to another control closes it");
});

test("an open panel follows a new summary, and hiding the indicator closes it", () => {
  const view = harness();
  view.indicator.update(fallback());
  view.toggle.emit("click");
  view.indicator.update(fallback("The OpenShell gateway is not running."));
  assert.equal(view.panel.hidden, false, "a change to the reason keeps the panel open");
  assert.match(view.agents.innerHTML, /gateway is not running/);
  view.indicator.update({ ...fallback(), checked_at: "2026-11-26T23:00:00Z" });
  assert.equal(view.checked.textContent, "Checked at 2026-11-26T23:00:00Z · OpenShell 0.1.8");

  view.indicator.update(summary("host"));
  assert.deepEqual([view.root.hidden, view.panel.hidden, view.expanded()], [true, true, "false"]);
  view.toggle.emit("click");
  assert.equal(view.panel.hidden, true, "a hidden indicator cannot be opened");
});

test("sandbox.js is a module that the browser can link, and it exports what the Dashboard imports", async () => {
  // The other tests run a copy of the text without its `export` keywords, so only a real import proves that the
  // browser can load the file: a missing export or a module-only syntax error would stop the whole Dashboard script.
  const loaded = await import(`data:text/javascript;charset=utf-8,${encodeURIComponent(read("sandbox.js"))}`);
  assert.deepEqual(
    Object.keys(loaded).sort(),
    ["attachSandboxIndicator", "describeAgent", "describeSandbox", "renderSandboxAgents"],
  );
  const imported = /import \{([^}]*)\} from "\.\/sandbox\.js";/.exec(read("dashboard.js"))[1]
    .split(",").map((name) => name.trim()).filter(Boolean);
  assert.ok(imported.length > 0);
  for (const name of imported) assert.equal(typeof loaded[name], "function", `${name} is exported`);
  assert.equal(loaded.describeSandbox(summary("sandboxed")).label, "Sandboxed");
});

test("dashboard.js compiles as a whole, as the browser's module compiler reads it", () => {
  // Every other test runs a slice of dashboard.js or reads its text, so a syntax error elsewhere in it, such as a
  // missing comma in a literal or a stray brace, would blank the whole Dashboard and go unseen. This compiles the file
  // without running it, as a strict script: it has no top-level await or exports, and its imports and import.meta are
  // set aside.
  const source = read("dashboard.js").replace(/^import .*$/gm, "").replace(/\bimport\.meta\b/g, "({})");
  assert.doesNotThrow(() => new vm.Script(`"use strict";\n${source}`, { filename: "dashboard.js" }));
  // The same check fails on a file with a fault, so it is known to be able to.
  assert.throws(() => new vm.Script(`"use strict";\n${source}\n}`), SyntaxError);
});

/** The markup of the element that starts at `needle`, through its matching closing tag. */
function elementAt(html, needle) {
  const start = html.indexOf(needle);
  assert.ok(start >= 0, `${needle} is in the page`);
  const tags = /<(\/?)div\b/g;
  tags.lastIndex = start;
  let depth = 0;
  for (let tag = tags.exec(html); tag; tag = tags.exec(html)) {
    depth += tag[1] ? -1 : 1;
    if (depth === 0) return html.slice(start, html.indexOf(">", tag.index) + 1);
  }
  throw new assert.AssertionError({ message: `${needle} is closed` });
}

test("the page markup carries every part the indicator reads, and starts hidden and closed", () => {
  const html = read("index.html");
  const block = elementAt(html, '<div id="sandbox-indicator"');
  assert.match(block, /^<div id="sandbox-indicator" class="sandbox-indicator" data-tone="success" hidden>/);
  for (const part of PARTS) {
    assert.equal(block.split(`data-sandbox-${part}`).length - 1, 1, `data-sandbox-${part} appears once`);
  }
  const button = /<button[^>]*>/.exec(block)[0];
  for (const attribute of ['type="button"', 'aria-expanded="false"', 'aria-controls="sandbox-panel"', "data-sandbox-toggle"]) {
    assert.ok(button.includes(attribute), `the button has ${attribute}`);
  }
  const panel = /<div id="sandbox-panel"[^>]*>/.exec(block)[0];
  for (const attribute of ['role="group"', 'aria-labelledby="sandbox-headline"', " hidden", "data-sandbox-panel"]) {
    assert.ok(panel.includes(attribute), `the panel has ${attribute}`);
  }
  assert.match(block, /<p id="sandbox-headline"[^>]*data-sandbox-headline/);
  assert.match(block, /<ul[^>]*role="list"[^>]*aria-label="Agent execution"[^>]*data-sandbox-agents/);
  for (const id of ["sandbox-indicator", "sandbox-panel", "sandbox-headline", "sandbox-announcer"]) {
    assert.equal(html.split(`id="${id}"`).length - 1, 1, `${id} is unique`);
  }
  // The announcer lives outside the hidden indicator so that it is still in the accessibility tree when it speaks.
  assert.match(html, /<span id="sandbox-announcer" class="sr-only" role="status" aria-live="polite"><\/span>/);
  assert.ok(!block.includes("sandbox-announcer"));
  assert.ok(html.indexOf('id="sandbox-announcer"') > html.indexOf(block) + block.length);
  // It sits left of the Live indicator, in the same header group.
  assert.ok(html.indexOf('id="sandbox-indicator"') < html.indexOf('id="connection-dot"'));
  assert.ok(html.indexOf('id="sandbox-indicator"') > html.indexOf('<div class="ml-auto flex items-center gap-3">'));
});

test("the tones have light and dark tokens, and a warning is not color alone", () => {
  const html = read("index.html");
  for (const tone of ["warning", "danger"]) {
    assert.match(html, new RegExp(`\\n\\s+\\.sandbox-indicator\\[data-tone="${tone}"\\] \\{`), `${tone} light tokens`);
    assert.match(html, new RegExp(`\\.dark \\.sandbox-indicator\\[data-tone="${tone}"\\] \\{`), `${tone} dark tokens`);
  }
  assert.match(html, /\.dark \.sandbox-indicator \{ --sandbox-text/);
  assert.match(html, /\.dark \.sandbox-indicator__panel \{/);
  const shape = /\.sandbox-indicator:is\(\[data-tone="warning"\], \[data-tone="danger"\]\) \.sandbox-indicator__dot \{[^}]*\}/;
  assert.match(html.match(shape)?.[0] ?? "", /clip-path: polygon/);
});

/** WCAG contrast of two opaque colors, as [r, g, b] with channels from 0 to 255. */
function contrast(first, second) {
  const luminance = (rgb) => rgb.reduce((sum, channel, index) => {
    const value = channel / 255;
    return sum + [0.2126, 0.7152, 0.0722][index] * (value <= 0.03928 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4);
  }, 0);
  const [lighter, darker] = [luminance(first), luminance(second)].sort((a, b) => b - a);
  return (lighter + 0.05) / (darker + 0.05);
}

/** A color the indicator's rules use, as [r, g, b, alpha]: #rgb, #rrggbb, transparent, or rgb(r g b / alpha). */
function parseColor(text) {
  if (text === "transparent") return [0, 0, 0, 0];
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(text);
  if (hex) {
    const digits = hex[1].length === 3 ? [...hex[1]].map((digit) => digit + digit).join("") : hex[1];
    return [0, 2, 4].map((at) => parseInt(digits.slice(at, at + 2), 16)).concat(1);
  }
  const rgb = /^rgb\((\d+) (\d+) (\d+)(?: \/ ([\d.]+))?\)$/.exec(text);
  assert.ok(rgb, `${text} is a color this test reads`);
  return [Number(rgb[1]), Number(rgb[2]), Number(rgb[3]), rgb[4] === undefined ? 1 : Number(rgb[4])];
}

/** The color over a backdrop, as [r, g, b]. */
const over = ([red, green, blue, alpha], backdrop) => [red, green, blue].map(
  (channel, index) => channel * alpha + backdrop[index] * (1 - alpha),
);

test("every tone's text is readable on its surface in both themes, and dark has its own values", () => {
  const html = read("index.html");
  /** The declarations of the rule whose selector list starts a line, as {property: value}. */
  const declarations = (...selectors) => {
    const list = selectors.map((selector) => selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join(",\\s*");
    const rule = new RegExp(`\\n[ \\t]*${list}\\s*\\{([^}]*)\\}`).exec(html);
    assert.ok(rule, `${selectors.join(", ")} has a rule`);
    return Object.fromEntries([...rule[1].matchAll(/([-\w]+):\s*([^;]+);/g)].map(([, name, value]) => [name, value.trim()]));
  };
  // The header the indicator sits in: white in the light theme and #1e1e1e in the dark one.
  const header = { light: [255, 255, 255], dark: [30, 30, 30] };
  const tokens = {};

  for (const theme of ["light", "dark"]) {
    const dark = theme === "dark";
    for (const tone of ["success", "warning", "danger"]) {
      // Later and more specific rules win, as in the page: base, dark base, the tone, then the tone in dark.
      tokens[`${theme}/${tone}`] = {
        ...declarations(".sandbox-indicator"),
        ...(dark ? declarations(".dark .sandbox-indicator") : {}),
        ...(tone === "success" ? {} : declarations(`.sandbox-indicator[data-tone="${tone}"]`)),
        ...(dark && tone !== "success" ? declarations(`.dark .sandbox-indicator[data-tone="${tone}"]`) : {}),
      };
      const found = tokens[`${theme}/${tone}`];
      const surface = over(parseColor(found["--sandbox-surface"]), header[theme]);
      const ratio = contrast(parseColor(found["--sandbox-text"]).slice(0, 3), surface);
      assert.ok(ratio >= 4.5, `${theme} ${tone}: the label is ${ratio.toFixed(2)}:1 on its surface`);
    }

    // The panel the details are read in.
    const panel = {
      ...declarations(".sandbox-indicator__panel"),
      ...(dark ? declarations(".dark .sandbox-indicator__panel") : {}),
    };
    const background = parseColor(panel.background).slice(0, 3);
    const muted = dark
      ? [declarations(".dark .sandbox-agent__detail", ".dark .sandbox-indicator__checked").color]
      : [declarations(".sandbox-agent__detail").color, declarations(".sandbox-indicator__checked").color];
    for (const color of [panel.color, ...muted]) {
      const ratio = contrast(parseColor(color).slice(0, 3), background);
      assert.ok(ratio >= 4.5, `${theme} panel: ${color} is ${ratio.toFixed(2)}:1 on ${panel.background}`);
    }
  }

  assert.notEqual(tokens["dark/success"]["--sandbox-text"], tokens["light/success"]["--sandbox-text"]);
  for (const tone of ["warning", "danger"]) {
    for (const token of ["--sandbox-dot", "--sandbox-text", "--sandbox-surface", "--sandbox-edge"]) {
      assert.notEqual(tokens[`dark/${tone}`][token], tokens[`light/${tone}`][token], `${tone} ${token} has a dark value`);
    }
  }
});

test("in a narrow window the label leaves the pill but not the accessibility tree, and the header keeps the indicator", () => {
  const html = read("index.html");
  const block = (width) => new RegExp(`@media \\(max-width: ${width}px\\) \\{([\\s\\S]*?)\\n {6}\\}\\n`).exec(html)?.[1] ?? "";

  // Below 960 px the words leave the pill, and the dot or triangle stays.
  const compact = block(959);
  assert.match(compact, /\.sandbox-indicator \[data-sandbox-label\] \{[^}]*clip-path: inset\(50%\)/);
  assert.doesNotMatch(compact, /display:\s*none|visibility:\s*hidden/, "the words stay in the accessibility tree");

  // Below 768 px the header hides what is on its right, except the indicator, which is where the Dashboard shows a
  // fallback to the host, and its announcer, which display: none would take away from screen readers.
  const phone = block(767).replace(/\/\*[\s\S]*?\*\//g, "");
  const hidden = [...phone.matchAll(/([^{}]+)\{\s*display:\s*none;\s*\}/g)]
    .flatMap(([, selectors]) => selectors.split(",")).map((selector) => selector.replace(/\s+/g, " ").trim());
  const cluster = "body > header > div > div:last-child";
  assert.ok(!hidden.includes(cluster), "the cluster that holds the indicator is not hidden whole");
  assert.ok(
    hidden.includes(`${cluster} > :not(.sandbox-indicator):not(#sandbox-announcer)`),
    "what else is in it is hidden, but neither the indicator nor its announcer",
  );
  // The header clips what overflows it there, so the panel is fixed below the header and does not hang from the
  // indicator, and the cluster is positioned so that the announcer, which is out of the flow, is clipped with it.
  assert.match(phone, /body > header > div \{[^}]*overflow: hidden/);
  assert.match(phone, /\.sandbox-indicator__panel \{[^}]*position: fixed/);
  assert.match(phone, new RegExp(`${cluster} \\{[^}]*position: relative`));
});

test("the Dashboard finds the markup by its ids and refreshes on the summary's event", () => {
  const dashboard = read("dashboard.js");
  const html = read("index.html");
  assert.match(dashboard, /import \{ attachSandboxIndicator \} from "\.\/sandbox\.js";/);
  const attached = /attachSandboxIndicator\(\{([\s\S]*?)\}\);/.exec(dashboard)[1];
  for (const [, id] of attached.matchAll(/querySelector\("#([^"]+)"\)/g)) {
    assert.ok(html.includes(`id="${id}"`), `${id} is in the page`);
  }
  const events = vm.runInNewContext(/const REFRESH_EVENTS = (\[[\s\S]*?\]);/.exec(dashboard)[1]);
  assert.ok(events.includes("subagents.execution-changed"), "the event refreshes the board and the indicator");
  assert.match(dashboard, /fetchJson\(appUrl\("api\/subagent-execution"\)/, "the route is read through appUrl");
  assert.doesNotMatch(dashboard, /fetchJson\("\/api\//, "every URL goes through appUrl, so a proxy prefix works");
});

// The instant that the page's clock stands at in the tests below, so that every age is exact.
const NOW = Date.parse("2026-11-27T12:00:00Z");
const [MINUTE, HOUR, DAY] = [60, 3600, 86400];
const relative = new Intl.RelativeTimeFormat(undefined, { numeric: "auto" });
const dateOf = (value) => new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
const secondsAgo = (seconds) => new Date(NOW - seconds * 1000).toISOString();

/**
 * The statements that run at load in dashboard.js, from escapeHtml through its age helpers, against fake markup and a
 * clock that stands still at NOW.
 */
function loadedDashboard() {
  const dashboard = read("dashboard.js");
  const declared = dashboard.indexOf("const escapeHtml = metrics.escapeHtml;");
  const attached = dashboard.indexOf("attachSandboxIndicator({");
  const end = dashboard.indexOf("function toneClass(");
  assert.ok(declared >= 0 && attached > declared && end > attached, "escapeHtml is declared before it is passed on");

  const { root, parts, announcer } = markup();
  const elements = { "#sandbox-indicator": root, "#sandbox-announcer": announcer };
  class StillDate extends Date {
    constructor(...value) {
      if (value.length) super(...value);
      else super(NOW);
    }

    static now() { return NOW; }
  }
  const context = vm.createContext({
    metrics, Date: StillDate, document: { querySelector: (selector) => elements[selector] ?? null },
  });
  vm.runInContext(sandboxScript, context);
  vm.runInContext(dashboard.slice(declared, end), context);
  return { context, parts, announcer, indicator: vm.runInContext("sandboxIndicator", context) };
}

test("the Dashboard hands the indicator its own escaping and the age of a check", () => {
  const { parts, announcer, indicator } = loadedDashboard();
  indicator.update({ ...fallback("<img src=x onerror=alert(1)>"), checked_at: secondsAgo(5 * MINUTE) });
  assert.doesNotMatch(parts.agents.innerHTML, /<img/, "the Dashboard's own escaping is used");
  assert.match(parts.agents.innerHTML, /&lt;img src=x onerror=alert\(1\)&gt;/);
  assert.match(announcer.textContent, /^Sandbox unavailable\./);
  parts.toggle.emit("click");
  assert.equal(parts.checked.textContent, `Checked ${relative.format(-5, "minute")} · OpenShell 0.1.8`);

  // A check from long ago reads as a date in the footer and not as a number of days.
  indicator.update({ ...fallback("<img src=x onerror=alert(1)>"), checked_at: secondsAgo(10 * DAY) });
  assert.equal(parts.checked.textContent, `Checked ${dateOf(secondsAgo(10 * DAY))} · OpenShell 0.1.8`);
});

test("the age of a check is relative for under a week and the date after that, in whole units", () => {
  const { context } = loadedDashboard();
  const ages = [
    [0, 0, "second"], [45, -45, "second"], [59, -59, "second"], [MINUTE, -1, "minute"], [119, -1, "minute"],
    [5 * MINUTE, -5, "minute"], [HOUR - 1, -59, "minute"], [HOUR, -1, "hour"], [DAY - 1, -23, "hour"], [DAY, -1, "day"],
    [2 * DAY, -2, "day"], [6 * DAY, -6, "day"], [6.5 * DAY, -6, "day"], [7 * DAY - 1, -6, "day"],
    // A check dated ahead of the browser's clock, as when Arena's clock is fast, is not an error.
    [-30, 30, "second"], [-5 * MINUTE, 5, "minute"],
  ];
  for (const [seconds, count, unit] of ages) {
    assert.equal(context.checkedAge(secondsAgo(seconds)), relative.format(count, unit), `${seconds} seconds ago`);
  }
  for (const days of [7, 7.5, 10, 14, 30, 48, 90, 400]) {
    assert.equal(context.checkedAge(secondsAgo(days * DAY)), dateOf(secondsAgo(days * DAY)), `${days} days ago`);
  }
});

test("relativeTime, which the experiment cards show, is as it was: the indicator's age is not that function", () => {
  const { context } = loadedDashboard();
  const shown = (days) => context.relativeTime(secondsAgo(days * DAY));
  // Under a week, and from seven weeks on, it reads right.
  for (const days of [1, 2, 6]) assert.equal(shown(days), relative.format(-days, "day"), `${days} days`);
  for (const days of [49, 90]) assert.equal(shown(days), dateOf(secondsAgo(days * DAY)), `${days} days is a date`);
  // In between it prints a count of weeks as days, so ten days is "yesterday" and a month is "4 days ago". That is
  // wrong, and it is what every experiment card shows. Correcting it changes every card, so it is a change of its own
  // that updates this expectation; the indicator's footer does not depend on it.
  for (const [days, printed] of [[7, 1], [10, 1], [14, 2], [20, 3], [30, 4]]) {
    assert.equal(shown(days), relative.format(-printed, "day"), `${days} days`);
  }
});

/** An error answer from Arena, as the fake fetch below gives it. A string body is not JSON. */
class Failure {
  constructor(status, body = {}) {
    this.status = status;
    this.body = body;
  }
}

/**
 * The Dashboard's own refresh() and fetchJson() run against a fake page and a fake Arena. `routes` maps an API path
 * to a JSON body, a Failure, an Error for a network failure, or a function that returns one of those, possibly late.
 * `browser.AbortSignal` replaces the page's AbortSignal, for a browser that lacks `AbortSignal.timeout`. The page's
 * `state` is the real literal from dashboard.js, so that its initial values are the ones under test.
 */
function refreshPage(routes, browser = {}) {
  const source = read("dashboard.js");
  const between = (from, to) => {
    const start = source.indexOf(from);
    const end = source.indexOf(to, start);
    assert.ok(start >= 0 && end > start, `${from} precedes ${to}`);
    return source.slice(start, end);
  };
  const seen = { urls: [], options: [], updates: [], renders: 0, errors: [], status: [], logged: [] };
  // The page throws its own realm's errors, which refresh() recognizes by `instanceof Error`.
  let pageError;
  const context = vm.createContext({
    metrics: { orderedDefinitions: (definitions) => definitions },
    console: { error: (...details) => { seen.logged.push(details); } },
    refreshButton: { setAttribute() {}, removeAttribute() {} },
    refreshStatus: { set textContent(value) { seen.status.push(value); } },
    error: { classList: { add() {} }, set textContent(value) { seen.errors.push(value); }, set className(value) {} },
    detailDrawer: { open: false },
    jobDialog: { open: false },
    renderCurrentView: () => { seen.renders++; },
    sandboxIndicator: { update: (shown) => { seen.updates.push(shown); } },
    appUrl: (route) => `/proxy/${route}`,
    AbortSignal: browser.AbortSignal ?? { timeout: (milliseconds) => ({ timeout: milliseconds }) },
    fetch: async (url, options) => {
      const route = url.replace("/proxy/", "");
      seen.urls.push(route);
      seen.options.push(options);
      const answer = typeof routes[route] === "function" ? await routes[route]() : routes[route];
      if (answer instanceof Error) throw pageError(answer.message);
      if (answer instanceof Failure) {
        const json = async () => {
          if (typeof answer.body === "string") throw new SyntaxError("Unexpected token <");
          return answer.body;
        };
        return { ok: false, status: answer.status, json };
      }
      return { ok: true, status: 200, json: async () => answer };
    },
  });
  pageError = vm.runInContext("(message) => new TypeError(message)", context);
  vm.runInContext(`${between("const state = {", "\n};")}\n};`, context);
  vm.runInContext(between("async function fetchJson(", "async function moveExperiment("), context);
  vm.runInContext(between("async function refresh(", "function scheduleRefresh("), context);
  return { context, seen };
}

const BOARD = { "api/experiment-metrics": [], "api/experiment-statuses": [], "api/experiments": [{ id: "a" }] };
const SUMMARY_ROUTE = "api/subagent-execution";

test("a failed request's error carries its HTTP status, so that an absent route can be told from a busy one", async () => {
  const { context } = refreshPage({
    "api/missing": new Failure(404, { detail: "Not Found" }),
    "api/page": new Failure(404, "<html>Not Found</html>"),
    "api/busy": new Failure(503, {}),
    "api/offline": new Error("Failed to fetch"),
    "api/fine": { state: "host" },
  });
  const failed = (route) => context.fetchJson(`/proxy/${route}`).then(() => assert.fail(route), (failure) => failure);

  const missing = await failed("api/missing");
  assert.deepEqual([missing.status, missing.message], [404, "Not Found"]);
  assert.equal((await failed("api/page")).status, 404, "a proxy's HTML 404 page is still a 404");
  const busy = await failed("api/busy");
  assert.deepEqual([busy.status, busy.message], [503, "Request failed: 503"]);
  assert.equal((await failed("api/offline")).status, undefined, "a network failure has no status");
  assert.deepEqual(plain(await context.fetchJson("/proxy/api/fine")), { state: "host" });
});

test("the board refresh reads the summary beside the board, with a timeout, and shows it", async () => {
  const served = fallback();
  const page = refreshPage({ ...BOARD, [SUMMARY_ROUTE]: served });
  await page.context.refresh();
  await settle();

  const request = page.seen.urls.indexOf(SUMMARY_ROUTE);
  assert.ok(request >= 0, "the route is read");
  const { timeout } = page.seen.options[request].signal;
  assert.ok(Number.isFinite(timeout) && timeout > 0 && timeout <= 60000, "a slow route is given up on");
  assert.deepEqual(page.seen.updates, [served]);
  assert.deepEqual([page.seen.renders, page.seen.errors], [1, []]);
});

test("a browser without AbortSignal.timeout still reads and shows the summary, with no time limit", async () => {
  // Safari before 16, Chrome before 103, and Firefox before 100 have AbortSignal but not its `timeout` method.
  const served = fallback();
  const page = refreshPage({ ...BOARD, [SUMMARY_ROUTE]: served }, { AbortSignal: {} });
  await page.context.refresh();
  await settle();

  const request = page.seen.urls.indexOf(SUMMARY_ROUTE);
  assert.ok(request >= 0, "the route is still read");
  assert.ok("signal" in page.seen.options[request], "the request carries a signal option");
  assert.equal(page.seen.options[request].signal, undefined, "which is no signal: the read waits like the board's");
  assert.deepEqual(page.seen.updates, [served], "and the summary is shown");
  assert.deepEqual([page.seen.renders, page.seen.errors, page.seen.logged], [1, [], []]);
});

test("a summary that cannot be read never blocks the board and changes nothing, but a 404 says there is nothing to show", async () => {
  // A busy or restarting Arena, a failing one, and a network failure: the board loads, and the indicator is left alone.
  for (const failure of [new Failure(503), new Failure(500, { detail: "boom" }), new Error("Failed to fetch")]) {
    const page = refreshPage({ ...BOARD, [SUMMARY_ROUTE]: failure });
    await page.context.refresh();
    await settle();
    const name = failure.message ?? failure.status;
    assert.deepEqual(page.seen.updates, [], `${name}: the indicator is not told anything`);
    assert.deepEqual([page.seen.renders, page.seen.errors], [1, []], `${name}: the board is unaffected`);
    assert.match(page.seen.status.at(-1), /^1 experiment · Updated /);
  }

  // An older Arena answers 404, with JSON or with a proxy's page: it reports no sandbox, so none may stay on screen.
  for (const failure of [new Failure(404, { detail: "Not Found" }), new Failure(404, "<html>Not Found</html>")]) {
    const page = refreshPage({ ...BOARD, [SUMMARY_ROUTE]: failure });
    await page.context.refresh();
    await settle();
    assert.deepEqual(plain(page.seen.updates), [{ state: "host" }]);
    assert.deepEqual([page.seen.renders, page.seen.errors], [1, []]);
  }
});

test("the board's own failure is reported, and a summary that was read is still shown", async () => {
  const served = fallback();
  const page = refreshPage({ ...BOARD, "api/experiments": new Failure(500), [SUMMARY_ROUTE]: served });
  await page.context.refresh();
  await settle();
  assert.deepEqual([page.seen.renders, page.seen.errors], [0, ["Request failed: 500"]]);
  assert.deepEqual(page.seen.updates, [served], "the warning is not lost with the board");
});

test("a summary that never answers holds nothing back", async () => {
  const page = refreshPage({ ...BOARD, [SUMMARY_ROUTE]: () => new Promise(() => {}) });
  const timer = {};
  const finished = await Promise.race([
    page.context.refresh().then(() => true),
    new Promise((resolve) => { timer.id = setTimeout(() => resolve(false), 2000); timer.id.unref(); }),
  ]);
  clearTimeout(timer.id);
  assert.ok(finished, "the refresh completes without the summary");
  assert.deepEqual([page.seen.renders, page.seen.errors, page.seen.updates], [1, [], []]);
});

test("an indicator that fails never fails or holds back the board, and the failure is logged", async () => {
  const page = refreshPage({ ...BOARD });
  // The rejection is left for the page to handle: one that it left unhandled would fail this test process.
  let failures = 0;
  const fault = new Error("The indicator broke.");
  page.context.refreshSandboxIndicator = () => {
    failures++;
    return Promise.reject(fault);
  };
  await page.context.refresh();
  await settle();
  assert.equal(failures, 1, "the refresh did start the indicator's read");
  assert.deepEqual([page.seen.renders, page.seen.errors], [1, []], "and the board neither waited for it nor failed");
  assert.match(page.seen.status.at(-1), /^1 experiment · Updated /);
  assert.equal(page.seen.logged.length, 1, "the fault is logged once, not left as an unhandled rejection");
  assert.match(page.seen.logged[0][0], /sandbox indicator/i);
  assert.equal(page.seen.logged[0][1], fault, "with the error itself");
});

test("a summary that arrives after a newer one never replaces it", async () => {
  const sandboxed = summary("sandboxed");
  const warned = fallback();
  const run = async (arrive) => {
    const held = [];
    const page = refreshPage({ ...BOARD, [SUMMARY_ROUTE]: () => new Promise((resolve) => held.push(resolve)) });
    await page.context.refresh();
    await page.context.refresh();
    await settle();
    assert.equal(held.length, 2, "both refreshes asked");
    for (const [index, answer] of arrive) {
      held[index](answer);
      await settle();
    }
    return page.seen.updates;
  };

  // The older refresh is slow and answers while Arena was still sandboxed; the newer one saw the fallback first.
  assert.deepEqual(await run([[1, warned], [0, sandboxed]]), [warned], "the late, older answer is dropped");
  assert.deepEqual(await run([[0, sandboxed], [1, warned]]), [sandboxed, warned], "answers in order all show");

  // A newer request that failed says nothing, so an older answer that arrives after it still counts.
  let asked = 0;
  const held = [];
  const page = refreshPage({
    ...BOARD,
    [SUMMARY_ROUTE]: () => (asked++ === 0 ? new Promise((resolve) => held.push(resolve)) : new Failure(503)),
  });
  await page.context.refresh();
  await page.context.refresh();
  await settle();
  held[0](warned);
  await settle();
  assert.deepEqual(page.seen.updates, [warned]);
});
