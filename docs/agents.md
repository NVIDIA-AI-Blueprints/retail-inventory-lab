# docs/agents.md

## Purpose

This document defines how agents, Nemotron-family models, NIM, and NeMo Agent Toolkit should be used in this repository.

Agents are **supporting systems** for experiment orchestration, analysis, and developer productivity. They are not the authority on simulator semantics.

The simulator remains the verifier of all claims about inventory dynamics, costs, and policy behavior.

---

## Current Agent Scope

In the current phase of the project, agents may support:

- experiment setup
- config generation assistance
- batch run orchestration
- result summarization
- baseline-vs-policy comparison
- profiling and bottleneck summarization
- run triage and failure categorization
- documentation and report drafting

Agents must **not** yet be used for:

- autonomous outer-loop policy search
- autonomous reward redesign
- autonomous simulator rewrites
- silent modification of transition semantics
- silent redefinition of business KPIs

These are deferred until the simulator and first NN control loop are stable.

---

## Preferred NVIDIA Stack

Prefer NVIDIA components where they add clear value:

- **Nemotron-family models** for reasoning, planning, code review, and experiment-analysis tasks when available
- **NIM endpoints** for model serving, access control, and deployment consistency
- **NeMo Agent Toolkit** as the default framework for multi-agent orchestration and workflow composition

These components should be integrated in a way that allows the simulator and trainer to remain usable even if agent services are unavailable.

---

## Core Agent Design Rules

1. Agents are downstream consumers of simulator outputs.
2. Agent actions must be logged and reproducible.
3. Agent workflows must be disableable without breaking simulator or training code.
4. Agent-generated configs or recommendations must be reviewable by humans.
5. Agent reasoning must not replace explicit config validation, tests, or baseline checks.
6. Agents should operate on experiment manifests and artifacts, not on hidden state.
7. Any agent suggestion that changes the five MDP elements must be treated as a modeling proposal and reviewed explicitly.

---

## Recommended Agent Roles

### 1. Experiment Coordinator

Responsibilities:

- assemble experiment manifests from validated configs
- schedule runs
- track status
- ensure seeds, devices, and metadata are recorded
- summarize outcomes across runs

This is the highest-priority agent role for the current phase.

### 2. Results Analyst

Responsibilities:

- compare NN policy against `(s, S)` baseline
- summarize KPI tradeoffs
- identify failure modes such as stockouts, overstock, or unstable ordering
- flag suspicious performance regressions or reward anomalies

### 3. Profiling Analyst

Responsibilities:

- summarize throughput metrics
- identify likely synchronization bottlenecks
- compare batch-size scaling
- recommend targeted profiling or optimization work

### 4. Config Assistant

Responsibilities:

- help generate or modify configs within schema limits
- explain config deltas
- prevent malformed or semantically inconsistent scenario definitions

This agent must not bypass schema validation.

---

## Deferred Agent Roles

The following are out of scope for now and should not be prioritized:

- autonomous policy-search agent
- reward-engineering agent
- simulator-redesign agent
- multi-agent debate loop for algorithm selection
- direct mutation of training code without human review

These can be revisited after the centralized MLP training path is proven.

---

## NIM and Service Boundary Guidance

Treat NIM endpoints as external services with explicit boundaries.

### Required practices

- endpoint URLs, credentials, and model names must come from config or environment variables
- agent code must fail gracefully when NIM is unavailable
- retries, timeouts, and circuit-breaking behavior should be explicit
- prompts and outputs that affect execution should be logged where appropriate
- sensitive environment details should not be embedded in prompts unnecessarily

### Recommended config concepts

- model name
- endpoint identifier
- timeout settings
- retry policy
- response logging mode
- allowed tools or permissions by agent role

---

## NeMo Agent Toolkit Usage Guidance

Use NeMo Agent Toolkit as the preferred orchestration framework for multi-agent workflows when practical.

### Good fits

- experiment setup pipelines
- run-summary generation
- failure-triage workflows
- comparative-analysis workflows
- report-generation chains

### Poor fits for now

- simulator hot-path logic
- per-step rollout decisions
- anything that inserts agent calls into the inner training loop

Keep agents out of the simulator and rollout hot path.

---

## Artifact and Manifest Standards

Agents should operate on explicit artifacts such as:

- experiment configs
- run manifests
- checkpoint metadata
- KPI summaries
- profiler outputs
- baseline comparison tables
- failure logs

### Minimum manifest contents

- experiment name
- config paths or config snapshot
- code revision
- simulator seed(s)
- training seed(s)
- device placement
- run status
- output locations
- summary metrics

Agents should read and write manifests rather than infer experiment structure from ad hoc filesystem state.

---

## Safety and Review Rules

Any agent-generated recommendation that affects one or more of the following requires explicit human review:

- state variables
- decision variables
- exogenous information process
- transition function
- objective function

This is a direct extension of the MDP modeling standard.

Any agent-generated recommendation that changes simulator, reward, or policy semantics should be presented as a proposal with:

- rationale
- affected configs or modules
- expected KPI impact
- validation steps required

---

## Logging and Observability Rules

Agent workflows should log enough information to be auditable.

### Log at minimum

- agent role
- model or endpoint used
- input manifest or artifact identifiers
- key decision outputs
- commands or actions requested
- success/failure state
- timestamps

Do not allow opaque agent actions that cannot be reconstructed later.

---

## What Claude Should Do When Adding Agent Features

Before editing:

1. verify that the requested feature belongs to current agent scope
2. identify whether the feature touches simulator semantics or only orchestration
3. define explicit inputs and outputs for the workflow
4. verify that the feature can be disabled safely

After editing:

1. validate config and service-boundary handling
2. run a dry-run or mock workflow where practical
3. confirm logs and manifests are produced correctly
4. report changed files, commands, risks, and unresolved assumptions

If an agent feature appears to require moving inference into the simulator or rollout hot path, stop and redesign the boundary.

