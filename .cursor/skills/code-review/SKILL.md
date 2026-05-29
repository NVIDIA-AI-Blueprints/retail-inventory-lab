---
name: code-review
description: Run an evidence-grounded senior-quality inventory-lab code review for governance alignment, discovery/evaluator contracts, simulator semantics, GPU hot paths, tests, artifacts, root causes, and bloat. Use when the user asks for code review, review findings, /code-review parity, a broad diff audit, or implement-whole-plan final branch review.
---

# Code Review

Review the codebase for correctness, roadmap fit, simulator-first boundaries,
GPU compliance, test adequacy, artifact reproducibility, and unnecessary bloat.
Do not implement fixes. This workflow is the authoritative body for the Claude
`/code-review` command. It can run at any time; `PLAN.md` is review context, not
an execution gate.

This review must identify root-cause issues, not only symptoms. Every actionable
finding must propose a senior-developer-quality fix that addresses the owning
contract, data model, API boundary, validation gap, or workflow failure. Do not
recommend bandaid fixes such as loosening tests, suppressing errors, adding
special cases for one command path, silently dropping invalid data, widening
permissions, or changing docs to hide a real behavioral defect.

## Step 0. Load governing context and set scope

Always read these first:

1. `docs/agent_governance.md`
2. `PLAN.md`

Record the roadmap marker and discovery target from `PLAN.md` so findings can
distinguish real regressions from unimplemented roadmap items. Do not use
roadmap status as a review gate; start and finish lifecycle work is handled by
`start-phase` and `finish-phase`.

Use senior-quality git workflow:

- Run `git status -sb` before review and record dirty files.
- Do not modify code or implementation files. The only allowed write is
  creating or updating `code-review.md`. Do not stage, commit, push, merge,
  stash, reset, or revert files.
- If reviewing a branch, prefer a diff against the branch base or upstream
  default branch. Review the full current-branch diff, not only the last commit.
- Treat unrelated dirty files as scope risks. Call them out instead of assuming
  they belong to the review.
- Cite the exact diff base and branch in `code-review.md`.

Default scope is:

- `src/`
- `tests/`
- `configs/`
- `docs/`
- `scripts/`
- repo-local workflow files under `.cursor/skills/` and `.claude/commands/`

User arguments may override the default. Accept any of:

- `--paths <glob>` - restrict scope to files matching the glob; repeatable.
- `--diff <ref>` - restrict scope to files changed vs `<ref>`, for example
  `--diff main`.
- A bare subdirectory name - interpret as that repo path and directly related
  tests, configs, and docs. For example, `discovery` includes
  `src/inventory_lab/discovery/`, `src/inventory_lab/config/discovery.py`,
  `configs/discovery/`, `tests/regression/test_discovery_*.py`, the CLI entry point, and
  `docs/algorithmic-discovery/discovery-subsystem.md`.
- `--whole-plan-final` - review the current branch diff after all `PLAN.md`
  phases have completed. Resolve the diff base from the whole-plan coordinator
  when provided; otherwise use the merge base with `origin/main` or the remote
  default branch.

If arguments are empty, use the full default scope. Record the resolved scope
explicitly so the report header can cite it.

Capture for the reproducibility header:

- `git rev-parse --short HEAD`
- `git rev-parse --abbrev-ref HEAD`
- `git status -sb`
- diff base if `--diff` was supplied
- roadmap context from `PLAN.md`
- count of files in scope

## Step 1. Tooling pass

Run these commands first and treat their output as ground-truth tooling signal.
They are review evidence, not a replacement for the final closeout gate that
`/code-fix` runs after edits:

```bash
uv run python -m ruff check src/ tests/
uv run python -m ruff format --check src/ tests/
uv run python -m pytest --collect-only -q
```

If `scripts/` Python files are in scope, also include them in the ruff commands
or run a separate ruff command on the affected script paths.

If a diff base was supplied, also run:

```bash
git diff --stat <base>...HEAD
git diff --name-status <base>...HEAD
```

Auto-promote tooling failures into findings:

- `pytest --collect-only` failure: HIGH because tests cannot load.
- `ruff check` syntax errors: HIGH.
- other `ruff check` errors: MEDIUM.
- `ruff format --check` failures: NIT.
- If the environment is not active and commands cannot run: one MEDIUM finding,
  then continue with static review.

## Step 2. Lazy context loading

Read docs only when their source area intersects the resolved scope, roadmap
context, or a finding candidate:

- `docs/algorithmic-discovery/discovery-subsystem.md` for discovery configs,
  evaluator, candidate loading, score JSON, candidate records, artifacts, seed
  policy, gate cascade, TS1/TS2 target configs, and promotion rules.
- `docs/config_schema.md` for config models, config validators, discovery seed
  bundles, and experiment/config wiring.
- `docs/math_appendix.md` for simulator logic or simulator-facing candidate,
  policy, action, observation, rollout, cost, reward, KPI, or evaluation code.
- `docs/data_contract.md` and `configs/networks/COMPILED_GRAPH_SPEC.md` for
  graph compilation, node/SKU mappings, masks, edge eligibility, topology CSVs,
  or scenario wiring.
- `docs/simulator_tests.md` for tests or validation strategy.
- `docs/training_rules.md` for training, rollout buffers, PPO, trainable
  candidates, reward shaping, curricula, or candidate training recipes.
- `docs/agent_roles_and_routing.md` for LLM routing, NVIDIA Inference API, optional NIM, NeMo
  Agent Toolkit orchestration, prompt context, held-out seed visibility,
  discovery roles, or agent-generated artifacts.
- `docs/future-work.md` when TS1 readiness, baseline calibration, observation
  limits, or known deferred GPU synchronization issues affect the review.

Use `PLAN.md`, scoped configs, and affected tests as the source of truth for
scenario dimensions and roadmap obligations. Do not assume baseline dimensions
apply to TS1, TS2, or future discovery targets.

Read repo skills when relevant:

- `.cursor/skills/topology-config-wiring-audit/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`
- `.cursor/skills/scaled-network-validation-runbook/SKILL.md`

## Step 3. Discovery, verification, classification

Every review lane must follow this three-step flow. This prevents fabricated
line numbers and unsupported findings.

- **Discovery.** Run `rg` for candidate patterns and record raw `file:line`
  hits in a scratch list. No judgment yet.
- **Verification.** For each candidate, read nearby code around the hit. Decide
  whether it is a real violation, a justified exception, or known future work
  that the changed code does not claim to implement. Discard candidates that are
  not real violations.
- **Classification.** Only now assign severity using the ladder below. Every
  cited line in a final finding must have been read during verification.

For each real violation, identify the root cause before writing the finding.
Root causes should name the durable failure mode, for example: missing typed
contract, incorrect source of truth, incomplete propagation through serial and
parallel execution paths, hidden state, seed-boundary leak, artifact/hash
contract mismatch, validation gap, or docs/workflow drift. If the root cause is
unclear, record an open question instead of guessing.

Useful discovery searches include:

```bash
rg -n "evolution|evolve-evaluate|artifacts/evolution|configs/evolution|src/inventory_lab/evolution" .
rg -n "discover-evaluate|CandidatePolicy|score JSON|candidate record|failure_category|seed_split|promotion|hidden" src tests configs docs scripts
rg -n "Phase (3|5|8)|Phase[358]|phase(3|5|8)|phase[358]_" src tests configs docs scripts
rg -n "\.cpu\(|\.numpy\(|\.item\(|tolist\(|cuda\.synchronize|subprocess|socket|open\(" src tests
rg -n "mean_total_cost|fill_rate|service_level|var_95|cvar_95|common_random_numbers" src tests configs docs
```

## Step 4. Review lanes

If the user explicitly asks for delegated or parallel review and subagents are
available, split these lanes across subagents. Otherwise perform the same lanes
locally.

- **P0 governance, roadmap, and namespace alignment.** Verify canonical
  governance and workflow docs point agents to `docs/agent_governance.md`;
  `PLAN.md` has a usable roadmap marker; reviewed code is consistent with the
  discovery namespace and simulator-first roadmap; retired pre-discovery
  implementation paths are historical pointers only. Code, artifacts, tests, and
  docs must not use old roadmap phase numbers as domain names, symbol names,
  JSON keys, test fixture names, or explanatory labels. Flag stale names such as
  `Phase3ArtifactBundle`, `phase3_artifacts`, `phase5_artifacts`,
  `phase8_artifacts`, `phase8_controls`, `has_phase3_lineage`,
  `_run_agent_phase3_artifacts`, and `_phase8_controls` with actionable
  replacements such as `planning_artifacts`, `task_packet_artifacts`,
  `analysis_artifacts`, `automation_controls`, `has_planning_lineage`,
  `_run_agent_planning_artifacts`, and `_automation_controls`. Treat runtime
  artifact keys or public symbols as MEDIUM because they shape downstream
  contracts; treat comments, docstrings, temp names, and test names as NIT unless
  they mislead implementation work. Flag governance contradictions as BLOCKER
  when they would cause agents to build the wrong subsystem or trust
  non-simulator evidence.
- **P1 discovery evaluator and candidate boundary.** For discovery, config, CLI,
  artifact, and evaluator work, verify the canonical discovery spec is followed.
  The evaluator must own simulator construction, reset, rollout, cost aggregation,
  seeds, baseline comparison, and artifact writing. Candidate code must declare
  family, hypothesis, device, mutation surface, allowed imports, budgets, and
  MDP effects; direct policies must emit finite nonnegative `(B, |F|)` tensors;
  final ranking must use original simulator `mean_total_cost` plus configured
  KPI decomposition. Static scans, runtime guards, failure categories, score
  JSON, candidate records, artifact roots, and candidate-visible context must
  match `docs/algorithmic-discovery/discovery-subsystem.md`.
- **P2 simulator contract, MDP formulation, and GPU hot paths.** Read
  `docs/math_appendix.md` and `.cursor/skills/gpu-hot-path-review/SKILL.md`
  when relevant. Verify transition order, state variables, action semantics,
  cost decomposition, reward/KPI semantics, rationing, and wrappers preserve
  simulator-owned truth. Hot-path violations such as `.cpu()`, `.numpy()`,
  `.item()`, `.tolist()`, per-env Python loops, repeated scalar tensor
  construction, unbounded synchronization, or data-dependent host control flow
  are HIGH in simulator, env, rollout, evaluator, candidate `act()`, and
  training paths.
- **P3 config, topology, seed, and artifact reproducibility.** Read
  `docs/config_schema.md`, `docs/data_contract.md`, and
  `configs/networks/COMPILED_GRAPH_SPEC.md` when relevant. Verify dimensions,
  masks, SKU eligibility, `|F|`, seed bundles, gate budgets, artifact roots, and
  model profiles come from validated config or resolved artifacts. Search,
  validation, and promotion seeds must remain separate; promotion seed IDs,
  hidden stress configs, and per-seed promotion traces must not be candidate
  visible. TS1 and TS2 dimensions must match the current configs and `PLAN.md`.
- **P4 tests, gates, and validation evidence.** Read `docs/simulator_tests.md`.
  Verify affected behavior is covered at the right layer. Discovery/evaluator
  changes need static/interface tests, invalid-candidate fail-closed tests,
  deterministic candidate smoke, baseline comparison, seed-separated
  evaluation, CRN coverage, artifact schema checks, hidden-seed visibility
  checks, and CLI smoke where applicable. Simulator or graph changes need
  invariant/property/regression coverage and scaled TS1/TS2 coverage when
  scenario wiring or topology changes.
- **P5 maintainability, bloat, and roadmap throughput.** Review for dead code,
  unreachable branches, commented-out blocks, oversized abstractions, duplicate
  simulator logic in wrappers, ambient state, hidden config, non-reproducible
  artifacts, broad imports in candidate execution, modules grown beyond their
  documented purpose, phase-number naming drift, and implementation that makes
  later roadmap steps harder to validate or resume.

### Required finding format from each lane

Each finding should be a single block:

```text
[P<n>][<SEVERITY>] <short title>
files: <comma-separated paths>
governance/spec trace: <PLAN.md, docs/agent_governance.md, or spec section>
evidence:
  <file>:<line> - <verbatim snippet>
  <file>:<line> - <verbatim snippet>
risk: <one sentence>
root cause: <durable failure mode, not just symptom>
fix:
- old line
+ new line
```

Lanes that find nothing must say so explicitly and may note unmeasured risks.

## Step 5. Severity ladder

- **BLOCKER** - violates simulator truth, changes MDP semantics without explicit
  modeling review, exposes held-out promotion seeds to candidates, contradicts
  canonical governance, or would silently make evaluator/artifact evidence
  untrustworthy.
- **HIGH** - correctness regression, hard rejection not enforced, hidden CPU
  sync in a hot path, invalid candidate accepted, score/artifact schema break,
  test collection failure, or missing validation for changed simulator or
  evaluator behavior.
- **MEDIUM** - design issue, coverage gap, non-hot-path performance issue,
  reproducibility weakness, ambiguous config wiring, or unconfirmed risk that
  needs investigation.
- **NIT** - style, naming, formatting, comment quality, or minor documentation
  drift.

When emitting the report, prefix BLOCKER findings with `[BLOCKER]` inside the
heading title but keep the heading severity as HIGH so `/code-fix` parses them
first. NIT findings are also auto-fixed by `/code-fix` when actionable, so
write them with the same evidence and scope clarity as MEDIUM findings.

Do not report missing roadmap implementation as a finding unless the user asks
for implementation-readiness review or the changed code claims to satisfy that
roadmap item. Record it under "Open questions" instead.

## Step 6. Merge and write `code-review.md`

Merge lane outputs, dedupe overlapping findings, and write `code-review.md` at
the repository root with this exact layout:

````text
# Code Review - <today's date>

## Reproducibility
- Git SHA: <abbrev>
- Branch: <name>
- Diff base: <ref or "none">
- Roadmap context: <current marker or relevant PLAN.md section>
- Scope: <resolved scope>
- Files reviewed: <count>
- Review lanes: P0 governance, P1 discovery, P2 simulator/GPU, P3 config/seeds, P4 tests, P5 bloat
- Tooling: ruff <ver>, pytest <ver>

## Roadmap Context
<one paragraph stating which PLAN.md context informed the review and which
unimplemented roadmap items, if any, were treated as open questions instead of
findings>

## Top 3 to fix first
1. <title> - <one-line why>
2. <title> - <one-line why>
3. <title> - <one-line why>

## Tooling output
<ruff / pytest --collect-only / git diff --stat summary; collapsed if all clean>

## Findings

### HIGH - [BLOCKER] <title>
- **Files:** <paths>
- **Governance/spec trace:** <PLAN.md, docs/agent_governance.md, or spec section>
- **Evidence:**
  - `<file>:<line>` - <snippet>
- **Risk:** <one sentence>
- **Root cause:** <durable failure mode, not just symptom>
- **Suggested fix:**
```diff
- old
+ new
```

### HIGH - <title>
(same shape)

### MEDIUM - <title>
(same shape)

### NIT - <title>
(same shape; brief)

## Open Questions
- <roadmap, design, validation, or review question, or "None.">

## Strengths
- <patterns worth keeping or copying elsewhere>

## Clean areas
- <areas/modules with no findings>
````

Rules for the file:

- Order: BLOCKER under HIGH heading, then HIGH, MEDIUM, NIT.
- Every cited line must have been read during verification.
- Every suggested fix must be a `diff` block or concrete pseudocode.
- Every HIGH or MEDIUM finding must include a governance/spec trace.
- Every actionable finding must include a `Root cause` and a senior-quality
  `Suggested fix` that addresses that root cause. NIT findings may use a brief
  root cause when the issue is simple.
- Note when a finding is specific to discovery evaluator contracts, seed
  visibility, artifact schema, scaled-topology coverage, config wiring, or
  test-command drift so `/code-fix` can validate the right scenario.
- Reject bandaid fixes explicitly when relevant. If a tempting quick fix would
  suppress the symptom without fixing the root cause, name it under the
  suggested fix as something `/code-fix` must avoid.
- When reporting phase-number naming drift, list the exact old names and proposed
  semantic replacements. Say whether persisted artifact compatibility is required
  or whether `/code-fix` should rename writer keys and update tests outright.
- If no issues exist in a section, write "None." rather than omitting it.

## Step 7. Present results

Print a short chat summary:

- Counts per severity: BLOCKER / HIGH / MEDIUM / NIT.
- Which review lanes triggered findings.
- Whether discovery, scaled-network, config/topology, and seed-separation checks
  were included.
- Tooling pass status.
- Path to the output file: `code-review.md`.

Do not implement any fixes. The `code-fix` workflow handles that.
