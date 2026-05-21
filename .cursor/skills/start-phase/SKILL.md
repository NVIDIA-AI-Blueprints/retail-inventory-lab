---
name: start-phase
description: Prepare an approved inventory-lab implementation phase from PLAN.md with discovery, simulator, GPU, seed, artifact, branch, and validation safeguards. Use when the user asks to start, begin, approve, or prepare a phase, or when a /start-phase-compatible workflow should be followed.
---

# Start Phase

Follow this workflow before implementation work for a phase. The purpose is to
make the phase executable without letting agents drift across phase boundaries or
turn wrappers, candidates, or agent workflows into simulator truth.

## 1. Identify the target phase and approval state

Read:

1. `docs/agent_governance.md`
2. `PLAN.md`

From the top `## Current Phase` block in `PLAN.md`, record these required
fields:

- Current phase name.
- Status: one of `pending`, `in_progress`, or `blocked` when a phase exists.
- Next phase.
- Approval gate.
- Target phase requested by the user, if any.

Each roadmap section such as `## Phase 0 - ...` must also include
`**Status:** pending|in_progress|complete|blocked`. If the top block or target
roadmap section lacks parseable status or gate fields, stop and ask to align
`PLAN.md` before implementation unless the user explicitly asked only to update
phase bookkeeping.

Phase boundary rules:

- The top `Current Phase` marker means the next actionable incomplete phase, not
  the most recently completed phase. Completed phases live only in their roadmap
  section status. If the top marker names a completed phase while later phases
  remain, stop and ask to align `PLAN.md`.
- Start only the top current phase unless the user explicitly approves another
  phase, or an `implement-whole-plan` parent assigned the next sequential phase.
- If the current phase status is `blocked`, proceed only when the user request is
  to unblock or repair that phase; otherwise stop and surface the blocker.
- If the approval gate says the target phase needs human approval, treat a clear
  user request such as "start Phase 1" or an `implement-whole-plan` parent
  assignment as that approval. If the request is ambiguous, stop and ask.
- Do not mark a phase complete, advance `PLAN.md`, or begin implementation for a
  future phase as a side effect of a generic setup request.
- If `PLAN.md` lacks a current-phase marker, stop and ask the user to designate
  the phase before editing.

Print the target phase, status, approval basis, one-line goal, and phase bullets
or acceptance text from `PLAN.md`.

## 2. Load only relevant references

Always load the target phase section in `PLAN.md`. Then load docs by touched
surface:

- Discovery/evaluator/candidates/artifacts/seeds:
  `docs/algorithmic-discovery/discovery-subsystem.md`,
  `docs/config_schema.md`, and `docs/agent_roles_and_routing.md`.
- Simulator-facing actions, observations, costs, rewards, KPIs, rollout, or
  policies: `docs/math_appendix.md` and `docs/simulator_tests.md`.
- Training, trainable candidates, reward shaping, or curricula:
  `docs/training_rules.md`.
- Graph compilation, topology, SKU eligibility, masks, dimensions, or scenario
  wiring: `docs/data_contract.md` and
  `configs/networks/COMPILED_GRAPH_SPEC.md`.
- Multi-node, DDP, or throughput scaling: `docs/multi_node.md` when present and
  `docs/overhead-analysis.md` when TS2 memory budgets matter.
- Known limitations or intentionally deferred items: `docs/future-work.md`.

For Phase 1 discovery evaluator work, explicitly extract from the discovery
spec:

- Direct `CandidatePolicy` API boundary.
- Score JSON and candidate record fields.
- Hard rejection categories and detection layers.
- Search, validation, and promotion seed policy.
- Common-random-number definition.
- TS1 readiness limitations and required artifact labeling.
- Default TS1 and TS2 target dimensions and paths.

## 3. Read relevant repo skills

Read each relevant `SKILL.md` before code changes:

- Reviewing or fixing before implementation:
  `.cursor/skills/code-review/SKILL.md` or
  `.cursor/skills/code-fix/SKILL.md`.
- Touching simulator, env, rollout, policies, training, candidate `act()`, or
  GPU-sensitive evaluator paths:
  `.cursor/skills/gpu-hot-path-review/SKILL.md`.
- Touching network configs, experiment configs, demand, lead time, costs,
  policies, graph compilation, topology CSVs, or scenario dimensions:
  `.cursor/skills/topology-config-wiring-audit/SKILL.md`.
- Touching scaled scenarios or TS1/TS2 validation:
  `.cursor/skills/scaled-network-validation-runbook/SKILL.md`.

## 4. State the implementation contract

Before editing, write the contract that will constrain the phase:

- Simulator-owned semantics that must not change.
- MDP elements touched or explicitly not touched: state variables, decision
  variables, exogenous information, transition function, and objective function.
- Candidate, wrapper, evaluator, or agent boundaries.
- Expected tensor shapes and device placement, especially `(B, |F|)`.
- Config, seed bundle, and artifact roots that define reproducible runs.
- Validation evidence required by `docs/agent_governance.md`.

For discovery phases, include:

- How the evaluator stays responsible for simulator construction, reset,
  rollout, scoring, baselines, seeds, and artifacts.
- How generated or candidate code is prevented from changing simulator,
  graph/config, demand, lead-time, rationing, cost, reward, KPI, rollout, or
  final-ranking semantics.
- How search, validation, and promotion seeds remain separated and hidden
  promotion seeds stay out of prompt context.

If any MDP mapping, simulator boundary, seed visibility rule, or artifact
ownership rule is ambiguous, stop before editing.

## 5. Verify the environment

Run environment verification unless the user asked for docs-only, review-only,
or planning-only work:

```bash
uv sync --extra dev
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
uv run python -m pytest --collect-only
uv run python -m ruff check src/ tests/
git config core.hooksPath .githooks
```

For GPU-sensitive phases, follow the Codex GPU Access Rules in
`docs/agent_governance.md`. A sandboxed CUDA failure is not proof that no GPU
exists.

Do not proceed with implementation on broken collection or lint unless the
phase is specifically about fixing that failure and the failure is recorded.

## 6. Establish the pre-edit baseline

Choose one baseline tier proportional to the phase:

- General implementation:

```bash
uv run python -m pytest -m "not gpu and not slow"
```

- Discovery/evaluator implementation: use existing targeted discovery, config,
  CLI, artifact, seed, and deterministic-smoke tests when present; otherwise
  record the missing tests as part of the phase work.
- Simulator or graph semantics: run affected unit/property/invariant tests and
  TS1/TS2 structure tests when scenario wiring can change.
- Docs-only setup: run the relevant docs script when present, such as
  `uv run python scripts/check_discovery_docs.py`.

If the chosen baseline fails before edits, stop and report the failure.

## 7. Create or confirm the branch

Run:

```bash
git status -sb
git branch --show-current
```

Then:

- If invoked by `.cursor/skills/implement-whole-plan/SKILL.md`, treat the
  parent coordinator as git owner. Do not create a new branch for the phase, and
  do not stage, stash, commit, push, merge, rebase, reset, or revert files. Only
  confirm that the current branch and dirty diff match the assigned phase.
- If starting from `main`, update it with `git pull --ff-only origin main` and
  create `phase-<n>-<short-title>`, for example
  `phase-1-deterministic-evaluator`.
- If resuming an existing branch, confirm the branch name and diff match the
  target phase. If they do not, stop and ask before continuing.
- Never stage, stash, commit, push, merge, rebase, reset, or revert during
  start-up unless the user explicitly asks.

## 8. Print the phase startup summary

Output one block containing:

- Target phase, status, and approval basis.
- Phase goal and phase bullets or acceptance text from `PLAN.md`.
- Branch name, whether newly created or resumed, and whether git is owned by the
  current phase agent or by an `implement-whole-plan` parent coordinator.
- Files or directories expected to change.
- References and repo skills read.
- Implementation contract from step 4.
- Environment verification and pre-edit baseline results.
- Initial validation plan for the phase.
- Open questions or stop conditions.

Implementation may begin only after the summary is clear and the user request
authorizes actual implementation, not just planning.
