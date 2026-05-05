---
name: finish-phase
description: Close out an approved inventory-lab phase by validating plan acceptance, discovery/evaluator contracts, simulator semantics, GPU behavior, seeds, artifacts, docs, and PR readiness. Use when the user asks to finish, close out, validate, prepare a PR for, or complete a phase with a /finish-phase-compatible workflow.
---

# Finish Phase

Follow this workflow after implementation. A user request to finish, complete,
or close out a phase includes approval to update `PLAN.md` phase bookkeeping
after acceptance checks pass; it does not approve starting the next phase. Stop
before merging, creating a PR, or starting the next phase unless the user
explicitly approves that action.

## 1. Re-read governing context and identify the target phase

Read:

1. `docs/agent_governance.md`
2. `PLAN.md`

Record:

- Target phase from the user request, or the current phase from `PLAN.md`.
- Phase status and phase-advance gate.
- Phase goal, required bullets, and acceptance text.
- Whether the phase is already marked complete.

If the requested closeout targets a future phase and `PLAN.md` still requires
explicit approval to work on that phase, stop unless the user clearly granted
that approval. If the phase is already complete, close only new changes that the
user explicitly scoped.

## 2. Audit the diff before validation

Run:

```bash
git status -sb
git diff --stat
git log --oneline main..HEAD
```

Classify changed files by surface:

- Discovery/evaluator/candidate/config/artifact/CLI.
- Simulator, env, rollout, actions, observations, costs, rewards, KPIs, policy.
- Graph, topology, scenario wiring, demand, lead time, costs, policy configs.
- Training, rollout buffer, DDP, multi-node, throughput.
- Docs, workflow skills, scripts, and tests.

Confirm the diff belongs to the target phase. If unrelated user changes are
present, do not stage or revert them; call out the mixed worktree and ask before
continuing with commit or PR steps.

## 3. Run focused diagnostics by changed surface

Run the smallest useful diagnostics first:

- Discovery/evaluator changes: targeted discovery tests when present, plus
  config and CLI tests. Cover static scan before import, invalid candidates
  failing closed, shape/device checks, score JSON, candidate records, artifact
  roots, baseline comparison, seed split separation, hidden promotion seed
  non-visibility, CRN behavior, and deterministic reruns when touched.
- Discovery config or seed bundles: affected config tests and seed-bundle tests.
  Verify search, validation, and promotion visibility matches
  `docs/config_schema.md`.
- Simulator-facing changes: affected unit tests plus invariant/property tests
  when semantics changed. Include seeded smoke or baseline/KPI sanity when
  rollout, cost, reward, policy, or KPI behavior changed.
- Graph/topology/scenario changes: affected graph/config tests and
  `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py`
  when those files exist and a broad suite will not be run.
- GPU hot-path changes: targeted CPU-safe tests first, then GPU-visible smoke or
  performance checks when GPU evidence matters. If sandboxing hides GPU access,
  rerun with real GPU visibility when available and report the execution mode.
- Docs/workflow/script changes: affected doc or workflow tests. For discovery
  documentation hygiene, run `uv run python scripts/check_discovery_docs.py`.

Fix failures caused by the phase diff and rerun the affected command. If a
failure is pre-existing, document the exact command and why it does or does not
block closeout.

## 4. Run the closeout gate

Use one closeout tier proportional to the phase:

```bash
uv run python -m pytest --collect-only -q
uv run python -m ruff check src/ tests/
```

For most code phases, also run:

```bash
uv run python -m pytest -m "not gpu and not slow"
```

Use the full suite when practical or when the phase changes shared simulator,
graph, evaluator, or training behavior broadly:

```bash
uv run python -m pytest -v
uv run python -m ruff check src/ tests/
```

Do not stack redundant marker subsets after a successful full suite unless a PR
needs an explicit proof line for a sensitive path.

## 5. Verify acceptance criteria explicitly

Create a checklist from the target phase in `PLAN.md`. If the phase lacks a
literal `Acceptance:` heading, use the goal, implementation bullets, and any
`Accept when...` sentence as the checklist.

For each item, mark:

- `PASS` with file path, test, artifact, or command evidence.
- `FAIL` with the blocking gap.
- `DEFERRED` only when `docs/future-work.md` or the phase spec records the
  intentional deferral.

Discovery closeout must also verify:

- Final evaluation uses original simulator `mean_total_cost` plus configured KPI
  decomposition, not shaped reward alone.
- Candidate-visible context excludes hidden promotion seed IDs and hidden stress
  configs.
- Score JSON, candidate record, resolved config snapshot, gate timing, baseline
  comparison, hardware/runtime metadata, and artifact paths are reproducible.
- TS1 readiness limitations are either resolved or explicitly labeled in
  evaluator output and prompt context.
- Generated candidates cannot mutate simulator, graph/config, demand, lead-time,
  rationing, cost, reward, KPI, rollout, or final-ranking semantics.

If any required item is `FAIL`, stop before PR drafting unless the user asks for
an incomplete status report.

## 6. Re-run boundary audits

Before drafting a PR, confirm:

- MDP mapping is stated for any simulator-facing, candidate-facing, reward,
  observation, action, evaluation, or policy change.
- Rollout and candidate `act()` hot paths avoid hidden CPU synchronization.
- Configs and artifacts, not hidden logic, define topology, demand, lead time,
  costs, baselines, seed bundles, budgets, model profiles, and execution
  settings.
- Baseline comparisons and trivial baselines are present when claims require
  them.
- No held-out promotion seeds, hidden stress scenarios, or evaluator internals
  leak into prompts or candidate-visible artifacts.
- Agent or LLM changes remain downstream of simulator evidence and human review.

## 7. Draft the PR or closeout report

Draft the PR body or closeout report with these sections:

- **Summary** - what changed, why, and whether any MDP element changed.
- **Files changed** - grouped by surface from step 2.
- **Validation** - every command run and PASS/FAIL result.
- **Acceptance criteria** - checklist from step 5.
- **Discovery evidence** - score/artifact/seed/baseline details when applicable.
- **Risks / follow-ups** - known limitations and any updates to
  `docs/future-work.md`.
- **Phase boundary** - the exact `PLAN.md` phase marker update: what phase is
  complete, what the next phase is, and whether the next phase is waiting for
  human approval or explicitly approved to start.

Do not push, create a PR, merge, or start the next phase unless the user
explicitly asked for that action.

## 8. Phase bookkeeping rules

After acceptance criteria pass, update `PLAN.md` as the phase source of truth
when the user asks to finish, complete, close out, or perform phase
bookkeeping:

- To mark a phase complete, update both the top `Current Phase` marker and the
  matching roadmap section status.
- The top `Current Phase` block must name the completed phase, mark it
  complete, and state the next roadmap phase that is waiting for human approval.
- To start the next phase, update `PLAN.md` only when the human explicitly
  approves moving to that phase; then set the top marker and roadmap status for
  that phase consistently.
- Keep phase status wording consistent between the top current marker and the
  roadmap section.
- Do not delete deferred work; record intentional deferrals in
  `docs/future-work.md`.

Commit bookkeeping only when the user asks for a commit, using the repo commit
attribution hook and a terse phase message.

## 9. Present final status

Print:

- Target phase and whether it is complete.
- Files changed.
- Validation commands and results.
- Acceptance checklist with PASS/FAIL/DEFERRED.
- PR title/body or closeout report.
- Any phase-gated, modeling, GPU, seed, artifact, or follow-up risks.

Then stop. Do not start the next phase without explicit approval.
