---
name: code-fix
description: Implement senior-quality root-cause fixes for HIGH, MEDIUM, and NIT findings from inventory-lab code-review.md with safeguards for discovery/evaluator work, simulator semantics, GPU hot paths, tests, artifacts, git workflow, and roadmap alignment. Use when the user asks to fix review findings, run /code-fix parity, address a generated code review audit, or complete implement-whole-plan final review fixes.
---

# Code Fix

Read `code-review.md` and implement HIGH, MEDIUM, and NIT fixes. Do not commit
changes unless explicitly asked. This workflow is the authoritative body for the
Claude `/code-fix` command. It can run at any time; `PLAN.md` is roadmap
context, not an execution gate.

Fix root causes, not symptoms. A valid fix should repair the owning contract,
data model, API boundary, execution path, validation gap, or workflow rule that
caused the finding. Avoid bandaids such as loosening assertions, deleting tests,
catching and ignoring errors, silently dropping invalid artifacts, adding
one-off command-path special cases, widening permissions, or changing docs to
make a defect appear intentional.

## Step 1. Load governing context

Read these first:

1. `docs/agent_governance.md`
2. `PLAN.md`
3. `code-review.md`

If `code-review.md` does not exist, stop immediately and tell the user:
"No code-review.md found. Run `/code-review` first to generate findings."

Record the roadmap context from `PLAN.md`, but do not use roadmap status as a
fix gate. Start and finish lifecycle work is handled by the `start-phase` and
`finish-phase` workflows.

Use senior-quality git workflow:

- Run `git status -sb` before editing and record dirty files.
- Preserve unrelated user changes. Do not stage, commit, push, merge, stash,
  reset, or revert unless the user explicitly requested that exact operation.
- Before editing a file with existing local changes, read the relevant diff and
  work with it instead of overwriting it.
- Stage only intended files when a user explicitly requests a commit.
- Run targeted validation before any requested commit, and include validation
  evidence in the final response or commit/PR body when applicable.

Read additional docs according to the findings:

- `docs/algorithmic-discovery/discovery-subsystem.md` for discovery configs,
  evaluator, candidate loading, score JSON, candidate records, artifacts, seed
  policy, gate cascade, TS1/TS2 target configs, and promotion rules.
- `docs/config_schema.md` for config models, validators, discovery seed bundles,
  and config wiring.
- `docs/math_appendix.md` for simulator logic or simulator-facing actions,
  observations, rollout, costs, rewards, KPIs, policies, or evaluator adapters.
- `docs/data_contract.md` and `configs/networks/COMPILED_GRAPH_SPEC.md` for
  graph compilation, masks, topology, SKU eligibility, or scenario wiring.
- `docs/simulator_tests.md` for validation layers.
- `docs/training_rules.md` for PPO, rollout buffers, trainable candidates,
  reward shaping, curricula, or candidate training recipes.
- `docs/agent_roles_and_routing.md` for agent orchestration, prompt context, LLM routing,
  NVIDIA Inference API, optional NIM, NeMo Agent Toolkit settings, held-out seed
  visibility, or generated artifacts.
- `docs/future-work.md` when a finding mentions TS1 readiness, known baseline
  calibration limits, observation limits, or deferred GPU synchronization work.

## Step 2. Parse findings and fix eligibility

Parse all HIGH, MEDIUM, and NIT findings. Treat headings containing `[BLOCKER]`
as the first HIGH findings to fix. NIT findings are auto-fixed by this workflow
when they are actionable; only skip a NIT when it is a roadmap implementation
request, a modeling proposal, or otherwise deferred or investigatory under the
classification rules below.

If there are no HIGH, MEDIUM, or NIT findings, stop and tell the user: "No
issues to fix. code-review.md has no HIGH, MEDIUM, or NIT findings."

Before editing, classify each finding:

- **Actionable fix** - the finding is concrete, scoped, and has enough evidence
  to fix safely.
- **Roadmap implementation request** - the finding asks to build missing
  roadmap functionality rather than repair an implemented behavior.
- **Modeling proposal** - changes simulator transition, action semantics,
  demand, lead time, supplier behavior, lost-sales/backorder behavior, rationing,
  inventory nonnegativity, cost, reward, KPI, or graph/config semantics.
- **Deferred or investigatory** - the finding needs a decision, extra evidence,
  or a wider modeling review.

Proceed with actionable fixes. If a finding is a roadmap implementation request,
only implement it when the review and user request give enough scope to do so;
otherwise mark it `DEFERRED` with the missing scope. If a finding is a modeling
proposal, do not implement it unless the user explicitly approved simulator
modeling work.

For every actionable finding, extract the review's `Root cause`. If the root
cause is missing or too vague to guide a durable fix, inspect the code and docs
until you can state it. If you still cannot identify a root cause, mark the
finding `DEFERRED` with the missing evidence rather than applying a speculative
or cosmetic patch.

## Step 3. Plan fixes before editing

For each actionable finding, write a short local plan before editing:

- Governance/spec trace from `code-review.md`.
- Root cause from `code-review.md`, corrected if deeper inspection shows a more
  accurate cause.
- Files expected to change.
- Senior-quality fix strategy that resolves the root cause across all relevant
  call paths, not just the observed failing case.
- Bandaid fixes explicitly avoided.
- Validation command or artifact check that will prove the fix.

Use the following domain checks:

- **Simulator or simulator-facing fixes.** Restate the affected simulator
  contract section. State which MDP elements change or confirm none change:
  state variables, decision variables, exogenous information, transition
  function, and objective function. Identify tensor shapes and device placement.
  Stop if the MDP mapping is unclear.
- **Discovery evaluator fixes.** Confirm the evaluator remains the owner of
  simulator construction, reset, rollout, cost aggregation, seed assignment,
  baseline comparison, and artifact writing. Candidate code must remain unable
  to redefine simulator semantics or final ranking metrics.
- **Candidate execution fixes.** Preserve the static scan before import, import
  allow-list, forbidden-symbol denylist, runtime guards, timeout behavior,
  artifact-root write limits, and fail-closed categories from the discovery
  spec. Candidate `act()` must return finite nonnegative `(B, |F|)` tensors on
  the expected device.
- **Seed and prompt-context fixes.** Preserve search, validation, and promotion
  seed separation. Promotion seed IDs, hidden stress configs, and per-seed
  promotion traces must not become candidate-visible.
- **Score, record, and artifact fixes.** Keep score JSON, candidate record,
  gate entries, baseline comparisons, hardware/runtime metadata, resolved config
  snapshots, and artifact paths reproducible enough to rerun without chat
  history.
- **Wrapper, integration, or training fixes.** Confirm wrappers do not become
  the source of simulator truth. Reward shaping and curricula may affect
  training only; final evaluation stays original simulator `mean_total_cost`
  plus configured KPI decomposition.
- **Config and topology fixes.** Confirm dimensions, masks, `|F|`, paths, seed
  bundles, and budgets come from validated config or compiled graph artifacts.
- **Dead-code or abstraction fixes.** Confirm no module depends on removed code
  and no documented roadmap step relies on the extension point being removed.
- **Tests or docs fixes.** Confirm the change improves automated validation,
  plan alignment, or discoverability without changing simulator semantics.

## Step 4. Implement fixes

Implement all actionable BLOCKER/HIGH findings first, then actionable MEDIUM
findings, then actionable NIT findings. NIT fixes still go through the same
domain checks in Step 3, the same safeguards in this step, and the same
validation in Step 5; their lower severity does not relax simulator,
discovery, GPU, seed, artifact, or wrapper rules.

For each fix:

1. Make the smallest coherent change that resolves the root cause.
2. Preserve repo naming decisions: discovery is the implementation namespace;
   retired pre-discovery namespace names are compatibility pointers only.
3. Do not broaden candidate import permissions, prompt context, filesystem
   access, network access, or simulator mutation scope to make a test pass.
4. Do not add wrapper-owned feasibility, cost, reward, transition, stochastic
   process, or KPI semantics.
5. Keep rollout and candidate `act()` hot paths GPU-native.
6. Prefer existing config models, serializers, CLI patterns, and test fixtures.
7. Leave unrelated user changes untouched.
8. Update tests at the same contract boundary as the fix. Do not weaken tests to
   match broken behavior.
9. Remove temporary compatibility or one-off branches unless they are required
   for a documented public contract.

## Step 5. Run validation

Run validation in layers, from most targeted to broadest. Use one validation
tier for the job at hand; do not stack many broad suites unless diagnostics
require it.

Minimum for every code fix:

```bash
uv run python -m pytest --collect-only -q
uv run python -m ruff check src/ tests/
```

Then run targeted tests for each touched area:

- Discovery evaluator, candidate loading, score JSON, candidate records,
  artifacts, seed bundles, or `discover-evaluate`: run the relevant
  `tests/regression/test_discovery_*.py` tests when present, plus affected config and CLI
  tests. Include tests for invalid candidates failing closed, static scans
  before import, hidden promotion seed non-visibility, CRN behavior, artifact
  schema, baseline comparison, and deterministic reruns when the fix touches
  those surfaces.
- Discovery config models or seed bundles: run affected config tests and any
  discovery seed-bundle tests. Confirm search, validation, and promotion split
  names and candidate visibility match `docs/config_schema.md`.
- Simulator, transition, cost, rationing, demand, lead time, KPI, action,
  observation, rollout, or policy behavior: run affected unit tests, at least
  one invariant/property test when semantics changed, one seeded smoke rollout
  if available, and a baseline sanity or KPI-oriented test when cost or policy
  behavior changed.
- Graph compilation, topology CSVs, scenario wiring, masks, dimensions, or
  policy config wiring: run affected graph/config tests and
  `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py`
  when those files exist and a full suite will not be run.
- GPU hot-path changes: run the targeted CPU-safe test first. If GPU evidence
  matters, verify GPU visibility with `nvidia-smi -L` and
  `uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"`,
  then run the relevant GPU smoke or performance test. If the sandbox hides GPU
  access, rerun with real GPU access when available and report the gap.
- Docs-only or workflow-only fixes: run the affected documentation or workflow
  checks when present. For discovery documentation hygiene, run
  `uv run python scripts/check_discovery_docs.py`.

After targeted checks, run one broad regression gate when practical:

```bash
uv run python -m pytest -m "not gpu and not slow"
uv run python -m ruff check src/ tests/
```

If full-suite validation is more appropriate and practical, use:

```bash
uv run python -m pytest -v
uv run python -m ruff check src/ tests/
```

If any test fails:

1. Diagnose whether the failure is caused by the fix or was pre-existing.
2. If caused by the fix, correct the fix and rerun the affected command.
3. If pre-existing, document the exact failing command/test and whether it
   blocks confidence in the fix.
4. Fix pre-existing failures only when clearly in scope and low risk; otherwise
   mark the related finding as deferred or partially validated.

## Step 6. Update `code-review.md`

Update `code-review.md` in place. For each addressed finding, append:

```text
- **Status:** FIXED - <brief description of what changed>
```

For any finding that could not be safely fixed, append:

```text
- **Status:** DEFERRED - <reason why the fix was not applied>
```

For any finding that was only partially validated, append:

```text
- **Status:** PARTIALLY VALIDATED - <remaining validation gap>
```

Do not delete `code-review.md`; it is the audit trail for what was fixed,
deferred, and how validation turned out.

## Step 7. Present results

Print a summary to the user:

- Number of findings fixed, deferred, and partially validated.
- Files modified.
- Validation commands and results.
- Whether any roadmap implementation or modeling work was skipped.
- Any risks or follow-up items.

Do not commit changes unless the user explicitly asks.
