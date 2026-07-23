# Implementation Plan Blockers

## 2026-07-23T21:16:05Z — Final Review

- Plan: `plans/generic-sim-plan.md`
- Branch: `min-sim-changes`
- HEAD: `c144e8e4aed36bf68d97b1acd83c80f4ced2d4f2`
- Final-review base / run base: `e95246fbef4adbd03bf9355a90cffee8df6c5949`
- Completed phase pointer: `Phase 3 - Prove and document the POC workflow`
- Classification: `VALIDATION`
- State: all four implementation phases are complete and checkpointed; repository-wide final review is blocked.

### Blocking condition

The plan requires this exact final command to exit zero:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m mypy src
```

It exits `1` with nine errors in
`agent/src/skills/sequential-decision-analytics/scripts/render_decision_graph_html.py`
at lines 716, 725–727, 744, 761, 767, 769, and 782. That file is byte-identical
to the immutable run base and is unrelated to this plan. The final re-review
found no remaining branch-caused correctness finding, but returned `FINDINGS`
because the exact final validation command is not green. The plan does not
classify this failure as nonblocking.

### Complete implementation reports

#### Phase 0 - Migrate the reusable base experiment configs

- Completion: `COMPLETE`
- Files changed:
  - `inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml`
  - `inventory-lab/configs/evaluation/monte_carlo_lead_time.yaml`
  - `inventory-lab/configs/lead_times/actual_lead_time_distribution.yaml`
  - `inventory-lab/configs/simulator/ts1_lead_time_evaluation.yaml`
  - `inventory-lab/tests/unit/test_config.py`
- Result: added all four treatment-neutral TS1 configs without a treatment
  matrix; preserved evaluation, stochastic, and runtime values; added focused
  load, graph-compile, and component-assembly coverage without executing
  episodes.
- Write-surface exceptions: none.
- Risks or blockers reported by the implementation agent: none.

#### Phase 1 - Persist generic episode pairing provenance

- Completion: `COMPLETE`
- Files changed:
  - `inventory-lab/src/evaluation/monte_carlo.py`
  - `inventory-lab/src/evaluation/reporting.py`
  - `inventory-lab/tests/regression/test_evaluation.py`
  - `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`
- Result: every episode record now copies the existing
  `EpisodeSpec.rollout_seed`; the empty Parquet schema includes the field;
  policy-only and forecaster-aware provenance behavior is covered without
  changing seed derivation, rollout invocation, named streams, or simulator
  behavior.
- Write-surface exceptions: none.
- Risks or blockers reported by the implementation agent: none.

#### Phase 2 - Add the generic single-treatment worker

- Completion: `COMPLETE`
- Files changed:
  - `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
  - `agent/src/skills/experiment-workflow/references/worker-contract.md`
  - `agent/tests/test_experiment_treatment_worker.py`
- Result: implemented the fixed version-1 CLI, trusted local driver loading,
  strict parameter/result validation, validate-only behavior, atomic output
  ownership, manifest attribution, direct evaluator forwarding, and canonical
  process output. Final focused coverage contains 46 passing tests.
- Write-surface exceptions: none.
- Risks or blockers reported by the implementation agent after repairs: none.

#### Phase 3 - Prove and document the POC workflow

- Completion: `COMPLETE`
- Files changed:
  - `README.md`
  - `inventory-lab/README.md`
  - `agent/src/skills/experiment-workflow/SKILL.md`
  - `agent/src/skills/experiment-workflow/agents/openai.yaml`
  - `agent/src/skills/experiment-workflow/references/worker-contract.md`
  - `agent/tests/test_experiment_workflow_skill.py`
  - `inventory-lab/tests/regression/test_agent_treatment_worker.py`
- Result: four real worker subprocesses prove forecaster-aware and policy-only
  matched treatments, native artifacts, attributable manifests, distinct
  treatment-sensitive ordering behavior, and both pairing-evidence paths.
  Documentation and skill metadata match the implemented trusted-local POC.
- Write-surface exceptions: none.
- Risks or blockers reported by the implementation agent: GPU, scheduling,
  remote artifacts, automatic retries, and production hardening remain
  explicitly out of scope.

### Review and repair evidence

#### Phase-local reviews

- Phase 0 review: `CLEAR`; no findings or unverified risks.
- Phase 1 review: `CLEAR`; no findings or unverified risks.
- Phase 3 review: `CLEAR`; no findings or unverified risks.
- Phase 2 review cycle 1:
  - `R001 MEDIUM`: validate-only could create Python bytecode caches because
    suppression depended on the caller environment.
  - `R002 MEDIUM`: output-root existence checking was non-atomic and did not
    safely reject concurrent claims or dangling symlinks before evaluation.
  - Repair: disabled bytecode generation before repository/driver imports;
    atomically claimed the final output-root component and preserved failed
    roots. Re-review closed both findings.
- Phase 2 review cycle 2:
  - `R003 MEDIUM`: exponent overflow such as `1e400` could become infinity, and
    a driver could mutate parameters later used as provenance.
  - `R004 LOW`: Python-level stdout redirection did not capture native writes
    or inherited child-process stdout.
  - Repair: added strict finite canonical parameter snapshots and process-level
    file-descriptor redirection. Re-review closed `R003` and the unbuffered
    portion of `R004`.
- Phase 2 review cycle 3:
  - `R004 MEDIUM`: buffered C `printf` bytes could flush after stdout was
    restored and contaminate the JSON success stream.
  - Repair: flush native C stdio while stdout still targets stderr and add a
    real buffered-`printf` subprocess regression.
  - Fresh review verdict: `CLEAR`; no findings or unverified risks.

#### Repository-wide final reviews

- Initial final review finding `R001 MEDIUM`:
  - Location:
    `agent/src/skills/experiment-workflow/scripts/run_treatment.py` imports.
  - Evidence: the exact Agent mypy command reported three branch-created
    `import-not-found` errors for `inventory_lab.config`, `inventory_lab.envs`,
    and `inventory_lab.evaluation`.
  - Root cause: runtime editable-install package mapping was not discoverable
    through Agent mypy's filesystem traversal.
  - Impact: the worker's central cross-project boundary was not type-checked and
    the exact final command failed.
  - Required repair: expose the real Inventory Lab typed package without import
    suppressions.
- Final repair result: `REPAIRED`.
  - `agent/pyproject.toml` excludes only the worker from Agent's incompatible
    filesystem traversal.
  - `inventory-lab/scripts/run_mypy.py` checks the complete logical Inventory
    Lab package and the worker through the same package-aware view.
  - `inventory-lab/pyproject.toml` and `inventory-lab/src/py.typed` publish the
    package as typed.
  - A temporary wheel audit confirmed `inventory_lab/py.typed` is packaged.
  - The worker now has zero mypy errors.
- Fresh final re-review:
  - No branch-caused actionable correctness findings remain.
  - Every phase acceptance check passed.
  - `FINDINGS` was returned solely because the exact Agent mypy command still
    exits `1` on the unchanged legacy renderer.
  - Pre-existing observation: the renderer's nine errors are unrelated and
    were neither caused nor worsened by this branch.

### Current changed files and full-diff summary

The committed implementation from run base through `HEAD` changes the four
neutral configs, evaluator provenance/reporting, the generic worker and its
contract/tests, the real subprocess POC, skill metadata, and user
documentation. All phase product changes are checkpointed.

The current uncommitted final-review diff contains:

- `agent/pyproject.toml` — route the cross-workspace worker away from Agent's
  incompatible filesystem mypy pass.
- `inventory-lab/pyproject.toml` — package the PEP 561 marker.
- `inventory-lab/scripts/run_mypy.py` — make the package-aware default gate
  check Inventory Lab plus the worker.
- `inventory-lab/src/py.typed` — new empty PEP 561 marker.
- `plans/generic-sim-plan.md` — `Final Review: blocked`.
- `plans/generic-sim-plan.run.json` — matching blocked status.
- `blockers.md` — this coordinator-owned evidence.

No product file outside the final finding's owning typing/package contract was
changed. The unrelated sequential-decision renderer was not edited. No
write-surface exception was required in final repair mode.

### Validation evidence

#### Baseline

- `PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_forecast_monte_carlo_api.py tests/regression/test_installed_agent_orchestration.py -q -p no:cacheprovider`
  — exit `0`; 143 passed, 2 skipped.
- `PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src tests`
  — exit `0`.
- `PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q -k "test_cli or test_experiment_service"`
  — exit `0`; 54 passed, 187 deselected.
- `PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m ruff check src tests`
  — exit `0`.

#### Phase 0

- Focused config pytest — exit `0`; 1 passed, 134 deselected.
- Focused config Ruff — exit `0`.
- Scoped `git diff --check` — exit `0`.

#### Phase 1

- Evaluation and pairing pytest — exit `0`; 32 passed.
- Evaluation/test Ruff — exit `0`.
- Scoped `git diff --check` — exit `0`.

#### Phase 2

- Focused worker pytest:
  - initial run — exit `0`; 36 passed, 241 deselected.
  - after repair cycle 1 — exit `0`; 40 passed, 241 deselected.
  - after repair cycle 2 — exit `0`; 45 passed, 241 deselected.
  - after repair cycle 3 — exit `0`; 46 passed, 241 deselected.
- Agent Ruff after each implementation/repair cycle — exit `0`.
- `git diff --check` after each implementation/repair cycle — exit `0`.
- Worker `--help` probe — exit `0`; exact generic argument surface.
- Buffered-native stdout regression — exit `0`.

#### Phase 3

- Real treatment-worker subprocess pytest run 1 — exit `0`; 2 passed.
- Real treatment-worker subprocess pytest run 2 — exit `0`; 2 passed.
- Experiment workflow skill contract pytest — exit `0`; 1 passed, 287
  deselected.
- Focused Inventory Lab Ruff — exit `0`.
- Agent Ruff — exit `0`.
- `git diff --check` — exit `0`.

#### Initial final validation

- Inventory Lab focused integration pytest — exit `0`; 168 passed, 2 skipped.
- Agent worker pytest — exit `0`; 46 passed, 242 deselected.
- Inventory Lab non-GPU/non-slow suite — exit `0`; 835 passed, 25 skipped, 14
  deselected.
- Agent full pytest — exit `0`; 288 passed.
- Inventory Lab Ruff — exit `0`.
- Agent Ruff — exit `0`.
- Inventory Lab `scripts/run_mypy.py` — exit `0`; 51 source files.
- Agent `python -m mypy src` — exit `1`; 12 errors: three branch-created worker
  import errors and nine unchanged renderer errors.
- `git diff --check` — exit `0`.

#### Final repair diagnostics and post-repair final validation

- Focused worker through package-aware Inventory Lab mypy harness — exit `0`;
  one source file.
- Temporary Inventory Lab wheel build and `py.typed` archive audit — exit `0`.
- Inventory Lab focused integration pytest — exit `0`; 168 passed, 2 skipped.
- Agent worker pytest — exit `0`; 46 passed, 242 deselected.
- Inventory Lab non-GPU/non-slow suite — exit `0`; 835 passed, 25 skipped, 14
  deselected.
- Agent full pytest — exit `0`; 288 passed.
- Inventory Lab Ruff — exit `0`.
- Agent Ruff — exit `0`.
- Inventory Lab `scripts/run_mypy.py` — exit `0`; 51 package files plus one
  worker file.
- Agent `python -m mypy src` — exit `1`; nine errors, all in the unchanged
  sequential-decision renderer; no worker errors.
- `git diff --check` — exit `0`.

### Recovery attempted

The branch-created worker typing failure was repaired at the owning
cross-workspace package contract and independently re-reviewed. All affected
tests, lint, package-aware mypy, wheel packaging, and full final validation
commands were rerun. No automatic recovery was attempted for the remaining
errors because they are unrelated pre-existing code and `implement-plan`
forbids expanding into legacy issues without user approval.

### Remaining risks

- The exact final validation contract remains unsatisfied until the unchanged
  renderer's nine mypy errors are fixed or the plan is explicitly amended to
  classify that exact baseline failure as nonblocking.
- The current final typing repair is reviewed but intentionally uncommitted
  while the final review is blocked.
- No GPU validation is required by this POC plan.

### Decision or capability required to resume

Explicit user direction is required for one of these paths:

1. Authorize expanding scope to repair the nine pre-existing mypy errors in
   `agent/src/skills/sequential-decision-analytics/scripts/render_decision_graph_html.py`,
   then rerun all final gates and fresh final review; or
2. Authorize amending the executable plan's validation contract to classify
   this exact unchanged Agent mypy failure as nonblocking (or replace the exact
   command with a contractually scoped equivalent), then re-lint the plan,
   reconcile the ledger, rerun the revised final gates, and perform a fresh
   final review.

Without one of those decisions, the final review cannot be marked complete or
committed.
