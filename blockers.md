# Phase 5 Blocker Findings

Generated: 2026-05-27 UTC

Context: `PLAN.md` Phase 5, "End-To-End Validation And Operator Runbook", is
blocked. The phase acceptance criteria require the non-live validation gate to
pass and live validation to be either completed or explicitly blocked by a named
external contract.

## Summary

Status after the 2026-05-27 repair: the blockers identified in this file are
resolved. The original failures were caused by repo contract drift across
promotion-gate orchestration, neural candidate fixture/config boundaries,
shipped experiment config coverage, promotion-preview redaction evidence, and
the live OpenCode hello-world smoke using a plain script where the harness
requires a static-scan-clean candidate module.

The pre-repair observations are retained below for auditability.

## Validation Evidence

Passed:

- `uv run python scripts/check_discovery_docs.py`
- `uv run python -m pytest tests/regression/test_agent_governance_docs.py -q`
  -> 16 passed
- `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py -q`
  -> 111 passed
- `uv run python -m ruff check src/ tests/`
- `git diff --check`
- `uv run python -m pytest --collect-only -q` -> 1937 collected
- CUDA evidence was available during the Phase 5 run: 8 NVIDIA H100 PCIe GPUs
  visible and `torch.cuda.is_available()` true.
- NAT model smoke passed with the configured `.env` file. No secret value was
  printed or recorded.

Post-repair passed:

- Focused blocker suite -> 9 passed
- `uv run python -m pytest tests/unit/test_config.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_search_controller.py tests/regression/test_discovery_trainable.py -q`
  -> 181 passed
- `uv run python -m pytest -m "not gpu and not slow"` -> 1862 passed,
  3 skipped, 74 deselected
- `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py -q`
  -> 111 passed
- `uv run python -m pytest tests/regression/test_discovery_live_opencode_smoke.py tests/unit/test_opencode_harness.py tests/regression/test_discovery_opencode.py -q`
  -> 34 passed, 3 skipped
- `INVENTORY_LAB_RUN_LIVE_OPENCODE_HELLO_WORLD=1 uv run python -m pytest tests/regression/test_discovery_live_opencode_smoke.py::test_live_opencode_hello_world_smoke_writes_program_at_workspace_root -q`
  -> 1 passed

Pre-repair failed or blocked:

- `uv run python -m pytest -m "not gpu and not slow"` -> 9 failed, 1851
  passed, 3 skipped, 74 deselected.
- `opencode` CLI lookup failed; live OpenCode smoke and long-running 10-NN
  workflow evidence are blocked until OpenCode is installed and authenticated.

## Findings

### 1. Experiment-tree promotion staging does not cover an unselected evaluated candidate

Failing test:

- `tests/regression/test_discovery_experiment_tree.py::test_runner_tree_stages_all_promotion_evaluated_candidates`

Observed failure:

- `StopIteration` at the test line that expects at least one `result.nodes`
  entry not present in `result.selected`.

Why it blocks Phase 5:

- The broad validation suite cannot prove that promotion-stage replication and
  aggregation nodes are written for every promotion-evaluated candidate.

Repair target:

- Inspect discovery runner selection and experiment-tree promotion staging.
  Determine whether the runner is selecting all promotion-evaluated candidates
  unexpectedly or whether unselected evaluated candidates are no longer retained
  in `result.nodes`.

Repair result:

- The runner now fixes "existing promotion pool" mode at run start. Fresh
  promotion-gate runs no longer switch into exhausted-pool behavior after the
  first generated candidate.

### 2. Human-selected NN ideas are rejected by a direct-policy-only planning config

Failing tests:

- `tests/regression/test_discovery_human_interaction.py::test_interactive_idea_selection_records_explicit_human_choice`
- `tests/regression/test_discovery_human_interaction.py::test_selector_stop_conditions_and_budgets_are_explicit`

Observed failures:

- `ValueError: selected idea representation is not allowed by discovery config`
- The selected ideas declare `gnn_policy`, while the fixture config allows only
  `policy_search_representations=['direct_policy']`.

Why it blocks Phase 5:

- The broad suite cannot prove that explicit human idea selection and selector
  budget/stop-condition paths still produce task packets under the revised NN
  discovery workflow.

Repair target:

- Align the human-interaction fixture config with the neural idea tags it
  selects, or update the planning behavior/tests so direct-policy-only configs
  fail closed intentionally before task-packet generation.

Repair result:

- Human-selection fixtures now use neural policy-search representations,
  `opencode_candidate`, and `raw_representation`, matching the ideas they
  select.

### 3. Planning fixtures use neural representations without `raw_representation`

Failing tests:

- `tests/regression/test_discovery_ideas_selector.py::test_discover_suggest_and_plan_candidates_write_planning_artifacts`
- `tests/regression/test_discovery_ideas_selector.py::test_planning_uses_live_catalog_not_stale_archive_records`
- `tests/regression/test_discovery_ideas_selector.py::test_large_idea_catalog_planning_input_is_bounded`
- `tests/regression/test_discovery_ideas_selector.py::test_large_candidate_evidence_pack_planning_input_is_bounded`

Observed failures:

- `ValueError: centralized_mlp requires raw_representation action format`

Why it blocks Phase 5:

- The broad suite cannot prove the planning artifacts, live idea catalog, and
  bounded context pack paths are still valid because the fixture config chooses
  neural policy representations while allowing only `simulator_action`.

Repair target:

- Align the planning fixture config with the Phase 1 neural candidate contract:
  neural `centralized_mlp`, `decentralized_mlp`, and `gnn_policy`
  representations require `raw_representation`. If a test is meant to exercise
  simulator-action policies, it should avoid selecting neural representations.

Repair result:

- Discovery config validation now rejects neural representation configs that do
  not allow `raw_representation`; planning fixtures were aligned with that
  fail-closed contract.

### 4. A shipped experiment references a missing training config

Failing test:

- `tests/regression/test_tracking.py::TestExperimentConfigTracking::test_shipped_experiments_enable_both_backends`

Observed failure:

- `FileNotFoundError: Sub-config file not found: /home/shadeform/git/inventory-lab/configs/training/ppo_small_ts1_multigpu_my_run1_r90_4x_klguard.yaml`

Reference:

- `configs/experiments/ts1_multigpu_my_run1_r90_4x_klguard_experiment.yaml`
  contains:
  `training: configs/training/ppo_small_ts1_multigpu_my_run1_r90_4x_klguard.yaml`

Why it blocks Phase 5:

- The broad suite loads every shipped experiment YAML. Every shipped experiment
  must be self-contained and loadable before tracking backend assertions can
  run. This is not about running the long training job during Phase 5.

Repair target:

- Add the missing training YAML if the experiment is still shipped, or update
  the experiment to reference an existing validated training config. Do not
  weaken the loader or skip the experiment silently.

Repair result:

- Added the missing shipped training YAML referenced by the experiment. The
  file is loadable configuration evidence only; no long training-run claim is
  made by this repair.

### 5. Promotion launch preview now requires run-summary redaction evidence

Failing test:

- `tests/smoke/test_launch_preview.py::test_discover_promote_preview_checks_candidate_store`

Observed failure:

- The test expected `preview.dry_run_status == "passed"`, but the preview
  returned `failed`.
- The preview issue is:
  `Cannot verify hidden promotion seed redaction: <run>/run_summary.json is missing.`

Why it blocks Phase 5:

- The launch preview cannot prove hidden promotion seed redaction from a minimal
  `candidate_store.json`-only run directory. That means the UI smoke contract and
  the newer redaction evidence requirement disagree.

Repair target:

- Decide whether promotion preview should require `run_summary.json` for hidden
  seed redaction checks, or whether the test fixture should include the minimum
  required run summary artifact. Preserve hidden-seed fail-closed behavior.

Repair result:

- Kept the preview fail-closed redaction requirement and updated the smoke
  fixture to provide the minimal `run_summary.json` evidence source.

### 6. OpenCode live validation was externally unavailable, then exposed a smoke contract mismatch

Blocked command:

- `INVENTORY_LAB_RUN_LIVE_OPENCODE_HELLO_WORLD=1 uv run python -m pytest tests/regression/test_discovery_live_opencode_smoke.py::test_live_opencode_hello_world_smoke_writes_program_at_workspace_root -q`

Pre-repair observed blocker:

- `opencode` CLI is not installed in the environment.

Post-install observed failure:

- After OpenCode was installed and authenticated, the live smoke reached the
  repo harness but failed because the hello-world prompt asked OpenCode for a
  plain script. The harness treats the manifest's `candidate_module` as a real
  candidate artifact and requires the prompt/output to preserve
  `CandidatePolicy`, `CANDIDATE_METADATA`, task-packet, metadata-template, and
  hot-path forbidden-API contracts.

Why it blocks Phase 5:

- Phase 5 requires live validation to be either completed or explicitly blocked.
  This blocker is external to the repository code. The blocked status is valid,
  but live OpenCode evidence cannot be claimed.

Repair target:

- Install and authenticate the `opencode` CLI, then rerun the live smoke. Only
  run the long 10-NN workflow after the broad non-live validation failures above
  are resolved or explicitly assigned.

Repair result:

- The hello-world smoke prompt now maps `hello-world.py` to the candidate-module
  contract, emits an executable static-scan-clean candidate module, and the
  harness grants read permission to manifest-allowlisted output paths. The live
  OpenCode hello-world smoke passes.
