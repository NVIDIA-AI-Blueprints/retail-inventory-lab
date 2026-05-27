# Discovery Workflow Blocker Findings

Generated: 2026-05-27 UTC

Context: `/run-discovery-workflow-and-repair-errors` was run against the
README `### Runnable discovery workflow` command block with a fresh
`artifacts/discovery/ts1_run/` at every attempt. The workflow journal is:

- `artifacts/discovery/repair_workflows/discovery_repair_20260527T170558Z_6cc72df/journal.jsonl`

Current status: blocked at the parent gate after attempt 4. The latest repair
fixed the OpenCode timeout root cause, but the exact command rerun surfaced a
new generated-candidate `invalid_interface` failure. Because the repair was
`PARTIALLY_VALIDATED: yes`, was not a stale-generated-artifact case, and was not
an environment blocker, the parent workflow stopped before spending the final
repair slot.

Git mode: audit. No commits were made.

## Current Stop State

Last failing README step:

```bash
uv run inventory-lab discover-implement-candidate \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --task-packet task_1d6e30461df8.json \
  --gate ts1_search_ranking
```

Last command log:

- `artifacts/discovery/repair_workflows/discovery_repair_20260527T170558Z_6cc72df/logs/attempt_004_step_009.log`

Observed result after the latest repair:

- The original OpenCode timeout no longer reproduced.
- OpenCode completed and produced candidate outputs.
- Review then rejected the generated candidate with:
  `invalid_interface`.
- The sanitized smoke failure was:
  `TypeError: must be real number, not builtin_function_or_method`.

Workflow classification at stop:

- `blocked_parent_gate_partial_validation`

## Attempt Timeline

### Attempt 1

Progress:

- Passed discovery docs check.
- Passed `discover-contract-check` with zero diagnostics.
- Passed built-in `builtin:no_order` review.
- Passed `baseline_smoke` evaluation.
- Wrote TS1 ranking baseline pack.
- Wrote NAT-generated ideas.
- Selected centralized MLP idea
  `idea_centralized_mlp_99c83a866fc0`.
- Wrote one task packet: `task_270d17a3eef4.json`.

Failure:

- Step 9, `discover-implement-candidate`, failed in review with:
  `invalid_interface`.

Root cause:

- Candidate API contract drift. The review/evaluator candidate API requires
  both `reset()` and `act()`, but the candidate-visible OpenCode prompt
  contract only required `act(observation, context)`.

Accepted repair:

- Added `reset(*, batch_size: int, device: str)` to shared OpenCode prompt
  required tokens, prompt rendering, NAT prompt validation/guidance, and
  regressions.

Validation:

- Focused prompt, harness, task-packet, NAT, live-smoke, and contract-check
  selectors passed in the repair worker.
- `uv run python -m pytest --collect-only -q` passed.
- `uv run python -m ruff check src/ tests/` passed.
- `git diff --check` passed.

Parent-gate result:

- Accepted as a stale-generated-artifact case because the exact rerun failed
  only on a prompt artifact generated before the source fix.

### Attempt 2

Progress:

- Clean restart from command 1 after wiping `artifacts/discovery/ts1_run/`.
- Passed the same preflight and smoke steps.
- Selected centralized MLP idea
  `idea_centralized_mlp_b46d2d9a0a4a`.
- Wrote task packet `task_e9c135d96d23.json`.
- `discover-implement-candidate` advanced past the previous review rejection
  and reached evaluator Monte Carlo work.

Failure:

- Step 9 failed with:
  `hidden_cpu_sync`.
- Candidate `act()` CUDA timing ratio exceeded the configured budget.

Root cause:

- Candidate-facing action-width contract drift. Prompt/task-packet surfaces
  exposed alternate visible gate shapes but did not require neural candidates
  to derive the action width from `context.action_dim`, allowing oversized
  action internals in TS1 candidates.

Accepted repair:

- Made `context.action_dim` the explicit candidate-visible source of truth for
  action-width outputs, final action projections, and action-shaped buffers.
- Added a neural static-scan rejection for candidates that do not use
  `context.action_dim`.
- Updated prompt/task-packet/NAT/OpenCode contract coverage.

Validation:

- Focused static-scan and prompt-contract tests passed in the repair worker.
- `tests/regression/test_discovery_nat_config.py -q` passed.
- `uv run python -m pytest --collect-only -q` passed.
- `uv run python -m ruff check src/ tests/` passed.
- `git diff --check` passed.

Parent-gate result:

- Accepted as a stale-generated-artifact case because the exact rerun failed
  only on a prompt artifact generated before the source fix.

### Attempt 3

Progress:

- Clean restart from command 1 after wiping `artifacts/discovery/ts1_run/`.
- Passed docs, contract preflight, review, smoke evaluation, baseline,
  suggestion, planning, task-packet selection, and candidate implementation.
- Selected centralized MLP idea
  `idea_centralized_mlp_67d593ebadbe`.
- Wrote task packet `task_df3eeeecb6c4.json`.
- Step 9, `discover-implement-candidate`, exited 0.
- Step 10, `discover-trainable-checkpoint`, completed PPO training and
  evaluator rollout.

Failure:

- Step 10 failed after training/evaluation during evidence packaging.
- The failure was a hidden promotion seed redaction boundary: candidate
  evidence source artifact handling treated a raw `.pt` checkpoint as a
  planning source artifact.

Root cause:

- Candidate evidence memory included raw training checkpoints as source
  artifact refs. Checkpoints are opaque reproducibility payloads; structured
  candidate records already carry checkpoint path, hash, selected metric, and
  training-stage evidence.

Accepted repair:

- Excluded `checkpoint_path` from candidate evidence source artifact refs.
- Kept structured checkpoint metadata available through candidate records and
  workflow artifacts.
- Kept fail-closed hidden-seed scans on included source artifacts and final
  evidence packs.

Validation:

- Added and passed
  `test_candidate_evidence_excludes_opaque_checkpoint_source_refs`.
- `tests/regression/test_discovery_evidence_memory.py -q` passed.
- `uv run python -m pytest --collect-only -q` passed.
- `uv run python -m ruff check src/ tests/` passed.
- `git diff --check` passed.
- Exact failing command rerun exited 0.

Parent-gate result:

- Accepted. This was a fully validated source fix for the failing command.

### Attempt 4

Progress:

- Clean restart from command 1 after wiping `artifacts/discovery/ts1_run/`.
- Passed docs, contract preflight, review, smoke evaluation, baseline,
  suggestion, planning, and task-packet selection.
- Selected centralized MLP idea
  `idea_centralized_mlp_c2c88ea5dca5`.
- Wrote task packet `task_1d6e30461df8.json`.

Initial failure:

- Step 9 failed with:
  `OpenCode implementation failed: timeout`.
- OpenCode exceeded the configured timeout before producing accepted candidate
  outputs.

Root cause found by repair worker:

- Repo-owned OpenCode workspace read boundary was not fail-closed for
  candidate-invisible repo paths. OpenCode spent the configured 300-second
  budget reading source, docs, and configs before writing candidate outputs.

Repair produced:

- Explicit read-deny permissions for candidate-invisible repo surfaces such as
  `src/**`, `docs/**`, `configs/**`, governance files, scripts, tests, and lock
  files.
- Session telemetry audit rejecting completed read-tool paths outside the
  controlled candidate workspace.
- Harness tests for explicit repo read denies, completed out-of-workspace read
  rejection, and allowed permission-denied outside read attempts.

Validation:

- Targeted harness tests passed.
- `tests/unit/test_opencode_harness.py` passed.
- `uv run python -m pytest --collect-only` passed.
- `uv run python -m ruff check src/ tests/` passed.
- `git diff --check` passed.

Parent-gate issue:

- Exact failing command rerun no longer timed out, but it still exited 1 with a
  new downstream generated-candidate review failure:
  `invalid_interface`.
- Sanitized smoke failure:
  `TypeError: must be real number, not builtin_function_or_method`.
- The repair report was `PARTIALLY_VALIDATED: yes`.
- It was not `STALE_GENERATED_ARTIFACT: yes`.
- It was not `ENVIRONMENT_BLOCKED: yes`.

Parent-gate result:

- Rejected by the parent gate.
- Workflow stopped before continuing because the repair skill allows acceptance
  of partial validation only for environment blockers or stale generated
  artifacts under the run directory.

## Accepted Source Fixes In Worktree

The following repair surfaces are currently modified and unstaged:

- `implementation-notes.html`
- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/evidence_memory.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/static_scan.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_evidence_memory.py`
- `tests/regression/test_discovery_nat_config.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_review.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/unit/test_opencode_harness.py`

## Remaining Blocker

The workflow cannot be marked complete. The remaining blocker is the new
generated-candidate `invalid_interface` failure observed after the OpenCode
workspace read-boundary repair.

Open question before continuing:

- Accept the OpenCode timeout fix despite partial validation, then spend the
  final repair slot on the new `invalid_interface` failure; or stop here and
  review the accumulated source repairs first.

Recommended next repair scope if continuing:

- Use the exact latest failing command and handoff artifact as the failure
  source.
- Diagnose why the generated candidate smoke `act()` path raised:
  `TypeError: must be real number, not builtin_function_or_method`.
- Preserve the tightened prompt, action-width, checkpoint-evidence, redaction,
  and OpenCode workspace-boundary contracts.
- Do not relax static scan, review, evaluator, prompt, artifact, seed, or
  workspace validators.

## Validation Evidence Already Collected

Environment bootstrap:

- `uv sync --extra dev` passed.
- Package import printed version `0.1.0`.
- `uv run python -m pytest --collect-only` passed.
- `uv run python -m ruff check src/ tests/` passed before the workflow.
- `git config core.hooksPath .githooks` passed.
- Runtime compute device was `cuda`.
- `nvidia-smi -L` showed 8 NVIDIA H100 PCIe GPUs.
- PyTorch reported CUDA available with 8 devices.

Workflow preflight:

- `discover-contract-check configs/discovery/baseline.yaml --output artifacts/discovery/contract_checks/ts1_contract_preflight.json`
  passed with zero diagnostics on each executed attempt.

Repair validations:

- Each accepted repair ran focused regression tests.
- Each accepted repair ran `uv run python -m pytest --collect-only`.
- Each accepted repair ran `uv run python -m ruff check src/ tests/`.
- Each accepted repair ran `git diff --check`.

## Archived Prior Phase 5 Findings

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
