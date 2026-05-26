# Discovery Workflow Blockers

Review scope: `README.md`, `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`, and directly referenced discovery runner, selector, promotion, and config contracts. All high/medium root-cause blockers below are resolved for the runnable workflow goal: discover, train, validate, and promotion-review a new artifact-backed candidate against the configured `(s, S)` baseline without changing simulator semantics or exposing hidden promotion seeds.

## 1. Resolved - Authoritative workflow omits the ranking trainable/checkpoint path

**Fix:** The fenced `README.md` runnable workflow now includes `discover-trainable-checkpoint` in Step 6 with `--stage ts1_ranking_training`. The run-discovery repair skill no longer treats the trainable tier as operator-only; it resolves and runs the trainable command from the authoritative block.

**Evidence:** `README.md` Step 6 trains and registers a checkpoint-backed centralized MLP candidate; `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md` explicitly calls out the ranking-eligible trainable command as part of verbatim execution.

## 2. Resolved - Default discovery runner cannot generate neural policy-search candidates

**Fix:** The runner now treats neural policies as artifact-backed candidates, not smoke templates. `RunnerNode` can carry a run-local `discovery_config_path`, the trainable checkpoint workflow writes that path into the candidate store, and `discover-run` can schedule accepted trainable workflow handoffs from `trainable_checkpoints/*/workflow.json` using the derived trainable discovery config. OpenCode handoffs remain artifact-backed, and smoke templates remain limited to smoke-only representations.

**Evidence:** `tests/regression/test_discovery_runner.py::test_runner_schedules_trainable_checkpoint_workflow_handoff` proves the default runner schedules a `trainable_policy` centralized MLP handoff and evaluates it with the workflow-owned trainable config instead of fabricating a neural template.

## 3. Resolved - Held-out promotion run can stop immediately because it resumes a larger TS1 store with a smaller budget

**Fix:** Explicit promotion-gate runner budgets now count promotion-split evaluator evidence, not all historical TS1 search evaluations, when resuming a populated run. The runner selects passed retained finalists for held-out re-evaluation, forwards each node's artifact-owned config path, and records passed promotion aggregation/replication evidence in the experiment tree from the evaluator score.

**Evidence:** `tests/regression/test_discovery_runner.py::test_runner_resumed_promotion_gate_ignores_search_budget_count` starts with three search evaluations, then resumes with `--max-candidates 1 --gate held_out_promotion --single-gate` and performs exactly one promotion evaluation instead of stopping at the search count. `test_runner_single_gate_promotion_request_stores_promotion_score` verifies the promotion experiment-tree aggregation node is passed and metric-backed.

## 4. Resolved - TS2 stress validates `builtin:no_order`, not the selected finalist, and may not reach TS2

**Fix:** The README Step 7 command now resolves `DISCOVERY_FINALIST_CANDIDATE_REF` through `discover-select-candidate --eligibility ts2-finalist --format candidate-ref`, passes that artifact-backed candidate to `discover-evaluate`, and includes `--single-gate` for the `ts2_scaled_stress` gate. The selector has a typed TS2-finalist mode that excludes built-ins and prefers OpenCode/trainable mechanisms over deterministic smoke probes.

**Evidence:** `tests/regression/test_discovery_promotion.py::test_ts2_finalist_selector_uses_artifact_backed_candidate_ref` proves TS2 selection returns the trainable candidate ref rather than `builtin:no_order`, and `tests/smoke/test_cli.py::TestCLIHelp::test_discover_select_candidate_help` covers the CLI contract.

## 5. Resolved - Neural TS1 promotion remains blocked/rejected by readiness and final decision semantics

**Fix:** The authoritative unattended workflow no longer records a deterministic rejected human decision. It stops after `discover-promote --allow-blocked`, which writes the promotion-review package and preserves blocker findings for human review. This is a contract correction: unattended automation may create review material for an outperforming candidate, but it may not synthesize a human rejection or acceptance. TS1 interface-only readiness remains surfaced as a promotion finding until a human explicitly accepts the remaining limitation or the readiness checklist closes.

**Evidence:** The README Step 8 block ends at promotion package creation, and the prose states that blocked packages are valid review artifacts, not approvals. `uv run python scripts/check_discovery_docs.py` passes, preserving the guardrail that unattended automation cannot accept a champion.
