# Run Single Loop Review

Review date: 2026-06-01

Scope reviewed:

- `.cursor/skills/run-single-loop/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `inventory-lab discover-workflow-once`
- `inventory-lab discover-contract-check`
- Discovery contract, mutation-surface, runner, and final-report paths
- Current local `artifacts/run_single_loop/journal.json` and optional run-dir preflight behavior

I ran:

```bash
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --run-dir artifacts/discovery/ts1_run --format json
```

The static preflight passed. The optional run-dir preflight failed on existing generated artifacts with prompt/context/task-packet drift and forbidden marker exposure diagnostics. That difference matters because `discover-workflow-once` currently runs the preflight without `run_dir`.

## Summary

The contracts should stay strict around simulator semantics, seed/redaction boundaries, GPU hot paths, and candidate workspace isolation. The main issue is not that those contracts are too strict; it is that several repairable failures are classified or surfaced too late as generic `blocked_artifact_contract` failures.

The most important changes are:

1. Add machine-readable repairability/next-action fields to contract diagnostics.
2. Move mutation-surface validation to a structured, shared contract instead of free-text heuristics.
3. Fix the workflow candidate-budget semantics so `--max-candidates 10` does not mean both "10 evaluated candidates" and "10 completed NN candidates."
4. Wire run-dir artifact preflight and first-attempt cleanup into the loop when running `--no-resume`.
5. Let repair workers validate targeted subcommands/probes while the parent owns the full rerun.

## Findings

### High: Contract diagnostics do not encode repairability, but repair automation expects it

Evidence:

- `terminal-error-fix` parent mode says `discover-contract-check` diagnostics should be repaired only when `preflight_next_action=delegate_repair`; otherwise `blocked_artifact_contract` or `blocked_environment` are blockers.
- `ContractCheckDiagnostic` has severity, classification impact, owner, path, and hint, but no `next_action`, `repairability`, or `regenerate_artifacts` field.
- `_diagnostic()` maps every `error` or `fatal` to `blocked_artifact_contract` unless the caller overrides impact.
- `run_discovery_contract_check()` returns only the report status and diagnostics; it does not aggregate a repair action.

Why this matters:

Source/config/docs drift and stale generated artifacts both look like `blocked_artifact_contract`. The repair worker is then told not to invent a source fix for `blocked_artifact_contract`, even though docs explicitly say source/config/docs drift should be delegated as concrete repair work.

Change:

- Add a field such as `repair_action` to each diagnostic: `delegate_repair`, `clean_regenerate`, `blocked_environment`, `manual_review`, or `continue`.
- Add report-level `next_action` computed from diagnostics.
- Update `run-single-loop` to pass those fields into `CommandFailureContext`.
- Keep `classification_impact` for final-report semantics; do not use it as the repair routing field.

### High: Mutation-surface validation is free-text and produces false blocking failures

Evidence:

- Current loop journal attempts 2 and 3 failed on `CombinationConflictError` for `candidate_config.demand_ema_alpha` and `candidate_policy: gnn_policy or graph-smoothed threshold adapter`.
- `DeepAgentsIdeaProposal` only rejects mutation surfaces that are directly within forbidden roots.
- Later boundaries use stricter checks: combination planning and task-packet validation call `disallowed_mutation_surfaces()` and `forbidden_requested_mutation_surfaces()`.
- The mutation-surface parser infers ownership from strings, colons, dots, and word scans. This is brittle for legitimate phrases containing words like `demand` or `graph`.

Why this matters:

The agent can write an idea artifact that passes the first typed tool boundary, then fail later during combination, task-packet, review, or evaluator handoff. That is late, expensive, and perceived as a contract blocker even when the agent could have corrected the proposal in the same tool call.

Change:

- Replace free-text `mutation_surface: list[str]` as the validator input with structured entries: `owner`, `surface_key`, `description`, and optional `mdp_semantic_change: false`.
- Canonicalize allowed candidate-local keys in one shared owner table.
- Run the same strict checker in `write_deep_agents_idea_records()` before ideas are persisted.
- Return a tool validation error to the Deep Agents workflow so it can rewrite the idea before downstream artifacts exist.
- Keep forbidden graph/demand/transition/reward/cost/KPI semantics fail-closed.

### High: `discover-workflow-once --max-candidates` is documented as an NN target but wired as total evaluated-candidate budget

Evidence:

- The workflow CLI help says `--max-candidates` is the "Completed TS1 neural-network candidate target."
- `discover-workflow-once` defaults `max_candidates=10`.
- The workflow passes that value into `run_discovery_runner(... max_candidates=max_candidates ...)`.
- `discover-run` defines the same option as an override of `automation.candidate_budget`, meaning total evaluated candidates retained in the run.
- `configs/discovery/baseline.yaml` separately has `automation.candidate_budget: 100` and `workflow.target_nn_candidates: 10`.
- The current local runner journal shows `candidate_budget_reached` with `completed_nn_candidates: 0` and `target_nn_candidates_satisfied: false`.

Why this matters:

The workflow can spend all 10 slots on built-ins, probes, or non-counting candidates and still stop the runner without satisfying the 10-NN study contract. This is not a strictness issue; it is a contract mismatch between CLI wording, workflow defaults, and runner semantics.

Change:

- Change `discover-workflow-once` default `max_candidates` to `None` so it uses the config budget of 100, or set the default to the config `automation.candidate_budget`.
- Rename the workflow option to `--candidate-budget` or make `--max-candidates` explicitly mean total evaluated candidates.
- Keep `workflow.target_nn_candidates` as the completed-NN target.
- Add a regression that a workflow with non-counting candidates does not stop successfully before `target_nn_candidates_satisfied`.

### High: Workflow success is currently exit-code based, not artifact-classification based

Evidence:

- `run-single-loop` stops immediately when `discover-workflow-once` exits 0.
- `discover-workflow-once` prints the final report classification but does not turn `blocked_environment` or `blocked_artifact_contract` into a non-zero exit.
- Final-report classification returns completed outcomes once no blockers are present, but it does not treat an unsatisfied NN target by itself as an artifact blocker.

Why this matters:

The loop can declare success on an exit-0 command even when the final report says the run is blocked, or when the run never satisfied the 10-NN contract. The parent loop should not equate CLI exit 0 with research-loop success.

Change:

- Make `discover-workflow-once` exit non-zero when final report classification is `blocked_environment` or `blocked_artifact_contract`.
- Have `run-single-loop` parse the final report JSON before success and require one of the completed non-blocked classifications plus a valid target-count summary.
- If `target_nn_candidates_satisfied` is false, classify that as an incomplete workflow, not a successful run.

### High: Existing generated artifacts are not checked by the built-in preflight

Evidence:

- `run_discovery_workflow_once()` calls `_run_contract_preflight(discovery_yaml, contract_check_output)` without `run_dir`.
- The default `run-single-loop` command uses `--no-resume`, but the skill only authorizes cleanup between attempts, not before attempt 1.
- Running `discover-contract-check --run-dir artifacts/discovery/ts1_run` locally reported nine generated-artifact contract errors on the current run directory, while the static preflight without `run_dir` passed.

Why this matters:

If a prior failed or interrupted loop leaves stale prompts, task packets, traces, or context packs behind, the normal workflow preflight does not catch them. Failures then happen later and are harder to route: source fix, clean regenerate, or environment blocker.

Change:

- For `--no-resume`, clean the output directory before attempt 1, not only after accepted repairs.
- Wire `run_dir` into contract preflight when the workflow output directory exists.
- Treat stale artifacts under the cleanup target as `clean_regenerate` rather than source-code repair.
- Copy the preflight JSON into the parent journal before any cleanup removes it.

### Medium: The repair worker is told to do scoped validation but also to rerun the full workflow exactly

Evidence:

- `run-single-loop` says the worker has `validation_budget: parent_workflow_single_failure`.
- The worker prompt then says to rerun exactly `CommandFailureContext.command`, which is the full `discover-workflow-once` command.
- `terminal-error-fix` repeats the same tension: use the validation budget, but rerun the exact failing command.
- The current loop blocked after a repair worker did not return a structured report after five 10-minute waits.

Why this matters:

A worker fixing a contract or materialization issue often needs a small deterministic test plus a focused CLI slice. Forcing a full live workflow rerun inside the worker makes the worker slow, fragile, and more likely to miss the structured report deadline. The parent can still own the full clean rerun after accepting a scoped fix.

Change:

- Let workers run a targeted reproduction command or regression for the failing step.
- Keep the full `discover-workflow-once` rerun in the parent after review-gate acceptance.
- Require workers to write a machine-readable repair report file under `artifacts/run_single_loop/repair_attempt_<n>.json` before long validation starts, then update it at the end.
- Add heartbeat/deadline guidance so a missing final message does not lose the root-cause report.

### Medium: Parent review gate is too blunt about validator changes

Evidence:

- The review gate rejects fixes that "relax validators" or "widen allowlists."
- The accepted attempt-2 fix was a validator/owner-map precision change for `candidate_config.demand_ema_alpha`.
- The unreviewed attempt-3 fix appears to be another mutation-surface precision change for graph-smoothed policy descriptors.

Why this matters:

Some contract failures are false positives in the contract owner map, not invalid candidate behavior. A blanket "do not relax validators" rule can cause repair agents to block instead of making a narrow, tested contract-precision fix.

Change:

- Reword the gate to reject broad weakening, not every validator change.
- Allow validator precision changes when they:
  - name the owning contract,
  - keep simulator/seed/redaction/GPU boundaries fail-closed,
  - add a regression for the allowed case,
  - add a regression that a nearby forbidden case still fails.

### Medium: `--no-resume` is ignored for held-out promotion evidence

Evidence:

- `discover-workflow-once --no-resume` is threaded into the TS1 runner and the
  trainable-checkpoint workflow as `resume=resume`.
- The optional held-out promotion runner call hardcodes `resume=True`.
- The runbook describes held-out promotion as an optional resumed step, but the
  single-loop default command uses `--no-resume` to force clean generated
  discovery artifacts for each parent attempt.

Why this matters:

After a TS2 finalist exists, a parent retry that was intended to be clean can
still reuse prior promotion-split evidence. That does not weaken the simulator,
but it weakens the loop's artifact isolation story: the parent can clean TS1
state while retaining stale held-out promotion state inside the same run
directory.

Change:

- If the parent workflow is running with `resume=False`, require the held-out
  promotion step to either use the same clean-run semantics or explicitly copy
  the selected finalist into a fresh promotion sub-run.
- Record the promotion step's resume policy in the workflow result details and
  final report source artifacts.
- Add a regression that `discover-workflow-once --no-resume` does not consume
  stale promotion-split scores from a previous run directory.

### High: The workflow only materializes one agent candidate before asking the runner to satisfy a 10-NN target

Evidence:

- `run_discovery_workflow_once()` calls `run_discover_plan_candidates()` once,
  then calls `run_discover_implement_candidate()` for
  `plan_result.task_packet_bundle.task_packet_path.name`, a single latest task
  packet.
- `TaskPacketArtifactBundle` represents one coding task packet, and
  `_load_latest_task_packet_bundle()` loads only the newest `task_*.json`.
- The default runner's `StubMutationEngine` refuses to render non-smoke TS1
  representations and raises unless a smoke-only representation such as
  `action_scale_probe` is available.
- The runner can hand off accepted agent candidates and trainable checkpoint
  candidates, but the workflow produces at most one implemented agent candidate
  and one trainable checkpoint before the runner loop starts.

Why this matters:

Fixing `--max-candidates` so it no longer caps the run at 10 total evaluations
is necessary but not sufficient. A single workflow attempt still does not have
an agentic candidate-production loop capable of creating 10 completed NN
candidates. Once the runner consumes the one implemented candidate and the one
checkpoint candidate, it either falls back to non-counting built-ins/smoke
templates or blocks because the default renderer cannot create non-smoke neural
representations.

Change:

- Make `discover-workflow-once` iterate plan -> implement -> trainable-checkpoint
  -> runner until artifact-backed `NNStudyProgress.target_satisfied` is true,
  or until a typed budget/environment blocker is reached.
- Treat `candidate_budget` in `discover-plan-candidates` as the number of
  candidate task packets to materialize, or rename it to avoid implying that it
  creates multiple runnable NN candidates.
- Keep the runner's refusal to synthesize non-smoke neural candidates strict;
  the fix is to produce more real agent/trainable candidate artifacts, not to
  let the smoke renderer masquerade as NN discovery.

### Medium: Contract preflight uses source-text sentinels where API-level checks would be less brittle

Evidence:

- `_check_static_source_contracts()` searches raw source text for exact
  decorator strings such as `@app.command("discover-workflow-once")`.
- The same function searches for token strings such as
  `TS2_PASS_THROUGH_GATE_NAME`, `FINAL_FINDINGS_REPORT_JSON`, and
  `missing_ts2_pass_through_manifest` rather than importing the owning module or
  exercising the public API.
- These diagnostics default to `blocked_artifact_contract` when the exact text
  sentinel is absent.

Why this matters:

This is stricter than the agentic loop needs. A harmless refactor from double
quotes to single quotes, an alias import, or a small internal rename can be
reported as a hard artifact contract block even when the CLI command and
producer/consumer artifacts still agree. That consumes repair attempts on code
shape instead of executable behavior.

Change:

- Replace source-text sentinels with structured checks where practical:
  inspect Typer registered commands, import shared constants from the owner, and
  call small API-level probes for final-report and TS2 pass-through path
  contracts.
- Keep docs/source drift fail-closed when the public command or shared contract
  is actually absent.
- Classify pure source-shape drift as `delegate_repair` with precise owner
  metadata, not as an undifferentiated hard artifact blocker.

### Medium: Planning-artifact forbidden-marker checks are not visibility-aware enough for repair routing

Evidence:

- `_scan_planning_artifact_text()` scans selector JSON, prompt markdown,
  task-packet JSON, and `context_pack.json` as raw text.
- The forbidden marker list includes broad substrings such as `docs/`,
  `tests/`, `src/inventory_lab`, `.cursor/skills`, `hidden_promotion`, and
  `hidden_stress`.
- Every marker hit is emitted as
  `PLANNING_ARTIFACT_FORBIDDEN_MARKER_EXPOSURE` with the same
  `blocked_artifact_contract` impact.

Why this matters:

Candidate-visible prompt markdown should remain strict, but not every generated
planning artifact has the same visibility or repair action. A marker in a
candidate-visible prompt is a redaction/visibility bug; a stale context hash or
a maintainer-only metadata citation is usually a clean-regenerate or producer
precision issue. Treating all hits the same makes the loop look over-strict and
pushes repair workers toward the wrong fix.

Change:

- Split artifact scanning by visibility surface: candidate-visible prompt,
  agent-visible context, maintainer-only metadata, and task-packet contract.
- Keep hidden seed/stress and credential leaks as hard fail-closed errors on
  every surface.
- For non-secret repo-path marker drift, emit a repair action such as
  `clean_regenerate` or `delegate_repair` with the artifact visibility and
  producer named explicitly.

## Contract Strictness Assessment

Reducing simulator or evaluator strictness would not help this workflow execute
end-to-end. The observed failures are upstream orchestration and routing
failures: candidate production does not yet loop to the 10-NN artifact target,
repairable source/artifact drift is collapsed into generic blockers, and some
agent-facing contracts validate free text or raw source shape too late.

The useful relaxation is therefore contract precision in the agentic discovery
loop:

- make diagnostics action-oriented instead of only classification-oriented,
- validate mutation surfaces as structured candidate-local keys before
  artifacts are persisted,
- distinguish stale generated artifacts from source/config defects,
- require artifact-backed NN target completion before success, and
- allow narrow validator precision fixes with nearby forbidden-case
  regressions.

The strict simulator, seed, redaction, GPU, candidate isolation, TS1/TS2, and
promotion evidence gates should stay fail-closed. Lowering those gates would
only hide the routing and candidate-production defects above.
