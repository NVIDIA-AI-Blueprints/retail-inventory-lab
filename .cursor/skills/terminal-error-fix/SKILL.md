---
name: terminal-error-fix
description: Diagnose a failing command from either a structured CommandFailureContext or a Cursor terminal, identify the underlying root cause with cited evidence, reject bandaid patches, then apply and verify a senior-engineer fix. Use when the user explicitly invokes `/terminal-error-fix` or asks to root-cause and fix the most recent command failure without bandaids.
disable-model-invocation: true
---

# Terminal Error Fix

User intent (verbatim):

> review the error in the terminal. Identify the root cause of the failure.
> Suggest a fix that is not a bandaid fix and is a sr developer fix addressing
> the root cause

This skill executes that intent with explicit guardrails so the agent does not
accept a fix that hides the defect. The skill applies the fix and verifies it
in this repo. Inventory-lab governance still applies; do not soften simulator,
discovery, GPU, seed, artifact, or wrapper rules to make an error go away.

## Step 1. Locate the failing command

This skill supports two authoritative failure inputs:

1. A structured `CommandFailureContext` supplied by a parent workflow such as
   `run-single-loop`.
2. A Cursor terminal failure discovered from the terminals folder.

Prefer `CommandFailureContext` when present. It is the ground truth for command,
cwd, exit code, stdout/stderr tail, run directory, and prior repair attempts;
do not scan Cursor terminals or replace it with a different terminal failure.
The expected shape is:

```yaml
workflow_run_id: <optional parent workflow id>
workflow_journal: <optional parent journal path>
workflow_plan_hash: <optional parent workflow plan hash>
step_index: <optional 1-based parent step index>
step_count: <optional parent step count>
command: <exact command as executed>
original_workflow_step: <optional original logical workflow command>
adapted_command: <optional adapted command>
cwd: <working directory>
exit_code: <integer>
failure_kind: <optional nonzero_exit | fatal_stderr | timeout | interrupted | invalid_assignment_output>
preflight_report_path: <optional JSON report path for discover-contract-check>
preflight_diagnostic_count: <optional diagnostic count>
preflight_hard_error: <optional true|false>
preflight_next_action: <optional continue|delegate_repair|clean_regenerate|blocked_environment|manual_review>
preflight_diagnostics:
  - code: <stable diagnostic code>
    severity: <info|warning|error|fatal>
    classification_impact: <none|blocked_artifact_contract|blocked_environment>
    repair_action: <continue|delegate_repair|clean_regenerate|blocked_environment|manual_review>
    missing_or_invalid_field: <field or null>
    producer: <redacted producer>
    consumer: <redacted consumer>
    owning_contract: <redacted owning contract>
    path_or_command: <redacted path or command>
    redacted_remediation_hint: <redacted hint>
repair_context:
  schema_version: 1
  failure_category: <optional static_check_failed|hidden_cpu_sync|semantic_drift|unreproducible_artifact|...>
  diagnostic_kind: <optional explicit_static_sync|runtime_ratio|mechanism_drift|artifact_contract|other>
  gate_name: <optional gate name>
  gate_kind: <optional gate kind>
  candidate_latency_ms: <optional hot-path candidate latency>
  baseline_latency_ms: <optional hot-path baseline latency>
  candidate_to_baseline_ratio: <optional candidate/baseline ratio>
  max_act_time_ratio: <optional configured ratio budget>
  timing_source: <optional cuda_event|perf_counter|not_measured>
  device: <optional evaluator device>
  runtime_sync_policy: <optional cpu_diagnostic|cuda_required>
  runtime_category: <optional cuda_runtime_sync_probe|cpu_runtime_diagnostic>
  gpu_synchronization_evidence: <optional true|false>
  synchronization_evidence: <optional redacted static/runtime sync evidence>
  candidate_source_path: <optional redacted candidate source path>
  owning_contract: <owning evaluator/static/review/artifact contract>
  mechanism_review: <optional deterministic mechanism-review checks>
  artifact_contract: <optional stale/missing artifact contract evidence>
  redaction:
    hidden_seed_ids_absent: true
    hidden_stress_details_absent: true
    credentials_absent: true
    repo_local_skill_bodies_absent: true
    generated_artifact_dumps_absent: true
stdout_tail: <last relevant stdout lines>
stderr_tail: <last relevant stderr lines>
command_log_path: <optional full command log or terminal transcript path>
command_started_at: <optional UTC timestamp>
command_finished_at: <optional UTC timestamp>
duration_seconds: <optional float>
timeout_seconds: <optional timeout that fired>
run_dir: <optional discovery run directory>
attempt: <optional parent attempt number>
repair_count: <optional parent repair count before this failure>
final_report_path: <optional final findings report JSON path>
final_report_classification: <optional winner_found|completed_no_winner|completed_no_ts1_passers|completed_no_ts2_passers|blocked_environment|blocked_artifact_contract>
nn_target_evidence_path: <optional run_summary.json path>
nn_target_satisfied: <optional true|false>
completed_nn_candidates: <optional integer>
target_nn_candidates: <optional integer>
repair_report_path: <optional durable repair report JSON path>
validation_budget: <optional parent workflow budget, e.g. parent_workflow_single_failure>
git:
  mode: audit | checkpoint
  branch: <optional branch name>
  base_commit: <optional preflight commit>
  initial_status: <optional initial porcelain status>
  protected_initial_dirty_files: [<optional paths>]
  pre_repair_status: <optional porcelain status before delegation>
  pre_repair_changed_files: [<optional paths>]
  pre_repair_diff_stat: <optional diff stat before delegation>
prior_repairs:
  - root_cause: <one line>
    files_changed: [<paths>]
    validation: <rerun/test summary>
```

If no `CommandFailureContext` was supplied, use Cursor terminal discovery. The
Cursor session injects a "Terminals folder" path into the agent's system context
(e.g. `/Users/<user>/.cursor/projects/<workspace-id>/terminals/`). Each
`<id>.txt` file starts with a metadata header:

```
---
pid: <int>
cwd: <path>
last_command: <command>
last_exit_code: <int>
---
```

1. List the terminals folder. For each `*.txt`, read the header only
   (`head -n 10 *.txt` is sufficient).
2. Auto-select the terminal whose `last_exit_code` is non-zero AND whose file
   was modified most recently. Treat empty `last_exit_code` as "still running"
   and skip it unless nothing else has failed.
3. If multiple terminals tie, prefer the one whose `last_command` matches what
   the user was just working on (cwd in this repo, or command name visible in
   recent assistant turns).
4. If no failing terminal is found, stop and tell the user:
   "No terminal with a non-zero last_exit_code found. Tell me which terminal id
   to use, or paste the failing output."
5. If the selected terminal's body is truncated, ambiguous, or missing the
   actual error (only a prompt and exit code), stop and ask the user to rerun
   with verbose flags (`-v`, `--tb=long`, `RUST_BACKTRACE=1`,
   `PYTHONFAULTHANDLER=1`, etc.) instead of guessing.

Record the failing command, exit code, cwd, failure kind, and the last ~50 lines
of relevant output from whichever authoritative input was selected. These are
the only ground truth allowed for the rest of the skill. If
`command_log_path` is present and the tail is insufficient, read only the
specific slices needed to understand the failure; cite the log path instead of
pasting the full log. If the context includes a
`git.protected_initial_dirty_files` list, do not modify those files unless the
root cause requires it; explain any such edit in the final report.

### Parent Workflow Mode

When `workflow_run_id` or `validation_budget` is present, this skill is running
as a delegated repair worker for a long-running parent workflow:

- Do not parse operator docs, run the full discovery workflow, wipe `run_dir`, update
  the parent journal, launch other sub-agents, commit, push, stash, reset,
  checkout, or create a PR.
- Treat the supplied `CommandFailureContext` and optional `command_log_path` as
  the only failure source. Do not scan Cursor terminals.
- If the failing command is `discover-contract-check`, use
  `preflight_report_path` and the redacted `preflight_diagnostics` as the
  contract evidence. Repair only diagnostics with
  `repair_action=delegate_repair` or report-level
  `preflight_next_action=delegate_repair`. If the parent supplied
  `preflight_next_action=clean_regenerate`, report stale generated artifacts
  and let the parent clean the configured run directory instead of inventing a
  source fix. If the parent supplied `preflight_next_action=blocked_environment`
  or `preflight_next_action=manual_review`, report the blocker or manual-review
  need instead of routing it to source repair. `classification_impact` is
  final-report semantics, not repair routing.
- If the parent failure is `artifact_success_contract`, use
  `final_report_path`, `final_report_classification`,
  `nn_target_evidence_path`, `completed_nn_candidates`,
  `target_nn_candidates`, and `nn_target_satisfied` as the success-contract
  evidence. A blocked final-report classification, missing final report, missing
  run-summary target evidence, or unsatisfied NN target is the failure to
  repair or report; do not treat CLI exit code `0` or stdout as success.
- Keep the fix scoped to one root cause for the one failing command. If the
  evidence reveals a second independent failure, report it as a follow-up or a
  new parent failure rather than broadening the repair.
- Honor `prior_repairs` to keep a long (up to 10-pass) parent loop converging.
  Before editing, compare your hypothesized root cause against every
  `prior_repairs[].root_cause`. If a prior pass already attempted the same root
  cause and the failure recurred, do not reapply or lightly reword the same
  change. Either (a) advance to a different underlying defect supported by new
  cited evidence, or (b) stop and report `ENVIRONMENT_BLOCKED: yes` (or a
  one-line `ROOT_CAUSE` naming the unresolved contract) so the parent can stop
  early instead of consuming more repair budget on a known dead end. Repeating a
  rejected or already-failed fix is itself a blocker, not a repair.
- Use `validation_budget` to avoid duplicate long-running work. Run a targeted
  reproduction, deterministic probe, or regression for the failing step and
  touched contract; do not rerun the parent workflow sequence. The parent
  owns the clean `discover-workflow-once` rerun after accepting a repair.
- Before starting long validation, write a durable repair report JSON to
  `repair_report_path` when the parent supplied one, normally
  `artifacts/run_single_loop/repair_attempt_<attempt>.json`. The initial report
  must include root-cause hypothesis, evidence refs, files expected to change,
  targeted validation plan, heartbeat timestamp, status, and any deadline or
  partial-validation risk. Update the same report after edits and after
  validation so the parent can recover if the worker final message is lost.
  The durable repair report JSON is the authoritative machine-parseable contract
  for `ROOT_CAUSE`, `FILES_CHANGED`, `VALIDATION_COMMANDS`,
  `TARGETED_REPRODUCTION_RESULT`, and partial-validation status. The final
  chat-text machine-readable block is advisory; keep it aligned with the JSON
  report for operator readability, but do not make it the only durable source.
- Return the structured report schema in Step 8 exactly so the parent can gate,
  journal, and restart without reading this worker's full transcript.

### Failure-Category Maintainer References

`repair_context` is redacted evidence for repository maintainers only. Use it to
choose which checklist to consult while preserving the Step 8 return schema and
the one-command repair scope:

- `hidden_cpu_sync` or a `runtime_gpu_hot_path` gate with
  `diagnostic_kind=runtime_ratio`: consult the GPU hot-path and TS1 neural
  maintainer checklists. Use `candidate_latency_ms`, `baseline_latency_ms`,
  `candidate_to_baseline_ratio`, `max_act_time_ratio`, `timing_source`,
  `device`, `gpu_synchronization_evidence`, `candidate_source_path`, and
  `owning_contract` as the evidence. Do not weaken CUDA evidence gates or turn
  CPU diagnostic timing into GPU proof.
- `diagnostic_kind=explicit_static_sync`: repair the static producer or
  candidate contract that emitted `.cpu()`, `.numpy()`, `.item()`, `.tolist()`,
  Python scalar conversion, device transfer, setup-in-`act`, or loop evidence.
- `diagnostic_kind=mechanism_drift` or static findings for
  `action_scale_probe`, constant-zero behavior, shape-only behavior, or
  representation metadata mismatch: consult the
  `candidate-mechanism-reviewer` checklist and repair the candidate-visible
  producer/review contract that allowed the drift.
- `diagnostic_kind=artifact_contract`, stale evidence packs, missing
  `candidate_evidence/candidate_evidence_pack.json`, missing
  `context/context_pack.json`, or stale generated artifacts: consult the
  `discovery-evidence-curator` checklist and repair the producer/consumer
  boundary. Do not patch generated artifacts in place.

These checklist references are maintainer guidance. Do not pass repo-local
`.cursor/skills` file bodies, paths, or generated dumps to candidate prompts,
task packets, evidence packs, journals, or repair prompts except this
maintainer-only repair prompt.

## Step 2. Load governing context

Read `docs/agent_governance.md` first. Then read additional docs based on what
the failing command touches:

- Simulator, transition, cost, reward, KPI, action, observation, rollout, or
  policy: `docs/math_appendix.md`, `docs/simulator_tests.md`.
- Discovery evaluator, candidates, score JSON, candidate records, seeds,
  artifacts, or `discover-evaluate`:
  `docs/algorithmic-discovery/discovery-subsystem.md`, plus `docs/config_schema.md`.
- Graph compilation, topology CSVs, scenario wiring, masks, dimensions:
  `docs/data_contract.md`, `configs/networks/COMPILED_GRAPH_SPEC.md`.
- Training, PPO, rollout buffers, trainable candidates, rewards, curricula:
  `docs/training_rules.md`.
- Agent orchestration, prompt context, LLM routing, NIM, Deep Agents runtime,
  held-out seeds: `docs/agent_roles_and_routing.md`.

If `PLAN.md` calls out a Current Phase, note it but do not gate the fix on it;
this skill is a triage workflow, not a phase lifecycle workflow.

## Step 3. Identify the root cause (evidence-based)

Symptom is what the terminal printed. Root cause is the underlying defect that
made the symptom inevitable. They are rarely the same line.

Required steps:

1. Locate the file and line that emitted the error (traceback frame, compiler
   diagnostic, linker symbol, lint rule, etc.).
2. Read that code AND its caller(s), the contract it claims to satisfy
   (docstring, type hints, schema, config validator), and any test that exercises
   it.
3. Form a single hypothesis about the underlying defect. Common categories:
   - Broken invariant (precondition, shape, dtype, device, ordering, units).
   - Missing or wrong validation in a config / schema / serializer.
   - Race or non-determinism (seed not threaded through, shared mutable state).
   - Environment mismatch (CUDA visibility, dependency version, missing extra).
   - Contract drift (caller and callee disagree about types, units, or
     ownership).
   - Dead branch reachable due to a feature flag or new config.
4. Confirm the hypothesis by predicting one additional observable consequence
   it would produce (e.g. "if this is the cause, calling X with Y also fails")
   and checking the code or running a minimal probe. If the hypothesis cannot
   make a falsifiable prediction, it is not yet a root cause.
5. Cite evidence: terminal log excerpt, file:line ranges, and the contract
   that was violated. No fix is allowed without a cited root cause.

### Artifact and workflow contract drift audit

When the failure involves generated artifacts, prompts, manifests, task
packets, output paths, allowlists, hashes, schemas, or harness/evaluator
handoff, perform this audit before editing:

1. Name the producer, the candidate-visible instruction surface, the persisted
   artifact/schema, and every downstream consumer or validator.
2. Identify the single owning contract for each path, field, permission, hash,
   and output semantic. If no single owner exists, make ownership explicit as
   part of the fix.
3. Check producer and consumer values for parity. For example, task-packet
   `expected_outputs`, prompt wording, manifest `required_outputs`,
   `allowed_output_paths`, harness boundary checks, artifact-copy behavior, and
   review/evaluator lookup paths must describe the same contract.
4. Repair the contract at its source and propagate it through all affected
   producers and consumers, preferably through a shared schema/helper/constant
   rather than duplicated string literals.
5. Add fail-closed validation on both sides of the boundary: reject bad
   generated inputs before side effects, and keep downstream guards strict.
6. Add a regression that would have failed at the original boundary mismatch,
   not only a test that the final command exits zero.

Forbidden fixes for contract drift include widening allowlists, broad validator
weakening, accepting both old and new paths without a documented compatibility
contract, editing generated artifacts in place, adding one-off path rewrites, or
changing prompt text alone while leaving schemas and harness checks divergent.
Narrow validator precision fixes are allowed only when the root cause is a
documented false positive in an owning contract, the change preserves simulator,
seed, redaction, GPU, and candidate-isolation boundaries, and nearby regressions
prove both the newly allowed case and a forbidden adjacent case.

If after a reasonable search the evidence is still ambiguous, stop and report
what is known and what additional output would disambiguate it. Do not guess.

For timeout or interrupted-session failures, first distinguish a real program
hang from a tool/session limit. Check command logs, progress artifacts, process
output cadence, and configured command timeouts. Do not patch code just because
a long-running command exceeded the chat tool's yield interval.

## Step 4. Reject bandaid patches

A bandaid is any change that makes the failing command exit zero without
repairing the underlying defect. Forbidden by default:

- Blanket `try/except: pass`, `except Exception`, or `catch (e) {}` that
  swallows the failure with no rethrow, no logging upgrade, and no real
  recovery.
- Deleting, skipping, or relaxing the failing test, assertion, validator, or
  type guard that is catching the real bug. Marking with `@pytest.mark.skip`,
  `xfail`, `xit`, `it.skip`, etc., counts as bandaid unless the test itself
  is wrong and that is documented.
- Suppressing diagnostics: `# noqa`, `# type: ignore`, `eslint-disable`,
  `@ts-ignore`, `-Wno-...`, broad linter rule disables.
- Pinning a dependency to an older version without proving the new version
  changed the contract that the caller depended on. "Worked before" is not
  evidence.
- Hardcoding a value that should come from config, env, or a compiled
  artifact, in order to bypass a config or graph-loading bug.
- Retry loops, sleeps, or timeouts wrapped around a deterministic failure.
- Adding a default value (`getattr(x, "y", None)`, `?? null`, `dict.get`) that
  hides a missing field which the caller actually requires.
- Catching the original exception only to re-log it as a warning so the run
  continues with corrupt state.
- Broadening sandbox or candidate import permissions, prompt context,
  filesystem access, or network access to make code run.

Inventory-lab specific bandaid patterns, also forbidden:

- Softening a simulator contract (transition, feasibility, cost, reward, KPI,
  inventory non-negativity, lost-sales/backorder semantics) so a test or
  rollout passes.
- Moving rollout work off GPU, calling `.cpu()`/`.numpy()`/`.item()`/Python
  loops over envs to silence a CUDA or shape error, when the true fix is
  repairing the GPU-native path.
- Changing seed semantics (search vs validation vs promotion split, hidden
  promotion seeds, CRN behavior) to make discovery look healthy.
- Letting candidate code define simulator semantics, final ranking metrics,
  or artifact paths to escape an evaluator-side bug.
- Editing a compiled graph artifact, manifest, or score JSON in place rather
  than fixing the producer.

If the only change that makes the symptom disappear is on this list, the
proposed fix is not the root-cause fix. Return to Step 3.

## Step 5. Present the senior-engineer fix

Before editing, print this block to the user. Use exactly these fields so the
output is auditable:

```
Symptom:           <one line - what the terminal showed>
Failing command:   <the exact command from last_command>
Evidence:          <log excerpt + file:line(s)>
Root cause:        <underlying defect, not the symptom>
Why bandaids fail: <name 1-2 obvious patches and why each masks the defect>
Proposed fix:      <smallest change that repairs the root cause>
Blast radius:      <other call sites or behaviors that may shift>
Verification plan: <command rerun + regression test you will add>
```

If the proposed fix touches simulator semantics, discovery contracts, GPU hot
paths, seeds, candidate sandboxing, score JSON, or compiled graphs, also state
the MDP element(s) and contract section affected. If the mapping is unclear,
stop and surface that to the user instead of editing.

## Step 6. Apply the fix

Make the smallest change that resolves the root cause. Apply the same
safeguards as `.cursor/skills/code-fix/SKILL.md` Step 4:

1. Smallest behavior change consistent with the root cause.
2. Preserve repo naming decisions; do not rename across modules opportunistically.
3. Do not broaden candidate permissions, prompt context, filesystem access,
   network access, or simulator mutation scope to make the test pass.
4. Do not add wrapper-owned feasibility, cost, reward, transition, stochastic,
   or KPI semantics.
5. Keep rollout and candidate `act()` hot paths GPU-native.
6. Prefer existing config models, serializers, CLI patterns, and test
   fixtures over new ones.
7. Leave unrelated user changes untouched.

Do not commit. Commits and PRs are out of scope unless the user asks.
If a parent `CommandFailureContext.git.mode` is present, git commits are still
out of scope for this sub-agent; the parent owns any checkpoint commit after
its post-repair gate.

## Step 7. Verify

Both verifications are required when feasible:

1. **Rerun the failing command verbatim** from the recorded `cwd`. Capture the
   new exit code and a short tail of output. Exit code zero is necessary but
   not sufficient.
2. **Add a regression check** that would have caught the original failure:
   - Python failures: add a unit, integration, or invariant test under
     `tests/` that fails on the pre-fix code and passes on the fix. Place it
     near sibling tests for the affected module.
   - Lint, type, or schema failures: add the offending input as a fixture or
     extend an existing config/schema test so the validator catches it next
     time.
   - Build, env, or tooling failures: add a check to the relevant script,
     `pyproject.toml` extra, `verify-env` checklist, or CI job. If no
     automation seam exists, document the manual check in the affected doc.
   - GPU or sandbox-only failures: add a CPU-safe regression test where
     possible; if the failure mode is genuinely GPU-only, add a `gpu`-marked
     test and note the gap in the report.

Then run the minimum repo gates from `.cursor/skills/code-fix/SKILL.md`
Step 5:

```
uv run python -m pytest --collect-only -q
uv run python -m ruff check src/ tests/
uv run python -m ruff format --check src/ tests/
```

Plus targeted tests for whatever surface the fix touched (discovery,
simulator, graph/config, training, GPU smoke, docs hygiene). Do not stack the
full regression suite unless diagnostics require it.

When `validation_budget: parent_workflow_single_failure` is present, do not run
the full discovery workflow or full parent `discover-workflow-once` loop. The
parent will restart from a clean run directory after accepting the repair. Your
local verification is:

1. A targeted reproduction of the failing step, such as
   `discover-contract-check` with the supplied report/run-dir, a public
   artifact-contract probe, or the smallest deterministic command that exercises
   the cited producer/consumer boundary.
2. The regression or deterministic probe that proves the repaired producer,
   validator, or contract. Validator precision fixes must include both an
   allowed-case regression and a nearby forbidden-case regression.
3. `uv run python -m pytest --collect-only -q`,
   `uv run python -m ruff check src/ tests/`, and
   `uv run python -m ruff format --check src/ tests/` when feasible, plus
   narrower targeted gates for touched surfaces.

Update `repair_report_path` before starting any validation that may outlive a
normal interaction deadline. Include a heartbeat timestamp, command currently
running, expected next update, and whether the result would be partial if the
deadline interrupts it.

If the rerun still fails, the regression test does not fail without the fix,
or a targeted test fails because of the fix, return to Step 3. Do not declare
success on partial verification; mark it `PARTIALLY VALIDATED` instead.

Use `STALE_GENERATED_ARTIFACT: yes` only for this narrow parent-workflow case:
the rerun still fails solely because the failing command consumed generated
files under `CommandFailureContext.run_dir` that were produced before the source
fix, and a clean parent restart will regenerate those files through the fixed
producer path. Never use this label for source files, configs, missing
credentials, missing dependencies, sandbox restrictions, or artifacts outside
the run directory.

If the failing command reports hidden seed material or credentials in generated
process telemetry, such as an agent stdout/stderr capture or session transcript,
repair the producer/redaction boundary. Sanitize telemetry before persistence or
hashing, preserve fail-closed behavior for credentials, and add regression
coverage for that boundary. Do not paste raw sensitive material into repair
reports, `blockers.md`, prompts, or journals; do not relax artifact scanners,
patch only the generated artifact, ignore `hidden_seed_access`, or label a fresh
telemetry leak as stale.

## Step 8. Report

Print to the user:

- Failing command, exit code, and one-line symptom.
- Root cause and the contract it violated.
- Files changed (paths only, no diffs unless asked).
- Verification: targeted reproduction result and regression test name(s).
- Any deferred follow-ups, blast-radius concerns, or risks (e.g. "this fix
  exposes a related bug in module X; recommend a follow-up").
- Whether anything was left as `PARTIALLY VALIDATED` and what evidence is
  still missing.

If running under Parent Workflow Mode, end with this exact machine-readable
block:

```text
ROOT_CAUSE: <one line, or ENVIRONMENT_BLOCKED if no code defect was found>
FILES_CHANGED: <paths only, comma-separated, or none>
REGRESSION: <test/probe added or updated, or none with reason>
VALIDATION_COMMANDS: <commands run and exit codes>
TARGETED_REPRODUCTION_RESULT: <targeted reproduction/probe exit code and short outcome; parent owns the full clean `discover-workflow-once` rerun>
PARTIALLY_VALIDATED: yes|no
STALE_GENERATED_ARTIFACT: yes|no; <paths and explanation when yes>
ENVIRONMENT_BLOCKED: yes|no; <blocker when yes>
PROTECTED_FILES_TOUCHED: yes|no; <paths and reason when yes>
GIT_ACTIONS: none
REPAIR_REPORT_PATH: <durable JSON report path, or none>
```

If the user did not ask for a commit or PR, stop here.
