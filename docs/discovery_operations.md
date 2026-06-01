# Discovery Operations

This runbook covers unattended discovery runs, resumes, failure triage, and
promotion-review handoff. It is an orchestration guide only; it does not change
simulator transitions, costs, rewards, feasibility, demand, lead times, KPIs,
seed policy, or final ranking semantics.

## Gate Policy

`configs/discovery/baseline.yaml` keeps TS1 as the first discovery ranking
target:

1. pre-ranking guards: static scan, tiny invariant rollout, baseline smoke, and
   runtime GPU hot-path timing;
2. `ts1_search_ranking` on candidate-visible search seeds;
3. `ts1_validation_ranking` on candidate-visible validation seeds;
4. `ts2_scaled_stress` as the TS2 pass-through scaled stress gate for every
   TS1-passing NN candidate, using `target.scenario: test_structure_2` and
   `configs/experiments/ts2_smoke_experiment.yaml`, unless a typed
   artifact-backed exclusion is recorded;
5. hidden held-out promotion and champion gates.

The evaluator default remains TS1 search ranking when `--gate` is omitted.
Operators must request `--gate ts2_scaled_stress` explicitly for TS2 stress
evidence. Hidden promotion seed IDs and hidden stress details must not appear in
candidate prompts, manifests, logs, summaries, or review packages.

The revised unattended discovery study is complete only after the final
findings report is generated from persisted artifacts. The report must cover the
configured completed TS1 neural-network candidates, TS2 pass-through status for every
TS1-passing NN candidate, configured `(s, S)` and trivial-policy comparisons,
KPI movement, hardware/runtime evidence, redaction checks, and a result
classification. `(s,S)` outperformance is a required reported metric, not a
binary workflow success requirement. No-winner, no-TS1-passer, and
no-TS2-passer outcomes are valid completed outcomes when the report cites
complete artifact evidence.

## Workflow Tiers

Use the smallest tier that answers the operational question.

| Tier | Runtime and hardware | Candidate budget | Evidence boundary |
| --- | --- | --- | --- |
| Discovery smoke | Minutes on CPU or a single visible GPU. | One reviewed built-in candidate, `baseline_smoke` only. | Non-ranking wiring evidence; no TS1 ranking or promotion claims. |
| TS1 configured-NN study | GPU-visible search and training, typically hours per complete study batch. | `workflow.target_nn_candidates` configured completed NN candidates with `ts1_search_ranking` and full TS1 training/evaluation evidence; the code default and baseline discovery config are both 5. | Planning context must use ranking-eligible baseline evidence and must redact promotion seeds. The count is enforced from artifacts rather than `--max-candidates` alone. |
| Trainable/checkpoint search | GPU training plus evaluator rollout, commonly multi-hour per ranking candidate. | `trainable.ts1_ranking_training` for ranking; `trainable_smoke` only for wiring. | Checkpoint hashes and training config hashes are evidence; training curves alone are not. |
| TS2 pass-through | Explicit TS2 stress runs after TS1. | Every TS1-passing NN candidate receives TS2 evidence or a typed artifact-backed exclusion. | `discover-ts2-pass-through` requests TS2 explicitly and must not leak hidden promotion seeds or hidden stress details. |
| Final report and promotion review | Artifact-bound report generation first; optional long-running held-out evaluation for promotion review. | Winner, no-winner, no-TS1-passer, and no-TS2-passer report outcomes; one selected promotion-reviewed candidate only when promotion packaging is attempted. | Hidden held-out summaries only, deterministic package, explicit human review. |

## Expanded Workflow Sequence

`discover-workflow-once` is the operator entry point for one full live attempt:

```bash
uv run inventory-lab discover-workflow-once \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run
```

It executes the same sequence that used to be hand-driven step by step:

1. `scripts/check_discovery_docs.py`
2. `discover-contract-check` writing
   `artifacts/discovery/contract_checks/ts1_contract_preflight.json`; when the
   configured output directory already exists, the workflow passes it as
   `--run-dir` so prompt, context-pack, task-packet, trace, and other generated
   artifact drift is detected before candidate generation or evaluator work.
3. if `--no-resume` is set, preserve the preflight JSON under the parent-safe
   `<run-dir-parent>/repair_workflows/contract_checks/` journal path, then
   remove only known generated discovery artifacts from the configured run
   directory before attempt work starts. Source/config/environment diagnostics
   still block instead of being cleaned.
4. `discover-review` and `discover-evaluate --gate baseline_smoke --single-gate`
   for `builtin:no_order`
5. `discover-baseline --gate ts1_search_ranking`
6. `discover-suggest`
7. a bounded candidate-production loop: non-interactive
   `discover-plan-candidates` using the first active idea unless explicit
   `--idea-id` values are supplied; in this step `--candidate-budget` is the
   number of task packets to materialize for implementation handoff
8. `discover-implement-candidate --gate ts1_search_ranking` for every
   materialized task packet in the current planning slice
9. `discover-trainable-checkpoint` with the compute-aware trainable stage
10. `discover-run --max-workers 1 --resume`, using the config
   `automation.candidate_budget` unless an explicit total evaluated-candidate
   budget is supplied; the workflow re-enters steps 7-10 until persisted
   `NNStudyProgress` satisfies `workflow.target_nn_candidates` or a typed
   runner budget, environment, or artifact blocker stops progress
11. `discover-analyze --all-evaluated`
12. `discover-ts2-pass-through`
13. optional `discover-run --gate held_out_promotion --single-gate` using the
    parent workflow resume policy. With `--no-resume`, the runner retains the
    current search candidate pool but ignores any existing promotion-split
    scores, forcing fresh held-out evidence instead of silently counting stale
    promotion artifacts. Then it runs analysis refresh,
    `discover-select-candidate`, and `discover-promote --allow-blocked` when
    the resolver finds an eligible promotion-reviewed candidate
14. `discover-final-report --output <run-dir>/final_report`

The omitted `--training-experiment` default is compute-aware. CUDA runtimes
keep the 8-GPU TS1 trainable checkpoint profile, while `compute.device: cpu`
selects the explicit `ts1_trainable_cpu_diagnostic_experiment.yaml` and
`trainable.ts1_ranking_training_cpu_diagnostic` profile so a CPU diagnostic run
still invokes the real TS1 PPO trainer and checkpoint loader without using the
production multi-GPU batch shape.
The workflow `--candidate-budget` option controls task-packet materialization
per planning slice. The runner `--max-candidates` option remains the total
evaluated-candidate budget and defaults to `automation.candidate_budget` from
the discovery config. Neither option is the configured-NN target; that target is
owned by `workflow.target_nn_candidates`, defaults to 5 when omitted, and is accepted only from persisted
`NNStudyProgress` in `run_summary.json`. `discover-workflow-once` exits
non-zero when the final report classification is `blocked_environment` or
`blocked_artifact_contract`, or when the persisted NN target evidence is
missing, invalid, or unsatisfied.

`discover-until-winner` repeats full attempts under numbered attempt
directories until a candidate both beats the configured TS1 `(s, S)` baseline
and passes TS2 pass-through:

```bash
uv run inventory-lab discover-until-winner \
  configs/discovery/baseline.yaml \
  --output-root artifacts/discovery/winner_search
```

Use `--max-attempts` when the repeated live search needs an explicit operator
budget. A blocked final report classification stops the repeated search instead
of masking an artifact-contract or environment problem.

## Discovery Loop Console Operations

Open the launch-capable console through the artifact browser:

```bash
uv run inventory-lab artifact-browser artifacts --port 8051
```

The console can launch only documented CLI commands after explicit approval. It
is not a simulator, evaluator, selector, promotion authority, or config editor.
Step readiness comes from validated artifacts and local preflight checks, not
from a prior UI audit status. A `passed` launch record with missing, stale,
wrong-gate, invalid, or mismatched artifacts does not unlock downstream work.

Console workflows map to the command tiers:

- Smoke: `discover-review` for `builtin:no_order`, then
  `discover-evaluate --gate baseline_smoke --single-gate`.
- TS1 configured-NN step-through: `discover-baseline --gate ts1_search_ranking`,
  `discover-suggest`, non-interactive `discover-plan-candidates` from explicit
  `--idea-id` selections, `discover-implement-candidate`, and
  `discover-analyze`, with artifact-backed configured-NN completion checks.
- TS1 runner: `discover-run` against the selected run directory, with optional
  explicit controls for gate, single-gate, resume, max candidates, and workers.
- Trainable TS1 checkpoint: `discover-trainable-checkpoint` against the
  selected run directory when the evidence claim depends on
  `trainable.ts1_ranking_training`.
- TS2 pass-through: `discover-ts2-pass-through` resolves the TS1-passing NN
  candidate set, runs evaluator-owned `ts2_scaled_stress --single-gate` for
  selected candidates, and writes typed exclusion records when artifact-backed
  evidence excludes a candidate.
- Final report and promotion review: generate the final findings report after
  TS1/TS2 evidence; optional held-out `discover-run --gate held_out_promotion
  --single-gate`, `discover-analyze`, resolver-backed `discover-select-candidate`,
  `discover-promote --allow-blocked`, and `discover-human-decision` after human
  package review when promotion packaging is attempted.

### Artifact-Grounded Prerequisites

The resolver checks the current run directory before launch:

- TS1 planning requires a ranking-eligible
  `baseline/baseline_evidence_pack.json` for `ts1_search_ranking`; smoke
  baseline packs are not planning evidence.
- Idea planning requires the live, hash-validated `ideas/index.jsonl` and an
  explicit UI idea-selection event; terminal `--interactive` mode is not used
  by the UI.
- Candidate implementation requires a selected task packet plus configured Deep
  Agents runtime, model credentials, local trace contract, and candidate-harness
  workspace-summary prerequisites.
- TS2 and final-report cards require candidate-store, score, experiment-tree,
  analysis, solution-memory, TS2 result or exclusion evidence, and promotion
  evidence only when promotion packaging is attempted.
- Promotion selection is resolver-backed and records a UI selection event. The
  UI must not pass the CLI `auto` literal to `discover-promote`.

### Preflight And Config Defaults

Agent-runtime and candidate-harness cards fail closed before spawn when required
credentials, `inf_key`, Deep Agents runtime packages, workflow configs, trace
expectations, output summaries, or required review artifacts are missing.
LangGraph config and Agent Protocol metadata are recorded when applicable but do
not hard-block the local synchronous Deep Agents launches. The console does not
replace missing runtime or harness execution with native fallback artifacts.

Optional CLI controls preserve config defaults. Leave controls blank to omit
the corresponding flags. The UI adds a flag only when the operator explicitly
sets it or when the blueprint requires a safety boundary, such as `--single-gate`
for TS2 stress and held-out promotion.

### Contract Diagnostic Preflight

Before a live configured-NN run or a long unattended repair loop, operators can use the
offline preflight contract:

```bash
uv run inventory-lab discover-contract-check \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/contract_checks/ts1_contract_preflight.json
```

The command requires `<discovery-yaml>` and accepts optional `--run-dir <path>`,
`--output <path>`, and `--format human|json`. With no `--run-dir`, the command
stays static and offline: load the validated discovery config, inspect the
registered Typer command surface, compare shared prompt/task-packet/candidate
workspace constants, and call small public probes for workflow success,
`NNStudyProgress`, TS2 pass-through, and final-report artifact path contracts.
With `--run-dir`, it may inspect existing artifacts for missing or invalid
producer/consumer fields. `--output` writes a JSON report; the workflow default
uses `artifacts/discovery/contract_checks/ts1_contract_preflight.json` before
any candidate generation or evaluator work. Stdout defaults to a short human
summary unless `--format json` is selected.
`discover-workflow-once` also copies the JSON report to
`<run-dir-parent>/repair_workflows/contract_checks/` before no-resume cleanup,
so operator or parent-loop journals retain the exact pre-cleanup diagnostics
even when the report output path is inside the run directory.

This command is not a success substitute. It does not replace evaluator
evidence, TS2 pass-through, promotion review, or final findings report
generation, and it does not invoke agent runtimes or candidate harnesses,
generate candidates, run evaluators, run TS1 or TS2, select candidates, build
promotion packages, or generate the final findings report. It names contract drift early so the
existing fail-closed validators can remain strict.

Exit codes are: `0` for no `error` or `fatal` diagnostics, `1` for contract
diagnostics found, `2` for invalid invocation or unreadable required input, and
`3` for a checker failure before a valid report is produced. Each diagnostic
must name `code`, `severity`, `classification_impact`,
`repair_action`, `missing_or_invalid_field`, `producer`, `consumer`,
`owning_contract`, `path_or_command`, and `redacted_remediation_hint`. The
report also includes a hard-diagnostic `next_action` aggregate; warnings may
carry diagnostic-level repair routing while the report remains runnable.
`repair_action` is separate from `classification_impact`: source/config/docs drift routes to
`delegate_repair`, stale generated run-directory artifacts route to
`clean_regenerate`, true environment blockers route to `blocked_environment`,
non-blocking diagnostics route to `continue`, and ambiguous or sensitive cases
route to `manual_review`. The remediation hint and paths must preserve
hidden-seed, hidden-stress, and credential redaction.

Run-directory marker scans are split by visibility surface:
candidate-visible prompt markdown, agent-visible context/selector artifacts,
maintainer-only metadata, and task-packet contracts. Candidate-visible prompt
path leaks remain hard errors. Maintainer-only metadata marker drift is routed
to the metadata producer instead of being collapsed into a generic prompt or
task-packet blocker. Hidden promotion seed IDs, hidden stress details, `.env`
paths, and credential-like values remain hard fail-closed diagnostics on every
surface.

Passing preflight example:

```text
discover-contract-check: passed
Diagnostics: 0 errors, 0 warnings, 0 info
Highest severity: none
Next action: continue
```

Warning preflight example:

```text
discover-contract-check: passed
Diagnostics: 0 errors, 1 warnings, 0 info
Highest severity: warning
Next action: continue
- RUN_DIR_NOT_PRESENT [warning] ... Run-dir artifact inspection was skipped ...
```

Hard-error preflight example:

```text
discover-contract-check: failed
Diagnostics: 1 errors, 0 warnings, 0 info
Highest severity: error
Next action: delegate_repair
- WORKFLOW_SUCCESS_CONTRACT_DRIFT [error] ... Restore workflow success and preflight path constants ...
```

Warnings are triage context and may coexist with a passing preflight. Hard
`error` or `fatal` diagnostics stop unattended repair before candidate
generation or evaluator work. Source/config/docs drift diagnostics should be
delegated as concrete code or contract defects. Diagnostics that identify stale
generated run-directory artifacts remain `blocked_artifact_contract` for final
report semantics but use `clean_regenerate` for repair routing. Environment
diagnostics remain fail-closed and must not route to source repair. In all
cases, diagnostics explain contract blockers and do not replace final report
evidence.
The preflight diagnostics explain blockers; they do not replace final report evidence.

The owner map for diagnostic surfaces lives in
[`docs/algorithmic-discovery/discovery-subsystem.md`](algorithmic-discovery/discovery-subsystem.md#contract-ownership-map).
It covers discovery config target count, workflow success and preflight output
paths, prompt/task-packet expected outputs, runtime-neutral candidate workspace
contracts, TS2 pass-through artifacts, final report blocked inputs, and blocked
classification diagnostics.

### Targeted Generated-Candidate Workflow Validation

When repeated failures are concentrated in the producer handoff, run the
smallest deterministic generated-candidate slice before launching any long
discovery run. The slice validates the Deep Agents candidate-harness workspace
boundary and runtime-neutral handoff contract:

```bash
uv run python -m pytest tests/regression/test_discovery_candidate_harness.py::test_deep_agents_neural_candidate_reaches_runtime_hot_path_gate -q
```

The slice uses fixture-backed Deep Agents candidate-harness execution to load
one TS1 neural candidate, validate `ts1_neural_implementation_contract` and
`candidate_metadata_template` metadata, check `candidate_harness_run_record`
and `candidate_workspace_summary`, run pre-handoff static validation, review
the generated candidate, and evaluate only the targeted `runtime_gpu_hot_path`
gate. Passing evidence is artifact-backed by `runtime_hot_path_gate.json`,
`evaluation_diagnosis.json`, score JSON, candidate record, and implementation
handoff JSON.

Operator triage order is: `discover-contract-check`; candidate-harness
manifest, run record, and workspace summary; pre-handoff static validation;
then evaluator artifacts. The no-direct-skill-access boundary means Deep Agents
receives only owned prompt, task-packet, schema, and evidence-pack artifacts,
not repo-maintainer runbook paths or bodies. Forbidden non-fixes include
widening allowlists, broad validator weakening, changing simulator or seed
semantics, patching generated artifacts in place, hard-coding runtime budgets,
adding CPU rollout fallbacks, hiding `.cpu()` or `.item()` calls, and treating
CPU timing diagnostics as CUDA synchronization evidence. Narrow validator
precision fixes are allowed only for a documented false positive in an owning
contract, and only when they preserve simulator, seed, redaction, GPU, and
candidate-isolation boundaries while adding an allowed-case regression and a
nearby forbidden-case regression.

### Audit And Runner Lifecycle

Approved launches create a durable reservation before `subprocess.Popen` under:

```text
<artifact_root>/ui_launches/<launch_id>/
```

The reservation directory contains `latest_state.json`, `events.jsonl`,
`event_head.json`, and `process.pid` after spawn. State transitions are
append-only/hash-linked through the event log:

```text
reserved -> spawning -> running -> passed|failed|cancelled
reserved|spawning -> abandoned
reserved|spawning -> failed
```

Reservations stuck in `reserved` or `spawning` past the configured threshold
with no PID are marked `abandoned` on reattach and release their UI lock. Batch
launches use two collision checks: an axis-1 reservation lock under
`ui_launches/index/by_intended_output/`, then an axis-2 pre-spawn freshness
probe for active CLI PID sentinels, recent `journal.jsonl` writes,
in-progress `experiment_tree.json` nodes, and journal rewind conditions. Either
block writes a structured `blocked_reason` and stops before spawning.

Legacy `launch_audits/ui_launch_*.json` files remain readable as provenance,
but only `ui_launches/<launch_id>/latest_state.json` is reattachable runner
state.

### Cancellation, Resume, And Dashboard Services

Batch cancellation terminates the recorded process group, drains stdout/stderr
tails, marks the reservation `cancelled`, and releases the intended-output lock.
Resume is still a CLI/runtime contract: pass `--resume` only when intentionally
resuming the same output directory, then inspect `candidate_store.json`,
`journal.jsonl`, `search_controller.json`, and `experiment_tree.json` as the
source of truth.

Dashboard launches are service-kind reservations. They record
`service_endpoint`, `service_health`, `service_stop_state`, PID metadata, and
stdout/stderr tails. They use endpoint collision locks under
`ui_launches/index/by_service_endpoint/`, set `output_root` to `null`, keep
`expected_outputs` empty, and never participate in batch output validation.
Stopping a service records a stop event, marks health stopped, and releases the
endpoint lock.

### Redaction And Failure Triage

Promotion-aware command previews, stdout/stderr tails, promotion packages, and
UI-managed records pass through `redact_for_ui` and hidden-seed leak checks
before display. The visible `command_preview` is redacted; the sealed
`replay_command` remains in the reservation for exact rerun and is not rendered
as the display command.

Treat failed console launches as triage pointers, not policy evidence. Inspect:

1. `latest_state.json` for `blocked_reason`, `returncode`, `validator_status`,
   `output_checks`, `blocker_findings`, `journal_error`, stdout/stderr tails,
   service health, and artifact heartbeat changes.
2. `events.jsonl` for reservation, selection, approval, spawn, cancel, stop,
   validation, and abandonment events.
3. The run artifacts listed in the relevant output checks. Exit code 0 with
   missing or invalid typed outputs is a failed launch.
4. Promotion packages with `status` or `package_status` of `blocked`; even with
   `--allow-blocked`, these remain failed executions and require human review of
   blockers before any accepted decision.

Manual UI smoke evidence may be recorded only with the actual environment
labels and contracts present. For configured-agent-runtime evidence, verify
credentials, `inf_key`, Deep Agents workflow configs, succeeded local
`AgentTraceRecord` artifacts, model telemetry, candidate-harness summaries, and
required reviews. For GPU-sensitive evidence, verify visible GPU hardware. If
any required external contract is unavailable, record the missing contract and
do not synthesize evidence.

### Discovery Smoke

The everyday runnable smoke tier verifies documentation hygiene and a cheap
contract preflight before the reviewed built-in candidate gate. It is
non-ranking wiring evidence and does not require full TS1 search budgets or
hidden promotion budgets.

```bash
uv run python scripts/check_discovery_docs.py

uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml \
  --output artifacts/discovery/contract_checks/ts1_contract_preflight.json

uv run inventory-lab discover-review configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --task-packet-id legacy_direct_evaluate \
  --output artifacts/discovery/smoke/reviews/builtin_no_order_review.json

uv run inventory-lab discover-evaluate configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --gate baseline_smoke \
  --single-gate \
  --output artifacts/discovery/smoke/evaluations/builtin_no_order
```

### TS1 Configured-NN Study

The TS1 configured-NN study workflow is the normal unattended discovery workflow. It
writes ranking-eligible baseline evidence, Deep Agents planning artifacts,
reviewed implementation handoff artifacts, full TS1 training/evaluation evidence for 10
completed neural-network candidates, analysis reports, run manifests, and
append-only search-controller state. It may produce candidates worth promotion
review, but it does not run hidden promotion gates or record human acceptance.
Do not feed `baseline_smoke` packs into TS1 planning; generate the baseline
pack with `--gate ts1_search_ranking`.

The artifact resolver distinguishes configured completed NN candidates from smoke
probes, built-ins, runner-generated smoke templates, failed candidate-harness
attempts, failed manifest preparations, and untrained placeholders.
`discover-plan-candidates --candidate-budget` materializes task packets only;
`discover-run --max-candidates` is the total evaluated-candidate runner budget.
Neither value is itself proof that the configured-NN study contract was satisfied.
Completed no-winner and no-passer outcomes are valid only after
`NNStudyProgress.target_satisfied` is true and the final report cites internally
complete artifact evidence.

When a selected idea targets `centralized_mlp`, `decentralized_mlp`, or
`gnn_policy`, use the repo-local
`.cursor/skills/ts1-neural-candidate-implementer/` and
`.cursor/skills/candidate-mechanism-reviewer/` runbooks before evaluation.
After each batch, use `.cursor/skills/discovery-evidence-curator/` so the next
planning turn sees real candidate outcomes rather than stale or empty context.
Those repo-local runbooks are maintainer-only references. Deep Agents receives
only owned prompt, task-packet, schema, and evidence-pack artifacts; do not
route `.cursor/skills` paths, file bodies, or generated dumps into
candidate-visible or agent-visible context.

```bash
uv run inventory-lab discover-baseline configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --gate ts1_search_ranking

uv run inventory-lab discover-suggest configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --baseline-pack artifacts/discovery/<run_id>/baseline/baseline_evidence_pack.json \
  --agent-workflow-config configs/discovery/deep_agents/suggest.yaml

# --interactive is terminal-only. UI launch previews use explicit --idea-id
# selections and must reject terminal interactive mode.
uv run inventory-lab discover-plan-candidates configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/<run_id> \
  --baseline-pack artifacts/discovery/<run_id>/baseline/baseline_evidence_pack.json \
  --interactive \
  --agent-workflow-config configs/discovery/deep_agents/plan_candidates.yaml

uv run inventory-lab discover-implement-candidate configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/<run_id> \
  --task-packet <task_packet_id> \
  --gate ts1_search_ranking

uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --max-workers 1 \
  --resume

uv run inventory-lab discover-analyze artifacts/discovery/<run_id> \
  --all-evaluated \
  --agent-workflow-config configs/discovery/deep_agents/analyze.yaml
```

Request TS2 pass-through stress evidence explicitly for every TS1-passing NN
candidate when the claim depends on scaled behavior. The pass-through command
uses the artifact-backed TS1-passer set resolver and typed exclusion records;
one-candidate selector commands are compatibility probes only and do not
satisfy the pass-through contract by themselves:

```bash
uv run inventory-lab discover-ts2-pass-through configs/discovery/baseline.yaml \
  artifacts/discovery/<run_id> \
  --output artifacts/discovery/<run_id>/ts2_stress
```

### Trainable/Checkpoint Search

Use this tier when a TS1 claim depends on a trained neural policy or a selected
checkpoint. `trainable_smoke` is a cheap checkpoint-wiring diagnostic and is
not ranking evidence. Ranking-quality trainable evidence uses
`trainable.ts1_ranking_training`, records training config and checkpoint hashes,
and then flows through the evaluator-owned `ts1_search_ranking` score path.
CPU-configured workflow diagnostics use
`trainable.ts1_ranking_training_cpu_diagnostic`; this path is resource-bounded
and should not be cited as a replacement for GPU-throughput or promotion
readiness evidence.

```bash
uv run inventory-lab discover-trainable-checkpoint configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/<run_id> \
  --training-experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --stage ts1_ranking_training
```

This command derives a trainable-only discovery config from the source config,
runs the stage gate in single-gate mode so the checkpoint is trained once,
launches DDP itself when the training experiment is multi-GPU and
`compute.device: cuda` sees multiple GPUs, writes a reusable
`checkpoint_candidate.py`, and refreshes
`candidate_store.json`, `experiment_tree.json`, `automated_review.json`, and
`candidate_evidence/candidate_evidence_pack.json` for the next planning turn.

Do not use loss curves, smoke checkpoint fixtures, or search-only evidence as
configured-NN completion, TS2 pass-through, final-report, or promotion-readiness
evidence. Promotion still requires hidden held-out evaluation and human review.

### Live Configured-NN Operator Expectations

Run live studies only after the local environment proves the external contracts.
The production Deep Agents smoke commands verify runtime packages, model
credentials, structured-output behavior, and the candidate-harness workspace
boundary. They report only non-secret metadata and fail closed when credentials,
runtime packages, model responses, traces, or candidate workspace outputs are
invalid:

```bash
uv sync --extra dev
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
uv run python -c "import yaml; print(yaml.safe_load(open('configs/runtime/compute.yaml'))['device'])"
nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
uv run python scripts/smoke_deep_agents.py --env-file .env
uv run python scripts/run_live_deep_agents_candidate_harness_smoke.py --env-file .env
```

Do not print `.env`, `inf_key`, bearer tokens, or provider responses that may
contain secrets. The Deep Agents model smoke command reports model availability
without exposing credential values. If the configured Deep Agents runtime is
missing, a model credential is absent, the candidate harness is blocked, auth is incomplete, CUDA is hidden
while `compute.yaml` requests CUDA, model probes fail, or the operator
cannot reserve the expected multi-hour runtime, record `blocked_environment`
with the missing contract name instead of fabricating native fallback artifacts.

Expected live runtime depends on the tier. The smoke tier is minutes. A TS1
configured-NN study is GPU-visible and commonly hours because each counted candidate
needs TS1 training/evaluation evidence plus configured-baseline and
trivial-policy comparisons. The configured `ts1_ranking_training` stage allows
up to 7200 seconds per trainable candidate. The default TS2 pass-through gate
uses `ts2_smoke_experiment.yaml` at the configured `ts2_scaled_stress` budget;
the TS2 fast and scaleout experiments are explicit 8-H100-class multi-GPU
targets and should be launched only with matching runtime and hardware budget.

Use an explicit run directory such as `artifacts/discovery/ts1_run/`. Preserve
the parent repair journal under `artifacts/discovery/repair_workflows/`.
Operator evidence should cite:

- `candidate_store.json`, `journal.jsonl`, `manifest.json`,
  `discovery_gate_catalog.json`, `run_summary.json`, and
  `throughput_summary.json`
- `candidate_evidence/candidate_evidence_pack.json`,
  `context/context_pack.json`, and
  `analysis_evidence/analysis_evidence_pack.json`
- per-candidate `score.json`, `candidate_record.json`, gate artifacts,
  training snapshots, checkpoint hashes, runtime/memory, and hardware metadata
- `ts2_stress/ts2_pass_through_manifest.json` plus per-candidate TS2 result or
  exclusion records
- `final_report/final_findings_report.json` and
  `final_report/final_findings_report.md`

Interpret the final report classification from the artifact, not stdout:
`winner_found` means at least one candidate beat the configured `(s,S)`
baseline. `completed_no_winner`, `completed_no_ts1_passers`, and
`completed_no_ts2_passers` are completed research outcomes when citations,
TS1/TS2 status, baseline/trivial comparisons, KPI movement, runtime/hardware
evidence, and redaction checks are present. `blocked_environment` names a
missing external contract. `blocked_artifact_contract` names an invalid or
missing producer/consumer artifact, hash, citation, pass-through status, or
redaction check. Do not lower production TS1, TS2, or promotion gates to turn a
blocked or no-winner report into a winner.

### Final Report And Promotion Review Workflow

The final findings report is the required study closeout and is generated from
persisted artifacts only. It classifies the run as `winner_found`,
`completed_no_winner`, `completed_no_ts1_passers`,
`completed_no_ts2_passers`, `blocked_environment`, or
`blocked_artifact_contract`. A no-winner or no-passer classification does not
launch `terminal-error-fix` when the candidate store, score artifacts, TS2
result or exclusion records, and redaction checks are internally valid.

Generate the durable report with `inventory-lab discover-final-report`. The
command reads persisted discovery artifacts, cites artifact paths and hashes
where available, records configured `(s,S)` and trivial-policy comparisons,
and reports promotion package status as ready, blocked, not applicable, or not
attempted. Baseline outperformance is reported but is not a precondition for
report generation.

The unattended repair parent journals workflow state under
`artifacts/discovery/repair_workflows/` and keeps that directory outside the
configured run-directory wipe boundary. On success, its operator report includes git
provenance, artifact-backed candidate count, TS1 status, TS2 pass-through
status, final report path, result classification, and redaction status. The
`run-single-loop` parent also writes a redacted durable journal and
`artifacts/run_single_loop/repair_attempt_<n>.json` reports; each repair worker
must write the report before long validation starts, update its
heartbeat/deadline fields while validation runs, and record targeted
reproduction or regression evidence as `TARGETED_REPRODUCTION_RESULT`. The
durable JSON repair report is the authoritative machine-parseable source for
root cause, files changed, validation commands, targeted reproduction outcome,
and partial-validation status. The chat-text machine-readable block is advisory
only; a single missing, malformed, or misnamed advisory field receives one
bounded recovery request instead of immediate loop termination when the JSON
report is valid. The parent owns the full clean workflow rerun and declares
success only from a non-blocked final-report classification plus satisfied
`NNStudyProgress` target evidence in `run_summary.json`, not from stdout or exit
code alone. An unavailable one-candidate promotion-review selection is not a repairable command defect by itself; the parent proceeds to `discover-final-report`
and lets the report classify no-winner or no-passer outcomes from persisted artifacts.

Promotion review is a separate optional long-running validation target. It uses
the production hidden promotion seed bundle from
`configs/discovery/baseline.yaml`, passed promotion-split evidence,
configured-baseline and trivial-policy comparisons, KPI review, analysis and
solution-memory artifacts, reproducibility evidence, and redaction checks.
Reduced fixture configs are acceptable only in tests; do not lower production
promotion budgets to make this tier fast.

```bash
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --candidate-budget 100 \
  --max-workers 1 \
  --gate held_out_promotion \
  --single-gate \
  --resume

uv run inventory-lab discover-analyze artifacts/discovery/<run_id> \
  --all-evaluated \
  --agent-workflow-config configs/discovery/deep_agents/analyze.yaml

# Terminal shell capture only; UI promotion selection must come from the
# resolver-backed selection event, not captured stdout.
DISCOVERY_CANDIDATE_NODE_ID=$(uv run inventory-lab discover-select-candidate \
  artifacts/discovery/<run_id> \
  --eligibility promotion-reviewed \
  --format id)

uv run inventory-lab discover-promote artifacts/discovery/<run_id> \
  "$DISCOVERY_CANDIDATE_NODE_ID" \
  --agent-workflow-config configs/discovery/deep_agents/promote.yaml \
  --allow-blocked

uv run inventory-lab discover-final-report \
  configs/discovery/baseline.yaml \
  artifacts/discovery/<run_id> \
  --output artifacts/discovery/<run_id>/final_report

uv run inventory-lab discover-human-decision \
  artifacts/discovery/<run_id> "$DISCOVERY_CANDIDATE_NODE_ID" \
  --decision rejected \
  --reviewer local_reviewer \
  --rationale "Rejected until promotion findings are resolved by human review."
```

The rejection step is an optional deterministic terminal record for unresolved
findings. Do not record accepted decisions in unattended automation. Accepted
decisions require deterministic promotion-review eligibility, a
promotion-review artifact reference, and explicit human action after package
review; `record_human_decision` enforces those prerequisites.

## Start An Unattended Run

Use an explicit output directory so every artifact can be recovered without chat
history:

```bash
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --candidate-budget 100 \
  --max-workers 1
```

For TS2 pass-through stress evidence, run the candidate-set TS2 pass-through
command. It evaluates each artifact-resolved TS1-passing NN candidate or records
a typed exclusion:

```bash
uv run inventory-lab discover-ts2-pass-through configs/discovery/baseline.yaml \
  artifacts/discovery/<run_id> \
  --output artifacts/discovery/<run_id>/ts2_stress
```

## Resume A Run

Runner state is append-only in `candidate_store.json` and `journal.jsonl`.
Resume the same output directory:

```bash
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --resume
```

Before resuming, inspect:

- `manifest.json` for the original command, configs, seeds, hardware, candidate
  list, failures, prompts, traces, reports, and validation commands;
- `ideas/index.jsonl` for the live idea catalog; planning uses active,
  hash-verified index entries and ignores stale `ideas/idea_*.json` archives;
- `candidate_evidence/candidate_evidence_pack.json` for bounded candidate
  memory; planning agent traces should cite this pack rather than every
  per-candidate score or record path;
- `context/context_pack.json` for the bounded planning context consumed by the
  configured agent runtime;
  planning traces, `run_summary.json`, and `manifest.json` cite its
  `context_pack_hash`;
- `analysis_evidence/analysis_evidence_pack.json` for the bounded analysis
  context consumed by `discover-analyze`; analysis agent traces cite its
  `evidence_pack_hash` rather than raw full-history score, review,
  candidate-record, or solution-database artifacts;
- `search_controller.json` for stop conditions, batch decisions, and gate
  requests;
- `throughput_summary.json` for failure rate, timeout rate, GPU visibility, and
  GPU-hours-per-valid-candidate;
- `discovery_gate_catalog.json` for TS1/TS2 gate order and gate-level target
  overrides.

Quick context inspection:

```bash
uv run python -c "import json; from pathlib import Path; p=Path('artifacts/discovery/<run_id>/context/context_pack.json'); d=json.loads(p.read_text()); print(d['context_pack_hash']); print(d['budget_report']); print(d['redaction_audit'])"
uv run python -c "import json; from pathlib import Path; p=Path('artifacts/discovery/<run_id>/analysis_evidence/analysis_evidence_pack.json'); d=json.loads(p.read_text()); print(d['evidence_pack_hash']); print(d['budget_report']); print(d['redaction_audit'])"
```

When reading `budget_report`, verify `included_count`, `omitted_count`,
`emitted_chars`, and `emitted_bytes` are within the configured max units. The
`inclusion_reason` field explains why a section entered working context, while
section-level `omitted_count` values explain which history was deliberately
left in append-only provenance. A healthy pack has a non-empty hash, a passed
redaction audit, and agent traces whose telemetry cites the same hash.

## Failure Triage

Use file artifacts as the source of truth:

1. Open `run_summary.json` and `manifest.json` to identify failed candidate
   nodes and their score paths.
2. For each failed candidate, inspect `score.json`, `candidate_record.json`,
   `evaluation_diagnosis.json`, and `gates/<gate>.json`.
3. Treat `static_check_failed`, `invalid_interface`,
   `shape_or_device_mismatch`, `hidden_cpu_sync`, `timeout`, and
   `memory_budget_exceeded` as candidate or budget failures unless the
   diagnosis shows missing evaluator artifacts.
4. If `manifest.json` or `discovery_gate_catalog.json` is missing, rerun the
   affected candidate before promotion review; do not infer missing context from
   chat history.
5. If planning appears stale, inspect `ideas/index.jsonl` first. Active,
   hash-verified index entries are eligible for planning; stale
   `ideas/idea_*.json` archives are provenance only.
6. If planning or analysis context appears too small, inspect the relevant
   pack's `budget_report`, `inclusion_reason`, and `omitted_count` fields
   before increasing budgets. Omitted history should stay recoverable through
   source artifact refs and full append-only archives.
7. If analysis agent traces list raw `score.json`, review, candidate-record, or
   solution-database artifacts as input IDs, treat the run as invalid for
   promotion review and rerun `discover-analyze` after fixing the analysis
   evidence-pack wiring.
8. When `score.json`, `evaluation_diagnosis.json`,
   `runtime_hot_path_gate.json`, review records, or
   `candidate_evidence/candidate_evidence_pack.json` contain
   `repair_context`, use it as bounded repair evidence. The expected fields
   include `diagnostic_kind`, `gate_name`, `candidate_latency_ms`,
   `baseline_latency_ms`, `candidate_to_baseline_ratio`,
   `max_act_time_ratio`, `timing_source`, `device`,
   `gpu_synchronization_evidence`, `candidate_source_path`,
   `owning_contract`, and redaction flags such as `hidden_seed_ids_absent`,
   `hidden_stress_details_absent`, `credentials_absent`,
   `repo_local_skill_bodies_absent`, and
   `generated_artifact_dumps_absent`.

GPU-sensitive failures require checking `runtime_hot_path_gate.json` when
present and the GPU visibility block in `manifest.json`. Do not add rollout-loop
CPU fallbacks, `.cpu()`, `.numpy()`, `.item()`, or per-environment Python loops
to make a candidate pass.
`diagnostic_kind=runtime_ratio` is a hidden-CPU-sync repair only when CUDA
synchronization evidence is present. `diagnostic_kind=explicit_static_sync`
points to a static producer/candidate contract problem.
`diagnostic_kind=mechanism_drift` covers action-scale probe, constant-zero,
shape-only, and representation-metadata mismatch checks. `artifact_contract`
covers stale or missing evidence packs. In all cases, keep hidden seeds, hidden
stress details, credentials, repo-local skill bodies, and generated artifact
dumps out of repair prompts and evidence packs.

## Promotion Handoff

A promotion-review package must cite explicit artifacts:

- candidate code snapshot or built-in candidate reference;
- `manifest.json`, `score.json`, `candidate_record.json`,
  `evaluation_diagnosis.json`, and gate artifacts;
- resolved discovery and experiment configs;
- baseline and trivial-policy comparisons;
- TS1 search and validation evidence;
- TS2 stress evidence or typed exclusion records for TS1-passing NN candidates;
- analysis report, solution database record, and any human-decision record;
- validation commands and hardware metadata.

Promotion remains human-reviewed and held-out-gate dependent. Runner automation
permissions for hidden promotion gates, PR creation, champion status, and human
decision synthesis must stay false in Discovery Mode. An accepted decision is a
manual action against a package whose deterministic status permits review, not a
runner, agent-runtime, or shell-script outcome.
