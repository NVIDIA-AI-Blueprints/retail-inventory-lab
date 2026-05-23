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
4. `ts2_scaled_stress` as the finalist scaled stress gate, using
   `target.scenario: test_structure_2` and
   `configs/experiments/ts2_smoke_experiment.yaml`;
5. hidden held-out promotion and champion gates.

The evaluator default remains TS1 search ranking when `--gate` is omitted.
Operators must request `--gate ts2_scaled_stress` explicitly for TS2 stress
evidence. Hidden promotion seed IDs and hidden stress details must not appear in
candidate prompts, manifests, logs, summaries, or review packages.

## Workflow Tiers

Use the smallest tier that answers the operational question.

| Tier | Runtime and hardware | Candidate budget | Evidence boundary |
| --- | --- | --- | --- |
| Discovery smoke | Minutes on CPU or a single visible GPU. | One reviewed built-in candidate, `baseline_smoke` only. | Non-ranking wiring evidence; no TS1 ranking or promotion claims. |
| TS1 search | GPU-visible search, typically hours for a complete batch. | Default discovery budget is 100 candidates with `ts1_search_ranking`. | Planning context must use ranking-eligible baseline evidence and must redact promotion seeds. |
| Trainable/checkpoint search | GPU training plus evaluator rollout, commonly multi-hour per ranking candidate. | `trainable.ts1_ranking_training` for ranking; `trainable_smoke` only for wiring. | Checkpoint hashes and training config hashes are evidence; training curves alone are not. |
| Promotion review | Long-running GPU-visible held-out evaluation. | One selected eligible finalist at a time. | Hidden held-out summaries only, deterministic package, explicit human review. |

### Discovery Smoke

The everyday runnable smoke tier verifies documentation hygiene and a cheap
reviewed built-in candidate gate. It is non-ranking wiring evidence and does
not require full TS1 search budgets or hidden promotion budgets.

```bash
uv run python scripts/check_discovery_docs.py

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

### TS1 Search

The TS1 search workflow is the normal unattended discovery workflow. It writes
ranking-eligible baseline evidence, NAT planning artifacts, reviewed
implementation handoff artifacts, candidate evaluations, analysis reports, run
manifests, and append-only search-controller state. It may produce promotion
candidates, but it does not run hidden promotion gates or record human
acceptance. Do not feed `baseline_smoke` packs into TS1 planning; generate the
baseline pack with `--gate ts1_search_ranking`.

```bash
uv run inventory-lab discover-baseline configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --gate ts1_search_ranking

uv run inventory-lab discover-suggest configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --baseline-pack artifacts/discovery/<run_id>/baseline/baseline_evidence_pack.json \
  --nat-workflow-config configs/discovery/nat/suggest.yaml

# --interactive is terminal-only. UI launch previews use explicit --idea-id
# selections and must reject terminal interactive mode.
uv run inventory-lab discover-plan-candidates configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/<run_id> \
  --baseline-pack artifacts/discovery/<run_id>/baseline/baseline_evidence_pack.json \
  --interactive \
  --nat-workflow-config configs/discovery/nat/plan_candidates.yaml

uv run inventory-lab discover-implement-candidate configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/<run_id> \
  --task-packet <task_packet_id> \
  --gate ts1_search_ranking

uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --max-candidates 100 \
  --max-workers 1 \
  --resume

uv run inventory-lab discover-analyze artifacts/discovery/<run_id> \
  --all-evaluated \
  --nat-workflow-config configs/discovery/nat/analyze.yaml
```

Request TS2 finalist stress evidence explicitly when the claim depends on
scaled behavior:

```bash
uv run inventory-lab discover-evaluate configs/discovery/baseline.yaml \
  --candidate <candidate_ref> \
  --gate ts2_scaled_stress \
  --output artifacts/discovery/<run_id>/ts2_stress/<candidate_id>
```

### Trainable/Checkpoint Search

Use this tier when a TS1 claim depends on a trained neural policy or a selected
checkpoint. `trainable_smoke` is a cheap checkpoint-wiring diagnostic and is
not ranking evidence. Ranking-quality trainable evidence uses
`trainable.ts1_ranking_training`, records training config and checkpoint hashes,
and then flows through the evaluator-owned `ts1_search_ranking` score path.

```bash
uv run inventory-lab train configs/experiments/ts1_experiment.yaml

uv run inventory-lab discover-evaluate configs/discovery/baseline.yaml \
  --candidate <checkpoint_backed_candidate_ref> \
  --gate ts1_search_ranking \
  --output artifacts/discovery/<run_id>/checkpoints/<candidate_id>
```

Do not use loss curves, smoke checkpoint fixtures, or search-only evidence as
promotion readiness. Promotion still requires hidden held-out evaluation and
human review.

### Promotion Review Workflow

Promotion review is a separate long-running validation target. It uses the
production hidden promotion seed bundle from `configs/discovery/baseline.yaml`,
passed promotion-split evidence, configured-baseline and trivial-policy
comparisons, KPI review, analysis and solution-memory artifacts, reproducibility
evidence, and redaction checks. Reduced fixture configs are acceptable only in
tests; do not lower production promotion budgets to make this tier fast.

```bash
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/<run_id> \
  --max-candidates 101 \
  --max-workers 1 \
  --gate held_out_promotion \
  --single-gate \
  --resume

uv run inventory-lab discover-analyze artifacts/discovery/<run_id> \
  --all-evaluated \
  --nat-workflow-config configs/discovery/nat/analyze.yaml

# Terminal shell capture only; UI promotion selection must come from the
# resolver-backed selection event, not captured stdout.
DISCOVERY_CANDIDATE_NODE_ID=$(uv run inventory-lab discover-select-candidate \
  artifacts/discovery/<run_id> \
  --eligibility promotion-reviewed \
  --format id)

uv run inventory-lab discover-promote artifacts/discovery/<run_id> \
  "$DISCOVERY_CANDIDATE_NODE_ID" \
  --nat-workflow-config configs/discovery/nat/promote.yaml \
  --allow-blocked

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
  --max-candidates 100 \
  --max-workers 1
```

For a targeted finalist stress check:

```bash
uv run inventory-lab discover-evaluate configs/discovery/baseline.yaml \
  --candidate <candidate_ref> \
  --gate ts2_scaled_stress \
  --output artifacts/discovery/<run_id>/ts2_stress/<candidate_id>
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
  memory; planning NAT traces should cite this pack rather than every
  per-candidate score or record path;
- `context/context_pack.json` for the bounded planning context consumed by NAT;
  planning traces, `run_summary.json`, and `manifest.json` cite its
  `context_pack_hash`;
- `analysis_evidence/analysis_evidence_pack.json` for the bounded analysis
  context consumed by `discover-analyze`; analysis NAT traces cite its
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
redaction audit, and NAT traces whose telemetry cites the same hash.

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
7. If NAT analysis traces list raw `score.json`, review, candidate-record, or
   solution-database artifacts as input IDs, treat the run as invalid for
   Phase 5 and rerun `discover-analyze` after fixing the analysis evidence-pack
   wiring.

GPU-sensitive failures require checking `runtime_hot_path_gate.json` when
present and the GPU visibility block in `manifest.json`. Do not add rollout-loop
CPU fallbacks, `.cpu()`, `.numpy()`, `.item()`, or per-environment Python loops
to make a candidate pass.

## Promotion Handoff

A promotion-review package must cite explicit artifacts:

- candidate code snapshot or built-in candidate reference;
- `manifest.json`, `score.json`, `candidate_record.json`,
  `evaluation_diagnosis.json`, and gate artifacts;
- resolved discovery and experiment configs;
- baseline and trivial-policy comparisons;
- TS1 search and validation evidence;
- TS2 stress evidence when relevant to the finalist claim;
- analysis report, solution database record, and any human-decision record;
- validation commands and hardware metadata.

Promotion remains human-reviewed and held-out-gate dependent. Runner automation
permissions for hidden promotion gates, PR creation, champion status, and human
decision synthesis must stay false in Discovery Mode. An accepted decision is a
manual action against a package whose deterministic status permits review, not a
runner, NAT, or shell-script outcome.
