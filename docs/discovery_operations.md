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
- `search_controller.json` for stop conditions, batch decisions, and gate
  requests;
- `throughput_summary.json` for failure rate, timeout rate, GPU visibility, and
  GPU-hours-per-valid-candidate;
- `discovery_gate_catalog.json` for TS1/TS2 gate order and gate-level target
  overrides.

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
decision synthesis must stay false in Discovery Mode.
