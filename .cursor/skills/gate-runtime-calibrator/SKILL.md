---
name: gate-runtime-calibrator
description: Review discovery runtime hot-path gate settings so they detect hidden synchronization and pathological runtime without rejecting meaningful TS1 policies solely for being slower than no-order.
---

# Gate Runtime Calibrator

## Purpose

Keep runtime gates aligned with their evidence class. CPU timing is diagnostic;
CUDA timing with synchronization evidence can support `hidden_cpu_sync`
rejections. Do not use no-order latency as a hard CPU acceptance threshold for
real policies.

## Read First

- `docs/agent_governance.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `configs/runtime/compute.yaml`
- the active discovery config
- `runtime_hot_path_gate.json` for the candidate under review

## Review Rules

- When `runtime_sync_policy: cpu_diagnostic`, record timing ratios and warnings
  but do not fail a candidate solely for exceeding `max_act_time_ratio`.
- Emit `hidden_cpu_sync` only from CUDA-visible runtime evidence.
- Keep AST/static scan as the first line of defense for `.cpu()`, `.numpy()`,
  `.item()`, `tolist()`, tensor truthiness, and per-environment loops.
- Compare expensive candidates against realistic references before proposing a
  hard latency threshold: configured `(s, S)`, a small MLP forward, or a prior
  accepted neural candidate.
- Preserve timeout and memory caps as hard gates.

## Required Output

For a calibration recommendation, report:

- compute device from `configs/runtime/compute.yaml`
- requested gate device and runtime sync policy
- timing source and whether CUDA synchronization evidence exists
- candidate latency, reference latency, and ratio
- whether the result is diagnostic, hard failure, or promotion-blocking missing
  evidence
- the smallest config or code-contract change needed
