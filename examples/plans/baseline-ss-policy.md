# Native baseline (s,S) — retained experiment plan

This is a portable summary of the approved historical plan and material amendments. It is not a new authorization to repeat the full campaign. The original plan hash and code revision are retained in [provenance](../src/baseline-ss-policy/assets/provenance.json).

## Objective, protocol, and amendments

Establish the unchanged native `BaselineSSPolicy` as the root reference. Do not tune thresholds, introduce alternate routing, or change simulator costs or transitions. Success means completed evaluation and fresh-process diagnostic reload, not superiority to another policy.

The approved budget was one fixed baseline evaluation, separate 32-row/eight-row diagnostics, and their replays; no search or training campaign. Final evaluation used 1,000 trajectories in 31 groups of 32 plus eight, on GB300, with 180 warmup and 365 measured days. Preserve native float32 behavior, ordered group seeds, and metric-only reset.

An approved continuation made finite cross-aggregation accounting discrepancies diagnostic-only (`atol=0.01`, `rtol=1e-4`), while retaining native KPI totals and original replay tolerances. Previously completed evidence was reused; a missing eight-row diagnostic and the reserved evaluation were completed. The retained statistics record that distinction.

## Current reproduction scope

Use the commands, prerequisites, and output paths in the [experiment report](../src/baseline-ss-policy/README.md). Run bounded compatibility checks first; write all new results to fresh directories under `runs/`. Full historical numbers remain evidence from the recorded revision and hardware, not promises about a current-device rerun. Inventory Lab remains authoritative for scenario, transitions, feasibility, and KPIs.
