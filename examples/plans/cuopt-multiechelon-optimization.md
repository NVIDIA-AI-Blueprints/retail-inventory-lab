# cuOpt multi-echelon optimization — retained experiment plan

This is a portable summary of the approved historical plan and material amendments. It is not a new authorization to repeat the full campaign. The original plan hash and code revision are retained in [provenance](../src/cuopt-multiechelon-optimization/assets/provenance.json).

## Objective, protocol, and amendments

Test a daily cuOpt LP over all eligible routes and shared pools, targeting at least 10% lower native mean cost than the tuned parent: <=19,463,663.1096 CU. Preserve native accounting and distinguish the LP's surrogate costs from charged simulator costs. Use the recorded solver settings, two shortage segments, setup-cost approximation, conservative projection, and tuned-parent fallback.

The original budget was twelve elapsed hours shared across both GPUs and all development, search, validation, export, replay, and reporting. Original final evaluation called for 1,000 trajectories, 180 warmup and 365 measured days, plus separate 32/eight-row fresh-process diagnostics.

Approved amendments stopped screening, restricted validation to completed finalists, selected a1-15, and finally stopped all further evaluation. The last amendment authorized SUCCESS using the completed 256-row validation metrics. Final reserved evaluation, selected-policy diagnostic replay, and complete export verification were waived. SUCCESS therefore means accepted early closure, not completion of the original final-test contract.

New compatibility runs are separately authorized repository checks. They do not reopen the historical experiment or overwrite its records. Keep validation metrics distinct from new smoke results.

## Current reproduction scope

Use the commands, prerequisites, and output paths in the [experiment report](../src/cuopt-multiechelon-optimization/README.md). Run bounded compatibility checks first; write all new results to fresh directories under `runs/`. Full historical numbers remain evidence from the recorded revision and hardware, not promises about a current-device rerun. Inventory Lab remains authoritative for scenario, transitions, feasibility, and KPIs.
