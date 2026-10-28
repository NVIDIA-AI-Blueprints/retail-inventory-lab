# (s,S) policy tuned for 97% service

Experiment: `experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52`.
Parent: `experiment-de15a62a-43de-4e8a-be6a-b81c8e7fa773`
([parent report](../src/s-s/README.md)).
Execution authorized by the user on 2026-10-25. Arena owns the current lifecycle status.

## Objective and hypothesis

Tune an (s,S) policy on `retail_10n_2000sku_v1` to attain at least
97% mean native service level. Interpret the target as
`mean_service_level_percentage >= 97.0`, using Inventory Lab's existing
per-episode service definition and aggregation. Report fill rate separately.
This is an aggregate target, not a promise of 97% service for every SKU or node.

The hypothesis is that adjusting reorder and order-up-to levels within the
(s,S) policy family can meet this target. Among qualifying development
candidates, select the lowest mean native operating cost. Report the achieved
service margin and cost tradeoff; do not require exact equality to 97% or
introduce a tolerance that treats below-target service as passing.

The parent's recorded 64-episode confirmation achieved service
95.7724031060934%, fill 94.83386436477304%, and mean cost 21108312.625.
These are historical reference results, not child measurements.

## Scope and tuning

Preserve the parent's scenario, graph, costs, demand, lead times, physical
constraints and observation availability. Retain the (s,S) reorder rule and
valid ordered thresholds; no learned policy or alternative optimization policy.
Inventory Lab remains authoritative for transitions, feasible shipments and KPIs.

The developer should inspect supported public policy configuration first and
reuse the native policy wherever its interface permits tuning. If a small
example-owned parameterization is required, document it explicitly, preserve
(s,S) semantics, and do not modify the installed package. Start with a small
interpretable parameterization of reorder and order-up-to levels, rather than
independent manual exceptions for individual SKUs. Record search bounds,
parameter meanings, search budget and stopping rules before tuning.

Use simulation to measure each candidate's service and cost; a nominal service
parameter alone is not evidence of achieved service. Include the untuned parent
as a control. Use common random streams for candidate comparisons. Freeze the
selected parameters using development data only. If no candidate qualifies,
report the shortfall and search limitations rather than claiming success.

## Parallel candidate evaluation

User amendment (2026-10-25): authorize up to eight GPUs concurrently for this
experiment so independent grid settings can be evaluated on different GPUs.
This supersedes the previous one-GPU allocation and sequential search execution.
Use one evaluation process per GPU with isolated outputs and explicit device
binding. Preserve each candidate's two-environment rollout grouping, world size
one, episode labels, native semantics and common random streams. Parallelism is
across candidates; it must not change the statistical evaluation protocol.

Use available GPUs up to the eight-GPU total experiment limit, counting all
probe, parent, candidate, reload and confirmation allocations. Scale CPU and
host-memory requests to the measured per-process requirements. GPU allocation
and scheduling details belong in execution evidence, not portable policy code.

Retain the predeclared 12-point grid and at most eight refinement candidates.
Complete and verify the coarse grid before choosing the refinement center; then
run independent refinement points in parallel. Freeze the final selection only
after every required candidate finishes and verifies. Preserve deterministic
candidate identifiers and selection tie-breaks so completion order cannot alter
the result. Do not select only the fastest-finishing candidates.

Reuse completed verified evaluations when their source, parameters and stream
protocol remain valid; preserve partial attempts separately. Reconcile existing
jobs before launching replacements so obsolete allocations do not exceed the
limit or duplicate work. Record the amended execution budget and actual GPU
usage before launching parallel work. Keep development-only selection and the
97% service acceptance rule unchanged.

## Evaluation and acceptance

Use the parent's 60 warmup plus 365 measured days without an intervening reset.
Start with the 32-episode development protocol in
`configs/evaluation/retail2000_restart_development.yaml`. Reserve the 64-episode
parent confirmation protocol in
`configs/evaluation/retail2000_restart_confirmation.yaml` for evaluation of the
frozen candidate. User amendment (2026-10-25): run development/tuning and
confirmation evaluation on GPU (CUDA), superseding the original CPU requirement.
Evaluate the untuned parent again on the same GPU protocol as the tuned child;
use those GPU results for the canonical paired comparison. Historical CPU
results remain contextual and must not be silently used as a GPU comparator.
Keep the locked dependency revision, scenario, horizons and episode labels.
Start with two environments, world size one and ordered rollout pairs; any
GPU batching change must be predeclared before tuning, applied identically to
parent and candidates, and reflected in stream identities. Verify actual demand
and lead-time agreement within GPU comparisons; identical CPU/GPU seed labels
alone do not prove matching exogenous draws. Record CUDA/device, dtype, batching,
and runtime provenance. GPU evaluations must actually execute simulator and
policy tensor work on CUDA, not merely reserve a GPU for CPU evaluation. If CUDA
execution is blocked, report the blocker rather than silently falling back to
CPU. CPU-only wiring checks may remain small diagnostics, not final evidence.
Use the developer execution skills for GPU allocation and shared storage.

Do not use confirmation results to retune the candidate. Any additional tuning
or independent confirmation seeds must be declared before their use, kept
disjoint, and reported separately. The reused confirmation labels support a matched GPU parent/child comparison
after stream verification; disclose that historical CPU parent results on those
labels were already known when planning this experiment.

Acceptance requires valid finite actions and native metrics, complete episodes,
verified stream pairing, reproducible policy export/reload, and frozen-candidate
confirmation mean service of at least 97%. Report trajectory-level confidence
intervals for service and paired cost/service differences, including whether the
service interval crosses 97%; a passing sample mean alone is not a population
guarantee. Summarize demanded node/SKU and late-window service to expose poor
subgroups hidden by the aggregate. Report cost increases honestly; a cost
reduction versus the parent is not a prerequisite for the service target.

## Deliverables

Implement through an Arena developer job after execution is requested, using
`inventory-policy-development` and the project's execution skills as applicable.
Keep source in `src/s-s-service-97/`, configuration in `configs/`, and evidence
in `runs/s-s-service-97/`. Preserve parent artifacts and other experiments.
Use the existing uv environment and public Inventory Lab APIs.

Produce a portable frozen policy configuration, the complete development search
trace, commands, seeds, scenario/configuration/dependency hashes, native
per-episode metrics, stream checks, reload evidence and a final comparison.
Write the full report to `src/s-s-service-97/README.md`. Export the configured
Arena metrics from the canonical confirmation: `mean_total_cost`,
`mean_fill_rate_percentage`, `mean_service_level_percentage`, `total_cost_std`,
and `cvar_95_total_cost`, preserving native definitions and percentage units.

Existing local `details.pt` artifacts were archived to `details.pt.gz` by user
request. Readers and direct links were intentionally not updated. Do not repair
unrelated readers or rewrite historical evidence as part of this experiment.
