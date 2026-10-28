# PPO zero-fill diagnosis

## Authorization and scope

On 2026-10-16 the user authorized investigating existing PPO run outputs and
tracing the zero-fill failure. This is a diagnostic child of completed PPO
experiment `experiment-98aff5c9-d9e0-4026-be30-34bead676b36`, not a new policy
training campaign. The child is `experiment-bb629888-bcb5-4b2f-a06c-76f10d903ad9`.
Proceed through Arena without additional confirmation for the bounded work below.

Focus exclusively on the standalone PPO campaign for `retail_10n_2000sku_v1`.
Use `runs/baseline-ppo/20261016-retail2000-restart/handoff.json` and its immutable
source, configuration, checkpoint, development-evaluation and comparison paths.
Read `src/ppo/README.md` and `plans/retail2000-example-rerun.md` for context.
Use existing policy-development/Python skills and the Slurm/connection skills
if shared-storage inspection or bounded execution is needed.

Preserve parent metrics, selected bundles, source, configurations, final protocol
and existing evidence. Do not retrain, tune, change the policy or deployment rule,
replace original metrics, or touch unrelated GNN/cuOpt work. The document's PPO
recipe and the assistant's earlier hypotheses are context, not established causes.

## Questions and falsifiable hypotheses

Find whether zero fill arises from (a) order gates below the deterministic
threshold, (b) inadequate quantities, (c) DC stock starvation or allocation,
(d) training/deployment action-distribution mismatch, or (e) a reporting/window,
action-mapping or numerical issue. Multiple mechanisms may coexist. Distinguish
observed evidence from hypotheses about optimization incentives or causality.

## Evidence-first tracing

1. Inventory available local and referenced shared-storage artifacts. Record
   identities, hashes, actual tensor names/shapes/windows, checkpoint availability,
   and missing signals. Read existing outputs before simulating anything.
2. For both training seeds, summarize zero-fill demanded pairs across all saved
   development checkpoints where inexpensive, with detailed comparisons at
   updates 280, 300, 320 and 400. Add 340/360/380 only where needed to locate onset.
   Include the seed-matched imitation parent and native reference as controls.
3. Reconcile the exact selector criterion with native demand and lost sales:
   distinguish per-episode zeros from zero episode-mean pair fill, measurement
   versus late-window zeros, no-demand cases, missing/NaN data and numerical
   tolerances. Do not substitute rounded aggregate metrics for this test.
4. Identify every failing store/SKU pair, its demand class/rate and first failing
   checkpoint. Quantify count, demand, fulfilled demand, lost sales, cost share
   and reference/parent fill. Use named stores/routes and original indices.
5. Trace representative failing pairs and matched healthy controls through both
   upstream DC and retailer routes. Inspect requested actions, actual accepted
   flows if recorded, arrivals, on-hand inventory, pipeline and daily demand.
   Verify the native timing of observations, arrival processing, requests and
   fulfillment before aligning arrays. Do not equate arrival with same-day
   acceptance or infer acceptance solely from a request.
6. Inspect saved gate probabilities/logits, conditional quantities and action
   bounds if available. Where unavailable, use the smallest faithful replay
   needed to expose them. Inspect all incoming eligible routes, their priorities,
   source stock, effective gate probabilities and deterministic threshold margins.
   Verify that any instrumentation leaves original deterministic actions unchanged.
7. On identical observed states, compare frozen checkpoints/parent gate and
   quantity outputs where useful. Report stochastic order probability and
   deterministic decisions without claiming that a stochastic full rollout would
   repair service. Do not claim an absorbing starvation state without evidence
   of persistent behavior and replenishment response.
8. Relate onset to already-saved PPO training KL, entropy, losses, gradients and
   optimizer-step counts where available. Do not infer low-demand neglect or gate
   collapse simply from a falling aggregate cost curve.

## Bounded replay, only for missing evidence

Original evaluation contract is CPU, one Torch thread, world size one, two native
environments, consecutive ordered development pairs; each episode is 425 days:
60 warmup plus 365 measured days, with the original late-window definition.
Preserve dependency revision, source/config hashes, reset behavior and actual
exogenous streams. Never isolate a SKU by changing topology or regroup episodes
and then present that as the original trajectory. Only development labels are
needed; no new confirmation or stochastic policy comparison campaign.

Prefer one representative existing episode group and expand only if needed to
resolve heterogeneous failures. Maximum 24 two-environment, 425-day replay calls,
zero GPUs, 32 allocated CPU-core-hours and two hours elapsed execution. Record
measured runtime and stop expansion before these limits; complete the report
with any remaining uncertainty. Use scheduler-managed CPU allocations when
required by cluster skills. No long training jobs or full repeated evaluations.
Prove original demand/lead-time and action equality for replayed groups before
using instrumented diagnostics. Keep compact pair/route traces rather than
unnecessary full duplicate trajectories. Existing-artifact analysis may cover
all original development episodes without regenerating them.

## Deliverables and completion

- Diagnostic implementation, if needed, under `src/ppo-zero-fill-diagnosis/`.
- New evidence under `runs/ppo-zero-fill-diagnosis/20261016/`, including artifact
  inventory, provenance, commands, complete failing-pair tables, compact traces,
  replay parity checks, and machine-readable findings with uncertainties.
- Full diagnostic report at `src/ppo-zero-fill-diagnosis/README.md`: explain
  what fails, where it first appears, why the evidence supports each mechanism,
  what cannot be concluded, and the smallest justified follow-up intervention.
- Use plots/tables only where useful to show gate, stock, demand and shipment
  evolution. Report final parent performance separately from rejected development
  checkpoints. No unsupported result or hypothetical fix is a measured success.
- The investigation is complete when the saved outputs have been audited and
  failure mechanisms traced as far as the bounded evidence permits. Do not
  fabricate five policy leaderboard metrics for a diagnostic task or resubmit
  parent final metrics as a new result. Explicitly identify this scope to the
  Arena judge and return the report/evidence paths.
