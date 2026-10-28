# cuOpt LP rerun: 10 nodes and 2,000 SKUs

## Active assignment: full evaluation of frozen pilot (2026-10-17)

The user explicitly authorized dispatch for full evaluation and use of all 16
cluster GPUs. This supersedes the capped phase's stop, eight-GPU limit and ban
on new evaluation jobs. It does not reopen economic tuning or candidate search.
Use the existing experiment and developer thread; preserve all prior evidence.

Freeze and evaluate the selected corrected-source v2-eoq150 candidate identified
in runs/cuopt-lp/20261016-retail2000-restart/20261017-cap-update/checkpoint-handoff.json.
Bundle: provisional-policy/policy.json within that directory; SHA-256
f1d92def59500d4ef18f2fb0a4c70629679fae37d15fd004ec3d845218dc824b.
Source archive SHA-256:
3711ad0cdb9b5ce5b955a554094a01b1a578cb38e9c7cf0e47b00bcc3d9e407b.
Retain H28, retailer safety 2.25, upstream 0, shortfall coefficient 5,
review cap 14, review strength 2, EOQ scale 1.5, throughput floor 1.0,
and review safety window. No H56 sweep or parameter optimization is required
for this evaluation; explicitly retain unresolved horizon adequacy as a limit.

Complete the predeclared 32-episode development evaluation (21640001–21640032)
and 64-episode final confirmation (21680001–21680064), each 60 warmup + 365
measured days with physical state carried across the boundary. The candidate
is already chosen: do not reselect or tune after expanded results. Evaluate it
through final confirmation even if economic outcomes disappoint, provided it
remains technically valid. Use native CPU/two-environment/world1/one-thread
ordered grouping and exact paired exogenous streams. Reuse completed first-pair
evidence only with verified identical immutable policy/source/runtime/protocol.
Reuse valid comparator artifacts or evaluate frozen native SS and both repaired
PPO coefficient-0.1/update400 comparators on matching labels; do not wait for
tech-blog PPO reproduction or compare unmatched report aggregates.

Use up to 16 concurrently allocated GPU devices for this cuOpt phase when
available, within the physical/project total of 16. PPO retains its separate
up-to-eight-GPU authorization; submit useful independent cuOpt evaluation jobs
and let Slurm share available resources. Do not cancel/preempt other workloads
or create completion dependencies on PPO/GNN. GPU count is a ceiling, not a
requirement to reserve idle devices. Keep one solver process per GPU unless
existing controlled evidence supports another choice; shard by complete native
episode pairs and verify native aggregation/replay, never average shard SDs.

Before submitting, record a finite profiled resource plan for these fixed 96
episodes and necessary audits, using measured corrected-pilot solve times and
bounded recovery; explicitly account for earlier work and final-evaluation
reserve. No open-ended retries or budget resets. Preserve immutable source,
strict Optimal status/componentwise residual acceptance, bounded numerical
cleanup and all failed solver attempts. If a genuine correctness blocker
requires repair, record the deviation and parity checks, never change economics
to chase final results, and never score incomplete trajectories as completed.

Report native mean/sample SD/CVaR, paired cost uncertainty, aggregate and late
fill/service, all demanded-pair and slow-SKU failures, components, solver
reliability/latency, resource accounting and fresh-process/relocated reload.
Apply existing registered acceptance criteria; separate implementation completion
from scientific success. The fixed final streams have prior comparator exposure
and are not a newly blind holdout. No optimum or horizon-plateau claim follows.

Write full report to src/cuopt-lp/README.md, preserve capped report history, and
write the new final-metrics.json and handoff beneath
runs/cuopt-lp/20261016-retail2000-restart/ with exact frozen identity, protocol,
counts, source paths and native results. Read current Arena metric catalog;
only completed 64-episode candidate final metrics are eligible for handoff.
Do not submit the two-episode pilot or historical small-baseline metrics.

---

## Historical capped assignment (superseded where conflicting)


## Active capped assignment: provisional comparison (2026-10-17)

The user explicitly requested pausing this experiment and redispatching the same
developer with the shorter search plan and a maximum of **eight GPUs total**.
This section supersedes every older instruction to continue optimizing to a
plateau, expand to full development/horizon sweeps, use uncapped scheduler
concurrency, or proceed automatically to final confirmation. The original plan
is preserved in
[the pre-cap snapshot](../runs/cuopt-lp/20261016-retail2000-restart/20261017-cap-update/plan-before.md).

The immediate deliverable is a **provisional matched comparison of the leading
completed cuOpt pilot against the current repaired PPO and native `(s,S)`**.
Stop at that decision point. Full 32-episode development, expanded H=56 studies,
64-episode final confirmation and further economic tuning are deferred until the
user explicitly chooses to proceed. Do not claim optimization saturation or a
final qualified policy from this shortened phase.

### First action: reconcile existing cluster work and enforce the cap

Arena pause stops the developer; detached Slurm jobs may still be running. Before
any other execution, use the owning cluster workflow to inspect all jobs belonging
to this exact experiment and its launch manifests. The last saved snapshot had
16 corrected GPU evaluations active and one queued; it is not a live allocation
record. Verify ownership by job ID, run path and immutable manifest. Preserve an
allocation/status snapshot and log every cancellation or hold with its reason.
Never cancel or alter another experiment's jobs.

1. Prevent this experiment's pending GPU jobs and automatic successors from
   starting. Cancel unstarted candidate evaluations and their now-useless
   dependent analyses; stop experiment-owned launch loops if any exist.
2. Reduce the **sum of allocated GPU devices** for all surviving cuOpt-owned jobs
   to at most eight, including detached allocations from the paused worker.
   Suspension that retains GPU allocation does not satisfy the cap. Cancel
   excess jobs cleanly and retain their partial evidence as incomplete.
3. Prefer already-running corrected-source `v2-start`, `v2-eoq150` and the
   previously failing `v2-hardpair07` validation when still active. Use the
   remaining capacity for the most advanced useful existing corrected pilots.
   Select this retained set using progress, validity and stated diagnostic value;
   record it before inspecting uncompleted outcomes. H=56 is not a dependency of
   this quick comparison and may be stopped to favor earlier H=28 results.
4. Freeze the retained job IDs after reconciliation. **No new GPU job submissions,
   replacement candidates, campaign retries, additional parameter combinations,
   or extra development pairs.** Do not refill slots as jobs finish. Existing
   bounded solver recovery within an already-running evaluation may continue;
   it must retain the same immutable source/config and strict acceptance checks.
5. Save evidence that aggregate GPU allocation is at most eight and that queued
   successors cannot exceed it. Recheck after any job transition relevant to the
   cap. Cluster changes belong to the developer, through the supported scheduler
   interface; no registry or installed-package edits.

The eight-GPU cap is a maximum, not a target. The old 320-GPU-hour allowance and
128-GPU-hour final reserve do not authorize additional work in this phase.
Aim to publish the first useful comparison within 60 minutes of redispatch.
Allow at most 90 additional minutes of retained GPU work after reconciliation
(at most 12 incremental allocated GPU-hours), followed by at most 30 minutes of
CPU audit/report preparation. If no corrected candidate completes, report that
fact and the saved evidence at the limit; do not extend or rerun automatically.
Finish earlier when the provisional decision is adequately supported. Report
savings in GPU-hours and cancelled work honestly; do not hide prior costs.

### Compare only complete native evidence on identical streams

Use completed, technically valid corrected-source 425-day pilots: 60 warmup plus
365 measured days, with late-window diagnostics for the final 125 days. Native
solver validity, finite actions, primal residual checks and stream/counter audits
remain mandatory. Partial or failed trajectories cannot supply full-episode
metrics. The earlier old-source EOQ-1.5 diagnostic leader is historical supporting
evidence until its corrected-source replication completes; do not silently relabel
it as the new result.

Choose the lowest-native-cost completed corrected pilot for the provisional cost
comparison, while displaying service compromises and any better-service
alternative already available. List all completed, failed and cancelled retained
candidates. This is a resource-capped pilot choice, not a full-development optimum
or an independent confirmation. Do not wait for every straggler or add candidates
to chase a slightly lower mean.

The current PPO comparator is **the repaired coefficient-0.1/update-400 policy**,
for both model seeds 42 and 43. Its exact original-development first-pair native
evidence already exists at:

- `runs/baseline-ppo/20261016-service-repair/reload-c0p1/local-seed42/`
- `runs/baseline-ppo/20261016-service-repair/reload-c0p1/local-seed43/`

Each `handoff.json` identifies the native output and runtime. Both use ordered
labels 21640001–21640002, CPU, two environments, one rank, one Torch thread,
60+365 days and the ordinary deterministic PPO callback. Verify checkpoint hashes
against `runs/baseline-ppo/20261016-service-repair/selection.json`:
seed 42 `03bc2b9a590fe7c7582e9f62bf09deebcdcd7e1722d742282d0fee242965f0c4`;
seed 43 `305f7a396661b9b1740ad192b125c5645fe5c34bfbf22a7813197c9eb3f0a3d6`.

Pair the cuOpt pilot with **actual identical demand and lead-time tensors**,
execution identity, scenario/native revision, ordered group and windows from
these PPO results and the matching native SS reference. Matching labels alone is
insufficient. If a saved comparator is incompatible, a bounded CPU-only two-episode
PPO/SS evaluation is allowed; no PPO training or GPU allocation. Never compare a
two-episode cuOpt mean to PPO's 32- or 64-episode aggregate. A hard-pair validation
using other labels is a robustness diagnostic, not a substitute for this pair.

Report native cost and cost components; aggregate fill/service; all 8,000 pair
means and zero-fill counts; worst pair and demand-class differences; late-window
service; actual solver failures/recovery counts and runtime. Preserve evidence
of low-demand-class cost increases even if aggregate cost improves. With only one
two-environment rollout group, provide descriptive paired differences and label
uncertainty as unresolved; no reliable confidence interval or superiority claim
can be inferred from this sample. Any existing H=56 result is diagnostic only;
horizon adequacy remains unestablished until the deferred study.

### Report, stop, and await the user's decision

Update `src/cuopt-lp/README.md` with a clearly marked provisional checkpoint and
link a concise evidence-backed `capped-comparison.json`/report under
`runs/cuopt-lp/20261016-retail2000-restart/20261017-cap-update/`. Include the retained
job IDs, allocation proof, cancellations, immutable candidate hashes, native
pairing proof, timing/resource accounting and unresolved limitations.

Do not write target `final-metrics.json`, replace leaderboard metrics, or mark
the overall experiment scientifically complete from pilot data. The developer
should end this assignment after reporting the decision checkpoint and ensuring
no owned GPU work remains. Tell the Arena judge explicitly: the capped phase is
complete, the overall experiment awaits the user's decision, and no automatic
continuation or confirmation is authorized. Do not mark the experiment SUCCESS
using provisional or historical metrics. Preserve all previous artifacts.

## Preserved scenario and implementation requirements

The earlier full-campaign specification below is retained for context. Its
optimization and final-confirmation stages are deferred by the active assignment.

## Approved assignment and precedence

Rerun existing Arena experiment `experiment-ec822473-f044-42f7-9310-160d4cc10539`
on `retail_10n_2000sku_v1`. The user authorized the reset and subsequent execution
on 2026-10-16, with the updated PPO experiment-completion trigger and scheduler-managed resources below.
The active capped assignment above supersedes this earlier execution scope.
Arena owns the live lifecycle status.

Reuse `src/cuopt-lp/` and its verified continuous rolling-horizon policy, isolated
solver runtime, policy bundle boundary, native evaluator and comparison tools.
Prefer target-specific configuration and necessary generic scaling fixes. Preserve
existing behavior, baseline configuration and all previous evidence. No training
stage is needed. The previous 28-day review-window/EOQ policy is a starting
configuration, not a proven target-scenario optimum or a compatible exported
bundle: export a new bundle against the target graph.

- Source: `src/cuopt-lp/`.
- Updated full report: `src/cuopt-lp/README.md`, retaining the previous scenario's
  results with explicit scenario labels.
- New policy config: `configs/policies/retail2000_cuopt_lp.yaml`.
- New evidence: `runs/cuopt-lp/20261016-retail2000-restart/`, with unique attempt
  subdirectories and immutable inputs while jobs run.
- Historical plan: `plans/history/cuopt-lp-baseline-20261015.md`.
- Historical evidence: `runs/cuopt-lp/20261015-development/`, including the frozen
  policy, source archive, final native evaluation, metrics and handoff.

## PPO completion and resource requests

Wait until the current PPO experiment
`experiment-98aff5c9-d9e0-4026-be30-34bead676b36` is fully finished in Arena:
terminal SUCCESS or FAIL, not running, and no active linked developer job.
Completion of GPU training or checkpoint evaluation alone does not satisfy this
gate. GNN completion does not satisfy it either. The user corrected the earlier
interpretation and the premature cuOpt dispatch was paused. Keep cuOpt in DRAFT
until this gate is met, then dispatch once without additional approval.

The active assignment now limits the sum of all this experiment's allocated
GPUs to eight and prohibits new GPU attempts. Its capped provisional phase takes
precedence over the former scheduler-managed concurrency and full-campaign budget.

Use the developer-owned Slurm execution and cluster-connection skills. Measure
memory and throughput before large allocations and record a finite compute and
wall-time budget, including final-evaluation reserve. Keep operational paths and
scheduler details in local skills and run evidence, not portable Python/config.

## Scenario and hypothesis

The target has ten nodes, sixteen lanes, 2,000 SKUs and 24,000 eligible shipment
actions. Four suppliers replenish two DCs; two DCs can supply four stores.
There are 8,000 demanded retailer/SKU pairs and 12,000 replenishment node/SKU
pairs. Demand is stationary negative-binomial with heterogeneous rates.
Lead times are categorical with shared edge/day draws across SKUs. Primary
supplier-to-DC mean delay is 7.90 days and local DC-to-store mean delay is 2.15
(maximum supported delays on those legs are fourteen and four days). Alternate
supplier and delivery options have different cost/delay tradeoffs. Do not carry
forward the earlier baseline's normal-demand assumptions, seven lanes, 37 actions,
capacity calendar, or eleven-day edge support.

The checked-in target has zero lane minima, unbounded lane maxima, infinite
suppliers and no cross-SKU capacity pools or supplier production caps. Stock
competition among destinations for a given SKU remains. Verify these properties
through native scenario components before relying on separability. Preserve the
bundle's stochastic demand, lead times, initialization, constraints and full costs.

Hypothesis: the existing LP policy can scale to this scenario while coordinating
replenishment and alternate routes, producing a useful native cost/service
tradeoff against the target-specific untuned (s,S) reference. Beating (s,S) is the
desired outcome, not a requirement for completion. PPO/GNN are additional
comparators only when complete, frozen target-scenario artifacts support a
matched comparison. Do not compare target totals with old small-baseline totals.

## Policy and scale requirements

Keep daily causal replanning and continuous cuOpt LP solves. Native state and
policy-visible forecasts/costs determine requests; Inventory Lab alone owns
acceptance, transitions and KPIs. No future demand/lead-time leakage or custom
simulator. Maintain float32 requests in native action order, accepted-solver
status checks, finite/residual checks, and explicit recovery diagnostics.

Start from the existing 28-day selected configuration. Reassess its safety/review
settings using target development data; previous optimal settings do not establish
an optimum here. Validate horizon adequacy against at least 56 days, using shorter
7/14-day probes as diagnostics where useful. Extend the horizon or improve linear
terminal treatment if needed. The chosen horizon must stay constant near the
425-day administrative episode cutoff. Horizon choice must cover relevant
cumulative replenishment delays and pass measured cost/service stability checks.
The earlier 1% mean-cost and 0.5-percentage-point aggregate/late service comparison
between adjacent long horizons is a starting adequacy criterion; also inspect
SKU demand classes, routes and demanded pairs.

A naive 28-day model has 672,000 shipment variables before inventory, loss and
safety variables. Do not assume the prior small-network barrier timing or memory
scales. Measure rows, columns, nonzeros, build/transfer time, solver time, residuals,
GPU/host peak memory and end-to-end policy latency on the actual topology.

Use sparse structure reuse and the existing solver isolation first. A generic,
mathematically equivalent decomposition into independent SKU blocks or batches
is authorized if native constraints and all policy terms are proven separable;
shared edge/day randomness does not remove the need for native full-network
rollout and exact exogenous-stream matching. Validate reconstructed action order,
planning objective/residuals and native rollout behavior against joint solves on
tractable fixtures/subsets. Do not silently remove coupling or substitute an
approximate solver/heuristic for cuOpt. Preserve generic joint behavior for
scenarios that do have shared capacities. Document every necessary source change
and its scaling or correctness justification.

## Deferred full-campaign workflow (requires a new user decision)

1. Inspect the maintained implementation, prior report/handoff and current APIs.
   Archive the previous report in new run evidence before updating it. Preserve
   unrelated user/worker modifications and coordinate shared-file changes.
2. Export a target-specific bundle, run focused correctness checks and eight-day
   target CPU/formulation checks, then actual cuOpt GPU numerical and native
   rollout smoke. Prove fresh-process reload and fail clearly on a wrong graph.
   Necessary generic fixes must receive proportionate baseline and 18-node
   regression checks; no full optimization campaigns on other scenarios.
3. Run target-shape GPU launch probes, progressing to a sustained two-episode
   425-day evaluation (60 warmup + 365 measured). Estimate the full development
   and final resource budget before scale-up. Preserve failures and numerical
   recovery statistics; CPU-only checks are not cuOpt proof of life.
4. Complete matched target development evaluation. Reassess horizon and current
   review/safety parameters; diagnose costs, service, route use and runtime.
   Continue evidence-driven corrections and LP-compatible optimization until
   promising alternatives have been tested or ruled out and a practical plateau
   is supported. Do not stop at the first valid run, first failure, or first win;
   do not retry unchanged failing attempts indefinitely. Maintain the best bundle
   and all attempt outcomes. Use independent concurrent attempts only within the
   scheduler allocations and declared resource budget.
5. Freeze the best technically valid policy based on development data, export and
   reload it, and run the complete predeclared final target protocol. Final
   evaluation is still required if the candidate does not beat (s,S). Preserve
   service targets as selection guidance and report any compromise explicitly.
6. Finish the native evidence audit, matched comparisons, full report, canonical
   final metrics and completion handoff. Explain improvements or underperformance,
   practical stopping rationale, solver/runtime limits and any unresolved blocker.
   A resource-limited outcome must not be described as exhausted optimization.

LP-compatible changes to horizon, linear terminal treatment, forecast-based
buffers/cost surrogates, solver configuration and model efficiency are authorized
within this loop. Preserve continuous LP structure, native simulator truth and
validity checks. Keep causal inputs, document changes and test their effects.
No renewed permission is needed for routine in-scope attempts. Changing policy
family or switching to MILP remains a separate scope change.

## Matched target protocols and reference handoff

Use the current target campaign reference produced by experiment
`experiment-de15a62a-43de-4e8a-be6a-b81c8e7fa773`, with authoritative completion
handoff at `runs/baseline-s-s/20261016-retail2000-restart/handoff.json`.
Read `plans/retail2000-example-rerun.md` for its protocol ownership and conventions.
The target PPO handoff, when complete, is
`runs/baseline-ppo/20261016-retail2000-restart/handoff.json`.

Inspect the completed reference's actual scenario, development/final protocols,
seed labels, counts, grouping, hashes and native artifacts before comparison.
If that prerequisite is incomplete or invalid, wait for the owning stage rather
than duplicate its work or reuse old small-baseline reference results. PPO experiment completion is the start gate; a valid reference remains a separate
evaluation prerequisite. Wait for PPO to finish before beginning cuOpt work;
use PPO as a comparator only if its matched artifacts are valid and complete.

Smoke uses eight simulated days. Every full evaluation uses 425 days: 60 warmup
and 365 measurement, with no physical reset at the boundary. Planning horizon is
separate. Adopt the campaign's predeclared disjoint development and confirmation
protocols and CPU/two-environment/world-size-one stream contract. Verify actual
demand and lead-time tensors, not just seeds. Proven episode-pair-preserving
sharding may be reused, within scheduler allocations and with separate native aggregation/audit. A necessary runtime change requires fresh matched
controls and explicit justification, not a comparison with incompatible streams.

Do not inherit the baseline's 1,000 final episodes or labels 80001–81000 by default.
The checked-in `configs/evaluation/retail_10n_2000sku.yaml` offers sixteen episodes
but is not automatically a fresh final reserve; old GNN confirmation labels
180001–180016 are exposed. Use the target campaign's agreed counts and seeds,
estimate their cost, and record the finite final budget before selecting policies.
If confirmation results have already been seen, describe the comparison set
honestly and do not claim a new blind holdout. Never optimize on candidate final
results, reduce an agreed final sample silently, or present smoke as final.

## Deferred final reporting and Arena completion

Preserve all previous scenario artifacts and results. In the report distinguish
small-baseline historical performance from the new target results. Report native
mean cost, sample SD, CVaR95, fill/service, cost components, demanded-pair and
last-125-day diagnostics, uncertainty and accepted/requested-flow differences.
With 8,000 demanded pairs, retain complete machine-readable evidence and summarize
by store and demand class rather than printing an unreadable table. Report GPU
memory/hours and policy latency separately from native operating cost.

Write `final-metrics.json` and `handoff.json` in the new campaign directory.
The handoff must identify `retail_10n_2000sku_v1`, source/config/bundle hashes,
solver/runtime versions, exact final protocol/count/horizon/grouping, native
artifact paths, correctness/reload/stream evidence, resource use and stopping
rationale. Specify the exact final metrics file for the Arena judge. Never submit
old baseline metrics, development metrics, or eight-day reload/smoke metrics.

Current Arena metric keys are `mean_total_cost`, `mean_fill_rate_percentage`,
`mean_service_level_percentage`, `total_cost_std`, and `cvar_95_total_cost`.
Re-read the live catalog before submission; use finite native final results,
percentages in [0,100], and nonnegative cost statistics. Economic improvement is
not a requirement for successful engineering completion. Resetting the Arena
record clears the old leaderboard values; it does not erase historical evidence.

Apply inventory-policy-development, python-development, and the installed NVIDIA
cuOpt installation/formulation/API skills. Use the Slurm and companion connection
skills for developer execution, with the active eight-GPU cap and limited continuation scope above.
