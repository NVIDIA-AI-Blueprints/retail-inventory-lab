# Stochastic inventory LP with cuOpt interior point

## Authorization and lineage

**Single-workflow resumption, 2026-10-24:** after stopping both interrupted
developer threads, the user authorized continuing one recovery workflow. All
owned scheduler work must be reconciled first. No deadline or resource reset.
Developer job: `subagent-run-e2419f09-b9ff-4b43-8e18-b23d260380a8`.

**Historical recovery authorization (tolerance superseded below), 2026-10-24:** the user explicitly instructed “resolve
 the blocker and continue.” This authorizes substantive corrective investigation
of the pinned Barrier factorization/postsolve/status behavior and independent
certificate implementation, supported numerical controls, and mathematically
exact scaling/decomposition with correct mapping to the original LP. Preserve
all six solver tolerances at 1e-4, every constraint and uncertainty path, native
feasibility/activation audits, the frozen parent and the scientific design.
Requalify all six cases, then run smoke and the full 425-day native pair before
the complete measured forecast and automatic 32-development/64-final progression
when gates pass. The prior provisional forecast is not a full-rollout measurement
or proof of impossibility. No fresh resource window is authorized: the deadline
remains **2026-10-26 10:09:45 UTC**, with at most **16 concurrent GPUs** and prior
continuation usage included. Earlier gate-failure closeout is superseded for
this recovery; historical evidence remains unchanged.


**Latest recovery and tolerance authorization, 2026-10-24:** the user requests
"resolve the blocker and continue" and then "do not prescribe the tolerance
value I provided if it was causing issues". The developer may select and validate
appropriate solver tolerances; `1e-4` is no longer mandatory. This supersedes all
fixed child tolerance requirements below and in earlier dispatch prompts. Keep
Barrier as the selected method. Diagnose the numerical failure and qualify
supported settings using independent original-array checks and native-action
effects. Record the rationale, requested/effective settings, and justified
acceptance criteria before policy evaluation; do not choose settings from final
outcomes or simply accept a failed certificate. Preserve historical evidence at
its original accuracy settings. The frozen parent, scientific controls, sample
counts, existing deadline and 16-GPU ceiling remain unchanged. Continue through
full evaluation automatically when correctness and resource gates pass.

**Historical solver instruction (tolerance superseded above):** use cuOpt **interior point (Barrier)** with
**1e-4 solver tolerance**, execute the experiment, and dispatch the developer.
Interpret the requested scalar tolerance as absolute and relative primal, dual
and optimality-gap tolerances of 1e-4, verified against the pinned public API.
This explicitly supersedes benchmark-based method selection and the previous
1e-9 primal / 1e-7 dual-gap solver settings for the child. It does not alter the
frozen parent comparator. The previously authorized **40-hour total continuation
window**, original start and **16-GPU** ceiling remain in force. Implement and
validate this registered tolerance change before evaluating; preserve historical
results at their original settings. Continue automatically through full evaluation
when correctness and resource gates pass; no further selection approval is needed.

**User continuation authorization, 2026-10-24:** remove the benchmark's
per-attempt solver time limit and continue the experiment. The user authorizes
more compute, up to **16 concurrently allocated GPUs**, and requests the full
evaluation within **40 hours wall clock**. The continuation window starts at
**2026-10-24 18:09:45 UTC** and ends at **2026-10-26 10:09:45 UTC**, including
benchmarking, queue/startup delays, development, final controls, reload and report.
The user subsequently extended the continuation from 24 to 40 hours. This
extension preserves the original start time and supersedes the previous
2026-10-25 18:09:45 UTC deadline and 384-GPU-hour envelope in earlier dispatch
instructions. Re-read this plan and apply the new deadline to remaining-work
forecasts and execution settings; preserve earlier evidence as historical.
This supersedes the original 120-second benchmark solver limit, 180-second
benchmark watchdog, two-timeout elimination rule, 2-hour/8-GPU-hour benchmark
caps, and old 256-GPU-hour/2,048-CPU-core-hour/72-hour campaign ceilings and fixed
partitions. No replacement arbitrary per-solve benchmark timeout is authorized.
The campaign deadline remains binding. See sections 5, 6 and 9 for execution.
Proceed without another approval when correctness and deadline feasibility pass.
Preserve the original failed benchmark as historical evidence and run the
continuation in a fresh evidence directory.

The user requested a child of the completed cuOpt experiment on 2026-10-24, then
instructed that a short benchmark of cuOpt LP methods, including PDLP, interior
point and concurrent, precede execution of the full experiment. That instruction
supersedes the initial PDLP-only request. Proceed from benchmarking into the full
experiment when correctness and resource gates pass; no additional permission
checkpoint is required for that planned progression. Arena owns lifecycle state.

- Experiment: `experiment-682df09c-ac8f-475a-8514-81a0dc12437a`.
- Parent: `experiment-ec822473-f044-42f7-9310-160d4cc10539` (`SUCCESS`).
- Scenario: `retail_10n_2000sku_v1`.
- Source/report: `src/cuopt-stochastic-lp/` and its `README.md`.
- Configuration: `configs/policies/retail2000_cuopt_stochastic_lp.yaml` (to create).
- Evidence: `runs/cuopt-stochastic-lp/<run-id>/`.

Implementation and an initial time-capped benchmark now exist. All eight initial
solver attempts timed out; that establishes failure under the old cap, not solver
inability without that cap. Preserve these artifacts, parent artifacts and
unrelated workspace changes. Use the latest user-authorized continuation
resources below; avoid unnecessary allocation and repeated invalid attempts.

## 1. Hypothesis and controlled change

Replace the parent's mean-demand/rounded-mean-delay planning with a sampled,
risk-neutral stochastic LP. Solve with **cuOpt interior point (Barrier) using
diagnostically selected and qualified numerical tolerances**, execute today's shipment vector, observe the next native state,
and replan daily. There is no predictor training or policy-training stage.

Hypothesis: explicit demand and lead-time uncertainty can reduce native operating
cost by at least 1% against the frozen parent without losing more than 0.1
percentage point of aggregate or late-window fill/service. Investigate whether
it reduces the parent's low-demand cost overhead and dependence on fixed safety
buffers. Failure to improve is a legitimate scientific outcome.

Retain network routing, all eligible routes, daily feedback, the parent's
mean-based review-price approximation, native simulation and strict solution
checks. Separate changes to uncertainty, safety protection and solver method.

Compare two bounded information structures:

- **O: shared-plan stochastic lookahead.** All shipment decisions across the
  planning horizon are shared across sampled paths. Inventory and lost sales
  vary by path. This is nonanticipative open-loop planning with daily feedback,
  but does not model future adaptive replenishment and may be conservative.
- **R: two-stage stochastic lookahead.** Today's shipments are shared; later
  shipments can vary by sampled path. This grants future recourse knowledge of
  the entire sampled path. It is an optimistic information relaxation of the
  actual daily-information problem, not a fully nonanticipative multistage model.

Both deployed policies are causal: only today's shared action is executed and
neither sees actual future simulator draws. Distinguish deployed causality from
foresight inside R's planning approximation. O is the reference stochastic design;
R is a bounded challenger. Label the selected structure explicitly.

Full daily scenario trees, affine decision rules, SDDP, learned terminal values,
CVaR objectives, robust ambiguity sets and MILP activation variables are outside
this experiment. Do not silently change families to rescue a failure.

## 2. Parent review: what worked and what did not

Read the [parent report](../src/cuopt-lp/README.md),
[formulation](../src/cuopt-lp/formulation.py), and
[target configuration](../configs/policies/retail2000_cuopt_lp.yaml).
The completed target report is authoritative for results; historical pause/cap
instructions in `plans/cuopt-lp.md` are not this child's execution instructions.

### Completed 2,000-SKU target

The frozen corrected `v2-eoq150` policy completed 32 development and 64 final
episodes, each 60 warmup + 365 measured days. Final mean cost was 16,071,950.98
versus 21,108,312.62 for native `(s,S)` (-23.86%). Fill/service were
99.7397%/99.6744%. These historical totals are context, not this child's controls.

| Finding | Consequence for this experiment |
| --- | --- |
| Joint network planning, daily feedback and the selected buffers/review prices produced substantial savings. | Preserve this structure instead of starting from an unrelated single-store policy. |
| Lowest-demand quartile cost was 26.56% above `(s,S)`, with better service. | Report low-demand cost and service together; improved efficiency is a hypothesis, not an established opportunity of known size. |
| Fixed-order cost was 1,592,498.36 versus 744,916.91 for `(s,S)`; lost-sales cost fell to 396,365.44. | Stochastic sampling does not make activation charges linear. Keep batching economics fixed and audit positive order lines. |
| H28 adequacy remains unresolved on this target. | Study H28/H56 for child and parent; do not inherit a small-network horizon result. |
| Median/p95 final PDLP solve times were 5.19/13.37 seconds; median two-environment policy call was 12.17 seconds. | Profile the enlarged stochastic model; scenario expansion is not assumed inexpensive. |
| Final accepted decisions numbered 27,200, with 20 recovered solves including 17 worker restarts. | Retain isolated solver processes and bounded same-model recovery. Native worker faults remain unresolved. |
| Tiny negative native float32 inventory/pipeline values caused exact-LP infeasibility. | Preserve planning-copy-only roundoff correction and full residual checks. |
| No cross-SKU capacity pools, finite supplier caps, finite lane maxima or positive lane minima existed on this target. | Recheck these properties before exact SKU blocking; never remove same-SKU competition among destinations. |
| Historical final labels had prior comparator exposure. | Use newly registered groups and actual exogenous-stream matching for the child. |

### Earlier small-baseline evidence, kept separate

On the **small baseline scenario**, the initial mean-only H28 LP cost
3,037,177.92 with 72.8259% fill, versus 1,581,429.36 and 91.8939% for `(s,S)`.
Shortages and frequent accepted order lines were material failures. Subsequent
safety buffers and review-price/EOQ refinements improved that policy family.
Additional upstream buffers duplicated protection and regressed; excessive
review periods and larger buffers had costs. These motivate controlled ablations,
but their numerical effects and small-baseline H28/H56 plateau do not transfer
to the target. Its old normal-demand projection diagnostic is also not evidence
about this target's negative-binomial demand.

### Frozen parent

Use `runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/frozen/`.
Verify the following rather than trusting mutable working source:

| File | SHA-256 |
| --- | --- |
| `policy.json` | `f1d92def59500d4ef18f2fb0a4c70629679fae37d15fd004ec3d845218dc824b` |
| `source.tar` | `3711ad0cdb9b5ce5b955a554094a01b1a578cb38e9c7cf0e47b00bcc3d9e407b` |
| `policy.yaml` | `5cc2e0ac2b382dcb019f2dd5965d36f37210ec9c01908cfe40b380b4a3398d47` |

Settings: H28; retailer z=2.25, upstream z=0, safety penalty 5; review cap 14,
strength 2, EOQ scale 1.5, throughput floor 1.0, lead-aligned phases and
review-window safety variance. The exact parent comparator retains its frozen
PDLP setup while the child uses the user-selected interior-point method. Do not use the
small-baseline EOQ scale 1.25 or barrier settings by accident.

## 3. State and uncertainty contract

State comprises native current inventory, the full observed pipeline, time,
graph/constraints and policy-visible current forecasts/costs. Decisions are
eligible edge/SKU shipments. Exogenous information is demand and new shipment
delays. Inventory Lab owns actual transitions, feasibility, costs and metrics.

The target has 10 nodes, 16 lanes, 2,000 SKUs and 24,000 eligible actions.
Demand is stationary **negative binomial** with heterogeneous retailer/SKU
moments. Lead times are **categorical with one edge/day draw shared across
SKUs**. The primary supplier leg mean is about 7.90 days with maximum 14;
the primary store leg mean is about 2.15 with maximum 4. Resolve every route's
support using native configuration; do not substitute normal demand or
independent per-SKU delays.

`PolicyInputs` exposes moments, not full lead-time PMFs. This experiment makes
an explicit **known-distribution planning assumption**: distribution family,
PMFs/support and correlation scope are public scenario parameters. Freeze these
through public configuration readers. This is richer distribution information
than the parent uses; do not claim a moment-only or fitted forecasting result.
A categorical PMF cannot be identified from mean and variance alone.

Use separate public native `DemandSampler` and `LeadTimeModule` instances with
explicit independent planning generators. Validate their contract against the
current forecast moments. Reject unsupported external-forecast mismatches;
do not silently keep sampling stale distributions. Never access live private
samplers, native future draw arrays, evaluation RNG state or private provenance
fields. Never duplicate native sampling laws or patch the installed simulator.

Generate N independent complete H-day joint paths, initially equally weighted.
Maintain native dependence granularity: one edge/day delay is shared across all
SKUs and solver blocks. Existing pipeline arrivals are known and never resampled.
New shipment delays are not known when today's action is chosen.

Derive planning keys from a recorded master seed, stable episode counter and
decision day using an explicit stable hash. Keep planning RNGs independent of
native evaluation RNGs. The policy may not read evaluation seed labels or future
draws. Use common nested scenario prefixes across N and policy variants.
Equal state and planning key must reproduce the same bank. Never resample until
an attractive action appears. Record full state/RNG identity needed for reload.

## 4. Continuous stochastic formulation

Indices: scenario s=1..N, day t=0..H-1, node n, retailer r, edge e, SKU k.
Parameters: sampled d[s,t,r,k], sampled integer L[s,t,e], observed initial
on-hand stock, known existing arrivals a_old[t,n,k], current costs and constraints.

Variables: nonnegative continuous shipment q[s,t,e,k], closing stock I[s,t,n,k],
lost demand u[s,t,r,k], and optional safety shortfall v[s,t,n,k]. Suppliers retain
the native infinite-stock contract. There are no binary variables or nonlinear
products of decisions.

### Arrivals and conservation

For non-supplier nodes:

```text
A[s,t,n,k] = a_old[t,n,k]
           + sum_{e:dst(e)=n} sum_{tau<t}
               1{tau + L[s,tau,e] = t} q[s,tau,e,k]

I[s,t,n,k] = I[s,t-1,n,k] + A[s,t,n,k]
             - sum_{e:src(e)=n} q[s,t,e,k]
             - d[s,t,n,k] + u[s,t,n,k]
```

At t=0 use observed on-hand stock; set d=u=0 outside retailers. Pipeline bucket
zero arrives on planning day zero and a new lead-one shipment arrives on day one.
Sampled delays are fixed coefficients during the solve, hence arrivals are linear.
Enforce `0 <= u <= d`, nonnegative stock, and pre-demand outbound availability
`sum_out q <= prior_stock + arrivals`. Preserve lane bounds, finite supplier
limits and weighted shared/calendar capacity constraints wherever defined.
No invented emergency supply or negative-stock slack.

Free LP lost-sales variables relax native greedy fulfillment. Check whether a
solution holds inventory while voluntarily losing demand, particularly with
buffers. Prove dominance conditions where possible and otherwise quantify the
mismatch. Do not claim the planning model exactly reproduces native sales;
native rollouts always use the simulator's own fulfillment.

### Information structure

Every variant has the common first action:

```text
q[s,0,e,k] = x[e,k]             for all s
```

Prefer shared x columns. Do not solve each path separately and average actions.
For O also enforce `q[s,t,e,k] = z[t,e,k]` for every t>=1 and all s. Consequence
variables differ by path, but planned shipments do not anticipate any future
information. Feasibility on all sampled paths may be conservative and is not
an unsampled-path guarantee.

For R allow separate q[s,t] for t>=1. This assumes the rest of the path is
revealed at the second stage: an optimistic recourse approximation. Root-only
nonanticipativity on independently sampled paths is not full daily multistage
nonanticipativity. Future multistage work would need shared actions at every
identical observable history, not just at today's root.

### Objective

```text
min sum_s p[s] sum_t (
    sum_{e,k} (variable_order[e,k] + shipping[e,k]
               + review_price[t,e,k]) * q[s,t,e,k]
    + sum_{n,k} holding[n,k] * I[s,t,n,k]
    + sum_{r,k} lost_sales_penalty[r,k] * u[s,t,r,k]
    + rho * sum_{n,k} v[s,t,n,k]
)
```

Weights sum to one; count root costs once, not N times. Current forecast costs
stay fixed over H as in the parent. No initial terminal salvage credit; keep H
constant near the evaluation cutoff. All variables and objectives remain linear.

Freeze mean-based EOQ review periods, lead-aligned phases and off-cycle prices
at the parent's settings for all primary arms. Do not use sampled future demand
to set scenario-specific review calendars. Native fixed charges remain exactly
scored, but the LP still only approximates them via linear prices. Stochastic
optimization does not remove this fixed-charge approximation.

Buffered variants add `I[s,t,n,k] + v[s,t,n,k] >= B[n,k]` with unchanged parent
B and rho=5; upstream B=0. Unbuffered variants remove these rows and v. Buffers
may double-count protection, so buffer removal is a mandatory ablation. Optimize
expected cost, not CVaR; measure native tail cost separately.

## 5. Interior-point qualification, followed by automatic progression

The user selects **cuOpt Barrier/interior point**. Do not rerun an algorithm
competition or choose PDLP/concurrent based on historical speed rankings. Keep
previous benchmark records and their failures unchanged. Other methods may be
used for bounded independent diagnostic comparisons, never as an unannounced
replacement for the selected child solver.

Use the pinned cuOpt 26.10.0 runtime where compatible and verify the public
Barrier method enum. Explicitly set and record all six solver settings:
absolute/relative primal tolerance, absolute/relative dual tolerance, and
absolute/relative gap tolerance, selected from numerical evidence under the latest
authorization. Freeze and justify the effective values and independent acceptance
criteria before evaluation. Make these ordinary portable
configuration fields and ensure the worker uses them; eliminate hard-coded old
solver tolerances. Do not modify the frozen parent's settings or installed packages.

Qualify the new settings on the same six immutable representative target matrices
covering O/R, startup/normal/pipeline, H28/H56 and N8/N16. Reuse matrix provenance,
not old solved outputs as evidence at the new tolerance. Record actual solver
method, complete model/build/transfer/solve/validation time, memory, residuals,
objective and root-action/activation differences. Keep one startup/warmup and
two measured repeats per retained case where feasible; preserve exclusions and
censored attempts without treating them as completed performance measurements.

Keep benchmark solver time unlimited using the pinned API's supported setting,
with no arbitrary per-attempt alarm/socket limit. Retain process-failure and
memory handling, cancellation, and the absolute campaign deadline. Use up to
16 GPUs for independent useful work, count every allocation, and preserve enough
remaining wall time for complete native evaluation and reporting.

The previous barrier objective discrepancy must be evaluated under the
prospectively documented independent numerical contract, not hidden by a solver-reported Optimal/zero-gap value.
Independently recompute the original-array primal/dual objectives, residuals and
gap with verified runtime norm/scaling conventions and justified tolerances.
Retain the separate per-row original-unit primal feasibility and post-cleanup
checks in section 6. Compare existing feasible same-matrix reference objectives
as a diagnostic; historical 1e-7 gap rejection alone does not reject a result
that meets the prospectively documented acceptance contract. A remaining inconsistency beyond that contract
requires a correction and revalidation or an honest blocker, not acceptance of
an unverified result. This is a prospectively user-authorized accuracy change;
the latest authorization permits evidence-based tolerance selection, not
post-hoc acceptance of failed certificates.

Document the selection as user-directed in `solver-selection.json`, with explicit
requested/effective tolerances and qualification evidence. Freeze Barrier settings
before economic selection and confirmation. At most one validated same-model
Barrier recovery/restart is allowed; an alternate solver must not silently supply
a child action. No external solver or hand-written heuristic supplies actions.

After qualification, proceed immediately to target smoke, full two-environment
425-day proof of life, the full remaining-work forecast with 25% overhead,
development/diagnostics, 64-episode final comparisons, relocated reload and report.
Do not stop simply because profiling is complete. Revalidate Barrier if H/N or
numerical formulation changes materially. If correctness or the complete-design
deadline forecast cannot pass, preserve evidence and report a concrete blocker.

## 6. Numerical correctness and scalability

Require `Optimal`, finite solutions and independent original-unit feasibility
`violation <= 1e-4 + 1e-6 * abs(bound)` for every finite row and variable bound.
Check root equality, normalized probabilities, and independent objective/gap
diagnostics using the documented numerical contract in section 5.
The per-row original-unit feasibility test above remains a separate action
acceptance requirement; it is not the old 1e-9 solver convergence tolerance.
Time-limited or merely feasible results cannot supply actions. Do not weaken
acceptance post hoc to finish evaluation. Benchmark attempts have no fixed
per-solve time limit. For deployed evaluation, derive and freeze any solver and
external watchdog limits from valid uncapped benchmark/full-rollout measurements
and the remaining deadline, with one same-model recovery. The previous arbitrary
120/180-second defaults must not automatically disqualify a method. Record and
justify evaluation limits before confirmation; never loosen accuracy checks or
accept a time-limited solution to satisfy the deadline.

Preserve the parent's handling of tiny native negative inventory/pipeline values
in planning copies only, with logged magnitudes and rejection below tolerance.
Preserve bounded numerical-zero cleanup, full post-cleanup residual recheck and
objective-perturbation audit. No economic order-size cutoff disguised as cleanup.
Audit tiny accepted shipments because they incur native fixed costs.

Start scenario solves cold. Resampled scenarios invalidate naive row/column
mapping from a previous day. Enable initialization only after identity mapping,
correctness evidence and measured benefit. Distinguish primal/dual initialization
from internal PDLP warm-start state and version-specific presolve restrictions.
Do not carry warm starts between environments, incompatible matrices or episodes.

Parent H28 had 1,568,000 columns and 2,584,000 nonzeros. Scenario expansion is
approximately O(NH), potentially tens of millions of variables at N16; these are
estimates, not child measurements. Record actual dimensions and full latency.

Optional exact SKU blocking requires rechecking all graph, objective and row
couplings. Preserve same-SKU route competition and shared actions across scenarios.
Generate common edge/day draws once for all blocks. Verify objective, residuals,
action ordering and native line-count/cost behavior against joint fixtures;
LP degeneracy can change native costs even with equal objectives. Never split
native simulation by SKU. Use one solver process per allocated GPU initially;
keep operational paths/scheduler details in local skills and generated evidence.

## 7. Bounded economic variants and diagnostics

| Arm | Uncertainty | Future shipment plan | Retail safety z | Role |
| --- | --- | --- | --- | --- |
| P | Parent means/rounded lead times | Deterministic | 2.25 | Exact frozen primary comparator |
| E0 | Same deterministic approximation | Deterministic | 0 | Buffer-removal control |
| O0 | Joint sampled paths | Shared across paths | 0 | Reference stochastic candidate |
| O+ | Joint sampled paths | Shared across paths | 2.25 | Buffered stochastic candidate |
| R0 | Joint sampled paths | Scenario-specific after today | 0 | Two-stage challenger |
| R+ | Joint sampled paths | Scenario-specific after today | 2.25 | Buffered two-stage challenger |

No EOQ/review-price, safety-z, risk-weight, architecture or favorable-seed search.
The child method is user-fixed to Barrier with qualified numerical settings. Run a deterministic-parent
bridge through the child implementation/method on common observations and a
small native development group to expose solver/degeneracy effects. Preserve P
as the exact frozen primary control. If the bridge changes native costs or service
materially (>0.1% cost or >0.05 pp service), retain it as a matched development
control and do not attribute the difference entirely to stochastic modeling.

N in {4,8,16,32}; N4 is launch-only. Begin N8. Compare N8/N16 on common saved
states and at least two complete native development groups. Use N16 if it fits
and N8/N16 native cost differs >0.5% or aggregate/late service >0.1 pp; otherwise
retain N8. N32 is allowed only for remaining N16 instability and a passing
resource forecast. Report unresolved scenario adequacy if stabilization is not
established at the bounded maximum. Do not claim finite-sample optimality.

Four fixed planning master seeds 7393001..7393004 support common-state Monte
Carlo sensitivity. Main policy uses 7393001, with 7393002 for a small development
replication; never choose the most favorable seed. Report action, objective,
service/cost and runtime sensitivity separately from simulator uncertainty.

Run E0 and all four stochastic variants on the same first 4 development episodes
(two complete native pairs). Promote at most two stochastic candidates using
lowest native cost subject to preliminary 0.1 pp aggregate/late service margins
against P. If none passes, retain lowest-cost and best-service valid candidates
as diagnostic failures. Break ties by runtime, then O0/O+/R0/R+. Complete 32
matched development episodes for each finalist and P. Reuse early groups only
with identical bundle/runtime/protocol proof.

Select lowest-cost service-eligible stochastic finalist. If none qualifies, select
the smallest maximum service deficit, then cost, and label the failed hypothesis
before confirmation. Never submit P's metrics under the child's experiment ID.

Required bounded diagnostics:

- Demand-only versus lead-only sampling on common saved states; no new tuning arm.
- On identical finite small models check `wait-and-see <= R <= O` in objective,
  with the same costs/constraints/buffer setting. The wait-and-see root may vary
  by scenario and is a diagnostic only. These are surrogate information bounds,
  not native rollout performance bounds.
- Fix the deterministic root and evaluate recourse on common and fresh scenario
  banks for an in-model stochastic-value diagnostic. Do not confuse sampled
  objective gains with out-of-sample native savings.
- Compare H28/H56 for P and the selected child on 8 complete development episodes.
  A provisional plateau requires <1% absolute cost change and <0.1 pp aggregate/
  late service change, plus subgroup inspection. If H56 improves materially,
  use it only if the forecast fits and the registered development sample is
  completed at H56. Otherwise report unresolved horizon adequacy rather than
  asserting a plateau. No automatic H112 or terminal-value search.

## 8. Validation and native evaluation

Apply inventory-policy-development, python-development and cuOpt formulation/API
skills; use run-slurm-cluster with my-slurm-cluster-connection for developer-owned
cluster execution. Use the locked `uv` environment and public native readers.
Do not modify installed Inventory Lab or parent code/artifacts.

Required checks before serious rollout:

1. Analytic tiny inventory/newsvendor fixture, common root under conflicting
   scenarios, probability/cost weighting and first-action extraction.
2. Zero-uncertainty collapse with integer fixed delays and identical economics;
   duplicated-scenario/permutation invariance. One random scenario is not the
   mean-demand parent.
3. Arrival timing, shared edge/day delays, native sampling moments/PMFs, pre-demand
   stock feasibility, shared capacities, and the lost-sales relaxation audit.
4. Unchanged native RNG state/streams after planning draws; stable planning keys
   under worker sharding and SKU blocking; no future-data leakage.
5. Solver rejection, cleanup, timeout/recovery, method identification and reload.
6. Eight-day target smoke, real cuOpt execution, then a complete two-environment
   425-day proof-of-life rollout and full remaining-budget forecast.
7. Fresh-process relocated bundle reload with planning-bank hashes, action and
   native trajectory evidence. Save all sampler/solver/configuration versions,
   information structure, seeds, H/N, scenario identity and immutable dependencies.

Tiny independent CPU solves may be mathematical test oracles; deployed actions
come from cuOpt. Native simulation remains the only evaluator.

Retain CPU simulation, two ordered environments per process, world size one and
one Torch thread where compatible with frozen controls. Full episodes are
**425 days = 60 warmup + 365 measured**, with no physical reset at day 60.
Late-window service covers days 300..424. Keep planning H independent of the
administrative cutoff. No training horizon exists.

Provisional episode-label reservations (audit before use):

- Smoke: 42630001..42630002, eight days only.
- Development: 42640001..42640032, sixteen native pairs.
- Planning-seed replication: 42660001..42660008, four diagnostic pairs.
- Confirmation: 42680001..42680064, thirty-two native pairs.

These labels have **not been checked for previous use or native-stream collisions**.
Before rollout, inspect existing manifests and actual native seed mapping,
register exact ordered groups, and resolve collisions without reading outcomes.
Use official evaluator RNG behavior. Match actual demand and lead-time tensors/
hashes across policies, not just integer seed labels. Keep planning RNG separate.

Freeze one stochastic bundle, H/N, method/settings and recovery policy before
confirmation. Run it, P and native `(s,S)` on the same new 64 final episodes.
No reselection/retuning after seeing final results. Aggregate original native
outputs; never average shard SDs/CVaRs. No new PPO/GNN training or unmatched
historical comparison is part of this experiment.

Primary acceptance versus P:

- >=1% lower native mean cost and a paired two-sided 95% group-bootstrap cost
  difference interval entirely below zero.
- One-sided 95% lower bounds on aggregate/late fill and service differences
  above -0.1 percentage point. Report all four gates and joint pass/fail without
  claiming simultaneous confidence coverage.
- No newly persistent zero-fill demanded pair. Each predeclared retailer/demand-
  quartile mean fill/service decline <=0.5 pp is a descriptive subgroup guardrail.

Use 10,000 paired bootstrap resamples of entire two-environment groups, seed
42690001. Final 64-episode tail estimates have limited precision. Report all
8,000 demanded-pair means, zero-fill counts, aggregate/late/subgroup metrics,
native cost components, requested/accepted quantities, positive order lines,
solver/resource costs and every local regression. Define quartiles from forecasts
before outcomes. Low-demand quartile cost is a secondary outcome, not a substitute
for primary gates. Technical completion is distinct from economic improvement.

## 9. Finite resources and stopping

The user authorizes **up to 16 concurrently allocated GPUs in total** across
all phases, including controls, benchmark, recovery and reload. Complete the
full evaluation and closeout by **2026-10-26 10:09:45 UTC**, 40 hours from the
continuation start. This is a deadline target, not a guarantee of feasibility.
All queue/startup time counts. Scheduler allocations must respect the remaining
campaign time and jobs must not continue beyond the deadline.

The 16-GPU/40-hour envelope permits at most **640 additional allocated GPU-hours**
if every GPU is allocated throughout; this is an implied maximum, not a spending
target. Record the previous 0.298333 GPU-hours separately and include it in
lifetime accounting. Old fixed phase budgets and the 256-GPU-hour,
2,048-CPU-core-hour and 72-hour limits are superseded. Allocate CPU resources
proportionately to measured needs and record CPU-core-hours; do not treat the
removed CPU-hour ceiling as authorization for unrelated work.

Use fewer devices when appropriate for throughput. Multi-GPU acceleration of an
individual LP is not assumed; distribute independent benchmark cases or whole
native episode groups. Preserve native group ordering, planning RNG identity,
matched exogenous streams and complete resource accounting.

Make an early provisional forecast from accepted target solves, then a grounded
forecast from a full 425-day two-environment rollout. Include every remaining
model/arm/day, matched control, sensitivity, horizon probe, reload and reporting
with **25% overhead**, queue constraints and at most 16 available GPUs. Protect
enough remaining time for all final comparisons and reload. Update the forecast
at phase transitions and after material throughput changes. Continue automatically
when correctness and the deadline forecast pass. Short benchmark success alone
does not establish affordable full-rollout throughput.

Use exact decomposition, sparse sharing and validated numerical methods to fit
resources. If the 32-development/64-confirmation design cannot fit, stop with
actual measurements and a concrete revised proposal; do not silently reduce
sample size or present pilots as final results. Stop early when infeasibility
is evident. No automatic budget extension or repeated correctness-invalidated
campaign. At most one unchanged whole-native-group technical retry, charged
and logged; partial groups never contribute metrics.

## 10. Required delivery

Produce portable source/configuration, a frozen reloadable bundle, complete
commands/configs/seeds/hashes, raw benchmark evidence and method-selection record,
all failures and budget accounting, and the full report at the Arena path.
Keep operational host/scheduler details in local skills and generated evidence.
The report must distinguish O/R information assumptions, sampled planning cost,
native realized cost, solver effects, distribution access, and horizon/scenario
adequacy. Preserve all negative findings.

Only completed final evidence may populate `final-metrics.json` and `handoff.json`.
Current Arena keys: `mean_total_cost`, `mean_fill_rate_percentage`,
`mean_service_level_percentage`, `total_cost_std`, `cvar_95_total_cost`.
Refresh the catalog before submission; use the child's native final values with
fill/service in percentage units. No parent, pilot, development or smoke scores.
Developer does not mutate Arena state. End after report/handoff and owned-job
closeout, or report a specific blocking gate with saved evidence.

## References

- [Parent report](../src/cuopt-lp/README.md), [formulation](../src/cuopt-lp/formulation.py),
  [solver worker](../src/cuopt-lp/solver_worker.py), [frozen identity](../runs/cuopt-lp/20261016-retail2000-restart/README.md),
  [native separability inspection](../runs/cuopt-lp/20261016-retail2000-restart/native-separability-inspection.json).
- Public native `DemandSampler`, `LeadTimeModule`, `PolicyInputs`, scenario readers
  and transition timing were inspected read-only; verify the execution revision.
- [NVIDIA LP/QP features](https://docs.nvidia.com/cuopt/user-guide/latest/lp-qp-features.html):
  method descriptions and concurrent execution. Online pages may describe a
  different release; the pinned runtime's public enums/settings are authoritative.
- [Shapiro's multistage stochastic programming tutorial](https://optimization-online.org/wp-content/uploads/2018/02/6455.pdf):
  nonanticipative policies and scenario deterministic equivalents. The bounded
  O/R design and resource ceilings are this plan's choices, not claims of that source.

## Latest authorization: persist through runtime repair and final evaluation

On 2026-10-24, after reviewing the remaining three qualification failures, the
user instructed: "resolve the blocker and don't stop until everything passes
and you can run the final evaluation". This authorizes substantive repair of the
solver-runtime blocker, including a separately pinned corrected cuOpt build or
verified upstream runtime in an isolated environment. It supersedes earlier
closeout proposals that required approval merely to investigate or implement
that isolated runtime repair. Preserve installed environments, Inventory Lab,
the frozen parent and all historical evidence. Retain Barrier and evidence-based
tolerance selection; do not weaken validation to force success.

Reproduce the saved failures, diagnose and correct convergence and returned
solution behavior, record source/runtime provenance, and qualify every required
case. Continue through native smoke, full-pair timing, development, all controls,
final confirmation and reload without further routine approval when the gates
pass. A failed diagnostic calls for the next evidence-based correction rather
than automatic campaign closeout. Preserve sample sizes and final holdout.
The existing 16-GPU ceiling and October 26 10:09:45 UTC deadline still apply;
this instruction does not invent a new compute window. Reconcile any active
worker before dispatch to avoid duplicate code changes and evaluations. Preserve
owned evidence on shared storage with verified identity when local disk capacity
is exhausted; do not delete unrelated data.
