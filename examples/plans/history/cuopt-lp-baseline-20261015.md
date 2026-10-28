# cuOpt rolling-horizon LP inventory policy

## Arena registration and scope

- Experiment: `experiment-ec822473-f044-42f7-9310-160d4cc10539`.
- Approved for execution through Arena. Arena owns the live lifecycle status.
  The developer is authorized to keep retrying, correcting, and optimizing within
  the scope below without requesting approval for each iteration. The user has
  authorized cluster compute and concurrent independent attempts using the
  available resources specified in the developer dispatch.
- Parent: native untuned (s,S),
  `experiment-de15a62a-43de-4e8a-be6a-b81c8e7fa773`.
- Additional comparator: canonical PPO seed 42,
  `experiment-98aff5c9-d9e0-4026-be30-34bead676b36`.
- Implementation: `src/cuopt-lp/`; report: `src/cuopt-lp/README.md`;
  policy configuration: `configs/policies/baseline_cuopt_lp.yaml`;
  generated evidence: `runs/cuopt-lp/<attempt>/`.

The user selected a rolling-horizon policy that replans daily from forecasts.
Develop a standalone optimization policy with no training stage. Begin with the
unchanged `baseline` scenario: five nodes, seven routes, ten SKUs, and 37 eligible
edge/SKU actions. Preserve existing experiments and their artifacts.

## Hypothesis and decision criteria

Replacing the parent's primary-route reorder rules with a joint, time-expanded
network LP will reduce native operating cost by coordinating routes, inventory,
and shared capacity across upcoming days. The expected benefit is fewer costly
shortages and better allocation of available stock. The countervailing risk is
that mean forecasts and omission of fixed activation costs cause frequent small
orders and insufficient safety stock.

The desired outcome is to beat the untuned (s,S) reference on native operating
cost while maintaining service. Beating (s,S) is not a requirement for completing
this experiment, and failure to beat it is not by itself an execution failure.
Evidence supporting the improvement hypothesis would be lower final mean native
cost with a paired approximate 95% candidate-minus-reference cost interval entirely
below zero, while aggregate fill and service each fall by no more than 0.5
percentage points. Apply the same service comparison to the final 125-day window
and report every demanded retailer/SKU pair, including local deterioration.
Compare with frozen PPO seed 42 for context; beating PPO is not a requirement.

Use service margins to guide candidate selection and expose tradeoffs. Among
technically valid candidates, prefer the lowest native cost that meets the
service margins, whether or not its cost beats (s,S). If none meets those margins,
retain the best justified cost/service compromise and explicitly report the
shortfall. Never weaken the comparison definitions to manufacture an improvement.

Completion requires a correct, reproducible implementation, sustained actual
cuOpt execution, a documented improvement effort and stopping rationale, and
matched evaluation of the best valid candidate. It does not require favorable
relative metrics. A completed, correctly evaluated experiment may falsify the
hypothesis. Keep that scientific outcome separate from implementation/execution
status, and do not present the LP objective as realized cost. Smoke alone does
not establish proof of life or policy quality. Neither beating (s,S) early nor
failing to beat it is a stopping condition for the improvement loop.

## First candidate: deterministic rolling-horizon relaxation

Start with a 28-day planning horizon, replanning every simulation day and
executing only the first day's requests. Establish horizon adequacy through the
predeclared development comparison below before freezing the final policy. Keep
the chosen horizon constant even near an administrative episode cutoff; do not
give the policy a liquidation signal from evaluation time remaining. There is no
learned terminal value, terminal stock constraint, demand uplift, safety-stock
tuning, or fixed-cost surrogate in this first candidate.

### Horizon adequacy

The user recalls previously using approximately seven days and identified horizon
length as an important risk; that historical setting has not been verified.
Seven days is a diagnostic, not the presumed adequate default. In the current
baseline, route E-2 followed by E-7 has forecast mean lead times of 5 + 3 = 8 days,
before allowing time to realize downstream benefits. Each stochastic edge lead
time is capped at 11 days. A short planning window can therefore miss the value
of replenishing upstream inventory. Longer horizons do not themselves correct
the mean-lead-time approximation or guarantee a good stochastic policy.

After the initial 28-day candidate completes its full development proof of life,
compare horizons 7, 14, 28, and 56 on exactly the same 32 development episodes.
Change only the planning horizon. The seven-day run diagnoses truncation effects;
it is excluded from final selection. Check relevant cumulative replenishment lead
times and capacity-calendar cycles, and record native total/component costs,
fill/service, first-day action sensitivity on common saved decision states,
LP size, memory, solver time, and end-to-end latency. Do not compare raw LP
objective values across different planning lengths as policy-quality scores.

Require a plateau between 28 and 56 days: absolute relative change in mean native
cost at most 1% (relative to the 28-day result), and absolute changes in fill and
service at most 0.5 percentage points, including the late window. Inspect
per-pair deterioration and unresolved terminal effects even if aggregates pass.
If this check fails, continue investigating horizon adequacy: extend the horizon
range (for example, to 112 days), or test an explicitly documented linear terminal
value/stock treatment, and repeat matched development comparisons. Record the
hypothesis and settings before each attempt; routine extensions within the LP
policy are authorized. Do not simply select the longest tested horizon and
declare it adequate. Recheck horizon adequacy after changes to the formulation.

For the initial horizon study, choose the shortest technically valid, adequate
horizon with mean cost within 1% of the best tested horizon under the cost/service
selection rule above; beating (s,S) is not an eligibility condition. Report all
tested horizons and use this choice to seed further optimization. The 1% rule is a horizon/latency tradeoff,
not an overall stopping condition. The initial 7/14/28/56-day study is a starting
point; continue the improvement loop below before freezing the final horizon.

At each decision, consume only public state and current `state.policy_inputs`:
on-hand stock, existing pipeline arrival buckets, demand/lead-time forecast
moments, resolved cost tensors, and graph eligibility/capacity tensors. Forecast
mean demand is held constant across the planning window and clipped at zero.
Use nearest-integer forecast mean lead times, clipped to the native supported
arrival buckets; explicitly record the tie-breaking convention. Normal-family
forecast moments may be pre-projection parameters, not exact realized moments.
Forecast standard deviations are available but unused in this initial variant.
Never access pre-sampled future demand, future realized lead times, or evaluation
trajectory tensors. Existing pipeline buckets are current observable state.

For each planning day `t`, eligible edge/SKU `e,k`, non-supplier node/SKU `n,k`,
and retailer/SKU `r,k`, define continuous nonnegative variables:

- `q[t,e,k]`: planned shipments;
- `I[t,n,k]`: end-of-day inventory;
- `u[t,r,k]`: lost demand, bounded above by that day's demand forecast.

Let `a[t,n,k]` combine observed pipeline arrivals with new shipments scheduled to
arrive at `t` under the deterministic lead-time approximation. With starting
inventory `I[-1]` supplied by the observation, impose the planning balance:

```text
I[t,n,k] = I[t-1,n,k] + a[t,n,k]
           - sum(q[t,e,k] for edges leaving n) - d[t,n,k] + u[t,n,k]
```

For non-retailers, `d = u = 0`. Supplier stock follows the public supplier contract
and must not turn the native infinite-stock sentinel into a physical budget.
Verify how supplier configuration is represented before supporting other modes.
Apply arrivals once: observed pipeline bucket zero arrives on the upcoming
transition, while an order with lead time one cannot satisfy same-day demand.
Focused checks must establish that these conventions match native transitions.

Minimize the sum over planning days of holding costs on end-of-day stock, lost
sales penalties, and per-unit ordering plus shipping costs on `q`, using the
current native policy-visible cost coefficients. This is a planning model, not a
replacement transition kernel or KPI implementation.

Include source-stock availability, eligible routes, finite per-line shipment
maxima, supplier outbound capacity, and capacity pools across SKUs. Respect the
public time-bucket capacity schedule over the planning window, including cycle
boundaries. Do not decompose by SKU if it removes shared capacity coupling.

The simulator has two nonconvex features that this pure LP deliberately relaxes:

1. Fixed order costs are per positive accepted edge/SKU line. Omit them from the
   planning objective; the native evaluator still charges them in full.
2. Positive minimum shipment quantities impose a zero-or-at-least-minimum rule.
   Relax that rule in the LP. Pass first-day requests to the native simulator,
   which owns acceptance, rationing, bounds, and cancellation. Quantify requests
   cancelled or changed by native enforcement and resulting forecast mismatch.

Keep the policy based on continuous cuOpt LP solves and native feasibility
enforcement. Do not silently turn it into a MILP, reproduce the simulator, or add
undocumented rounding or post-solve batching. When relaxation errors hurt native
performance, investigate and test LP-compatible remedies in the improvement loop;
document each departure from the initial formulation and measure its effect.

## Solver and policy contract

Use NVIDIA cuOpt's public LP Python API with a sparse formulation. Confirm the
installed API and supported Python/CUDA/GPU combination before committing to
dependency versions. The current workspace uses Python 3.13, has no installed
cuOpt package, and reports CUDA unavailable; this is an execution prerequisite
for the Arena developer, not a completed GPU validation.

Keep cuOpt dependencies optional for the other examples. Use the existing `uv`
environment, add dependencies through `uv add`, preserve the Inventory Lab
revision, and record resolved solver/runtime versions. If no compatible runtime
is available, report the blocker through Arena; do not upgrade Inventory Lab or
claim a CPU substitute is a cuOpt result.

The callable accepts native state and returns finite, nonnegative float32
requests of shape `(batch, graph.num_actions)` on the state's device, preserving
the graph's action ordering. CPU simulation with cuOpt on a separate GPU is the
canonical comparison configuration. Transfer only necessary observations and
actions; record transfer overhead. Start with one joint network LP per environment
per decision. Reuse sparse structure when valid, but verify correctness before
adding warm starts, caching, or batching. Do not assume GPU speedup on this small
network.

Use an explicit solver method, time limit, and feasibility/optimality tolerances
in the validated policy config. Initial target: 30-second limit per solve and
1e-6 solver tolerances where supported, with scale-aware residual checks. Select
the GPU LP method supported by the installed cuOpt version and persist the exact
method/settings before development evaluation. Do not accept a timeout merely
because a vector was returned. Require an acceptable optimal status, finite
values, and checked primal residuals; reject infeasible, unbounded, nonfinite,
or insufficiently solved problems with diagnostics. No silent heuristic fallback.
Only remove tiny negative numerical noise within an explicit tolerance.

Export a portable policy bundle containing configuration, schema/version,
topology/action/capacity compatibility metadata, and required solver settings.
There are no learned weights. Reload in a fresh process and a relocated source
copy without a live optimization object. With identical solver/runtime settings,
verify repeated actions within declared numerical tolerances and compare rollout
results. LP degeneracy may yield multiple optimal solutions; do not assert exact
action or bitwise reproducibility without evidence.

## Implementation and validation sequence

1. Inspect current native APIs and the shared evaluator; write the minimal
   experiment-local config, formulation, cuOpt adapter, policy/bundle, checks, and
   evaluation entry point. Reuse `common.evaluation`, `common.verify`, and
   `common.comparison` where their contracts fit. Avoid changes to existing policy
   behavior and avoid growing another shared framework.
2. Run CPU formulation checks on analytically solvable deterministic cases:
   no demand, zero stock with delayed replenishment, imminent pipeline arrival,
   two competing destinations, shared capacity across SKUs, schedule rollover,
   finite shipment/supplier limits, and unsupported/malformed inputs. Check
   inventory conservation, arrival timing, objective coefficients, action mapping,
   and a solver failure path. A separate CPU LP solver may cross-check tiny
   objectives/residuals, explicitly labeled as validation only.
3. Run an actual cuOpt known-answer solve, then the native two-episode smoke
   evaluation: 0 warmup + 8 measured days, labels 91001–91002. Export/reload and
   verify valid requests, native accepted shipments, finite costs, and solver
   diagnostics. A CPU-only run cannot satisfy this cuOpt execution gate.
4. Run a production-shape launch check with the full baseline graph and 28-day
   planning model on the intended solver GPU, crossing replenishment and capacity
   boundaries. Record dimensions, nonzeros, memory, build time, transfer time,
   solver time, and full policy-call latency. Use a two-episode, 425-day native
   evaluation (60 warmup + 365 measured; labels 40001–40002) to verify sustained
   operation and estimate the full evaluation budget.
5. Complete the initial 28-day candidate's 32-episode development evaluation,
   compare against (s,S) and frozen PPO seed 42, and inspect service, native cost
   components, solver failures, and requested/accepted gaps. Then complete the
   predeclared 7/14/28/56-day horizon study and adequacy/selection checks above;
   reuse the unchanged 28-day result. Continue the authorized improvement loop
   below, including correction of failed attempts and measured policy/solver
   refinements. A failed first candidate is a diagnostic, not a stopping point.
6. Once the stopping criteria below are supported by evidence, freeze the best
   technically valid candidate's horizon, configuration, source hashes, bundle,
   solver version, and settings. After correctness, sustained-execution, reload,
   and horizon-adequacy checks pass, complete the matched 1,000-episode confirmation
   evaluation even if development cost does not beat (s,S), or service targets
   remain unmet. Report those outcomes and tradeoffs honestly. Only a technical
   blocker or explicit resource/user limit should prevent this final comparison;
   never label development metrics as final. If confirmation does not support
   the improvement hypothesis, report that finding without declaring the valid
   experiment an execution failure. Do not tune against confirmation episodes or
   recycle them as an untouched holdout. Further optimization would require a
   fresh, predeclared confirmation protocol managed through Arena.
7. Produce the report, canonical handoff, metrics, comparisons, and reload evidence.
   Format/lint affected source with Ruff and run the documented entry points from
   a clean relocated copy. Clearly state which validation tiers completed.

Execution, GPU resource selection, and cluster work belong to the Arena
developer using the relevant local skills and the compute authorization in the
dispatch. Run independent attempts concurrently where useful, with immutable
per-attempt inputs and separate output directories. Preserve the two-environment
random-stream grouping inside each matched evaluation; additional compute does
not authorize changing the comparison protocol. Keep infrastructure details in
local skills, dispatch instructions, and run evidence, outside portable source,
policy configuration, and public-facing commands.

## Persistent improvement and stopping criteria

The developer must keep working until the strongest credible solution within
this experiment's scope has been reached, supported by measurements and technical
judgment. Do not stop at the first runnable implementation, a successful smoke,
the first passing comparison, an arbitrary number of attempts, or the first
failed candidate. The intent is to produce the best solution the agent can
reasonably achieve, not merely satisfy a minimum acceptance threshold.

After full development proof of life, repeat this cycle autonomously:

1. Diagnose the current bottleneck using native cost components, aggregate and
   demanded-pair service, horizon/terminal effects, requested-versus-accepted gaps,
   and build/transfer/solve latency. Fix correctness and reliability issues first.
2. Form a concrete improvement hypothesis and record its expected effect and
   configuration before running it. Prioritize the most promising unresolved
   issue; use a small focused search or a controlled comparison rather than
   repeating unchanged attempts or changing many unrelated settings at once.
3. Implement and check the candidate, then compare it on the same development
   streams. Use cheap diagnostics to reject clear failures; qualify each contender
   with the full 32-episode, 60-warmup + 365-measurement evaluation. Extend development
   evidence with separately recorded non-confirmation seeds if needed to separate
   a small improvement from noise; keep matched comparator streams and record
   the additional protocol before use.
4. Retain the best qualified policy bundle and its evidence throughout the search.
   Promote improvements using the stated native cost/service selection rule;
   report runtime/memory tradeoffs separately. If a variant regresses or fails,
   preserve its evidence, diagnose why, return to the best candidate, and try the
   next justified change. Retry transient execution failures and repair solver,
   configuration, or numerical issues without declaring the experiment complete.
5. Reassess remaining opportunities and continue while a plausible change could
   materially improve policy quality, reliability, or practical execution cost.

Authorized refinements include extending the planning horizon, linear terminal
stock/value treatments, forecast-based safety-stock targets or demand adjustments,
linear approximations of fixed-charge economics, LP coefficient scaling and
solver settings, sparse model reuse, warm starts, and transfer/batching efficiency.
Keep causal inputs and continuous LP structure; explain the mathematical change,
check numerical validity, and retain native full-cost scoring. Use ablations to
separate effects. Initial formulation settings are a reference candidate, not a
restriction that forces the agent to preserve a demonstrably weak design.

Declare optimization complete only when the best candidate has passed applicable
correctness, sustained-execution, reload, and horizon-adequacy checks, and the
most promising distinct improvement directions have been tested or ruled out
with concrete reasons. Several well-motivated attempts should show diminishing
returns in cost/service and practical runtime, with no unresolved correctness
issue or obvious high-value next experiment. Support small gains with paired
uncertainty and additional development evidence when warranted. The agent must
explain why remaining ideas are unlikely to help, outside scope, or impractical
at their measured resource cost. This is evidence of a practical plateau, not a
proof of global optimality.

A concrete unavailable dependency/resource, an explicit user stop, or an actual
resource/time limit may interrupt progress. Preserve the best bundle and attempt
history, identify the blocker and next action, and report the work as incomplete
or resource-limited rather than claiming optimization is exhausted. Do not invent
a small attempt budget or stop solely to save effort. Avoid infinite retries of
the same unresolved failure; escalate external blockers through Arena.

Keep all selection and optimization on development data. Once the final bundle
is frozen, confirmation is for assessment only. Preserve every attempted
configuration and outcome in an experiment log under `runs/cuopt-lp/<attempt>/`,
including failed/rejected candidates, retained-best transitions, comparisons,
wall-clock/resource use, and the final stopping rationale. Routine iterations are
already authorized by this plan once dispatched; record them without returning
for approval after every change.

## Matched evaluation and accounting

Preserve the scenario, native costs, dependency revision, initial state, and
evaluation random streams. Keep the simulator on CPU, two environments, one
process, and the shared evaluator's seed/grouping convention; only the solver
uses the GPU. Verify actual demand and lead-time tensors match comparators.

| Stage | Protocol | Episodes / labels | Warmup + measurement days |
|---|---|---|---|
| Smoke | `configs/evaluation/baseline_smoke.yaml` | 2 / 91001–91002 | 0 + 8 |
| Development | `configs/evaluation/baseline_validation.yaml` | 32 / 40001–40032 | 60 + 365 |
| Confirmation | `configs/evaluation/baseline_confirmation.yaml` | 1,000 / 80001–81000 | 60 + 365 |

The planning horizon (initially 28 days; initially 7/14/28/56 in the horizon study)
is separate from the 425 simulated days per serious evaluation episode. There is
no physical reset at the warmup boundary. The initial four development horizons
entail 54,400 LP solves, including the initial 28-day development result; subsequent
optimization adds runs that must be budgeted and recorded separately. For one LP
per environment per day, confirmation entails another 425,000 LP solves; estimate
the wall-clock cost and memory for each horizon from the launch checks before
starting. Report model-build and end-to-end policy latency (median, p95, maximum),
total evaluation time, solver statuses, residuals, and failed-solve count. Optimization overhead is not part of
native operating cost and must be reported separately.

Use the explicit handoffs linked from `src/s-s/README.md` and `src/ppo/README.md`,
not a guessed latest directory. Existing reports already expose aggregate results
on the confirmation set; treat this as a fixed comparison set, not a newly blind
holdout. Do not inspect candidate confirmation results to tune the policy. A
future unbiased generalization claim would need a separately registered holdout.

The historical (s,S) report/export used population cost SD, whereas the current
shared evaluator uses the native sample SD. Reconcile comparator dispersion from
native counters using one declared convention; never silently compare unlike
statistics or overwrite historical evidence. Means, service, fill, and tail
metrics must come from native results. Also inspect holding, lost sales, fixed
ordering, variable ordering, shipping, and demanded-pair/late-window diagnostics.

## Expected artifacts and completion report

Keep the CLI small: explicit scenario/catalog, policy config or exported bundle,
evaluation config, output directory, simulator device, environment count, and
solver settings through validated configuration. Document exact tested commands
in `src/cuopt-lp/README.md`; reject output overwrites. Record all commands, effective
simulation days, seed labels, batch grouping, dependency/config/source hashes,
hardware identity, exit statuses, and failed attempts under the attempt directory.

The full report must explain the hypothesis, LP equations and relaxations,
observation/action/graph/device contracts, solver settings, export/reload results,
validation tiers, matched comparisons, cost/service/timing tradeoffs, limitations,
and recommended next decision. Include representative model/solution diagnostics
without retaining an unnecessary dump for every solve.

Export canonical final `metrics.json` only from a completed final evaluation,
with exactly the configured Arena keys discovered at registration:

- `mean_total_cost`
- `mean_fill_rate_percentage`
- `mean_service_level_percentage`
- `total_cost_std`
- `cvar_95_total_cost`

Cost/dispersion metrics must be finite and nonnegative; fill/service use percentage
points in [0, 100]. Keep development and diagnostic results labeled separately.
The manager must re-read Arena's metric catalog before final submission. Never
fill missing final measurements from the parent or from the planning objective.

The enduring boundaries are continuous cuOpt LP optimization, daily replanning,
causal policy inputs, unchanged native simulation/evaluation, and baseline-only
economic claims. Forecast means and omitted fixed charges define the starting
candidate, not a prohibition on documented LP-compatible improvements. A switch
to MILP, a different policy family, altered simulator truth, or a new business
objective is a scope change to raise through Arena. Routine retries and
optimization within the boundaries above do not require renewed approval.

## References for implementation

NVIDIA's cuOpt skills are installed from `NVIDIA/skills` at revision
`029363a2023c0b24b1a75ddbeac11cd286d74afb` in `.agent/skills/`, with discovery
links in `.agents/skills/`. Use the installation, numerical formulation, and
numerical API skills for this experiment; the developer/contribution and routing
skills do not expand its scope. These are agent instructions, not an installation
of the cuOpt runtime. See `.agent/skills/nvidia-cuopt-source.json` for provenance.

- [Native baseline and evidence](../src/s-s/README.md)
- [PPO comparator and evidence](../src/ppo/README.md)
- [NVIDIA cuOpt LP examples](https://docs.nvidia.com/cuopt/user-guide/latest/cuopt-python/lp-qp-milp/lp-qp-milp-examples.html)
- [NVIDIA cuOpt documentation](https://docs.nvidia.com/cuopt/user-guide/latest/)

Confirm the version-specific solver documentation during implementation; these
links do not establish availability or successful execution in this workspace.
