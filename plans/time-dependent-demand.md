# Plan: time-dependent demand for seasonality and adaptation research

Status: proposed future work; no simulator implementation or benchmark
reproduction has been performed as part of this assessment.

## Objective and scope

Extend Inventory Lab with time-dependent demand distributions to study both:

- Anticipation of predictable seasonal demand, including ordering ahead of
  peaks across replenishment lead times.
- Adaptation to unknown changes in demand, including trends, temporary shocks,
  and permanent regime shifts.

The initial scope is synthetic recurring seasonality plus trend and occasional
shocks. Research references are limited to inventory and supply-chain
environments. This is a research prototype: backward compatibility and
production hardening are not requirements. Direct configuration and API changes
are acceptable, with affected callers, examples, tests, and documentation
updated together.

Scenario bundles continue to own simulator truth. Runtime, seeds, policy,
training/evaluation protocols, tracking, and outputs remain separate caller
inputs. Demand semantics belong in `inventory_lab/sim/`, not in environment
adapters, examples, or Arena.

## Current implementation and gaps

The following paths are relative to the repository root:

| Area | Current behavior | Required change |
| --- | --- | --- |
| `inventory-lab/inventory_lab/config/demand.py` | Fixed mean/std per retailer or retailer/SKU; Normal or negative-binomial family | Describe temporal profiles and their retailer/SKU assignments |
| `inventory-lab/inventory_lab/sim/demand.py` | Builds fixed moment tensors; `sample()` has no time argument | Resolve distribution parameters at the simulation time and sample from them |
| `inventory-lab/inventory_lab/sim/transition.py` | Samples demand directly when no override is supplied | Pass the pre-transition demand time |
| `inventory-lab/inventory_lab/sim/rollout.py` | Independently samples demand before passing it as a transition override | Use the same temporal process and clock as direct stepping |
| `inventory-lab/inventory_lab/sim/state.py` | Tracks elapsed time per environment and resets it with the episode | Distinguish calendar position from elapsed episode time when varying starts |
| `inventory-lab/inventory_lab/sim/policy_inputs.py` | Default demand forecasts expose the sampler's fixed moments | Separate actual demand parameters from policy-visible information and forecasts |
| `inventory-lab/inventory_lab/envs/observations.py` | Includes elapsed time and, when configured, current forecast moments | Add explicit calendar features, demand history, and optional future forecasts |
| `inventory-lab/inventory_lab/config/scenario.py` | Includes fixed resolved demand tensors in component identity | Include temporal execution inputs in scenario identity |

The simulator already has a clock, so the main integration work is connecting
it to demand and policy information consistently. Updating only the direct
transition or only the rollout path would make training and evaluation differ.

Current policy forecasts supply one mean/std pair per retailer/SKU. A correct
current-period mean does not tell a policy what demand will be when a new order
arrives. Conversely, automatically exposing changing true moments would weaken
an experiment intended to test inference about unknown demand changes.

## Literature and environment findings

This assessment inspected primary papers, documentation, and repository source.
It did not execute the external environments or reproduce their reported
performance. Repository links refer to the inspected branch paths and may
change; paper links identify the reviewed versions.

| Reference | Implementation approach | Relevance and limits |
| --- | --- | --- |
| [OR-Gym inventory environment](https://github.com/hubbs5/or-gym/blob/master/or_gym/envs/supply_chain/inventory_management.py) | Samples from a distribution with fixed parameters, or indexes a user-provided demand sequence by period | Useful minimal replay mechanism. Seasonal realized demand can be generated externally, but this path does not itself define temporal distributions or seasonal forecasts |
| [gym-invmgmt demand engine](https://github.com/r2barati/gym-invmgmt/blob/main/gym_invmgmt/demand_engine.py) | A separate engine computes the mean at time `t`, multiplying linear trend, sinusoidal seasonality, and a step-shock effect before sampling. Supports external series and exposes time through observation features | Closest generator design to the proposed feature. Borrow effect composition and separation from inventory transitions. Its NumPy/SciPy implementation needs adaptation to batched PyTorch. External series replace the base mean, which is different from replaying realized demand |
| [MABIM / ReplenishmentEnv paper](https://arxiv.org/html/2306.07542v1) and [example task configuration](https://github.com/VictorYXL/ReplenishmentEnv/blob/main/ReplenishmentEnv/config/sku200.single_store.add_gap_1.yml) | Loads dated demand data by SKU. Nonstationary tasks introduce mean shifts or increased noise. Configurations separate chronological training/test windows and support random training windows, warm-up, and demand history | Closest workload to multi-echelon, multi-SKU Inventory Lab. Useful experiment design: distinguish changes in mean from changes in variance. Primarily trajectory-driven rather than an analytic seasonal generator |
| [InventoryBench](https://tianyipeng.github.io/InventoryBench/) and [repository](https://github.com/TianyiPeng/InventoryBench) | Fixed trajectories cover seasonality, trends, shocks, variance changes, and other disturbances. Historical context and evaluation demand are separate | Useful model for paired comparisons in which every policy faces the same realized demand. An OR/LLM inventory benchmark, not a direct replacement for the RL environment |
| [Maggiar et al., Structure-Informed Deep Reinforcement Learning for Inventory Management, section 6](https://arxiv.org/html/2507.22040v1#S6) | Nonstationary experiments use retail demand history and a calendar feature measuring proximity to Christmas. Compare direct decision learning with forecasting followed by optimization | Motivates history/calendar inputs without exposing true distribution parameters. That nonstationary experiment assumes zero lead time, so its results do not establish performance for our replenishment network |

The synthesis is to separate three concerns:

1. **Generation:** how the simulator produces actual demand.
2. **Information:** which historical observations, calendar features, or
   forecasts the policy receives at decision time.
3. **Evaluation:** which realized trajectories and parameter ranges are used
   for controlled comparisons.

A parameterized generator supports fresh training episodes and controlled
experiments. Fixed evaluation trajectories support repeatable, paired policy
comparisons. These approaches are complementary.

## Proposed demand model

Start with a small composable model for each active retailer/SKU pair:

```text
mu[n,k,t] = base_mu[n,k] * exp(
    trend[n,k] * t
    + amplitude[n,k] * sin(2*pi*t/period + phase[n,k])
    + shock[n,k,t]
)
```

- One seasonal component initially; amplitude and shock effects are expressed
  on the log scale in this formulation.
- A trend coefficient controls growth or decline over the finite episode.
- A piecewise-constant shock term supports temporary pulses and permanent
  changes in demand level.
- Shared profiles can be assigned to retailer/SKU pairs, avoiding duplicated
  schedules for large assortments.
- Omitted retailer/SKU pairs retain exactly zero demand through an explicit
  active-pair mask.
- Episode-specific coefficients and shock schedules can be sampled at reset.
  Their distributions belong to scenario truth; seeds remain runtime inputs.
- Evaluate parameters on the selected device. Avoid per-SKU Python loops or
  CPU synchronization in the rollout hot path.

Use the existing negative-binomial sampler first, with fixed positive
dispersion `r`:

```text
variance[n,k,t] = mu[n,k,t] + mu[n,k,t]**2 / r[n,k]
```

This gives nonnegative integer demand and valid overdispersion as the mean
changes. Independently scaling mean and std can violate the existing
negative-binomial constraint `variance > mean`; deriving variance from
dispersion avoids that ambiguity. Add time-varying dispersion when studying
variance-only changes.

This is a prototype design recommendation, not a claim that the cited
environments use this exact formula. Normal demand can be extended later if
needed; its configured moments describe the pre-clipping/pre-rounding law, so
realized moments can differ materially at seasonal troughs near zero.

Initially, random draws are conditionally independent given the temporal
profile and episode parameters. Seasonal changes in the mean do not by
themselves implement serially correlated residual shocks. Shared random shock
factors and residual autocorrelation are separate extensions.

## Clock and policy-information contract

Demand for a transition uses the pre-transition time. Calendar position is
elapsed time plus a start offset; episode termination depends on elapsed time.
Warm-up advances physical time without restarting the demand calendar. Keep
the demand calendar aligned with existing time-dependent capacity schedules.

Define three information settings:

| Setting | Information available before acting | Research question |
| --- | --- | --- |
| Known seasonality | Calendar and future distribution moments for the predictable process | Can the policy order ahead of peaks? |
| Estimated forecasts | Calendar, past demand, and forecasts computed only from available history | Can it plan despite estimation error and changing conditions? |
| History only | Calendar and past demand, with no supplied distribution parameters | Can it infer useful demand dynamics itself? |

Never expose future realized demand to an admissible policy. Unknown shock
schedules also remain hidden. A reference controller given those schedules
must be explicitly labeled privileged; it is not an equal-information baseline
or necessarily an optimal bound.

For the initial prototype, assume uncensored past demand is observable even
during stockouts. This isolates nonstationarity from the separate problem of
inferring demand from censored sales. History includes only completed periods.

The forecast horizon should cover the replenishment path under study, which
can span multiple echelon lead times. A horizon containing only today's moments
does not directly support anticipatory ordering. Forecast uncertainty under
unknown regimes should be distinguished from the simulator's conditional
sampling variance.

## Phased development

### Phase 1: temporal demand and simulator correctness

- Replace the fixed-moment interface with a time-aware process in `sim/` and
  a compact scenario configuration for the model above.
- Support seasonality, trend, temporary shocks, and permanent level changes.
- Implement reset-time parameter/schedule sampling and explicit calendar
  offsets, retaining per-environment time inputs for batched execution.
- Connect both direct transitions and Monte Carlo rollout sampling to the
  same process. Extend scenario identity to cover temporal inputs.
- Update affected callers and a small set of example scenarios directly;
  no compatibility aliases or migration layer are required.

**Deliverable:** stationary, seasonal, trend, shock, and combined scenarios,
with plots of intended means and realized demand.

**Acceptance checks:** statistical moment checks at selected times,
nonnegative integer counts, zero demand on inactive pairs, correct phase and
shock boundaries, seeded reproducibility, consistent clocks across rollout
paths, and reset/warm-up behavior. A constant profile is a useful control;
bitwise compatibility with the previous implementation is not required.

### Phase 2: policy observations and forecast access

- Add a demand-history buffer, calendar features, and optional future-period
  forecasts through the policy-input and observation paths.
- Implement the three information settings above, keeping actual demand
  parameters separate from estimated policy inputs.
- Start estimated forecasts with a simple causal estimator; avoid building a
  general forecasting framework.
- Use explicit calendar features such as sine/cosine phase encodings rather
  than relying only on elapsed episode time.

**Deliverable:** each information setting runs against identical simulator
dynamics, with documented shapes and decision-time semantics.

**Acceptance checks:** changing future unknown shocks cannot change earlier
policy observations; history excludes current/future demand; forecasts align
with transition timing; episode resets clear the appropriate histories and
estimator state. Separately seeded process generation and forecast estimation
must not perturb the actual demand stream.

### Phase 3: demonstrate seasonal anticipation

- Use a small network, a few SKUs, fixed lead times, generous capacity, and a
  short recurring season to isolate ordering timing.
- Compare a tuned stationary `(s,S)` policy, a seasonal forecast-based
  order-up-to policy, and PPO with calendar/forecast inputs.
- Compute seasonal replenishment targets from forecasts across the relevant
  replenishment window, not today's mean multiplied by lead time.
- Generate fresh training trajectories and freeze held-out evaluation
  trajectories. Reuse the existing demand-override path as the starting point
  for replay, with matching lead-time realizations when those are stochastic.
- Evaluate over complete cycles with varied starting phases.

**Deliverable:** evidence of whether policies build stock before peaks and
reduce it afterward, including demand, ordering, inventory, and service plots.

**Metrics:** overall cost, peak fill rate, lost sales, holding cost, and
post-peak inventory. Compare methods on paired evaluation trajectories and
report uncertainty. RL beating a heuristic is a research outcome, not an
implementation acceptance criterion.

### Phase 4: adaptation to unknown changes

- Randomize trend slopes, seasonal amplitudes, shock dates, and shock sizes.
  Hold out parameter ranges and combinations for evaluation.
- Add rolling or exponentially weighted estimates and an adaptive
  order-up-to baseline.
- Start RL with a fixed history window; introduce a recurrent policy only if
  observed limitations justify the additional experiment.
- Keep learned policy weights frozen during evaluation initially. Adaptation
  through history, memory, or updated forecasts is distinct from online
  gradient-based retraining.
- Keep baseline and RL information access matched. Evaluate a privileged
  reference separately if useful for diagnosing the cost of uncertainty.

**Deliverable:** a comparison of methods' response to previously unknown
changes, across multiple shock realizations rather than one example episode.

**Metrics:** forecast error, post-shock excess cost relative to a declared
reference, service recovery, inventory overshoot, and recovery time under a
predeclared criterion. Operational recovery includes unavoidable lead-time
delay; it should not be interpreted purely as inference speed.

### Phase 5: network constraints and broader stress tests

- Add heterogeneous SKU phases, shared random demand shocks, constrained
  replenishment capacity, and stochastic lead times.
- Test simultaneous peaks that create competition for shared capacity.
- Separate familiar parameter ranges from unseen amplitudes, slopes, and
  shock combinations; include mean-only and variance-only disturbances.
- Expand to the repository's larger multi-echelon, multi-SKU scenarios after
  the small experiment is understood.
- Measure uncertainty across both evaluation episodes and training seeds.

**Deliverable:** a compact benchmark showing when anticipation helps, when
adaptation helps, and when network constraints dominate both. Report
phase-specific service/cost metrics alongside aggregates so averages cannot
hide peak-period failures.

## Prototype boundaries and completion criteria

Phases 1–3 produce the first useful seasonality prototype. Phase 4 completes
the requested anticipation-and-adaptation scope. Phase 5 tests whether those
findings persist under the network constraints that distinguish Inventory Lab.

Defer a general calendar framework, arbitrary demand-process plugins, broad
distribution support, historical-data ingestion, censored-demand inference,
endogenous customer-goodwill effects, and online policy retraining unless the
experiments make them necessary. These are separate research dimensions.

Retain scientific correctness checks: timing, reproducibility, matched
evaluation trajectories, valid distribution parameters, and prevention of
future-information leakage. They determine whether conclusions are meaningful,
even when production hardening and backward compatibility are out of scope.

Synthetic seasonal experiments can establish controlled policy behavior. They
do not by themselves validate real retail seasonality or demonstrate that RL
will outperform a well-tuned seasonal or adaptive replenishment baseline.
