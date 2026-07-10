# Training Rules

## Purpose

Use this reference when integrating reinforcement learning or agent policy
discovery with the GPU-native inventory simulator.

The first goal is not to maximize policy performance. The first goal is to
prove that:

- the simulator is correct and stable
- the vectorized environment interface is sound
- an agent-owned neural policy can interact with the simulator end-to-end
- GPU rollout generation and training are materially accelerated by the chosen
  design

## Simulator-First Rule

RL integration must consume simulator semantics. It must not define them.

The trainer and vectorized environment layer may:

- expose observations
- expose actions
- consume rewards
- trigger resets
- manage rollout buffers

They must not redefine:

- transition order
- cost decomposition
- lost-sales or backorder semantics
- demand or lead-time behavior
- allocation rules

## Observation Rules

Observations must be derived from simulator state and must be explicitly
documented.

Observation design requirements:

- every observation feature must have clear business or control meaning
- features must be reproducible from simulator state
- observation normalization must be explicit and configurable
- masks must be provided where invalid actions or graph padding exist
- observation construction should stay on GPU where practical

Recommended early observation content:

- on-hand inventory by controllable node
- pipeline inventory summaries by relevant edge or node
- recent unmet demand or lost sales where relevant
- time-to-go or normalized time index where appropriate
- optional recent demand features if included by design
- valid action masks if required by action parameterization

Do not include features that leak future exogenous information.

## Action Rules

All neural policies, including centralized MLP, decentralized MLP, and GNN
candidates, must match simulator action semantics exactly.

Action design requirements:

- action space must map directly to replenishment or shipment control variables
- clipping and feasibility enforcement must be explicit
- action postprocessing must not silently rewrite policy intent without
  documentation
- masks or parameterization must be used where graph padding or ineligible nodes
  are present

Prefer the simplest action representation that supports stable learning and
clear semantics, such as:

- continuous nonnegative order quantities with explicit clipping
- bounded continuous actions transformed into order quantities

The chosen representation must be documented at the policy and environment
boundaries.

## Baseline-Before-RL Rule

Before trusting neural-policy training, verify that:

- the `(s, S)` policy runs correctly from config
- baseline KPI outputs are sensible on the paper-style scenario
- baseline Monte Carlo evaluation is reproducible
- the simulator behaves sensibly on controlled toy scenarios

If baselines are not credible, stop and fix the simulator before tuning PPO.

## Logging And Metrics During Training

Track both learning metrics and business metrics.

Required training-time metrics:

- episode return
- value loss
- policy loss
- entropy
- explained variance where available
- average total cost
- cost decomposition summaries
- fill rate
- lost sales
- stockout count

Recommended periodic evaluation metrics:

- mean total cost
- service level by node
- inventory turns
- working capital proxy
- VaR or CVaR on held-out evaluation rollouts
- comparison against the `(s, S)` baseline

Do not rely only on policy loss curves.

## Reproducibility Rules

Every training run should record:

- experiment config
- code revision
- simulator seed
- training seed
- device placement
- number of environments
- rollout horizon
- observation normalization settings
- action postprocessing settings
- checkpoint path

When results are presented, it must be possible to reconstruct the run from
saved metadata.

## Early Success Criteria

A successful early RL milestone means:

- the vectorized environment API is stable
- the centralized MLP runs end-to-end on GPU
- PPO completes at least one meaningful training cycle
- the policy outperforms a trivial strategy in at least some scenarios
- the training path does not require moving simulator semantics into the wrapper
- throughput and memory characteristics are measured and reported

It does not require state-of-the-art policy quality.
