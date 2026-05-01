# docs/training-rules.md

## Purpose

This document defines the rules for integrating reinforcement learning with the GPU-native inventory simulator.

The first goal is **not** to maximize policy performance. The first goal is to prove that:

- the simulator is correct and stable
- the vectorized environment interface is sound
- a centralized neural policy can interact with the simulator end-to-end
- GPU rollout generation and training are materially accelerated by the chosen design

---

## Scope of Training Work

The baseline neural-control path remains:

- centralized controller
- MLP policy
- batched GPU rollouts
- PPO-style training loop

Algorithmic discovery may now compare centralized MLP, decentralized MLP, and
GNN policy representations as an offline outer loop around the simulator
evaluator. This does not allow agents or solvers inside rollout or training hot
paths.

The following remain deferred unless an explicit phase plan approves them:

- multi-agent RL
- CTDE
- solver-guided search in the training loop
- autonomous simulator or reward redesign

---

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

---

## Observation Rules

Observations must be derived from simulator state and must be explicitly documented.

### Observation design requirements

- every observation feature must have clear business or control meaning
- features must be reproducible from simulator state
- observation normalization must be explicit and configurable
- masks must be provided where invalid actions or graph padding exist
- observation construction should stay on GPU where practical

### Recommended early observation content

- on-hand inventory by controllable node
- pipeline inventory summaries by relevant edge or node
- recent unmet demand / lost sales where relevant
- time-to-go or normalized time index where appropriate
- optional recent demand features if included by design
- valid action masks if required by action parameterization

Do not include features that leak future exogenous information.

---

## Action Rules

All neural policies, including centralized MLP, decentralized MLP, and GNN
candidates, must match simulator action semantics exactly.

### Action design requirements

- action space must map directly to replenishment or shipment control variables
- clipping and feasibility enforcement must be explicit
- action postprocessing must not silently rewrite policy intent without documentation
- masks or parameterization must be used where graph padding or ineligible nodes are present

### Early action-space recommendations

Prefer the simplest action representation that supports stable learning and clear semantics, such as:

- continuous nonnegative order quantities with explicit clipping
- or bounded continuous actions that are transformed into order quantities

The chosen representation must be documented at the policy and environment boundaries.

---

## PPO Integration Rules

PPO is the initial reference algorithm because it is well understood and works naturally with vectorized rollouts.

### Required PPO integration properties

- rollouts collected from the batched GPU simulator
- observation, action, reward, done, and value tensors remain on device where practical
- rollout buffer shapes are explicit and documented
- policy/value heads match observation and action schema
- logging avoids unnecessary synchronization during rollout generation

### Early PPO concerns to watch

- reward scale instability from raw cost magnitudes
- sparse or delayed cost feedback
- action clipping causing gradient mismatch
- large action magnitudes leading to unrealistic inventory orders
- normalization choices distorting business semantics

Training-related fixes must not silently alter simulator semantics.

---

## Baseline-Before-RL Rule

Before trusting neural-policy training, verify that:

- `(s, S)` policy runs correctly from config
- baseline KPI outputs are sensible on the paper-style scenario
- baseline Monte Carlo evaluation is reproducible
- the simulator behaves sensibly on controlled toy scenarios

If baselines are not credible, stop and fix the simulator before tuning PPO.

---

## Training Config Expectations

Training config must define at least:

- algorithm name
- policy family
- hidden sizes and activation
- rollout length
- optimizer and learning rate
- minibatch size
- update epochs
- gamma
- GAE lambda
- clip ratio
- value loss coefficient
- entropy coefficient
- total steps
- checkpoint cadence
- device placement

### Example

```yaml
name: ppo_mlp_small
algorithm: ppo
policy:
  family: mlp
  hidden_sizes: [256, 256]
  activation: relu
optimizer:
  name: adam
  lr: 3.0e-4
training:
  total_steps: 1000000
  rollout_length: 256
  minibatch_size: 8192
  update_epochs: 4
  gamma: 0.99
  gae_lambda: 0.95
  clip_ratio: 0.2
  value_loss_coef: 0.5
  entropy_coef: 0.0
```

---

## Logging and Metrics During Training

Track both learning metrics and business metrics.

### Required training-time metrics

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

### Recommended periodic evaluation metrics

- mean total cost
- service level by node
- inventory turns
- working capital proxy
- VaR / CVaR on held-out evaluation rollouts
- comparison vs `(s, S)` baseline

Do not rely only on policy loss curves.

---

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

When results are presented, it must be possible to reconstruct the run from saved metadata.

---

## Early Success Criteria

A successful early RL milestone means:

- the vectorized environment API is stable
- the centralized MLP runs end-to-end on GPU
- PPO completes at least one meaningful training cycle
- the policy outperforms a trivial strategy in at least some scenarios
- the training path does not require moving simulator semantics into the wrapper
- throughput and memory characteristics are measured and reported

It does **not** require state-of-the-art policy quality.

---

## Multi-GPU Guidance

The long-term hardware target is 8 H100 GPUs, but early training integration should validate the single-GPU path first.

### Rules

- single-GPU correctness before multi-GPU scaling
- explicit device placement in code and config
- separate simulator semantics from distributed-training concerns
- measure scaling rather than assume it

### Near-term scaling ideas

- multiple rollout workers across devices
- periodic evaluation on separate GPU(s)
- distributed PPO later, only after single-GPU profiling is complete

Do not add distributed complexity before the core loop is trustworthy.

---

## What Claude Should Do When Editing Training Code

Before editing:

1. identify whether the change affects simulator semantics or only training consumption of simulator outputs
2. verify observation and action shape expectations
3. verify device placement assumptions
4. identify any possible hidden sync points

After editing:

1. run a tiny forward-pass check
2. run a tiny rollout-buffer collection check
3. run at least one tiny PPO update step
4. report changed files, commands, risks, and unresolved assumptions

If a training fix appears to require altering simulator semantics, stop and separate the modeling issue from the algorithm issue.

