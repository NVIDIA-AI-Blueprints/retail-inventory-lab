# Train Inventory Policies

The [standalone example workflows](../../examples/README.md#supported-workflows)
support a three-stage path:
evaluate an untuned `(s, S)` reference, train an imitation policy from native
requested actions, then optimize it with proximal policy optimization (PPO).
The scripts keep policy code, training settings, evaluation protocols, and
saved bundles visible for adaptation.

## Run the Examples

From a [repository checkout](getting-started.md#run-a-baseline-from-a-checkout),
run the examples in their Python 3.13 environment:

```bash
cd examples
uv sync --frozen
uv run --frozen python src/imitation/train.py \
  --config configs/training/imitation_smoke.yaml \
  --prepare-data --output runs/teacher-data
```

Follow the [imitation smoke workflow](../../examples/src/imitation/README.md#method)
to train, evaluate, and hand an imitation bundle to PPO. Smoke settings check
execution; see the [development budgets](../../examples/README.md#train-and-reload-a-policy)
and use development/confirmation protocols for policy comparisons. The example [imitation](../../examples/src/imitation/README.md)
and [PPO](../../examples/src/ppo/README.md) guides describe bundle handoffs
and validation commands. [GNN recipes](../../examples/src/gnn/README.md) use the
same training and evaluation entry points on the sole packaged scenario,
`constrained_economic_sku_classes`.

## Use TorchRL in a Custom Loop

Inventory Lab also exposes a TorchRL environment adapter. Install
`inventory-lab[torchrl]`, then use `make_scenario_torchrl_env` with explicit
scenario, runtime, horizon, seed, observation, and action-decoder inputs. Use
`transform_torchrl_training_env` for configured observation and reward
transforms. See [API entry points](reference.md#public-api-entry-points).

The example PPO recipe uses a separate thin per-SKU training adapter around
native simulator transitions. It exposes detailed SKU rewards and administrative
cutoffs for bootstrapping; see the [PPO adapter contract](../../examples/src/ppo/README.md).
The reset and normalization contracts below describe the general library adapter.

## Library TorchRL Episode Randomness

TorchRL environments apply their constructor seed on the first reset.
Ordinary `reset()` calls and Collector episode boundaries reset physical and
KPI state while continuing the simulator generator from its current position.
An explicit `set_seed(seed)` or reset TensorDict containing `"seed"` restarts
the stream; later ordinary resets do not reapply that seed. A TensorDict seed
uses its first scalar value for the shared batched generator, as before.
Wrapping an existing vector environment without a seed preserves its current
stream. `set_seed(None)` also preserves that stream and cancels any unapplied
constructor seed.

The vector batch has synchronized, fixed-horizon episodes. Reset TensorDicts
may supply a Boolean `"_reset"` tensor of shape `(num_envs, 1)` on the environment
device. An absent mask or an all-true mask performs the full reset described
above. An all-false mask preserves the current observation, diagnostics,
physical state, episode progress and RNG, including any pending constructor
seed; a supplied `"seed"` is ignored for that no-op. It requires an initialized
environment. Mixed masks are unsupported and raise `ValueError` before any
state or seed change, as do malformed masks. The adapter leaves caller reset
TensorDicts unchanged; TorchRL merges unselected rows from a copy, using current
output fields when omitted from the input.

Fresh runs with the same seed, actions, batch/rank topology, device, and pinned
runtime reproduce the complete multi-episode sequence. Replay is not guaranteed
across devices, batch sizes, ranks, runtime versions, or arbitrary policy RNG
setups.
The [Monte Carlo randomness contract](evaluation.md#reproducibility) is separate.

## TorchRL Normalization

Observation and reward running normalization compute population variance from
centered squared deviations around the count-weighted global batch mean, then
merge batches with the cumulative Welford update. This corrects cancellation
for large-offset inputs such as `[10000, 10001, 10002]`, whose variance is
`2/3`. Unequal distributed batch sizes use actual sample counts; empty local
batches contribute zero and globally empty updates preserve accumulated state.
Means and variances remain float32 device tensors and counts remain float64.

Policies and training loops consume simulator outputs. The simulator remains
the source of truth for transitions, constraints, costs, rewards, and KPIs.
