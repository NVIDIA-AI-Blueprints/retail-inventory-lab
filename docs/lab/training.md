# Train Policies With TorchRL

Learned policies train through TorchRL using Inventory Lab's batched environments.
The maintained MLP example exposes the actor, critic, rollout, loss, tracking,
and checkpoint flow so users and agents can modify it.

## Run the Maintained Workflow

From a [repository checkout](getting-started.md#run-a-baseline-from-a-checkout),
install the TorchRL extra:

```bash
uv sync --directory inventory-lab --extra torchrl
```

Follow the commands in the [examples guide](../../inventory-lab/examples/README.md#train-and-evaluate-an-mlp)
to train a small policy and evaluate its saved bundle. The example scripts and
caller-owned YAML inputs are the runnable source of truth. Their CPU smoke
settings validate the workflow; choose a scientific training and evaluation
budget for actual comparisons.

For a custom loop, use `make_scenario_torchrl_env` with explicit scenario,
runtime, horizon, base seed, observation, and action-decoder inputs. Use
`transform_torchrl_training_env` for configured observation/reward transforms.
See [API entry points](reference.md#public-api-entry-points).

## Checkpoints and Inference

Native MLP policy bundles use schema version 4. They save actor weights,
architecture, observation construction, normalization and clipping state,
action decoding, feature layout, and graph contract. The saved bundle owns
inference construction. Schema version 3 is rejected rather than migrated.

Loading a saved bundle restores its normalization statistics as recorded; it
does not recompute historical means or variances. Frozen inference uses those
saved statistics. If training resumes with running normalization enabled, new
samples update the restored statistics using the current centered-moment
calculation and cumulative merge.

Standalone evaluation defaults to stochastic actions; `--deterministic` selects
the actor mean. Evaluation records the bundle content digest, exploration mode,
base seed, and rank seed stride. See [policy provenance](reference.md#mlp-evaluation-provenance)
and [reproducibility](evaluation.md#reproducibility).

## Tracking

Base installations include TensorBoard. MLflow is optional:

```bash
uv sync --directory inventory-lab --extra torchrl --extra mlflow
```

Pass a separate tracking configuration to the training example. Package
consumers install `inventory-lab[torchrl,mlflow]`. If MLflow is requested without
its extra, the tracker factory warns and skips that backend.

## Episode Randomness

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

## Normalization

Observation and reward running normalization compute population variance from
centered squared deviations around the count-weighted global batch mean, then
merge batches with the cumulative Welford update. This corrects cancellation
for large-offset inputs such as `[10000, 10001, 10002]`, whose variance is
`2/3`. Unequal distributed batch sizes use actual sample counts; empty local
batches contribute zero and globally empty updates preserve accumulated state.
Means and variances remain float32 device tensors and counts remain float64.

Policies and training loops consume simulator outputs. The simulator remains
the source of truth for transitions, constraints, costs, rewards, and KPIs.
