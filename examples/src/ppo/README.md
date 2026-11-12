# PPO training

## Abstract

This maintained workflow demonstrates policy execution on the packaged constrained retail scenario. Bounded checks establish API, artifact, and execution compatibility; this workflow does not claim a measured policy-quality improvement.

## Method

PPO starts from an explicit imitation checkpoint and optimizes its gated
per-SKU policy through native simulator rollouts. Run from `examples/` after
completing the [imitation smoke workflow](../imitation/README.md):

```bash
uv run --frozen python src/ppo/train.py --config configs/training/ppo_smoke.yaml --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-smoke
uv run --frozen python src/ppo/evaluate.py --checkpoint runs/ppo-smoke/policy.pt --evaluation configs/evaluation/smoke.yaml --output runs/ppo-eval
uv run --frozen python src/ppo/check.py --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-checks
```

For development training, pair `ppo.yaml` with a checkpoint from the matching
non-smoke imitation recipe. See the shared [budgets, limitations and evaluation
protocols](../../README.md#train-and-reload-a-policy).

TorchRL owns rollout collection (`Collector`), advantage estimation
(`generalized_advantage_estimate`) and the clipped policy/value loss
(`ClipPPOLoss`). The examples environment installs `inventory-lab[torchrl]`.
The MLP and GNN families share this training path.

`SKUTrainingEnv` in `collection.py` is a thin TorchRL `EnvBase` around native
simulator calls. This recipe requires detailed per-SKU rewards and a final
observation before reset; the general `InventoryTorchRLEnv` adapter exposes a
network-wide reward and autoresets. Simulator transitions, feasibility and costs
remain owned by Inventory Lab. Cutoffs are `truncated`, not `terminated`, so GAE
bootstraps from the final value while stopping its trace across resets. A single
collector stays alive across updates and sees the current model parameters.

Policy inference, PyG message passing, rollout storage, GAE and PPO losses stay
on the configured device. The training batch shares one administrative cutoff;
`maybe_reset` uses that known clock and asynchronously verifies native done flags,
avoiding a CUDA scalar read on every step. Explicit partial resets are rejected.
Final observations use a critic-only forward, including for GNN policies. Setup,
episode resets, logging and checkpointing can still synchronize with the host.

Gradient clipping uses PyTorch's device-side norm/clipping operations followed by
an asynchronous finite-norm assertion before optimizer updates. The optional
anchor resolves its static route mask to integer indices once at initialization.
Rank zero copies packed logging metrics to the CPU once per update.
Distribution scales and advantage counts are created directly on the device,
avoiding implicit scalar CPU-to-CUDA copies inside library constructors.

`kl_check_interval` controls the deliberate host synchronization needed for KL
early stopping. Its default is `1`, preserving checks on every actor minibatch;
the packaged recipes use `4`. Checks run on the first minibatch and every four
minibatches thereafter, plus the last minibatch of each epoch, with a global mean
across ranks (for eight minibatches, this means batches 1, 5 and 8).
Unchecked batches can take additional optimizer steps beyond the KL threshold,
so increasing this interval changes training behavior. Critic warmup skips KL
checks. Use `1` when reproducing the original stopping cadence.

Run focused training-control and CUDA checks with an imitation checkpoint:

```bash
uv run --frozen python src/ppo/check_training.py --config configs/training/ppo_smoke.yaml --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-training-checks
uv run --frozen python src/ppo/check_cuda.py --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-cuda-checks.json
uv run --frozen python src/ppo/check_cuda.py --checkpoint runs/gnn-imitation-smoke/policy.pt --output runs/gnn-ppo-cuda-checks.json
```

The CUDA check exercises warmed collection, GAE, loss/backward, gradient clipping,
an optimizer step, and the MLP anchor. It rejects CUDA scalar reads, dynamic
`nonzero` indexing and device-to-host copies, and enables PyTorch's synchronization
debug mode. It excludes setup, episode resets, scheduled KL decisions, logging,
checkpointing and distributed collectives; it is a regression check, not a
throughput benchmark or a guarantee that every possible synchronization is detected.

`actor.py` adapts the gated policy to `ProbabilisticActor`. PPO retains gate and
pre-sigmoid latent samples and clips one joint likelihood ratio per SKU. The
fixed quantity decoder's Jacobian cancels in that ratio, so training uses latent
densities without inverting rounded shipments. Closed gates have zero latent
atoms. Gate-only entropy, pooled distributed advantage RMS, critic warmup and
the optional imitation anchor remain explicit recipe choices. `ClipPPOLoss`
uses `functional=False` so gradients flow through the existing DDP forward.

The focused check compares loss and gradients across both clipping thresholds,
checks decoder-ratio equivalence and critic warmup, and verifies final-state
bootstrapping across resets. Training metadata records the TorchRL version and
latent likelihood convention. Loaders require the current MLP bundle schema or
GNN schema version 4 and the matching scenario identity. Rerun training to obtain
results for this backend; older training curves do not establish parity.

The optional anchor has a focused CPU check using the current unanchored smoke
run as its reference:

```bash
uv run --frozen python src/ppo/check_anchor.py --config configs/training/ppo_smoke.yaml --checkpoint runs/imitation-smoke/policy.pt --before runs/ppo-smoke --output runs/ppo-anchor-checks
```

## Results (KPIs)

| Evidence | Result | Interpretation |
|---|---|---|
| Native cost, fill, service, SD and CVaR | Written to each evaluation's `metrics.json` | Depends on the selected policy and protocol |
| Committed policy-quality comparison | Unavailable for this workflow | See the separately recorded research experiments in the examples index |

Use a fresh output directory for validation. A completed smoke run demonstrates compatibility only; its short horizon is not comparable to the historical 365-day measurements.

## Learnings

Keep policy inputs, artifact identity, and evaluation grouping consistent. Diagnostic or training outputs alone do not establish policy quality.

## Conclusions

Use this workflow as an executable starting point. Evaluate under a declared research protocol before drawing cost or service conclusions.

## References

- [Supported commands, protocols, and experiment reports](../../README.md).
- [Report-writing guidance](../../.agents/skills/inventory-policy-development/references/experiment-report.md).
