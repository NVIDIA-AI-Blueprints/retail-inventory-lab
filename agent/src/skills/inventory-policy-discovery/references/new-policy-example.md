# Adding A New Policy Example

Use this when the user asks for a new candidate `inventory-lab` example or a
new local policy model under `src/`.

## First Pass

1. Read `PLAN.md`, then inspect upstream `inventory-lab/examples/README.md` and
   the closest example folder.
2. Run `git status --short --branch`. If on `main` or another shared branch,
   create a feature branch before editing files unless the user explicitly asks
   otherwise.
3. Pick the policy class explicitly: policy function approximation, cost
   function approximation, value function approximation, direct lookahead, or a
   hybrid.
4. Write the experiment folder under `src/<experiment_name>/` with the upstream
   script shape: `train.py`, `evaluate.py`, `ppo.py` when using TorchRL PPO,
   `policy/model.py`, `policy/policy.py`, `policy/bundle.py`, a `README.md`
   experiment card, and a short `POLICY_NOTE.md` if extra policy notes are
   useful.
5. Copy needed upstream configs into top-level `configs/` and simplify names.
   Add both a serious TS1 experiment and a small CPU smoke experiment.
6. Keep YAML compatible with the current upstream config schema. If the schema
   only accepts `policy.family: mlp`, do not invent a new YAML family field.
   Record the actual policy family in code, bundle metadata, tracker metadata,
   and the policy note.
7. Commit the coherent implementation/config/docs checkpoint before moving from
   implementation into smoke tests. Commit again after local smoke passes.

## Implementation Contract

- Use public `inventory_lab` APIs for config loading, env construction,
  observation building, action decoding, distributed helpers, tracking, and
  evaluation.
- The experiment folder `README.md` should serve as an experiment card with
  four sections: summary, model structure, training method, and real-world
  implications. Include key result numbers once a serious run has completed.
  If research motivated the candidate, include a short research-basis paragraph
  with Markdown links to the sources.
- Use `env.graph` for topology-aware models. Treat graph fields such as
  `action_edge`, `action_sku`, `edge_src`, `edge_dst`, `lane_types`,
  `retailer_mask`, and `supplier_mask` as the topology contract.
- Do not move transition, demand, lead-time, cost, reward, rationing,
  feasibility, or allocation semantics into the example.
- Make policy bundles self-contained enough for evaluation. Save model config,
  observation config, action config, needed graph tensors, actor state, and any
  observation transform state.
- Keep TorchRL Trainer checkpoints separate from policy bundles. If the example
  supports resume, load full trainer checkpoints via `trainer.load_from_file(...)`;
  do not use policy bundles to resume training. For DDP examples, make the resume
  path rank-aware so each rank loads its matching rank-local checkpoint.
- Keep tensor work on the selected device in rollout/update hot paths. CPU
  conversion is acceptable for checkpoint export, final reports, and logging.
- If a shared actor/value module has an action-conditioned actor head, keep the
  value-only path separate from the actor path. TorchRL advantage computation
  may evaluate the value net over an entire rollout at once; expanding that
  rollout across every action can create enormous tensors and OOM even when
  per-step actor rollout fits.
- For topology-aware DDP models with static graph buffers used as embedding or
  indexing tensors, set `broadcast_buffers=False` when wrapping with
  `DistributedDataParallel`. The graph buffers are constant, and repeated DDP
  buffer broadcasts between PPO forward passes can change tensor version
  counters before backward.

## Proof-Of-Life Ladder

Run the cheapest checks first:

```bash
python3 -m compileall -q src/<experiment_name>
```

Then run compute discovery from `references/running-code.md`. If local CUDA is
not available, continue with CPU smoke locally and use Slurm for GPU/full runs.

In a Python 3.11 environment with dependencies installed:

```bash
uv run --python 3.11 --extra torchrl python -c "from inventory_lab.config.experiment import load_experiment; load_experiment('configs/experiments/<smoke>.yaml')"
```

```bash
uv run --python 3.11 --extra torchrl python src/<experiment_name>/train.py \
  --experiment configs/experiments/<smoke>.yaml \
  --output-dir runs/<experiment_name>/smoke
```

```bash
uv run --python 3.11 --extra torchrl python src/<experiment_name>/evaluate.py \
  --experiment configs/experiments/<smoke>.yaml \
  --checkpoint runs/<experiment_name>/smoke/<policy_bundle>.pt \
  --output-dir artifacts/<experiment_name>_smoke_eval \
  --deterministic \
  --num-envs 4
```

Only after local CPU smoke and a one-GPU Slurm smoke pass should an agent run
serious TS1 training when local NVIDIA compute is absent.

For topology-aware models or other policies whose memory behavior changes at
full TS1 shape, add a short full-shape launch check before a long run. Keep the
serious simulator shape, distributed GPU count, rollout length, minibatch size,
and update epochs, but set `total_steps` to exactly one rollout/update. This
catches OOMs and DDP-only failures without spending a long allocation.

After smoke passes, run a full-size experiment and compare it to the `(s, S)`
baseline under the same scenario/evaluation setup. If the result is worse than
the baseline, return to implementation or research instead of moving into broad
hyperparameter tuning.

## Current Concrete Pattern

`src/topology_aware_order_up_to/` is the first local candidate example. It starts
from upstream `examples/mlp` but replaces the plain MLP actor with an
action-conditioned head:

- a shared global observation backbone;
- source node, destination node, SKU, and lane-type embeddings for each action;
- destination inventory, inbound pipeline, inventory-position proxy, and time
  features gathered from the flat observation for each action;
- an order-up-to-style action mean computed as learned target signal minus the
  current inventory-position proxy;
- the same TorchRL PPO trainer, evaluation runner, and self-contained bundle
  pattern as upstream.

Use this example as the starting template for another topology-aware neural
policy. For a non-neural heuristic, start from upstream `examples/ss` instead.
