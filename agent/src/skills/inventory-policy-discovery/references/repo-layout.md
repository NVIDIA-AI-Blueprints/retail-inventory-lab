# Repo Layout

## Top-Level Structure

Use this shape unless the user changes direction:

```text
configs/
  experiments/
  simulator/
  training/
  evaluation/
  runtime/
  networks/
  demand/
  lead_times/
  costs/
  policies/
src/
  <experiment_name>/
    README.md
    train.py
    evaluate.py
    ppo.py
    POLICY_NOTE.md
    policy/
      __init__.py
      model.py
      observations.py
      policy.py
      bundle.py
runs/
scripts/
  slurm/
```

## Configs

Copy needed upstream configs into this repo and simplify names. For example,
prefer names like:

```text
configs/experiments/ts1.yaml
configs/simulator/ts1.yaml
configs/training/ppo_ts1.yaml
configs/evaluation/monte_carlo.yaml
configs/runtime/compute.yaml
```

Preserve the upstream config relationships and semantics, but remove noisy
filename fragments when copying. Start with upstream hyperparameters; tune them
after model, policy, train, and evaluate paths work.

TS1 (`test_structure_1`) is the default serious target. Copy its network folder
and companion demand, lead-time, cost, simulator, policy, training, evaluation,
runtime, and experiment configs when needed.

## Experiments

Create local experiments under `src/<experiment_name>/` with underscores.

Keep each folder close to the matching upstream example layout. For a TorchRL
policy experiment, this usually means:

```text
src/gnn_policy/
  README.md
  train.py
  evaluate.py
  ppo.py
  POLICY_NOTE.md
  policy/
    __init__.py
    model.py
    observations.py
    policy.py
    bundle.py
```

The experiment folder owns model architecture, policy adapter, training loop,
evaluation entry point, checkpoint or bundle format, and experiment-specific
helpers. The `inventory_lab` package owns simulator semantics.

Each experiment folder should include a `README.md` experiment card. Keep it
human-facing and concise: summary, model structure, training method, real-world
implications, and key results after proof-of-life or serious runs. Use
`POLICY_NOTE.md` only for extra notes that would make the README too detailed.

The current first local example is:

```text
src/topology_aware_order_up_to/
```

Use it as the concrete reference for an upstream-shaped TorchRL PPO example
that differs from the upstream MLP model while preserving the same
train/evaluate/bundle surface.

## Copying Code

Allowed:

- Copy useful code from `inventory-lab/examples` into `src/<experiment_name>/`.
- Adapt copied example code to the new policy family.
- Keep script-style entry points when that matches the upstream examples.

Avoid:

- Copying library internals from `inventory_lab`.
- Reimplementing simulator transition order, costs, rewards, feasibility,
  allocation, demand, or lead times.
- Hiding major experiment behavior behind a custom CLI before the experiment is
  stable.
- Adding training-config fields that the current upstream Pydantic schema will
  reject. If upstream only accepts `policy.family: mlp`, keep YAML compatible
  and record the real policy family in code, bundle metadata, and run metadata.

## Artifacts

Keep run artifacts under `runs/<experiment_name>/<run_id>/` and gitignore them.
Each run should preserve its launch script, even for local runs.

Promote reusable, tuned Slurm scripts to `scripts/slurm/` only after they become
general enough to maintain.
