# Ryan Changes

Cleaned this up to foreground the simulator contract, vector environment, and
copyable example workflows. The goal is to make the library easier for a
coding agent to understand, modify, and extend: stable simulator/config core,
clear env API, and policy-family example folders.

Soul: Inventory Lab should provide an effective torch-native simulation
environment plus a small set of copyable reference workflows. Policy models and
training approaches should be modular and easy to inspect in examples.

## Biggest Changes

The library owns stable simulator infrastructure and gym environments.
Policy implementations, policy model architectures, and RL training loops should stay modular and example-owned.

- Removed training bits in favor of TorchRL
- Moved policies out of core lib to allow experimenting
- Elevated Gymnasium API as entry point for agents

## File Layout

- benchmarking -> lazily updated, likely broken
- configs -> lazily updated, likely broken
- docs -> lazily updated, likely broken
- examples -> new set of experiments for agents
- scripts -> unchanged
- src/inventory_lab
  - config -> unchanged
  - dashboard -> removed for now
  - discovery -> removed for now
  - envs -> retained, added TorchML wrapper
  - evaluation -> unchanged
  - graph -> unchanged
  - policies -> removed, logic moved to examples
  - researcher_ui -> removed for now
  - sim -> unchanged
  - tracking -> unchanged
  - training -> removed, TorchML favored instead
  - tuning -> removed for now
  - distributed.py -> unchanged
  - cli.py/run.py -> removed, logic moved to examples
- tests -> lazily updated, likely broken

## Changed

- Centered the public API around explicit batched env factories:
  `make_vec_env(...)` and `make_torchrl_env(...)`.
- Added a TorchRL adapter path for users who want TensorDict/TorchRL training
  without changing simulator semantics.

## Added

- Examples for GNN, visibility-constrained MLP, and aggregated observations.
- MLP, visibility-constrained MLP, aggregated-observation, and GNN training
  examples that use TorchRL's PPO pieces instead of the built-in InventoryLab
  trainer.

## Follow-Up

After this first cleanup pass, revisit hyperparameter tuning. Right now tuning
is still mostly PPO/MLP-specific; we should look at making it generic enough to
support the example families too: `ss`, `mlp`, `mlp_visibility`,
`aggregated_observation`, and `gnn`.

Bring the dashboard back in a later pass, with the same goal of keeping it easy
to understand and clearly separated from the Gym/env core.
