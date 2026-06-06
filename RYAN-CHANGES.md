# Ryan Changes

Inventory Lab is now a smaller simulation lab:

- core library: torch-native simulator, config, Gym/Gymnasium envs, TorchRL env adapter, evaluation, tracking
- examples: policy design, training loops, inference wrappers, and experiments
- TorchRL: collectors, PPO pieces, TensorDict APIs, actors, losses, and trainer machinery

The big change is the clean break. Inventory Lab should not recreate a full RL
framework. It should expose a fast, correct inventory-control simulator through
standard APIs, then let TorchRL and copyable examples handle policy/training
work.

## Why

This makes the project easier for agents to use as a lab:

- enter through `make_vec_env(...)` or `make_torchrl_env(...)`
- trust `sim/` as the source of MDP truth
- copy an example policy instead of learning an in-core policy system
- use TorchRL instead of custom RL infrastructure
- keep wrappers thin so they do not redefine simulator semantics

## Current Shape

- `config/`: validated scenario and run config
- `graph/`: compiled network structure
- `sim/`: state, transition, demand, lead times, costs, KPIs
- `envs/`: Gym/Gymnasium and TorchRL environment boundaries
- `evaluation/`: Monte Carlo evaluation and reporting
- `tracking/`: tracking/logging adapters
- `training/`: small shared helpers, not a trainer framework
- `examples/`: `(s, S)`, MLP, native TorchRL MLP, visibility MLP, aggregated observation, GNN

## Follow-Up

- keep trimming config fields that are implementation details
- build skills for agentic interaction
- add new policy ideas as examples 
- bring back dashboard/discovery tools separate from the simulator/env core
