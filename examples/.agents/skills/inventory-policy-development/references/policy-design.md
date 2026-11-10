# Policy Design

## Preserve Simulator Ownership

Import Inventory Lab's public environment, graph, configuration, evaluation,
and adapter APIs. Never reproduce demand sampling, lead-time transitions,
inventory accounting, cost equations, reward calculation, action constraints,
or KPI definitions in policy code.

Treat `env.graph` as the topology contract. Derive node roles, edges, SKU counts,
and masks from it instead of hard-coding a scenario shape. Register static graph
tensors as model buffers so device moves and serialization remain correct.

## Observations and Actions

- Explain why each observation is available at decision time and how it affects
  the hypothesis.
- Preserve batch, node, SKU, dtype, and device dimensions explicitly.
- Produce actions through the environment's declared action contract and reuse
  library transforms for bounds, masks, rounding, or projection.
- Do not hide simulator state or business rules inside an action adapter.
- Keep the inference path deterministic unless stochastic evaluation is an
  explicit part of the experiment.

## Models and Training

Start from the maintained workflows in `examples/README.md`. MLP and GNN
policies use the shared entry points under `examples/src/imitation/` and
`examples/src/ppo/`, with model implementations under `examples/src/common/`
and `examples/src/gnn/`. Change only what the hypothesis requires.

- Keep rollout hot paths tensorized; avoid per-environment Python loops and
  repeated host/device synchronization.
- Ensure actor and critic inputs match the information available at their actual
  decision points. Do not accidentally condition the critic on the sampled
  action unless the algorithm requires an action-value function.
- Keep static graph buffers out of distributed synchronization when appropriate;
  for DDP this commonly means `broadcast_buffers=False`.
- Confirm gradients reach every intended trainable component and no unintended
  simulator tensor participates in autograd.
- Record seeds and resolved configuration, but do not treat one seed as evidence
  of policy quality.

## Portable Policy Boundary

Training-state snapshots contain optimizer or RNG state for recovery or
diagnostics. The current examples retain PPO snapshots for diagnostics and
provide no resume CLI. Use the deployable `policy.pt` bundle for inference.

The bundle must contain or reconstruct the model configuration, learned state,
observation/action contract, and graph assumptions needed for inference. Test
loading it without the trainer object or in-memory training environment.
