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

### Arena Evaluator Bundles

The installed Inventory Lab evaluation adapter accepts a directory with a `bundle.json` manifest,
an entrypoint Python module, and all files needed for inference. Keep training
checkpoints separate from this deployable artifact. The manifest uses
`format: staged-policy-v1`, `adapter: child`, a relative `entrypoint` path, and
a `files` mapping from relative paths to lowercase SHA-256 digests. Include the
entrypoint, local support modules, weights, and configuration in `files`; do not
include `bundle.json` itself. Extra files and symlinks are rejected. Use the
installed `PolicyBundleManifest` and `verify_policy_bundle` APIs to validate
the exported directory before declaring it as the `policy_bundle` evaluation input.

The entrypoint defines `load_policy(directory)` and returns an object with
`reset(context)` and `act(observation)` methods; `close()` is optional. Loading
must reconstruct inference state without the training process. Each rollout
group loads a fresh instance, so policies may own noncopyable solver resources.
Read the installed public bundle API for the current observation and context
contracts. Context includes a copied graph, action count, environment batch,
device, and observation contract identifier. Actions must be finite,
nonnegative `torch.float32` requests of shape `(batch, num_actions)` on the
simulator device.

Bundle hashes identify evaluated contents; loading a bundle executes local
Python code. Verification does not provide an operating-system sandbox.
