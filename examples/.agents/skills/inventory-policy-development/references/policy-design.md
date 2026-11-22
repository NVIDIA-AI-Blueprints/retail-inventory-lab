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

Publish the final candidate at `<experiment.run_dir_path>/policy-bundle`, normally
`runs/<slug>/policy-bundle`. Include a `policy.py` entry point and all weights,
configuration, and local modules needed for inference. Keep training recovery
checkpoints separate. A `bundle.json` manifest is optional; existing
`staged-policy-v1` manifests remain supported. Inspect the installed public
bundle API when retaining a legacy manifest rather than inventing its fields.

`policy.py` defines `load_policy(bundle_dir)` and returns an object with
`reset(context)` and `act(observation)` methods; `close()` is optional. Loading
must reconstruct inference state without the training process. Each rollout
group loads a fresh instance, so policies may own noncopyable solver resources.
Read the installed public bundle API for the current observation and context
contracts. Context includes a copied graph, action count, environment batch,
device, and observation contract identifier. Actions must be finite,
nonnegative `torch.float32` requests of shape `(batch, num_actions)` on the
simulator device. Test export and reload before completing development.

The handoff must be a real directory containing only regular files and real
subdirectories. Symlinks are rejected in its project-relative path and contents,
including links to other files inside the project. Export or copy the selected
candidate into this folder, materializing every nested linked asset before
handoff. Keep generated evaluation output separate from inference inputs.

Stage the actual exported files with Git and the project's Git LFS rules for
binary assets. Git records a symlink's target path, not its target contents;
Git attributes cannot change that behavior. Preserve prior `eval/` results when
refreshing the candidate, and reload the exported folder to verify portability.

The default project adapter hashes the evaluator directory and candidate files, excluding
`policy-bundle/eval/`, cache directories, and Python
bytecode. Do not modify the candidate while evaluation is queued or running.
Each official attempt retains its receipt and evidence under
`policy-bundle/eval/<request-id>/`; preserve older attempts when updating policy
assets. Historical receipts from older linked handoffs remain pinned to their
persisted canonical paths and remain locatable; new handoffs cannot be links.
Loading a policy executes local Python code; hash verification does not provide
an operating-system sandbox.
