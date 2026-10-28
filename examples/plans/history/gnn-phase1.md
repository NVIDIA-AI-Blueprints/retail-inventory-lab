# Graph neural network inventory policy

Status: approved for developer execution once the cuOpt experiment finishes or
is paused. Arena owns live lifecycle state; keep this experiment in DRAFT until
that dependency is satisfied. Implementation, compatibility, and results remain
unvalidated.

The user authorized this conditional dispatch on 2026-10-15. The dependency is
`experiment-ec822473-f044-42f7-9310-160d4cc10539`; this GNN experiment is
`experiment-8a7533b6-b093-4501-b7a2-a9bd737576ff`. Use the compute authorization in
the local `my-slurm-cluster-connection` skill and developer dispatch. No renewed
approval is needed to begin once the dependency is satisfied.

## Question and hypothesis

Can a graph actor replace the per-SKU gated MLP in the
[imitation](baseline-imitation.md) → [PPO](baseline-ppo.md) workflow and reduce
inventory cost without sacrificing service?

The desired operational goal is to outperform the native untuned `(s,S)` policy:
lower paired mean inventory cost while keeping fill and service losses no greater
than 0.5 percentage points. This is an optimization objective, not a promised
outcome. It may not be achievable with this policy family, scenario, or practical
compute budget. A well-supported negative or inconclusive result is a valid
experimental conclusion; it must not be presented as achieving the goal.

Evaluate model seeds 42 and 43 separately. Claim the operational goal is achieved
only if the paired 95% confidence interval for cost improvement against `(s,S)`
is above zero for both seeds on final confirmation and both meet the service
constraints. This measures episode uncertainty conditional on each trained model,
not uncertainty over all possible training seeds.

The architectural hypothesis is that shared route decoding and message passing
provide a useful structural bias compared with the MLP PPO control at matched
teacher-data and PPO transition budgets. Report that comparison separately:
beating `(s,S)` does not establish that the GNN is better than the MLP, and failing
to beat the MLP does not by itself mean the operational goal failed.

The parent MLP already observes all nodes and routes for each SKU. The hypothesis
concerns representation and parameter sharing, not access to previously hidden
inventory information. Start with the baseline scenario; larger networks test
scaling separately, without implying zero-shot transfer.

## What “cuGraph GNN” means here

A GNN is the learned model; cuGraph can supply GPU graph infrastructure or,
where available and supported, accelerated neural-network primitives. These are
separate experimental choices.

NVIDIA's [RAPIDS support notice](https://docs.nvidia.com/datascience/notices/rsn0041/)
states that releases of `cugraph-ops` stopped with RAPIDS 25.02 and describes removal
of its GNN convolution modules. Although PyG still documents
[CuGraphSAGEConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.CuGraphSAGEConv.html),
that page is not evidence of compatibility with this repository's environment.
The [cuGraph-PyG documentation](https://docs.rapids.ai/api/cugraph/legacy/graph_support/pyg_support/)
describes graph storage and sampling integration. Sources reviewed 2026-10-15;
the latter is explicitly a versioned legacy documentation page.

Before implementing the cuGraph backend:

1. Verify the available, supported combination of Python (this project requires
   3.13+), PyTorch, PyG, RAPIDS, CUDA, and GPU hardware. Record exact versions and
   authoritative installation references. Inspect the installed Inventory Lab
   public model/training example before choosing integration boundaries.
2. Prove imports, a tiny directed graph forward/backward pass, and backend
   serialization/reconstruction. Distinguish graph storage/sampling acceleration
   from convolution acceleration in the report.
3. Use the existing `uv` environment and `uv add` for any approved implementation's
   shared dependencies. Do not silently downgrade Python or retrofit an obsolete
   stack. This draft makes no dependency changes.
4. If no compatible accelerated convolution exists, retain that as an explicit
   limitation. A PyG GNN is a useful architecture control, but must not be reported
   as a completed cuGraph convolution experiment. cuGraph storage/sampling is a
   separate candidate only if measured workloads justify it.

For these small supply graphs, full-neighborhood propagation is the starting
point. Sampling could add overhead and change the policy's information; it is not
part of the primary comparison. No GPU speedup is assumed.

## Parent and exact mutation

The parent lives in `src/common/gated_mlp_policy/`. It flattens observable node and
route features per SKU, uses two 128-unit SiLU layers, and produces gated route
requests. The proposed first candidate replaces the actor representation and
route heads with a two-layer, width-128 graph actor. Keep the separate MLP critic,
gated probability distribution, action geometry, teacher, supervised objective,
and PPO objective unchanged.

Train a new GNN imitation parent from the same teacher dataset, then initialize
GNN PPO from that seed's qualified GNN bundle. MLP weights cannot be loaded as a
GNN initialization. Existing strict bundle loaders and config schemas do not
support this architecture yet; adding a YAML field alone will not enable it.
A graph critic is a later ablation, not part of the first mutation.

## Observation, graph, and action contracts

Let B be environments (or sampled SKU transitions), K SKUs, N physical nodes,
E physical routes, and A native eligible actions.

- Construct topology from the native compiled graph, including `edge_src`,
  `edge_dst`, `edge_sku_mask`, `action_edge`, and `action_sku`. Register graph
  tensors as buffers; retain graph identity and action ordering in the bundle.
- Use one independent supply graph per environment/SKU: node features
  `[B, K, N, F_node]` and route features `[B, K, E, F_edge]`. Message edges are
  restricted to that SKU's eligible routes. No cross-environment or cross-SKU
  messages are allowed. A PPO minibatch item remains a complete SKU graph,
  not an independently sampled node.
- Reorganize existing decision-time features: node on-hand, inbound pipeline
  totals, forecasts, and holding/lost-sales costs; route lead-time forecasts,
  order/shipping costs, priority, and eligibility. Preserve supplier-sentinel
  handling, quantity scaling, and forecast availability. Map retailer-only fields
  through native retailer indices and use explicit role/missing-field masks.
  Do not add future arrivals, realized future demand, clocks, or other-SKU state.
- Replace numeric source/destination IDs as learned scalar inputs with graph
  connectivity. Node roles are derived from the same native graph. Record this
  representation change explicitly. First reuse the parent's frozen training-only
  normalization, applied before reshaping; do not refit on evaluation data.
- Encode nodes and routes with shared projections. Use mean GraphSAGE-style
  propagation with separate upstream/downstream relations and a self contribution.
  Implement reverse edges only for information exchange: they are not physical
  shipment routes or additional actions. Use zero aggregate for isolated nodes.
  Route attributes enter the decoder initially; an edge-conditioned message
  operator is a later experiment.
- Decode each original route from source and destination embeddings plus its
  route attributes, with shared gate, quantity, and unsupported-route residual
  heads. Preserve the zero-initialized residual and quantity prior behavior.
  Return gate/quantity tensors `[B, K, E]` and the unchanged critic's `[B, K]`
  values; gather requests to `[B, A]` in native action order.
- Retain quantity standard deviation 0.1, bound multiplier 4, exploration floor
  0.005, eligibility masks, deterministic gate thresholding, and quantity means.
  Reuse the parent's distribution and native action geometry; Inventory Lab
  continues to own feasibility, transitions, rewards, and KPIs.

Two layers see a limited neighborhood, unlike the globally informed MLP. Treat
insufficient receptive field as a possible failure mode. Do not silently add
pooling, more layers, or cross-SKU capacity messages after viewing final results.

Batch disconnected graphs with tensorized index offsets, caching static adjacency
by SKU mask and batch shape where useful. Preserve SKU identity when training
shuffles SKU transitions. Avoid per-environment Python loops and graph rebuilding
inside every simulator step. Record adjacency memory as well as activation memory.

## Comparisons and budgets

| Arm | Purpose |
| --- | --- |
| Native untuned `(s,S)` | Economic/service reference and imitation teacher |
| Existing MLP imitation → MLP PPO | Direct architecture control, rerun under matched runtime |
| Graph actor imitation → graph actor PPO, MLP critic | Primary candidate |
| Same graph actor with verified cuGraph backend | Backend equivalence and performance, if compatible |

Use the same fixed teacher trajectories, labels, horizon, minibatch ordering
policy, and training seeds for the learned arms. Reuse stored raw observations
where the graph view can be reconstructed exactly; otherwise collect both views
from a single teacher rollout and prove correspondence before training.

Initial baseline budget follows the checked-in recipes:

| Setting | Proposed value |
| --- | --- |
| Training episode length | 425 simulated days |
| Teacher episodes | 64 training; 16 validation |
| Teacher seed labels | 60001–60064 training; 70001–70016 validation |
| Imitation epochs / optimizer | 2,000; existing AdamW settings |
| Training model seeds | 42 and 43 |
| Global environments | 32; same rank layout for both arms |
| PPO warmup | Two critic-only rollouts |
| PPO actor budget | 400 updates; 1,638,400 global network transitions |
| Rollout / optimization epochs | 128 steps / 4 |
| Global SKU minibatch | 10,240, subject to existing divisibility checks |
| Development evaluation | 32 episodes, labels 40001–40032 |
| Final confirmation | 1,000 episodes, labels 80001–81000 |
| Evaluation days | 60 warmup + 365 measured = 425, without reset between windows |

For the first controlled comparison, keep optimizers, discounting, GAE, reward
divisor, entropy, clipping, checkpoint cadence, and selection criteria from the
parent recipes. Match model-independent
budgets first, and report parameter count, optimization steps, wall time, peak GPU
memory, inference latency, and SKU transitions per second. Width equality does
not imply parameter-count equality. A parameter-matched MLP is a follow-up control
if capacity differences confound the result.

Qualify imitation using the existing within-1% cost fidelity and at-most-0.5-point
fill/service degradation criteria against `(s,S)`, including startup and subgroup
review. During PPO, retain the parent's development selection rules and compare
against the exact imitation parent as well as `(s,S)`. Freeze selected bundles and
hashes before confirmation. Evaluate the final GNN additionally against MLP PPO.

Preserve device class, episode grouping, rank partitioning, and actual demand and
lead-time streams for paired economic comparisons. CPU evaluation with two
environments is the existing baseline reproduction context. Use the portable
reference GNN backend there after proving GPU/backend parity. If CPU equivalence
cannot be supported, evaluate all arms in one new matched context and label that
change; historical metrics alone are not a paired control.

## Validation and decision gates

1. **Compatibility and focused checks:** prove directed aggregation semantics,
   isolated-node behavior, SKU masks, native action ordering, valid finite requests,
   no cross-graph leakage, and gradients through every intended actor component.
   Test permutation consistency while permuting topology, features, normalization,
   priors, and action mapping together. Compare reference and accelerated outputs
   and gradients using stated tolerances; inspect gate decisions near thresholds.
2. **CPU execution smoke:** eight-day teacher/training episodes, two environments,
   two imitation epochs, two critic warmups and two PPO updates. Export and reload
   in a fresh process, then evaluate two eight-day episodes with no warmup using
   `baseline_smoke.yaml`. This checks wiring, not policy quality.
3. **GPU execution smoke:** same lifecycle at intended production tensor shapes,
   including an episode reset and pre-reset value bootstrap. Validate the real
   cuGraph path if available; record failures rather than substituting a backend
   without disclosure. For distributed execution, verify parameter agreement and
   appropriate static-buffer handling.
4. **Serious baseline run:** complete both seeds' imitation qualification and PPO
   budgets and evaluate on development episodes. Continue the optimization loop
   below before freezing bundles and performing final paired comparisons. Report native mean cost, sample SD, fill, service, CVaR,
   cost components, late-window service, and retailer/SKU exceptions.
5. **Scale extension:** after baseline proof of life, independently train on
   `retail_18n_100sku_v1` and `retail_10n_2000sku_v1`. Declare scenario-specific
   budgets and disjoint selection/confirmation streams first. Existing retail
   protocols provide 16 episodes each; do not reuse those same episodes for both
   selection and confirmation. New scenario bundles require new training and
   graph-contract validation.

Benchmark warmed, synchronized inference and training separately from end-to-end
simulator throughput, recording hardware and versions. A storage-only speedup is
not a convolution speedup. If two-layer locality hurts quality, inspect evidence
and propose a depth/pooling ablation using development streams. If GPU overhead
dominates, retain the finding rather than claiming cuGraph is faster.

## Continued optimization and practical limits

Once development is dispatched, the developer should keep optimizing within this
plan until a practical limit is reached. Do not stop merely because the first
candidate fails to beat `(s,S)`, the initial budget finishes, or one promising
candidate appears. Preserve the best service-qualified candidate throughout.
This instruction governs the authorized developer work; the experiment remains
DRAFT until the cuOpt dependency above is satisfied and Arena dispatch occurs.

After a complete serious run, use development evidence to identify the next
falsifiable change. Prioritize the observed bottleneck: imitation fidelity,
receptive field, optimization stability, exploration, critic quality, or training
budget. Try one interpretable change at a time, such as depth/pooling, width,
edge-conditioned messages, a graph critic, learning rate, entropy, or a bounded
training-budget extension. Record the hypothesis and budget before each trial.
Repair correctness failures before further quality tuning. Keep simulator
semantics, available information, action validity, and evaluation criteria fixed.
Report changes in resources explicitly; a larger-budget result must not be
presented as a matched-budget architectural improvement.

Use these initial practical limits, which may be revised prospectively with a
written resource/evidence justification, never retroactively to hide failure:

- At most six substantive candidate variants after the initial controlled GNN
  recipe, counting abandoned variants in the search record. Screen on development
  data, then replicate contenders with both model seeds. Smoke and correctness
  repairs are not quality variants, but their resource use still counts.
- Before serious training, record a finite total compute or wall-time ceiling
  based on measured smoke throughput and available allocation. Include controls,
  replication, failed runs, and reserve for final evaluation. Use any explicit
  user/resource limit as the hard ceiling; do not assume unlimited resources.
- Stop for a development plateau after three consecutive completed variants fail
  to reduce the incumbent's service-qualified mean cost by at least 0.5% on paired
  development episodes. If no candidate is service-qualified, count failure to
  achieve qualification toward this plateau and document service/fidelity progress.
  The 0.5% threshold is a search stopping rule, not the final significance test.
- Stop earlier if resources are exhausted, a required backend remains unavailable
  after bounded compatibility investigation, or a demonstrated technical constraint
  prevents meaningful progress within scope. Record evidence and the next needed
  capability. A temporary interruption or a single failed run is not itself proof
  that the policy cannot improve.

Stop at the first applicable practical limit. Do not repeatedly reset the search
budget or plateau counter simply to continue. At the limit, freeze the best valid
candidate and run the reserved confirmation evaluation, even if development did
not show superiority. If no valid candidate or evaluation resources remain,
report the experiment as incomplete and state exactly what prevented confirmation.

Keep final confirmation streams untouched throughout optimization. Final results
are for reporting, not another tuning signal. Any later search requires a new
recorded phase with fresh held-out confirmation streams. Keep a trial ledger with
configuration, seeds, resource use, development cost/service, failures, incumbent,
and next decision. The final report must distinguish goal achieved, not achieved,
and inconclusive; state the stopping limit, best observed result, and limitations.
A negative finite search does not prove that outperforming `(s,S)` is impossible.

## Proposed implementation and evidence

These paths are planned deliverables, not existing executable interfaces:

- `src/gnn/`: model, graph feature view, validated config, imitation/PPO entry
  points, evaluator, checks, and README. Keep new experiment logic local; extract
  shared pieces only where this prevents meaningful duplication.
- `configs/training/gnn_imitation*.yaml` and `gnn_ppo*.yaml`: full and smoke recipes
  with explicit model/backend settings and native runtime/protocol composition.
- A distinct versioned GNN policy bundle with architecture, feature schema,
  normalization, graph/action contract, bounds/priors, weights, dependency/backend
  metadata, scenario digest, and provenance. Reconstruct runtime graph handles
  from tensors; do not serialize GPU-library objects or require the trainer.
- `runs/gnn/<run-id>/`: exact commands, resolved configurations, git/dependency
  versions, dataset and bundle hashes, seeds and stream verification, training
  curves, reload evidence, backend parity/performance checks, and native
  evaluation/comparison outputs.

Implement model-family dispatch only at the necessary trainer/evaluator/bundle
boundaries and preserve the existing MLP path. Reuse native scenario loading and
shared evaluation, verification, and comparison utilities. Do not modify the
installed simulator or duplicate its accounting. Publish measured results and
limitations in `src/gnn/README.md` once implemented.

The first implementation milestone is a portable graph actor that completes the
CPU smoke and a documented decision on compatible cuGraph support. The experiment
is complete only after serious training and matched evaluation; no result is
claimed by this draft.
