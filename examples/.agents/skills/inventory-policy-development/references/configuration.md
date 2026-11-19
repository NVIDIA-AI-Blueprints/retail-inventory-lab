# Configuration and Common Development Operations

Paths below are relative to the `examples/` directory unless stated otherwise. This is the current layout,
not a replacement for the files: inspect the relevant YAML and installed public
schemas before changing a run, and update this reference when the catalog changes.

## Configuration Inventory

| Location | Purpose and loader |
|---|---|
| Packaged `constrained_economic_sku_classes` | The sole bundled scenario: 10 nodes, 2,000 SKUs, six shared capacity pools, weekly dispatch calendar, and three economic classes. Load with the native loader; preparation is unnecessary. |
| `configs/policies/baseline_ss.yaml` | Native untuned `(s,S)` configuration, validated by `BaselineSSPolicyConfig`; instantiate with `build_policy`. |
| `configs/training/imitation.yaml` | Development imitation recipe, read by `ImitationConfig.read` in `src/imitation/config.py`. |
| `configs/training/imitation_smoke.yaml` | Two-epoch CPU imitation smoke, two environments, eight-day episodes. Same reader. |
| `configs/training/ppo.yaml` | Development PPO recipe, read by `PPOConfig.read` in `src/ppo/config.py`. |
| `configs/training/ppo_smoke.yaml` | Two-update CPU PPO smoke plus two critic warmups, two environments, eight-day episodes. Same reader. |
| `configs/training/gnn_imitation{,_smoke}.yaml`, `configs/training/gnn_ppo{,_smoke}.yaml` | GNN recipes through the same imitation/PPO readers and commands. |
| `configs/policies/cuopt_lp.yaml`, `configs/policies/cuopt_lp_barrier.yaml` | Complete deterministic LP configurations; optional numerical extra and separate GPU solver runtime. See `src/cuopt-lp/README.md`. |

Each scenario bundle declares these inputs in `scenario.yaml`:

- `graph/`: compiled topology/action/capacity CSV files.
- `demand.yaml`: actual stochastic demand configuration.
- `lead_time.yaml`: actual stochastic lead times.
- `objective.yaml`: simulator-owned cost parameters.
- `initial_state.yaml`: initial inventory.
- `supplier.yaml`: supplier behavior.

Use the declared bundle paths and native loader, not assumptions about which
individual file is sufficient. Scenario components include the graph, native
modules, and initial inventory template. Scenario configuration owns simulator
truth; runtime resources and training choices belong to the caller.

### Recorded research experiments

The [examples index](../../../../README.md#recorded-research-experiments) lists four
retained historical experiments with their own plans, selected policy assets, and
portable entry points. They are distinct from the MLP/GNN and deterministic LP
recipes above. `research_smoke.yaml` and `research_validation_smoke.yaml` use
independent seed labels, two warmup plus two measured days. The selected
cohort/refill continuation uses `research_ppo{,_smoke}.yaml`; its actor and
checkpoint format belong to that experiment, not the shared gated-policy loaders.
Historical Arena metrics remain unchanged by new compatibility runs.

### Evaluation Protocols

All files below are under `configs/evaluation/` and use native
`EvaluationProtocol`. These examples interpret one simulation step as one day.

| File | Episodes | Seed labels | Warmup days | Measured days | Total days |
|---|---:|---|---:|---:|---:|
| `smoke.yaml` | 2 | 91001–91002 | 7 | 14 | 21 |
| `development.yaml` | 32 | 40001–40032 | 60 | 365 | 425 |
| `confirmation.yaml` | 1,000 | 80001–81000 | 60 | 365 | 425 |
| `constrained_economic_sku_classes.yaml` | 16 | 10001–10016 | 60 | 365 | 425 |
| `research_confirmation.yaml` | 1,000 | Ordered historical reserved labels | 180 | 365 | 545 |

Development checkpoint selection uses `development.yaml`. The
80001–81000 labels are reserved for final confirmation and must not select or
tune checkpoints. Preserve explicit episode labels, batch grouping, and actual
random streams for paired comparisons. The evaluation protocol does not choose
a scenario: pass the matching scenario ID separately.

## Load and Validate at the Boundary

Use native scenario loading; it resolves the catalog and validates the bundle:

```python
from inventory_lab.config import load_scenario_components

components = load_scenario_components(
    "constrained_economic_sku_classes", device="cpu"
)
```

Prefer a native file reader when one exists in the installed version. For schema
models without a file reader, parse safely and immediately validate the result:

```python
from pathlib import Path

import yaml
from inventory_lab.config import BaselineSSPolicyConfig, EvaluationProtocol
from inventory_lab.policies import build_policy

policy_config = BaselineSSPolicyConfig.model_validate(
    yaml.safe_load(Path("configs/policies/baseline_ss.yaml").read_text())
)
policy = build_policy(policy_config, components.graph)
protocol = EvaluationProtocol.model_validate(
    yaml.safe_load(Path("configs/evaluation/smoke.yaml").read_text())
)
if protocol.measurement_steps is None:
    raise ValueError("Provide explicit evaluation measurement days")
horizon = protocol.warmup_steps + protocol.measurement_steps
protocol.validate_for_execution(horizon=horizon, world_size=1)
```

The shared `common.evaluation.read_protocol` already implements the
protocol YAML-to-model boundary. Reuse it in these example entry points. Do not
write a parallel schema or a new YAML-loading framework.

Training readers are local to each experiment. Within `ppo/train.py`,
`from config import PPOConfig` resolves its neighboring `config.py`; imitation
has a different local `config.py`. Do not import an ambiguous `config` module
from another working directory or modify `sys.path`. Use the CLI from the
`examples/` directory to run an experiment:

```bash
uv run --frozen python src/imitation/train.py --config configs/training/imitation_smoke.yaml --prepare-data --output runs/my-check/data
uv run --frozen python src/imitation/train.py --config configs/training/imitation_smoke.yaml --dataset runs/my-check/data --output runs/my-check/imitation
uv run --frozen python src/ppo/train.py --config configs/training/ppo_smoke.yaml --checkpoint runs/my-check/imitation/policy.pt --output runs/my-check/ppo
```

Use fresh output paths. Validate CLI overrides through the model again; do not
mutate a validated model into an invalid state. The current training CLIs accept
`--seed`, `--device cpu|cuda`, `--world-size`, and `--catalog`; edit the training
YAML for `horizon` and batch size. There is no training `--horizon` flag.

## Runtime, Budgets, and Units

Training configs contain a required `horizon` and a native `runtime` mapping:
`device`, `num_envs` (global environment batch), and `world_size`. The default
checked-in runtime is CPU, one rank; CUDA/rank overrides are explicit.

```python
from inventory_lab.config import resolve_launcher_runtime
from inventory_lab.distributed import init_resolved_runtime

# config is the validated experiment configuration.
resolved = resolve_launcher_runtime(config.runtime)
distributed = init_resolved_runtime(resolved)
# Use resolved.device and resolved.local_num_envs for this rank.
```

Resolve launcher configuration before allocating simulator/model tensors. Use
native rank setup and distributed reductions rather than copying environment
variable parsing or all-reduce wrappers.

PPO composes `TrainingProtocol` (including `PPOTrainingParams` and actor
`OptimizerConfig`) plus a native `critic_optimizer`. Only recipe-specific
choices such as critic warmup and a fixed reward divisor remain local.
Imitation retains its custom supervised/gated-model settings; native runtime
configuration is shared. Do not force its AdamW settings into a native optimizer
schema that supports only Adam/SGD.

Distinguish these quantities in run descriptions:

- `horizon`: days per training episode; 91 for development recipes, 8 for smoke.
  Development imitation uses eight training/two validation episodes and 20
  epochs. Both model families use the same bounded CPU budgets.
- Evaluation horizon: `warmup_steps + measurement_steps`; measurement starts
  without physically resetting the episode.
- `protocol.training.total_steps`: PPO's global network transitions during actor
  updates, excluding critic warmups. Development: 1,120 = 20 updates × 2
  environments × 28 rollout steps. Smoke: 32 = 2 × 2 × 8. Both recipes add
  two critic-warmup rollouts.
- `rollout_length`: collection length per update, independent of episode horizon.
- `minibatch_size` in these gated recipes: global SKU transitions. It must be
  compatible with world size and SKU count; this is not an environment count.
- Imitation episode counts: complete teacher trajectories, with fixed disjoint
  training/validation seed groups. Training must match the dataset's horizon and
  grouping contract; it never silently regenerates teacher data.

Before launching, explicitly provide the number of days to simulate. For
training plus evaluation, state both the training episode horizon and the
warmup/measured evaluation windows. Record them with seeds and batch shape in
the evidence. Do not substitute total PPO transitions for simulated episode days.

## Evaluation and Reload

Use `policy.pt` for inference. GNN bundles require the current schema version 4;
teacher datasets require the current nested `runtime` configuration. PPO writes
training-state files used by the anchor diagnostic; no resume CLI is provided.

- `src/s-s/evaluate.py` builds the native reference policy.
- `src/imitation/evaluate.py` and `src/ppo/evaluate.py` reload an
  explicit `--checkpoint` and share native evaluation. Pass `--evaluation`,
  `--output`, and, when needed, `--scenario`, `--catalog`, `--device`, `--num-envs`.
- Shared `src/common/evaluate_policy.py` implements both learned-policy CLIs;
  `src/common/evaluation.py` uses native summaries and manifest construction.
  Its display/selection outputs require cost, fill, service, and CVaR metrics
  with mean/std aggregation; all current protocols request these. Native cost
  SD is sample SD; do not reintroduce a different formula in the examples.
- Use `python -m common.verify` for native-counter reconciliation and
  stream equality, and `python -m common.comparison` for paired cost
  and service comparisons, both through `uv run`. Comparison confidence intervals
  require at least two equally sized episode sets.

The retained PPO transition adapter provides detailed per-SKU costs and explicit
pre-reset bootstrap. The native vector environment auto-resets and returns
network reward; replacing the adapter without accounting for that changes the
recipe. Custom gated features/distributions and late-window diagnostics are
experiment logic, not substitutes for simulator truth.


## Developer Evaluation and Arena Handoff

Implementing or training a policy includes running native development evaluation
and reporting its results. Use the maintained evaluation entry points above or
`uv run python -m inventory_lab.evaluation --help` after exporting and reloading
the candidate. Select an appropriate development budget, use separate seed
labels, and write fresh outputs under `runs/<slug>/development/<run-id>/`.
Compare candidate, parent, and heuristic baseline under matched development
windows, random streams, grouping, and metric definitions. A bounded development
result must state its warmup, measured days, and episode count. Total cost is per
measured trajectory, averaged across episodes; never rank a 42-day total against
a 365-day total as evidence that one policy is better.

Official Arena evaluation is separate and follows the frozen handoff. Read the
actual `evaluation/run.sh` and `evaluation/protocol.yaml`; their settings govern
all candidates in this project. The examples currently retain the historical
180-warmup/365-measured-day protocol, 1,000 ordered reserved seed labels, CUDA,
and 32 environments. These are this project's settings, not universal skill
defaults. Keep official seeds out of development, tuning, and checkpoint
selection. Do not change shared settings or choose a per-experiment official
protocol to fit a candidate's development budget.

Record the frozen `policy_bundle` input and optional `catalog` in the development
report, along with native development results and limitations. The judge then
calls `dispatch_experiment(experiment_id=..., subagent="evaluator", inputs=...)`.
Managed developer work uses the same tool with `subagent="developer"`, `prompt`,
and optional `thread_id`; these lifecycle calls are manager/judge work.

Arena hashes the full root `evaluation/` directory and named inputs, then runs
its deterministic process. The default Lab adapter writes native artifacts and
an official generic receipt. The developer does not run the reserved official
protocol, write or replace its receipt, or finalize the experiment. Mark official
metrics pending until the successful process receipt at
`evaluation.result_path` exists. Pending official results do not replace the
required development measurements in the developer's report.
