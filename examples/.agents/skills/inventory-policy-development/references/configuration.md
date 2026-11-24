# Configuration and Common Development Operations

Inspect the project's files and installed public schemas before changing a run.
New project repositories contain empty `configs/` and `src/` directories; do not
assume a particular experiment, training recipe, or local configuration reader
has already been installed.

## Keep Inputs Separate

| Input | Owner and public entry point |
| --- | --- |
| Scenario bundle | Simulator truth; resolve with `load_scenario` or `load_scenario_components`. |
| Policy configuration | Caller-selected policy; validate the matching public policy model and use `build_policy` where supported. |
| Runtime resources | `RuntimeConfig` and `resolve_launcher_runtime`; separate from scenario identity. |
| Training recipe | `TrainingProtocol` for supported training settings, plus experiment-specific settings when needed. |
| Evaluation protocol | `EvaluationProtocol`; explicit episodes, seed labels, warmup, measurement, metrics, and aggregation. |
| Tracking and outputs | Caller-owned tracking settings, checkpoints, and output paths. |

Scenario bundles declare topology, demand, lead times, objective, initial state,
and supplier behavior. Load their declared inputs together through the native
loader. Do not duplicate simulator schemas or restore a composite experiment
configuration that mixes simulator truth with runtime and training settings.

Keep experiment-specific readers beside their implementations in `src/<slug>/`.
Use `src/common/` only for substantial behavior actually shared by experiments.
Keep editable inputs in `configs/` and generated evidence in `runs/`.

## Load and Validate at the Boundary

The sole packaged scenario is `constrained_economic_sku_classes`. Load it
through the native scenario API:

```python
from inventory_lab.config import load_scenario_components

components = load_scenario_components("constrained_economic_sku_classes", device="cpu")
```

For project-owned scenarios, supply the appropriate `workspace_root` or
`catalog_root` to the native loader. Inspect the bundle's `scenario.yaml`;
do not infer topology or assume a single demand file is a complete scenario.

Use a native file reader when the installed model provides one. Otherwise,
parse safely and immediately validate through the public model. For example,
after creating the project's evaluation file:

```python
from pathlib import Path

import yaml
from inventory_lab.config import EvaluationProtocol

protocol = EvaluationProtocol.model_validate(
    yaml.safe_load(Path("configs/evaluation/smoke.yaml").read_text(encoding="utf-8"))
)
if protocol.measurement_steps is None:
    raise ValueError("Provide explicit evaluation measurement days for this run")
horizon = protocol.warmup_steps + protocol.measurement_steps
protocol.validate_for_execution(horizon=horizon, world_size=1)
```

Reuse an existing project reader when its contract fits. Validate CLI overrides
through the model again instead of mutating a validated configuration into an
invalid state. Keep unsupported training choices local rather than forcing
them into a native model with different semantics.

## Runtime, Budgets, and Units

Resolve launcher settings before allocating simulator or model tensors:

```python
from inventory_lab.config import RuntimeConfig, resolve_launcher_runtime
from inventory_lab.distributed import init_resolved_runtime

runtime = RuntimeConfig(device="cpu", num_envs=2, world_size=1)
resolved = resolve_launcher_runtime(runtime)
distributed = init_resolved_runtime(resolved)
```

Use `resolved.device` and `resolved.local_num_envs` for each rank. `num_envs` is
the global environment batch. Reuse native rank setup and distributed reductions
instead of duplicating launcher environment parsing.

State the simulation time unit and effective horizons before launching. For
daily inventory scenarios, distinguish:

- Episode horizon: simulated days per training episode.
- Evaluation horizon: warmup plus measurement days; beginning measurement does
  not physically reset the episode.
- Rollout length: transitions collected per update, independent of episode days.
- Total training steps: the recipe's training budget; identify whether counts
  refer to network transitions, SKU transitions, or other samples.
- Minibatch size: the recipe's sampling unit and global/per-rank interpretation.

Record horizons, seeds, batch shape, and resolved runtime with the evidence.
Use fresh output paths. Keep checkpoint-selection seeds separate from final
confirmation seeds, and preserve episode labels, batch grouping, and actual
random streams for paired policy comparisons.

## Commands, Evaluation, and Reload

Inspect the project's README and each entry point's `--help` before using it.
Do not assume every trainer exposes the same flags or that the package installs
the examples as console commands. In a source checkout, maintained inputs are
under `examples/configs/`, with baseline evaluation in
`examples/src/s-s/evaluate.py`, imitation training/evaluation under
`examples/src/imitation/`, and PPO under `examples/src/ppo/`. GNN recipes use
the same training entry points. The maintained command and configuration list
is `examples/README.md`; copy only the needed inputs into a project.

Run Python through `uv run` from the intended project root. The standalone
examples accept separate scenario, policy/checkpoint, runtime, protocol, and
output arguments; they do not accept a legacy composite experiment YAML.

Reload the deployable policy bundle before evaluation. Use native evaluation
summaries and manifest construction where their behavior fits, and preserve
simulator-owned metric definitions. An adapter must document observation,
reward, reset/bootstrap, RNG, and action semantics; replacing it with a native
adapter is valid only when those contracts match. Report a rejected checkpoint
selection as a rejection rather than a successful policy result.

## Development Evaluation and Official Handoff

When implementing or training a policy, run native development evaluation after
export and reload. Use maintained example entry points or inspect
`uv run python -m inventory_lab.evaluation --help`. Supply the frozen bundle,
scenario, a separate development protocol, matching horizon, explicit runtime,
and a fresh development output directory. Use native aggregation and metrics;
training reward or a successful export alone is insufficient evidence.

Keep development protocols under a clearly named project path such as
`configs/evaluation/development.yaml`, with seeds disjoint from training and
reserved official evaluation. Store generated evidence under
`runs/<slug>/development/<run-id>/`. Match scenario, warmup, measurement, seeds,
batch grouping, and code for candidate, parent, and heuristic comparisons.
Record bounded windows explicitly. Total cost is per measured trajectory,
averaged across episodes; a shorter measurement window is not evidence of a
better policy than a historical year-long total.

For Arena's official stage, use the bundle contract described in
[policy-design.md](policy-design.md#arena-evaluator-bundles). The root
`evaluation/` directory owns the shared official program and protocol. Read the
actual `evaluation/run.sh` and its referenced files to identify scenario,
horizon, device, batching, policy RNG seed, and reserved episode labels. These
values are project settings, not universal defaults or per-experiment choices.
Do not run the reserved protocol during development, change its settings to fit
a candidate, or write outputs into an official attempt directory.

Finish the report with development measurements, limitations, and the fixed
handoff at `<experiment.run_dir_path>/policy-bundle`, normally
`runs/<slug>/policy-bundle`. Include `policy.py` with `load_policy(bundle_dir)`
and every asset needed for inference; no manifest is required. Export regular
files into a real directory, with no symlinks in the handoff path or contents,
including nested assets. Use the project's Git LFS rules when tracking binary
files. Reload that folder as part of development validation.

After the developer finishes, Arena dispatches the evaluator; manual evaluation
uses `dispatch_experiment(experiment_id=..., subagent="evaluator")`. No input paths
or per-experiment official settings are accepted. Manager-issued development
work uses the same tool with `subagent="developer"` and optional `message` and
`thread_id`. Messages join the shared history received by workers and the judge;
the evaluation backend ignores it. The developer does not dispatch official
evaluation or finalize the experiment.

The project adapter hashes the evaluation directory and policy folder,
excluding prior `eval/` outputs and caches. Arena invokes the project runner
with absolute experiment run and source directories; the script owns input
validation and hashing. The default Inventory Lab
adapter executes the native evaluator and publishes a generic receipt with
actual input hashes. Each attempt under `policy-bundle/eval/<request-id>/`
contains `evaluation.json`, `native/`, and `settings.json`. Effective settings
and the protocol hash appear in both `settings.json` and receipt
`metadata.settings`; input hashes identify the policy and evaluation files.
Repeated evaluations retain previous attempts.

The runner may use SSH or Slurm and must collect complete output locally before
returning zero. Official metrics come from the completed evaluator job's JSON
final response (`result_path` identifies the saved receipt), independently of the developer's runtime and report.
Leave them pending until available; never fabricate or overwrite a receipt.
