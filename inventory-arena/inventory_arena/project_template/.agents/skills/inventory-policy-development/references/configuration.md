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

For Arena's explicit evaluation stage, export the directory contract described
in [policy-design.md](policy-design.md#arena-evaluator-bundles). The root
`evaluation/` directory owns settings shared across experiments. Keep them as
constants in `evaluation/run.sh`, which passes them to the Lab adapter as CLI flags:

```bash
SCENARIO="constrained_economic_sku_classes"
HORIZON=455
DEVICE="cpu"
NUM_ENVS=1
POLICY_SEED=0
PROTOCOL="evaluation/protocol.yaml"
```

The installed protocol uses 90 warmup days and 365 measurement days. All
experiments in the project use these same settings and protocol. Do not create
a separate evaluator config or pass scenario, protocol, or runtime settings per
experiment. Record the candidate's named input paths in the developer's report:

```json
{
  "inputs": {
    "policy_bundle": "runs/candidate/bundle"
  }
}
```

Add an input named `catalog` for a project-owned scenario catalog directory.
Arena hashes the whole evaluation directory and declared inputs without
interpreting their schemas. `evaluation/evaluate_inventory_lab.py` invokes the
native CLI, whose separate inputs can also be used for development checks:

```bash
uv run python -m inventory_lab.evaluation \
  --bundle runs/candidate/bundle \
  --scenario constrained_economic_sku_classes \
  --protocol evaluation/protocol.yaml \
  --horizon 455 \
  --device cpu \
  --num-envs 1 \
  --policy-seed 0 \
  --output runs/candidate/evaluation
```

Add `--catalog` for a project-owned scenario catalog. The adapter writes native
results under the attempt's `native/` directory, then publishes the generic
`evaluation.json` receipt with actual input hashes and native metrics. Customize
`evaluation/run.sh` for SSH, transfers, or Slurm; it must collect the
complete output locally before returning zero. No evaluator agent constructs
or executes the command.
Do not manually fabricate or overwrite a receipt to complete an experiment.
Development checks can run the CLI directly when authorized, but Arena
finalization uses the receipt from its explicit evaluation process.
