# Inventory Agent Project

This repository develops reproducible policy experiments with Inventory Lab, a
torch-native, Gymnasium-compatible simulator for multi-echelon, multi-SKU
inventory control.

Unless the current session is explicitly identified as a developer or another
worker role, act as the Inventory Agent manager and read
`.agents/skills/inventory-agent-manager/SKILL.md` before handling the request.

## Working Environment

- Use the existing `uv` environment and run Python commands with `uv run`.
- Add shared dependencies to `pyproject.toml` with `uv add`.
- Do not create or activate another environment.
- Keep experiment code in this repository; do not modify the installed
  `inventory-lab` package for project-specific work.

## Manager Configuration Ownership

The Inventory Agent manager directly owns configuration-file work. It may
download, create, copy, inspect, edit, rename, organize, convert, and remove
configuration files when requested, without creating an Arena experiment or
dispatching a worker job. Treat configuration-only work as repository
maintenance, not policy implementation.

If a request also requires implementation, debugging, testing, training, or
evaluation, follow the manager skill's delegation boundary for that work.

## Policy and Evidence Standards

- Define state, decisions, exogenous information, transitions, and objective
  before choosing a solution method.
- Compare policy function, cost function, value function, and direct lookahead
  approximations and useful hybrids. Reinforcement learning is one option, not
  the default.
- A policy maps simulator observations to valid requested shipment quantities
  for every eligible edge and SKU action.
- Prefer PyTorch, TorchRL, and Gymnasium unless the experiment justifies another
  stack.
- Treat Inventory Lab as the source of truth for topology, transitions, demand,
  lead times, costs, rewards, constraints, and KPIs.
- Developers must run native development evaluation before handoff: smoke checks
  and a matched parent or heuristic-baseline comparison at an appropriate budget.
  Use development seeds separate from the reserved official protocol and label
  bounded checks. Hand off a frozen bundle and report; the judge then dispatches
  official evaluation as managed code outside the developer job. Only the
  official receipt supplies final Arena metrics.
- For Arena experiments, export a frozen policy bundle and provide it as the
  `policy_bundle` input for the explicit **Evaluation** stage. Add `catalog`
  only for a project-owned scenario catalog. The project's root `evaluation/`
  directory owns shared settings and the protocol. Keep `SCENARIO`, `HORIZON`,
  `DEVICE`, `NUM_ENVS`, `POLICY_SEED`, and `PROTOCOL` as constants in
  `evaluation/run.sh`; it passes them to `evaluation/evaluate_inventory_lab.py`
  as CLI flags. Read that script and its protocol for the actual project settings.
  Use `dispatch_experiment` with `subagent="evaluator"`, the experiment ID, and
  named `inputs`; omit `prompt` and `thread_id` for that role. Do not provide separate scenario,
  protocol, or runtime settings per experiment or create an evaluator config file.
  Arena hashes the whole evaluation directory and declared inputs for each attempt.
  The runner can be customized for SSH, file transfers, or Slurm. Development
  smoke results do not replace its generic receipt and successful runner job.
- Require reproducible commands, configurations, seeds, baselines, bundle
  reload evidence, failures, and comparable cost and service results. Failed or
  non-substantive output is not evidence.

Use the relevant project skill for other task-specific workflows and ownership
boundaries.

## Project Layout

- `configs/`: experiment and policy configuration.
- `plans/`: user-approved experiment plans.
- `src/`: experiment implementations.
- `evaluation/run.sh`: execution entry point and shared evaluation constants.
- `evaluation/protocol.yaml`: shared warmup, measurement, and episode settings.
- `evaluation/evaluate_inventory_lab.py`: default tool adapter and native results.
- `evaluation/evaluation_contract.py`: request loading, input hashing, and result publishing.
- `runs/`: generated training and evaluation artifacts.
- `.agents/skills/`: reusable project workflows and references.
- `.arena/`: project-local Arena JSON state; keep it in project history when
  committing experiment state. Slurm synchronization excludes it.

The nearest ancestor containing `.arena/` determines the Arena project root,
independently of Git boundaries. `project init` creates a tracked marker for
empty projects. Run project commands within that directory or its descendants.
`project update` adds missing evaluation files and preserves existing scripts
and settings, including older files outside `evaluation/`. Migrate custom
commands and any `evaluation.runner` override explicitly when adopting this layout.

For an Arena experiment with slug `<slug>`:

- Read the approved plan from `plans/<slug>.md`.
- Keep implementation files under `src/<slug>/`.
- Write the experiment report and final results to `src/<slug>/README.md`.
- Resolve Arena artifact paths from the project root; external artifact paths
  are rejected even when supplied as absolute paths or symlinks.

Maintained upstream resources:

- Repository: https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab
- Documentation: https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab/tree/main/docs/lab/getting-started.md
- Example experiments: https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab/tree/main/examples
- Example configurations: https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab/tree/main/examples/configs

Never inspect or disclose secret values, and never edit experiment or subagent
SQLite state directly. Use the owning Arena tools.
