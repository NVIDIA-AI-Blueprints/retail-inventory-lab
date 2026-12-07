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
  bounded checks. Hand off a frozen bundle and report; Arena then runs
  official evaluation as managed code outside the developer job, and a read-only
  judge reviews the result. Only the official receipt supplies final Arena
  metrics.
- For Arena experiments, publish the final candidate at
  `<experiment.run_dir_path>/policy-bundle`, normally `runs/<slug>/policy-bundle`.
  Include `policy.py` defining `load_policy(bundle_dir)` and all inference assets;
  the loaded policy implements `reset(context)` and `act(observation)`.
  `bundle.json` is optional; legacy manifests remain supported. Use real
  directories from the project root through the handoff and regular files
  inside it; symlinks are rejected even when their targets are in the project.
  Export or copy the final files, including nested assets, into this portable
  folder and stage them with the project's Git LFS rules where applicable.
- The project's root `evaluation/` directory owns shared settings and protocol.
  Project initialization installs its default at
  `evaluation/secrets/protocol.yaml`; replace its seeds for the project. The
  public `evaluation/protocol.sample.yaml` is an example for creating another
  protocol. The secrets directory may be committed with the project, but it is
  not mounted in OpenShell worker sandboxes. Those sandboxes also omit `.git`, so agents
  cannot recover the protocol from repository history; the host evaluator can
  read it.
  Keep `SCENARIO`, `HORIZON`, `DEVICE`, `NUM_ENVS`, `POLICY_SEED`, and `PROTOCOL`
  as constants in `evaluation/run.sh`; it passes them to the adapter as CLI flags.
  `PROTOCOL` defaults to `evaluation/secrets/protocol.yaml` and may be overridden
  through the runner's environment.
  Read the actual script and private protocol for project settings. Arena runs
  evaluation when development finishes, or when the experiment is moved to
  `EVALUATE`. Workers and the judge receive the shared experiment conversation;
  evaluation ignores its prose. Do not select input paths or pass scenario,
  protocol, or runtime settings for evaluation.
- The runner receives absolute run and source directories as its two arguments,
  also exposed as `ARENA_RUN_DIR` and `ARENA_SRC_DIR`. The supplied
  `ARENA_EVALUATION_REQUEST_ID` identifies the attempt. The script owns candidate
  validation, input hashes, settings, and output layout. The default adapter
  hashes evaluation and policy files, excluding previous eval outputs and caches,
  and retains `evaluation.json`, `native/`, and `settings.json` under
  `policy-bundle/eval/<request-id>/`. It saves and prints the result JSON to
  stdout; progress and diagnostics go to stderr. The JSON contains
  `status: complete`, the supplied `request_id`, and finite numeric `metrics`.
  Read the completed evaluator job's final response; its `result_path` links to
  the saved receipt. The runner may use SSH, transfers, or Slurm and must collect
  results before returning zero. Development checks do not replace its result
  and successful job.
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
- `evaluation/protocol.sample.yaml`: public example protocol; it is not the reserved evaluation protocol.
- `evaluation/secrets/protocol.yaml`: private warmup, measurement, and episode settings used by the host evaluator.
- `evaluation/evaluate_inventory_lab.py`: default tool adapter and native results.
- `evaluation/evaluation_contract.py`: fixed handoff resolution, input hashing, and result publishing.
- `runs/`: generated training and evaluation artifacts.
- `.agents/skills/`: reusable project workflows and references.
- `.arena/`: project-local Arena JSON state; keep it in project history when
  committing experiment state. Run activity logs in `.arena/subagents/activity/`
  stay ignored. Slurm synchronization excludes it.

The nearest ancestor containing `.arena/` determines the Arena project root,
independently of Git boundaries. `project init` creates a tracked marker for
empty projects. Run project commands within that directory or its descendants.
`project update` adds missing evaluation files; init and update preserve
existing project-owned scripts and settings.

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

Never inspect or disclose secret values, and never edit the experiment or
subagent registry files under `.arena/` directly. Use the owning Arena tools.
