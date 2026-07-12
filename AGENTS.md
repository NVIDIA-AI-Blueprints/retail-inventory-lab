# AGENTS.md

Guidance for coding agents working in this repository. Agents may come here to
modify the library code, or to install the library from GitHub and use it from
another project.

## Project Purpose

`inventory-lab` is a Python 3.11-3.13 package that provides a multi-echelon,
multi-SKU inventory simulator, a Gymnasium-compatible environment layer, and
Monte Carlo evaluation utilities. It is meant to be used with training
frameworks to create and evaluate novel inventory-control policies. TorchRL is
the favored training-framework integration path in this repo.

The simulator is the source of truth. Code in `inventory-lab/src/sim/` owns
state, demand, lead times, transition order, feasibility, costs, rewards, and
KPIs. Environment adapters, policies, training loops, and examples should call
into the simulator instead of duplicating simulator behavior.

**Subagent delegation is fire-and-forget.** When you dispatch a task to a subagent
(researcher or developer), it is no longer your responsibility to track its
progress. Do not poll for completion. The runtime will wake you when the job
finishes; only then should you call `get_subagent_job` to retrieve the result.

## Inventory Lab Assistant Architecture

Use **Inventory Lab Assistant** for the overall agent system and user-facing
product. Use **manager agent** for the central DeepAgents loop that coordinates
experiment work. Use **developer subagent** or **coding agent developer** for
external ACP-compatible coding agents.

The Inventory Lab Assistant coordinates experiment planning, research,
development, evaluation, reporting, and self-improvement. It is organized around
frontends, a manager agent loop, services, registries, and external subagents:

- Frontends include ACP, TUI, and eventually Web. VS Code and ACPx connect
  through the ACP frontend.
- The manager agent loop is implemented with DeepAgents. It interacts with the
  user, writes and updates experiment plans, coordinates subagents, evaluates
  evidence, and writes final experiment reports.
- The sub-agent service manages external workers from spawn to termination. It
  supports AIQ API researchers and ACP stdio developer agents such as Codex,
  Claude, dcode, Cursor, OpenCode, or similar tools.
- The sub-agent registry persists execution-oriented state: job identifiers,
  status, backend type, launch metadata, task context, process or API handles,
  and returned results.
- The experiment service owns active and historical experiment state. It records
  lifecycle status, parentage, plan paths, research and developer job links,
  source directories, run directories, and report paths.
- The experiment registry persists experiment-oriented state. The manager agent
  should read and write experiment state through the experiment service rather
  than bypassing that service boundary.

The assistant is designed to be self-evolving. It may capture reusable lessons
from completed experiments, failures, tool usage, and user feedback as durable
skills under `agent/src/skills/`. Treat persistent skills as reusable agent
knowledge that can be created, refined, and reused across future tasks.

For the detailed target architecture, read
`docs/inventory_lab_assistant_architecture.md`.

## Agent Experiment Process

The Inventory Lab Assistant runs policy discovery experiments as stateful
records. Each experiment moves through this lifecycle:

```text
DRAFT -> RESEARCH -> DEVELOP -> EVALUATE -> SUCCESS or FAIL
```

Evaluation can also send the experiment back to `DEVELOP` with an updated plan,
or back to `RESEARCH` when more research is needed.

Each experiment record tracks:

- `id`: stable experiment identifier.
- `name`: human-readable experiment name.
- `status`: current lifecycle status.
- `parent_id`: optional parent experiment for forks or follow-up runs.
- `researcher_jobs`: research tasks that informed the plan.
- `developer_job`: current or most recent implementation task.
- `plan_md_path`: Markdown plan for the experiment.
- `src_dir_path`: source directory containing experiment code.
- `run_dir_path`: run directory containing generated outputs.
- `report_md_path`: final lab report markdown path.

Operational rules for assistant-managed experiments:

- `DRAFT` starts with user and manager-agent planning. The draft plan records
  goal, constraints, approach, evaluation criteria, expected artifacts, and open
  questions. A draft should not claim implementation or evaluation progress.
- When the draft is ready, the manager registers the experiment, assigns an
  identifier and name, records artifact paths, and dispatches researcher
  subagents.
- `RESEARCH` gathers information needed to make the plan credible. Save
  researcher reports to disk and update `plan.md` before moving to development
  or dispatching more research.
- `DEVELOP` dispatches the developer subagent. Track the execution thread, last
  run, job status, and result so the manager can resume or audit the work.
- `EVALUATE` answers whether the goal is met using simulator behavior,
  repository workflows, metrics, and artifacts as the source of truth.
- `SUCCESS` and `FAIL` are both terminal completed states. Both produce a final
  lab report describing the goal, plan, research context, implementation,
  evaluation evidence, result, and follow-up work.
- When the final report is written, remove `plan.md`.

For the detailed process, read `docs/agent_experiment_process.md`.

## Install From GitHub

For package consumers, install directly from GitHub:

```bash
python -m pip install "inventory-lab @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git"
```

Install the TorchRL extra when using TorchRL training or evaluation paths:

```bash
python -m pip install "inventory-lab[torchrl] @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git"
```

## Skills For Library Consumers

Users who install `inventory-lab` from GitHub and want an agent to build
inventory-policy experiments should also install the portable skills in
`skills/` into their agent harness's skill directory. Start with
`skills/inventory-policy-discovery`, which routes to the supporting Slurm,
debugging, experiment-status, and sequential-decision skills as needed.

Developers working inside this repository do not need to install these skills.
They are consumer-facing helpers for agentic use of the Python library, not a
required local-development dependency.

## Local Development Commands

Use `uv` for work inside this repo:

```bash
uv python install 3.11
uv sync --directory inventory-lab --extra dev
uv sync --directory inventory-lab --extra dev --extra torchrl
uv run --directory inventory-lab python -c "import inventory_lab; print(inventory_lab.__version__)"
```

Both workspace packages are tested on Python 3.11 through 3.13.

Run checks before finishing code changes:

```bash
uv run --directory inventory-lab python -m ruff check src tests examples
uv run --directory inventory-lab python -m mypy src
uv run --directory inventory-lab python -m pytest
```

For testing strategy, validation tiers, and simulator acceptance guidance, read
`tests/README.md`.

Useful focused checks:

```bash
uv run --directory inventory-lab python -m pytest tests/unit -q
uv run --directory inventory-lab python -m pytest tests/unit/test_vec_env.py -q
uv run --directory inventory-lab python -m pytest --collect-only -q
```

Run examples from the repository root:

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/ss_eval

uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir runs/mlp_demo
```

GPU, multi-GPU, multi-node, performance, and live-service tests require the
matching runtime and may be expensive. Do not run those broad checks unless the
task calls for them or the environment clearly supports them.

## `src/**` Layout

- `inventory-lab/src/` is the importable package root for the library project. Public convenience
  exports live here, and shared package modules should stay under this tree.
- `inventory-lab/src/config/` contains validated configuration models for
  experiments, simulator settings, policies, costs, demand, lead times,
  training, tracking, and runtime compute.
- `inventory-lab/src/sim/` contains the simulator core and should remain the
  source of truth for inventory state, transitions, stochastic processes,
  feasibility, costs, rewards, and KPIs.
- `inventory-lab/src/graph/` compiles network structure inputs into the graph
  representation consumed by the simulator and environments.
- `inventory-lab/src/envs/` contains Gym/vector and TorchRL environment
  adapters. These should stay thin and delegate simulator semantics to
  `sim/`.
- `inventory-lab/src/evaluation/` owns Monte Carlo evaluation, evaluation
  runners, manifests, and report/artifact generation.
- `inventory-lab/src/training/` contains reusable training utilities such as
  networks, normalization, and policy adapters.
- `inventory-lab/src/tracking/` provides TensorBoard, MLflow, TorchRL, and
  composite tracking integrations.

## `examples/**` Layout

- `examples/` contains supported user-facing workflows. Keep these scripts
  readable and copyable rather than hiding behavior behind a custom CLI.
- `examples/ss/` is the config-defined heuristic `(s, S)` policy path. Use it
  for quick Monte Carlo evaluation without neural-network training.
- `examples/mlp/` is the TorchRL-native PPO training and evaluation path. It
  keeps the actor, critic, rollout, loss, tracking, checkpoint, and inference
  flow visible for users and agents to modify.
- `examples/mlp/policy/` contains the example policy implementation and bundle
  format for the MLP workflow. Move reusable library behavior into
  `inventory-lab/src/` when it becomes shared.

## Contributing Process

- Make changes on a dedicated branch or fork. Keep each branch scoped to one
  coherent change so the pull request is easy to review.
- Add or update tests when changing behavior. At minimum, cover new simulator,
  config, environment, evaluation, tracking, training, agent, or CLI behavior
  with focused tests.
- Run the relevant local checks before opening a pull request. Prefer focused
  checks while iterating, then run the package-level lint, type-check, and test
  commands for the code you changed.
- Ensure all tests pass locally or clearly document any checks that could not be
  run and why.
- Open a pull request against `main` with a concise summary of the change, the
  validation commands that passed, and any remaining risks or follow-up work.
  The pull request title and description will be used to create the squashed
  commit message, so write them as durable project history.

## Working Rules

- Keep changes scoped to the task and follow the existing module boundaries.
- Prefer existing patterns and helper APIs over new abstractions or
  dependencies.
- Add or update tests when changing behavior, especially simulator semantics,
  config validation, environment adapters, evaluation, tracking, or training.
- Keep simulator semantics in `inventory-lab/src/sim/`; do not reimplement
  costs, rewards, feasibility, transition order, demand, lead times, or KPI
  accumulation in examples or adapters.
- Keep workflows config-backed. Experiment YAML should own simulator scale,
  devices, seeds, policy settings, PPO/runtime settings, and tracking backend
  selection.
- Keep hot-path rollout logic tensorized on the selected device. Avoid `.cpu()`,
  `.numpy()`, `.tolist()`, and `.item()` inside per-step or per-environment
  loops.
- In distributed runs, rank 0 should own user-facing output, filesystem writes,
  TensorBoard writes, and MLflow writes unless an existing helper says
  otherwise.
- Do not edit generated benchmark outputs or large result artifacts unless the
  task explicitly asks for that.
- Update documentation when a public command, config shape, example workflow, or
  library API changes.
