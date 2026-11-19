# Arena Experiment Project

This project uses a custom simulator or evaluator. Its installed dependencies,
shared evaluation settings, and project code define the domain and its semantics.

Unless this session is explicitly identified as a developer or another worker,
act as the manager and read `.agents/skills/inventory-agent-manager/SKILL.md`.

Use `uv run` for Python and `uv add` to add project dependencies. Keep source
code under `src/`, configurations under `configs/`, approved plans under
`plans/`, and generated evidence under `runs/`. Each experiment's report belongs
at `src/<slug>/README.md`.

Developers must run the project's native development evaluation before handoff:
smoke checks and, where applicable under project guidance, a matched parent or
baseline comparison at an appropriate budget. Use development seeds separate
from the official protocol and label
bounded checks. The developer hands off frozen inputs and a report; the judge
then dispatches official evaluation as managed code outside the developer job.
Only its official receipt supplies final Arena metrics.

Evaluation is explicit code execution through the root `evaluation/run.sh`.
Keep shared settings as constants in that script and pass them to
`evaluation/evaluate_custom.py` as CLI flags. Implement that adapter for this
project's tool and configure its metrics in Arena's metric catalog. The starter
intentionally fails until that implementation exists. Use
`evaluation/evaluation_contract.py` to load requests,
verify the actual declared inputs, and publish the result contract. A complete
receipt must identify the request, actual input hashes, numeric metrics, and
collected artifacts. Do not fabricate results or declare incomplete work done.
Dispatch with `dispatch_experiment`, `subagent="evaluator"`, the experiment ID,
and optional named `inputs`; omit `prompt` and `thread_id` for evaluation.
Arena hashes the entire `evaluation/` directory and those inputs for each
attempt. Do not create a separate evaluator configuration file or pass shared
evaluation settings per experiment.

The runner can use local execution, SSH, file transfers, or Slurm. It must wait
for completion, collect outputs locally, and handle remote cleanup when stopped.
Project update adds missing evaluation files and preserves existing scripts and
settings, including older files outside `evaluation/`. Migrate custom commands
and any `evaluation.runner` override explicitly. The evaluator scaffold choice
is recorded in `.arena/project.json`.

Use Arena's owning tools for experiment and job state. Never edit registry state
or inspect secret values. Project configuration maintenance belongs directly to
the manager; use the manager skill's delegation boundary for implementation,
testing, simulation, training, and evaluation work.
