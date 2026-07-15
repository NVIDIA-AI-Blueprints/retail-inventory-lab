---
name: inventory-policy-discovery
description: "Use when working in inventory-specialist on inventory-lab based supply chain policy experiments: getting started with inventory-lab, copying configs and examples, creating src experiment folders, researching and implementing policy candidates, designing observation/action/training rules, running local or Slurm training and evaluation, and tuning hyperparameters or GPU utilization."
---

# Inventory Policy Discovery

## Overview

Use this skill to work in the inventory-specialist repo on supply chain policy
optimization experiments powered by `inventory-lab`.

The repo is meant to support policy discovery: learn from `inventory-lab`
examples, create local experiments under `src/`, copy and simplify needed
configs, train/evaluate policies, and tune both model quality and execution
efficiency.

## Start Here

- For dependency setup, upstream library orientation, and the public API surface,
  read `references/getting-started.md`.
- For repo structure, copied-config naming, experiment folder shape, and artifact
  conventions, read `references/repo-layout.md`.
- For research, implementation, and tuning flow, read
  `references/policy-discovery-workflow.md`.
- For a concrete recipe for adding another candidate upstream example, read
  `references/new-policy-example.md`.
- For simulator-first RL integration, observation and action design, training
  metrics, reproducibility, and early PPO success criteria, read
  `references/training-rules.md`.
- For compute discovery, local smoke tests, GPU runs, and Slurm execution, read
  `references/running-code.md`.
- For MacBook or Apple Silicon local smoke-test details, read
  `references/local-smoke.md`.
- Read `PLAN.md` at the repo root when you need the current project plan,
  unresolved decisions, or user-stated direction.

## Core Rules

- Use `uv` as the happy-path command runner and package manager when it is
  available, but adapt to the user's actual environment.
- Treat TorchRL PPO as one known-good training path, not the only valid
  technique.
- Use `inventory-lab/examples` frequently as patterns, especially `examples/mlp`
  for train/evaluate/model/policy/bundle shape.
- Copy useful example code into local experiments when helpful.
- Do not copy code from `inventory_lab` library internals; import and use the
  library API.
- Copy needed upstream configs into this repo's top-level `configs/` tree and
  simplify filenames.
- Use `test_structure_1` / TS1 as the default serious target unless the user
  chooses another scenario.
- Before editing code or configs for a new policy candidate, check
  `git status --short --branch`. If on `main` or another shared branch, create
  a feature branch before edits unless the user explicitly asked to stay there.
- Commit intentionally at workflow gates: after the candidate implementation is
  locally coherent, after local smoke passes, and after full-size proof of life.
  Keep generated run artifacts, checkpoints, and evaluation outputs out of
  commits unless the user explicitly promotes them.
- Start new policy examples with a CPU smoke config and a serious TS1 config.
- Before full-size training, explicitly discover compute: local Python runtime,
  CUDA/NVIDIA availability, and whether Slurm must be used for GPU resources.
- Name local experiment folders with underscores, for example
  `src/gnn_policy/`.
- Keep experiment folders close to the upstream example layout.
- Each experiment folder under `src/` should include a `README.md` experiment
  card covering summary, model structure, training method, and real-world
  implications.
- When research informs a policy idea, cite the sources in the experiment
  `README.md` or `POLICY_NOTE.md` with Markdown links. Prefer primary papers,
  official project pages, or repo-local knowledgebase notes, and distinguish
  cited evidence from local inference.
- Always keep run outputs, checkpoints, TensorBoard logs, evaluation artifacts,
  and generated launch scripts under ignored paths unless the user explicitly
  promotes them.
- Do not run training or evaluation on Slurm login nodes.

## Expected Workflow

Seed policy discovery with two reference experiments under the same evaluation
context:

1. Evaluate the config-defined `(s, S)` policy from `inventory-lab/examples/ss`.
2. Copy and run the simple MLP + PPO policy from `inventory-lab/examples/mlp`,
   recording the `(s, S)` experiment as its parent.

Then use a proof-of-life loop before tuning:

1. Research a candidate policy approach.
2. Implement it in `src/<experiment_name>/` using the closest upstream example
   shape.
3. Smoke test imports, config loading, env construction, training, checkpoint
   export, policy loading, and evaluation.
4. If the smoke test is bad, go back to implementation. Do not proceed to
   full-size runs.
5. Run a full-size experiment on suitable compute.
6. Compare against both its parent policy and the `(s, S)` baseline.
7. If the policy is worse than the `(s, S)` baseline, go back to implementation
   or research. Do not spend time hyperparameter tuning a policy that has not
   shown proof of life.

After seeding, discover new policy strategies as descendants of existing
experiments. Branch from the best or most informative evaluated parent, make a
specific policy mutation, preserve `parent_id`, and evaluate under the parent's
evaluation context. Keep parallel descendants when they test distinct
hypotheses; do not overwrite their parent.

Do not call proof of life complete after only local CPU smoke, one-GPU smoke,
or a short full-shape launch check. Those prove wiring and launch readiness.
Proof of life requires at least one full-scale run at the intended serious
scenario size, followed by comparison to the `(s, S)` baseline.

After proof of life:

1. Tune hyperparameters to improve the result.
2. Optionally tune hyperparameters and execution settings for GPU utilization,
   memory footprint, and wall time.

## Research Guidance

Policy discovery may include internet research, paper search, local knowledgebase
skills, or user-provided directions. Do not assume one fixed research tool.
Record enough of the method, hypothesis, and source trail in code comments,
configs, run notes, and the experiment `README.md` for the next agent to
understand why the experiment exists. Source trails should include direct
Markdown links, not only uncited summaries.
