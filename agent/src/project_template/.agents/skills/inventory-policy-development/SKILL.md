---
name: inventory-policy-development
description: Developer guidance for implementing, reviewing, training, and evaluating inventory policies with Inventory Lab. Use for policy hypotheses, observation/action/model design, TorchRL integration, portable policy bundles, proof-of-life validation, or fair comparison with parent and baseline policies. Do not use for installing Inventory Lab or managing experiment lifecycle and orchestration.
---

# Inventory Policy Development

Develop policy candidates without duplicating simulator semantics or experiment
orchestration.

## Project Environment

- Use the existing project environment managed by `uv`; do not create or
  activate a separate environment for an experiment.
- Run Python commands through `uv run`.
- Add shared dependencies to the project-level `pyproject.toml` with `uv add`
  rather than installing them ad hoc or creating experiment-specific dependency
  files.

## Ownership Boundary

- Inventory Lab owns topology, state transitions, demand, lead times, costs,
  rewards, constraints, and KPIs.
- Policy code owns the mapping from observations to valid actions.
- The training framework owns collection, losses, optimization, and checkpoints.
- The manager collaborates with the user on the experiment plan and dispatches
  the single appropriate initial worker job.
- The judge evaluates persisted worker results and selects subsequent actions.
- The experiment and subagent services own records, parentage, status
  transitions, delegation, reports, and artifact registration.
- The developer owns policy implementation, technical investigation,
  validation, and artifact production.
- Do not manage experiment lifecycle state or recreate its workflow in policy
  code, documentation, or ad hoc status files.

## Workflow

1. Inspect the parent policy, its evaluation context, and the closest maintained
   example under `inventory-lab/examples/`.
2. State one falsifiable policy hypothesis and the expected operational effect.
3. Implement the smallest candidate that tests it using public Inventory Lab
   APIs. Keep simulator semantics in the library.
4. Validate progressively: focused tests, tiny CPU smoke, production-shape
   launch smoke, then a serious run on suitable compute.
5. Export and reload the deployable policy bundle before evaluation.
6. Evaluate the candidate under the parent's evaluation context and compare it
   with both its parent and an appropriate heuristic baseline.
7. Tune only after the candidate demonstrates full-run proof of life.

## Required Evidence

A completed development report must identify:

- the hypothesis and exact mutation from the parent;
- observation, action, graph, and device contracts;
- commands and configuration used for each validation tier;
- bundle export/reload evidence;
- matched evaluation context, seeds, and KPI comparison;
- failures, limitations, and the recommended next decision.

Local smoke and launch readiness are not proof of life. Proof of life requires a
completed serious run and comparable evaluation results.

## References

- Read `references/policy-design.md` when changing observations, actions, model
  structure, graph handling, or training integration.
- Read `references/validation-and-evaluation.md` when testing, exporting,
  evaluating, comparing, or deciding whether to tune a candidate.
- Use the separate `run-slurm-cluster` skill for remote Slurm execution.
