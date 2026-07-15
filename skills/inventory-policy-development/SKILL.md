---
name: inventory-policy-development
description: Develop, review, train, and evaluate inventory policies with Inventory Lab. Use for policy hypotheses, observation/action/model design, TorchRL integration, portable policy bundles, proof-of-life validation, or fair comparison with parent and baseline policies. Do not use for installing Inventory Lab or manually managing experiment status and orchestration.
---

# Inventory Policy Development

Develop policy candidates without duplicating simulator semantics or experiment
orchestration.

## Ownership Boundary

- Inventory Lab owns topology, state transitions, demand, lead times, costs,
  rewards, constraints, and KPIs.
- Policy code owns the mapping from observations to valid actions.
- The training framework owns collection, losses, optimization, and checkpoints.
- The assistant's experiment service and subagent manager own experiment records,
  parentage, status transitions, delegation, reports, and artifact registration.
- Use the available experiment tools for lifecycle work. Do not recreate that
  workflow in policy code, documentation, or ad hoc status files.
- When Inventory Lab Assistant loads this skill, the manager delegates policy
  development and all technical investigation to the developer subagent. The
  manager frames the task and evaluates returned evidence; it does not inspect,
  diagnose, modify, or test code itself.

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
