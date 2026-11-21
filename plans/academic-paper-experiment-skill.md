# Plan: academic-paper experiment skill

Create a reusable Inventory Agent skill that turns an academic paper into an
evidence-backed, falsifiable Inventory Lab experiment plan. Use [Geevers, van
Hezewijk, and Mes, *Multi-echelon inventory optimization using deep
reinforcement learning*](https://doi.org/10.1007/s10100-023-00872-2) as the
first validation case, rather than baking that paper's model into the skill.

## Scope and ownership

- Add the skill under
  `inventory-arena/inventory_arena/project_template/.agents/skills/`, with a
  trigger that covers requests to recreate, reproduce, or adapt a published
  inventory experiment. Keep the skill focused on paper analysis and experiment
  design; link to `inventory-policy-development` for implementation and
  evaluation instead of duplicating it.
- Preserve Inventory Lab scenario bundles as the source of simulator truth.
  Map each paper assumption to a native scenario field or API, and identify
  changes requiring simulator work. Keep runtime, policy, protocol, tracking,
  and output choices outside scenario bundles.
- Follow the manager's Arena boundary: write a falsifiable plan, create a DRAFT
  experiment when requested, wait for approval to proceed, then dispatch one
  developer job and return. The skill must not implement or run the experiment
  itself or edit Arena's state files directly.

## Workflow to encode

1. Read the paper and available supplements, code, and data. Record the exact
   source, version, page/table/figure, and extraction confidence for every
   material claim. Distinguish stated facts, calculations, assumptions, and
   unavailable details. Never fill a gap with an uncited guess.
2. Extract the decision problem: network, products, time step, state,
   observations, action constraints, demand, lead times, costs, initial state,
   episode termination, and any training-only modifications. Capture algorithms,
   hyperparameters, training budget, seeds, checkpoints, and baselines.
3. Build a paper-to-Inventory-Lab mapping with one row per assumption: paper
   evidence, native implementation, deviation or missing capability, and a
   proposed test. Label the outcome **reproduction**, **partial reconstruction**,
   or **adaptation** according to what can actually be matched.
4. Specify reproducible training and evaluation separately. Include random
   seeds, warmup and evaluation horizons, repetitions, shared demand streams
   where appropriate, cost/metric definitions, confidence intervals, and
   baseline parity. Identify data and compute requirements before dispatch.
5. Produce an Arena-ready plan with a falsifiable claim, preflight checks,
   implementation tasks, artifact paths, acceptance thresholds, and unresolved
   questions. Split distinct case studies only when they need different
   assumptions or acceptance criteria. Use configured Arena metrics rather
   than a fixed KPI list.

## Validation fixture: Geevers et al.

The example walkthrough should extract the paper's three networks (linear,
divergent, and general), PPO architecture and hyperparameters, state/action/
reward transformations, case-specific demand and lead-time models, and the
benchmark used for each case. It should preserve the paper's evaluation
protocol: ten training seeds; 100 evaluation simulations per checkpoint;
35 periods for the linear case, 75 for divergent with 25 warmup, and 100 for
general with 50 warmup. It must flag that details of the manufacturer case
and its benchmark may prevent exact reproduction. Start with the simpler
linear case as a concrete first experiment, and state any Inventory Lab
deviations before claiming a result matches the publication.

The fixture should include a completed evidence/mapping table and an example
DRAFT plan, but no trained model or claimed replication result. Check numerical
values against the paper's tables and supplements during implementation;
do not rely on this plan as a transcription source.

## Done when

- Skill metadata validates and its instructions are concise enough to be
  reusable for another paper without editing the skill.
- A dry run on the example paper yields a source-linked evidence table,
  capability-gap list, and reviewable DRAFT plan with explicit acceptance
  criteria and no invented parameters.
- A second, different paper confirms that the workflow is not specific to PPO
  or the example's network. Relevant agent tests and skill validation pass.
