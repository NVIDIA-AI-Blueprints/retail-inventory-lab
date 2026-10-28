# Proposed next experiment: replicate GNN refinement against MLP continuation

Status: recommendation from the 2026-10-21 results review. No training or
evaluation has been launched for this proposal. It does not supersede the
completed challenger plan or modify any existing result.

## Decision and hypothesis

The highest-priority question is whether the successful GNN distillation and
refinement procedure produces a repeatable, useful advantage over simply giving
its strong MLP teacher additional PPO training.

**Hypothesis:** with the selected PPO recipe fixed, independently fitted GNN
students achieve at least 1% lower mean native cost than continued MLP teachers,
while preserving aggregate, late-window, subgroup and demanded-pair service.

This tests two practical training procedures conditional on one frozen teacher,
one teacher dataset and one scenario. Architecture, distillation and actor
initialization differ between procedures. A win would justify further investment
in the GNN procedure; it would not isolate the causal effect of graph layers.

## Evidence motivating the priority

The latest [challenger report](../src/gnn-ppo-challenger/README.md) and
[native final results](../runs/gnn-ppo-challenger/20261021-preflight/results.csv)
record these matched 1,024-episode outcomes, with 180 warmup and 365 measured days:

| Frozen policy | Mean cost | Fill (%) | Service (%) |
|---|---:|---:|---:|
| Selected GNN-PPO, iteration 356 | 15,505,661.001 | 99.546626 | 99.290019 |
| Uploaded MLP-PPO teacher | 15,876,778.850 | 99.095026 | 98.786104 |
| Reproduced MLP-PPO | 16,035,660.517 | 98.950479 | 98.700707 |
| Native untuned `(s,S)` | 21,049,794.346 | 94.875802 | 95.793356 |
| Distilled GNN before PPO | 15,876,497.986 | 99.094697 | 98.784585 |

The selected GNN saves 2.337% against its teacher, 3.305% against the reproduced
MLP, and 26.338% against native `(s,S)`. The teacher comparison's paired 95%
interval for mean savings is [367,953.084, 374,314.649] cost units. It uses 32
complete native groups, conditional on one fitted policy. It does not measure
variation between training runs. The retained fresh-process relocation check
passed for actions, physical trajectories and native tensors.

Most incremental savings against the teacher come from 687,679.905 less
lost-sales penalty, offset by 299,949.333 more holding and 47,902.047 more shipping;
fixed ordering falls by 31,289.063. Distillation alone essentially preserved
teacher performance. Additional PPO is therefore central to the observed gain,
but the teacher did not receive a matched continuation control.

Two findings make replication and service protection especially important:

- The [earlier repaired GNN](../src/gnn/README.md) saved 14.1205% versus native
  `(s,S)` for seed 42 and 2.8179% for seed 43. That is a different recipe and
  protocol, but direct evidence that seed sensitivity has mattered here.
- In the latest challenger, iterations 390 and 404 failed the weakest-pair
  service gate despite attractive aggregate metrics. Iteration 404's minimum
  mean pair fill was 94.977968%, versus 96.277525% for the reproduced incumbent
  on development. Extending training without the service checks is unsupported.

The [cuOpt H28 policy](../src/cuopt-lp/README.md) separately achieved
16,071,950.984 cost, 99.739715% fill and 99.674360% service on 64 episodes with
60 warmup days and CPU pairs. This is a strong optimization comparator, but its
raw numbers cannot establish a ranking against the latest GNN: warmup, streams,
runtime grouping and tail-summary conventions differ. Horizon adequacy also
remains unresolved. The historical repaired PPO is distinct from the later
successful tech-blog reproduction.

## Smallest useful design

Run three prespecified replication pairs, provisionally seed labels 44, 45 and
46. Before execution, register distinct RNG identities for model initialization,
critic, sampling, shuffling and teacher fitting, plus collision-checked native
training and evaluation streams. A familiar integer seed alone is not a stream
identity. Pair the two procedures' exogenous training streams within each
replication; use different streams between replications. Identical policy noise
or trajectories are not expected once actions differ.

| Arm | Starting actor | Work |
|---|---|---|
| GNN replication | Newly initialized width-64, two-layer directed residual GNN | Fixed teacher distillation, qualification, then the selected PPO recipe |
| MLP continuation | Exact uploaded scheduled-390 teacher actor and learned spreads | Fresh optimizer and critic, identical critic warmup and PPO recipe |

Each GNN is fitted anew; starting all replications from the successful seed-42
student would measure only refinement variability. Reuse the verified frozen
teacher train/validation dataset and its normalization calibration sample.
Vary fit initialization and shuffling. Report that dataset and teacher variation
remain outside this experiment. Keep the teacher's immutable imitation reference
in both deployment paths.

The MLP continuation resets optimizer state because the shared starting artifact
is an inference bundle. Its initial deterministic actions must match the frozen
teacher exactly. Both arms use the same freshly initialized critic within each
replication, the same critic normalization and the same common warmup recipe.
The GNN retains its verified semantic actor normalization; the MLP retains its
verified original actor normalization.

Retain the current selected GNN, uploaded teacher, reproduced MLP, native `(s,S)`
and each newly fitted GNN parent as frozen evaluation references. Do not count
the historical seed-42 success as a prospective replication.

## Fixed numerical recipe

Use the completed [challenger configuration](../configs/training/gnn_ppo_challenger.yaml)
as the reference, fixing pilot C's choices instead of repeating pilot search:

- Scenario `retail_10n_2000sku_v1`; unchanged native revision, costs and dynamics.
- Same 635-feature information, action ordering, effective Bernoulli/LogNormal
  distribution, immutable reference wrapper and deterministic decoder.
- GNN distillation: 100,000 updates, global batch 8,192, existing learning-rate
  schedule and validation selection. No conditional extension or calibration
  search in this replication; failed parent qualification is a reported failure.
- Training horizon **545 days**; 32 global environments, recorded eight-rank
  grouping; collection length **128 days** per rollout.
- Exactly two critic-only warmups / 8,000 critic updates, then **402 actor
  rollouts**, with global SKU minibatch **32,768** and four optimization passes.
- Actor/spread/critic learning rates `3e-5 / 3e-6 / 3e-4`, gamma 0.999, GAE lambda
  0.95, ratio clip 0.1, gradient clip 0.5 and joint KL threshold 0.02.
- Preserve main-run per-rollout KL truncation; do not reinstate the erroneous
  pilot-only rejection rule. Keep the established invalid-numerics checks.
- No learning-rate, architecture, observation, seed or checkpoint-grid search.
  No extra iterations after the prescribed budget.

This matches collection budgets and configured optimization schedules, not FLOPs
or elapsed time. KL truncation may cause different actual optimizer counts.
Record steps, exposures, allocations and inference latency separately, including
distillation. Do not call this an equal-compute architecture experiment.

## Qualification, selection and fresh confirmation

Preserve the original parent qualification and production service criteria.
Use new, disjoint sets of 512 development episodes, 512 independent selection
episodes and 1,024 final episodes. Register complete native groups of 32 and
preserve the validated device/runtime grouping. Evaluation is **180 warmup plus
365 measured days**, with an additional diagnostic for the last 125 measured
days. There is no physical reset at the warmup boundary.

Apply the same scheduled checkpoint grid and selection procedure to both arms:
screen service-qualified checkpoints on development, shortlist the three lowest
costs, then freeze the lowest-cost eligible candidate on independent selection.
Freeze every replication's selected identity before opening the common new final
set. Select one checkpoint per run; never select a winning training seed.
If a run has no qualified checkpoint, retain and report the failure rather than
substituting the teacher and describing it as successful training.

Reevaluate frozen references and all selected candidates on the exact final
streams. Verify actual demand/lead tensors, native counters, graph identity and
runtime metadata. Comparing labels alone is insufficient. Use the same native
metric implementation for every arm; record its SD and CVaR conventions rather
than pooling historical summaries with different definitions.

For each trained candidate, compare with its direct parent and native `(s,S)`;
also compare with both frozen MLP references and the current selected GNN. The
primary new comparison is GNN versus continued MLP within each replication.
Export and independently reload each selected bundle before its final evaluation.

## Prespecified interpretation

The proposed practical success threshold is deliberately demanding:

1. All three GNN runs qualify and retain the existing service gates against
   frozen references. Against their paired continued MLP, preserve aggregate
   and late fill/service to within 0.1 percentage point, with one-sided 95%
   group-bootstrap lower bounds above the negative margin.
2. Preserve the existing 0.5-point subgroup and minimum-mean-pair margins and
   zero-fill protections. Report all prespecified cohorts and demanded pairs;
   do not substitute aggregate service for local service.
3. Each GNN has at least 1% lower final mean cost than its paired continued MLP,
   with a positive one-sided 95% lower bound on absolute mean savings.
4. Report every seed's outcome, the mean/median/range of paired savings and all
   failures. A failed control does not supply an automatic numeric GNN win.

Use 10,000 paired bootstrap resamples of complete native groups for each frozen
policy comparison. Those intervals measure conditional evaluation uncertainty,
not training-seed uncertainty. Three replications provide an initial consistency
test, not a precise reliability estimate or a population-wide superiority claim.
Do not treat 3 × 1,024 episodes as independent training replications or claim
familywise confidence from marginal intervals.

If all three pairs pass, prioritize a broader scenario/seed test of the GNN
procedure. If continued MLP matches or beats it, invest in the simpler procedure
and investigate the value of additional optimization. If seed or pair-service
failures recur, prioritize learning stability and service preservation. If the
results are mixed or small, report the comparison as inconclusive; do not add
seeds selectively until significance appears.

A later experiment with equally distilled MLP and GNN students would better
separate architecture from distillation. It is not required to answer the first
practical question about whether retaining and continuing the teacher suffices.

## Work boundary and resource planning

This document formulates the experiment; it neither launches jobs nor sets Arena
lifecycle state. Implementation belongs under `src/`, executable configurations
under `configs/`, and new evidence under a fresh `runs/` directory. Reuse the
existing public Inventory Lab and experiment components; do not patch the
installed simulator or modify completed policy artifacts.

Before a serious run, validate teacher-exact MLP initialization, bundle loading,
global update semantics and the unchanged service selector with focused checks,
an eight-day CPU smoke and a production-shape launch smoke. These are execution
checks only. Publish exact commands/configurations and a complete forecast for
all six learners, evaluation and reload work before submitting them.

The completed challenger consumed 19.075556 allocated GPU-hours including
distillation, pilots, failed preflights and confirmation. It is a useful planning
anchor, not a measured cost for this proposal. Profile both arms, include 25%
overhead and a protected evaluation/reload reserve, and set a finite total cap.
Do not inherit the previous experiment's unused budget as authorization for new
execution. Do not open final results early to decide whether to fund remaining
replications.

Pipeline-age observations, capacity-coupled SKU decisions, a matched cuOpt
comparison and cuOpt horizon studies remain worthwhile follow-ups. They answer
different questions and should not be added to this replication's mutation.
