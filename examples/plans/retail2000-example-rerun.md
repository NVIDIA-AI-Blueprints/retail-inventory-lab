# Ordered example rerun: 10 nodes, 2,000 SKUs

## Authorized assignment (2026-10-16)

Restart the existing Arena `(s,S)`, imitation learning, and PPO training
experiments on `retail_10n_2000sku_v1`, in that order. This assignment supplements
the reusable plans and supersedes their small-baseline scenario, historical
performance expectations, and historical resource settings for this campaign.

The hypothesis is that the existing example policies can execute and produce
valid, reproducible native results on the larger scenario primarily through
configuration changes. Change existing `src` policy code as little as possible.
Make a code change only for a demonstrated correctness, compatibility, memory,
or execution blocker; explain the failure and verify the fix. Do not redesign,
retune broadly, copy the policy into a scenario-specific implementation, or absorb
the separate GNN/cuOpt assignments. Keep necessary fixes generic across scenarios.

## Ordering and shared resource limit

Stage order and authoritative handoffs:

1. `(s,S)`: `runs/baseline-s-s/20261016-retail2000-restart/handoff.json`
2. Imitation: `runs/baseline-imitation/20261016-retail2000-restart/handoff.json`
3. PPO: `runs/baseline-ppo/20261016-retail2000-restart/handoff.json`

Each developer owns only its assigned stage. Dispatch order is not a completion
dependency: downstream work must explicitly wait for the upstream campaign handoff,
verify completion, scenario/protocol identity and artifact hashes, and consume
those exact paths. Do not use stale small-baseline handoffs or substitute another
policy family's outputs. If an upstream stage fails, report the dependency blocker
rather than manufacturing a successful downstream result. Record dependency state
and follow Arena's available waiting/continuation workflow; do not launch duplicate
upstream work or busy-poll.

**Explicit user override for the Stage 2 restart (2026-10-16): imitation may use
up to eight GPUs concurrently in addition to the GNN experiment's eight GPUs,
for up to sixteen combined.** This supersedes the earlier eight-GPU project-wide
cap for this authorized pairing. Imitation's own eight-GPU limit includes all its
probes, collection, training seeds, controls, and evaluation. Inspect surviving
imitation jobs before submitting, serialize eight-GPU seeds, and respect scheduler
availability. Do not wait merely because GNN holds eight GPUs, and do not cancel
or modify GNN work. This override does not authorize dispatching or training PPO.
Do not retain a GPU allocation merely while waiting for an upstream handoff.

Apply the inventory-policy-development and python-development skills, and use
run-slurm-cluster with my-slurm-cluster-connection for developer-owned execution.
Run cluster workloads in dedicated run directories under shared storage. Measure
throughput and peak memory with a small target-shape probe; declare finite training
and evaluation budgets before scaling. Do not silently truncate a serious run to
a smoke budget or treat the concurrency ceiling as unlimited GPU-hours.

## Common configuration and evidence

Training episodes are **425 days**. Initial smoke episodes are **eight days**.
Full evaluations use **60 warmup + 365 measured days**, with no physical reset
between windows. Keep native simulator, costs, demand, lead times, and scenario
bundle unchanged. Prefer scenario-specific YAML using existing readers and CLI
flags; preserve baseline YAML and baseline reproduction evidence.

The `(s,S)` developer predeclares shared development and confirmation protocols,
runtime topology, episode counts, and disjoint labels before learned-policy work.
The checked-in `retail_10n_2000sku.yaml` is a 16-episode suggested evaluation,
not an automatically fresh confirmation reserve. Prior GNN confirmation labels
180001–180016 have been exposed. Inspect prior evidence and coordinate with the
active GNN assignment so any shared comparisons use truly matched protocols.
Do not tune on confirmation; clearly distinguish development from final metrics.
Use CPU/two-environment evaluation when feasible; a genuine resource blocker can
justify a documented common runtime change, with fresh matched reference runs.
All downstream stages must inherit the same frozen evaluation context. Report
limited statistical precision if the declared final episode count is small.

Retain seeds 42 (canonical) and 43 (replication) for learned policies. Adapt global
SKU minibatches/environment counts to the 2,000-SKU shape and rank divisibility
through configuration. Preserve numerical recipe and model semantics unless a
blocker is demonstrated; explain effective budgets in epochs, updates, transitions,
and episode days. Independently seed each teacher batch, preserve train-only
normalization, and regenerate target-specific data and bundles. Existing graph-bound
baseline bundles are not compatible target-scenario parents.

## Stage deliverables

### Native `(s,S)` reference

Use `src/s-s/evaluate.py` and native untuned policy configuration. Establish valid
complete development and confirmation references, finite native KPIs, action checks,
and reload/repeat evidence. Do not tune the teacher. Publish exact evaluation/config
paths, scenario digest, random-stream topology, episode labels, and comparison
artifacts in the campaign handoff. Current plan: `plans/baseline-s-s.md`.

### Imitation learning

Use `src/imitation/` and the shared existing MLP policy. Consume the completed
reference handoff, create target-specific training configs and fixed teacher data,
and train seeds 42 and 43. Check supervised fit, requested-action semantics,
startup gates, demanded pairs, and development fidelity before qualifying a parent.
Baseline fidelity criteria (cost within 1%, fill/service at most 0.5 percentage
points lower) are starting assessment criteria, not a guaranteed result. Do not
quietly loosen them to pass a failing policy. If a representation or runtime blocker
prevents meaningful imitation, diagnose it, make the smallest general fix, and
retain failed evidence. Freeze qualified bundles before confirmation. Publish exact
seed-matched policy paths/hashes and evaluation identities for PPO. Current plan:
`plans/baseline-imitation.md`.

### PPO training

Use `src/ppo/` with the completed imitation handoff and its qualified target-specific
parents. Preserve gated PPO, critic warmup, native reward reconciliation, GAE/reset
semantics, and development-only checkpoint selection. Train both seeds, select
qualified checkpoints, reload, and compare with both target reference and exact
imitation parent under matched streams. Report actual economic/service outcomes;
a lack of improvement is not grounds for broad policy redesign or final-set tuning.
Current plan: `plans/baseline-ppo.md`.

## Generality, reporting, and completion

Preserve all existing uncommitted work from other assignments. Inspect current
source rather than assuming it is identical to the earlier committed snapshot.
Coordinate any shared-file edits with the active developer; isolate changes and
record source revisions/diffs. Do not change the installed Inventory Lab package.

For every necessary code fix, run focused checks and small regression smoke/reload
checks on `baseline`, `retail_18n_100sku_v1`, and `retail_10n_2000sku_v1` as relevant.
Do not launch full other-scenario campaigns. Keep baseline policy behavior intact
and explain any intentional change. Config-only adaptations do not justify a
source rewrite. Use matched-runtime controls when distinguishing numerical drift
from refactor errors.

Write the full report to the experiment's `src/<strategy>/README.md`, preserving
existing scenario rows and adding measured `retail_10n_2000sku_v1` rows. Archive the
previous report in run evidence before editing. Include configs, training/evaluation
days, seeds, actual resource use, parent identities, source changes and their
justification, metrics, failures, and generality checks. No claims of quality on
untested scenarios or comparisons between different scenario leaderboard rows.

Each successful stage writes `final-metrics.json` and a completion handoff in its
campaign directory, explicitly identifying the scenario, final protocol, seed,
frozen policy/config, and native source artifacts. Arena metrics must come from
that final evaluation, never smoke/reload metrics or the old baseline scenario.
Configured keys: `mean_total_cost`, `mean_fill_rate_percentage`,
`mean_service_level_percentage`, `total_cost_std`, `cvar_95_total_cost`.
Use native sample SD/CVaR; all metrics must be finite, percentages in [0,100], and
cost statistics nonnegative. Report seed 42 canonically and seed 43 separately.
