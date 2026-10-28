# Native untuned (s,S) baseline

The latest `retail_10n_2000sku_v1` campaign completed 64 confirmation episodes: mean cost **21,108,312.62**, fill **94.8339%**, service **95.7724%**. The existing native policy required no code changes.

This completed example evaluates Inventory Lab's native forecast- and cost-aware
(s,S) policy. On the historical `baseline` 1,000-episode confirmation set, mean measured cost was
**1,586,309.51**, mean fill **91.8119%**, and mean native service **90.7080%**.
No parameters were trained, calibrated, searched, or selected using these results.

The hypothesis was that the native uncalibrated policy would provide a finite,
valid, deterministic reference with complete paired-comparison evidence. All
required execution and reproducibility checks passed. This is the first policy in
the sequence, so there is no learned parent or policy mutation to compare against.
It establishes a comparator, not an optimal inventory policy.

## Results by scenario

| Scenario | Training seed | Evaluation episodes | Mean cost | Fill (%) | Service (%) |
|---|---|---:|---:|---:|---:|
| `baseline` | — (untrained) | 1,000 | 1,586,309.51 | 91.8119 | 90.7080 |
| `retail_10n_2000sku_v1` | — (untrained; base seed 42) | 64 | 21,108,312.62 | 94.8339 | 95.7724 |

Policy config: [baseline_ss.yaml](../../configs/policies/baseline_ss.yaml).
Source: [recorded baseline metrics](../../runs/baseline-s-s/20261015-reference/final/metrics.json),
2026-10-15 reference run; this is not a new baseline rerun.

The `baseline` row uses [baseline_confirmation.yaml](../../configs/evaluation/baseline_confirmation.yaml):
episode labels 80001–81000, **60 warmup + 365 measured days** (425 total),
CPU evaluation with two environments. Cost is mean total cost per measured episode;
fill and service are means of Inventory Lab's per-episode percentages.

Add one row per scenario and training seed as full evaluations complete. Record the
scenario, policy/training config, evaluation protocol, and evidence for each new
scenario; do not mix smoke results with these confirmation results. Different
scenario costs are not directly comparable.


## 2026-10-16: 10 nodes and 2,000 SKUs

The approved larger-scenario campaign completed using the existing
[src/s-s/evaluate.py](evaluate.py), native untuned policy, and unchanged shared
evaluator. The hypothesis was that scenario-specific evaluation configuration
would be sufficient to produce a valid, reproducible reference at this scale.
It passed: all 32 development and 64 confirmation episodes completed, all native
counters reconciled, requested actions were finite and nonnegative, and exact
reload/repeat checks passed. **No policy, simulator, dependency, or shared Python
source was changed.** This stage performed no learning, architecture tuning, or
imitation/PPO work. There is no trained parent or model-seed replication for the
native policy; evaluation base seed is 42.

The existing historical report is preserved below and in the
[pre-campaign archive](../../runs/baseline-s-s/20261016-retail2000-restart/archive/README.before.md).
These scenario rows describe separate decision problems and their costs must not
be compared directly on the leaderboard.

### Frozen scenario, policy and evaluation contract

The native target graph has 10 nodes,
16 routes, 2,000 SKUs and
24,000 eligible edge/SKU actions. The policy reads native
observable inventory, inbound quantities, forecasts, costs and route information;
it returns requested quantities with shape `(batch, 24000)`.
Native Inventory Lab owns accepted shipments, constraints, demand, actual lead
times, initial state, all physical transitions, and every reported KPI. Requested
actions and accepted destination shipments remain separate artifacts. No manual
thresholds, SKU exceptions, or target-specific policy implementation were added.

The exported [policy.yaml](../../runs/baseline-s-s/20261016-retail2000-restart/policy.yaml) contains only the native
`kind: baseline_ss_policy` configuration; its SHA-256 is
`377e3b5333af11f72ac4f06e17a7a3dd986d5aa1c97d438c33f41824feaf03c1`. The scenario source digest is
`034774b9b128c85999a0f782276d656c0736fdd4bc8c83de0e16c5d3a0bb2f20` and execution digest is
`387c7fc8e09cffc9d3348ce50c653eb29b46b8966fd49eb608035c5e337c3ea6`. Inventory Lab is fixed at
`7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`. Exact dependency versions, command lines,
input hashes and runtime are in each evaluation's `provenance.json`.

| Purpose | Config | Labels | Episodes | Warmup + measured days |
|---|---|---|---:|---:|
| Wiring/reload | [smoke](../../configs/evaluation/retail2000_restart_smoke.yaml) | 21690001–21690002 | 2 | 0 + 8 |
| Development | [development](../../configs/evaluation/retail2000_restart_development.yaml) | 21640001–21640032 | 32 | 60 + 365 |
| Confirmation | [confirmation](../../configs/evaluation/retail2000_restart_confirmation.yaml) | 21680001–21680064 | 64 | 60 + 365 |
| Full repeat | [repeat](../../configs/evaluation/retail2000_restart_repeat.yaml) | 21640001–21640002 | 2 | 60 + 365 |

These protocols were [predeclared](../../runs/baseline-s-s/20261016-retail2000-restart/README.md) before target
execution. Suggested example labels 10001–10016 and exposed GNN confirmation
labels 180001–180016 were not reused. Development and confirmation have disjoint
labels and actual named streams. All three ordered example stages must use the
same CPU runtime, two environments, world size one, one Torch thread, ordered
consecutive pairs and batch rows 0/1. A 425-day episode continues through the
warmup boundary without resetting physical state. Later learned policies retain
425-day training horizons and model seeds 42 (canonical) and 43 (replication),
with independent teacher-batch generators and separate teacher labels.

Native randomness contract v4 derives separate demand and actual-lead-time
streams from each ordered pair. The [stream topology](../../runs/baseline-s-s/20261016-retail2000-restart/stream-topology.json)
records every episode's group seed, named seeds, row/cycle identity, and realized
demand/lead-time tensor hashes. The audit found 96 distinct named stream seeds
across development and confirmation and no duplicate realized exogenous episode
tensors. Downstream pairing requires exact actual demand and lead-time equality;
matching label lists alone is insufficient. Freeze learned candidates on
development before their confirmation evaluations. The completed
[handoff](../../runs/baseline-s-s/20261016-retail2000-restart/README.md) supplies exact paths, hashes and qualification.
No historical GNN reference or small-baseline learned bundle is used as a parent.

### Measured results

| Set | Mean cost | Fill (%) | Native service (%) | Sample cost SD | Native CVaR95 |
|---|---:|---:|---:|---:|---:|
| Development, 32 episodes | 21,149,175.12 | 94.8075 | 95.7661 | 323,460.91 | 21,661,294.00 |
| Confirmation, 64 episodes | 21,108,312.62 | 94.8339 | 95.7724 | 276,961.93 | 21,570,927.62 |

Judge/manager: use only
[results.csv](../../runs/baseline-s-s/20261016-retail2000-restart/results.csv), copied exactly from this
completed target confirmation's native metrics. Its five keys are:

| Metric | Confirmation value |
|---|---:|
| `mean_total_cost` | 21,108,312.625000 |
| `mean_fill_rate_percentage` | 94.833864 |
| `mean_service_level_percentage` | 95.772403 |
| `total_cost_std` | 276,961.929524 |
| `cvar_95_total_cost` | 21,570,927.625000 |

The current native summary uses sample standard deviation (`ddof=1`). Its CVaR95
integrates exactly the upper 5% probability mass, including fractional weight at
the boundary. With 64 episodes this is the worst three episode costs plus 0.2 of
the fourth, divided by 3.2; it is not the mean of the largest four observations.
Fill/service percentages are means of native per-episode KPIs times 100. All five
values are finite, nonnegative, and percentages are within [0,100]. Historical
baseline results below retain their original definitions and correction notes.

Mean measured native cost components:

| Component | Cost |
|---|---:|
| holding_cost | 2,387,564.31 |
| lost_sales_cost | 7,867,033.75 |
| fixed_cost | 744,916.91 |
| variable_cost | 0.00 |
| shipping_cost | 10,108,797.39 |

Mean requested quantity was 29,862,828.19
units per measured episode; mean accepted quantity was
28,882,119.88. Mean positive requested and
accepted action lines were
1,015,645.766 and
987,781.094;
constraint-binding lines averaged
55,538.000.
Native float32 accumulation can cause small differences between separately
accumulated total and summed component costs; verification uses the existing
explicit tolerances and exact integer counters.

All 8,000 demanded retailer/SKU pairs were reviewed over the
365 measured days and the final 125 days (zero-based days 300–424). The final
export contains 1,024,000 pair/window
rows. The full [pair summary](../../runs/baseline-s-s/20261016-retail2000-restart/confirmation-pair-window-summary.csv)
and native raw Parquet files are retained. Below are equal-weight pair means by
retailer, diagnostic rather than a replacement for native aggregate KPIs:

| Retailer index | Window | Pair fill (%) | Pair service (%) |
|---|---|---:|---:|
| 6 | late | 96.5085 | 96.3753 |
| 7 | late | 96.1936 | 95.8848 |
| 8 | late | 95.9761 | 95.4997 |
| 9 | late | 95.8412 | 95.2518 |
| 6 | measurement | 96.4241 | 96.3732 |
| 7 | measurement | 96.1578 | 95.9327 |
| 8 | measurement | 95.9442 | 95.5522 |
| 9 | measurement | 95.7570 | 95.2315 |

### Reproduce and verify

These commands use ordinary configuration and the existing public CLI, with
fresh output paths. They need no scheduler-specific code:

```bash
uv sync --frozen
uv run --frozen python src/s-s/evaluate.py --scenario retail_10n_2000sku_v1 --evaluation configs/evaluation/retail2000_restart_smoke.yaml --output runs/baseline-s-s/retail2000-smoke --device cpu --num-envs 2
uv run --frozen python src/s-s/evaluate.py --scenario retail_10n_2000sku_v1 --evaluation configs/evaluation/retail2000_restart_development.yaml --output runs/baseline-s-s/retail2000-development --device cpu --num-envs 2
uv run --frozen python src/s-s/evaluate.py --scenario retail_10n_2000sku_v1 --evaluation configs/evaluation/retail2000_restart_confirmation.yaml --output runs/baseline-s-s/retail2000-confirmation --device cpu --num-envs 2
uv run --frozen python -m common.verify runs/baseline-s-s/retail2000-confirmation --output runs/baseline-s-s/retail2000-confirmation-check.json
```

For a paired learned evaluation, supply the exact reference directory as the
first argument to `python -m common.verify` and the candidate as the second.
The canonical directories are
[`development/`](../../runs/baseline-s-s/20261016-retail2000-restart/development/) and
[`confirmation/`](../../runs/baseline-s-s/20261016-retail2000-restart/confirmation/); both link to dedicated shared run
artifacts. Each contains the native output directory, `native_kpis.pt`,
`metrics.json`, `completion.json`, `provenance.json`, and detailed diagnostics.
The handoff lists native output paths without relying on a latest-directory search.

The source was archived, relocated to a dedicated clean project directory,
installed with the unchanged lockfile in a compute container, and run through the
same public entry point. Every one of the 59 staged source/config inputs matched
its frozen hash. Fresh-process reload from the exported policy config exactly
reproduced all nine native trajectory tensors on eight-day checks for `baseline`,
`retail_18n_100sku_v1`, and `retail_10n_2000sku_v1`. The first complete two-episode
development group also reproduced all nine tensors over 425 days. Native integer
counters and trajectory sums reconciled for every development/final episode.
These checks establish CPU replay and portability; they do not establish GPU
numerical equivalence or final performance on other scenarios.

- [Smoke/reload checks](../../runs/baseline-s-s/20261016-retail2000-restart/smoke-reload-summary.json).
- [Full-horizon repeat](../../runs/baseline-s-s/20261016-retail2000-restart/full-horizon-repeat-verification.json).
- [Development validation](../../runs/baseline-s-s/20261016-retail2000-restart/development-verification.json) and [confirmation validation](../../runs/baseline-s-s/20261016-retail2000-restart/confirmation-verification.json).
- [Artifact/stream audit](../../runs/baseline-s-s/20261016-retail2000-restart/analysis.json) and [frozen source manifest](../../runs/baseline-s-s/20261016-retail2000-restart/frozen-source-sha256.json).
- [Source preservation](../../runs/baseline-s-s/20261016-retail2000-restart/preserved-input-check.json), including unchanged policy, evaluator, verifier, project dependency file and lock.

### Resources, failures and limits

This stage used **zero GPUs**. CPU evaluations and audits ran sequentially in
bounded allocations of four CPUs, with at most 96 GiB requested memory. The
project's eight-GPU cap includes GNN and downstream work; no GPU allocation was
held, no other job was canceled, and no downstream training was launched. The
measured two-episode target smoke took 4.23 seconds at about 0.78 GiB process RSS;
the 425-day pilot took 12.77 seconds at 2.82 GiB. Those measurements preceded the
finite 30-minute full-run limit and 60-minute total allocation budget.
Development evaluation/export took 133.90 seconds
at 19.37 GiB peak child-process RSS;
confirmation took 267.20 seconds at
37.93 GiB. Including failed setup and audit,
verification and the successful artifact audit, actual allocation time was
640 seconds
(0.711 allocated CPU-core-hours and zero
GPU-hours). Scheduler accounting and exact infrastructure commands live only in
[resource evidence](../../runs/baseline-s-s/20261016-retail2000-restart/resource-accounting.json),
[execution notes](../../runs/baseline-s-s/20261016-retail2000-restart/execution-notes.txt) and the campaign `scripts/`.

The local account could not write shared storage and lacked `rsync`, so a reviewed
source archive was transferred through the configured SSH connection. The first
CPU probe failed before any simulation because its container lacked
`/usr/bin/time`. A standard-library timing wrapper in run evidence fixed that
execution issue; it did not alter policy or evaluator source. The failed job and
successful retry are both retained. The initial artifact audit also failed on
its assumption about native summary JSON nesting; a separate corrected audit
reads the native `metrics` mapping and preserves the original failure. These
audit/timing fixes are confined to evidence scripts and do not change evaluation.
All failures are recorded in [failures.json](../../runs/baseline-s-s/20261016-retail2000-restart/failures.json).
There were no failed simulation results substituted for final metrics.

The 64-episode confirmation provides limited statistical precision, especially
for tail risk: CVaR95 uses only 3.2 episode-equivalents. No claim of convergence,
optimality, superiority to tuned (s,S), or generalization is made. Imitation may
now consume this qualified target reference after checking the completed handoff;
PPO must still wait for qualified target-specific imitation parents. The native
reference's successful execution does not guarantee learned-policy fidelity or
PPO improvement. Old baseline and smoke metrics are ineligible for this campaign's
Arena submission.

## Run the example

From the repository root, install the examples package with the existing lockfile:

```bash
uv sync --frozen
uv run --frozen python src/s-s/evaluate.py --scenario baseline --evaluation configs/evaluation/baseline_smoke.yaml --output runs/baseline-s-s/smoke --device cpu --num-envs 2
uv run --frozen python src/s-s/evaluate.py --scenario baseline --evaluation configs/evaluation/baseline_validation.yaml --output runs/baseline-s-s/development --device cpu --num-envs 2
uv run --frozen python src/s-s/evaluate.py --scenario baseline --evaluation configs/evaluation/baseline_confirmation.yaml --output runs/baseline-s-s/reference --device cpu --num-envs 2
```

Use a new output directory for every invocation. Existing output directories are
rejected. `--catalog` defaults to `configs/scenarios`; `--policy` defaults to
`configs/policies/baseline_ss.yaml`. Both can be supplied explicitly. Horizon is
exactly warmup plus measurement from the evaluation configuration. The canonical comparison uses CPU and two environments; world size is one.
The shared evaluator also accepts other ordinary device/environment settings for
exploration, but such runs do not share this reference stream topology. Training
examples can have different training resource counts, while their canonical
comparisons must preserve the reference evaluation topology.

`evaluate.py` uses `load_scenario_components`, `BaselineSSPolicyConfig`, and
`build_policy`. This installed revision has native validated models but no separate
public policy/protocol YAML readers, so YAML mappings are passed directly to
those native models. There is no custom simulator, feasibility processor, or copy
of the native policy. Shared evaluation, persistence, and verification live in the
normally installed [common package](../common/evaluation.py).
No path manipulation or archived source is required.

## Decision and policy contracts

The unchanged baseline scenario has five nodes, seven routes, ten SKUs, and 37
eligible edge/SKU actions. Native observable inventory, aggregate inbound stock,
forecasts, costs, route eligibility, and lead-time information determine the
policy's dynamic reorder requests. The native policy selects primary inbound
routes and calculates its own reorder and order-up-to levels. No learned features,
weights, manual SKU exceptions, or externally supplied thresholds are introduced.

The callable receives native simulator state and returns nonnegative requested
quantities with shape `(batch, 37)` on CPU. Inventory Lab alone computes accepted
shipments, physical transitions, demand, lead times, cost, and KPIs. Saved
`actions.pt` contains pre-feasibility requests;
`realized_inbound_shipments_by_node_sku.pt` contains accepted destination-aggregated
shipments, not requested labels and not pipeline arrivals. Supplier inventory can
legitimately be infinite; action and KPI finiteness checks do not mistake that
native state convention for a failure.

The policy export is the small [native policy configuration](../../runs/baseline-s-s/20261015-reference/policy.yaml),
combined with the fixed scenario digest and dependency revision in the handoff.
There are no learned weights. A fresh process rebuilt the policy from this explicit
export and reproduced all nine trajectory tensors exactly.

## Historical reference protocol and measured results

Inventory Lab revision is fixed at
`7a3370d0421c7ce1c718e4d61f98e82fd3758d7e` by `uv.lock`; it matches the inspected
known-good dependency lock. Execution used Python 3.13.16 and Torch 2.14.1, CPU,
one Torch thread, two environments, and world size one. Package and source hashes,
commands, and detailed runtime provenance are retained under the attempt directory.

| Tier | Episode labels | Episodes | Warmup + measurement | Mean cost | Fill % | Native service % |
|---|---|---:|---:|---:|---:|---:|
| Smoke | 91001–91002 | 2 | 0 + 8 | 113,848.15 | 29.1295 | 60.6250 |
| Development | 40001–40032 | 32 | 60 + 365 | 1,581,429.36 | 91.8939 | 90.7543 |
| Final | 80001–81000 | 1,000 | 60 + 365 | 1,586,309.51 | 91.8119 | 90.7080 |

The 425-period runs do not reset physical state at the warmup boundary. Final
population cost standard deviation (`ddof=0`, used in `metrics.json`) is
**16,868.24**. The unchanged native summary uses sample standard deviation
(`ddof=1`): **16,876.68**. Final upper-tail CVaR95 is **1,621,166.29**, the mean of
the largest 50 episode costs. For small diagnostics the helper averages the largest
`ceil(0.05 * episodes)` observations. Fill and service are means of native
per-episode KPIs, multiplied by 100; they are not recomputed with new denominators.

Mean native cost components were:

| Component | Mean cost |
|---|---:|
| Holding | 358,283.55 |
| Lost sales | 451,304.50 |
| Fixed ordering | 232,840.02 |
| Variable ordering | 202,403.35 |
| Shipping | 341,478.14 |

Native float32 accumulation can produce small rounding differences between summed
components and the separately accumulated total. Trajectory-to-counter checks use
explicit numerical tolerances for floating-point sums and exact equality for
integer counters.

Mean requested quantity was 210,161.92 units per measured episode; mean accepted
quantity was 202,403.35. Mean positive requested/accepted action lines were
1,766.936 / 1,730.615, with 220.471 constraint-binding lines. These distinct native
counters must not be treated as interchangeable order counts.

### Retailer/SKU and late-window review

All eleven demanded retailer/SKU pairs were checked in every final episode, both
for all 365 measured periods and for the last 125 periods (zero-based periods
300–424). Raw per-episode results contain 22,000 pair/window rows. Their full
[summary](../../runs/baseline-s-s/20261015-reference/pair-window-summary.csv)
is retained alongside the raw Parquet evidence.

| Node / SKU | Measured fill % | Last-125 fill % | Measured service % | Last-125 service % |
|---|---:|---:|---:|---:|
| 3 / 1001 | 92.2202 | 92.2797 | 84.9647 | 85.0632 |
| 3 / 1002 | 92.3966 | 92.3619 | 85.3814 | 85.3728 |
| 3 / 1003 | 92.2422 | 92.3204 | 84.9789 | 85.1128 |
| 3 / 1005 | 91.8981 | 91.8972 | 84.4296 | 84.4496 |
| 3 / 1007 | 92.0901 | 92.0763 | 84.5923 | 84.6096 |
| 4 / 1001 | 90.5438 | 90.6170 | 79.6359 | 79.5400 |
| 4 / 1003 | 90.6155 | 90.6417 | 79.7951 | 79.6792 |
| 4 / 1004 | 90.8697 | 90.8601 | 80.6208 | 80.6704 |
| 4 / 1008 | 90.6581 | 90.6925 | 79.9578 | 79.9416 |
| 4 / 1009 | 94.5990 | 94.5815 | 89.4282 | 89.3464 |
| 4 / 1010 | 91.0087 | 90.9906 | 80.3762 | 80.3880 |

No material late-window collapse is apparent in these averages: the largest
service decrease is approximately 0.116 percentage points. Node 4's lower service
on several SKUs remains an explicit comparator limitation. Native aggregate
service averages all twenty retailer/SKU slots, including nine without demand;
the equal-weight mean over eleven demanded pairs is 83.1055% measured and 83.1067%
late. Those diagnostic means are intentionally distinguished from the authoritative
90.7080% native aggregate. Aggregate fill is demand-weighted within each episode,
so it also differs from an equal-weight mean of pair fill rates.

## Validation and evidence

Generated `runs/` evidence is excluded from a clean checkout. Dated links below
identify this measured attempt; the source/configuration commands above generate
new evidence without requiring those artifacts.

The canonical attempt is [20261015-reference](../../runs/baseline-s-s/20261015-reference/).
The exact final native directory is
`runs/baseline-s-s/20261015-reference/final/baseline/20261015_145347/`.
All execution tiers exited successfully; the final evaluation plus evidence export
took approximately 160.02 seconds. Smoke is only a wiring check; the complete
1,000-episode run establishes baseline proof of life.

- [Canonical metrics](../../runs/baseline-s-s/20261015-reference/metrics.json): exactly the five required metric keys.
- [Handoff](../../runs/baseline-s-s/20261015-reference/handoff.json): explicit final/development paths, policy hash, stream contract, and trajectory hashes.
- [Final validation](../../runs/baseline-s-s/20261015-reference/final-validation.json): all episodes, native integer counters, and raw-trajectory reconciliation.
- [Full-horizon repeat](../../runs/baseline-s-s/20261015-reference/full-horizon-repeat-check.json): labels 40001–40002 repeated as their original two-row rollout group; all nine tensors exactly equal.
- [Export/reload](../../runs/baseline-s-s/20261015-reference/export-reload-check.json): native policy export loaded in a fresh process, all nine smoke tensors exactly equal.
- [Relocation](../../runs/baseline-s-s/20261015-reference/relocation-check.json): a clean source/configuration copy, independently installed from the unchanged lock, ran the documented CPU smoke command and reproduced all nine tensors exactly.

The native directory contains `summary.json`, `episodes.parquet`,
`node_sku_kpis.parquet`, `execution_identity.json`, `manifest.json`, and all nine
trajectory files with their native tensor schema. The enclosing `final/` directory
also contains original-dtype `native_kpis.pt`, `demanded_pair_windows.parquet`,
`provenance.json`, `completion.json`, `metrics.json`, and `handoff.json`.

To independently check final evidence:

```bash
uv run --frozen python -m common.verify runs/baseline-s-s/20261015-reference/final --output runs/baseline-s-s/final-check.json
```

To verify a future learned comparator, pass its evaluation directory as the second
positional argument. The verifier requires matching scenario/execution identity,
revision, topology, horizon, ordered episode labels, and exact actual demand and
lead-time tensors. `--identical` additionally checks every trajectory for repeat
or reload validation. Matching seed lists alone is insufficient: the native random
streams depend on the ordered two-environment rollout groups. Episode records
retain rollout-group, demand, and lead-time stream seeds and batch-row identities.

## Limitations, corrections, and next step

The initial native manifest convenience function unexpectedly performed read-only
Git revision/status probes. No Git writes were made. The final source uses the
public `ExperimentManifest` constructor directly, avoiding those probes. This
metadata-only correction was checked by full-horizon repeat and relocated smoke;
all trajectory tensors remain identical. Original run evidence was preserved.
The initial sandbox launch failure and this deviation are recorded in run review
notes. There were no failed simulation runs or metrics substituted from history.

The historical approximately 1.5866-million baseline cost came from a different
set of episodes and is contextual only. This experiment makes no claim of
convergence, optimality, superiority to optimized (s,S), or generalization to
other scenarios. The subsequent imitation and PPO reports provide paired
policy-difference confidence intervals using episodes as sampling units and
preserving this reference stream grouping.

Proceed to [baseline imitation](../imitation/README.md) using this
explicit handoff and separate teacher train/validation labels. Then
[baseline PPO](../ppo/README.md) should consume the fidelity-qualified
imitation bundle. Both subsequent stages now have their own implementations,
measured reports, and explicit handoffs.

## Native API refactor verification (2026-10-15)

The updated entry points passed 8-day CPU smoke validation on the baseline,
18-node/100-SKU and 10-node/2,000-SKU scenarios, including policy reload and
matched native evaluation. The baseline imitation and PPO smoke policy tensors
match their pre-refactor versions exactly. Runtime/configuration, teacher
collection, distributed sums, evaluation summaries and manifest construction
now use native APIs where applicable. Evaluation cost SD follows the native
sample definition; earlier result tables retain their recorded population SD.
These checks do not replace the historical serious runs or validate GPU/DDP
execution. Commands, configurations, comparisons and limitations are recorded
in the generated [refactor evidence](../../runs/native-api-refactor/README.md).

## Readability cleanup verification (2026-10-15)

The formatted and reorganized code passed local eight-day CPU smoke checks.
Teacher data, trained policy tensors, evaluation metrics/trajectories and paired
comparison reports match the pre-cleanup outputs exactly. Invalid evidence also
fails under `python -O`. No Arena or GPU execution was used. Exact commands,
outputs and limitations are in the generated
[cleanup evidence](../../runs/readability-cleanup/README.md).
