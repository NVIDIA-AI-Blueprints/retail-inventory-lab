# Threshold-scaled (s,S) policy for 97% native service

**Completed and verified on CUDA.** The frozen policy achieved **99.6843% native
service**, **99.7617% fill**, and mean cost **16,121,494.06** over 64 confirmation
episodes. It exceeded the 97% service target and reduced cost **23.26%** relative
to the matched GPU parent. All 17 development settings, native counter checks,
actual stream pairing and full-horizon policy reload checks passed.

Experiment: `experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52`.
Parent: `experiment-de15a62a-43de-4e8a-be6a-b81c8e7fa773`.
Current Arena developer job: `subagent-run-f4c87dd2-96a8-4fbe-84fc-cb2892a5bda4`.

## Canonical CUDA results

The selected setting is **`reorder_scale: 1.5`, `gap_scale: 0.75`**
(candidate 14). It had the lowest measured development cost among all qualifying
settings in the declared search. The YAML was frozen at **2026-10-25 12:08:14 UTC**,
then reloaded and replayed before confirmation. There was no confirmation tuning.
Its SHA-256 is `2b79cea8e05f456ab903eebcec7a5041c1b3c3eb376d5892d106db0175447bde`.

| Set | Policy | Mean cost | Fill (%) | Native service (%) |
|---|---|---:|---:|---:|
| Development, 32 | GPU parent | 20,999,229.44 | 94.9103 | 95.8210 |
| Development, 32 | Frozen candidate | 16,122,338.00 | 99.7613 | 99.6838 |
| Confirmation, 64 | GPU parent | 21,008,295.69 | 94.9048 | 95.8216 |
| Confirmation, 64 | Frozen candidate | 16,121,494.06 | 99.7617 | 99.6843 |

Mean service exceeds the target by **2.6843 percentage points**. The paired cost
difference (candidate minus parent) is **−4,886,801.625** per measured episode;
service improves **3.8627 pp**, and fill improves **4.8569 pp**.

| Quantity | Mean | 95% trajectory bootstrap interval | 95% rollout-pair bootstrap interval |
|---|---:|---:|---:|
| Service (%) | 99.6843 | [99.6803, 99.6883] | [99.6798, 99.6888] |
| Fill (%) | 99.7617 | [99.7576, 99.7658] | [99.7571, 99.7663] |
| Paired cost difference | -4,886,801.62 | [-4,951,967.25, -4,821,333.05] | [-4,956,007.47, -4,818,147.82] |
| Paired service difference (pp) | 3.8627 | [3.8338, 3.8917] | [3.8326, 3.8940] |
| Paired fill difference (pp) | 4.8569 | [4.8116, 4.9021] | [4.8095, 4.9046] |

Neither service interval crosses 97%. These are conditional sampling intervals,
not a population guarantee or evidence of robustness to a changed scenario.

The exact five Arena metrics come only from the canonical child confirmation:

| Metric key | Exact value |
|---|---:|
| `mean_total_cost` | 16121494.0625 |
| `mean_fill_rate_percentage` | 99.76170444861054 |
| `mean_service_level_percentage` | 99.68433640897274 |
| `total_cost_std` | 18162.808987419652 |
| `cvar_95_total_cost` | 16159345.375 |

[results.csv](../../runs/s-s-service-97/results.csv) is byte-identical
to that confirmation's native-derived metric export. Native cost SD uses sample
SD (`ddof=1`); native CVaR95 integrates exactly the worst 5% probability mass.
At 64 episodes this is three full episodes plus 0.2 of the fourth, divided by 3.2.
Percentages are means of native per-episode KPIs times 100. Cost covers the 365
measured days, excluding warmup, in scenario cost units.

### Cost tradeoff

| Native component | GPU parent | Candidate | Difference |
|---|---:|---:|---:|
| holding_cost | 2,389,891.86 | 4,158,624.57 | +1,768,732.71 |
| lost_sales_cost | 7,758,073.20 | 362,831.37 | -7,395,241.82 |
| fixed_cost | 745,127.22 | 967,091.88 | +221,964.66 |
| variable_cost | 0.00 | 0.00 | +0.00 |
| shipping_cost | 10,115,203.06 | 10,632,945.70 | +517,742.64 |

Higher holding, fixed-order and shipping costs are outweighed by lower lost-sales
cost. This interpretation comes from native component totals; no costs were
reweighted for selection. Separate float32 native accumulations can differ
slightly from a separately summed component total. Mean requested quantity was
30,386,744.38 units versus 30,379,812.78 accepted; parent values were
29,879,084.31 requested and 28,900,653.72 accepted. Native constraint-binding
frequency fell from 0.054644 to 0.000764.

### Complete development trace

All rows use the same 32 CUDA development episodes. Rows 00–11 are the coarse
grid; rows 12–16 are the declared, clipped, unique refinement points around
`(1.5,0.5)`. Every row passed native reconciliation and exact exogenous pairing.

| ID | Reorder scale | Gap scale | Mean cost | Fill (%) | Service (%) | ≥97% |
|---|---:|---:|---:|---:|---:|---|
| 00 | 1 | 1 | 20,999,229.44 | 94.9103 | 95.8210 | no |
| 01 | 1.5 | 1 | 16,227,745.66 | 99.7255 | 99.6714 | yes |
| 02 | 1 | 0.5 | 20,893,373.00 | 94.9901 | 95.1890 | no |
| 03 | 1 | 2 | 19,987,206.38 | 96.1288 | 97.1426 | yes |
| 04 | 1.5 | 0.5 | 16,174,222.09 | 99.7838 | 99.6856 | yes |
| 05 | 1.5 | 2 | 16,919,064.69 | 99.7556 | 99.7456 | yes |
| 06 | 2 | 0.5 | 17,963,921.56 | 99.9846 | 99.9643 | yes |
| 07 | 2 | 1 | 17,929,514.44 | 99.9869 | 99.9717 | yes |
| 08 | 2 | 2 | 18,659,349.31 | 99.9905 | 99.9808 | yes |
| 09 | 3 | 0.5 | 22,163,334.38 | 99.9993 | 99.9980 | yes |
| 10 | 3 | 1 | 22,131,763.00 | 99.9995 | 99.9986 | yes |
| 11 | 3 | 2 | 22,864,606.31 | 99.9997 | 99.9992 | yes |
| 12 | 1.25 | 0.5 | 16,331,897.03 | 98.9505 | 98.7979 | yes |
| 13 | 1.25 | 0.75 | 16,415,996.09 | 98.8336 | 98.7990 | yes |
| 14 | 1.5 | 0.75 | 16,122,338.00 | 99.7613 | 99.6838 | yes |
| 15 | 1.75 | 0.5 | 17,000,169.69 | 99.9558 | 99.9168 | yes |
| 16 | 1.75 | 0.75 | 16,916,686.94 | 99.9551 | 99.9220 | yes |

The [complete trace](../../runs/s-s-service-97/search-trace.json) retains native
SD/CVaR and policy hashes. The final selection is minimum cost **among the 17
evaluated points**, not a continuous or global optimum. The lower gap bound and
coarse reorder spacing limit conclusions about unexplored settings.

### Subgroups and late-window behavior

The last 125 days had mean native-style service **99.6857%** and fill **99.7631%**,
versus **95.8288%** and **94.9245%** for the GPU parent. There is no observed
aggregate late-window deterioration.

The table below first averages each demanded node/SKU pair over the 64 episodes,
then summarizes the 2,000 pairs per retailer. Pair fill is an equal-weight
subgroup diagnostic and differs from aggregate demand-weighted episode fill.

| Window | Retailer index | Mean pair service (%) | Pair service p05 (%) | Worst pair service (%) | Mean pair fill (%) |
|---|---:|---:|---:|---:|---:|
| measurement | 6 | 99.7233 | 99.4991 | 99.3193 | 99.6150 |
| measurement | 7 | 99.6951 | 99.4735 | 99.3579 | 99.5965 |
| measurement | 8 | 99.6586 | 99.4478 | 99.1909 | 99.5659 |
| measurement | 9 | 99.6603 | 99.4735 | 99.3236 | 99.5717 |
| late | 6 | 99.7240 | 99.4875 | 99.2000 | 99.6396 |
| late | 7 | 99.6845 | 99.4250 | 99.2000 | 99.6101 |
| late | 8 | 99.6626 | 99.4250 | 99.1875 | 99.5919 |
| late | 9 | 99.6717 | 99.4625 | 99.2250 | 99.6014 |

All 8,000 pair means exceeded 97% in both windows. This does **not** imply every
pair in every episode achieved the target: 10 of 512,000 measured episode/pair
rows fell below 97%, with a worst value of **96.4384%**. In the late window,
2,274 of 512,000 rows fell below 97%, with a worst value of **94.4000%**. The
shorter window has more variable per-pair rates. The
[additional diagnostics](../../runs/s-s-service-97/additional-diagnostics.json)
retain these tails by node. All **1,024,000** raw child pair/window rows, matched
pair summaries, and native node/SKU Parquet files are retained.

## Hypothesis and exact policy change

The falsifiable hypothesis is that two interpretable threshold multipliers can
raise mean native service to at least 97% on `retail_10n_2000sku_v1`. Among measured
development settings meeting that target, select the lowest mean native cost.
This is an aggregate service constraint, not a per-SKU guarantee.

The installed native `BaselineSSPolicyConfig` exposes only the policy kind.
[policy.py](policy.py) therefore subclasses the public native
`BaselineSSPolicy.compute_reorder_levels` method. Given its dynamic reorder point
`s` and gap `Q = S-s`, the example computes:

```
s_new = ceil(reorder_scale * s)
Q_new = ceil(gap_scale * Q)
S_new = s_new + Q_new
```

At unit multipliers the method returns the original tensors exactly. Zero-demand
lines remain zero. The inherited native request rule orders `max(S_new-IP, 0)`
when `IP <= s_new`, using the native inventory-position calculation and primary
inbound routes. No SKU-specific exceptions or learned parameters are introduced.

Inventory Lab retains ownership of observations, forecasts, costs, demand, lead
times, accepted shipments, physical constraints, transitions and KPIs. This
example does not modify the installed package. The graph has 10 nodes, 16 routes,
2,000 SKUs and 24,000 eligible edge/SKU actions. Native state and forecasts feed
the deterministic policy; requested actions have shape `(2, 24000)` and float32
dtype. Accepted shipments are recorded separately from requests.

## Declared search and selection

The original bounds are `reorder_scale` in [1,3] and `gap_scale` in [0.5,2].
The coarse grid is `{1,1.5,2,3} × {0.5,1,2}`: 12 settings including the untuned
control. Candidate IDs are fixed before execution: unit control first, `(1.5,1)`
second, then remaining Cartesian points in ascending order.

After every coarse setting completes and verifies, the minimum-cost qualifying
point becomes the one refinement center. Evaluate unseen clipped offsets
`{-0.25,0,0.25}` on both axes, at most eight additional settings. Do not recenter.
After every required refinement finishes, select the minimum mean cost among
settings with `mean_service_level_percentage >= 97.0`, with no tolerance. Ties
break by lower reorder multiplier and then lower gap multiplier. No qualifying
point, failed verification or an incomplete stage prevents successful selection.
There is no selection based on job completion order.

Each setting uses all 32 fixed development episodes and common random streams.
The frozen configuration is exported before a fresh-process full-horizon replay
and before either canonical parent or child confirmation. Confirmation never
selects or retunes parameters. Parent CPU confirmation results were already known
when planning; they are contextual, not the canonical CUDA comparator.

Predeclarations and immutable source snapshots:

- [Initial search](../../runs/s-s-service-97/predeclaration.json).
- [CUDA amendment](../../runs/s-s-service-97/gpu-predeclaration.json).
- [Parallel execution amendment](../../runs/s-s-service-97/README.md).
- [Parallel source hashes](../../runs/s-s-service-97/README.md) and
  [staging verification](../../runs/s-s-service-97/parallel-staged-source-check.json).

## Evaluation contract and CUDA proof

| Purpose | Episodes | Labels | Warmup + measured days |
|---|---:|---|---:|
| Wiring / each GPU launch smoke | 2 | 21690001–21690002 | 0 + 8 |
| Full-horizon pilot / frozen replay | 2 | 21640001–21640002 | 60 + 365 |
| Development, each candidate and GPU parent | 32 | 21640001–21640032 | 60 + 365 |
| Frozen child and matched GPU parent confirmation | 64 each | 21680001–21680064 | 60 + 365 |

All serious episodes are 425 continuous simulated days, without a physical reset
at the warmup boundary. There is no gradient training. Base seed is 42. Each
process has two environments, ordered consecutive rollout pairs, world size one
and one Torch thread. Parallelism is across candidates only. The locked Inventory
Lab revision is `7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`; native scenario and
execution identities remain recorded in each handoff.

[evaluate.py](evaluate.py) requires CUDA by default and rejects unavailable CUDA
without fallback. A decision wrapper checks every live simulator tensor, demand
and lead-time forecast, graph action index and returned action on every policy
call. Each `device-audit.json` records dtype, shape, device, call count, GPU model,
CUDA version and peak allocated CUDA memory. Float32 state/actions and int64
counters remain native. Retained trajectories move to CPU after native simulation
for persistence; this is not CPU simulation.

Each worker is explicitly bound to a distinct GPU in its command evidence.
Eight simultaneous launch smokes reproduced all nine native trajectory tensors
exactly across the eight GPUs. Subsequent comparisons require exact actual demand
and lead-time tensor equality, not merely matching label lists.

[verify.py](verify.py) loads saved native counters onto CPU for offline comparison
with CPU trajectory exports. It reuses the shared native-counter validation,
reconciliation tolerances and stream comparison; no historical reader is changed.
It also requires complete CUDA call-count evidence. The unit-multiplier control
must replay the GPU parent's entire 32-episode trajectory set exactly.

## Uncertainty and diagnostics

After confirmation, [analyze.py](analyze.py) computed percentile bootstrap 95%
intervals from 20,000 resamples with seed 970042. Units are complete trajectories,
with a second analysis resampling consecutive rollout pairs to respect shared
group RNG structure. It reports absolute native service and fill separately,
paired cost/service/fill differences, and whether service uncertainty crosses 97%.
These intervals are conditional on the frozen policy and scenario.

Demanded node/SKU diagnostics cover all 8,000 retailer/SKU pairs, both all 365
measured days and the last 125 days (zero-based days 300–424). Node summaries,
pair means, lower tails, worst service and counts below 97% expose aggregation
limits. They do not replace native per-episode KPIs.

## Execution history and evidence

The first CPU campaign was canceled when the user required CUDA. Its evidence is
preserved and excluded from canonical selection and comparison. A single-GPU
CUDA parent development run then completed and verified. It is reused only after
checking unchanged evaluator/policy/shared source, dependency and protocol hashes.
The sequential GPU job was canceled for the eight-GPU amendment; partial candidate
outputs remain separate and are not reused as complete results.

The completed parallel allocation used eight H100 GPUs, 32 CPUs and 384 GiB host memory,
with a 45-minute cap (at most six allocated GPU-hours for that job). Observed
parent peak host RSS was about 28.1 GiB; 48 GiB per concurrent worker provides
export and verification headroom. No unrelated job was canceled or resumed.
All large evidence remains on shared storage, linked beneath this run directory.
Historical `details.pt.gz` archives, readers and direct links remain untouched.

A failed initial import check, a GPU container visibility failure before simulation,
and a CPU-oriented offline verifier device mismatch are retained in
[failures.json](../../runs/s-s-service-97/failures.json). The CUDA simulator pilot
itself completed successfully; the experiment-scoped offline verifier subsequently
reconciled it without changing native tolerances.

Canonical parallel evidence is under
[parallel/results](../../runs/s-s-service-97/parallel/results/).
The reused GPU parent development is under
[cuda/results/parent/development](../../runs/s-s-service-97/cuda/results/parent/development/).
CPU history is under [evidence](../../runs/s-s-service-97/evidence/).

## Verification, resource accounting and complete artifacts

The parallel job completed in **617 scheduler seconds** (595.89 seconds inside
the campaign runner), using **1.3711 allocated GPU-hours**. Counting every GPU
probe and the canceled sequential CUDA job, this experiment used **1.4261
allocated GPU-hours** and **6.0544 allocated CPU-core-hours** across scheduler
allocations. These totals include idle allocated GPUs during export and analysis;
local CPU checks are additional. Peak parallel step RSS was **273.66 GiB**, below
the 384 GiB allocation. Actual concurrency reached eight GPUs, with no overlap
between replacement jobs and no experiment allocation above the cap.
[Resource accounting](../../runs/s-s-service-97/resource-accounting.json),
[raw scheduler records](../../runs/s-s-service-97/scheduler-accounting.txt),
[GPU telemetry](../../runs/s-s-service-97/parallel/gpu-utilization.csv) and
[execution notes](../../runs/s-s-service-97/parallel-execution-notes.txt) preserve
the operational evidence. Large parallel results occupy about 248 GiB on shared
storage; small exports and direct links remain under the requested run directory.

The canonical parent and child each completed 64 episodes and **13,600 checked
CUDA policy calls**. Both used an NVIDIA H100 80GB HBM3 with CUDA 13.0, float32
state/actions and int64 counters. The child peak allocated CUDA memory was
1,941,532,160 bytes. Runtime package versions were Inventory Lab 0.2.0, Torch
2.14.1, NumPy 2.5.4, pandas 3.0.6, pydantic 2.14.1 and PyYAML 6.0.3.
The scenario source digest is
`034774b9b128c85999a0f782276d656c0736fdd4bc8c83de0e16c5d3a0bb2f20` and
execution digest is
`387c7fc8e09cffc9d3348ce50c653eb29b46b8966fd49eb608035c5e337c3ea6`.

Development and confirmation have disjoint labels and 32/64 distinct named
stream seeds respectively. [GPU stream topology](../../runs/s-s-service-97/gpu-stream-topology.csv)
records ordered group identities, rows and named seeds; the
[stream audit](../../runs/s-s-service-97/gpu-stream-audit.json) records disjointness.
Every candidate and confirmation comparison also checked actual saved demand
and lead-time tensors for exact equality. Cross-device CPU/GPU exogenous identity
was **not** established, so historical CPU figures are excluded from paired
comparisons. GPU and CPU seed labels alone are insufficient.

Canonical evidence links:

- [Child confirmation](../../runs/s-s-service-97/parallel/results/confirmation/) and
  [matched GPU parent](../../runs/s-s-service-97/parallel/results/parent-confirmation/).
- [Confirmation reconciliation and pairing](../../runs/s-s-service-97/README.md).
- [Frozen full-horizon replay](../../runs/s-s-service-97/README.md):
  all nine tensors exactly reproduced for the first full development pair.
- [Selection and freeze](../../runs/s-s-service-97/README.md),
  [portable policy](../../configs/policies/retail2000_ss_service97.yaml), and
  [uncertainty/comparison](../../runs/s-s-service-97/parallel/results/analysis/comparison.json).
- [Native episode CSV](../../runs/s-s-service-97/parallel/results/analysis/confirmation-episodes.csv),
  [paired demanded-SKU windows](../../runs/s-s-service-97/parallel/results/analysis/paired-pair-windows.csv),
  and [node summaries](../../runs/s-s-service-97/parallel/results/analysis/subgroups.csv).
- [Artifact inventory](../../runs/s-s-service-97/artifact-inventory.json) and
  [completed handoff](../../runs/s-s-service-97/README.md).

Each evaluation directory contains `metrics.json`, `completion.json`,
`provenance.json`, `handoff.json`, `native_kpis.pt`, `device-audit.json`,
`demanded_pair_windows.parquet`, and the native output directory named by its
handoff. Native outputs include summary, execution identity, manifest, episode
and node/SKU Parquet files, plus nine trajectory tensors and their schema.
Per-episode counters retain native dtypes. Hashes, commands, labels and actual
rollout metadata are retained; no compact summary substitutes for raw evidence.

## Reproduce

Use the existing locked uv environment and a CUDA-capable machine. Choose fresh
output directories and retain sufficient disk space for complete native evidence.
These portable commands use one GPU for each evaluation; a scheduler is not
required by the policy or evaluator.

```bash
uv sync --frozen
uv run --frozen python src/s-s-service-97/check_policy.py
uv run --frozen python src/s-s-service-97/evaluate.py --device cuda --policy configs/policies/retail2000_ss_service97.yaml --evaluation configs/evaluation/retail2000_restart_smoke.yaml --output runs/s-s-service-97/reproduce-smoke
uv run --frozen python src/s-s-service-97/evaluate.py --device cuda --untuned --policy configs/policies/retail2000_ss_service97.yaml --evaluation configs/evaluation/retail2000_restart_development.yaml --output runs/s-s-service-97/reproduce-parent-development
uv run --frozen python src/s-s-service-97/evaluate.py --device cuda --policy configs/policies/retail2000_ss_service97.yaml --evaluation configs/evaluation/retail2000_restart_development.yaml --output runs/s-s-service-97/reproduce-development
uv run --frozen python src/s-s-service-97/verify.py runs/s-s-service-97/reproduce-parent-development runs/s-s-service-97/reproduce-development --output runs/s-s-service-97/reproduce-development-verification.json
uv run --frozen python src/s-s-service-97/evaluate.py --device cuda --untuned --policy configs/policies/retail2000_ss_service97.yaml --evaluation configs/evaluation/retail2000_restart_confirmation.yaml --output runs/s-s-service-97/reproduce-parent-confirmation
uv run --frozen python src/s-s-service-97/evaluate.py --device cuda --policy configs/policies/retail2000_ss_service97.yaml --evaluation configs/evaluation/retail2000_restart_confirmation.yaml --output runs/s-s-service-97/reproduce-confirmation
uv run --frozen python src/s-s-service-97/verify.py runs/s-s-service-97/reproduce-parent-confirmation runs/s-s-service-97/reproduce-confirmation --output runs/s-s-service-97/reproduce-confirmation-verification.json
uv run --frozen python src/s-s-service-97/analyze.py --candidate runs/s-s-service-97/reproduce-confirmation --parent runs/s-s-service-97/reproduce-parent-confirmation --output runs/s-s-service-97/reproduce-analysis
```

To reproduce the full declared search on eight available GPUs, first create the
native parent development run above, then run:

```bash
uv run --frozen python src/s-s-service-97/search.py --devices 0,1,2,3,4,5,6,7 --parent-development runs/s-s-service-97/reproduce-parent-development --output runs/s-s-service-97/reproduce-search
```

The executed parallel driver is preserved verbatim in run evidence. It was
promoted into [search.py](search.py) after execution; the only functional change
serializes the two confirmation processes when a reproducer supplies only one
GPU. Eight-GPU behavior is unchanged; see
[promotion record](../../runs/s-s-service-97/portable-driver-promotion.json).
Scheduler scripts, exact staged archive and command logs remain in execution
evidence. `--untuned` constructs the native parent and ignores the threshold
multipliers for decisions. Focused configuration/threshold/reload checks, CUDA
no-fallback rejection, scoped Ruff checks and exact trajectory replay all passed.

## Decision and limits

Accept this frozen bundle as a qualified **97% aggregate-service (s,S) example**
for this scenario and protocol. It improves both measured cost and service over
the matched untuned GPU parent. Preserve the bundle and canonical confirmation;
any further search should be a separately declared experiment, with new held-out
confirmation evidence rather than retuning on these results.

The search is deliberately bounded, has one refinement center and no independent
seed-set replication. The sample mean and narrow intervals do not guarantee
performance on future demand models, altered lead times/costs, other scenarios,
or every SKU/episode. CVaR95 has only 3.2 episode-equivalents of tail support.
Historical CPU confirmation was known during planning, and prior CPU pilot
results were exposed before the GPU amendment; the unchanged declared grid and
CUDA-only selection rule limit but do not erase that history. No claim of global
optimality, cross-device trajectory equivalence or universal 97% service is made.
