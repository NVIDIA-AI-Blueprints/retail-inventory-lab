# Rolling-horizon continuous cuOpt LP inventory policy

## Completed target evaluation: retail_10n_2000sku_v1

The frozen corrected **v2-eoq150** policy completed **32 development and 64 final
episodes**, with daily continuous cuOpt GPU LP decisions and Inventory Lab's native
CPU simulator. It met the registered cost/service comparison criteria against
native SS. Implementation and matched execution are complete. **H28 horizon
adequacy remains unresolved**; no optimum or practical plateau is established.
Parameters, horizon and selection did not change after the expanded-evaluation freeze.

Final mean cost differs from SS by **-23.86%**.
The paired-group approximate 95% absolute cost-difference interval is
**[-5,103,231.79, -4,969,491.50]**.
Aggregate and local cost/service tradeoffs are retained below.

**Arena judge: use exactly
runs/cuopt-lp/20261016-retail2000-restart/final-metrics.json.**
It copies completed native64 confirmation metrics exactly. Development, capped
pilot, smoke and historical baseline metrics are ineligible. Different scenarios'
costs are not leaderboard-comparable.

- [Final metrics](../../runs/cuopt-lp/20261016-retail2000-restart/results.csv), [handoff](../../runs/cuopt-lp/20261016-retail2000-restart/README.md), [publication audit](../../runs/cuopt-lp/20261016-retail2000-restart/README.md)
- [Frozen bundle](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/frozen/policy.json), [config](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/frozen/policy.yaml), [source](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/frozen/source.tar), [freeze](../../runs/cuopt-lp/20261016-retail2000-restart/README.md)
- [Final native comparison](../../runs/cuopt-lp/20261016-retail2000-restart/full-final-aggregate/comparison/comparison.json), [development comparison](../../runs/cuopt-lp/20261016-retail2000-restart/full-dev-aggregate/comparison/comparison.json)
- [Preserved capped report](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/report-before.md), [checkpoint handoff](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-cap-update/checkpoint-handoff.json)

Experiment: experiment-ec822473-f044-42f7-9310-160d4cc10539.
Dispatch: subagent-run-a7851add-ad3a-47c9-9b0f-6c1e7ae6c68b.
Bundle SHA256: f1d92def59500d4ef18f2fb0a4c70629679fae37d15fd004ec3d845218dc824b.
Source SHA256: 3711ad0cdb9b5ce5b955a554094a01b1a578cb38e9c7cf0e47b00bcc3d9e407b.
Config SHA256: 5cc2e0ac2b382dcb019f2dd5965d36f37210ec9c01908cfe40b380b4a3398d47.

Fixed settings: H28; retailer safety 2.25, upstream safety 0, safety-shortfall
coefficient 5; review cap 14, review strength 2, lead-time alignment, EOQ scale1.5,
throughput floor1.0 and review safety window. The full joint model is retained
(SKU block size 0). Solver settings remain PDLP with the recorded strict gates.

## Fixed protocols and controls

Development labels: 21640001–21640032. Final labels: 21680001–21680064.
Each episode has 60 warmup days immediately followed by 365 measured days without
a physical reset. Late service covers days 300–424. Simulation horizon 425 is
separate from planning horizon 28, which remains constant at the cutoff. No training.

Each native process uses CPU, two ordered environments, world size one and one
Torch thread. Only complete consecutive pairs are sharded. Development pair0
was reused after exact bundle/source/runtime/protocol proof. All other development
and final pairs were fresh after freeze. Native action replay aggregates the full
samples and reproduces all nine trajectory tensors bitwise. Actual demand and
lead-time tensors, ordered group metadata, scenario/execution identity, native
revision, windows and counters match controls. Shard SDs are never averaged.

Controls are native SS and repaired PPO coefficient 0.1/update 400, seeds 42/43.
PPO hashes are 03bc2b9a590fe7c7582e9f62bf09deebcdcd7e1722d742282d0fee242965f0c4
and 305f7a396661b9b1740ad192b125c5645fe5c34bfbf22a7813197c9eb3f0a3d6.
Published repaired PPO confirmation uses different labels 31680001–31680064;
ordinary frozen deterministic CPU callbacks were rerun on the exact 2164/2168
labels. Both development first pairs reproduce the earlier native reload's nine
tensors exactly. Old update 300 and ongoing tech-blog work are not substituted.
[Comparator freeze](../../runs/cuopt-lp/20261016-retail2000-restart/README.md),
[development audits](../../runs/cuopt-lp/20261016-retail2000-restart/full-dev-control-audit/shared),
[final audits](../../runs/cuopt-lp/20261016-retail2000-restart/full-final-control-audit/shared), and
[sharding proof](../../runs/cuopt-lp/20261016-retail2000-restart/full-final-aggregate/out/sharding-audit.json) retain evidence.

CPU aggregation and uncertainty use the existing cuOpt image with zero GPUs
requested because it includes SciPy. Its native Python, Inventory Lab, Torch,
NumPy and pandas versions are identical to the comparator image; it is already
the candidate's rollout runtime. No package or simulator was changed.
[Runtime comparison](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/analysis-runtime-choice.json)
and [known-answer/native-statistic checks](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/analysis-runtime-proof.json)
record this choice. Full native action replay supplies the matched transition
control across every original shard tensor.

The candidate was already selected from the capped exploratory pilot.
Expanded outcomes could not trigger economic tuning or reselection. Final streams
had prior comparator exposure: this is **not a newly blind holdout**.

## Final 64-episode native outcomes

| Policy | Native mean cost | Sample SD | CVaR95 | Fill % | Service % |
|---|---:|---:|---:|---:|---:|
| Native (s,S) | 21,108,312.62 | 276,961.93 | 21,570,927.62 | 94.8339 | 95.7724 |
| Repaired PPO400 seed42 | 19,247,222.62 | 218,165.68 | 19,586,977.38 | 96.3901 | 96.7996 |
| Repaired PPO400 seed43 | 19,264,626.19 | 219,518.20 | 19,631,572.75 | 96.3494 | 96.7395 |
| Frozen cuOpt H28 | 16,071,950.98 | 45,019.49 | 16,165,986.62 | 99.7397 | 99.6744 |

Native fill rate aggregates served and demanded units within each episode.
Native service level averages stockout-free periods over retailer/SKU pairs;
zero-demand periods count as stockout-free. It does not include supplier or DC
slots. The demanded-pair diagnostics expose the distribution across all 8,000
retailer/SKU pairs while retaining these native definitions.

Native cost SD uses sample correction one; sample/population ratios are sqrt(64/63)
and sqrt(32/31) for the final and development samples. Historical population SD
remains labeled in the JSON evidence. Native CVaR95 uses fractional tail mass:
64 episodes supply only 3.2 episode-equivalents in the upper 5% tail.

Primary paired mean intervals use Student t across 32 complete native rollout
group means (16 for development). All five Arena metrics also have 4000 paired-group
bootstrap draws, seed 20261017. Intervals are approximate. Pair intervals are
pointwise exploratory diagnostics, unadjusted for 8,000 comparisons. Native point
estimates, not confidence bounds, populate final metrics.

| Reference | Cost Δ% | Paired cost95% CI | Fill Δpp | Service Δpp | Late fill Δpp | Late service Δpp |
|---|---:|---:|---:|---:|---:|---:|
| Native (s,S) | -23.86 | [-5,103,231.79, -4,969,491.50] | 4.9059 | 3.9020 | 4.9431 | 3.9221 |
| Repaired PPO400 seed42 | -16.50 | [-3,229,295.15, -3,121,248.13] | 3.3496 | 2.8748 | 3.3735 | 2.8930 |
| Repaired PPO400 seed43 | -16.57 | [-3,245,709.67, -3,139,640.74] | 3.3903 | 2.9349 | 3.4208 | 2.9546 |

Service difference intervals below also preserve complete rollout groups. All values are candidate minus reference in percentage points.

| Reference | Aggregate fill 95% CI | Aggregate service 95% CI | Late fill 95% CI | Late service 95% CI |
|---|---:|---:|---:|---:|
| Native (s,S) | [4.86, 4.95] | [3.87, 3.94] | [4.87, 5.02] | [3.87, 3.97] |
| Repaired PPO400 seed42 | [3.31, 3.39] | [2.85, 2.90] | [3.32, 3.43] | [2.86, 2.93] |
| Repaired PPO400 seed43 | [3.35, 3.43] | [2.91, 2.96] | [3.37, 3.48] | [2.92, 2.99] |

The registered SS criteria require lower mean cost, a paired cost interval entirely below zero, and aggregate/late fill and service declines each no worse than 0.5 percentage points. The service margins apply to point differences; they are not formal noninferiority tests. PPO is contextual. Horizon adequacy is separate.

| Condition | Result |
|---|---|
| lower native mean cost than ss | Pass |
| paired group cost 95 interval entirely below zero | Pass |
| aggregate fill delta pp within half pp margin | Pass |
| aggregate service delta pp within half pp margin | Pass |
| late fill delta pp within half pp margin | Pass |
| late service delta pp within half pp margin | Pass |

Supplementary teacher-fidelity fields in the common comparison output describe closeness to the reference policy. Evaluation acceptance uses the registered cost/service criteria and native validity audits.

Late costs below sum the native recorded daily costs for days 300–424. The two windows overlap and are descriptive checks of sustained behavior.

| Policy | Measurement mean daily cost | Late mean daily cost | Late fill % | Late service % |
|---|---:|---:|---:|---:|
| Native (s,S) | 57,830.99 | 57,958.93 | 94.7990 | 95.7529 |
| Repaired PPO400 seed42 | 52,732.12 | 52,808.70 | 96.3686 | 96.7820 |
| Repaired PPO400 seed43 | 52,779.80 | 52,880.15 | 96.3213 | 96.7204 |
| Frozen cuOpt H28 | 44,032.74 | 44,077.72 | 99.7421 | 99.6750 |

## Native costs and low-demand tradeoffs

| Policy | Holding | Lost sales | Fixed orders | Variable orders | Shipping |
|---|---:|---:|---:|---:|---:|
| Native (s,S) | 2,387,564.31 | 7,867,033.75 | 744,916.91 | 0.00 | 10,108,797.39 |
| Repaired PPO400 seed42 | 2,842,231.54 | 5,497,187.83 | 633,236.42 | 0.00 | 10,274,569.06 |
| Repaired PPO400 seed43 | 2,797,916.39 | 5,559,223.23 | 637,550.33 | 0.00 | 10,269,934.80 |
| Frozen cuOpt H28 | 3,095,654.33 | 396,365.44 | 1,592,498.36 | 0.00 | 10,987,432.33 |

Forecast-defined demand classes each contain 500 SKUs, sorted by native forecast mean across nodes. Class 1 has lowest demand. Class costs sum recorded native node/SKU costs; small differences from native totals reflect float32 accumulation order.

| Class | SS cost | PPO42 cost | PPO43 cost | cuOpt cost | cuOpt vs SS % |
|---|---:|---:|---:|---:|---:|
| 1 | 646,368.66 | 648,626.57 | 646,883.36 | 818,029.29 | 26.56 |
| 2 | 2,479,592.81 | 2,353,937.10 | 2,359,748.48 | 2,312,319.65 | -6.75 |
| 3 | 4,912,793.80 | 4,501,486.12 | 4,516,494.98 | 4,122,695.51 | -16.08 |
| 4 | 13,069,557.07 | 11,743,173.97 | 11,741,498.19 | 8,818,905.71 | -32.52 |

For the lowest-demand class, these are unweighted means of the four store-level class rates, each already averaged over episodes. They describe local service, separately from the native aggregate rates.

| Policy | Window | Class 1 fill % | Class 1 service % |
|---|---|---:|---:|
| Native (s,S) | measurement | 96.4939 | 99.1242 |
| Native (s,S) | late | 96.4968 | 99.1232 |
| Repaired PPO400 seed42 | measurement | 96.3250 | 98.7405 |
| Repaired PPO400 seed42 | late | 96.3290 | 98.7389 |
| Repaired PPO400 seed43 | measurement | 96.4268 | 98.7963 |
| Repaired PPO400 seed43 | late | 96.4281 | 98.7936 |
| Frozen cuOpt H28 | measurement | 99.6826 | 99.8868 |
| Frozen cuOpt H28 | late | 99.6819 | 99.8868 |

All 25 native metrics, requested/accepted quantities and line counts, store/class service, route requests and both windows remain in the comparison JSON and Parquet evidence. Aggregate savings do not erase local cost increases or service declines.

## All 8,000 demanded pairs

| Policy | Window | Zero-fill means | Pair-episode zero fills | Pairs with any zero-fill episode |
|---|---|---:|---:|---:|
| Native (s,S) | late | 0 | 0 | 0 |
| Native (s,S) | measurement | 0 | 0 | 0 |
| Repaired PPO400 seed42 | late | 0 | 0 | 0 |
| Repaired PPO400 seed42 | measurement | 0 | 0 | 0 |
| Repaired PPO400 seed43 | late | 0 | 0 | 0 |
| Repaired PPO400 seed43 | measurement | 0 | 0 | 0 |
| Frozen cuOpt H28 | late | 0 | 0 | 0 |
| Frozen cuOpt H28 | measurement | 0 | 0 | 0 |

| Reference | Window | Declining fill pairs | Fill declines >0.5pp | Declining service pairs |
|---|---|---:|---:|---:|
| Native (s,S) | late | 2 | 0 | 34 |
| Native (s,S) | measurement | 0 | 0 | 34 |
| Repaired PPO400 seed42 | late | 0 | 0 | 0 |
| Repaired PPO400 seed42 | measurement | 0 | 0 | 0 |
| Repaired PPO400 seed43 | late | 0 | 0 | 0 |
| Repaired PPO400 seed43 | measurement | 0 | 0 | 0 |

[All pair means](../../runs/cuopt-lp/20261016-retail2000-restart/full-final-aggregate/shared/comparison/all-8000-pair-means.parquet),
[all policy/episode/pair rows](../../runs/cuopt-lp/20261016-retail2000-restart/full-final-aggregate/shared/comparison/all-pair-episodes.parquet),
[demand-class costs](../../runs/cuopt-lp/20261016-retail2000-restart/full-final-aggregate/shared/comparison/demand-class-costs-episodes.parquet),
and [store/class service](../../runs/cuopt-lp/20261016-retail2000-restart/full-final-aggregate/shared/comparison/store-class-service-episodes.parquet)
retain full coverage. Separate pair-delta and group-interval files exist for
SS/PPO42/PPO43. The JSON records worst-pair identities. No pairs are dropped.
Nonzero fill does not imply that a pair meets a service target.

## Development 32-episode outcomes

| Policy | Native mean cost | Sample SD | CVaR95 | Fill % | Service % |
|---|---:|---:|---:|---:|---:|
| Native (s,S) | 21,149,175.12 | 323,460.91 | 21,661,294.00 | 94.8075 | 95.7661 |
| Repaired PPO400 seed42 | 19,277,256.06 | 246,566.61 | 19,659,939.75 | 96.3711 | 96.7916 |
| Repaired PPO400 seed43 | 19,296,244.06 | 238,298.31 | 19,669,187.50 | 96.3294 | 96.7319 |
| Frozen cuOpt H28 | 16,075,235.44 | 41,276.14 | 16,162,463.75 | 99.7364 | 99.6719 |

Expanded development evaluates the already chosen candidate; it is not a new
selection stage. Historical failed/canceled and old-source pilots are preserved.
No partial trajectory enters either completed sample.

## Solver execution and latency

| Stage | Optimal LPs | Unrecovered failures | Recovered solves | Worker restarts | Roundoff events |
|---|---:|---:|---:|---:|---:|
| Development32 | 13600 | 0 | 11 | 9 | 96 |
| Final64 | 27200 | 0 | 20 | 17 | 162 |

The accepted-solve counts above describe decisions used in the rollout. Attempt counts below also include rejected or crashed attempts and their bounded recoveries.

| Stage | Attempt status | Count |
|---|---|---:|
| Development32 | Optimal | 13600 |
| Development32 | TimeLimit | 2 |
| Development32 | WorkerTransportFailure | 9 |
| Final64 | Optimal | 27200 |
| Final64 | TimeLimit | 3 |
| Final64 | WorkerTransportFailure | 17 |

Maximum final external primal absolute residual: 1.2325174e-05; scaled: 1.1795833e-05. Maximum reported dual residual: 0.00054254166; relative gap: 1.1141162e-07. Acceptance is componentwise against the declared bound scale.

| Final seconds | Median | p95 | Maximum |
|---|---:|---:|---:|
| build seconds | 0.04462 | 0.04862 | 1.51799 |
| adapter input seconds | 0.01548 | 0.02878 | 0.54147 |
| solve seconds | 5.18765 | 13.36601 | 135.92358 |
| adapter output seconds | 0.00001 | 0.00002 | 0.00020 |
| ipc seconds | 0.03085 | 0.04372 | 0.08074 |
| failed request wall seconds | 0.00000 | 0.00000 | 15.20038 |
| policy call seconds | 12.17492 | 24.36746 | 142.99329 |

Policy calls contain two sequential environment LPs. Build, host adapter, IPC,
solver and failed-request times are separate. Per-LP adapter, solve and IPC totals
include returned attempts with rejected statuses. Transport-failure time is
recorded separately; full policy-call time also includes worker restart overhead.
Internal GPU transfer occurs inside
cuOpt Solve and is not separately instrumented. All statuses, accepted methods,
cleanup/objective perturbations, same-LP cold Stable3 recovery and worker exits
remain in [final diagnostics](../../runs/cuopt-lp/20261016-retail2000-restart/full-final-aggregate/out/solver-diagnostics.json)
and [development diagnostics](../../runs/cuopt-lp/20261016-retail2000-restart/full-dev-aggregate/out/solver-diagnostics.json).
The underlying native worker fault is unresolved. No heuristic fallback or merely
feasible/time-limited solution supplies an action.

## Resources, failures and stopping

The declared ceiling was 200 incremental GPU-hours, including 120 reserved for
final evaluation/recovery, up to 16 devices, a 24-hour deadline and bounded identical
technical whole-pair retries. Earlier 54.193611 GPU-hours were not reset. One solver
process occupied each GPU; Slurm governed concurrency. No unrelated work was canceled.

| Quantity | Value |
|---|---:|
| Incremental GPU-hours | 77.9558 |
| Cumulative target GPU-hours | 132.1494 |
| Incremental allocated CPU-hours including GPU jobs | 472.6206 |
| Incremental CPU-only allocation hours | 4.8856 |
| Maximum observed cuOpt GPUs | 16 |
| Peak sampled solver-device memory, MiB | 1,181 |

[Budget](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/resource-plan.json),
[accounting](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/resource-accounting.json),
[per-attempt memory/latency](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/resources.json),
[history](../../runs/cuopt-lp/20261016-retail2000-restart/attempt-history.json), and
[allocation observations](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/allocation-history.jsonl)
retain ownership, timestamps, requests and failures. Allocation includes startup,
failures and cleanup. GPU memory is sampled every 10 seconds on the solver PCI
device, not unrelated devices; it is not an allocator-level peak. No energy estimate.

Four PPO jobs completed native evaluation but their subsequent audit used an
unsupported CLI flag. Separate CPU audits corrected the invocation and passed,
preserving native outputs. The first monitor summary misread Slurm's list-valued
state flags; raw data were retained and its count corrected. Deviations are recorded.
No whole-pair GPU retries were needed in this fixed evaluation phase. Rejected
solver attempts and historical failed/canceled jobs remain preserved; partial
trajectories are never scored.

Stopping follows the fixed-evaluation authorization: native 32/64-episode evaluations and audits are
complete. No economic search, H56 sweep or automatic continuation follows.
Horizon adequacy, limited tail precision, comparator exposure, pointwise pair
uncertainty and local tradeoffs remain explicit limits.
The [closeout allocation proof](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/closeout-allocation-proof.json)
reconciles all 215 owned target-campaign job manifests: every job is terminal,
no owned allocation or pending successor remains, and the GPU submission gate
is closed. No unrelated job was altered.

## Reproduction and reload

Reexporting the selected configuration reproduces the frozen bundle bytes.
A fresh process with relocated policy source, scenario and bundle reproduces all
nine eight-day native tensors exactly.
[Relocated proof](../../runs/cuopt-lp/20261016-retail2000-restart/README.md)
extends earlier target, baseline and 18-node regression/reload evidence.
Use the [portable target config](../../configs/policies/retail2000_cuopt_lp.yaml)
or the frozen bundle with the ordinary entry point:

    uv sync --frozen --extra cuopt
    uv sync --frozen --project src/cuopt-lp/solver-runtime
    uv run --frozen --extra cuopt python src/cuopt-lp/evaluate.py \
      --solver-python src/cuopt-lp/solver-runtime/.venv/bin/python \
      --bundle runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/frozen/policy.json \
      --scenario retail_10n_2000sku_v1 \
      --evaluation configs/evaluation/retail2000_restart_smoke.yaml \
      --output runs/my-cuopt-reload

The frozen source archive is the exact measured implementation. Infrastructure
execution details stay in run evidence and local skills.
The [separate analysis archive proof](../../runs/cuopt-lp/20261016-retail2000-restart/20261017-full-evaluation/analysis-source-proof.json)
records the replay helper's addition of observation-roundoff event aggregation.
The 20 other policy, formulation, solver and validation Python files match the
frozen source byte for byte. This diagnostic change does not alter action replay;
all nine native trajectory tensors match the original shards exactly.

## Target scenario and native ownership

The target is `retail_10n_2000sku_v1`: four suppliers, two DCs, four stores,
sixteen lanes, 2,000 SKUs and 24,000 eligible shipment actions. All 8,000 store/SKU
pairs are demanded. Demand is heterogeneous negative-binomial; categorical
lead times are drawn per edge/day and shared across SKUs. Primary supplier-to-DC
and local DC-to-store mean delays are 7.90 and 2.15 days.

[Native component inspection](../../runs/cuopt-lp/20261016-retail2000-restart/native-separability-inspection.json)
verified no cross-SKU capacity pools, finite supplier production caps, finite
lane maxima or positive lane minima in this target. Competition for a SKU's
source stock still couples its destinations. These are checked target
properties, not restrictions imposed on other scenarios. Inventory Lab alone
owns feasibility enforcement, transitions, realized costs and KPIs. Its installed
package and RNG implementation were not changed.

The fixed32/64 protocols and grouping are specified above.

Inventory Lab revision is `7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`.
Source scenario digest is
`034774b9b128c85999a0f782276d656c0736fdd4bc8c83de0e16c5d3a0bb2f20`;
resolved execution digest is
`387c7fc8e09cffc9d3348ce50c653eb29b46b8966fd49eb608035c5e337c3ea6`.
No small-baseline result is used as a target comparator.

## Causal continuous formulation

The policy reconstructs bounds, right-hand sides and prices daily from native
current inventory, observed pipeline and policy-visible demand, lead-time and
cost forecasts. It caches sparse matrix structure by rounded forecast lead times.
Variables are continuous shipment requests, closing inventory, unmet mean demand
and soft safety-target shortfalls. Only the first day's requests are returned in
native action order as finite nonnegative float32 values.

For each non-supplier node/SKU/day, conservation equates closing stock to prior
stock plus arrivals minus outbound shipments and served demand. Unmet demand is
bounded by forecast mean demand. Existing pipeline bucket zero arrives on the
upcoming transition; a newly requested lead-one shipment arrives on the following
transition. Planning arrival dates use nearest-integer forecast mean lead times,
half ties upward, clipped to native support. No realized future demand or
lead-time sample enters the LP.

The objective includes forecast holding, variable ordering, shipping and lost-sales
costs plus linear safety/review surrogates. Fixed activation charges have no
binaries and remain fully scored by the native evaluator. Review periods use
`clip(round(scale * sqrt(2F / (h * throughput))), 1, cap)` with lead-time-aligned
phase origins. Off-cycle shipments stay feasible but receive linear price
`review_strength * F / max(throughput, review_throughput_floor)`.
Safety targets use
`z * sqrt((mean_lead + review_period) * demand_variance + throughput**2 * lead_variance)`.
These are planning approximations, not guaranteed stochastic service constraints.
The daily-window pilot substitutes a one-day review window in the safety term.

The generic joint model retains finite supplier, lane and shared weighted-pool
constraints when present. Optional SKU partitioning checks every row/column
incidence and refuses cross-SKU coupling. Tractable joint/block GPU checks
validated action reconstruction, objectives and residuals; the maximum action
difference was about `1.9e-6`. Tiny positive quantities affected native fixed costs,
so this is not a claim of exact rollout equivalence. The retained target pilots
use the full joint model. The simulator is never split by SKU.

## Solver runtime, acceptance and correctness

The native simulator retains its locked environment. The optional `cuopt` extra
supplies host sparse construction; [the isolated solver project](solver-runtime/pyproject.toml)
pins cuOpt 26.10.0 with NumPy 2.4.6, separate from native NumPy 2.5.4. A persistent
worker receives sparse arrays through a local socket and invokes the public
cuOpt `DataModel`/`Solve` interface. Native simulation state and RNGs stay outside
that worker. Actual GPU profiles and sustained solves record device identity,
cuOpt version, CUDA versions, memory and utilization; skill installation alone
was never treated as runtime proof.

| Horizon | Rows | Columns | Nonzeros | Initial CSR build | Cached build | Probe GPU peak |
|---|---:|---:|---:|---:|---:|---:|
| 28 | 672,000 | 1,568,000 | 2,584,000 | about 1.4 s | about 0.04 s | about 1,135 MiB |
| 56 | 1,344,000 | 3,136,000 | 5,272,000 | about 2.8 s | about 0.06 s | about 1,587 MiB |

These are probes, not horizon qualification. H56 saved-state solves took 5–23 s;
500-SKU blocks did not consistently improve throughput. Two evaluators on one
GPU reproduced all nine smoke tensors but saved only about 4% aggregate time
while nearly doubling individual latency, so retained pilots use one evaluator
per GPU. See [numerical decisions](../../runs/cuopt-lp/20261016-retail2000-restart/numerical-decisions.json)
and [sharing measurements](../../runs/cuopt-lp/20261016-retail2000-restart/gpu-sharing-decision.json).

Accepted actions require cuOpt `Optimal`, finite primal values and a full
componentwise primal check against `1e-4 + 1e-6 * abs(bound)`. A time limit,
infeasible status, merely feasible point or failed residual check cannot supply
an action. Primary PDLP tolerances are primal `1e-9`, dual/gap `1e-7`, with
presolve, no crossover and a bounded 120-second attempt. Only accepted previous-day
primal/dual values initialize the next consecutive day of the same environment.
Reset/skipped days or incompatible dimensions discard initialization.

Optional numerical cleanup zeros only zero-bound values no larger than `1e-6`,
checks the entire cleaned point again and limits objective change to
`1e-6 * max(1, abs(original_objective))`. Changed first-day quantities and action
indices are preserved. This is numerical cleanup, not integer rounding or an
economic minimum-order rule.

Two retained failures exposed native float32 inventory/pipeline resources of
`-1.9073486328125e-6` and `-3.814697265625e-6`. Their exact nonnegative conservation
rows were infeasible. Corrected source maps tolerated negative observations to
zero **in planning copies only**, records their count/magnitude and still rejects
values below `-1e-4`. Native tensors are never changed. The corrected failed LPs
solved optimally in 11.52 and 8.27 s. See the
[roundoff diagnosis and regression proof](../../runs/cuopt-lp/20261016-retail2000-restart/observation-roundoff-decision.json).

Independent cuOpt worker segmentation faults also occurred. The bounded recovery
restarts the worker, verifies its runtime/device identity and performs one cold
Stable3 solve of the unchanged LP with the same acceptance checks. Real recoveries
in the corrected pilots succeeded; their day/environment, exit code and timings
are retained. The underlying native runtime fault is unresolved. No fallback
heuristic action was substituted. Failed earlier recovery attempts and incomplete
rollouts remain excluded from economic scoring.

Twenty-one focused checks cover delayed arrivals, conservation, supplier/shared
pool competition, calendar rollover, safety/review behavior, rejected statuses,
cleanup, initialization isolation, bounded recovery, low-throughput pricing,
roundoff correction and malformed inputs/bundles. Corrected-source target,
baseline and `retail_18n_100sku_v1` eight-day regressions/reloads matched all nine
native tensors. Target bundles reject unrelated graphs before solver startup.
The selected target now also passes the relocated GPU reload linked above.

The formerly failing ordered pair 21640015/21640016 now completed all 425 days.
Its [native replay control](../../runs/cuopt-lp/20261016-retail2000-restart/v2-hardpair07-replay/native-replay-control.json)
matched all nine tensors exactly and preserved all 11 observation-roundoff
events. This is separate robustness evidence, not an additional matched first-pair
economic sample.


---

## Historical baseline campaign (completed, different scenario)

This experiment replaces native untuned (s,S) with a continuous, joint network
LP, solved again each day using current observable inventory, pipeline and
forecast moments. There is no training stage. Inventory Lab owns transitions,
acceptance, realized costs and KPIs.

**Implementation, optimization and matched confirmation are complete.** The frozen 28-day policy has mean native cost 1,401,451.01 on 1,000 episodes, 11.65% below native untuned (s,S) and 3.05% below the PPO seed-42 comparator. Fill is 98.3464% and service is 97.7834%. The paired cost intervals and aggregate/late service checks below determine the scientific outcome. The initial mean-only LP failed; the documented LP-compatible refinements produced the retained policy. All selection used development data, and the [source/configuration freeze](../../runs/cuopt-lp/20261015-development/frozen-best/freeze.json) predates confirmation. The comparison is limited to this baseline scenario and fixed historical evaluation set.

The approved scope is in [the plan](../../plans/history/cuopt-lp-baseline-20261015.md). The experiment is
`experiment-ec822473-f044-42f7-9310-160d4cc10539`, with persisted developer job
`subagent-run-85cfa47e-d7eb-4d9a-9b14-77c1204c557b`.

## Hypothesis and initial formulation

Joint inventory and route decisions may reduce shortages and exploit alternate
routes compared with primary-route reorder rules. Mean forecasts omit uncertainty,
and relaxing activation charges can induce frequent small orders. These risks
are measured using native full costs, never the LP objective.

For planning days t = 0,...,H-1, the continuous nonnegative variables are shipment
requests q[t,e,k], end-of-day stock I[t,n,k] at non-suppliers, and lost demand
u[t,r,k]. Loss variables are bounded above by forecast demand. The balance is

```
I[t,n,k] - I[t-1,n,k] - arrivals[t,n,k]
    + outbound[t,n,k] - u[t,n,k] = -d[t,n,k].
```

Initial stock and existing observable pipeline enter the right-hand side.
Forecast mean demand is constant across the planning window. New shipments
arrive at t + L[e], where L is the nearest integer forecast mean, with half ties
rounded upward and clipped to [1, L_max]. Existing bucket zero arrives on the
upcoming transition; a new lead-one order arrives on the next transition. Tests
exercise this distinction against the native transition itself.

The initial objective sums native policy-visible holding coefficients times I,
lost-sale coefficients times u, and ordering-plus-shipping coefficients times q.
It omits fixed activation charges and relaxes zero-or-minimum positive shipment
rules. Native evaluation enforces minima and charges all costs. There is no
post-solve batching or rounding of positive requests. The policy removes only
negative numerical noise within an explicitly configured tolerance.

The LP includes eligible action lines, per-line maxima, source-stock availability,
supplier outbound limits and weighted capacity pools shared across SKUs. With
u <= d, nonnegative inventory and the balance imply that outgoing stock cannot
exceed stock plus arrivals. Infinite supplier stock is exempt from stock balances;
the native sentinel is never treated as a finite supply budget. Other supplier
modes are rejected. Capacity bounds use the native calendar and cycle rollover.

The baseline has five nodes, seven routes, ten SKUs and 37 action lines. At H=28,
the initial LP has 2,716 columns, 1,148 rows and 4,584 nonzeros. The longest
forecast mean replenishment chain highlighted by the plan is eight days; each
stochastic edge is capped at eleven days. The quarterly capacity cycle is 365
days and is handled explicitly rather than averaged.

## Public state, action and bundle contracts

[formulation.py](formulation.py) reads only current `state.inventory`,
`state.pipeline`, `state.time_step` and `state.policy_inputs`, together with the
compiled public graph. It does not receive sampled future demand, realized
future lead times, remaining episode time, or rollout tensors. Saved decision
states contain only these causal inputs. The graph's `action_edge` and
`action_sku` arrays determine request ordering. The callable returns finite,
nonnegative float32 requests of shape `(batch, graph.num_actions)` on the native
state device. The canonical simulator is CPU with two environments and world
size one; the cuOpt worker uses a GPU.

```mermaid
flowchart LR
    S[Native CPU state and current forecasts] --> B[Sparse planning LP]
    B --> G[cuOpt GPU solve]
    G --> C[Status and primal residual checks]
    C --> A[First-day continuous requests]
    A --> N[Native CPU transition and full costs]
    N --> S
```

[policy.py](policy.py) exports a weight-free JSON bundle containing validated
configuration, schema and family, required cuOpt version, scenario digest,
action ordering, supplier contract, and hashes of graph, bounds and calendar
tensors. Loading requires supplied native scenario components with matching
compatibility metadata, and creates a new solver worker. No live model object
is serialized. Each evaluation exports and reloads its policy before simulation.

## Runtime and solver validation

The simulator retains Inventory Lab revision
`7a3370d0421c7ce1c718e4d61f98e82fd3758d7e` and its locked dependencies. An optional
`cuopt` extra provides the sparse host formulation dependency. The separate
[solver runtime](solver-runtime/pyproject.toml) pins cuOpt 26.10.0 and compatible
NumPy 2.4.6. Inventory Lab requires newer NumPy, while cuOpt's dependency chain
references a removed alias in that newer version. A persistent Python worker
therefore isolates the solver dependencies without changing simulator packages.
It receives only sparse LP arrays and settings through a private local socket.
The adapter uses cuOpt's public Python `DataModel` and `Solve` API.

cuOpt completed an analytic known-answer LP. The initial 28-day model also
agreed with a CPU HiGHS validation oracle on its planning objective. Plain PDLP
at 1e-6 reported optimality but failed a stricter componentwise primal check;
LP crossover repaired that issue. A common-state benchmark compared PDLP and
barrier with and without presolve. Barrier with presolve and crossover passed
and reduced median solve time from approximately 0.52 seconds to 0.075 seconds
in that benchmark. The two-episode 425-day launch then completed 850 optimal
barrier solves, with median solve time 0.0822 seconds and maximum absolute
primal violation below 8e-8. Model construction and worker transfer overhead
were small relative to solving.

The initial development settings are GPU barrier, PSLP presolve, crossover,
one CPU solver thread, a 30-second limit, and absolute/relative primal, dual and
gap tolerances of 1e-6. Returned values must have optimal status, finite primal
values, and componentwise violations no larger than `1e-4 + 1e-6*abs(bound)`.
Timeouts and mere primal-feasible statuses are rejected. The initial adapter
failed immediately; the later numerical strategy below permits one checked
GPU re-solve of the identical LP, without a heuristic action fallback.
Actual settings, statuses and timing distributions are saved with each run.

Failures are retained in the [attempt history](../../runs/cuopt-lp/20261015-development/attempt-history.json),
including dependency resolution/import failures and numerical rejections.
Operational resource details and launch scripts reside only in run evidence.

## Evaluation and stream preservation

Planning horizon is independent of simulation length. The policy keeps a fixed
planning horizon near the administrative episode end.

| Stage | Episodes | Labels | Warmup + measured days |
|---|---:|---|---|
| Smoke | 2 | 91001–91002 | 0 + 8 |
| Launch | 2 | 40001–40002 | 60 + 365 |
| Development | 32 | 40001–40032 | 60 + 365 |
| Additional development, fixed finalists | 64 | 50001–50064 | 60 + 365 |
| Confirmation | 1,000 | 80001–81000 | 60 + 365 |

The CPU simulator, two environments per native rollout group, world size one,
scenario, initial state and exact comparator random-stream grouping are retained.
Before distributing LP evaluations, an independent native (s,S) test split the
32 episodes into complete groups. Actual demand and lead-time tensors, RNG
metadata, counters and all nine native trajectory tensors matched the complete
reference exactly.

[replay.py](replay.py) verifies each completed shard against the full comparator,
then replays its already computed requests through the unchanged native evaluator
to obtain authoritative whole-sample statistics. Every replay trajectory must
match its shard original bitwise. This utility is solely an evaluation artifact
aggregator, not the deployable policy. All economic decisions in shards are
actual causal GPU LP solves. Shard means and standard deviations are never
combined as a substitute for native full-sample evaluation.

The comparator bundles come from the explicit [(s,S) handoff](../../runs/baseline-s-s/20261015-reference/handoff.json)
and [PPO handoff](../../runs/baseline-ppo/20261015-reproduction/handoff.json).
The exact historical PPO seed-42 selected bundle is used. Both were rerun under
the current native evaluator; actual final demand/lead-time tensors match both
historical handoffs bitwise. Historical evidence remains unchanged.

All new cost SD values use the native sample convention. For the 1,000-episode
(s,S) reference, native sample SD is 16,876.6815 versus historical population SD
16,868.2409: sample SD equals population SD times sqrt(1,000/999).
The mean remains 1,586,309.505875. Paired differences use mean plus
or minus 1.96 times sample SD divided by sqrt(n). These are conditional Monte
Carlo intervals, not generalization guarantees or uncertainty across scenarios.

## Completed initial development result

| Candidate / comparator | Mean native cost | Fill % | Service % |
|---|---:|---:|---:|
| Native untuned (s,S) | 1,581,429.359 | 91.8939 | 90.7543 |
| Frozen PPO seed 42 | 1,443,029.078 | 95.4134 | 94.5415 |
| Initial mean-forecast LP, H=28 | 3,037,177.922 | 72.8259 | 69.7153 |

The LP-minus-(s,S) cost difference is +1,455,748.56 with approximate paired 95%
interval [1,448,882.46, 1,462,614.67]. Fill falls by 19.068 percentage points and
service by 21.039 points. This candidate fails the cost and service hypothesis.
The full development run completed 13,600 accepted optimal solves. Its weakness
is a measured scientific result, distinct from successful implementation and
execution. The [native results](../../runs/cuopt-lp/20261015-development/initial-h28/out/),
[paired comparison](../../runs/cuopt-lp/20261015-development/initial-h28/vs-ss/comparison.json)
and [cost/service analysis](../../runs/cuopt-lp/20261015-development/initial-h28/analysis.json)
retain all components, late-window results and demanded-pair deteriorations.

The completed initial horizon study gives:

| Planning days | Mean native cost | Fill % | Service % | Last-125 fill % | Last-125 service % |
|---|---:|---:|---:|---:|---:|
| 7, diagnostic only | 3,251,740.422 | 66.5464 | 67.3009 | 66.6699 | 67.4700 |
| 14 | 3,037,206.063 | 72.8255 | 69.7560 | 72.9887 | 69.9350 |
| 28 | 3,037,177.922 | 72.8259 | 69.7153 | 72.9910 | 69.8862 |
| 56 | 3,037,279.609 | 72.8248 | 69.6832 | 72.9897 | 69.8687 |

Between 28 and 56 days, cost changes by 0.00335%, fill by -0.00114 points,
and service by -0.03211 points; late-window changes are -0.00133 and -0.01751
points. These pass the predeclared 1% cost and 0.5-point service plateau. The
[complete horizon analysis](../../runs/cuopt-lp/20261015-development/initial-horizon-study.json)
retains pair diagnostics and the decision to seed refinements with 14 days, the
shortest eligible horizon within 1% of the best. None of these initial policies
meets the service margins against (s,S). Seven days is excluded from selection.

On 20 common causal observations, maximum first-action differences relative to
28 days were 26.0001 units at H=7, 0.8140 at H=14, and 0.7762 at H=56. Small
aggregate horizon effects therefore do not imply identical LP actions. The
365-day capacity calendar is modeled exactly; its baseline capacities exceed
the summed finite shipment maxima, so those pools are nonbinding here. Horizon
adequacy is conditional on this scenario and must be checked again after economic
refinements. Raw LP objectives across horizons are not policy scores.

The same initial study measured the following model and execution sizes. A policy
call solves two LPs, one for each CPU environment. Times are milliseconds.

| H | Rows / columns / nonzeros | Sparse host bytes | Solve median / p95 | Policy-call median / p95 | Sampled GPU peak MiB |
|---|---|---:|---:|---:|---:|
| 7 | 287 / 679 / 1,035 | 13,572 | 45.70 / 53.59 | 93.66 / 115.19 | 755 |
| 14 | 574 / 1,358 / 2,218 | 28,916 | 63.93 / 78.44 | 130.70 / 167.59 | 755 |
| 28 | 1,148 / 2,716 / 4,584 | 59,604 | 82.97 / 96.94 | 168.98 / 205.62 | 755* |
| 56 | 2,296 / 5,432 / 9,316 | 120,980 | 118.49 / 137.72 | 229.33 / 279.95 | 759 |

GPU samples are taken every ten seconds and may miss transient peaks. The original
H=28 economic run lacked GPU monitoring; its starred memory value comes from a
separately recorded, unchanged-policy 850-solve launch, while its timing values
remain those of the original full development run. The complete distributions,
wall time and memory accounting are in the [H=7](../../runs/cuopt-lp/20261015-development/initial-h7-performance.json),
[H=14](../../runs/cuopt-lp/20261015-development/initial-h14-performance.json),
[H=28 memory supplement](../../runs/cuopt-lp/20261015-development/initial-h28-memory-performance.json)
and [H=56](../../runs/cuopt-lp/20261015-development/initial-h56-performance.json)
artifacts.

## LP-compatible refinements

Concrete [hypotheses](../../runs/cuopt-lp/20261015-development/improvement-hypotheses.json)
were recorded before testing. The initial H=28 loss and fixed-order components
were 1,496,188.98 and 1,067,392.66, versus only 39,835.89 holding cost. Requested
quantity was 160,825.24 per episode versus 160,514.89 accepted. The principal
problems were uncertainty and frequent accepted lines, rather than a large
rejected shipment quantity.

The optional safety approximation adds continuous nonnegative shortfall variables
v and rows I + v >= target, penalizing v linearly. For node n and SKU k:

```
target[n,k] = z[n] * sqrt((mean_lead[e] + 1) * downstream_variance[n,k]
                         + downstream_mean[n,k]^2 * lead_sigma[e]^2).
```

Here e is the first incoming eligible route in native priority order. Downstream
mean and variance sum the current forecast moments of reachable retailers, each
counted once per node/SKU. Retailer and upstream z values are separate settings.
Every eligible shipment route remains available to the LP. Multiple upstream
nodes can cover the same retailer, so their targets can overstate required
network stock; the upstream ablation measures that cost. These are heuristic
forecast buffers, not guaranteed service quantiles. Soft targets preserve
feasibility during startup and disruptions.

A controlled review-window alternative replaces `mean_lead + 1` in the demand
variance term with `mean_lead + P[e,k]`, using the same causal per-line review
period as the cost surrogate below. It leaves the lead-time variance term and
soft linear penalty unchanged. With reviews disabled, P is one and the original
formula is recovered. This accounts approximately for demand uncertainty between
economically preferred replenishment dates; it is still a heuristic buffer,
not a stochastic-program guarantee. The [predeclared comparison](../../runs/cuopt-lp/20261015-development/review-window-design.json)
tests nearby safety factors after an analytic check, actual GPU oracle, smoke,
and 850-solve launch passed.

The optional fixed-cost approximation adds a linear per-unit shipment surcharge
on days outside a known cyclic review calendar:

```
extra_price[t,e,k] = review_strength * fixed_cost[e]
                    / max(downstream_mean[destination[e],k], 1)
```

The surcharge is zero on review days. It remains linear because current forecast
moments and calendar phases are constants during each solve. Off-cycle orders
remain available when their avoided shortage costs justify the surcharge; there
is no hard gate, positive-request rounding or post-solve batching. Native
activation charges and minima remain unchanged.

Synchronous review phases are zero. A separate lead-aligned variant places each
edge/SKU's review phase at the negative sum of its rounded lead and the longest remaining
eligible mean-lead path to a retailer, modulo the review period. More precisely,
phase = -(edge_lead + remaining_path_lead) mod period. This schedules upstream
arrivals before downstream review departures. It requires a retailer-reachable
acyclic graph and is checked on an analytic two-echelon example. Neither calendar
uses evaluation time remaining.

The EOQ-style variant uses a separate period for each eligible edge/SKU:

```
P[e,k] = clip(round_half_up(eoq_scale * sqrt(2 * fixed_cost[e]
             / (holding[destination[e],k] * downstream_mean[destination[e],k]))),
             1, review_period).
```

This derives from minimizing the approximate per-day tradeoff
`holding * mean * P / 2 + fixed_cost / P`. A small denominator guard handles
zero throughput/holding; the configured maximum period bounds the calendar.
Periods are observation-derived constants, so the optimization problem remains
an LP. The study uses H=28 with periods capped at 14 before a separate horizon
recheck. With different periods, lead alignment aligns calendar phase origins;
it does not guarantee every upstream and downstream review coincides. The joint
LP still plans shipments and inventory and may choose off-cycle requests.

[The completed development table](../../runs/cuopt-lp/20261015-development/development-results.csv)
contains only completed, validated 32-episode native results. The
[best-candidate record](../../runs/cuopt-lp/20261015-development/best-development.json)
identifies the frozen selection. Every
candidate configuration, hypothesis, source archive, command and scheduler result
is retained in the attempt history.

## Development selection and frozen policy

The complete [configuration/result index](../../runs/cuopt-lp/20261015-development/development-configurations.csv) contains 70 completed, audited 32-episode native evaluations, including horizon and numerical ablations. All use labels 40001–40032 and 60 warmup + 365 measured days. The following representative progression explains the economic changes; each row links to its native analysis.

| Formulation / refinement | H | Mean cost | Fill % | Service % |
|---|---:|---:|---:|---:|
| [Mean forecasts; no buffer or review price](../../runs/cuopt-lp/20261015-development/initial-h28/analysis.json) | 28 | 3,037,177.92 | 72.8259 | 69.7153 |
| [Safety z2 / upstream z1; no review price](../../runs/cuopt-lp/20261015-development/safety21/analysis.json) | 14 | 2,277,277.58 | 96.9221 | 95.1515 |
| [Retailer z1 / upstream zero; fixed four-day review](../../runs/cuopt-lp/20261015-development/robust10p4/analysis.json) | 14 | 1,529,444.97 | 96.6310 | 96.0608 |
| [Retailer z2; fixed four-day review](../../runs/cuopt-lp/20261015-development/ret20p4/analysis.json) | 14 | 1,478,580.56 | 98.8010 | 98.5355 |
| [Retailer z2; fixed six-day review](../../runs/cuopt-lp/20261015-development/ret20p6-h28/analysis.json) | 28 | 1,455,105.75 | 98.0219 | 97.3891 |
| [EOQ scale1; retailer z2; price strength1](../../runs/cuopt-lp/20261015-development/eoq20s1/analysis.json) | 28 | 1,454,643.05 | 98.2268 | 97.6849 |
| [EOQ scale1.25; retailer z2; price strength1](../../runs/cuopt-lp/20261015-development/eoq20s125/analysis.json) | 28 | 1,432,562.27 | 98.0308 | 97.5004 |
| [EOQ scale1.5; retailer z2; price strength1](../../runs/cuopt-lp/20261015-development/eoq20s15/analysis.json) | 28 | 1,428,400.88 | 97.9035 | 97.5347 |
| [EOQ scale1.25; retailer z2; price strength2](../../runs/cuopt-lp/20261015-development/eoq20s125-w2/analysis.json) | 28 | 1,414,521.91 | 97.5469 | 96.7684 |
| [Daily risk window; retailer z2.5](../../runs/cuopt-lp/20261015-development/eoq25s125-w2/analysis.json) | 28 | 1,403,294.69 | 98.1844 | 97.5522 |
| [Daily risk window; retailer z2.75](../../runs/cuopt-lp/20261015-development/eoq275s125-w2/analysis.json) | 28 | 1,401,572.48 | 98.4605 | 97.9037 |
| [Daily risk window; retailer z3](../../runs/cuopt-lp/20261015-development/eoq30s125-w2-aggregation/analysis.json) | 28 | 1,402,929.87 | 98.6936 | 98.2003 |
| [Daily risk window; retailer z3.5](../../runs/cuopt-lp/20261015-development/eoq35s125-w2/analysis.json) | 28 | 1,412,519.71 | 99.0487 | 98.6455 |
| [Review risk window; retailer z2](../../runs/cuopt-lp/20261015-development/review-window-z20/analysis.json) | 28 | 1,404,314.26 | 98.0055 | 97.3810 |
| [Review risk window; retailer z2.25](../../runs/cuopt-lp/20261015-development/review-window-z225/analysis.json) | 28 | 1,400,500.98 | 98.3632 | 97.8138 |
| [Review risk window; retailer z2.5](../../runs/cuopt-lp/20261015-development/review-window-z25/analysis.json) | 28 | 1,400,744.24 | 98.6565 | 98.1905 |
| [Review risk window; retailer z2.75](../../runs/cuopt-lp/20261015-development/review-window-z275/analysis.json) | 28 | 1,404,541.52 | 98.8913 | 98.4782 |
| [Daily risk window; z2.75 and EOQ scale1.5](../../runs/cuopt-lp/20261015-development/eoq275s15-w2/analysis.json) | 28 | 1,402,368.10 | 98.5154 | 98.1032 |

The upstream-buffer ablation showed that duplicating safety stock across upstream nodes was costly. Per-line EOQ periods improved on uniform review periods; larger safety buffers then traded holding cost against shortages. Price strengths and review scales were tested on both sides of the retained region. The review-window variance adjustment made a small but repeatable improvement over the earlier daily-window formula. Mean-demand uplift was not justified by projection bias: the [forecast diagnostic](../../runs/cuopt-lp/20261015-development/forecast-projection-diagnostic.json) found only 0.000398% aggregate difference between raw Gaussian means and their projected expectations. This diagnostic did not replace native demand generation.

All failures and superseded settings remain in the attempt ledger. A completed native measurement recovered from a job that later failed during cleanup is not treated as a successful scheduler run; the numerical-reliability history below and the ledger distinguish those events from subsequently qualified execution.

Four configurations were fixed before evaluating labels 50001–50064, again with 60 + 365 days, CPU simulation, two environments and world size one. Fresh (s,S) and PPO comparators use those exact streams. The [predeclared decision](../../runs/cuopt-lp/20261015-development/selection-finalists.json) promotes a challenger only when its paired approximate 95% cost interval against the 32-episode incumbent lies entirely below zero and aggregate/late service margins hold. No new parameter tuning used these 64 results.

| Fixed finalist | Mean cost | Fill % | Service % | Cost difference vs incumbent [95% CI] |
|---|---:|---:|---:|---:|
| [Review risk window; retailer z2.25](../../runs/cuopt-lp/20261015-development/selection-review-window-z225/analysis.json) | 1,402,912.30 | 98.3081 | 97.7637 | +0.00 [+0.00, +0.00] |
| [Review risk window; retailer z2.5](../../runs/cuopt-lp/20261015-development/selection-review-window-z25/analysis.json) | 1,402,973.56 | 98.6051 | 98.1404 | +61.25 [-377.32, +499.83] |
| [Daily risk window; retailer z2.75](../../runs/cuopt-lp/20261015-development/selection-eoq275s125-w2/analysis.json) | 1,404,112.54 | 98.4043 | 97.8545 | +1,200.24 [+961.40, +1,439.08] |
| [Daily risk window; z2.75 and EOQ scale1.5](../../runs/cuopt-lp/20261015-development/selection-eoq275s15-w2/analysis.json) | 1,403,803.35 | 98.5004 | 98.0597 | +891.04 [-1,901.77, +3,683.86] |

The rule retains **review-window z2.25**. Its higher-safety z2.5 neighbor costs only 61.25 more on average, with interval [−377.32, 499.83], while improving fill by 0.2970 percentage points and service by 0.3767 points. It also has lower sample cost SD and CVaR on these development episodes. This is a useful service/risk tradeoff, not evidence that the retained policy dominates every alternative. The longer-review challenger remained statistically uncertain but did not satisfy the promotion rule. All four completed 27,200 accepted LP solves; the longer-review challenger needed one successful GPU re-solve and the other three needed none. There were no unrecovered failures.

The [selection decision](../../runs/cuopt-lp/20261015-development/selection-decision.json) and [practical-plateau rationale](../../runs/cuopt-lp/20261015-development/practical-plateau.json) were saved before confirmation. They record the tested distinct directions, bracketing regressions, remaining uncertainty and reasons for ending parameter search. This is a practical local plateau, not a proof of global optimality.

The canonical [policy configuration](../../configs/policies/baseline_cuopt_lp.yaml) uses H=28, retailer z=2.25, upstream z=0, review-window safety variance, soft-shortfall penalty 5, EOQ scale 1.25, maximum period 14, lead-aligned phases and review-price strength 2. It uses deterministic automatic-system GPU barrier, PSLP presolve and crossover, 100 primary iterations, a 30-second limit per attempt, 1e-6 primal/dual/gap tolerances, and one checked GPU PDLP re-solve when permitted. Primal acceptance uses absolute 1e-4 plus relative 1e-6 times each finite bound; only negative action noise up to 1e-4 is removed.

The [portable bundle](../../runs/cuopt-lp/20261015-development/frozen-best/policy.json) has SHA-256 `b8fe227c67bc273bc631890d7efe4d9e12549e5b78310921d91846efb6ccbadd`. The [freeze record](../../runs/cuopt-lp/20261015-development/frozen-best/freeze.json) was written at `2026-10-16T02:32:20.401022+00:00` and fixes the executable code, dependency locks, scenario, configuration, bundle and solver version before final submission. The canonical YAML was also [exported independently](../../runs/cuopt-lp/20261015-development/canonical-config-export-check/verification.json) and produced the exact frozen bundle bytes.

The selected economics were rechecked at 28 and 56 planning days:

| H | Mean cost | Fill % | Service % | Last-125 fill % | Last-125 service % |
|---|---:|---:|---:|---:|---:|
| 28 | 1,400,500.98 | 98.363168 | 97.813784 | 98.330003 | 97.767508 |
| 56 | 1,400,547.57 | 98.362887 | 97.814212 | 98.329568 | 97.767508 |

Cost changes by +0.00333%; aggregate and late fill/service changes are below 0.00044 percentage points. Across all 22 demanded-pair/windows, the largest absolute fill and service changes are 0.01091 and 0.05000 points. On 20 identical causal observations, maximum first-action differences from H=28 are 100.100 units at H=14 and 1.928 units at H=56; the latter mean L1 difference is 0.1925 units. Actions need not be identical for native performance to plateau. The [complete selected horizon study](../../runs/cuopt-lp/20261015-development/review-window-z225-horizon-study.json) retains every local change and paired interval. All four fixed finalists passed the 28/56 adequacy criterion; none showed a material local deterioration. The measured results do not justify extending to 112 days or adding a terminal-value correction.

The selected normalized bundle passed 16 analytic/native contract checks, cuOpt known-answer checks, actual GPU network solves against a HiGHS oracle, and [fresh-process/relocated validation](../../runs/cuopt-lp/20261015-development/review-z225-relocation-proof/relocation-proof.json). Actions on the 20 saved causal observations matched bitwise (maximum difference zero), exceeding the declared rtol=1e-4/atol=1e-3 requirement. Two independently relocated source/bundle copies reproduced all nine native trajectory tensors exactly for the 8-day smoke and 425-day launch, and matched the original development prefix. Each launch completed 850 accepted optimal solves without recovery; its maximum absolute primal violation was 6.24e-7. These are tested-runtime results, not a guarantee of bitwise equality on every platform or future stream.

The validation tiers exercise independent consequences of the formulation:

| Tier | Evidence and observed result |
|---|---|
| Analytic conservation and timing | Zero demand; unique five-unit delayed order/objective 130; bucket-zero pipeline arrival; half-up lead rounding; no early use of upstream stock |
| Coupling and economic behavior | Competing destinations share a supplier cap; SKU capacity pools and calendar rollover; linear safety targets; off-cycle urgency; analytic six-day EOQ period; review-window consolidated order of 19 |
| Failure and compatibility contracts | Reject nonfinite values/settings, invalid statuses, excessive residuals, missing forecasts, incompatible topology/schema/version/configuration |
| Native transition semantics | An unchanged native step confirms observable pipeline bucket zero arrives now and a new lead-one order arrives next step |
| Actual GPU network solve | Selected 2,268-row / 3,836-column LP reports barrier execution on H100; objective 171,623.411156 versus independent HiGHS 171,623.356775, relative difference 3.17e-7; repeated first actions match exactly |
| Causality | Changing realized demand, lost sales, costs and done flags leaves the LP unchanged |
| Sustained execution and portability | Native smoke, 850-solve launches, full development, fresh processes and two relocated source/bundle copies; all nine trajectory tensors agree exactly in the relocation proof |

The [16-check record](../../runs/cuopt-lp/20261015-development/review-z225-relocation-proof/formulation-checks.json)
and [GPU/oracle record](../../runs/cuopt-lp/20261015-development/review-z225-relocation-proof/gpu-checks.json)
contain the individual outcomes and settings. A tiny analytic LP can be resolved
in presolve; the GPU execution claim rests on the actual network barrier solves,
recorded device identity, sustained runs and device monitoring, not merely the
analytic answer or an import check. HiGHS is a validation oracle only and is
never the deployed policy solver.

## Numerical reliability refinements

Tightening the original tolerance to 1e-9 made little economic difference in the
mean-only ablation, but several review-cost variants failed with `NumericalError`.
Their returned actions were rejected. An identical short rerun could pass, so
these failures were not treated as evidence of infeasibility. A captured rejected
LP had independent HiGHS objective 26,082.080638 and maximum primal violation
1.42e-14. The [exact-problem study](../../runs/cuopt-lp/20261015-development/rejected-lp-study/probe.json)
compared tolerances, presolve, PDLP and barrier systems. PDLP without presolve
also returned nonfinite vectors and was rejected.

Default nondeterministic factorization failed an exact full-rollout replay check:
mean absolute action difference was 0.000577 units, with a maximum of 10 units
after trajectories diverged; mean native cost differed by 97.25 on that eight-
episode ablation. This is retained as a failed reproducibility assertion, not
claimed as an exact reload. Native exogenous tensors still matched.

The subsequent [common-state study](../../runs/cuopt-lp/20261015-development/numerical-common-states/benchmarks/results.json)
found zero repeat-action differences with deterministic factorization. A strict
deterministic automatic-system solve still failed, while deterministic augmented
barrier passed the captured problem and 425-day launches. Development therefore
resumed at 1e-6 with `cudss_deterministic=true` and `augmented=1`, retaining the
same strict componentwise acceptance checks. These are documented
[NVIDIA barrier controls](https://docs.nvidia.com/cuopt/user-guide/latest/convex-settings.html).
Longer review variants subsequently exposed augmented-system timeouts. On a
saved timeout case, automatic-system barrier completed, while augmented barrier
still timed out with iterative refinement, conservative steps, or disabled
folding/dualization. The [timeout study](../../runs/cuopt-lp/20261015-development/timeout-lp-study/probe.json)
retains these comparisons and accepted PDLP solutions.

The improved numerical strategy uses deterministic automatic-system barrier at
1e-6, capped at 100 iterations. If a numerical/iteration/time failure occurs, or
an allegedly optimal primal vector fails the independent residual check, the
policy discards it and re-solves the identical LP once with GPU PDLP, presolve and
crossover at the same tolerance. Proven infeasibility/unboundedness and worker
errors fail immediately. Every action still requires an optimal, finite,
residual-checked solution; there is no heuristic action fallback. All rejected
attempts, recovery counts and total time are recorded separately from accepted
solves.

A [forced-recovery check](../../runs/cuopt-lp/20261015-development/forced-recovery-check/gpu-checks.json)
limited barrier to one iteration and required actual recovery to execute. The
GPU result agreed with analytic and HiGHS objectives. A previously failing
425-day stream then completed 850 accepted optimal solves. Automatic-system
barrier needed three re-solves, including two residual rejections despite an
`Optimal` solver status; median total solve latency was 0.0850 seconds, p95
0.1206, and maximum 0.8703. This demonstrates why status alone is insufficient.
The selected configuration subsequently passed the fresh-process and relocated
reload checks reported above before confirmation.

One job also timed out after all native results were exported while shutting
down its worker. Bounded cleanup now terminates only that owned worker if it
fails to exit. Original job failures and subsequent native aggregation are
reported separately.

A CPU-only image deliberately omits the optional SciPy formulation dependency.
An early metadata probe incorrectly required that package and failed three
aggregation jobs before simulation or aggregation began. The probe was corrected
to record an absent optional package, and the same completed GPU outputs were
aggregated successfully. A development-decision JSON writer also rejected a
NumPy boolean; converting that metadata value to a Python boolean resolved the
write without changing results or the decision rule. The original partial file
is retained. These orchestration failures are distinct from LP failures and from
scientific outcomes.

## Portable commands

From the repository root, on a supported NVIDIA GPU machine:

```bash
uv sync --frozen --extra cuopt
uv sync --frozen --project src/cuopt-lp/solver-runtime
uv run --frozen --extra cuopt python src/cuopt-lp/check.py --output runs/lp-formulation-checks.json
uv run --frozen --extra cuopt python src/cuopt-lp/check_gpu.py --solver-python src/cuopt-lp/solver-runtime/.venv/bin/python --policy configs/policies/baseline_cuopt_lp.yaml --output runs/lp-gpu-checks.json
uv run --frozen --extra cuopt python src/cuopt-lp/evaluate.py --solver-python src/cuopt-lp/solver-runtime/.venv/bin/python --policy configs/policies/baseline_cuopt_lp.yaml --evaluation configs/evaluation/baseline_smoke.yaml --output runs/lp-smoke
uv run --frozen --extra cuopt python src/cuopt-lp/evaluate.py --solver-python src/cuopt-lp/solver-runtime/.venv/bin/python --bundle runs/lp-smoke-policy.json --evaluation configs/evaluation/baseline_validation.yaml --output runs/lp-development
uv run --frozen python -m common.verify runs/lp-development --output runs/lp-development-verification.json
uv run --frozen ruff check src/cuopt-lp
uv run --frozen ruff format --check src/cuopt-lp
```

Output paths must be new. These entry points were exercised in immutable
relocated source copies; exact allocated-runtime commands and hashes are retained
with each attempt. Runtime installation needs authorized access to the pinned
Inventory Lab dependency. The tested runtime reused the already verified native
installation after an attempted private Git refetch failed.

## Completed 1,000-episode confirmation

The frozen bundle was evaluated on labels 80001–81000, with 60 warmup and 365 measured days. Sixteen GPU workers each ran an unchanged CPU simulator with two environments and world size one. All 500 complete two-environment groups were preserved. The aggregate audit verified actual demand and lead-time tensors against both comparators and all nine native replay trajectory tensors bitwise against their originating shards. Native full-sample statistics, including sample SD and CVaR, were then exported by the common evaluator. [Native results](../../runs/cuopt-lp/20261015-development/final-evaluation/out/), [stream/grouping audit](../../runs/cuopt-lp/20261015-development/final-evaluation/out/sharding-audit.json), [five-key metrics](../../runs/cuopt-lp/20261015-development/metrics.json) and [handoff](../../runs/cuopt-lp/20261015-development/handoff.json) preserve the completed result.

| Policy | Mean cost | Fill % | Service % | Sample cost SD | CVaR 95 cost |
| --- | --- | --- | --- | --- | --- |
| Native untuned (s,S) | 1,586,309.51 | 91.8119 | 90.7080 | 16,876.68 | 1,621,166.29 |
| PPO seed 42 | 1,445,573.36 | 95.3709 | 94.5181 | 14,826.31 | 1,476,826.62 |
| Frozen cuOpt LP | 1,401,451.01 | 98.3464 | 97.7834 | 9,584.12 | 1,422,265.29 |

Against (s,S), the LP-minus-reference mean cost difference is -184,858.49 [-185,865.41, -183,851.58]. The predeclared aggregate and last-125-day service margins pass; the cost-improvement hypothesis is supported on these matched episodes.
Against PPO seed 42, the LP-minus-reference mean cost difference is -44,122.35 [-45,029.85, -43,214.85]. The predeclared aggregate and last-125-day service margins pass; the cost-improvement hypothesis is supported on these matched episodes.

The following intervals use 2,000 paired-episode bootstrap resamples, seed 20261015. They estimate uncertainty of all five native statistics; the point estimates were checked against native exports before resampling. CVaR uses exactly the upper 5% mass, with fractional boundary weight when necessary. Intervals are approximate and conditional on this scenario; exploratory subgroup intervals are not adjusted for multiple comparisons.

| Native statistic | LP bootstrap 95% CI | LP − (s,S) [95% CI] | LP − PPO [95% CI] |
| --- | --- | --- | --- |
| Mean cost | [1,400,833.78, 1,402,034.52] | -184,858.49 [-185,807.56, -183,933.30] | -44,122.35 [-45,035.36, -43,248.28] |
| Fill (%) / difference (pp) | [98.3349, 98.3581] | +6.5346 [+6.5151, +6.5543] | +2.9756 [+2.9576, +2.9935] |
| Service (%) / difference (pp) | [97.7715, 97.7955] | +7.0753 [+7.0576, +7.0929] | +3.2652 [+3.2486, +3.2819] |
| Sample cost SD | [9,174.82, 9,982.99] | -7,292.56 [-8,069.07, -6,497.61] | -5,242.19 [-6,018.39, -4,523.09] |
| CVaR 95 cost | [1,420,669.68, 1,423,868.65] | -198,901.00 [-202,203.62, -195,656.89] | -54,561.33 [-57,650.48, -51,619.76] |

Fresh PPO mean cost is 1,445,573.361625, about 2.96 below its historical report despite the same selected bundle and bitwise-equal exogenous tensors. This report uses the fresh matched evaluation; it does not claim historical PPO action equality. Historical (s,S) population SD is reconciled above to the current native sample convention. Neither original comparator evidence nor installed Inventory Lab was modified.

### Native operating costs and complete paired KPIs

| Mean 365-day cost component | (s,S) | PPO | LP |
| --- | --- | --- | --- |
| holding cost | 358,283.54 | 381,084.04 | 368,469.12 |
| lost sales cost | 451,304.50 | 255,153.51 | 91,149.43 |
| fixed cost | 232,840.02 | 244,207.16 | 348,277.93 |
| variable cost | 202,403.35 | 210,237.14 | 218,512.86 |
| shipping cost | 341,478.14 | 354,891.51 | 375,041.66 |

These are native realized costs, not planning objectives. More stock protection and accepted replenishment can raise holding, ordering or shipping costs while reducing shortages. Component sums can differ slightly from total cost because native counters accumulate in floating point. Optimization runtime is reported separately and is not added to the native business cost.

All 25 exported native episode KPIs follow. Each difference is LP minus reference with an approximate paired 95% interval, mean ± 1.96 × sample SD / sqrt(1,000). Rates remain native fractions in this table; costs and quantities use scenario units. Daily KPIs are per measurement day. The stockout-event and node/SKU-day counters coincide for this lost-sales scenario.

| Native KPI | LP mean | LP − (s,S) [95% CI] | LP − PPO [95% CI] |
| --- | --- | --- | --- |
| `total_cost` | 1,401,451.012 | -184,858.494 [-185,865.407, -183,851.582] | -44,122.350 [-45,029.853, -43,214.847] |
| `holding_cost` | 368,469.115 | +10,185.570 [+9,913.005, +10,458.135] | -12,614.922 [-12,887.851, -12,341.994] |
| `lost_sales_cost` | 91,149.433 | -360,155.067 [-361,274.667, -359,035.467] | -164,004.074 [-165,029.675, -162,978.472] |
| `fixed_cost` | 348,277.935 | +115,437.915 [+115,249.037, +115,626.793] | +104,070.775 [+103,881.979, +104,259.571] |
| `variable_cost` | 218,512.861 | +16,109.510 [+16,056.797, +16,162.222] | +8,275.721 [+8,227.212, +8,324.230] |
| `shipping_cost` | 375,041.656 | +33,563.513 [+33,473.243, +33,653.784] | +20,150.147 [+20,066.569, +20,233.725] |
| `fill_rate` | 0.983464 | +0.065346 [+0.065146, +0.065545] | +0.029756 [+0.029571, +0.029940] |
| `service_level` | 0.977834 | +0.070753 [+0.070584, +0.070922] | +0.032652 [+0.032484, +0.032821] |
| `inventory_turns` | 83.082 | +13.462 [+13.397, +13.528] | +14.227 [+14.162, +14.293] |
| `average_daily_total_cost` | 3,839.592 | -506.462 [-509.220, -503.703] | -120.883 [-123.369, -118.397] |
| `average_daily_holding_cost` | 1,009.504 | +27.906 [+27.159, +28.652] | -34.561 [-35.309, -33.814] |
| `average_daily_lost_sales_cost` | 249.724 | -986.726 [-989.794, -983.659] | -449.326 [-452.136, -446.516] |
| `average_daily_fixed_order_cost` | 954.186 | +316.268 [+315.751, +316.786] | +285.125 [+284.608, +285.643] |
| `average_daily_variable_order_cost` | 598.665 | +44.136 [+43.991, +44.280] | +22.673 [+22.540, +22.806] |
| `average_daily_shipping_cost` | 1,027.511 | +91.955 [+91.708, +92.202] | +55.206 [+54.977, +55.435] |
| `total_lost_units` | 1,822.989 | -7,203.101 [-7,225.493, -7,180.709] | -3,280.081 [-3,300.593, -3,259.569] |
| `stockout_node_sku_days` | 161.815 | -516.498 [-517.734, -515.262] | -238.362 [-239.593, -237.131] |
| `average_on_hand_units` | 1,326.923 | -256.524 [-257.726, -255.322] | -274.126 [-275.340, -272.911] |
| `average_pipeline_units` | 1,739.327 | +192.148 [+190.978, +193.318] | +130.286 [+129.146, +131.426] |
| `requested_order_frequency` | 0.942721 | +0.811885 [+0.811769, +0.812001] | +0.810289 [+0.810171, +0.810408] |
| `average_accepted_order_size` | 87.865 | -29.091 [-29.144, -29.038] | -32.850 [-32.903, -32.797] |
| `total_requested_quantity` | 218,793.425 | +8,631.508 [+8,565.982, +8,697.033] | -1,612.841 [-1,678.393, -1,547.289] |
| `total_accepted_quantity` | 218,512.861 | +16,109.510 [+16,056.797, +16,162.222] | +8,275.721 [+8,227.212, +8,324.230] |
| `constraint_binding_frequency` | 0.666748 | +0.541992 [+0.541201, +0.542784] | +0.532069 [+0.531267, +0.532871] |
| `stockout_events` | 161.815 | -516.498 [-517.734, -515.262] | -238.362 [-239.593, -237.131] |

| Native/derived line-count diagnostic per episode | LP mean | LP − (s,S) [95% CI] | LP − PPO [95% CI] |
| --- | --- | --- | --- |
| positive requested action lines | 12,731.44 | +10,964.50 [+10,962.94, +10,966.07] | +10,942.96 [+10,941.36, +10,944.56] |
| positive accepted action lines | 2,487.06 | +756.45 [+755.10, +757.80] | +745.44 [+744.09, +746.79] |
| constraint binding action lines | 8,488.77 | +8,268.30 [+8,259.60, +8,276.99] | +8,247.86 [+8,239.13, +8,256.58] |
| cancelled positive lines | 10,244.38 | +10,208.06 [+10,206.09, +10,210.03] | +10,197.52 [+10,195.54, +10,199.51] |

The LP requests 218,793.42 units per episode and the simulator accepts 218,512.86 (gap 280.56). Tiny positive interior-point requests are deliberately not rounded away; native minimum enforcement can cancel many such lines without removing much quantity. Consequently, requested-line frequency and constraint-binding frequency alone overstate operational activity. Accepted positive lines and accepted order size are the useful companion measures. Fixed activation costs are charged per accepted positive edge/SKU line, as defined by the native simulator. Cancelled-positive-line count is the difference between native requested and accepted counters.

### Service subgroups and late-window stability

Native aggregate service averages over 20 retailer/SKU cells, including nine cells with no demand. The following tables retain all 11 demanded pairs separately. Each pair is averaged over matched episodes; fill and service are percentages, and differences/intervals are percentage points. The full window is the 365 measured days; late is the last 125 days. Node indices are the native graph indices. Zero mean changes are retained rather than omitted.

**Full measurement window.**

| Node / SKU | LP fill % | LP service % | Fill Δ vs (s,S) [CI] | Service Δ vs (s,S) [CI] | Fill Δ vs PPO [CI] | Service Δ vs PPO [CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 3 / 1001 | 99.2183 | 98.0879 | +6.998 [+6.929, +7.067] | +13.123 [+13.019, +13.228] | +3.542 [+3.486, +3.599] | +6.939 [+6.847, +7.031] |
| 3 / 1002 | 98.9178 | 97.6016 | +6.521 [+6.453, +6.589] | +12.220 [+12.116, +12.324] | +4.827 [+4.765, +4.889] | +9.945 [+9.847, +10.044] |
| 3 / 1003 | 99.2323 | 98.1164 | +6.990 [+6.922, +7.058] | +13.138 [+13.034, +13.241] | +3.686 [+3.628, +3.744] | +7.148 [+7.056, +7.239] |
| 3 / 1005 | 98.3801 | 96.5455 | +6.482 [+6.416, +6.548] | +12.116 [+12.012, +12.220] | +5.294 [+5.230, +5.358] | +10.591 [+10.486, +10.695] |
| 3 / 1007 | 98.3531 | 96.4942 | +6.263 [+6.197, +6.329] | +11.902 [+11.799, +12.005] | +5.269 [+5.205, +5.333] | +10.693 [+10.591, +10.794] |
| 4 / 1001 | 99.0373 | 96.9882 | +8.493 [+8.425, +8.562] | +17.352 [+17.251, +17.453] | +2.253 [+2.207, +2.300] | +5.943 [+5.851, +6.035] |
| 4 / 1003 | 99.1052 | 97.3173 | +8.490 [+8.422, +8.558] | +17.522 [+17.419, +17.625] | +2.396 [+2.346, +2.446] | +6.213 [+6.119, +6.308] |
| 4 / 1004 | 97.3934 | 94.1236 | +6.524 [+6.449, +6.599] | +13.503 [+13.392, +13.613] | +0.059 [-0.003, +0.120] | +0.832 [+0.729, +0.935] |
| 4 / 1008 | 95.5314 | 90.7808 | +4.873 [+4.794, +4.953] | +10.823 [+10.707, +10.939] | +0.945 [+0.870, +1.020] | +4.591 [+4.469, +4.714] |
| 4 / 1009 | 98.0842 | 96.1800 | +3.485 [+3.428, +3.542] | +6.752 [+6.667, +6.837] | +1.090 [+1.037, +1.144] | +2.097 [+2.011, +2.182] |
| 4 / 1010 | 97.2980 | 93.4315 | +6.289 [+6.216, +6.362] | +13.055 [+12.939, +13.171] | -0.001 [-0.064, +0.061] | +0.312 [+0.207, +0.417] |

**Last 125 days.**

| Node / SKU | LP fill % | LP service % | Fill Δ vs (s,S) [CI] | Service Δ vs (s,S) [CI] | Fill Δ vs PPO [CI] | Service Δ vs PPO [CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 3 / 1001 | 99.2099 | 98.0544 | +6.930 [+6.813, +7.047] | +12.991 [+12.814, +13.169] | +3.514 [+3.418, +3.610] | +6.891 [+6.740, +7.042] |
| 3 / 1002 | 98.9446 | 97.6352 | +6.583 [+6.465, +6.700] | +12.262 [+12.084, +12.441] | +4.834 [+4.727, +4.941] | +9.946 [+9.775, +10.116] |
| 3 / 1003 | 99.2200 | 98.0640 | +6.900 [+6.787, +7.013] | +12.951 [+12.780, +13.122] | +3.650 [+3.552, +3.749] | +7.070 [+6.916, +7.225] |
| 3 / 1005 | 98.3450 | 96.4688 | +6.448 [+6.330, +6.565] | +12.019 [+11.838, +12.200] | +5.282 [+5.172, +5.391] | +10.540 [+10.362, +10.718] |
| 3 / 1007 | 98.3484 | 96.4752 | +6.272 [+6.157, +6.387] | +11.866 [+11.685, +12.046] | +5.297 [+5.188, +5.407] | +10.757 [+10.578, +10.936] |
| 4 / 1001 | 99.0386 | 97.0104 | +8.422 [+8.307, +8.536] | +17.470 [+17.296, +17.645] | +2.288 [+2.205, +2.372] | +6.042 [+5.880, +6.203] |
| 4 / 1003 | 99.1021 | 97.3328 | +8.460 [+8.347, +8.574] | +17.654 [+17.473, +17.835] | +2.337 [+2.257, +2.418] | +6.179 [+6.025, +6.334] |
| 4 / 1004 | 97.3798 | 94.1080 | +6.520 [+6.392, +6.647] | +13.438 [+13.243, +13.632] | +0.042 [-0.066, +0.150] | +0.838 [+0.659, +1.017] |
| 4 / 1008 | 95.4887 | 90.7696 | +4.796 [+4.657, +4.936] | +10.828 [+10.627, +11.029] | +0.901 [+0.771, +1.031] | +4.703 [+4.507, +4.900] |
| 4 / 1009 | 98.0341 | 96.0200 | +3.453 [+3.355, +3.551] | +6.674 [+6.522, +6.825] | +1.061 [+0.964, +1.158] | +2.001 [+1.849, +2.153] |
| 4 / 1010 | 97.2747 | 93.2632 | +6.284 [+6.159, +6.409] | +12.875 [+12.675, +13.075] | -0.011 [-0.116, +0.094] | +0.174 [-0.013, +0.362] |

No demanded-pair/window has a negative mean fill or service change against (s,S).

All 2 local mean deterioration pair/windows against PPO are retained: node 4/SKU 1010 (late): fill -0.0111 pp, service +0.1744 pp; node 4/SKU 1010 (measurement): fill -0.0014 pp, service +0.3121 pp. The intervals above show their uncertainty; an aggregate improvement does not imply improvement for every pair.

All negative local mean changes against PPO have paired 95% intervals that include zero; these data do not establish a local deterioration.

The aggregate last-125-day diagnostics use native recorded costs, demand and lost sales:

| Last-125 diagnostic | (s,S) | PPO | LP | LP − (s,S) [CI] | LP − PPO [CI] |
| --- | --- | --- | --- | --- | --- |
| total_cost | 543,302.94 | 495,222.23 | 482,274.56 | -61,028.39 [-61,647.25, -60,409.52] | -12,947.67 [-13,487.06, -12,408.28] |
| fill_rate (%) / Δ pp | 91.8185 | 95.3629 | 98.3261 | +6.5076 [+6.4722, +6.5430] | +2.9632 [+2.9314, +2.9950] |
| service_level (%) / Δ pp | 90.7087 | 94.5030 | 97.7601 | +7.0514 [+7.0209, +7.0819] | +3.2570 [+3.2286, +3.2855] |

Demand-volume quartiles are exploratory subgroups of 250 episodes, defined once from the reference native demand total. Since demand streams match, membership is identical for both comparisons. These intervals summarize episode variation within each subgroup, not additional parameter selection.

| Demand quartile | Native demand range | Cost Δ vs (s,S) [CI] | Fill Δ pp [CI] | Service Δ pp [CI] | Cost Δ vs PPO [CI] | Fill Δ pp [CI] | Service Δ pp [CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 108,936–109,912 | -177,420.02 [-179,223.15, -175,616.89] | +6.457 [+6.419, +6.494] | +7.021 [+6.988, +7.055] | -37,937.01 [-39,620.62, -36,253.39] | +2.904 [+2.868, +2.939] | +3.214 [+3.180, +3.249] |
| 2 | 109,912–110,245 | -182,436.42 [-184,309.74, -180,563.10] | +6.505 [+6.466, +6.545] | +7.060 [+7.027, +7.092] | -43,001.86 [-44,804.47, -41,199.26] | +2.967 [+2.929, +3.004] | +3.264 [+3.233, +3.295] |
| 3 | 110,245–110,523 | -185,775.32 [-187,614.74, -183,935.89] | +6.536 [+6.499, +6.574] | +7.083 [+7.051, +7.116] | -45,881.12 [-47,561.50, -44,200.74] | +3.001 [+2.965, +3.037] | +3.287 [+3.253, +3.320] |
| 4 | 110,524–111,761 | -193,802.22 [-195,786.03, -191,818.41] | +6.640 [+6.599, +6.680] | +7.137 [+7.101, +7.172] | -49,669.41 [-51,451.82, -47,887.01] | +3.031 [+2.994, +3.068] | +3.296 [+3.262, +3.331] |

Subgroup holding, lost-sale and fixed-order cost intervals, every full/late pair interval, and all native paired metrics are retained in [analysis vs (s,S)](../../runs/cuopt-lp/20261015-development/final-diagnostics/analysis-vs-ss.json), [analysis vs PPO](../../runs/cuopt-lp/20261015-development/final-diagnostics/analysis-vs-ppo.json), [uncertainty vs (s,S)](../../runs/cuopt-lp/20261015-development/final-diagnostics/uncertainty-vs-ss.json) and [uncertainty vs PPO](../../runs/cuopt-lp/20261015-development/final-diagnostics/uncertainty-vs-ppo.json).

### Final solver execution and resource accounting

Confirmation completed 425,000 accepted optimal LP decisions from 425,001 actual cuOpt solve attempts, with 1 checked recovery decisions and 0 unrecovered failures. Accepted statuses: `{"Optimal": 425000}`; all attempt statuses: `{"IterationLimit": 1, "Optimal": 425000}`. Maximum accepted absolute primal violation is 7.8267e-05; maximum scaled violation is 3.40676e-05. Every returned action passed the independent componentwise tolerance check. Recoveries and rejected attempts, if any, remain separately identifiable in [solver diagnostics](../../runs/cuopt-lp/20261015-development/final-evaluation/out/solver-diagnostics.json).

The single recovery occurred in shard 02, day 271, environment 1. Barrier reached its 100-iteration limit after 0.3749 seconds; that nonoptimal result was rejected. Re-solving the identical LP with the configured PDLP/presolve/crossover settings returned an accepted optimal solution in 0.7360 seconds. No heuristic action was substituted. The original attempt and successful recovery are both retained in the diagnostic event record.

The selected H=28 formulation has 2,268 rows, 3,836 columns and 6,824 nonzeros; its sparse host arrays occupy 90,964 bytes. The extra rows and columns relative to the initial mean-only LP are the soft safety constraints and shortfall variables. Sparse structure is cached by the forecast lead tuple; daily right-hand sides and linear costs are refreshed from causal observations.

| Measured component | Median ms | p95 ms | Maximum ms |
| --- | --- | --- | --- |
| Host model build (one LP) | 0.6211 | 0.7310 | 16.5847 |
| cuOpt host input setters (one LP) | 0.1167 | 0.1402 | 1.1773 |
| Worker IPC overhead (one LP) | 0.5305 | 0.6116 | 3.4321 |
| GPU Solve, including any retry (one accepted LP) | 90.5254 | 100.5185 | 1,259.7807 |
| Solution retrieval (one LP) | 0.0025 | 0.0034 | 0.0354 |
| End-to-end policy call (two environments) | 185.1060 | 216.4260 | 1,365.7291 |

Host setters, solution retrieval and interprocess overhead are timed separately. The public solver call includes its internal host/device transfers; those transfers are not claimed as an independently measured quantity. Each policy-call sample contains two sequential LP decisions. Latencies include measured recoveries and startup outliers where applicable.

The 16 final GPU jobs took 45.87 minutes from first allocation start to last completion, including setup and cleanup, and consumed 11.708 allocated GPU-hours. Actual native evaluator time summed over shards was 11.242 process-hours; the longest shard took 43.23 minutes. The unchanged native aggregation took 94.86 seconds. Assigned-device monitoring sampled a peak of 763 MiB GPU memory and mean utilization 51.97%. The largest recorded final GPU-job step host RSS was 14.749 GiB. GPU samples are ten seconds apart, identified by each worker’s PCI bus, and may miss transient peaks. The host RSS maximum may include container startup. [Full final performance](../../runs/cuopt-lp/20261015-development/final-performance.json) retains each shard and accounting caveat.

For context, the complete 1,000-episode native comparator evaluations took 136.34 seconds for (s,S) and 243.38 seconds for PPO, each in one CPU simulation process with two environments. The LP’s lower native operating cost therefore comes with substantially greater compute requirements and a GPU runtime dependency. These are observed policy-evaluation timings, not a controlled comparison of CPU and GPU LP solvers.

The complete experiment ledger contains 561 staged attempts plus its retained early setup history. At completion the owned Slurm allocations total 53.355 GPU-hours and 166.248 CPU-core-hours, including installation, failed attempts, development, comparator work, final evaluation and diagnostics. These are allocated-resource costs, not GPU busy time. [Attempt history](../../runs/cuopt-lp/20261015-development/attempt-history.json) and [scheduler accounting](../../runs/cuopt-lp/20261015-development/scheduler-accounting.tsv) preserve states, exits, commands, inputs and resource use. A controlled two-process/one-GPU probe achieved only 0.52231× the serial throughput while preserving all native tensors, so final throughput used one process per GPU. No GPU-versus-CPU LP speedup claim is made.

The actual GPU worker reports cuOpt 26.10.0, NumPy 2.4.6, NVIDIA H100 80GB HBM3, compute capability 9.0, CUDA runtime API 13020 (13.2) and driver API 13000. The system driver was 580.159.04. The native runtime used Python 3.13.16, Inventory Lab 0.2.0 at the recorded immutable revision, NumPy 2.5.4, pandas 3.0.6, torch 2.14.1, Pydantic 2.14.1, PyYAML 6.0.3, and optional SciPy 1.18.1 for sparse formulation. The [dependency preservation check](../../runs/cuopt-lp/20261015-development/dependency-preservation.json) verifies unchanged native dependency sources/versions. These runtime and hardware observations establish actual GPU execution, independently of the presence of cuOpt skill instructions.

## Stopping decision, limitations and handoff

The retained policy satisfies the numerical, causal-state, native-grouping, sustained-execution, export/reload and horizon gates. The scientific outcome follows the matched final comparisons above; it is separate from successful implementation. There was no tuning after the freeze. The pre-final stopping decision rests on measured development evidence: the shortage and activation failures of the initial LP were addressed; upstream buffers, calendars, EOQ scales, buffer shape/size, linear price strength, horizon and solver settings were tested; nearby regressing settings bracket the retained region; and fixed finalists were checked on 64 additional development episodes. The higher-safety z2.5 alternative remains a statistically tied cost / better service-and-risk option, rather than an alternative claimed inferior in every respect. The 28/56 plateau removes a measured reason to extend the horizon or introduce a terminal approximation.

Final read-only lint and formatting checks passed for all 16 Python files. The [static validation record](../../runs/cuopt-lp/20261015-development/static-validation.json) also confirms that all 69 frozen executable/configuration/dependency/scenario hashes remain unchanged and that portable source/configuration contains no site-specific execution settings. Exact final commands are retained with [an evaluation shard](../../runs/cuopt-lp/20261015-development/final-evaluation-part00/run.sh), [native aggregation](../../runs/cuopt-lp/20261015-development/final-evaluation/run.sh) and [paired diagnostics](../../runs/cuopt-lp/20261015-development/final-diagnostics/run.sh).

This is a practical local plateau in the approved continuous LP family, not a global optimum. Exact activation and minimum-shipment disjunctions require a different optimization family. Mean projection bias is negligible here, while additional upstream stock and excessive review periods regressed. Stateful PDLP warm starts remain an unmeasured engineering option; cold PDLP was about 6.9× slower in the common-state benchmark, and no-presolve PDLP produced rejected nonfinite solutions. The documented warm-start path targets PDLP; initial vectors can be mapped through presolve, while retaining full PDLP state has separate restrictions. This experiment does not claim warm starts cannot help. See the [NVIDIA feature documentation](https://docs.nvidia.com/cuopt/user-guide/latest/lp-qp-features.html) and [warm-start FAQ](https://docs.nvidia.com/cuopt/user-guide/latest/faq.html).

Economic claims apply only to the baseline scenario and tested runtime. Current forecast means, rounded mean lead times, heuristic risk buffers, and linear approximations to fixed activation costs and minimum shipments remain approximations; native evaluation enforces and scores the actual business rules. Aggregate service includes zero-demand cells, so demanded-pair evidence must accompany it. The exact reload claim covers the recorded common observations and replicated development trajectories, not every future stream or platform. The historical confirmation set was already exposed by comparator reports; a separate registered holdout and additional scenarios would be needed for broader generalization claims. No such unmeasured claim is made here.

Retain the frozen policy as the baseline LP example and its higher-safety neighbor as a documented development tradeoff. The Inventory Agent manager should re-read the current Arena metric catalog before submitting the completed five-key metrics and handoff. This developer assignment did not change Arena lifecycle state. There is no training checkpoint: the exported JSON is the portable policy bundle, loaded together with compatible native scenario components and the pinned GPU runtime.

| Artifact | Location |
| --- | --- |
| Best valid bundle | [frozen policy.json](../../runs/cuopt-lp/20261015-development/frozen-best/policy.json) |
| Canonical configuration | [baseline_cuopt_lp.yaml](../../configs/policies/baseline_cuopt_lp.yaml) |
| Frozen code and hashes | [source archive](../../runs/cuopt-lp/20261015-development/frozen-best/source.tar) · [freeze record](../../runs/cuopt-lp/20261015-development/frozen-best/freeze.json) |
| Final native evaluation | [final-evaluation/out](../../runs/cuopt-lp/20261015-development/final-evaluation/out/) |
| Canonical Arena metrics | [metrics.json](../../runs/cuopt-lp/20261015-development/metrics.json) |
| Manager handoff | [handoff.json](../../runs/cuopt-lp/20261015-development/handoff.json) |
| Fresh and relocated reload proof | [relocation-proof.json](../../runs/cuopt-lp/20261015-development/review-z225-relocation-proof/relocation-proof.json) |
| Selected horizon qualification | [28/56 study](../../runs/cuopt-lp/20261015-development/review-window-z225-horizon-study.json) |
| Selection and search closure | [selection decision](../../runs/cuopt-lp/20261015-development/selection-decision.json) · [practical plateau](../../runs/cuopt-lp/20261015-development/practical-plateau.json) |
| Attempts and performance | [attempt ledger](../../runs/cuopt-lp/20261015-development/attempt-history.json) · [final performance](../../runs/cuopt-lp/20261015-development/final-performance.json) |
