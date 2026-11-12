# Native baseline (s,S)

## Abstract

The policy uses native dynamic reorder levels and primary-route mapping. It outputs requested shipments; the simulator determines accepted shipments. There are no trained weights. Historical mean total cost was 24621101.086 CU. Historical evaluation used 1,000 reserved trajectories, grouped 31×32 plus eight, with 180 warmup and 365 measured days on GB300. Separate 32/eight-row diagnostic reloads passed.

## Method

Arena record: `experiment-62612b8b-d42f-4f9f-9cc5-e93b639c1b73`. Parent: `none (root)`. Read the [approved-plan summary](../../plans/baseline-ss-policy.md) for the hypothesis, budget, success criteria, and amendments.

Install the examples environment with `uv sync --frozen`. Run these commands from `examples/` with fresh output paths:

```bash
uv run --frozen python src/baseline-ss-policy/evaluate.py --evaluation configs/evaluation/research_smoke.yaml --output runs/baseline-ss-policy/smoke
uv run --frozen python src/baseline-ss-policy/evaluate.py --policy runs/baseline-ss-policy/smoke/policy.json --evaluation configs/evaluation/research_smoke.yaml --output runs/baseline-ss-policy/reload
```

The smoke protocol is two episodes, two warmup days plus two measured days, with two environments unless overridden. cuOpt manual validation can use one environment. New output contains native results, metrics, provenance, and completion checks. Reload runs reconstruct the policy in a fresh process. These runs establish compatibility, not historical policy quality.

Historical Inventory Lab revision was `dea63134141567c8faec6705204ed4759f4ceb75`. [Provenance](assets/provenance.json) records the scenario identity, source hashes, and original plan hash. The current packaged scenario source digest is checked before execution. Runtime/dependency versions and current resolved identity are recorded in each new run; original results are not reattributed to the port.

`configs/evaluation/research_confirmation.yaml` retains the ordered 1,000 reserved seed labels and 180+365-day protocol. With `--num-envs 32`, native grouping is 31×32 plus eight. This is an optional new replication run, not part of smoke validation or permission to tune on those outcomes. Historical seed/group provenance is retained in [seeds](assets/seeds.json).

## Results (KPIs)

The exact displayed values below come from [historical Arena metrics](assets/historical-metrics.json). Cost means, sample SD and CVaR are CU per measured trajectory; fill/service are means of native trajectory percentages. Rate deltas are percentage points; other deltas are absolute. Parent values are recorded leaderboard references, not new measurements.

| Metric | Unit; direction | Candidate | Parent | Candidate − parent |
|---|---|---:|---:|---:|
| `mean_total_cost` | CU / measured trajectory; lower | 24621101.086 | N/A | N/A |
| `mean_fill_rate_percentage` | %; higher | 85.007422 | N/A | N/A |
| `mean_service_level_percentage` | %; higher | 87.528444 | N/A | N/A |
| `total_cost_std` | CU; lower | 73969.349096 | N/A | N/A |
| `cvar_95_total_cost` | CU; lower | 24781047.44 | N/A | N/A |

Historical evaluation used 1,000 reserved trajectories, grouped 31×32 plus eight, with 180 warmup and 365 measured days on GB300. Separate 32/eight-row diagnostic reloads passed.

The archived [statistics](assets/statistics.json) retain the produced whole-group uncertainty summaries. SD uses ddof=1; CVaR95 averages the largest 50 of 1,000 costs.

## Learnings

Native cost-aware thresholds provide a reproducible reference but leave supply and routing opportunities unexplored. New smoke results must not be used to support these historical quality conclusions.

## Conclusions

Retain this baseline as the root comparator.  Full research campaigns and policy improvements are separate work.

## References

- [Plan](../../plans/baseline-ss-policy.md), [provenance](assets/provenance.json), [historical metrics](assets/historical-metrics.json), and [seed identities](assets/seeds.json).
- [Evaluation entry point](evaluate.py) and [supported workflow index](../../README.md).
- [Native baseline workflow](../s-s/README.md).
