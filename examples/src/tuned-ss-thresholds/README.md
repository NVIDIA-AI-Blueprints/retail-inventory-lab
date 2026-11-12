# Tuned (s,S) thresholds

## Abstract

The policy modifies native reorder levels with six `delta` offsets and six `beta` multipliers, retaining primary routing. The historical selected vector is candidate-068. The shared tuned policy implementation is also the parent of the LP and PPO methods. Historical mean total cost was 21626292.344 CU. Historical evaluation used 1,000 reserved trajectories, grouped 31×32 plus eight, with 180 warmup and 365 measured days on GB300. Separate 32/eight-row diagnostic reloads passed.

## Method

Arena record: `experiment-841c1418-8d23-47ad-89de-0c7e51722979`. Parent: `experiment-62612b8b-d42f-4f9f-9cc5-e93b639c1b73`. Read the [approved-plan summary](../../plans/tuned-ss-thresholds.md) for the hypothesis, budget, success criteria, and amendments.

Install the examples environment with `uv sync --frozen`. Run these commands from `examples/` with fresh output paths:

```bash
uv run --frozen python src/tuned-ss-thresholds/evaluate.py --evaluation configs/evaluation/research_smoke.yaml --output runs/tuned-ss-thresholds/smoke
uv run --frozen python src/tuned-ss-thresholds/evaluate.py --policy runs/tuned-ss-thresholds/smoke/policy.json --evaluation configs/evaluation/research_smoke.yaml --output runs/tuned-ss-thresholds/reload
uv run --frozen python src/tuned-ss-thresholds/search.py --evaluation configs/evaluation/research_smoke.yaml --validation configs/evaluation/research_validation_smoke.yaml --max-candidates 2 --finalists 1 --output runs/tuned-ss-thresholds/search-smoke
```

The smoke protocol is two episodes, two warmup days plus two measured days, with two environments unless overridden. cuOpt manual validation can use one environment. New output contains native results, metrics, provenance, and completion checks. Reload runs reconstruct the policy in a fresh process. These runs establish compatibility, not historical policy quality.

The search evaluates the recorded candidate list on the supplied screening protocol, then its shortlist on a disjoint validation protocol. It does not rerun the original adaptive proposal generation. Changing hardware or protocol can change selection; the frozen historical candidate remains unchanged.

Historical Inventory Lab revision was `dea63134141567c8faec6705204ed4759f4ceb75`. [Provenance](assets/provenance.json) records the scenario identity, source hashes, and original plan hash. The current packaged scenario source digest is checked before execution. Runtime/dependency versions and current resolved identity are recorded in each new run; original results are not reattributed to the port.

`configs/evaluation/research_confirmation.yaml` retains the ordered 1,000 reserved seed labels and 180+365-day protocol. With `--num-envs 32`, native grouping is 31×32 plus eight. This is an optional new replication run, not part of smoke validation or permission to tune on those outcomes. Historical seed/group provenance is retained in [seeds](assets/seeds.json).

## Results (KPIs)

The exact displayed values below come from [historical Arena metrics](assets/historical-metrics.json). Cost means, sample SD and CVaR are CU per measured trajectory; fill/service are means of native trajectory percentages. Rate deltas are percentage points; other deltas are absolute. Parent values are recorded leaderboard references, not new measurements.

| Metric | Unit; direction | Candidate | Parent | Candidate − parent |
|---|---|---:|---:|---:|
| `mean_total_cost` | CU / measured trajectory; lower | 21626292.344 | 24621101.086 | -2994808.7419999987 |
| `mean_fill_rate_percentage` | %; higher | 85.016339 | 85.007422 | 0.008916999999996733 |
| `mean_service_level_percentage` | %; higher | 84.387901 | 87.528444 | -3.140542999999994 |
| `total_cost_std` | CU; lower | 71703.21118 | 73969.349096 | -2266.137916000007 |
| `cvar_95_total_cost` | CU; lower | 21777326.52 | 24781047.44 | -3003720.920000002 |

Historical evaluation used 1,000 reserved trajectories, grouped 31×32 plus eight, with 180 warmup and 365 measured days on GB300. Separate 32/eight-row diagnostic reloads passed.

The archived [statistics](assets/statistics.json) retain the produced whole-group uncertainty summaries. SD uses ddof=1; CVaR95 averages the largest 50 of 1,000 costs.

## Learnings

Threshold tuning reduced total cost while reducing overall service level. A cost improvement alone does not establish a service improvement. New smoke results must not be used to support these historical quality conclusions.

## Conclusions

Retain the selected policy as a reproducible research result with the limitations above.  Full research campaigns and policy improvements are separate work.

## References

- [Plan](../../plans/tuned-ss-thresholds.md), [provenance](assets/provenance.json), [historical metrics](assets/historical-metrics.json), and [seed identities](assets/seeds.json).
- [Evaluation entry point](evaluate.py) and [supported workflow index](../../README.md).
- [Parent experiment](../baseline-ss-policy/README.md).
