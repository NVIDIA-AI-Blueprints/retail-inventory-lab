# cuOpt multi-echelon optimization

## Abstract

The selected a1-15 policy solves a daily coupled LP, then applies its original rounding/deadband and conservative source/pool projection. It accepts the recorded solver statuses/residual criterion and otherwise uses the tuned-parent fallback. These rules intentionally differ from the existing deterministic `cuopt-lp` recipe. The CPU builds sparse problems; the existing isolated worker runs cuOpt on GPU. Historical mean total cost was 19391849.6796875 CU. Historical metrics are from 256 validation trajectories (eight groups of 32), split between GB300 and Ada, with 180 warmup and 365 measured days. The user waived final reserved evaluation and selected-policy diagnostic replay. SUCCESS records early closure only.

## Method

Arena record: `experiment-e5e6a0ac-84ad-4000-b2f1-230c2b71bd61`. Parent: `experiment-841c1418-8d23-47ad-89de-0c7e51722979`. Read the [approved-plan summary](../../plans/cuopt-multiechelon-optimization.md) for the hypothesis, budget, success criteria, and amendments.

Install the examples environment with `uv sync --frozen`. Also run `uv sync --frozen --extra cuopt` and `uv sync --frozen --project src/cuopt-lp/solver-runtime`. A compatible NVIDIA GPU/driver is required by the solver; the simulator defaults to CPU. Run these commands from `examples/` with fresh output paths:

```bash
uv run --frozen --extra cuopt python src/cuopt-multiechelon-optimization/evaluate.py --solver-python src/cuopt-lp/solver-runtime/.venv/bin/python --evaluation configs/evaluation/research_smoke.yaml --output runs/cuopt-multiechelon-optimization/smoke
uv run --frozen --extra cuopt python src/cuopt-multiechelon-optimization/evaluate.py --solver-python src/cuopt-lp/solver-runtime/.venv/bin/python --policy runs/cuopt-multiechelon-optimization/smoke/policy.json --evaluation configs/evaluation/research_smoke.yaml --output runs/cuopt-multiechelon-optimization/reload
```

The smoke protocol is two episodes, two warmup days plus two measured days, with two environments unless overridden. cuOpt manual validation can use one environment. New output contains native results, metrics, provenance, and completion checks. Reload runs reconstruct the policy in a fresh process. These runs establish compatibility, not historical policy quality.

Historical Inventory Lab revision was `dea63134141567c8faec6705204ed4759f4ceb75`. [Provenance](assets/provenance.json) records the scenario identity, source hashes, and original plan hash. The current packaged scenario source digest is checked before execution. Runtime/dependency versions and current resolved identity are recorded in each new run; original results are not reattributed to the port.

`configs/evaluation/research_confirmation.yaml` retains the ordered 1,000 reserved seed labels and 180+365-day protocol. With `--num-envs 32`, native grouping is 31×32 plus eight. This is an optional new replication run, not part of smoke validation or permission to tune on those outcomes. Historical seed/group provenance is retained in [seeds](assets/seeds.json).

## Results (KPIs)

The exact displayed values below come from [historical Arena metrics](assets/historical-metrics.json). Cost means, sample SD and CVaR are CU per measured trajectory; fill/service are means of native trajectory percentages. Rate deltas are percentage points; other deltas are absolute. Parent values are recorded leaderboard references, not new measurements.

| Metric | Unit; direction | Candidate | Parent | Candidate − parent |
|---|---|---:|---:|---:|
| `mean_total_cost` | CU / measured trajectory; lower | 19391849.6796875 | 21626292.344 | -2234442.6643125005 |
| `mean_fill_rate_percentage` | %; higher | 96.50022429414092 | 85.016339 | 11.483885294140919 |
| `mean_service_level_percentage` | %; higher | 95.82416941411792 | 84.387901 | 11.436268414117919 |
| `total_cost_std` | CU; lower | 45787.86641885725 | 71703.21118 | -25915.344761142747 |
| `cvar_95_total_cost` | CU; lower | 19492111.846153848 | 21777326.52 | -2285214.6738461517 |

Historical metrics are from 256 validation trajectories (eight groups of 32), split between GB300 and Ada, with 180 warmup and 365 measured days. The user waived final reserved evaluation and selected-policy diagnostic replay. SUCCESS records early closure only.

SD uses ddof=1; CVaR95 averages the largest 13 of 256 costs. [Closure evidence](assets/closure-summary.json) records validation coverage and waived work; no reserved-test confidence claim is made.

## Learnings

Joint route and shared-capacity decisions produced useful validation results. The approximation and early closure limit what can be claimed about final performance and reproducibility. New smoke results must not be used to support these historical quality conclusions.

## Conclusions

Retain the selected policy as a reproducible research result with the limitations above.  Full research campaigns and policy improvements are separate work.

## References

- [Plan](../../plans/cuopt-multiechelon-optimization.md), [provenance](assets/provenance.json), [historical metrics](assets/historical-metrics.json), and [seed identities](assets/seeds.json).
- [Evaluation entry point](evaluate.py) and [supported workflow index](../../README.md).
- [Parent experiment](../tuned-ss-thresholds/README.md).
