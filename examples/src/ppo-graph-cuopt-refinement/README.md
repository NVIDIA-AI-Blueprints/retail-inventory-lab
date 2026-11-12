# PPO cohort/refill refinement

## Abstract

The selected policy is a cohort MLP controller with 157 causal observation features and 54 latent controls, followed by a fixed three-pass refill allocator. It is not a graph neural network despite its historical experiment slug. A receipt-history filter uses past accepted shipments and observed aggregate pipeline changes. Actor/critic cannot inspect hidden arrival buckets, RNG, or episode-end metadata. Deployment does not invoke cuOpt. Historical mean total cost was 18643945.382 CU. Historical evaluation used 1,000 reserved trajectories, grouped 31×32 plus eight, with 180 warmup and 365 measured days on GB300. Separate 32/eight-row diagnostic reloads passed. The 5% target was not met: the reported improvement is 3.856797%. The parent used 256 validation rows on mixed devices; this is not a matched or paired final comparison.

## Method

Arena record: `experiment-646d4d09-732d-49aa-8770-730c9d8ff3e6`. Parent: `experiment-e5e6a0ac-84ad-4000-b2f1-230c2b71bd61`. Read the [approved-plan summary](../../plans/ppo-graph-cuopt-refinement.md) for the hypothesis, budget, success criteria, and amendments.

Install the examples environment with `uv sync --frozen`. Run these commands from `examples/` with fresh output paths:

```bash
uv run --frozen python src/ppo-graph-cuopt-refinement/evaluate.py --evaluation configs/evaluation/research_smoke.yaml --output runs/ppo-graph-cuopt-refinement/smoke
uv run --frozen python src/ppo-graph-cuopt-refinement/train.py --config configs/training/research_ppo_smoke.yaml --output runs/ppo-graph-cuopt-refinement/continuation
uv run --frozen python src/ppo-graph-cuopt-refinement/evaluate.py --checkpoint runs/ppo-graph-cuopt-refinement/continuation/policy.pt --evaluation configs/evaluation/research_smoke.yaml --output runs/ppo-graph-cuopt-refinement/reload
```

The smoke protocol is two episodes, two warmup days plus two measured days, with two environments unless overridden. cuOpt manual validation can use one environment. New output contains native results, metrics, provenance, and completion checks. Reload runs reconstruct the policy in a fresh process. These runs establish compatibility, not historical policy quality.

For the selected full continuation recipe, use `configs/training/research_ppo.yaml` and `--device cuda`. It defaults to the retained trace-a-0512 ancestor with fresh optimizer state, as in the original run. The smoke recipe uses two updates, batch two, rollout eight, and independently generated 6–10-day cutoffs with no critic-only warmup. It tests actual actor updates and reload, not training quality. [Checkpoint lineage](assets/checkpoint-lineage.json) identifies the preserved ancestry; its original path strings are historical identifiers, not required runtime files.

Historical Inventory Lab revision was `dea63134141567c8faec6705204ed4759f4ceb75`. [Provenance](assets/provenance.json) records the scenario identity, source hashes, and original plan hash. The current packaged scenario source digest is checked before execution. Runtime/dependency versions and current resolved identity are recorded in each new run; original results are not reattributed to the port.

`configs/evaluation/research_confirmation.yaml` retains the ordered 1,000 reserved seed labels and 180+365-day protocol. With `--num-envs 32`, native grouping is 31×32 plus eight. This is an optional new replication run, not part of smoke validation or permission to tune on those outcomes. Historical seed/group provenance is retained in [seeds](assets/seeds.json).

## Results (KPIs)

The exact displayed values below come from [historical Arena metrics](assets/historical-metrics.json). Cost means, sample SD and CVaR are CU per measured trajectory; fill/service are means of native trajectory percentages. Rate deltas are percentage points; other deltas are absolute. Parent values are recorded leaderboard references, not new measurements.

| Metric | Unit; direction | Candidate | Parent | Candidate − parent |
|---|---|---:|---:|---:|
| `mean_total_cost` | CU / measured trajectory; lower | 18643945.382 | 19391849.6796875 | -747904.2976875007 |
| `mean_fill_rate_percentage` | %; higher | 96.521689 | 96.50022429414092 | 0.02146470585907423 |
| `mean_service_level_percentage` | %; higher | 95.03178 | 95.82416941411792 | -0.7923894141179204 |
| `total_cost_std` | CU; lower | 36889.58232 | 45787.86641885725 | -8898.28409885725 |
| `cvar_95_total_cost` | CU; lower | 18723549.2 | 19492111.846153848 | -768562.6461538486 |

Historical evaluation used 1,000 reserved trajectories, grouped 31×32 plus eight, with 180 warmup and 365 measured days on GB300. Separate 32/eight-row diagnostic reloads passed. The 5% target was not met: the reported improvement is 3.856797%. The parent used 256 validation rows on mixed devices; this is not a matched or paired final comparison.

The archived [statistics](assets/statistics.json) retain the produced whole-group uncertainty summaries. SD uses ddof=1; CVaR95 averages the largest 50 of 1,000 costs.

## Learnings

The selected continuation improved descriptive cost relative to the reported parent, but missed the research target. Diminishing gains and rejected alternative maps motivate a new hypothesis rather than relabeling the target as achieved. New smoke results must not be used to support these historical quality conclusions.

## Conclusions

Retain the selected policy as a reproducible research result with the limitations above. The 5% target remains unmet despite the preserved SUCCESS lifecycle status. Full research campaigns and policy improvements are separate work.

## References

- [Plan](../../plans/ppo-graph-cuopt-refinement.md), [provenance](assets/provenance.json), [historical metrics](assets/historical-metrics.json), and [seed identities](assets/seeds.json).
- [Evaluation entry point](evaluate.py) and [supported workflow index](../../README.md).
- [Parent experiment](../cuopt-multiechelon-optimization/README.md).
