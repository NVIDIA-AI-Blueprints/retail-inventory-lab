# Native (s,S) evaluation

## Abstract

This maintained workflow demonstrates policy execution on the packaged constrained retail scenario. Bounded checks establish API, artifact, and execution compatibility; this workflow does not claim a measured policy-quality improvement.

## Method

Run from `examples/`:

```bash
uv run --frozen python src/s-s/evaluate.py --evaluation configs/evaluation/smoke.yaml --output runs/ss-smoke
```

The default is `constrained_economic_sku_classes`. The native heuristic requests
orders; the simulator applies stock/dispatch constraints and computes KPIs.
Use `--policy configs/policies/baseline_ss.yaml` for explicit heuristic settings.
See the [examples guide](../../README.md) for longer protocols and custom catalogs.

## Results (KPIs)

| Evidence | Result | Interpretation |
|---|---|---|
| Native cost, fill, service, SD and CVaR | Written to each evaluation's `metrics.json` | Depends on the selected policy and protocol |
| Committed policy-quality comparison | Unavailable for this workflow | See the separately recorded research experiments in the examples index |

Use a fresh output directory for validation. A completed smoke run demonstrates compatibility only; its short horizon is not comparable to the historical 365-day measurements.

## Learnings

Keep policy inputs, artifact identity, and evaluation grouping consistent. Diagnostic or training outputs alone do not establish policy quality.

## Conclusions

Use this workflow as an executable starting point. Evaluate under a declared research protocol before drawing cost or service conclusions.

## References

- [Supported commands, protocols, and experiment reports](../../README.md).
- [Report-writing guidance](../../.agents/skills/inventory-policy-development/references/experiment-report.md).
