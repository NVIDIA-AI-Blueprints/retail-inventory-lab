# Native (s,S) evaluation

Run from `examples/`:

```bash
uv run --frozen python src/s-s/evaluate.py --evaluation configs/evaluation/smoke.yaml --output runs/ss-smoke
```

The default is `constrained_economic_sku_classes`. The native heuristic requests
orders; the simulator applies stock/dispatch constraints and computes KPIs.
Use `--policy configs/policies/baseline_ss.yaml` for explicit heuristic settings.
See the [examples guide](../../README.md) for longer protocols and custom catalogs.
