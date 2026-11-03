# Stochastic cuOpt LP

This optional optimization workflow defaults to
`constrained_economic_sku_classes`. The simulator remains authoritative for
accepted shipments, costs, shared capacity allocation and service.

The example requires an independently provisioned cuOpt solver Python
interpreter, supplied as `--solver-python`. Install the examples-side numerical
dependencies from `examples/` with `uv sync --frozen --extra cuopt`.
Inspect the entry point for the policy and evaluation protocol arguments:

```bash
uv run --frozen --extra cuopt python src/cuopt-stochastic-lp/evaluate.py --help
uv run --frozen --extra cuopt python src/cuopt-stochastic-lp/check.py --output runs/cuopt-stochastic-lp-checks
```

Policy configurations in `configs/policies/` are research starting points.
Use the [(s,S) workflow](../s-s/README.md) to start without a solver.
