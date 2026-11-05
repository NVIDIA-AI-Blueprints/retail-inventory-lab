# Stochastic cuOpt LP

This optional optimization workflow defaults to
`constrained_economic_sku_classes`. The simulator remains authoritative for
accepted shipments, costs, shared capacity allocation and service.

The example requires an independently provisioned cuOpt solver Python
interpreter, supplied as `--solver-python`. Install the examples-side numerical
dependencies from `examples/` with `uv sync --frozen --extra cuopt`.
Provision the locked GPU solver environment separately:

```bash
uv sync --frozen --project src/cuopt-stochastic-lp/solver-runtime
```

Pass `--solver-python src/cuopt-stochastic-lp/solver-runtime/.venv/bin/python`
to evaluation on a machine with a compatible NVIDIA GPU/driver. The examples-side
`cuopt` extra installs SciPy; the separate runtime installs `cuopt-cu13`.
Scenario sampling and sparse inventory constraints belong to the example;
`solver_worker.py` delegates optimization to cuOpt `DataModel` and
`solver.Solve`. The reduction and primal/dual scripts are optional numerical
diagnostics, outside the standard policy path.

This is a hybrid CPU/GPU workflow: scenario sampling and NumPy/SciPy sparse
problem construction run on the CPU, cuOpt solves on the GPU, and solutions
return through CPU IPC. Running the simulator on CUDA adds state transfers at
each planning decision. Use a CPU evaluation runtime for this recipe to avoid
those simulator-to-host transfers; the solver still uses its GPU. The workflow
does not demonstrate end-to-end GPU-resident stochastic planning.

Inspect the entry point for the policy and evaluation protocol arguments:

```bash
uv run --frozen --extra cuopt python src/cuopt-stochastic-lp/evaluate.py --help
uv run --frozen --extra cuopt python src/cuopt-stochastic-lp/check.py --output runs/cuopt-stochastic-lp-checks
```

Policy configurations in `configs/policies/` are research starting points.
Use the [(s,S) workflow](../s-s/README.md) to start without a solver.
