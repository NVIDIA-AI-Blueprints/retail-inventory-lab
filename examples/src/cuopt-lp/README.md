# Deterministic cuOpt LP

This optional optimization workflow defaults to
`constrained_economic_sku_classes`. The simulator remains authoritative for
accepted shipments, costs, shared capacity allocation and service.

The example requires an independently provisioned cuOpt solver Python
interpreter, supplied as `--solver-python`. Install the examples-side numerical
dependencies from `examples/` with `uv sync --frozen --extra cuopt`.
Provision the locked GPU solver environment separately:

```bash
uv sync --frozen --project src/cuopt-lp/solver-runtime
```

Pass `--solver-python src/cuopt-lp/solver-runtime/.venv/bin/python` to evaluation
on a machine with a compatible NVIDIA GPU/driver. The examples-side `cuopt`
extra installs SciPy; the separate runtime installs `cuopt-cu13`.
`solver_worker.py` builds a cuOpt `DataModel` and calls `solver.Solve`; the
example supplies the inventory formulation, not an LP optimization algorithm.

This is a hybrid CPU/GPU workflow: NumPy/SciPy construct the sparse problem on
the CPU, the worker invokes cuOpt on the GPU, and the solution returns to the
policy through CPU IPC. Running the simulator on CUDA therefore adds state
transfers for every planning decision. Use a CPU evaluation runtime for this
recipe to avoid those simulator-to-host transfers; the solver still uses its
GPU. This example does not demonstrate an end-to-end GPU-resident planning loop.

Inspect the entry point for the policy and evaluation protocol arguments:

```bash
uv run --frozen --extra cuopt python src/cuopt-lp/evaluate.py --help
uv run --frozen --extra cuopt python src/cuopt-lp/check.py --output runs/cuopt-lp-checks.json
uv run --frozen --extra cuopt python src/cuopt-lp/check_decomposition.py --output runs/decomposition-checks.json
```

Policy configurations in `configs/policies/` are research starting points.
Use the [(s,S) workflow](../s-s/README.md) to start without a solver.

The CPU decomposition check verifies separable fixtures and rejection of shared
supplier/pool constraints. The default policy uses the coupled formulation.
