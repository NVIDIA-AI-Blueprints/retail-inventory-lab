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
`solver.Solve`. The reduction and primal/dual checks are optional numerical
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

## Evaluate and reload

From `examples/`, after provisioning the solver:

```bash
uv run --frozen --extra cuopt python src/cuopt-stochastic-lp/evaluate.py \
  --config configs/policies/cuopt_stochastic_lp.yaml \
  --solver-python src/cuopt-stochastic-lp/solver-runtime/.venv/bin/python \
  --protocol configs/evaluation/smoke.yaml --output runs/stochastic-lp-smoke
uv run --frozen --extra cuopt python src/cuopt-stochastic-lp/evaluate.py \
  --bundle runs/stochastic-lp-smoke/policy.json \
  --solver-python src/cuopt-stochastic-lp/solver-runtime/.venv/bin/python \
  --protocol configs/evaluation/smoke.yaml --output runs/stochastic-lp-reload
```

`--num-envs` defaults to two; the protocol must contain complete groups of that
size. Use one environment and a temporary config with two planning scenarios
and a two-day planning horizon for a smaller full-SKU execution check. The
packaged recipe remains eight scenarios and a 28-day planning horizon.
`--deadline-utc` optionally limits a run using an ISO 8601 timestamp with a
timezone. Each evaluation reloads its exported bundle and saves native
summaries, trajectories, `completion.json`, and `solver-diagnostics.json`.
These runs do not produce the shared comparison helper's `handoff.json`.

The supplied strict numerical recipe is not yet qualified on this scenario.
A bounded GB300 check (one environment, two days, two planning scenarios)
reached cuOpt `Optimal` but was rejected by the independent original-unit
dual/objective-gap audit. Presolve and crossover did not resolve that check.
The policy retains the rejection; no tolerance or acceptance rule has been
relaxed. Treat solver qualification as remaining research work before using
this workflow for policy comparisons.

## Optional diagnostics

Run each command below from `examples/` after
`uv run --frozen --extra cuopt python src/cuopt-stochastic-lp/` (join the script
name to that path). They use current native inputs or self-contained CPU
fixtures; a cuOpt GPU runtime is unnecessary.

| Purpose | Script and arguments |
| --- | --- |
| LP arithmetic, planning RNG, and one/two-environment batching | `check.py --output runs/stochastic-checks.json` |
| Native distribution and arrival timing | `audit_native.py --output runs/stochastic-native.json` |
| Information structures and shared capacities | `check_structure.py --output runs/stochastic-structure.json` |
| Exact SKU partitions and coupling rejection | `check_blocking.py --output runs/stochastic-blocking.json` |
| Zero propagation and lifting | `check_reduction.py --output runs/stochastic-reduction.json` |
| Finite-bound elimination | `check_fixed_reduction.py --output runs/stochastic-fixed.json` |
| Lost-sales substitution | `check_loss_elimination.py --output runs/stochastic-loss.json` |
| Permutation, scaling, and implied rows | `check_mappings.py --output runs/stochastic-mappings.json` |
| Original-array primal/dual certificates | `check_primal_dual.py --output runs/stochastic-dual.json` |

The reduction helpers remain research diagnostics. They are not enabled in the
policy path. Campaign-only matrix benchmarking and historical root-comparison
commands have been removed.
