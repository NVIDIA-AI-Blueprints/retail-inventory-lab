# Deterministic cuOpt LP

## Abstract

This maintained workflow demonstrates policy execution on the packaged constrained retail scenario. Bounded checks establish API, artifact, and execution compatibility; this workflow does not claim a measured policy-quality improvement.

## Method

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
```

Policy configurations in `configs/policies/` are research starting points.
Use the [(s,S) workflow](../s-s/README.md) to start without a solver.

The policy solves the complete LP for each environment, retaining shared supplier
and dispatch-pool constraints across SKUs. This also applies to custom scenarios.
Diagnostics describe one solve per environment, with its native action indices;
warm starts are keyed by environment.

### Evaluate and reload

From `examples/`, after provisioning the solver:

```bash
uv run --frozen --extra cuopt python src/cuopt-lp/evaluate.py \
  --policy configs/policies/cuopt_lp.yaml \
  --solver-python src/cuopt-lp/solver-runtime/.venv/bin/python \
  --evaluation configs/evaluation/smoke.yaml --output runs/cuopt-lp-smoke
uv run --frozen --extra cuopt python src/cuopt-lp/evaluate.py \
  --bundle runs/cuopt-lp-smoke-policy.json \
  --solver-python src/cuopt-lp/solver-runtime/.venv/bin/python \
  --evaluation configs/evaluation/smoke.yaml --output runs/cuopt-lp-reload
```

`cuopt_lp_barrier.yaml` is an alternative numerical configuration. `--num-envs`
defaults to two and can be set to one for a bounded smoke run. These full-SKU
solver evaluations can be expensive even with a short simulation protocol.

### Optional diagnostics

All commands below run after `uv run --frozen --extra cuopt python`.
`RUN` and `REF` are current evaluation output directories, `STATES` is the
`decision-states.pt` written by this policy, and `SOLVER` is the solver Python.
Use fresh output paths; retain the matching scenario, protocol and batch size.
`subgroups.py` requires at least 125 measured days, and `uncertainty.py` requires
at least eight episodes; use a longer protocol such as `development.yaml` for
these diagnostics. Other tools can use the documented smoke artifacts where
their required inputs are present.

| Purpose | Invocation under `src/cuopt-lp/` |
| --- | --- |
| Native cost/service summary | `analyze.py RUN --reference REF --output runs/lp-analysis.json` |
| Paired uncertainty | `uncertainty.py RUN --reference REF --output runs/lp-uncertainty.json` |
| Demand cohorts and routes | `subgroups.py RUN --reference REF --scenario constrained_economic_sku_classes --output runs/lp-subgroups.json` |
| Requested quantity summaries | `order_sizes.py RUN --reference REF --scenario constrained_economic_sku_classes --output runs/lp-orders.json` |
| Replay whole two-environment rollout groups | `replay.py --reference REF --shards RUN --evaluation configs/evaluation/smoke.yaml --output runs/lp-replay` |
| GPU numerical oracle checks | `check_gpu.py --solver-python SOLVER --output runs/lp-gpu-check.json` |
| Bundle reload on saved states | `check_reload.py --bundle BUNDLE --states STATES --solver-python SOLVER --output runs/lp-reload-check` |
| Solver settings on identical states | `benchmark.py --states STATES --policy configs/policies/cuopt_lp.yaml --solver-python SOLVER --output runs/lp-benchmark` |
| Planning horizon sensitivity | `sensitivity.py --states STATES --policy configs/policies/cuopt_lp.yaml --solver-python SOLVER --output runs/lp-sensitivity` |
| Sparse construction and solver timing | `profile_model.py --scenario constrained_economic_sku_classes --policy configs/policies/cuopt_lp.yaml --solver-python SOLVER --output runs/lp-profile` |
| Inspect a retained failed LP | `probe_lp.py PROBLEM.npz --solver-python SOLVER --output runs/lp-probe` |
| Test settings/recovery on a failed LP | `probe_solver.py PROBLEM.npz --policy configs/policies/cuopt_lp.yaml --solver-python SOLVER --output runs/lp-solver-probe` |

The policy saves a failed problem only when a solve fails; probing does not
require an archived campaign. CPU `check.py` remains
the inexpensive correctness entry point. `benchmark.py` validates all candidates
before starting solves and compares cold solves with warm starts and recovery
disabled, so each timing belongs to the requested solver method.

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
