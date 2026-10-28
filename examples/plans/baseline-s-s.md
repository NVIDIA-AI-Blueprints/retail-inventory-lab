# Baseline (s,S) policy

> Active Arena assignment (2026-10-16): [ordered 10-node/2,000-SKU rerun](retail2000-example-rerun.md).
> Its scenario, stage dependencies, minimal-change scope, and eight-GPU total
> concurrency limit override historical baseline reproduction settings below.

## Purpose and acceptance

Create the smallest clear example of evaluating Inventory Lab's native untuned (s,S) policy. It establishes the reference for both learned examples; it is not a tuning experiment. Successful execution requires complete native evidence on all final episodes, valid actions and finite KPIs, with deterministic repeat/reload checks and the same comparator stream metadata consumed by later examples.

## Implementation and execution

1. Inspect the installed public scenario, policy, evaluation and output APIs. Establish a minimal reusable evaluation entry point and package layout that later examples can share, without implementing their trainers yet.
2. Implement `src/s-s/evaluate.py` using `configs/policies/baseline_ss.yaml`, public configuration readers and the native (s,S) policy. Expose scenario/catalog, evaluation config, output directory, device and evaluation environment count explicitly. Reject accidental output overwrite. Keep requested actions separate from feasible accepted shipments.
3. Provide a tiny CPU smoke invocation, execute it, and verify native results and output schema. Preserve scenario/config hashes and package provenance. Verify that the reference is uncalibrated; no order-level optimization or parameter search.
4. Execute the 32-episode development reference and 1,000-episode final reference. Preserve trajectories/exogenous draws required for genuine paired comparisons. Repeat a small subset to check determinism; do not expect byte-identical metadata timestamps.
5. Write `src/s-s/README.md` and run evidence. Publish the exact canonical output path and a compact handoff manifest so imitation/PPO can locate the reference without guessing a 'latest' directory.

Suggested public invocation (the implemented CLI and final README must agree):

```bash
uv run --frozen python src/s-s/evaluate.py --scenario baseline --evaluation configs/evaluation/baseline_confirmation.yaml --output runs/baseline-s-s/reference --device cpu --num-envs 2
```

Do not allocate GPUs merely to evaluate this CPU reference. Establish source/package/dependency organization carefully so later workers can extend it without changing baseline semantics. Report any mismatch in native dependency revisions before accepting a comparator.

## Shared example contract

These are public-facing Inventory Lab examples, suitable for a standalone repository or upstream `examples/`. The user authorized implementation, execution, monitoring, corrections, and final cleanup on 2026-10-15. No Git operations are authorized.

Keep each example's entry points and full report in `src/<slug>/`; artifacts belong in `runs/<slug>/<attempt>/`. A small importable `src/common/` package may contain genuinely shared policy, configuration, and evaluation code. Do not duplicate the policy between imitation and PPO, import from another run/staging checkout, or hide a required implementation outside this repository. Use normal package imports and explicit checkpoint paths, not `sys.path` tricks. Keep modules focused, names descriptive, interfaces typed where useful, and errors actionable. Avoid frameworks, aliases, compatibility branches, or wrapper files without a concrete need.

Use public Inventory Lab APIs and its configuration readers for supported schemas. A small validated configuration type is appropriate for the gated policy/imitation settings absent from native schemas; explain that boundary. Inventory Lab alone owns physical transitions, feasibility, demand, lead times, rewards and KPI definitions. Never modify the installed package or substitute a hand-written simulator. Use the existing uv environment and lock dependencies. Record the exact resolved Inventory Lab revision and training runtime; do not silently upgrade dependencies between experiments.

Code, configs, plans and user-facing README commands must contain no site-specific paths, hostnames, scheduler requirements, orchestration dependencies or imports from archived source. Device and distributed rank selection must work through standard arguments/environment. Support CPU/single-process smoke execution and configurable multi-GPU training. Actual operational scripts, scheduler IDs and infrastructure paths belong only in ignored run evidence or local skills. Do not bake resource allocation into the policy API.

### Decision problem and fixed evaluation

State: native observable on-hand inventory, aggregate inbound inventory, forecasts, costs and graph/action eligibility. Decision: nonnegative requested shipments for each eligible edge/SKU. Exogenous information: realized demand and lead times. Transition and feasible shipment acceptance: native Inventory Lab. Objective: native operating cost, with fill and service as acceptance constraints. The existing `baseline` scenario has five nodes, seven routes, 10 SKUs and 37 eligible actions. Preserve its graph, initial state, cost/demand/lead-time definitions and native untuned (s,S) settings.

All comparisons use 425 native periods: 60 warmup followed by 365 measured periods, without a reset between them. Native evaluation runs on CPU with two environments and world size one, preserving the known reference stream grouping. Development: 32 episode labels 40001–40032. Final confirmation: 1,000 labels 80001–81000, newly reserved for this reproduction. Teacher train/validation labels are separate. Keep runtime, horizon and stream identity identical across policies; verify actual demand and lead-time tensors match, not just the seed lists. Never use final episodes to select models or adjust hyperparameters. These protocols are `configs/evaluation/baseline_validation.yaml` and `baseline_confirmation.yaml`; a two-episode smoke protocol is separate.

Retain native per-episode results, exact counters, subgroup/time-window results, configuration/source hashes, dependency versions, seeds, commands and exit statuses. Report native cost mean and standard deviation, mean fill/service percentages, and upper-tail CVaR95 as the mean of the worst 5% of episode costs. Define any standard-deviation convention explicitly. Paired confidence intervals use episodes as sampling units. Validate all demanded retailer/SKU pairs, including the final 125 periods. Smoke tests establish execution, not policy quality.

The historically verified recipe achieved approximately 1.5866 million cost for untuned (s,S), 1.4461 million for PPO seed 42, and 1.4308 million for seed 43 on a different 1,000-episode set. These are contextual reference values, never substitute measurements. This task reproduces the method on the new fixed protocol. Do not claim convergence, optimality, generalization to untested scenarios, or superiority to optimized (s,S).

### Deliverables and publication review

Every report must explain the method, commands, effective settings, observed metrics, comparison, limitations and failures with relative links to evidence. Export a small machine-readable `metrics.json` with exactly the Arena keys `mean_total_cost`, `mean_fill_rate_percentage`, `mean_service_level_percentage`, `total_cost_std`, `cvar_95_total_cost`, populated from the canonical final evaluation. Seed 42 is the predeclared canonical learned-policy run; report seed 43 as replication, not a final-set-selected winner.

Before completion: run meaningful tests of policy mapping/likelihood/collector behavior as applicable; verify fresh-process policy reload; run documented commands from a relocated clean source copy without archive access; inspect code and documentation for stale paths, duplicate code, unused flags/imports, broken relative links, generated binary files in source, and unneeded dependencies. Keep source compact and teaching-oriented. Retain failed-run evidence under runs. Do not delete evidence, alter backups, or remove working skills during cleanup. A final README index must show the three-step progression and explicit artifact handoff.
