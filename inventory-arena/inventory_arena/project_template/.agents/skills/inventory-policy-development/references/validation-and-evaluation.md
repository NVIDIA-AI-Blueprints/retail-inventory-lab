# Validation and Evaluation

## Validation Ladder

For a new policy or numerical training change, advance only when the previous
tier passes. For a behavior-preserving refactor, use the affected focused checks
and local smoke, compare relevant saved artifacts, and state the limits of that
evidence; full retraining is not required for a formatting or readability pass.

Before each run, state the training horizon in simulated days and the evaluation
warmup/measurement windows. See [configuration.md](configuration.md) for input
ownership, units, and loading patterns.

The policy validation tiers are:

1. Focused unit tests for shapes, masks, bounds, serialization, and deterministic
   behavior.
2. Tiny CPU smoke covering environment creation, rollout, one optimization
   update, checkpointing, bundle export/reload, and evaluation.
3. Production-shape launch smoke covering realistic topology and tensor shapes
   on the intended device.
4. A completed serious training run followed by matched evaluation.

CPU smoke proves wiring. A GPU or Slurm launch smoke proves launch readiness.
Neither proves the policy can learn or outperform a baseline.

Watch for NaN or infinite values, invalid actions, silent broadcasting, wrong
device placement, nondeterministic reloads, missing gradients, exploding losses,
and throughput or memory regressions.

## Fair Comparison

For Arena work, an explicit EVALUATE stage follows development. Export a frozen
policy bundle, write an adapter config, record its named evaluation inputs, and
let Arena dispatch evaluation using `config_path` and `inputs`.
Arena invokes the configured project runner as a managed process with a
persisted JSON request and output directory. The default
`scripts/run-evaluation.sh` delegates to `scripts/evaluate_inventory_lab.py`,
which owns the Lab config schema and constructs the native CLI command.
No evaluator agent is involved. The adapter keeps native results under
`native/` and writes Arena's generic receipt with independently computed hashes;
policy or protocol changes, further training, and report edits belong to
development. A customized runner may stage inputs, use SSH or Slurm, and collect
the complete output before returning success. Developer execution settings are
not inherited. Use the persisted receipt at the experiment's `evaluation.result_path`
as final evidence, including its metrics and input hashes.

Compare the candidate with its direct parent and an appropriate heuristic such
as `(s, S)`. Preserve the parent's evaluation context unless the experiment is
explicitly testing that context.

Hold constant:

- scenario and topology;
- horizon, warmup, demand samples, and episode count;
- seed policy or paired random streams;
- cost, constraint, and KPI definitions;
- evaluation code and bundle-loading path.

Report simulator-owned KPIs rather than training reward alone. At minimum,
include total cost, fill rate, and service level when available. Include
dispersion and tail-risk summaries such as standard deviation, VaR, or CVaR when
the evaluation configuration produces them.

Distinguish measured facts from interpretation. A candidate is ready for tuning
only after a serious run completes, its bundle reloads, and matched evaluation
shows a credible signal or yields a specific learning result worth refining.
