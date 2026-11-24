# Inventory Lab Examples

This directory contains the official Inventory Lab example experiments in the
main repository. Write for users learning to implement, train, evaluate, and
compare inventory policies. Run example commands from `examples/`.

- Keep examples clear, minimal, and portable. Names, code, configurations, and
  documentation should describe the experiment rather than the infrastructure
  used to run it.
- Avoid site-specific paths, hostnames, scheduler requirements, and cluster
  assumptions. GPU acceleration and distributed training are welcome when useful;
  expose them through ordinary configuration and runnable Python entry points.
- Keep infrastructure-specific execution guidance in local skills.
- Use Inventory Lab's public APIs and configuration readers. Treat its simulator
  and metrics as authoritative; do not modify the installed package for examples.
- Preserve verified policy behavior and reproducible results. Record commands,
  configurations, seeds, baseline comparisons, and policy reload evidence. Never
  fabricate metrics or present failed runs as successful results.
- Each developer must run native development evaluation before handoff: smoke
  checks and a matched parent or heuristic-baseline comparison at an appropriate
  budget. Use development seeds separate from the reserved official protocol
  and label bounded checks. Hand off a frozen bundle and report; Arena then
  runs official evaluation as managed code outside the developer job, and the
  judge reviews a valid result. Only the official receipt supplies final Arena
  metrics, which become official when the experiment is finished.
- Arena's shared final evaluation lives in `evaluation/`: `run.sh`,
  `evaluate_inventory_lab.py`, `evaluation_contract.py`, and `protocol.yaml`.
  Keep its settings as constants in `run.sh`: scenario
  `constrained_economic_sku_classes`, a 545-day horizon, CUDA, 32 environments,
  and policy seed 42. The protocol copies the
  1,000 reserved confirmation seeds with 180 warmup and 365 measurement days.
  Publish each final candidate at `<experiment.run_dir_path>/policy-bundle`,
  normally `runs/<slug>/policy-bundle`, with `policy.py` defining
  `load_policy(bundle_dir)` and all inference assets. The loaded policy implements
  `reset(context)` and `act(observation)`; `bundle.json` is optional and legacy
  manifests remain supported. Use real directories from the project root to
  the handoff and regular files inside it; symlinks are rejected even when
  their targets are inside this project. Export or copy all final assets into
  this folder and use the project's Git LFS rules for tracked binary files.
  Arena dispatches evaluation when development completes; a manual
  `dispatch_experiment(experiment_id=..., subagent="evaluator")` likewise
  chooses no paths and passes no `thread_id` or per-experiment settings.
  An optional `message` adds to the shared conversation received by workers
  and the judge; evaluation ignores its prose.
  Each attempt keeps `evaluation.json`, `native/`, and `settings.json`
  in `policy-bundle/eval/<request-id>/`. Receipt `metadata.settings` records
  effective values and the protocol hash; input hashes identify the policy and
  evaluation files. Prior attempts and caches are excluded from
  candidate hashing. Preserve historical results and previous attempts;
  receipts from older linked handoffs remain accessible at their persisted
  canonical paths.

Use the existing `uv` environment: run Python with `uv run` and add shared
dependencies with `uv add`. Keep implementations in `src/`, configurations in
`configs/`, plans in `plans/`, and generated evidence in `runs/`. Never inspect or
disclose secret values.
