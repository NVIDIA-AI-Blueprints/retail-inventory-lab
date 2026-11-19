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
  and label bounded checks. Hand off a frozen bundle and report; the judge then
  dispatches official evaluation as managed code outside the developer job.
  Only the official receipt supplies final Arena metrics.
- Arena's shared final evaluation lives in `evaluation/`: `run.sh`,
  `evaluate_inventory_lab.py`, `evaluation_contract.py`, and `protocol.yaml`.
  Keep its settings as constants in `run.sh`: scenario
  `constrained_economic_sku_classes`, a 545-day horizon, CUDA, 32 environments,
  and policy seed 42. The protocol copies the
  1,000 reserved confirmation seeds with 180 warmup and 365 measurement days.
  Use `dispatch_experiment` with `subagent="evaluator"`, the experiment ID, and
  `inputs` containing `policy_bundle` and optional `catalog`; omit `prompt` and
  `thread_id`. Do not pass scenario, protocol, or runtime settings per experiment.
  Preserve existing historical results and use fresh output paths for new runs.

Use the existing `uv` environment: run Python with `uv run` and add shared
dependencies with `uv add`. Keep implementations in `src/`, configurations in
`configs/`, plans in `plans/`, and generated evidence in `runs/`. Never inspect or
disclose secret values.
