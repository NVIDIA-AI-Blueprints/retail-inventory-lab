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
- Keep infrastructure-specific execution guidance in local skills. The existing
  `my-slurm-cluster-connection` skill may remain.
- Use Inventory Lab's public APIs and configuration readers. Treat its simulator
  and metrics as authoritative; do not modify the installed package for examples.
- Preserve verified policy behavior and reproducible results. Record commands,
  configurations, seeds, baseline comparisons, and policy reload evidence. Never
  fabricate metrics or present failed runs as successful results.

Use the existing `uv` environment: run Python with `uv run` and add shared
dependencies with `uv add`. Keep implementations in `src/`, configurations in
`configs/`, plans in `plans/`, and generated evidence in `runs/`. Never inspect or
disclose secret values.
