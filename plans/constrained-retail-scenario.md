# Constrained retail scenario

Implemented as a generated workspace bundle rather than a duplicated packaged
scenario. The [recipe](../scenarios/economic_variants.yaml) copies the existing
unconstrained retail bundle, applies two native capacity CSVs, then produces the
four economic variants. Generated inputs belong in ignored output directories.

See the [scenario assumptions](../scenarios/constrained_capacity/README.md),
[preparation and evaluation instructions](../scenarios/README.md), and
[benchmark protocol](../docs/lab/constrained-retail-benchmark.md).

The simulator and graph compiler are unchanged. Tests generate temporary bundles
and verify preserved physical inputs, capacities, cost accounting, and replay.
