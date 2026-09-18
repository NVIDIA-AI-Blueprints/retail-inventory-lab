# Inventory Lab Examples

These standalone examples call the same scenario-based Inventory Lab Python
cores used by managed execution. They do not import or run the assistant and do
not accept an assistant RunSpec or legacy experiment YAML.

The caller supplies scenario, policy, runtime, protocol, tracking, checkpoint,
and output inputs separately. Scenario truth is unchanged when runtime scale or
launcher inputs change. Standalone runs write the Inventory Lab manifest and
ordinary outputs below `--output-dir`; assistant receipts and run claims remain
assistant-only concerns.

## Evaluate Dynamic (s, S)

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --scenario baseline \
  --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir /tmp/inventory-lab-ss
```

## Train And Evaluate An MLP

```bash
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py \
  --scenario baseline \
  --policy-config examples/configs/policies/mlp_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --training-protocol examples/configs/training/cpu_smoke.yaml \
  --post-training-evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --tracking-config examples/configs/tracking/cpu_smoke.yaml \
  --output-dir /tmp/inventory-lab-mlp

uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py \
  --scenario baseline \
  --checkpoint /tmp/inventory-lab-mlp/torchrl_native_mlp_policy_bundle.pt \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir /tmp/inventory-lab-mlp-evaluation
```

The serialized bundle is the sole authority for neural architecture,
observation construction and normalization, and action decoding during MLP
evaluation. Both standalone and post-training evaluations save
`manifest.extra.policy_evaluation`: the schema-4 bundle's content SHA-256,
versioned encoding, exploration Boolean, base seed and rank seed stride.
Stochastic evaluation is the default; `--deterministic` uses the actor mean.
Both modes retain the same bundle digest. Stochastic actions retain the existing
`base_seed + rank * 10000` seed rule; deterministic mode records these inputs but
does not use them. Equal loaded content has the same identity across paths,
mapping order and tensor devices. The digest covers every bundle field,
including actor weights, normalization and clipping state, action settings,
observation construction, feature layout and graph contract. See the
[exact encoding](../../docs/config_schema.md#mlp-evaluation-provenance).

Policy provenance is additive caller metadata, separate from scenario execution
identity. Older manifests still load but lack this provenance; their evaluated
bundle or exploration mode cannot be recovered from scenario identity alone.

## Copyable Inputs

Files under `examples/configs/` parse through strict public Inventory Lab
models. The included `cpu_smoke.yaml` files are intentionally tiny validation
inputs, not reference scientific protocols or package defaults. Copy and edit
them for standalone work; managed experiments keep their corresponding values
inside an immutable assistant-owned RunSpec.

A custom decision-context provider remains available through the Python API.
The terminal CLIs intentionally do not load arbitrary drivers or reproduce the
assistant treatment contract.

## Simulator Boundary

Examples adapt observations, policies, training, and reporting. Simulator
state, demand, lead time, transition order, feasibility, costs, rewards, and
KPIs remain owned by Inventory Lab's simulator modules.

## Shared retail network benchmark

Use `--scenario retail_18n_100sku_v1` for 18 locations, 100 SKUs and
primary/alternate sourcing across suppliers, DCs, warehouses and stores.
Actual demand is negative binomial; actual lead time is categorical and shared
by SKUs on each lane/day. Default forecasts equal their actual mean and standard
deviation. The [packaged assumptions](../src/scenarios/retail_18n_100sku_v1/README.md) describe all parameters,
initial inventory and per-SKU shipment cost semantics.

Run from the repository root with the suggested year-long measurement protocol:

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --scenario retail_18n_100sku_v1 \
  --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 425 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/retail_18n_100sku.yaml \
  --output-dir artifacts/retail_ss
```

The protocol uses fixed episode seeds, 60 warm-up days and 365 measured days.
For a bounded smoke run use `--horizon 2` and the existing
`examples/configs/evaluation/cpu_smoke.yaml`. Keep runtime and batching fixed
across policy comparisons. The built-in dynamic `(s, S)` benchmark uses only
primary routes and its existing safety-stock approximation; alternate routes
require a policy that requests them. RL improvement is an experiment outcome,
not a property guaranteed by this uncapacitated synthetic network.

## Three-tier retail network with 2,000 SKUs

Use `--scenario retail_10n_2000sku_v1` for 4 suppliers, 2 DCs and 4 stores,
16 lanes and 24,000 eligible ordering actions. It retains negative-binomial
demand and categorical lead times with forecasts equal to their moments.
See the [bundle assumptions and evaluation command](../src/scenarios/retail_10n_2000sku_v1/README.md); the separate
protocol is `examples/configs/evaluation/retail_10n_2000sku.yaml`.
