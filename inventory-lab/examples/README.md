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
