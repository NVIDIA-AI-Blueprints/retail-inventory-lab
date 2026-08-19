# Dynamic (s, S) Policy Example

`evaluate.py` accepts a scenario plus separate caller-owned policy, runtime, and
evaluation-protocol inputs. It calls the public scenario evaluation core and
writes an Inventory Lab manifest below the explicit output directory.

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --scenario baseline \
  --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir /tmp/inventory-lab-ss
```

The terminal command is independent of the assistant. It accepts neither a
legacy experiment YAML nor an assistant RunSpec and does not create assistant
claims or receipts. Custom decision-context providers are available through the
Inventory Lab Python API rather than arbitrary CLI driver loading.

The repository-local `dynamic_policy_inputs_driver.py` remains an assistant
managed-treatment driver. It is digest-bound in an immutable assistant RunSpec
and is executed only through the claimed-run worker:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python \
  src/skills/experiment-workflow/scripts/run_treatment.py \
  --experiment-id <experiment-id> \
  --run-id <claimed-run-id>
```
