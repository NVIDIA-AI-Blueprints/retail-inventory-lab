# Example Updates Plan

## Goal

Modernize and simplify the supported `inventory-lab/examples/` workflows after
the Torch upgrade without changing their behavior or hiding the training flow.
Keep `examples/ss/` as the heuristic `(s, S)` workflow and `examples/mlp/` as
the readable TorchRL-native PPO workflow.

## Scope

- Remove confirmed redundancy and awkward construction patterns.
- Adopt safe current PyTorch inference and serialization behavior.
- Split the 711-line PPO module and 519-line policy-bundle module along their
  existing responsibilities.
- Preserve commands, checkpoint compatibility, policy outputs, and simulator
  semantics.
- Do not replace the current TorchRL `Trainer` and `UpdateWeights` integration
  merely to use a newer-looking API.
- Treat TorchRL's internal weight-updater deprecation warnings as upstream
  noise unless a supported local migration becomes available.

## Implementation

### 1. Apply low-risk simplifications

- Remove the duplicate batch-size assignment in `examples/ss/policy.py`.
- Refactor `_mlp_layers()` so the shared actor-critic backbone does not create
  an output layer and immediately discard it with `[:-1]`.
- In `make_ppo_training_stack()`, use the collector's top-level `device`
  argument instead of repeating the same value for `storing_device`,
  `policy_device`, and `env_device`.
- Remove other arguments only when they duplicate a documented TorchRL default
  and explicitness does not help readers understand the workflow.
- Use `torch.inference_mode()` for policy-only inference where no autograd or
  version-counter behavior is required.

### 2. Harden checkpoint loading

- Test policy bundles and trainer checkpoints with `torch.load(...,
  weights_only=True)`.
- Switch the example bundle loader and `src/evaluation/runner.py` together if
  both supported checkpoint formats load successfully.
- Update tests that inspect project-generated checkpoints to use the same safe
  loading mode.
- If a checkpoint contains a value unsupported by weights-only loading,
  replace that value with tensors, primitives, and plain containers when it is
  project-owned. Do not add a broad unsafe-global allowlist.
- Add a focused rejection test for a non-mapping checkpoint payload.

### 3. Split the PPO workflow by responsibility

Keep `examples/mlp/ppo.py` as the discoverable PPO assembly surface and move
cohesive hooks into narrowly named modules:

- keep `make_ppo_training_stack()` and optimizer construction in `ppo.py`;
- move optimization-step and minibatch-sampling behavior together;
- move checkpoint saving into a checkpoint-focused module;
- move episode aggregation and trainer metrics into a metrics-focused module.

Update `train.py` to import from the owning modules directly. Avoid a large
compatibility re-export layer because these examples are not a stable library
API. Keep classes required by TorchRL hooks public; make module-local helpers
private.

### 4. Split policy-bundle responsibilities

Keep the public policy-bundle construction and save/load operations easy to
find, then separate:

- bundle schema validation and model/action configuration extraction;
- graph-contract serialization and reconstruction;
- observation-normalization state extraction;
- recursive CPU conversion used at the serialization boundary.

Move behavior into `src/` only if it has a real non-example caller. Otherwise,
keep it in `examples/mlp/policy/` so the example remains self-contained and
copyable. Replace avoidable `Any` annotations with precise mappings, objects,
or small type aliases while preserving the genuinely dynamic checkpoint
boundary.

### 5. Update tests and workflow documentation

- Keep behavior coverage for training-stack construction, KL stopping,
  non-finite handling, replay sampling, metrics, checkpointing, bundle
  round-trips, and policy inference.
- Update imports after splitting modules without weakening assertions.
- Add a CPU bundle round-trip that compares actions before and after saving.
- Verify the `(s, S)` policy produces unchanged actions for a fixed state.
- Update example documentation only where module names or checkpoint-loading
  expectations change; keep the user commands unchanged.

## Validation

Run from the repository root:

```bash
uv run --directory inventory-lab python -m ruff check examples tests src
uv run --directory inventory-lab python -m mypy src
uv run --directory inventory-lab --extra torchrl python -m pytest \
  tests/unit/test_torchrl_native_mlp_ppo.py \
  tests/unit/test_torchrl_native_mlp_model.py \
  tests/unit/test_torchrl_env.py -q
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py --help
uv run --directory inventory-lab python examples/ss/evaluate.py --help
git diff --check
```

Run the full `inventory-lab` test suite after the focused checks pass. Report
TorchRL-owned deprecation warnings separately from project failures.

## Risks

- Splitting an example too aggressively can make the end-to-end PPO flow harder
  to learn. Keep orchestration visible in `train.py` and stack construction
  visible in `ppo.py`.
- Changing checkpoint loading can break existing artifacts if they contain
  arbitrary Python objects. Verify both trainer checkpoints and exported policy
  bundles before enabling weights-only loading.
- Collector device arguments may become necessary when devices intentionally
  diverge later. Restore explicit per-component devices only with a supported
  configuration and test case.
- Do not fold simulator, feasibility, cost, reward, or KPI behavior into the
  examples during cleanup.

## Completion Checklist

- [ ] Confirmed duplicate and build-then-slice code is removed.
- [ ] Collector device configuration is concise and behaviorally equivalent.
- [ ] Evaluation-only policy calls use inference mode.
- [ ] Project-generated checkpoints load safely with `weights_only=True`.
- [ ] `ppo.py` and `policy/bundle.py` have cohesive, readable responsibilities.
- [ ] Training and evaluation commands are unchanged.
- [ ] Fixed-input policy behavior and checkpoint round-trips are covered.
- [ ] Focused tests, full tests, Ruff, Mypy, CLI smoke tests, and diff checks pass.
- [ ] Net production, test, and documentation line changes are reported.
