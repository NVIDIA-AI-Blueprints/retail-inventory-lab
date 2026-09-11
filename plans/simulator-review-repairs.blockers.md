# Simulator repair blockers

## 2026-09-11T01:14:26.799974+00:00 — Phase 0 - Restore trustworthy GPU validation

Classification: VALIDATION
Run: 2bacfb9d6611409584731ae0cf12e295
Worktree: /home/nvidia/wjcoupe/retail-inventory-lab-simulator-repairs-20260911
Branch: codex/implement-simulator-review-repairs-20260911
HEAD: 6d4835dbeac818bb3c9b58a3ca8e99f62df14ba4
Phase base: 6d4835dbeac818bb3c9b58a3ca8e99f62df14ba4
Stopped fingerprint before blocked bookkeeping: 5fa1e189b072af25784ce5853365db07458cfa7b3323bc92bf634a8922d40a0d

### Blocker and resume decision

The exact phase gates passed, but the package-wide lint required by inventory-lab/AGENTS.md failed on pre-existing I001 in inventory-lab/examples/mlp/evaluate.py:3. This file is byte-identical to phase base (SHA256 57761c2341addcc652370e457a9a908a86bee2d9ed8f6ba15f95622eb2a28837). The plan has no validation-failure exemption. No out-of-scope repair was attempted. Resume requires explicit direction to repair this one import block as a Phase 0 write-surface exception and rerun validation/review, or an explicit alternative scope decision. No phase checkpoint exists. Later phases remain pending.

### Full implementation report

BLOCKED — all seven exact Phase 0 validation gates passed, but the additional package lint required by scoped AGENTS.md failed in an unchanged file outside Phase 0 surfaces.

Stopped all edits and commands. No repair, staging, commits, or Git configuration changes were made by the implementation agent. HEAD remains 6d4835dbeac818bb3c9b58a3ca8e99f62df14ba4.

Changes completed:
- Replaced hardware-dependent device selection with a shared module-scoped CPU/CUDA fixture whose CUDA parameter carries gpu.
- Repaired GPU transition policy snapshots and explicit GPU cost parameters.
- Replaced unchanged-inventory parity with deterministic warehouse-1 to retailer-1 shipments, explicit demand/lead-time overrides, and independent expected inventory, pipeline, lost sales, five cost components, and reward.
- Isolated NaN/positive-infinity/negative-infinity CUDA decoding in fresh interpreter subprocesses, bounded to 90 seconds. Children synchronize setup separately, then decode/synchronize and require the expected rejection; parents verify zero exit, a sentinel, and the exact finite-input diagnostic. Healthy GPU smoke and async profiler tests remain in the parent.
- Guarded the optional TorchRL factory test.
- Added the subprocess-based dependency checker, fresh wheel environments, supported endpoint checks, version/import-path evidence, XML checks against missing tests/skips, and finite timeouts.
- Updated library CI to install [dev,torchrl], require imports, exclude the agent-owned worker integration, and run minimal/endpoint checks.
- Documented device markers and dependency checks.

The plan and run ledger were modified by the coordinator, not the implementation agent.

All validation ran in the assigned worktree with PLAN_RUN_DIR set to the run runtime directory, UV_PROJECT_ENVIRONMENT=$PLAN_RUN_DIR/venv, and CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d. GPU probe, combined tests, and both collection commands held flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock. Before GPU validation, nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv reported no competing compute processes.

The focused 271-test gate included both GPU transitions, GPU costs, all nonfinite action cases, healthy decoding/allocation afterward, and the async assertion profiler. CPU collection names containing cuda were only CPU configuration-validation inputs.

Minimal detailed child commands, exit codes, versions, and import path: simulator-release-minimal/minimal-xdowv9ix/commands.json and adjacent numbered logs under the runtime directory. Fresh Python 3.11.16/Torch 2.14.0+cpu imported the installed 0.2.0 wheel without TorchRL; core imports, vector reset/step, and exact missing-extra factory error passed.

Endpoint detailed evidence: simulator-release-torchrl/torchrl-bounds-wrtj_zyg/commands.json with numbered logs and endpoint JUnit XML under the runtime directory. Both fresh Python 3.11.16 environments passed the complete adapter module against installed-wheel imports. TorchRL 0.8.1, TensorDict 0.8.3, Torch 2.14.0+cpu: 12 passed, 1 warning, zero skips, 3.87s. TorchRL 0.12.0, TensorDict 0.12.4, Torch 2.14.0+cpu: 12 passed, zero skips, 4.12s. Both cover four baseline/TS1 by KPI cases, check_env_specs, and eight-step episode-boundary rollouts.

Additional closeout failure: required package Ruff command exits 1 with I001 at inventory-lab/examples/mlp/evaluate.py:3. This file was not modified and is outside Phase 0 expected write surfaces. Sole blocker identified.

Earlier editing diagnostics: first edit launcher used unavailable python and applied no edits; rerun with python3. A targeted ruff check --fix normalized three imports and exited 0 (phase0-ruff-fix.log).

No owning-contract exceptions were exercised. No production simulator changes or Phase 3 profiler weakening occurred. Full unrestricted tests and later-phase gates were not run. Implementation agent did not compute a final fingerprint/report file before the explicit stop-all-commands instruction; coordinator captures the stopped snapshot separately. No independent review or repair agent has run.

### Complete changed-file inventory

- `.github/workflows/pr-tests.yml`
- `inventory-lab/tests/README.md`
- `inventory-lab/tests/conftest.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/property/test_invariants.py`
- `inventory-lab/tests/unit/test_actions.py`
- `inventory-lab/tests/unit/test_buffers.py`
- `inventory-lab/tests/unit/test_costs.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_observations.py`
- `inventory-lab/tests/unit/test_transition.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `plans/simulator-review-repairs.md`
- `plans/simulator-review-repairs.run.json`
- `inventory-lab/scripts/check_release_dependencies.py`

### Full diff inspection

Coordinator inspected all tracked edits and the complete untracked dependency checker. Changes are device fixture/marking updates, GPU test-call and parity repairs, CUDA child isolation, optional dependency checking, CI/documentation, and coordinator metadata. No production code or other checkout changes. Full pre-blocked diff: /tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-blocked-full-diff.txt.

### Every validation command and result

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -c "import torch; assert torch.cuda.is_available(), 'CUDA required by this plan'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

Exit 0: PyTorch 2.13.0+cu130, CUDA 13.0, NVIDIA GB300.
Log: `/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-01-cuda.log`

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_actions.py tests/unit/test_transition.py tests/unit/test_costs.py tests/unit/test_env_factory.py tests/unit/test_torchrl_env.py -m "not slow and not multi_gpu"
```

Exit 0: 271 passed, zero skips in 9.60 seconds.
Log: `/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-02-focused.log`

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py --collect-only -m "not gpu and not slow and not multi_gpu and not live"
```

Exit 0: 969/1348 collected; 379 deselected; no CUDA fixture cases selected.
Log: `/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-03-cpu-collection.log`

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py --collect-only -m "gpu and not slow and not multi_gpu and not live"
```

Exit 0: 377/1348 collected; 971 deselected.
Log: `/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-04-gpu-collection.log`

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode minimal --output-dir $PLAN_RUN_DIR/simulator-release-minimal
```

Exit 0: Fresh Python 3.11.16, Torch 2.14.0+cpu, installed wheel 0.2.0; core/vector/missing-extra checks passed.
Log: `/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-05-minimal.log`

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir $PLAN_RUN_DIR/simulator-release-torchrl
```

Exit 0: TorchRL 0.8.1/TensorDict 0.8.3 and TorchRL 0.12.0/TensorDict 0.12.4, Torch 2.14.0+cpu, Python 3.11.16: 12 passed each, zero skips (one warning on 0.8.1).
Log: `/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-06-bounds.log`

```bash
git diff --check
```

Exit 0: Whitespace check passed.
Log: `/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-07-diff-check.log`

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
```

Exit 1: I001 unsorted/unformatted import block at inventory-lab/examples/mlp/evaluate.py:3; unchanged from phase base.
Log: `/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs/phase0-08-ruff.log`

### Remaining risks and recovery

Independent review has not started; coordinator has not rerun phase gates. Package type checks/full tests and later phase gates are not claimed passed. Passing gate evidence is implementation-agent evidence, not a completed checkpoint. The failure is an unchanged import block; no production repair has been performed. All implementation agents/commands are stopped. Plan, ledger, blocker, and partial phase work remain uncommitted. Reservation/worktree are retained for resume; coordinator claim is released after recording this evidence.

