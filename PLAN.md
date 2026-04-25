# Phased Development Plan

GPU-native tensorized simulator for multi-echelon inventory control.
Scoped to the baseline-structure scenario (1 supplier, 2 warehouses, 2 retailers, 7 edges, 10 SKUs), (s,S) baseline, centralized MLP, single-GPU.
Primary audience: Claude, as a working document to guide implementation sessions.

**Build order follows `CLAUDE.md`:** config schema, graph-to-tensor compilation, batched simulator state, transition kernel, demand and lead-time modules, cost and KPI accounting, baseline policies, vectorized environment interface, RL training integration, experiment orchestration.

## Current Phase

**Milestone 7: Single-Node Multi-GPU — DDP (backwards compatible).** Active.

Update this marker as each phase is merged into `main`. When a phase is complete and merged, prefix its heading with `[DONE]`. This file is the single source of truth for which phase is active.

## Multi-GPU Roadmap (M6–M9)

Goal: scale to a network too large for a single H100 at production `num_envs`, then to single-node multi-GPU (DDP), then to multi-node DDP, then to DDP-per-trial sweeps. Every phase below preserves the single-GPU code path bit-for-bit — `WORLD_SIZE` unset (or `=1`) must run identically to today's `inventory-lab train`.

Phasing rationale:
- M6 lands the new target network as config-only changes so single-GPU smoke (low `num_envs`) validates correctness before any distributed complexity. Per `CLAUDE.md`: "Single-GPU first; do not introduce distributed complexity before validating single-GPU performance."
- M7 introduces DDP on the existing baseline + ts1 networks first, then scales M6 to production `num_envs` on 8 GPUs. Validating DDP on already-known-good networks isolates DDP bugs from network bugs.
- M8 reuses the same DDP code path across nodes; the diff is launcher, rendezvous, and shared-FS, not `PPOTrainer`. This is why M7 must build the abstractions to be node-count agnostic from the start.
- M9 layers DDP-per-trial on the Ray Tune trainable. Pure follow-up; not blocking.

# Execution Rules

## General workflow
- Complete exactly one phase at a time.
- Do not begin the next phase until the current phase is merged into `main` with passing tests.
- Only change files required for the current phase.
- If a prerequisite is missing, stop and explain it before proceeding.

## Branching
- Branch name format: `phase-<N>-<short-name>` (from latest `main`)

## Commits
- Commit message format: `phase-<N>: <what changed>`

## Pull requests
- PR title format: `Phase <N>: <phase title>`
- PR body: summary, files changed, test plan, risks/follow-ups.

## Merge process
- Rebase onto latest `main`, prefer squash merge.
- After merge: switch to `main`, pull, delete branch, update Current Phase marker, prefix heading with `[DONE]`, create next branch.

---

## Milestone 1: Simulator Core [DONE]

## Milestone 2: Baseline Evaluation [DONE]

## Milestone 3: RL Integration [DONE]

## Milestone 4: Experiment Orchestration [DONE]

## Milestone 5: Scaled Network — test_structure_1 [DONE]

---

## [DONE] Milestone 6: Scaled Network — test_structure_2 (single-GPU smoke)

### Goal

Create `test_structure_2`: a 5-tier network deliberately sized so that production `num_envs` exceeds single-H100 memory (forcing the M7 multi-GPU work) while still being smoke-runnable on one GPU at low `num_envs`. Config-only changes; no source code changes.

Target dimensions (refine during this phase based on memory budget calculation):

| Symbol | Target | Rationale |
|--------|--------|-----------|
| N | 60–80 | 1 supplier + 3 plants + 6 warehouses + 12 DCs + 40–60 retailers |
| E | ~150 | Sparse regional connectivity + cross-region secondary edges |
| K | 400 | 10x ts1; group into core / regional / specialty SKUs |
| \|F\| | 5000–8000 | Scales with K via core / regional / specialty grouping; preserves ~10–17 SKUs/edge avg density at E≈150 (core ≈40 SKUs on most edges, regional ≈150 on regional subsets, specialty ≈200 on few edges) |
| N_ret | 40–60 | Set by physical topology, independent of K |
| L_max | 7 | Longer cross-region lead times |
| `num_envs` (production) | 20k–40k | Sized to OOM on 1 H100 by ~3–5x; scales inversely with K vs prior K=120 estimate (pipeline `B·E·K·L_max·4B` ≈ 31–63 GiB before PPO activations); fits comfortably on 8 H100s |
| `num_envs` (smoke) | 32–128 | Single-GPU validation; tightened from 64–256 because K=400 raises per-env footprint ~3.3x — keeps smoke pipeline under ~250 MiB and total under ~2 GiB |

The exact dimensions are pinned only after a memory-budget calculation in step 6A. The point is to force multi-GPU at production scale, not to hit a specific number.

### Implementation Steps

**6A. Size the memory budget.**
- Compute expected pipeline tensor footprint `B * E * K * L_max * 4 bytes` and PPO update activation footprint at the proposed dimensions.
- Use the `ts1` OOM history in [configs/training/ppo_small_ts1.yaml](configs/training/ppo_small_ts1.yaml) (notes: 65536 / 57344 / 45056 envs OOM at 93 GiB) as the calibration anchor.
- Pick `(N, E, K, L_max, num_envs)` so that production num_envs OOMs on 1 H100 by 3–5x but smoke num_envs (≤256) fits in <2 GiB. Document the calculation in the network's `README.md`.

**6B. Compiled CSVs.** Following [configs/networks/COMPILED_GRAPH_SPEC.md](configs/networks/COMPILED_GRAPH_SPEC.md):
- `configs/networks/test_structure_2/compiled_graphs.csv`, `compiled_nodes.csv`, `compiled_edges.csv`, `compiled_edge_skus.csv`, `compiled_capacity_constraints.csv`, `compiled_capacity_constraint_members.csv`.
- May need a `NODE_TYPE_PLANT = 4` if introducing a tier between supplier and warehouse; otherwise reuse existing types. Treat plants like DCs (no demand, hold inventory).

**6C. Config YAMLs.**
- `configs/demand/normal_iid_ts2.yaml` — per-retailer per-SKU demand for N_ret retailers.
- `configs/costs/ts2_costs.yaml` — tiered holding costs (supplier=0, plant=0.25, warehouse=0.50, DC=0.75, retailer=1.00), lost-sales penalties, fixed ordering costs.
- `configs/lead_times/fixed_ts2.yaml` — edge-group defaults plus per-edge overrides for cross-region edges (up to L_max=7).
- `configs/policies/ss_policy_ts2.yaml` — per-node per-SKU (s,S) parameters. Per [future-work.md](future-work.md), retailer-level params from demand directly; warehouse/DC/plant params can use the simplified aggregate estimate (M6 defers proper downstream-aggregation tuning).
- `configs/simulator/gpu_batched_ts2.yaml` — `num_envs: <smoke value>` for M6 acceptance; production value documented in comment for M7.

**6D. Experiment configs.**
- `configs/experiments/ts2_smoke_experiment.yaml` — composes the above for smoke validation.
- `configs/experiments/ts2_experiment.yaml` — production (used in M7 acceptance).
- `configs/training/ppo_small_ts2.yaml` — derived from `ppo_small_ts1.yaml`. Memory tuning notes deferred to M7.

**6E. Tests.**
- `tests/test_ts2_structure.py`:
  - Graph compilation and dimension assertions.
  - New node type behaves correctly if introduced (excluded from `retailer_mask` and `supplier_mask`).
  - Short batched (s,S) baseline rollout on smoke num_envs.
  - Short PPO smoke (≤10 updates) on smoke num_envs.
- Add `TS2_NETWORK_DIR`, `ts2_network_dir`, `ts2_scenario_dims` fixtures to `tests/conftest.py`.

### Acceptance Criteria

- `compile_graph("configs/networks/test_structure_2")` succeeds with the planned (N, E, K, |F|, N_ret).
- (s,S) baseline batched rollout completes on single GPU at smoke `num_envs`.
- 10-update PPO smoke completes on single GPU at smoke `num_envs`.
- Documented expected OOM point on 1 H100 at production `num_envs` (calculation in network README).
- All existing `baseline_structure` and `test_structure_1` tests still pass (no regression).
- `python -m pytest tests/test_ts2_structure.py` passes (added to scaled-network gate per CLAUDE.md).

---

## Milestone 7: Single-Node Multi-GPU — DDP (backwards compatible)

### Goal

Train PPO across G GPUs on one node via `torch.distributed` DDP. Single-GPU code path (`WORLD_SIZE` unset, `python -m inventory_lab.cli train`) remains bit-identical to today. Validate on `baseline_structure` and `test_structure_1` first (regression-grade certainty), then scale `test_structure_2` to production `num_envs` on 8 H100.

### Key Decisions

- **Distributed strategy:** `torch.nn.parallel.DistributedDataParallel` over NCCL. Pure data-parallel; `num_envs` shards across ranks. The MLP is too small to need FSDP / tensor / pipeline parallelism.
- **Launcher:** `torchrun --standalone --nproc_per_node=G`. The single-process entrypoint (`inventory-lab train`) is preserved unchanged for `G=1`.
- **Rank/world abstraction:** new `inventory_lab.distributed` module owns init, rank/world queries, allreduce helpers, and `is_main_process()`. Every other module reads from this — no `os.environ['RANK']` reads scattered through the codebase.
- **Backwards compatibility contract:** when `WORLD_SIZE` is unset OR `==1`, `init_distributed()` returns `(rank=0, world_size=1, local_rank=0)` without calling `init_process_group`. All allreduce / broadcast helpers no-op at world_size=1. DDP wrap is skipped (raw policy used). Result: existing single-GPU runs are byte-identical.
- **Determinism:** per-rank seed = `seed + rank * SEED_STRIDE`. Single-GPU determinism unchanged because rank=0 → offset=0.
- **`torch.compile` + DDP order:** wrap with DDP first, then `torch.compile` (per PyTorch docs). Update [src/inventory_lab/training/ppo.py](src/inventory_lab/training/ppo.py:316) accordingly.
- **Node-count agnostic from day one:** the same `init_distributed()` works for `nproc_per_node > 1, nnodes = 1` (M7) and `nnodes > 1` (M8). M7 only validates single-node; M8 only adds the launcher/rendezvous/shared-FS work.

### Implementation Steps

**7A. Distributed primitives.** New module `src/inventory_lab/distributed.py`:
- `init_distributed(device: str) -> DistInfo` — reads `RANK`/`WORLD_SIZE`/`LOCAL_RANK` env vars (set by `torchrun`); calls `init_process_group(backend="nccl")` only when `world_size > 1`. Sets `torch.cuda.set_device(local_rank)`. Returns `DistInfo(rank, world_size, local_rank, is_distributed)`.
- `is_main_process() -> bool` (alias for `rank == 0`).
- `allreduce_mean(tensor)`, `allreduce_sum(tensor)` — no-ops when `world_size == 1`.
- `broadcast(tensor, src=0)` — no-op when `world_size == 1`.
- `barrier()` — no-op when `world_size == 1`.
- `cleanup()` — destroys process group on shutdown (atexit).

**7B. PPO trainer DDP integration.** [src/inventory_lab/training/ppo.py](src/inventory_lab/training/ppo.py):
- Accept `dist_info: DistInfo` in `PPOTrainer.__init__`.
- Wrap policy: `DDP(policy, device_ids=[local_rank])` when `is_distributed`, before `torch.compile`.
- `RunningMeanStd` (obs + reward) — extend `update()` to allreduce batch stats across ranks before applying Welford's update so all replicas hold identical normalizer state. See [src/inventory_lab/training/rollout_buffer.py](src/inventory_lab/training/rollout_buffer.py:17).
- Per-update metrics (`policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_fraction`, `explained_variance`) — `allreduce_mean` before host transfer at end of `update()`.
- Episode-completion accumulators (`_completed_returns`, `_completed_kpis`) — gather across ranks before logging at update boundary (variable-length per rank → use `dist.all_gather_object` or pad-and-gather).
- Throughput logging — multiply `steps_per_rollout` by `world_size`.
- KL early-stop — use the allreduced mean so all ranks make the same stop decision (avoids deadlock).

**7C. Env sharding.** [src/inventory_lab/run.py](src/inventory_lab/run.py:254) `run_train`:
- `per_rank_envs = sim_cfg.num_envs // world_size`. Assert `num_envs % world_size == 0` early with a clear error.
- Pass `seed = config.metadata.seed + rank * SEED_STRIDE` to both train and eval `InventoryVecEnv`.
- Build the env on `device = f"cuda:{local_rank}"` instead of the YAML-resolved device when distributed.

**7D. Rank-0-only IO.**
- Tracker (`_build_tracker`, `start_run`, `log_metrics`, `log_artifact`, `log_model`, `end_run`): replace with a no-op tracker on non-zero ranks (cleanest: thin `_NullTracker` returned by `_build_tracker` when `not is_main_process()`).
- Checkpoints: only rank 0 writes `checkpoint_*.pt`. Other ranks `barrier()` after the save to keep clocks aligned.
- Resolved-config snapshot, manifest: rank 0 only.
- stdout logging: configure `logging` so non-rank-0 only emits WARNING+ (or prefixes with `[rank N]`).

**7E. Resume from checkpoint under DDP.**
- Rank 0 loads checkpoint; broadcasts policy + normalizer + RNG state to other ranks via `broadcast`.
- Optimizer state: each rank rebuilds locally from broadcast policy params (Adam moments are deterministic in fresh state); OR broadcast optimizer state too. Pick one and document it.

**7F. CLI / launcher integration.** [src/inventory_lab/cli.py](src/inventory_lab/cli.py):
- `inventory-lab train` unchanged; works as today (single-process, world_size=1).
- New documented invocation: `torchrun --standalone --nproc_per_node=G -m inventory_lab.cli train <experiment.yaml>`.
- Optional helper: `inventory-lab train --gpus G` that re-execs itself under `torchrun` (sugar; not required for M7).

**7G. Tests.**
- `tests/test_distributed.py`:
  - Unit: `init_distributed` with `WORLD_SIZE` unset returns `(0, 1, 0, False)`; with `WORLD_SIZE=1` same; no `init_process_group` called.
  - Allreduce/broadcast/barrier are no-ops at world_size=1.
- `tests/test_ddp_train.py` (marked `@pytest.mark.gpu` and `@pytest.mark.multi_gpu`, auto-skip if `torch.cuda.device_count() < 2`):
  - Spawn 2 ranks via `torch.multiprocessing.spawn` on `cuda:0` and `cuda:1`.
  - Run 5 PPO updates on `baseline_structure`. Assert: identical policy params on both ranks; identical loss values within fp32 tolerance; checkpoint loads and resume produces matching values.
- Regression: existing single-GPU tests unchanged. CI with 1 GPU runs everything except multi-gpu marker.
- Performance: throughput on `test_structure_1` at `num_envs=28672` should scale ≥6.5x on 8 GPUs (≥80% scaling efficiency over NVLink).

### Acceptance Criteria

- `inventory-lab train configs/experiments/baseline_experiment.yaml` (no torchrun) is byte-identical to pre-M7 behavior.
- `torchrun --standalone --nproc_per_node=2 -m inventory_lab.cli train configs/experiments/ts1_experiment.yaml` trains successfully and matches single-GPU final eval cost/fill within run-to-run noise on the same global seed and global `num_envs`.
- `torchrun --standalone --nproc_per_node=8 -m inventory_lab.cli train configs/experiments/ts2_experiment.yaml` (the M6 production-scale config that OOM'd on 1 GPU) trains end-to-end.
- All existing `baseline_structure` and `test_structure_1` tests pass unchanged.
- New `tests/test_distributed.py` and `tests/test_ddp_train.py` pass.
- Throughput scaling: ≥80% strong-scaling efficiency from G=1 to G=8 on `test_structure_1` at fixed global `num_envs`.

---

## Milestone 8: Multi-Node Multi-GPU — DDP across nodes

### Goal

Run the same DDP code from M7 across multiple nodes with no changes to `PPOTrainer` or simulator code. Adds the operational scaffolding (rendezvous, NCCL transport selection, shared filesystem for checkpoints/artifacts) and validates an end-to-end 2-node run.

### Key Decisions

- **No core code changes.** If M7 was built correctly (rank/world abstraction, rank-0 IO), this phase is launcher + ops + docs.
- **Rendezvous:** `torchrun --rdzv-backend=c10d --rdzv-endpoint=<head_node>:<port>` (built-in; no etcd dependency). Fallback to `--rdzv-backend=static` when listing all node IPs is acceptable.
- **Network:** assume NCCL auto-picks transport. Add documented overrides (`NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`, `NCCL_DEBUG=INFO`) in a new `docs/multi_node.md`.
- **Shared filesystem:** checkpoint dir, MLflow artifact store, and TensorBoard logs must be on a path reachable from all nodes. Document supported topologies (NFS, Lustre, S3-backed FUSE).
- **MLflow tracking server:** must be reachable over network from all nodes. Already true today; just document the requirement explicitly.

### Implementation Steps

**8A. Validation harness.** Either a real 2-node test bed or a single-node simulation (2 ranks split across `cuda:0` and `cuda:1` with `--rdzv-backend=c10d`). Document which is used in CI and which only runs on real multi-node hardware.

**8B. Shared-FS validation.** Add `inventory-lab validate-multinode <experiment.yaml>` (or extend `validate`) to check that `checkpoint_dir` is writable by rank 0 and readable by all other ranks. Catch shared-FS misconfig before a 60-minute training run.

**8C. NCCL diagnostics surface.** Add a `--print-nccl-env` option (or log it on every distributed run at INFO when `is_distributed`) so production logs always capture which transport was selected.

**8D. Documentation.** New `docs/multi_node.md`:
- Required environment variables.
- `torchrun` invocation per node (head and worker).
- Shared FS requirements and supported topologies.
- Common failure modes (clock skew, IB HCA mismatch, MLflow server unreachable from worker).
- Promotion checklist before a multi-node run.

**8E. Tests.**
- `tests/test_multinode_smoke.py` (`@pytest.mark.multi_node`, auto-skip without env var `INVENTORY_LAB_MULTINODE=1`):
  - 2-node, 1 GPU per node, c10d rendezvous, 5-update PPO smoke on `baseline_structure`.
  - Assert: rank 0 wrote checkpoint to shared dir, all ranks observed identical loss values.

### Acceptance Criteria

- 2-node DDP run on `test_structure_1` completes end-to-end with no source code changes from M7 (only launcher + env-var changes).
- Checkpoints, MLflow runs, and TensorBoard events from a multi-node run are indistinguishable in structure from a single-node run (verified by comparing manifests).
- `docs/multi_node.md` exists and is accurate.
- Single-GPU and single-node multi-GPU tests from M7 still pass unchanged.

---

## Milestone 9: Sweep DDP-per-trial (hybrid K-GPU per trial)

### Goal

Hyperparameter sweeps where each Ray Tune trial uses K > 1 GPUs via DDP, with `floor(G/K)` trials concurrent. Pure follow-up to M7 / M8; the `PPOTrainer` does not change.

### Implementation Steps

- Update `src/inventory_lab/tuning/trainable.py` so `ppo_trainable` spawns K ranks via `ray.train.torch.TorchTrainer` (preferred — Ray manages placement groups across nodes) or `torch.multiprocessing.spawn` (single-node only).
- Update `src/inventory_lab/tuning/sweep.py` to set `resources_per_trial = {"gpu": K}` and `max_concurrent_trials = floor(G_total / K)`.
- Add `tuning.gpus_per_trial: int = 1` to the tuning config schema (default 1 preserves current behavior).
- Validate sweep nesting under MLflow still works when each trial is K processes (only the rank-0 process inside the trial logs).

### Acceptance Criteria

- Sweep on `test_structure_2` with `gpus_per_trial=2` and 4 concurrent trials on 8 GPUs completes end-to-end.
- Sweep with `gpus_per_trial=1` (default) is byte-identical to pre-M9 sweep behavior.
- MLflow parent/child run nesting from M5/sweep era still works.

---

