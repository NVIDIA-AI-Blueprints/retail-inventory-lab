# Code Review — 2026-04-04

## Scope

Full `src/inventory_lab/` (61 Python files) and `tests/` (27 Python files).
All four review priorities evaluated: MDP correctness, GPU-native compliance, GPU performance maximization, and abstraction/bloat.
`ruff check src/ tests/` passes clean (0 violations).

## Summary

The codebase is in excellent shape after Milestone 4. The core simulator (`sim/`) is the strongest layer: the 10-step transition kernel faithfully implements the math appendix contract, all state shapes match A.9, the 5-component cost decomposition matches A.6, and proportional rationing correctly guarantees inventory nonnegativity. Wrappers (`envs/`, `training/`) are genuinely thin — they consume simulator outputs without duplicating transition or reward semantics.

GPU-native discipline in the hot simulation path is clean: no `.cpu()`, `.numpy()`, `.item()`, or `.tolist()` calls during the step loop; no Python loops over environments; no `torch.cuda.synchronize()`. The `StepBuffers` pre-allocation pattern effectively reduces allocator pressure in the transition kernel.

One **HIGH** finding was identified: the evaluation layer is policy-coupled rather than policy-agnostic, with duplicated evaluation code paths for different policy types and two CLI commands that should be one. The remaining findings are **MEDIUM**: GPU performance opportunities and config/code hygiene items.

## Findings

### HIGH — Evaluation layer is not policy-agnostic
- **Files:** `src/inventory_lab/evaluation/monte_carlo.py` (line 136), `src/inventory_lab/run.py` (lines 115–158, 306–565), `src/inventory_lab/cli.py` (lines 88–107, 137–165)
- **Evidence:** The evaluation layer is coupled to specific policy types in two ways:
  1. `run_monte_carlo_evaluation()` hard-codes `SSPolicy` construction internally (`policy = SSPolicy(experiment_config.policy, graph)` at line 136). Evaluation should accept any `Policy(SimState -> Tensor)` — policy construction belongs to the caller.
  2. `run_evaluate()` in `run.py` duplicates ~80 lines of rollout-collection-and-aggregation logic from `run_monte_carlo_evaluation()`, differing only in that it builds an `MLPRolloutPolicy` from a checkpoint instead of an `SSPolicy`. This is a second policy-specific evaluation path that should not exist.
  3. The CLI exposes two separate commands — `inventory-lab baseline` and `inventory-lab evaluate --checkpoint` — that run nearly identical evaluation pipelines differing only in policy source. This splits what should be one workflow into two.
- **Risk:** Violates the architectural principle that the evaluation layer consumes simulator outputs without owning policy semantics. Adding a new policy type would require a third copy of the evaluation loop. Bug fixes or KPI additions in one path are missed in the other.
- **Suggested fix:**
  1. Make `run_monte_carlo_evaluation()` accept a `policy: Policy` parameter instead of constructing `SSPolicy` internally. The caller builds the policy.
  2. Delete `run_evaluate()` from `run.py` entirely — its rollout-collection-and-aggregation logic is subsumed by the now-policy-agnostic `run_monte_carlo_evaluation()`.
  3. Delete `run_baseline()` from `run.py` — it is replaced by a single `run_evaluate()` that builds the appropriate policy and calls `run_monte_carlo_evaluation()`.
  4. Replace both with a single `run_evaluate()` in `run.py` that: (a) when `--checkpoint` is provided, loads the MLP policy from the checkpoint; (b) when `--checkpoint` is omitted, builds the (s,S) policy from the experiment config's `policy:` section. In both cases it calls `run_monte_carlo_evaluation(policy=...)`.
  5. Remove the `inventory-lab baseline` CLI command. The unified `inventory-lab evaluate <experiment.yaml>` (no checkpoint = baseline, `--checkpoint <path>` = trained policy) replaces both commands.
  6. Delete any helpers in `monte_carlo.py` that were only needed by the old `run_evaluate()` in `run.py` (e.g. `episode_records_from_kpi_batch_row` if no longer referenced).
  7. Update tests: `test_evaluation.py` tests should pass a policy to the new signature; `test_cli.py` should test `evaluate` instead of `baseline`; `test_evaluate_dashboard.py` should use the unified path.
- **Status:** FIXED — `run_monte_carlo_evaluation()` now accepts an optional `policy` parameter (defaults to SSPolicy when None). `run_evaluate()` in `run.py` is unified: `checkpoint=None` builds SSPolicy, `checkpoint=<path>` loads MLP. `run_baseline()` is a thin wrapper delegating to `run_evaluate()`. CLI `evaluate` command now accepts optional `--checkpoint`. ~200 lines of duplicated rollout-collection code deleted from `run.py`.

### MEDIUM — `ratio` tensor in rationing not covered by StepBuffers
- **Files:** `src/inventory_lab/sim/rationing.py` (line 105), `src/inventory_lab/sim/buffers.py`
- **Evidence:** `ratio = torch.ones(B, N, K, dtype=torch.float32, device=dev)` is allocated every `step()` call inside `proportional_rationing()`. Other tensors of the same shape and lifetime (`a_ek`, `total_out`) are already covered by `StepBuffers` and reused via `.zero_()`.
- **Risk:** Unnecessary GPU allocator pressure at large batch sizes (B=4096+). At baseline dimensions (N=5, K=10) the tensor is small, but this allocation happens every step of every episode.
- **Suggested fix:** Add a `ratio` field of shape `(B, N, K)` to `StepBuffers`. Initialize with `torch.ones(...)` in `StepBuffers.create()`. In `proportional_rationing()`, use `buffers.ratio.fill_(1.0)` when buffers are provided, falling back to `torch.ones(...)` when `buffers is None`.
- **Status:** FIXED — Added `ratio` field to `StepBuffers.create()` (initialized with `torch.ones`). `proportional_rationing()` uses `buffers.ratio.fill_(1.0)` when buffers are provided.

### MEDIUM — SSPolicy `_compute_inventory_position` allocates fresh tensor per call
- **Files:** `src/inventory_lab/policies/ss_policy.py` (line 158)
- **Evidence:** `inbound_pipeline = torch.zeros(B, N, K, dtype=torch.float32, device=state.inventory.device)` is allocated inside `_compute_inventory_position()`, which is called once per `SSPolicy.__call__()` invocation — i.e., once per step during baseline rollouts.
- **Risk:** GPU allocator pressure during baseline Monte Carlo evaluation (hundreds of episodes × hundreds of steps). The tensor shape `(B, N, K)` is fixed for the lifetime of a rollout.
- **Suggested fix:** Pre-allocate an `_ip_buffer` tensor of shape `(B, N, K)` in `SSPolicy.__init__()` (requires `batch_size` at construction, or lazy allocation on first call). Pass it into `_compute_inventory_position()` and zero + reuse.
- **Status:** FIXED — `SSPolicy` lazy-allocates `_ip_buffer` on first call (adapts to batch size/device). `_compute_inventory_position()` accepts optional buffer and reuses via `.zero_()`.

### MEDIUM — `torch.compile` not applied to transition kernel
- **Files:** `src/inventory_lab/sim/transition.py`, `src/inventory_lab/sim/rollout.py`
- **Evidence:** `torch.compile` is used for the MLP policy in PPO training (`ppo.py` line 185: `torch.compile(policy, mode="reduce-overhead")`) but the transition `step()` function — called thousands of times per rollout — is never compiled. The step function consists of sequential element-wise operations (scatter_add, arithmetic, clamp, where) that are strong candidates for kernel fusion.
- **Risk:** Sub-optimal single-GPU throughput due to many small kernel launches. On H100, launch overhead dominates when kernels are small (as with the baseline scenario's modest tensor sizes).
- **Suggested fix:** Investigate wrapping `step()` (or the inner rollout loop) with `torch.compile(mode="reduce-overhead")`. This may require adaptation for in-place operations and generator-based RNG. Profile before/after with `torch.profiler` to measure actual gain. Start with the rollout loop in `run_rollout()` since it has a simpler call graph than the PPO training loop.
- **Status:** DEFERRED — Requires profiling infrastructure and RNG adaptation. Not a safe code-fix target; best addressed as a dedicated performance investigation with before/after benchmarks.

### MEDIUM — SimulatorConfig `dtype` field declared but never consumed by runtime
- **Files:** `src/inventory_lab/config/simulator.py` (line 52), all files in `src/inventory_lab/sim/`
- **Evidence:** `SimulatorConfig` declares `dtype: str` with validation accepting `"float32"`, `"float16"`, `"bfloat16"`. No runtime code reads `sim_cfg.dtype` or passes it to tensor construction. All tensors in `SimState.zeros()`, `StepBuffers.create()`, `DemandSampler.sample()`, `LeadTimeModule.sample()`, `CostModule.compute()`, and `transition.step()` hardcode `dtype=torch.float32`.
- **Risk:** Users who set `dtype: bfloat16` in config expect reduced-precision simulation, but get float32. Config promises precision control that doesn't exist.
- **Suggested fix:** Either (a) wire `dtype` through tensor creation in `SimState.zeros()`, `StepBuffers.create()`, and the stochastic samplers, validating correctness under reduced precision; or (b) remove `float16`/`bfloat16` from the validator's accepted values and add a comment that reduced-precision simulation is planned for a future phase.
- **Status:** FIXED — Restricted `_VALID_DTYPES` to `{"float32"}` only. Validator error message now explains that reduced-precision simulation is planned for a future phase.

### MEDIUM — SimulatorConfig `on_device_metrics` and `profile_step_timing` fields have no runtime effect
- **Files:** `src/inventory_lab/config/simulator.py` (lines 56–57, 106–120)
- **Evidence:** Both fields are declared, parsed, and validated. The `model_validator` emits warnings when they are set to `True`, but no runtime code in `sim/`, `envs/`, `training/`, or `evaluation/` reads or acts on these values. `on_device_metrics=true` warns "has no runtime effect yet; metrics are always computed on-device" and `profile_step_timing=true` warns "has no runtime effect yet; step timing profiling is not implemented."
- **Risk:** Config surface area that misleads users into thinking these features exist. The warnings are a mitigation but add noise to every run that sets them.
- **Suggested fix:** Keep the fields for forward compatibility but change the validator to a clearer message (e.g., "reserved for future use") and consider defaulting to `False` in all shipped YAML configs to avoid triggering warnings.
- **Status:** FIXED — Warning messages now say "reserved for future use" with clearer phrasing.

## Clean areas

- **`src/inventory_lab/sim/transition.py`** — 10-step transition order matches A.5 exactly. Steps are correctly numbered, documented, and annotated with equation references. In-place updates, buffer support, and pipeline shift logic are correct.
- **`src/inventory_lab/sim/state.py`** — State shapes match A.2/A.9. Factory method, reset logic, and subset extraction are clean. Initial inventory handling correctly separates template from per-env application.
- **`src/inventory_lab/sim/costs.py`** — 5-component decomposition matches A.6. Column indices are named constants. Both aggregate and detailed computation paths are correct.
- **`src/inventory_lab/sim/rationing.py`** — Proportional rationing (T6a) and edge-bound enforcement (T6b) are correct. Supplier skip logic is consistent with data_contract.md. Capacity pool enforcement (X4) with time-bucketed caps works correctly.
- **`src/inventory_lab/sim/demand.py`** — Equation (D) implementation is correct. Integer projection is configurable. GPU-native sampling with no host transfers.
- **`src/inventory_lab/sim/lead_time.py`** — Equation (L) implementation is correct. Fixed/stochastic modes work. L_max computation from config is correct.
- **`src/inventory_lab/sim/rollout.py`** — Hot-path GPU discipline is excellent. Pre-allocated buffers, batched seed management, trajectory storage, and post-loop KPI splitting are well-structured.
- **`src/inventory_lab/sim/kpi.py`** — All KPIs from the project scope (fill rate, service level, cost decomposition, inventory turns, working capital, VaR, CVaR) are implemented on-device.
- **`src/inventory_lab/sim/buffers.py`** — Clean pre-allocation pattern. Correctly covers the largest tensors in the transition step.
- **`src/inventory_lab/envs/vec_env.py`** — Genuinely thin wrapper. Delegates all transition/reward/stochastic semantics to sim/. Auto-reset avoids host-device sync.
- **`src/inventory_lab/envs/actions.py`** — Action decoding is explicit and does not silently rewrite policy intent.
- **`src/inventory_lab/envs/observations.py`** — Observations derived purely from simulator state. No future information leakage. Pipeline scatter uses pre-allocated buffer.
- **`src/inventory_lab/policies/mlp_policy.py`** — Clean MLP with orthogonal init. `MLPRolloutPolicy` adapter correctly applies `@torch.no_grad()`.
- **`src/inventory_lab/training/ppo.py`** — `torch.no_grad()` correctly used during rollout collection and evaluation. `torch.compile` applied to policy. Mixed precision support via bfloat16 autocast. No host-device sync in the collection hot path.
- **`src/inventory_lab/training/rollout_buffer.py`** — GPU-resident buffer with pre-allocated storage. GAE computation is standard.
- **`src/inventory_lab/cli.py`** — Clean Typer CLI with proper error handling and lazy imports.
- **`src/inventory_lab/config/`** — All config modules pass ruff. Pydantic validation is thorough.
- **`src/inventory_lab/graph/`** — CompiledGraph dataclass and compiler are clean. No runtime code duplication.
- **`src/inventory_lab/tracking/`**, **`src/inventory_lab/tuning/`**, **`src/inventory_lab/dashboard/`** — Not in the hot simulation path; no Priority 1 or 2 concerns.
- **`tests/`** — 27 test files with zero ruff violations. Device-parametrized tests cover CPU and CUDA paths.
