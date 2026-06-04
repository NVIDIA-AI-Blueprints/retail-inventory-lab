# MLP Reproduction Checklist

Use this as the working notes page for comparing the current TorchRL MLP path
against the known-good run in `/workspace/og-inventory-lab`.

## Known-Good Anchor

- Experiment config: `configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml`
- Original checkpoint eval: `/workspace/og-inventory-lab/artifacts/eval_runs/test_structure_1_single_gpu/20260604_152650`
- Original checkpoint: `/workspace/og-inventory-lab/runs/my_run_N/checkpoint_003300.pt`
- Original MLP KPI target: total cost about `5.94M`, fill rate about `0.972`
- Original s,S baseline: total cost about `6.57M`, fill rate about `0.885`
- Goal: reproduce the original MLP results with the TorchRL example path. The
  original repo PPO trainer is a behavioral reference, not the implementation
  path we want to use.

## Training Bug Fixed

- Root cause: `step_mdp(rollout[:, -1])` returns a TensorDict that shares
  storage with `rollout["next"]`.
- Impact: the TorchRL loop normalized `rollout["next", "observation"]`
  in-place for PPO/GAE after deriving the next root TensorDict. Because those
  tensors shared storage, the next rollout could start from a normalized
  observation instead of the raw simulator observation.
- Why this was bad: the observation normalizer would then update on already
  normalized data, creating a moving distribution mismatch between rollout
  collection, GAE, and checkpoint evaluation.
- Fix: clone the `step_mdp` output before in-place rollout normalization, then
  normalize only the rollout copy used for PPO. The loop also updates the
  observation normalizer on the final bootstrap observation and uses
  `shifted=True` GAE to match the old rollout-buffer contract.
- Validation: a diagnostic confirmed the storage alias before the patch, and a
  two-update CPU smoke run confirmed observation-normalizer counts now include
  current observations plus final bootstrap observations while reward counts
  include only rollout rewards.

## Checklist

- [x] Config parity

  Notes:
  - Top-level experiment YAML matches the original.
  - Referenced network, demand, lead-time, cost, s,S policy, simulator,
    evaluation, and tracking configs match.
  - Training values now match the known-good run: `total_steps=5000000000`,
    `rollout_length=90`, `minibatch_size=196608`, `update_epochs=4`.

- [x] s,S baseline parity

  Notes:
  - Current s,S baseline matches the original CPU s,S run closely.
  - This makes simulator/evaluation semantics less suspicious than the MLP
    training path.

- [ ] Trainer code path

  Notes:
  - Known-good command:
    `uv run torchrun --standalone --nproc_per_node=8 -m inventory_lab.cli train configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml --output-dir runs/my_run_N`
  - Known-good call chain:
    `inventory_lab.cli train` -> `inventory_lab.run.run_train` ->
    `InventoryVecEnv` + `inventory_lab.policies.mlp_policy.MLPPolicy` ->
    `inventory_lab.training.ppo.PPOConfig.from_training_config` ->
    `inventory_lab.training.ppo.PPOTrainer.train`.
  - Current quickstart command:
    `uv run --extra torchrl torchrun --standalone --nproc_per_node=... examples/mlp/train.py --experiment configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml --output-dir runs/my_run_N`
  - Current quickstart call chain:
    `examples/mlp/train.py` -> `make_torchrl_env` -> `InventoryTorchRLEnv`
    wrapping `InventoryVecEnv` -> `examples/mlp/policy.py::TorchMLPPolicy` ->
    TorchRL `GAE` + `ClipPPOLoss` loop in the example script.
  - Current branch no longer has `src/inventory_lab/cli.py`,
    `src/inventory_lab/run.py`, `src/inventory_lab/training/ppo.py`, or
    `src/inventory_lab/policies/mlp_policy.py` as source files. `pyproject.toml`
    also no longer defines the `inventory-lab = inventory_lab.cli:main` script.
  - This is a major reproduction difference: the YAML recipe matches, but the
    training implementation surface is different.
  - Decision: keep the TorchRL quickstart path and use the old trainer only as
    a reference for expected behavior, optimizer dynamics, checkpoint metadata,
    and evaluation KPIs.
  - `InventoryTorchRLEnv` is a thin TensorDict adapter over `InventoryVecEnv`.
    It passes raw actions into the same simulator step path and returns the
    simulator-owned observations/rewards. This keeps the main investigation in
    policy construction, normalization, and PPO loss rather than transition or
    KPI semantics.

- [ ] Policy architecture

  Notes:
  - Known-good policy used a shared MLP backbone with separate policy/value
    heads and state-independent learned `log_std`.
  - Current TorchRL path previously used separate actor and value networks.
  - Actor `log_std` behavior has been patched closer to known-good by using a
    state-independent learned parameter and clamping the raw parameter after
    each optimizer step.
  - Fixed: new TorchRL MLP training builds a shared actor-critic network by
    default, with lightweight actor/value wrappers for TorchRL. Old separate
    actor/value checkpoints still load as `separate_actor_critic`.
  - Validated: the full 8-GPU repro produced an eval average total cost of
    `5,894,154.0`, matching the known-good `checkpoint_003300.pt` target.

- [ ] Observation normalization

  Notes:
  - Known-good trainer used a running mean/std observation normalizer.
  - The normalizer was saved in the checkpoint and reused during evaluation.
  - Current TorchRL path originally used static observation scaling. It now
    needs verification that rollout, PPO loss, checkpoint save, checkpoint
    load, and evaluation all use the same normalizer contract.
  - Known-good manual rollout normalized the current observation before action
    selection and inserted that normalized current observation into the rollout
    buffer. It also normalized the final bootstrap observation with
    `update_stats=True`.
  - Current TorchRL path normalizes current observations through a policy
    wrapper during `env.rollout`, then normalizes `next.observation` after the
    rollout. Verify that the stored `"observation"` key is the normalized value
    that PPO loss sees, not the raw env value.
  - Verified: the stored current `"observation"` key is normalized.
  - Found and patched: `step_mdp(rollout[:, -1])` shares storage with
    `rollout["next"]`, so normalizing rollout next observations in-place could
    corrupt the root observation passed into the next rollout. The current loop
    clones the next TensorDict before normalizing PPO rollout data.
  - The current loop now updates observation stats on the final bootstrap
    observation and uses TorchRL GAE's `shifted=True` path, matching the
    reference trainer's "current values plus final next value" buffer contract.
  - Current observation config also masks the infinite-supplier inventory
    sentinel and applies static `/1000` scaling before the running normalizer.
    This is intentional for stability, but it is not byte-for-byte identical to
    the known-good trainer's raw observation stream.

- [ ] Reward normalization

  Notes:
  - Known-good trainer used running reward normalization for PPO training.
  - Evaluation uses raw simulator cost/reward KPIs, not normalized rewards.
  - Current TorchRL path has running reward normalization patched in; verify
    update timing against the known-good trainer.
  - Known-good reward normalization happened immediately after each env step
    before inserting reward into the rollout buffer.
  - Current TorchRL path normalizes rewards after `env.rollout`, iterating over
    the time dimension to update running stats step-by-step. That should feed
    normalized rewards into GAE, but it is not exactly the same collection
    timing.

- [ ] GAE timing

  Notes:
  - Known-good computes GAE once after collecting a rollout.
  - Current TorchRL path was recomputing GAE each epoch after critic updates.
  - Patch keeps advantages fixed for all PPO epochs over a rollout.
  - Patch also sets `shifted=True` so non-terminal next values come from the
    next stored current observation, with only the final bootstrap value coming
    from `next.observation`.

- [ ] Value loss

  Notes:
  - Known-good uses clipped PPO value loss.
  - Current TorchRL path used smooth L1 critic loss without value clipping.
  - Patch uses L2 value loss with `clip_value=clip_ratio`.
  - TorchRL's `l2` is plain MSE, while known-good used `0.5 * MSE`; the
    TorchRL critic coefficient has been adjusted to `0.5 * value_loss_coef` to
    match the original total-loss weighting.

- [ ] Minibatch and optimizer-step dynamics

  Notes:
  - Known-good global `minibatch_size=196608`.
  - With `num_envs=16384`, `rollout_length=90`, `update_epochs=4`, this gives
    `32` optimizer steps per PPO update.
  - Current patched logs showed `steps=32`; verify this stays true under the
    intended GPU launch.
  - Fixed: TorchRL update count now uses floor division like the original
    trainer, so the full TS1 budget yields `3390` updates instead of `3391`.

- [ ] Checkpoint and evaluation contract

  Notes:
  - Known-good checkpoints include policy weights, optimizer state, RNG state,
    observation normalizer, and reward normalizer.
  - Fixed: current MLP checkpoints now include policy weights, optimizer state,
    RNG state, simulator state, the next rollout root TensorDict, observation
    normalizer, reward normalizer, and completed update count.
  - Distributed resume writes rank-local sidecars next to the rank-0
    evaluator-facing checkpoint. `--checkpoint` still accepts the rank-0 path;
    each rank automatically loads `*.rankXXXX.pt` when present.
  - Older lightweight checkpoints still load as policy warm-starts.

- [ ] Stochastic evaluation behavior

  Notes:
  - Known-good MLP evaluation sampled from the learned Gaussian policy.
  - Current MLP evaluate path should default to stochastic sampling and reserve
    deterministic mean actions for diagnostics.

- [ ] Artifact manifest parity

  Notes:
  - Original eval artifacts included `manifest.json`.
  - Current example eval outputs should preserve enough config/checkpoint
    metadata to make comparisons reproducible.
  - Patch in progress: evaluation summaries now include a `policy_evaluation`
    block with checkpoint path, checkpoint train config, global/local envs, and
    MLP stochastic/deterministic mode.

## Open Notes

- Full TorchRL run `runs/train_code_path_fixes` completed through
  `torchrl_mlp_update_003300.pt` plus final `torchrl_mlp.pt`.
- Checkpoint metadata confirms the intended 8-rank shape:
  `world_size=8`, `global_num_envs=16384`, `local_num_envs=2048`,
  `local_minibatch_size=24576`, and `32` optimizer steps per PPO update.
- Current eval summaries under `artifacts/mlp_eval` show:
  - `20260604_172223`: total cost `7.013M`, fill rate `0.909`.
  - `20260604_172253`: total cost `6.716M`, fill rate `0.919`.
- Those evals align with TensorBoard reward estimates:
  - update `1800`: estimated episode cost `6.513M`.
  - update `3300`: estimated episode cost `7.021M`.
  - final update `3391`: estimated episode cost `6.715M`.
- Known-good old trainer at the same anchor:
  - update `1800`: eval mean cost `6.514M`, fill rate `0.965`.
  - update `3300`: eval mean cost `5.935M`, fill rate `0.972`.
- Read: the TorchRL path is no longer broken, but it is not yet reproducing
  the old trainer. It reaches roughly the old trainer's mid-run cost region,
  then fails to continue improving and ends around `13%` worse than the
  known-good MLP checkpoint and slightly worse than the current s,S baseline.
- Final repro result: after switching the TorchRL MLP to the shared
  actor-critic layout and preserving old checkpoint loading, the full 8-GPU run
  evaluated at `5,894,154.0` average total cost, slightly better than the
  known-good `~5.94M` target.
- Follow-up patch: TorchRL update count now uses floor division, yielding
  `3390` updates for this budget like the old trainer.
- Follow-up patch: current MLP eval summaries now record checkpoint path,
  checkpoint train config, global/local env count, and deterministic/stochastic
  mode under `policy_evaluation`.
