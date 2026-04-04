# Plan: Wire TensorBoard Live Logging into PPO Training

## Problem

`PPOTrainer.train()` computes rich per-update metrics but only logs them to the Python logger (console). The `Tracker` (TensorBoard) is created in `run_train()` but never passed to `PPOTrainer` — it only receives a single final summary after training completes. TensorBoard shows nothing during training.

## Governing rules (from CLAUDE.md)

- This change does **not** touch core simulator code — no MDP elements change.
- The tracker is part of the **experiment orchestration** layer, downstream of the simulator.
- No new host-device transfers are introduced — all metrics are already transferred to CPU at the update boundary in `ppo.py` (lines 734–762). The tracker receives Python floats, not GPU tensors.
- No new dependencies. TensorBoard is already available via `torch.utils.tensorboard`.

## Changes

### 1. Accept tracker in PPOTrainer

In `src/inventory_lab/training/ppo.py`, add an optional `tracker` parameter to `PPOTrainer.__init__()`:

```python
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inventory_lab.tracking.tracker import CompositeTracker

class PPOTrainer:
    def __init__(
        self,
        env: InventoryVecEnv,
        policy: MLPPolicy,
        config: PPOConfig,
        tracker: CompositeTracker | None = None,
    ) -> None:
        ...
        self._tracker = tracker
```

### 2. Log curated metrics per update

In the `train()` method, after the existing `logger.info(...)` block (~line 767), add tracker logging gated on `log_every_updates`. Only the most important metrics are logged — the TensorBoard UI should be simple and scannable:

| Tag group | Metric | Source key | Why it matters |
|---|---|---|---|
| `reward/` | `mean_raw_return` | `mean_episode_raw_return` | Core signal: is the policy improving? |
| `reward/` | `mean_cost` | `mean_total_cost` | Business cost (more interpretable than reward) |
| `kpi/` | `fill_rate` | `mean_fill_rate` | Key operational KPI |
| `loss/` | `policy` | `policy_loss` | PPO surrogate loss |
| `loss/` | `value` | `value_loss` | Value function loss |
| `diagnostics/` | `approx_kl` | `approx_kl` | Training stability |
| `diagnostics/` | `explained_variance` | `explained_variance` | Value function quality |
| `perf/` | `throughput_sps` | `throughput_sps` | Steps per second |

Tag group prefixes (`reward/`, `loss/`, etc.) cause TensorBoard to auto-organize charts into expandable sections.

```python
if self._tracker is not None and update % cfg.log_every_updates == 0:
    tb_metrics: dict[str, float] = {
        "loss/policy": update_metrics["policy_loss"],
        "loss/value": update_metrics["value_loss"],
        "diagnostics/approx_kl": update_metrics["approx_kl"],
        "diagnostics/explained_variance": update_metrics["explained_variance"],
        "perf/throughput_sps": throughput,
    }
    if "mean_episode_raw_return" in update_metrics:
        tb_metrics["reward/mean_raw_return"] = update_metrics["mean_episode_raw_return"]
    if "mean_total_cost" in update_metrics:
        tb_metrics["reward/mean_cost"] = update_metrics["mean_total_cost"]
    if "mean_fill_rate" in update_metrics:
        tb_metrics["kpi/fill_rate"] = update_metrics["mean_fill_rate"]
    self._tracker.log_metrics(tb_metrics, step=env_steps)
```

### 3. Log eval metrics when available

After the periodic evaluation block (~line 817), log eval metrics to the tracker:

```python
if self._tracker is not None:
    eval_tb: dict[str, float] = {}
    for k, v in eval_metrics.items():
        if isinstance(v, float):
            eval_tb[f"eval/{k}"] = v
    if eval_tb:
        self._tracker.log_metrics(eval_tb, step=env_steps)
```

### 4. Pass tracker from run_train()

In `src/inventory_lab/run.py` line 238, pass the tracker:

```python
trainer = PPOTrainer(env=env, policy=policy, config=ppo_cfg, tracker=tracker)
```

### 5. Remove redundant post-hoc logging from run_train()

The final `tracker.log_metrics(...)` calls at lines 241–250 in `run.py` are now redundant since the trainer logs per-update. Remove them.

## Files changed

- `src/inventory_lab/training/ppo.py` — accept tracker, log curated metrics per update and after eval
- `src/inventory_lab/run.py` — pass tracker to PPOTrainer, remove redundant post-hoc logging

## TensorBoard UI result

After this change, running `tensorboard --logdir runs/` during training shows live-updating charts organized into groups:

- **reward/** — raw return, cost
- **loss/** — policy, value
- **kpi/** — fill rate
- **diagnostics/** — KL divergence, explained variance
- **perf/** — throughput
- **eval/** — periodic evaluation metrics (when eval is enabled)

## Verification

- `python -m ruff check src/ tests/` — must pass
- `python -m pytest tests/test_ppo.py tests/test_tracking.py` — must pass
- No new host-device transfers in the hot path
- Existing tests that construct `PPOTrainer` without a tracker continue to work (parameter is optional, defaults to `None`)
