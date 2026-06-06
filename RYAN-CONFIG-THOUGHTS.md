# Ryan Config Thoughts

Date: 2026-06-06

## Working Principle

The clean split I would aim for is:

- Config owns MDP semantics and real experiment knobs.
- Code owns the implementation identity of a specific example, such as native MLP PPO.
- Constants own implementation defaults and PPO conventions.
- CLI flags own run/session choices.
- Checkpoints and bundles still save the realized values needed for reproducible inference, even if those values are hard-coded in training code.

This keeps the simulator and experiment contract explicit without making every internal construction detail feel like a config surface.

## Probably Hard-Code

These are good candidates to hard-code inside `examples/mlp` because the script already means "native MLP PPO":

| Field or Behavior | Why |
| --- | --- |
| `training.algorithm: ppo` | The file is a PPO trainer; no alternate algorithm path exists there. |
| `policy.family: mlp` | The file is the MLP path; this is implementation identity. |
| `policy.activation` | If all serious runs use ReLU, hard-code `nn.ReLU()` and remove `_activation()`. |
| Shared actor-critic topology | This is what native MLP PPO means now. |
| Gaussian policy distribution | This is part of the trainer/model contract. |
| Orthogonal init strategy and gains | PPO convention, not a run knob unless actively studied. |
| `action.method: softplus` | Hard-code if clamp/relu/softplus are not being compared. |

## Maybe Hard-Code Or Move To Constants

These are worth keeping configurable only if they are still actively tuned or differ by scenario scale:

| Field | Recommendation |
| --- | --- |
| `policy.hidden_sizes` | If always `[256, 256]`, use `DEFAULT_HIDDEN_SIZES = (256, 256)`. Still save the realized sizes in the bundle. |
| `training.log_std_min` / `training.log_std_max` | Keep config if TS1/TS2 need different exploration caps; otherwise constants. |
| `training.normalize_advantages` | Usually hard-code `true` for PPO. |
| `training.normalize_observations` / `training.normalize_rewards` | Keep config during experimentation; hard-code if mandatory for this environment. |
| `training.observation_clip` / `training.reward_clip` | Keep config if tuned; otherwise constants next to the normalization code. |
| `training.target_kl` | If mostly omitted, remove from config or make it an optional debug/CLI override. |
| `optimizer.name` | If Adam is the only meaningful optimizer, hard-code Adam. |
| `optimizer.lr_schedule` | If constant is the known answer, make it code/default behavior instead of YAML. |

## Move To Constants

These should be named constants rather than inline fallbacks or scattered magic values:

| Constant | Current Role |
| --- | --- |
| `DEFAULT_LOG_STD_MIN = -20.0` | Native MLP default lower log-std clamp. |
| `DEFAULT_LOG_STD_MAX = 2.0` | Native MLP default upper log-std clamp. |
| `DEFAULT_MAX_GRAD_NORM = 1.0` | PPO fallback when `max_grad_norm` is omitted. |
| `TARGET_KL_STOP_MULTIPLIER = 1.5` | PPO early-stop threshold multiplier. |
| PPO init gains | Backbone/action/value initialization constants. |
| `OBSERVATION_NORMALIZATION_SCALE = 1000.0` | Training observation static scale. |
| Checkpoint and bundle filenames | Already constants; keep them that way. |

## Keep In Config

These should stay in config because they define the experiment, alter simulator semantics, or are real training/repro knobs:

| Field Group | Keep |
| --- | --- |
| Experiment composition | `network`, `demand`, `lead_time`, `cost`, `simulator`, `training`, `evaluation`, `tracking` references. |
| Metadata | `name`, `seed`, tags, description, owner. |
| Simulator semantics | `episode_horizon`, initial inventory source, supplier model. |
| Simulator scale | `num_envs`, because memory and throughput depend on it. |
| Demand | Means/stds, target nodes, projections, seed strategy. |
| Lead times | Mode/family, edge groups, edge overrides, projections. |
| Costs | Holding, lost-sales, ordering, shipping, reward mode. |
| Action scaling | `scale` and `round_to_int`, because these affect the policy-to-simulator action contract. |
| Evaluation | Seeds, metrics, episode count, aggregation. |

## Move to a modular policy config 

| Field Group | Keep |
| --- | --- |
| Baseline policy | `(s, S)` thresholds. |
| Core PPO tuning | `lr`, `total_steps`, `rollout_length`, `minibatch_size`, `update_epochs`, `gamma`, `gae_lambda`, `clip_ratio`, `value_loss_coef`, `entropy_coef`, `max_grad_norm`. |

## Move To CLI Flags

These are run/session choices rather than experiment identity:

| Field | Why |
| --- | --- |
| `output_dir` | Already CLI; keep it there. |
| `checkpoint` | Already CLI; keep it there. |
| Evaluation `--device` | Already CLI override; good. |
| Evaluation `--num-envs` | Already CLI override; good. |
| Evaluation stochastic/deterministic mode | Already CLI; good. |
| `runtime.log_every_updates` | Useful as a debugging verbosity override. |
| `runtime.checkpoint_every_updates` | Storage-pressure/session choice. |
| `runtime.eval_every_updates` | Better as CLI or separate evaluation orchestration unless online eval is core. |
| `runtime.eval_episodes` | Same: online-eval session choice. |
| Compute `device` | Prefer CLI/env override over editing `configs/runtime/compute.yaml`, though the current shared compute file is defensible. |

## Delete Or Defer

These are reserved/future fields or config surface without current behavior. They make configs look heavier than the system really is:

- `simulator.on_device_metrics`
- `simulator.profile_step_timing`
- `simulator.strict_determinism` until implemented
- `demand.sampling`
- `demand.sku_broadcast`
- `lead_time.sampling`
- `lead_time.sku_broadcast`
- `lead_time.clamp_min` / `lead_time.clamp_max` if still not consumed
- `cost.track_risk_metrics`
- `cost.risk_metrics`
- `cost.accounting`
- `policy.action_space`
- `policy.nonnegative_orders`
- `policy.clip_to_capacity`
- `policy.edge_selection`
- `evaluation.gamma`
- `evaluation.compare_against`
- `evaluation.stress_tests`
- `runtime.mixed_precision` unless actually wired

## Suggested Cleanup Order

1. Start with native MLP only: hard-code `algorithm`, `policy.family`, and maybe `activation`.
2. Promote inline fallbacks and magic values to named constants.
3. Remove unused future/reserved fields from schema or move them to docs until implemented.
4. Move logging/checkpoint/eval cadence from YAML to CLI overrides if they keep changing per run.
5. Only then consider broader simulator/evaluation schema cleanup, because those configs carry the actual modeling contract.
