"""Public environment constructors built from scenarios and caller inputs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from inventory_lab.config.runtime import (
    ResolvedRuntime,
    RuntimeConfig,
    resolve_launcher_runtime,
)
from inventory_lab.config.scenario import ScenarioComponents, load_scenario_components
from inventory_lab.config.training import ActionConfig
from inventory_lab.envs.actions import NonNegativityMethod
from inventory_lab.envs.observations import ObservationConfig
from inventory_lab.sim.policy_inputs import PolicyInputProvider

if TYPE_CHECKING:
    from torchrl.envs import EnvBase, TransformedEnv

    from inventory_lab.config.training import PPOTrainingParams
    from inventory_lab.envs.torchrl_env import InventoryTorchRLEnv
    from inventory_lab.envs.vec_env import InventoryVecEnv

def make_scenario_vec_env(
    *,
    scenario: str | ScenarioComponents,
    runtime: RuntimeConfig,
    resolved_runtime: ResolvedRuntime | None = None,
    horizon: int,
    base_seed: int,
    observation: ObservationConfig | None = None,
    action_decoder: ActionConfig | None = None,
    policy_input_provider: PolicyInputProvider | None = None,
    workspace_root: str | Path | None = None,
) -> InventoryVecEnv:
    """Build an environment directly from public scenario and caller models."""
    from inventory_lab.envs.vec_env import InventoryVecEnv

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    resolved = resolved_runtime or resolve_launcher_runtime(runtime)
    if resolved.runtime != runtime:
        raise ValueError("resolved_runtime does not belong to runtime")
    components = (
        scenario
        if isinstance(scenario, ScenarioComponents)
        else load_scenario_components(
            scenario,
            device=resolved.device,
            workspace_root=workspace_root,
        )
    )
    if str(components.device) != resolved.device:
        raise ValueError(
            "preloaded scenario components device does not match resolved runtime device"
        )
    method = action_decoder.method if action_decoder is not None else "clamp"
    scale = action_decoder.scale if action_decoder is not None else 1.0
    round_to_int = action_decoder.round_to_int if action_decoder is not None else False
    return InventoryVecEnv(
        num_envs=resolved.local_num_envs,
        episode_length=horizon,
        graph=components.graph,
        cost_module=components.cost_module,
        demand_sampler=components.demand_sampler,
        lead_time_module=components.lead_time_module,
        device=components.device,
        seed=base_seed,
        obs_config=observation,
        policy_input_provider=policy_input_provider,
        action_method=NonNegativityMethod(method),
        action_scale=scale,
        action_round_to_int=round_to_int,
        initial_inventory_template=components.initial_inventory_template,
    )


def make_scenario_torchrl_env(
    *,
    scenario: str | ScenarioComponents,
    runtime: RuntimeConfig,
    resolved_runtime: ResolvedRuntime | None = None,
    horizon: int,
    base_seed: int,
    observation: ObservationConfig | None = None,
    action_decoder: ActionConfig | None = None,
    policy_input_provider: PolicyInputProvider | None = None,
    workspace_root: str | Path | None = None,
    include_kpis: bool = False,
    run_type_checks: bool = False,
) -> InventoryTorchRLEnv:
    """TorchRL adapter for :func:`make_scenario_vec_env`."""
    from inventory_lab.envs.torchrl_env import InventoryTorchRLEnv

    vec_env = make_scenario_vec_env(
        scenario=scenario,
        runtime=runtime,
        resolved_runtime=resolved_runtime,
        horizon=horizon,
        base_seed=base_seed,
        observation=observation,
        action_decoder=action_decoder,
        policy_input_provider=policy_input_provider,
        workspace_root=workspace_root,
    )
    return InventoryTorchRLEnv.from_vec_env(
        vec_env,
        seed=base_seed,
        include_kpis=include_kpis,
        run_type_checks=run_type_checks,
    )


def transform_torchrl_training_env(
    env: EnvBase,
    *,
    training: PPOTrainingParams,
    normalize_observations: bool | None = None,
    observation_clip: float | None = None,
) -> EnvBase | TransformedEnv:
    """Wrap any TorchRL env in transforms implied by a training config."""
    from torchrl.envs import TransformedEnv
    from torchrl.envs.transforms import ClipTransform, Compose

    from inventory_lab.training.normalization import RunningMeanStdTransform

    transforms = []
    if normalize_observations is None:
        normalize_observations = False
    if normalize_observations:
        transforms.append(
            RunningMeanStdTransform(
                in_keys=["observation"],
                feature_ndim=1,
            )
        )
    if observation_clip is not None:
        transforms.append(
            ClipTransform(
                in_keys=["observation"],
                low=-float(observation_clip),
                high=float(observation_clip),
            )
        )
    if training.normalize_rewards:
        transforms.append(
            RunningMeanStdTransform(
                in_keys=["reward"],
                feature_ndim=0,
            )
        )
        if training.reward_clip is not None:
            transforms.append(
                ClipTransform(
                    in_keys=["reward"],
                    low=-float(training.reward_clip),
                    high=float(training.reward_clip),
                )
            )
    if not transforms:
        return env
    return TransformedEnv(env, Compose(*transforms))


__all__ = [
    "ScenarioComponents",
    "load_scenario_components",
    "make_scenario_torchrl_env",
    "make_scenario_vec_env",
    "transform_torchrl_training_env",
]
