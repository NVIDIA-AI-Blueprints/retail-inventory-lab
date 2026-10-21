# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public environment constructors built from scenarios and caller inputs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from inventory_lab._device import resolve_execution_device
from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
from inventory_lab.config.runtime import (
    ResolvedRuntime,
    RuntimeConfig,
    resolve_launcher_runtime,
)
from inventory_lab.config.scenario import ScenarioComponents, load_scenario_components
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
    observation: ObservationConstructionConfig,
    action_decoder: ActionConfig,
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
    execution_device = resolve_execution_device(resolved.device)
    components = (
        scenario
        if isinstance(scenario, ScenarioComponents)
        else load_scenario_components(
            scenario,
            device=str(execution_device),
            workspace_root=workspace_root,
        )
    )
    if (
        resolve_execution_device(components.device) != execution_device
        or components.graph.device != execution_device
    ):
        raise ValueError("preloaded scenario components device does not match resolved runtime device")
    return InventoryVecEnv(
        num_envs=resolved.local_num_envs,
        episode_length=horizon,
        graph=components.graph,
        cost_module=components.cost_module,
        demand_sampler=components.demand_sampler,
        lead_time_module=components.lead_time_module,
        device=components.device,
        seed=base_seed,
        observation_config=observation,
        action_config=action_decoder,
        policy_input_provider=policy_input_provider,
        initial_inventory_template=components.initial_inventory_template,
    )


def make_scenario_torchrl_env(
    *,
    scenario: str | ScenarioComponents,
    runtime: RuntimeConfig,
    resolved_runtime: ResolvedRuntime | None = None,
    horizon: int,
    base_seed: int,
    observation: ObservationConstructionConfig,
    action_decoder: ActionConfig,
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
    env: InventoryTorchRLEnv,
    *,
    training: PPOTrainingParams,
) -> EnvBase | TransformedEnv:
    """Wrap an inventory TorchRL env in its policy and training transforms."""
    from torchrl.envs import TransformedEnv
    from torchrl.envs.transforms import ClipTransform, Compose

    from inventory_lab.training.normalization import RunningMeanStdTransform

    observation = env.observation_config
    transforms = []
    if observation.normalize:
        transforms.append(
            RunningMeanStdTransform(
                in_keys=["observation"],
                feature_ndim=1,
            )
        )
    if observation.clip is not None:
        transforms.append(
            ClipTransform(
                in_keys=["observation"],
                low=-float(observation.clip),
                high=float(observation.clip),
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
