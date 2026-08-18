"""Public environment constructors built from experiment YAMLs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from inventory_lab.config.experiment import (
    ExperimentConfig,
    load_experiment,
    validate_experiment_consistency,
)
from inventory_lab.config.runtime import (
    ResolvedRuntime,
    RuntimeConfig,
    resolve_launcher_runtime,
)
from inventory_lab.config.scenario import ScenarioComponents, load_scenario_components
from inventory_lab.config.simulator import resolve_device
from inventory_lab.config.training import ActionConfig
from inventory_lab.envs.actions import NonNegativityMethod
from inventory_lab.envs.observations import ObservationConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import PolicyInputProvider
from inventory_lab.sim.state import build_initial_inventory_fn

if TYPE_CHECKING:
    from torchrl.envs import EnvBase, TransformedEnv

    from inventory_lab.config.training import PPOTrainingParams
    from inventory_lab.envs.torchrl_env import InventoryTorchRLEnv
    from inventory_lab.envs.vec_env import InventoryVecEnv

_COMMON_ENV_FACTORY_ARG_NAMES = (
    "experiment",
    "num_envs",
    "episode_length",
    "device",
    "seed",
    "obs_config",
    "policy_input_provider",
    "action_method",
    "action_scale",
    "action_round_to_int",
)
_TORCHRL_ENV_FACTORY_ARG_NAMES = (
    *_COMMON_ENV_FACTORY_ARG_NAMES,
    "include_kpis",
    "run_type_checks",
)
OBSERVATION_NORMALIZATION_SCALE = 1_000.0


@dataclass(frozen=True)
class ExperimentComponents:
    """Resolved components shared by inventory experiment consumers."""

    experiment_path: Path | None
    experiment: ExperimentConfig
    graph: CompiledGraph
    cost_module: CostModule
    demand_sampler: DemandSampler
    lead_time_module: LeadTimeModule
    initial_inventory_fn: Any | None
    device: str


def load_experiment_components(
    experiment: str | Path | ExperimentConfig,
    *,
    device: str | None = None,
) -> ExperimentComponents:
    """Resolve an experiment into one authoritative simulator assembly."""
    if isinstance(experiment, ExperimentConfig):
        experiment_path = None
        experiment_config = experiment
    else:
        experiment_path = Path(experiment)
        experiment_config = load_experiment(experiment_path)

    resolved_device = device or experiment_config.simulator.device
    if resolved_device is None:
        raise ValueError(f"Experiment {experiment_path} did not resolve a simulator device.")
    if resolved_device.startswith("cuda"):
        resolved_device = resolve_device(resolved_device)

    if resolved_device != experiment_config.simulator.device:
        simulator = experiment_config.simulator.model_copy(update={"device": resolved_device})
        experiment_config = experiment_config.model_copy(update={"simulator": simulator})

    graph = compile_graph(experiment_config.network, device=resolved_device)
    _apply_capacity_config(graph, experiment_config)
    errors = validate_experiment_consistency(experiment_config, graph)
    if errors:
        details = "\n".join(f"- {msg}" for msg in errors)
        raise ValueError(f"Experiment config is inconsistent with compiled graph:\n{details}")

    return ExperimentComponents(
        experiment_path=experiment_path,
        experiment=experiment_config,
        graph=graph,
        cost_module=CostModule(experiment_config.cost, graph, device=resolved_device),
        demand_sampler=DemandSampler(experiment_config.demand, graph, device=resolved_device),
        lead_time_module=LeadTimeModule(experiment_config.lead_time, graph, device=resolved_device),
        initial_inventory_fn=build_initial_inventory_fn(
            experiment_config.simulator,
            graph,
            resolved_device,
        ),
        device=resolved_device,
    )


def make_vec_env(
    *,
    experiment: str | Path | ExperimentConfig,
    num_envs: int | None = None,
    episode_length: int | None = None,
    device: str | None = None,
    seed: int | None = None,
    obs_config: ObservationConfig | None = None,
    policy_input_provider: PolicyInputProvider | None = None,
    action_method: NonNegativityMethod | str | None = None,
    action_scale: float | None = None,
    action_round_to_int: bool | None = None,
) -> InventoryVecEnv:
    """Create a torch-native batched inventory environment.

    This is the base public constructor surface. Adapter factories such as
    ``make_torchrl_env`` keep these common arguments in the same order and add
    adapter-specific options only after them.
    """
    from inventory_lab.envs.vec_env import InventoryVecEnv

    components = load_experiment_components(experiment, device=device)
    sim_cfg = components.experiment.simulator
    action_cfg = components.experiment.training.action
    method = action_method if action_method is not None else action_cfg.method

    return InventoryVecEnv(
        num_envs=num_envs or sim_cfg.num_envs,
        episode_length=episode_length or sim_cfg.episode_horizon,
        graph=components.graph,
        cost_module=components.cost_module,
        demand_sampler=components.demand_sampler,
        lead_time_module=components.lead_time_module,
        device=components.device,
        seed=seed if seed is not None else components.experiment.metadata.seed,
        obs_config=obs_config,
        policy_input_provider=policy_input_provider,
        action_method=NonNegativityMethod(method),
        action_scale=action_scale if action_scale is not None else action_cfg.scale,
        action_round_to_int=(
            action_round_to_int if action_round_to_int is not None else action_cfg.round_to_int
        ),
        initial_inventory_fn=components.initial_inventory_fn,
        experiment=components.experiment,
        experiment_path=components.experiment_path,
    )


def make_torchrl_env(
    *,
    experiment: str | Path | ExperimentConfig,
    num_envs: int | None = None,
    episode_length: int | None = None,
    device: str | None = None,
    seed: int | None = None,
    obs_config: ObservationConfig | None = None,
    policy_input_provider: PolicyInputProvider | None = None,
    action_method: NonNegativityMethod | str | None = None,
    action_scale: float | None = None,
    action_round_to_int: bool | None = None,
    include_kpis: bool = False,
    run_type_checks: bool = False,
) -> InventoryTorchRLEnv:
    """Create a TorchRL ``EnvBase`` adapter around ``InventoryVecEnv``.

    The simulator-construction arguments intentionally match ``make_vec_env``.
    Set ``include_kpis=True`` for Monte Carlo evaluation rollouts that need
    terminal KPI tensors in the returned TensorDict.
    """
    from inventory_lab.envs.torchrl_env import InventoryTorchRLEnv

    vec_env = make_vec_env(
        experiment=experiment,
        num_envs=num_envs,
        episode_length=episode_length,
        device=device,
        seed=seed,
        obs_config=obs_config,
        policy_input_provider=policy_input_provider,
        action_method=action_method,
        action_scale=action_scale,
        action_round_to_int=action_round_to_int,
    )
    return InventoryTorchRLEnv.from_vec_env(
        vec_env,
        seed=seed,
        include_kpis=include_kpis,
        run_type_checks=run_type_checks,
    )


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
        initial_inventory_fn=components.initial_inventory_fn,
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
        normalize_observations = bool(
            getattr(training, "normalize_observations", False)
        )
    if observation_clip is None:
        observation_clip = getattr(training, "observation_clip", None)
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


def make_training_observation_config(experiment: ExperimentConfig) -> ObservationConfig:
    """Return the observation config implied by the training config."""
    training = experiment.training.training
    if training.normalize_observations:
        return ObservationConfig(
            inventory_scale=OBSERVATION_NORMALIZATION_SCALE,
            pipeline_scale=OBSERVATION_NORMALIZATION_SCALE,
            lost_sales_scale=OBSERVATION_NORMALIZATION_SCALE,
            episode_length=experiment.simulator.episode_horizon,
        )
    return ObservationConfig(episode_length=experiment.simulator.episode_horizon)


def _apply_capacity_config(graph: CompiledGraph, experiment: ExperimentConfig) -> None:
    """Apply runtime node-capacity config to the compiled graph."""
    supplier = experiment.simulator.supplier_model
    if (
        supplier is not None
        and supplier.mode == "capacitated"
        and supplier.capacity_per_period is not None
    ):
        graph.supplier_out_cap = torch.where(
            graph.supplier_mask,
            torch.tensor(
                supplier.capacity_per_period,
                dtype=torch.float32,
                device=graph.device,
            ),
            graph.supplier_out_cap,
        )
        graph.has_finite_supplier_cap = True


__all__ = [
    "ExperimentComponents",
    "ScenarioComponents",
    "load_experiment_components",
    "load_scenario_components",
    "make_scenario_torchrl_env",
    "make_scenario_vec_env",
    "make_torchrl_env",
    "make_training_observation_config",
    "make_vec_env",
    "transform_torchrl_training_env",
]
