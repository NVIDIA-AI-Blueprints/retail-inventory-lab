"""Tests for public environment factory API shape and component assembly."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
from inspect import Parameter, signature
from pathlib import Path
from typing import get_type_hints

import pytest
import torch

from inventory_lab.config.demand import DemandConfig
from inventory_lab.config.experiment import ExperimentConfig, load_experiment
from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime
from inventory_lab.config.simulator import SupplierModelConfig
from inventory_lab.config.training import ActionConfig
from inventory_lab.envs import (
    ExperimentComponents as ExportedExperimentComponents,
)
from inventory_lab.envs import (
    load_experiment_components as exported_load_experiment_components,
)
from inventory_lab.envs.factory import (
    _COMMON_ENV_FACTORY_ARG_NAMES,
    _TORCHRL_ENV_FACTORY_ARG_NAMES,
    ExperimentComponents,
    load_experiment_components,
    make_scenario_vec_env,
    make_torchrl_env,
    make_vec_env,
)
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def _baseline_experiment() -> ExperimentConfig:
    return load_experiment(CONFIGS_DIR / "experiments" / "baseline_experiment.yaml")


def test_env_factory_common_args_stay_identical() -> None:
    """TorchRL appends adapter args after the shared simulator factory args."""
    vec_arg_names = tuple(signature(make_vec_env).parameters)
    torchrl_arg_names = tuple(signature(make_torchrl_env).parameters)

    assert vec_arg_names == _COMMON_ENV_FACTORY_ARG_NAMES
    assert torchrl_arg_names[: len(vec_arg_names)] == vec_arg_names
    assert torchrl_arg_names == _TORCHRL_ENV_FACTORY_ARG_NAMES


def test_component_loader_is_exported_with_exact_signature() -> None:
    """The generic component loader is public without private aliases."""
    assert ExportedExperimentComponents is ExperimentComponents
    assert exported_load_experiment_components is load_experiment_components

    loader_signature = signature(load_experiment_components)
    parameters = tuple(loader_signature.parameters.values())
    hints = get_type_hints(load_experiment_components)

    assert [parameter.name for parameter in parameters] == ["experiment", "device"]
    assert parameters[0].kind is Parameter.POSITIONAL_OR_KEYWORD
    assert parameters[0].default is Parameter.empty
    assert parameters[1].kind is Parameter.KEYWORD_ONLY
    assert parameters[1].default is None
    assert hints == {
        "experiment": str | Path | ExperimentConfig,
        "device": str | None,
        "return": ExperimentComponents,
    }


def test_component_loader_returns_frozen_complete_assembly() -> None:
    """One load returns every component needed by envs and evaluators."""
    experiment = _baseline_experiment()
    components = load_experiment_components(experiment, device="cpu")

    assert [field.name for field in fields(components)] == [
        "experiment_path",
        "experiment",
        "graph",
        "cost_module",
        "demand_sampler",
        "lead_time_module",
        "initial_inventory_fn",
        "device",
    ]
    assert components.experiment_path is None
    assert components.device == "cpu"
    assert components.experiment.simulator.device == "cpu"
    assert components.graph.device == torch.device("cpu")
    assert isinstance(components.cost_module, CostModule)
    assert isinstance(components.demand_sampler, DemandSampler)
    assert isinstance(components.lead_time_module, LeadTimeModule)
    assert callable(components.initial_inventory_fn)
    with pytest.raises(FrozenInstanceError):
        components.device = "cuda:0"  # type: ignore[misc]


def test_component_loader_accepts_path_and_explicit_device_override() -> None:
    """Path loading records provenance and the override updates resolved config."""
    experiment_path = CONFIGS_DIR / "experiments" / "baseline_experiment.yaml"
    components = load_experiment_components(experiment_path, device="cpu")

    assert components.experiment_path == experiment_path
    assert components.device == "cpu"
    assert components.experiment.simulator.device == "cpu"


def test_component_loader_rejects_inconsistent_experiment() -> None:
    """Consistency validation remains part of the authoritative assembly."""
    experiment = _baseline_experiment()
    demand_data = experiment.demand.model_dump()
    demand_data["target_nodes"]["retailer_0"]["per_sku"][1004] = {
        "mean": 24.0,
        "std": 6.0,
    }
    inconsistent = experiment.model_copy(
        update={"demand": DemandConfig(**demand_data)},
    )

    with pytest.raises(ValueError, match="inconsistent with compiled graph"):
        load_experiment_components(inconsistent, device="cpu")


def test_component_loader_applies_runtime_supplier_capacity() -> None:
    """Runtime supplier capacity is applied to the returned compiled graph."""
    experiment = _baseline_experiment()
    simulator = experiment.simulator.model_copy(
        update={
            "supplier_model": SupplierModelConfig(
                mode="capacitated",
                infinite_stock=False,
                capacity_per_period=17.0,
            )
        }
    )
    capacitated = experiment.model_copy(update={"simulator": simulator})

    components = load_experiment_components(capacitated, device="cpu")

    assert components.graph.has_finite_supplier_cap is True
    assert torch.equal(
        components.graph.supplier_out_cap[components.graph.supplier_mask],
        torch.full_like(
            components.graph.supplier_out_cap[components.graph.supplier_mask],
            17.0,
        ),
    )


def test_vec_and_torchrl_factories_forward_policy_input_provider() -> None:
    pytest.importorskip("torchrl")

    class Provider:
        def resolve(self, state):
            raise AssertionError("provider should not resolve before reset")

    provider = Provider()
    experiment = _baseline_experiment()
    vec_env = make_vec_env(
        experiment=experiment,
        num_envs=2,
        device="cpu",
        policy_input_provider=provider,
    )
    torchrl_env = make_torchrl_env(
        experiment=experiment,
        num_envs=2,
        device="cpu",
        policy_input_provider=provider,
    )
    try:
        assert vec_env.policy_input_provider is provider
        assert torchrl_env.policy_input_provider is provider
        assert torchrl_env.vec_env.policy_input_provider is provider
    finally:
        vec_env.close()
        torchrl_env.close()


def test_scenario_factory_needs_no_experiment_or_training_config() -> None:
    runtime = RuntimeConfig(device="cpu", num_envs=2)
    env = make_scenario_vec_env(
        scenario="baseline",
        runtime=runtime,
        horizon=4,
        base_seed=17,
        action_decoder=ActionConfig(method="relu", scale=1.0, round_to_int=True),
    )
    try:
        assert env.experiment is None
        assert env.num_envs == 2
        assert env.episode_length == 4
        observation, _ = env.reset()
        assert observation.shape[0] == 2
    finally:
        env.close()


def test_scenario_factory_forwards_resolved_local_device_and_batch(monkeypatch) -> None:
    import inventory_lab.envs.factory as factory
    import inventory_lab.envs.vec_env as vec_env_module

    runtime = RuntimeConfig(device="cuda", num_envs=8, world_size=4)
    resolved = resolve_launcher_runtime(
        runtime,
        launcher_environment={"RANK": "2", "LOCAL_RANK": "1", "WORLD_SIZE": "4"},
    )
    captured: dict[str, object] = {}
    components = type(
        "Components",
        (),
        {
            "device": "cuda:1",
            "graph": object(),
            "cost_module": object(),
            "demand_sampler": object(),
            "lead_time_module": object(),
            "initial_inventory_fn": None,
        },
    )()

    monkeypatch.setattr(factory, "load_scenario_components", lambda *args, **kwargs: components)

    class FakeVecEnv:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(vec_env_module, "InventoryVecEnv", FakeVecEnv)
    make_scenario_vec_env(
        scenario="baseline",
        runtime=runtime,
        resolved_runtime=resolved,
        horizon=3,
        base_seed=7,
    )

    assert captured["device"] == "cuda:1"
    assert captured["num_envs"] == 2
