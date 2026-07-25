"""Installed-wheel smoke for the public atomic policy-input boundary."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = REPOSITORY_ROOT / "inventory-lab"

EXTERNAL_ASSETS = (
    Path("configs/experiments/baseline_experiment.yaml"),
    Path("configs/runtime/compute.yaml"),
    Path("configs/demand/normal_iid.yaml"),
    Path("configs/lead_times/stochastic.yaml"),
    Path("configs/costs/baseline_costs.yaml"),
    Path("configs/policies/ss_policy.yaml"),
    Path("configs/simulator/gpu_batched.yaml"),
    Path("configs/training/ppo_small.yaml"),
    Path("configs/evaluation/monte_carlo.yaml"),
    Path("configs/tracking/mlflow.yaml"),
    Path("configs/networks/baseline_structure"),
)


def _run(*args: str, cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def _copy_package_snapshot(destination: Path) -> None:
    shutil.copy2(REPOSITORY_ROOT / "pyproject.toml", destination / "pyproject.toml")
    package_destination = destination / "inventory-lab"
    package_destination.mkdir()
    shutil.copy2(PACKAGE_ROOT / "pyproject.toml", package_destination / "pyproject.toml")
    shutil.copy2(PACKAGE_ROOT / "README.md", package_destination / "README.md")
    shutil.copytree(PACKAGE_ROOT / "src", package_destination / "src")


def _copy_external_assets(destination: Path) -> Path:
    for relative_path in EXTERNAL_ASSETS:
        source = PACKAGE_ROOT / relative_path
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)

    compute_path = destination / "configs/runtime/compute.yaml"
    compute = yaml.safe_load(compute_path.read_text())
    compute["device"] = "cpu"
    compute_path.write_text(yaml.safe_dump(compute, sort_keys=False))

    simulator_path = destination / "configs/simulator/gpu_batched.yaml"
    simulator = yaml.safe_load(simulator_path.read_text())
    simulator.update({"num_envs": 1, "episode_horizon": 1})
    simulator_path.write_text(yaml.safe_dump(simulator, sort_keys=False))

    evaluation_path = destination / "configs/evaluation/monte_carlo.yaml"
    evaluation = yaml.safe_load(evaluation_path.read_text())
    evaluation.update(
        {
            "num_episodes": 1,
            "seeds": [17],
            "warmup_steps": 0,
            "measurement_steps": 1,
        }
    )
    evaluation_path.write_text(yaml.safe_dump(evaluation, sort_keys=False))
    return destination / "configs/experiments/baseline_experiment.yaml"


@pytest.mark.smoke
def test_installed_wheel_supports_external_policy_input_orchestration(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "package-snapshot"
    snapshot.mkdir()
    _copy_package_snapshot(snapshot)
    _run("git", "init", "-q", cwd=snapshot)
    _run("git", "add", ".", cwd=snapshot)
    _run(
        "git",
        "-c",
        "user.name=Inventory Lab Test",
        "-c",
        "user.email=inventory-lab-test@example.invalid",
        "commit",
        "-q",
        "-m",
        "package snapshot",
        cwd=snapshot,
    )

    consumer_root = tmp_path / "external-consumer"
    consumer_root.mkdir()
    experiment_path = _copy_external_assets(consumer_root)

    virtualenv = tmp_path / "installed-environment"
    _run(
        sys.executable,
        "-m",
        "venv",
        "--system-site-packages",
        str(virtualenv),
        cwd=tmp_path,
    )
    virtualenv_python = virtualenv / "bin/python"
    install_env = os.environ.copy()
    install_env.update(
        {
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INDEX": "1",
            "PYTHONNOUSERSITE": "1",
        }
    )
    install_env.pop("PYTHONPATH", None)
    requirement = (
        f"inventory-lab @ git+{snapshot.resolve().as_uri()}"
        "#subdirectory=inventory-lab"
    )
    _run(
        str(virtualenv_python),
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--no-deps",
        "--no-build-isolation",
        requirement,
        cwd=consumer_root,
        env=install_env,
    )

    smoke_script = consumer_root / "run_installed_smoke.py"
    smoke_script.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations

            import sys
            from pathlib import Path

            consumer_root = Path.cwd().resolve()
            source_root = Path(sys.argv[1]).resolve()
            snapshot_root = Path(sys.argv[2]).resolve()
            sys.path[:] = [
                entry
                for entry in sys.path
                if not entry
                or not Path(entry).resolve().is_relative_to(source_root)
            ]

            import torch
            import inventory_lab
            from inventory_lab.config import load_experiment
            from inventory_lab.envs import (
                ExperimentComponents,
                load_experiment_components,
            )
            from inventory_lab.evaluation import (
                MonteCarloResult,
                run_monte_carlo_evaluation,
            )
            from inventory_lab.graph import (
                NODE_TYPE_DC,
                NODE_TYPE_RETAILER,
                NODE_TYPE_SUPPLIER,
                NODE_TYPE_WAREHOUSE,
            )
            from inventory_lab.policies import DynamicSSPolicy, build_policy
            from inventory_lab.sim import (
                CostParameters,
                ForecastMoments,
                PolicyInputProvider,
                PolicyInputs,
                SimState,
            )


            class ScaledFixedOrderProvider:
                def __init__(self, components: ExperimentComponents) -> None:
                    self._components = components

                def resolve(self, state: SimState) -> PolicyInputs:
                    components = self._components
                    batch_size = state.inventory.shape[0]
                    demand = components.demand_sampler
                    lead_time = components.lead_time_module
                    costs = components.cost_module.default_parameters
                    return PolicyInputs(
                        demand_forecast=ForecastMoments(
                            mu=demand.mu.unsqueeze(0).expand(
                                batch_size, -1, -1
                            ),
                            sigma=demand.sigma.unsqueeze(0).expand(
                                batch_size, -1, -1
                            ),
                        ),
                        lead_time_forecast=ForecastMoments(
                            mu=lead_time.mu_e.unsqueeze(0).expand(
                                batch_size, -1
                            ),
                            sigma=lead_time.sigma_e.unsqueeze(0).expand(
                                batch_size, -1
                            ),
                        ),
                        costs=CostParameters(
                            holding=costs.holding,
                            lost_sales_penalty=costs.lost_sales_penalty,
                            fixed_order=costs.fixed_order * 2.0,
                            variable_order=costs.variable_order,
                            shipping=costs.shipping,
                        ),
                    )


            environment_root = Path(sys.prefix).resolve()
            package_path = Path(inventory_lab.__file__).resolve()
            assert package_path.is_relative_to(environment_root)
            assert not package_path.is_relative_to(source_root)
            assert not package_path.is_relative_to(snapshot_root)
            assert not any(
                entry and Path(entry).resolve().is_relative_to(source_root)
                for entry in sys.path
            )

            experiment = load_experiment(
                consumer_root / "configs/experiments/baseline_experiment.yaml",
                base_dir=consumer_root,
            )
            components = load_experiment_components(experiment)
            assert isinstance(components, ExperimentComponents)
            assert components.device == "cpu"

            graph = components.graph
            assert graph.edge_src.shape == (graph.num_edges,)
            assert graph.edge_dst.shape == (graph.num_edges,)
            assert graph.node_types.shape == (graph.num_nodes,)
            assert {
                NODE_TYPE_SUPPLIER,
                NODE_TYPE_WAREHOUSE,
                NODE_TYPE_RETAILER,
            }.issubset(set(graph.node_types.tolist()))
            assert isinstance(NODE_TYPE_DC, int)

            lead_time = components.lead_time_module
            for value in (lead_time.mu_e, lead_time.sigma_e):
                assert value.shape == (graph.num_edges,)
                assert value.device.type == "cpu"
            assert isinstance(lead_time.clamp_min, int)
            assert isinstance(lead_time.clamp_max, int)
            assert lead_time.clamp_min <= int(lead_time.mu_e.min())
            assert int(lead_time.mu_e.max()) <= lead_time.clamp_max
            assert not hasattr(lead_time, "echelon_" + "indices_e")

            policy = build_policy(components.experiment.policy, graph)
            assert isinstance(policy, DynamicSSPolicy)
            metric_mask = policy.active_action_mask
            assert metric_mask.dtype == torch.bool
            assert policy.active_action_count > 0
            provider: PolicyInputProvider = ScaledFixedOrderProvider(components)
            result = run_monte_carlo_evaluation(
                components.experiment,
                policy,
                graph=graph,
                device=components.device,
                include_node_sku_records=False,
                policy_input_provider=provider,
                action_metric_mask=metric_mask,
            )
            assert isinstance(result, MonteCarloResult)
            expected_indices = metric_mask.nonzero(as_tuple=False).flatten().tolist()
            assert result.metadata["action_metric_scope"] == "explicit"
            assert result.metadata["action_metric_count"] == len(expected_indices)
            assert result.metadata["action_metric_indices"] == expected_indices
            assert len(result.rollout_results) == 1
            assert result.episode_records[0]["demand_seed"] >= 0
            assert result.episode_records[0]["actual_lead_time_seed"] >= 0
            """
        )
    )
    smoke_env = install_env.copy()
    smoke_env.pop("PYTHONPATH", None)
    _run(
        str(virtualenv_python),
        str(smoke_script),
        str(REPOSITORY_ROOT),
        str(snapshot),
        cwd=consumer_root,
        env=smoke_env,
    )

    assert experiment_path.is_file()
