"""Trained-policy evaluation produces dashboard-ready artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inventory_lab.config.experiment import load_experiment
from inventory_lab.dashboard.data_loader import load_artifacts
from inventory_lab.evaluation.monte_carlo import episode_records_from_kpi_batch_row
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies.mlp_policy import MLPPolicy, MLPRolloutPolicy

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_YAML = REPO_ROOT / "tests/fixtures/experiment_eval_trained_policy.yaml"


@pytest.fixture
def fresh_policy_checkpoint(tmp_path: Path, device: str) -> Path:
    """Untrained MLP checkpoint matching the smoke experiment shapes."""
    config = load_experiment(EXPERIMENT_YAML, base_dir=REPO_ROOT)
    dev = torch.device(device)
    graph = compile_graph(config.network, device=str(dev))
    from inventory_lab.envs.observations import ObservationConfig, compute_obs_dim

    obs_config = ObservationConfig(episode_length=config.simulator.episode_horizon)
    od = compute_obs_dim(graph, obs_config)
    pcfg = config.training.policy
    policy = MLPPolicy(
        obs_dim=od,
        action_dim=graph.num_actions,
        hidden_sizes=pcfg.hidden_sizes,
        activation=pcfg.activation,
    ).to(dev)
    ckpt_path = tmp_path / "policy.pt"
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "update_step": 0,
            "env_steps": 0,
        },
        ckpt_path,
    )
    return ckpt_path


def test_episode_records_from_kpi_batch_row_smoke(device: str) -> None:
    """One KPI batch row yields flat + node-SKU records."""
    config = load_experiment(EXPERIMENT_YAML, base_dir=REPO_ROOT)
    dev = torch.device(device)
    graph = compile_graph(config.network, device=str(dev))
    n_ret = int(graph.retailer_mask.sum().item())
    k = graph.num_skus
    b = 2
    kpis = {
        "fill_rate": torch.ones(b, device=dev) * 0.5,
        "fill_rate_by_node_sku": torch.ones(b, n_ret, k, device=dev) * 0.5,
        "stockout_rate_by_node_sku": torch.zeros(b, n_ret, k, device=dev),
        "cumulative_lost_sales_by_node_sku": torch.zeros(b, n_ret, k, device=dev),
        "cumulative_demand_by_node_sku": torch.ones(b, n_ret, k, device=dev),
        "service_level": torch.ones(b, device=dev) * 0.9,
        "total_cost": torch.arange(b, dtype=torch.float32, device=dev),
        "holding_cost": torch.zeros(b, device=dev),
        "lost_sales_cost": torch.zeros(b, device=dev),
        "fixed_cost": torch.zeros(b, device=dev),
        "variable_cost": torch.zeros(b, device=dev),
        "shipping_cost": torch.zeros(b, device=dev),
        "working_capital_proxy": torch.zeros(b, device=dev),
        "inventory_turns": torch.ones(b, device=dev),
        "var_95": torch.tensor(1.0, device=dev),
        "cvar_95": torch.tensor(1.0, device=dev),
    }
    flat, node_sku = episode_records_from_kpi_batch_row(
        kpis, 0, 0, 7, 99, graph
    )
    assert flat["total_cost"] == 0.0
    assert flat["master_seed"] == 7.0
    assert flat["episode_seed"] == 99.0
    assert len(node_sku) > 0


def test_mlp_rollout_policy_adapter(device: str) -> None:
    """MLPRolloutPolicy satisfies Policy protocol: returns (B, |F|) non-negative."""
    from inventory_lab.envs.observations import ObservationConfig
    from inventory_lab.sim.state import SimState

    config = load_experiment(EXPERIMENT_YAML, base_dir=REPO_ROOT)
    dev = torch.device(device)
    graph = compile_graph(config.network, device=str(dev))

    from inventory_lab.envs.observations import compute_obs_dim
    from inventory_lab.sim.lead_time import LeadTimeModule

    obs_config = ObservationConfig(episode_length=config.simulator.episode_horizon)
    od = compute_obs_dim(graph, obs_config)

    pcfg = config.training.policy
    policy = MLPPolicy(
        obs_dim=od,
        action_dim=graph.num_actions,
        hidden_sizes=pcfg.hidden_sizes,
        activation=pcfg.activation,
    ).to(dev)
    policy.eval()

    lt_module = LeadTimeModule(config.lead_time, graph, device=str(dev))
    B = 4
    state = SimState.zeros(B, graph, lt_module.L_max, dev)

    adapter = MLPRolloutPolicy(
        policy=policy,
        graph=graph,
        obs_config=obs_config,
    )

    actions = adapter(state)
    assert actions.shape == (B, graph.num_actions)
    assert actions.device == dev
    assert (actions >= 0).all(), "Actions must be non-negative after decode"


def test_run_evaluate_writes_artifacts_loadable_by_dashboard(
    tmp_path: Path,
    fresh_policy_checkpoint: Path,
) -> None:
    from inventory_lab.run import run_evaluate

    out_root = tmp_path / "eval_out"
    result = run_evaluate(
        EXPERIMENT_YAML,
        checkpoint=fresh_policy_checkpoint,
        output_dir=out_root,
    )
    assert len(result.episode_records) == 16
    assert len(result.rollout_results) > 0
    run_dirs = sorted(
        (out_root / "eval_trained_policy_smoke").iterdir(),
        key=lambda p: p.name,
    )
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    for name in ("summary.json", "episodes.parquet", "node_sku_kpis.parquet"):
        assert (run_dir / name).is_file(), f"missing {name}"
    data = load_artifacts(run_dir)
    assert len(data.episodes) == 16
    assert not data.node_sku_kpis.empty


def test_run_evaluate_with_trajectories(
    tmp_path: Path,
    fresh_policy_checkpoint: Path,
) -> None:
    """Trajectory capture works through the adapter path."""
    from inventory_lab.run import run_evaluate

    out_root = tmp_path / "eval_traj"
    result = run_evaluate(
        EXPERIMENT_YAML,
        checkpoint=fresh_policy_checkpoint,
        output_dir=out_root,
        store_trajectories=True,
    )
    assert len(result.rollout_results) > 0
    # At least one rollout result should have trajectory data
    has_traj = any(rr.trajectories is not None for rr in result.rollout_results)
    assert has_traj, "Expected trajectory data in rollout results"

    # Verify trajectory files were written
    run_dirs = sorted(
        (out_root / "eval_trained_policy_smoke").iterdir(),
        key=lambda p: p.name,
    )
    traj_dir = run_dirs[0] / "trajectories"
    assert traj_dir.is_dir(), "trajectories/ directory should exist"
    for key in ("inventory", "demand", "lost_sales", "costs", "actions"):
        assert (traj_dir / f"{key}.pt").is_file(), f"missing {key}.pt"

    # Verify dashboard data loader sees trajectories
    data = load_artifacts(run_dirs[0])
    assert data.has_trajectories
