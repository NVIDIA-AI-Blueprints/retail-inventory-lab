"""Multi-GPU PPO/DDP smoke tests."""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

BASELINE_CSV_DIR = Path(__file__).parent.parent / "configs" / "networks" / "baseline_structure"
CONFIGS_DIR = Path(__file__).parent.parent / "configs"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _ddp_worker(rank: int, world_size: int, port: int, output_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    from inventory_lab.config.cost import CostConfig
    from inventory_lab.config.demand import DemandConfig
    from inventory_lab.config.lead_time import LeadTimeConfig
    from inventory_lab.distributed import SEED_STRIDE, cleanup, init_distributed
    from inventory_lab.envs.vec_env import InventoryVecEnv
    from inventory_lab.graph.compiler import compile_graph
    from inventory_lab.policies.mlp_policy import MLPPolicy
    from inventory_lab.sim.costs import CostModule
    from inventory_lab.sim.demand import DemandSampler
    from inventory_lab.sim.lead_time import LeadTimeModule
    from inventory_lab.training.ppo import PPOConfig, PPOTrainer

    dist_info = init_distributed("cuda:0")
    device = f"cuda:{rank}"
    out = Path(output_dir)
    global_num_envs = 4
    per_rank_envs = global_num_envs // world_size
    rollout_length = 4
    global_steps_per_rollout = global_num_envs * rollout_length
    rank_seed = 123 + rank * SEED_STRIDE

    try:
        graph = compile_graph(BASELINE_CSV_DIR, device=device)
        cost_cfg = CostConfig.model_validate(
            _load_yaml(CONFIGS_DIR / "costs" / "baseline_costs.yaml")
        )
        demand_cfg = DemandConfig.model_validate(
            _load_yaml(CONFIGS_DIR / "demand" / "normal_iid.yaml")
        )
        lead_cfg = LeadTimeConfig.model_validate(
            _load_yaml(CONFIGS_DIR / "lead_times" / "fixed.yaml")
        )
        env = InventoryVecEnv(
            num_envs=per_rank_envs,
            episode_length=5,
            graph=graph,
            cost_module=CostModule(cost_cfg, graph, device=device),
            demand_sampler=DemandSampler(demand_cfg, graph, device=device),
            lead_time_module=LeadTimeModule(lead_cfg, graph, device=device),
            device=device,
            seed=rank_seed,
        )
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        assert obs_shape is not None and act_shape is not None

        torch.manual_seed(123)
        policy = MLPPolicy(
            obs_dim=obs_shape[-1],
            action_dim=act_shape[-1],
            hidden_sizes=(32, 32),
        ).to(device)
        cfg = PPOConfig(
            total_steps=global_steps_per_rollout * 2,
            rollout_length=rollout_length,
            minibatch_size=4,
            update_epochs=1,
            normalize_rewards=True,
            normalize_observations=True,
            lr=1e-3,
            device=device,
            checkpoint_dir=str(out),
            checkpoint_every_updates=1,
            log_every_updates=1,
            seed=rank_seed,
        )
        trainer = PPOTrainer(
            env=env,
            policy=policy,
            config=cfg,
            dist_info=dist_info,
        )

        metrics = trainer.train()
        ckpt_path = out / "checkpoint_000002.pt"
        data = trainer.load_checkpoint(ckpt_path)
        trainer.config.total_steps = global_steps_per_rollout * 3
        resumed = trainer.train(
            resume_update=int(data["update_step"]),
            resume_env_steps=int(data["env_steps"]),
        )

        flat_params = torch.cat(
            [p.detach().flatten().cpu() for p in trainer._raw_policy.parameters()]
        )
        result = {
            "rank": rank,
            "loss": metrics.update_metrics[-1]["policy_loss"],
            "resume_loss": resumed.update_metrics[-1]["policy_loss"],
            "params": flat_params,
            "loaded_update": int(data["update_step"]),
            "loaded_env_steps": int(data["env_steps"]),
        }
        torch.save(result, out / f"rank_{rank}.pt")
    finally:
        cleanup()


@pytest.mark.gpu
@pytest.mark.multi_gpu
def test_two_rank_ddp_ppo_checkpoint_resume(tmp_path: Path) -> None:
    """Two ranks train, checkpoint, load, and resume with synchronized values."""
    if torch.cuda.device_count() < 2:
        pytest.skip("at least two CUDA GPUs required")

    port = _free_port()
    torch.multiprocessing.spawn(
        _ddp_worker,
        args=(2, port, str(tmp_path)),
        nprocs=2,
        join=True,
    )

    results = [
        torch.load(tmp_path / f"rank_{rank}.pt", weights_only=False)
        for rank in range(2)
    ]
    assert (tmp_path / "checkpoint_000002.pt").exists()
    assert results[0]["loaded_update"] == 2
    assert results[1]["loaded_update"] == 2
    assert results[0]["loaded_env_steps"] == results[1]["loaded_env_steps"]
    assert results[0]["loss"] == pytest.approx(results[1]["loss"], abs=1e-6)
    assert results[0]["resume_loss"] == pytest.approx(
        results[1]["resume_loss"], abs=1e-6
    )
    assert torch.allclose(results[0]["params"], results[1]["params"], atol=1e-6)
