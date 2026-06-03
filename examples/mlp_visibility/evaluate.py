"""Evaluate a visibility-constrained MLP checkpoint."""

from __future__ import annotations

import argparse

import torch
from policy import VisibilityConstrainedMLPPolicy

from inventory_lab.config.experiment import load_experiment
from inventory_lab.distributed import barrier, init_distributed
from inventory_lab.envs import make_vec_env
from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
from inventory_lab.evaluation.reporting import print_summary_table, save_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--device")
    parser.add_argument("--trajectories", action="store_true")
    args = parser.parse_args()

    experiment = load_experiment(args.experiment)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    train_config = checkpoint.get("train_config", {})

    # Ranks split trajectories when launched under torchrun; rank 0 prints and
    # persists the combined evaluation result.
    dist_info = init_distributed(args.device or experiment.simulator.device)
    device = f"cuda:{dist_info.local_rank}" if dist_info.is_distributed else args.device

    sim_cfg = experiment.simulator
    if dist_info.is_distributed and sim_cfg.num_envs % dist_info.world_size != 0:
        raise ValueError(
            "simulator.num_envs must be divisible by WORLD_SIZE for distributed evaluation."
        )
    num_envs = (
        sim_cfg.num_envs // dist_info.world_size if dist_info.is_distributed else sim_cfg.num_envs
    )

    # Build the env surface, then load the trained policy for that env.
    env = make_vec_env(
        experiment=args.experiment,
        num_envs=num_envs,
        device=device,
        seed=experiment.metadata.seed,
        action_scale=float(train_config.get("action_scale", experiment.training.action.scale)),
        action_round_to_int=bool(
            train_config.get("round_actions", experiment.training.action.round_to_int)
        ),
    )
    try:
        policy = VisibilityConstrainedMLPPolicy.load(
            checkpoint,
            env=env,
        )

        result = run_monte_carlo_evaluation(
            env.experiment,
            policy=policy,
            store_trajectories=args.trajectories,
            graph=env.graph,
            device=str(env.device),
            num_envs_override=num_envs,
            dist_info=dist_info,
        )
        if dist_info.rank == 0:
            print_summary_table(result)
            run_dir = save_results(result, output_dir=args.output_dir)
            if run_dir is not None:
                print(f"saved={run_dir}")
        barrier()
    finally:
        env.close()


if __name__ == "__main__":
    main()
