"""Evaluate a config-defined (s, S) policy with Monte Carlo KPI reporting."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from policy import SSPolicy

from inventory_lab.config.experiment import load_experiment
from inventory_lab.distributed import barrier, init_distributed
from inventory_lab.envs import make_vec_env
from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
from inventory_lab.evaluation.reporting import print_summary_table, save_results


@dataclass(frozen=True)
class EvalConfig:
    experiment: str
    output_dir: str | None
    device: str | None
    num_envs: int | None
    trajectories: bool


def evaluate(config: EvalConfig) -> None:
    """Run the config-defined (s, S) policy through simulator Monte Carlo."""
    experiment = load_experiment(config.experiment)
    dist_info = init_distributed(config.device or experiment.simulator.device)
    device = f"cuda:{dist_info.local_rank}" if dist_info.is_distributed else config.device

    global_num_envs = config.num_envs or experiment.simulator.num_envs
    if dist_info.is_distributed and global_num_envs % dist_info.world_size != 0:
        raise ValueError("num_envs must be divisible by WORLD_SIZE for distributed evaluation.")
    local_num_envs = (
        global_num_envs // dist_info.world_size if dist_info.is_distributed else global_num_envs
    )

    # The (s, S) policy is example-owned: build it from the config and pass it
    # explicitly to the evaluator like any other rollout policy.
    env = make_vec_env(
        experiment=config.experiment,
        num_envs=local_num_envs,
        device=device,
        seed=experiment.metadata.seed,
    )
    try:
        policy = SSPolicy(env.experiment.policy, env.graph)

        result = run_monte_carlo_evaluation(
            experiment_config=env.experiment,
            policy=policy,
            store_trajectories=config.trajectories,
            graph=env.graph,
            device=str(env.device),
            num_envs_override=local_num_envs,
            dist_info=dist_info,
            retain_rollout_results=config.trajectories,
        )
        if dist_info.rank == 0:
            print_summary_table(result)
            run_dir = save_results(result, output_dir=config.output_dir)
            if run_dir is not None:
                print(f"saved={run_dir}")
        barrier()
    finally:
        env.close()


def parse_args() -> EvalConfig:
    """Parse CLI arguments into the evaluation configuration dataclass."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--device")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--trajectories", action="store_true")
    args = parser.parse_args()
    return EvalConfig(**vars(args))


if __name__ == "__main__":
    evaluate(parse_args())
