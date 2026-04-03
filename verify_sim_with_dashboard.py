"""Run (s,S) simulation rollouts and launch the KPI dashboard.

This script provides a single command to:
1) load an experiment config,
2) run Monte Carlo rollouts with the baseline (s,S) policy,
3) save dashboard-compatible artifacts,
4) optionally launch the dashboard for the produced run directory.

Process model
-------------
- Simulation/artifact generation runs in this process.
- When launch is enabled, the dashboard starts in a separate subprocess
  (`python -m inventory_lab.dashboard.app <run_dir> ...`).
- The parent process then exits, allowing simulation resources (including
  CUDA allocator state) to be released independently of the web UI process.
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from inventory_lab.config.evaluation import EvaluationConfig
from inventory_lab.config.experiment import ExperimentConfig, load_experiment
from inventory_lab.config.simulator import SimulatorConfig
from inventory_lab.dashboard.data_loader import load_artifacts
from inventory_lab.evaluation import run_monte_carlo_evaluation, save_results

_LOG = logging.getLogger(__name__)

_DEFAULT_EXPERIMENT = "configs/experiments/baseline_experiment.yaml"
_DEFAULT_PORT = 8050
_DEFAULT_QUICK_EPISODES = 128
_DEFAULT_QUICK_ENVS = 64
_DEFAULT_QUICK_HORIZON = 30


def _repo_root() -> Path:
    """Return repository root (directory containing this script)."""
    return Path(__file__).resolve().parent


def _resolve_path(path_str: str, repo_root: Path) -> Path:
    """Resolve path relative to repo root when not absolute."""
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return p
    return (repo_root / p).resolve()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run baseline (s,S) rollouts, write dashboard artifacts, "
            "and optionally launch the dashboard."
        )
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=_DEFAULT_EXPERIMENT,
        help=f"Experiment YAML path (default: {_DEFAULT_EXPERIMENT})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Root output directory where run artifacts will be written.",
    )
    parser.add_argument(
        "--store-trajectories",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Store per-step trajectories in artifacts "
            "(default: true; use --no-store-trajectories to disable)."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_DEFAULT_PORT,
        help=f"Dashboard port (default: {_DEFAULT_PORT})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run dashboard in debug mode.",
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="Generate and validate artifacts without launching dashboard.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use fast in-memory overrides for development iterations.",
    )
    parser.add_argument(
        "--quick-num-episodes",
        type=int,
        default=_DEFAULT_QUICK_EPISODES,
        help=f"Quick mode: number of episodes (default: {_DEFAULT_QUICK_EPISODES}).",
    )
    parser.add_argument(
        "--quick-num-envs",
        type=int,
        default=_DEFAULT_QUICK_ENVS,
        help=f"Quick mode: parallel env count (default: {_DEFAULT_QUICK_ENVS}).",
    )
    parser.add_argument(
        "--quick-episode-horizon",
        type=int,
        default=_DEFAULT_QUICK_HORIZON,
        help=f"Quick mode: episode horizon (default: {_DEFAULT_QUICK_HORIZON}).",
    )
    return parser


def _apply_quick_overrides(
    config: ExperimentConfig,
    num_episodes: int,
    num_envs: int,
    episode_horizon: int,
) -> ExperimentConfig:
    """Return config copy with lighter simulator/evaluation settings."""
    sim_dict = config.simulator.model_dump()
    sim_dict["num_envs"] = num_envs
    sim_dict["episode_horizon"] = episode_horizon
    quick_sim = SimulatorConfig(**sim_dict)

    eval_dict = config.evaluation.model_dump()
    eval_dict["num_episodes"] = num_episodes
    seeds = list(eval_dict["seeds"])
    target_seed_count = max(1, min(3, num_episodes))
    if len(seeds) > target_seed_count:
        eval_dict["seeds"] = seeds[:target_seed_count]
    quick_eval = EvaluationConfig(**eval_dict)

    return config.model_copy(
        update={
            "simulator": quick_sim,
            "evaluation": quick_eval,
        }
    )


def _kill_existing_on_port(port: int) -> None:
    """Kill inventory-lab dashboard processes listening on the given port.

    Only terminates processes whose command line contains
    ``inventory_lab.dashboard.app`` to avoid killing unrelated services.
    """
    result = subprocess.run(
        ["lsof", "-ti", f":{port}"],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return
    for pid_str in result.stdout.strip().split("\n"):
        try:
            pid = int(pid_str.strip())
        except ValueError:
            continue
        # Only kill processes that belong to the inventory-lab dashboard
        try:
            cmdline_path = Path(f"/proc/{pid}/cmdline")
            if cmdline_path.exists():
                cmdline = cmdline_path.read_bytes().decode("utf-8", errors="replace")
                if "inventory_lab.dashboard.app" not in cmdline:
                    _LOG.warning(
                        "Port %d held by pid=%d which is not an inventory-lab "
                        "dashboard process — skipping (use manual kill if needed)",
                        port, pid,
                    )
                    continue
        except OSError:
            # Process may have exited between lsof and our check
            continue
        _LOG.info("Killing existing dashboard on port %d (pid=%d)", port, pid)
        os.kill(pid, signal.SIGTERM)
    time.sleep(0.5)


def _dashboard_subprocess_cmd(run_dir: Path, port: int, debug: bool) -> list[str]:
    """Build dashboard subprocess command."""
    cmd = [
        sys.executable,
        "-m",
        "inventory_lab.dashboard.app",
        str(run_dir),
        "--port",
        str(port),
    ]
    if debug:
        cmd.append("--debug")
    return cmd


def run(argv: Sequence[str] | None = None) -> Path:
    """Execute verification workflow and return generated run directory."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO)
    repo_root = _repo_root()
    experiment_path = _resolve_path(args.experiment, repo_root)
    output_dir = _resolve_path(args.output_dir, repo_root)

    _LOG.info("Loading experiment config: %s", experiment_path)
    config = load_experiment(experiment_path, base_dir=repo_root)

    if args.quick:
        _LOG.info(
            "Applying quick overrides: episodes=%d, envs=%d, horizon=%d",
            args.quick_num_episodes,
            args.quick_num_envs,
            args.quick_episode_horizon,
        )
        config = _apply_quick_overrides(
            config=config,
            num_episodes=args.quick_num_episodes,
            num_envs=args.quick_num_envs,
            episode_horizon=args.quick_episode_horizon,
        )

    _LOG.info("Running Monte Carlo evaluation (store_trajectories=%s)", args.store_trajectories)
    result = run_monte_carlo_evaluation(
        config,
        store_trajectories=args.store_trajectories,
    )

    _LOG.info("Saving artifacts to output root: %s", output_dir)
    run_dir = save_results(result, output_dir=output_dir)
    if run_dir is None:
        raise RuntimeError(
            "Evaluation artifacts were not saved. "
            "Pass --output-dir and ensure it is writable."
        )

    # Validate artifact schema before launching dashboard.
    load_artifacts(run_dir)
    dashboard_cmd = f'python -m inventory_lab.dashboard.app "{run_dir}" --port {args.port}'
    if args.debug:
        dashboard_cmd += " --debug"
    print(f"Artifacts saved to: {run_dir}")
    print(f"Dashboard command: {dashboard_cmd}")

    if args.no_launch:
        return run_dir

    _kill_existing_on_port(args.port)
    _LOG.info("Launching dashboard in separate process on port %d", args.port)
    cmd = _dashboard_subprocess_cmd(run_dir, args.port, args.debug)
    dashboard_proc = subprocess.Popen(cmd, cwd=str(repo_root))
    print(
        "Dashboard launched in separate process "
        f"(pid={dashboard_proc.pid}): {' '.join(shlex.quote(part) for part in cmd)}"
    )
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
