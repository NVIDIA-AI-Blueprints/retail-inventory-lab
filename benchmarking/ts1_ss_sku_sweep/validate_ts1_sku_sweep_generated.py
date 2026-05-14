"""Validate generated TS1 SKU sweep benchmark artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

from inventory_lab.config.experiment import load_experiment, validate_experiment_consistency
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.rollout import run_rollout
from inventory_lab.sim.state import build_initial_inventory_fn

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_ACTIONS = {50: 625, 250: 2500, 500: 4785}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--sku-counts", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollout-episodes", type=int, default=2)
    parser.add_argument("--rollout-horizon", type=int, default=2)
    parser.add_argument("--rollout-num-envs", type=int, default=2)
    args = parser.parse_args(argv)

    result = validate_generated_artifacts(
        generated_dir=args.generated_dir,
        sku_counts=args.sku_counts,
        rollout_episodes=args.rollout_episodes,
        rollout_horizon=args.rollout_horizon,
        rollout_num_envs=args.rollout_num_envs,
        command=sys.argv if argv is None else [sys.argv[0], *argv],
    )
    _write_json(args.output, result)
    return 0 if result["passed"] else 1


def validate_generated_artifacts(
    *,
    generated_dir: Path,
    sku_counts: list[int],
    rollout_episodes: int,
    rollout_horizon: int,
    rollout_num_envs: int,
    command: list[str],
) -> dict[str, Any]:
    generated_dir = generated_dir.resolve()
    variants = [
        _validate_variant(
            generated_dir,
            sku_count,
            rollout_episodes=rollout_episodes,
            rollout_horizon=rollout_horizon,
            rollout_num_envs=rollout_num_envs,
        )
        for sku_count in sku_counts
    ]
    return {
        "schema_version": "1",
        "benchmark": "ts1_ss_sku_sweep",
        "command": command,
        "git_sha": _git_output(["git", "rev-parse", "HEAD"]),
        "dirty_worktree": bool(_git_output(["git", "status", "--short"])),
        "generated_dir": str(generated_dir),
        "sku_counts": sku_counts,
        "passed": all(variant["passed"] for variant in variants),
        "variants": variants,
    }


def _validate_variant(
    generated_dir: Path,
    sku_count: int,
    *,
    rollout_episodes: int,
    rollout_horizon: int,
    rollout_num_envs: int,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    error: str | None = None
    try:
        exp = load_experiment(_experiment_path(generated_dir, sku_count), base_dir=REPO_ROOT)
        graph = compile_graph(exp.network, device="cpu")
        consistency_errors = validate_experiment_consistency(exp, graph)
        checks.append(_check("experiment_consistency", not consistency_errors, consistency_errors))
        checks.append(_check("num_nodes", graph.num_nodes == 18, graph.num_nodes))
        checks.append(_check("num_edges", graph.num_edges == 25, graph.num_edges))
        checks.append(_check("num_skus", graph.num_skus == sku_count, graph.num_skus))
        expected_actions = EXPECTED_ACTIONS.get(sku_count)
        checks.append(
            _check("num_actions", graph.num_actions == expected_actions, graph.num_actions)
        )

        serviceable = graph.serviceable_skus_by_node()
        demand_failures = []
        for node_name, node_params in exp.demand.target_nodes.items():
            per_sku = set(node_params.per_sku or {})
            if not per_sku.issubset(serviceable[node_name]):
                demand_failures.append(node_name)
        checks.append(
            _check("serviceable_demand_sku_coverage", not demand_failures, demand_failures)
        )

        policy_failures = []
        for node_name, node_params in exp.policy.parameters.items():
            per_sku = set(node_params.per_sku or {})
            if not per_sku.issubset(serviceable[node_name]):
                policy_failures.append(node_name)
        checks.append(_check("policy_sku_coverage", not policy_failures, policy_failures))

        result = _run_tiny_rollout(
            exp,
            graph,
            num_envs=rollout_num_envs,
            horizon=rollout_horizon,
            num_episodes=rollout_episodes,
        )
        checks.append(
            _check(
                "tiny_rollout",
                result["passed"],
                {
                    "num_episodes": result["num_episodes"],
                    "horizon": result["horizon"],
                    "episode_kpis": result["episode_kpis"],
                },
            )
        )
    except Exception as exc:  # pragma: no cover - exercised by failing CLI runs.
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}"

    return {
        "sku_count": sku_count,
        "variant_dir": str(generated_dir / f"k_{sku_count:03d}"),
        "expected_actions": EXPECTED_ACTIONS.get(sku_count),
        "checks": checks,
        "error": error,
        "passed": error is None and all(check["passed"] for check in checks),
    }


def _run_tiny_rollout(
    exp: Any, graph: Any, *, num_envs: int, horizon: int, num_episodes: int
) -> dict[str, Any]:
    device = "cpu"
    policy = SSPolicy(exp.policy, graph)
    cost_module = CostModule(exp.cost, graph, device=device)
    demand_sampler = DemandSampler(exp.demand, graph, device=device)
    lead_time_module = LeadTimeModule(exp.lead_time, graph, device=device)
    initial_inventory_fn = build_initial_inventory_fn(
        exp.simulator,
        graph,
        device,
        policy_config=exp.policy,
    )
    result = run_rollout(
        num_envs=num_envs,
        episode_horizon=horizon,
        device=device,
        graph=graph,
        policy=policy,
        cost_module=cost_module,
        demand_sampler=demand_sampler,
        lead_time_module=lead_time_module,
        num_episodes=num_episodes,
        seeds=list(range(num_episodes)),
        store_trajectories=False,
        initial_inventory_fn=initial_inventory_fn,
    )
    return {
        "passed": result.num_episodes == num_episodes and bool(result.episode_kpis),
        "num_episodes": result.num_episodes,
        "horizon": result.horizon,
        "episode_kpis": len(result.episode_kpis),
    }


def _check(name: str, passed: bool, observed: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "observed": observed}


def _experiment_path(generated_dir: Path, sku_count: int) -> Path:
    return (
        generated_dir
        / f"k_{sku_count:03d}"
        / "experiments"
        / f"ts1_experiment_k{sku_count:03d}.yaml"
    )


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _git_output(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            args,
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())
