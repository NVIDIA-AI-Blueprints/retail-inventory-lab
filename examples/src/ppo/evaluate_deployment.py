# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare frozen PPO deployment rules with compact native development evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from inventory_lab.config import RuntimeConfig, load_scenario_components
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.sim import SimState

from common.evaluation import evaluation_provenance, read_protocol, sha256, write_json
from common.gated_mlp_policy.policy import GatedPolicy
from common.policy_bundle import validate_policy_bundle_for_scenario
from common.verify import native_path, validate_counters
from ppo.deployment import DEPLOYMENT_MODES, DeploymentPolicy
from ppo.deployment_bundle import load_deployment_bundle


class _GroupedPolicy:
    """Reset independent policy RNGs at original native episode-pair boundaries."""

    def __init__(
        self,
        policy: DeploymentPolicy,
        labels: list[int],
        horizon: int,
        control: Path | None,
    ) -> None:
        """Keep explicit group metadata outside policy-visible features."""
        self.policy = policy
        self.labels = labels
        self.horizon = horizon
        self.calls = 0
        self.hashes: list[str] = []
        self.digest = hashlib.sha256()
        self.control = None
        if control is not None:
            self.control = torch.load(
                native_path(control) / "trajectories/actions.pt",
                mmap=True,
                weights_only=True,
            )

    def __call__(self, state: SimState) -> torch.Tensor:
        """Return the candidate action and optionally verify original actions."""
        group, day = divmod(self.calls, self.horizon)
        start = group * 2
        if day == 0:
            if group:
                self.hashes.append(self.digest.hexdigest())
            self.digest = hashlib.sha256()
            self.policy.reset_group(self.labels[start : start + 2])
        action = self.policy(state)
        if not bool(torch.isfinite(action).all() & (action >= 0).all()):
            raise ValueError("Invalid candidate action")
        if self.control is not None and not torch.equal(
            action, self.control[start : start + 2, day]
        ):
            raise ValueError(
                f"Deterministic control differs at group {group}, day {day}"
            )
        self.digest.update(action.detach().cpu().contiguous().numpy().tobytes())
        self.calls += 1
        return action


def _tensor_hash(tensor: torch.Tensor) -> str:
    """Hash logical CPU tensor bytes with shape and dtype metadata."""
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _compare(
    reference: Path,
    episodes: pd.DataFrame,
    windows: dict[str, torch.Tensor],
    pair_axes: dict[str, list[int]],
) -> dict[str, object]:
    """Compare native episode KPIs and supplemental pair/window diagnostics."""
    count = len(episodes)
    ref = pd.read_parquet(native_path(reference) / "episodes.parquet").iloc[:count]
    if not (ref.master_seed.to_numpy() == episodes.master_seed.to_numpy()).all():
        raise ValueError("Reference episode labels differ")
    delta = episodes.total_cost.to_numpy() - ref.total_cost.to_numpy()
    margin = 1.96 * float(delta.std(ddof=1)) / math.sqrt(count)
    result: dict[str, object] = {
        "cost_change_fraction": float(
            episodes.total_cost.mean() / ref.total_cost.mean() - 1
        ),
        "paired_cost_difference": float(delta.mean()),
        "paired_cost_difference_approx_95ci": [
            float(delta.mean() - margin),
            float(delta.mean() + margin),
        ],
        "fill_delta_pp": float(
            100 * (episodes.fill_rate.mean() - ref.fill_rate.mean())
        ),
        "service_delta_pp": float(
            100 * (episodes.service_level.mean() - ref.service_level.mean())
        ),
    }
    frame = pd.read_parquet(reference / "demanded_pair_windows.parquet")
    frame = frame[frame.episode_id < count]
    for index, window in enumerate(("measurement", "late")):
        native_pairs = (
            frame[frame.window == window]
            .groupby(["node_idx", "sku_id"])[["fill_rate", "service_level"]]
            .mean()
            .sort_index()
        )
        expected_pairs = pd.MultiIndex.from_product(
            [pair_axes["retailer_node_indices"], pair_axes["sku_ids_by_index"]],
            names=["node_idx", "sku_id"],
        )
        if not native_pairs.index.equals(expected_pairs):
            raise ValueError("Reference pair coverage/order differs from native axes")
        fill = windows["fill"][index]
        pair_mean = fill.nanmean(0).flatten()
        reference_fill = torch.tensor(
            native_pairs.fill_rate.to_numpy(), dtype=torch.float64
        )
        pair_delta = 100 * (pair_mean.double() - reference_fill)
        episode_fill = 1 - windows["lost"][index].sum((1, 2)) / windows["demand"][
            index
        ].sum((1, 2))
        episode_service = windows["service"][index].mean((1, 2))
        if window == "late":
            # Reference aggregate fill is demand-weighted within each episode.
            ref_windows = frame[frame.window == window]
            sums = ref_windows.groupby("episode_id")[["demand", "lost_sales"]].sum()
            ref_fill = (1 - sums.lost_sales / sums.demand).mean()
            ref_service = ref_windows.groupby("episode_id").service_level.mean().mean()
            result["late_fill_delta_pp"] = float(100 * (episode_fill.mean() - ref_fill))
            result["late_service_delta_pp"] = float(
                100 * (episode_service.mean() - ref_service)
            )
        result[window] = {
            "minimum_pair_mean_fill": float(pair_mean.min()),
            "zero_pair_mean_fill_count": int((pair_mean == 0).sum()),
            "pair_fill_delta_pp_min": float(pair_delta.min()),
            "pairs_over_5pp_fill_loss": int((pair_delta < -5).sum()),
            "pair_mean_fill_quantiles": torch.quantile(
                pair_mean.double(),
                torch.tensor([0.0, 0.01, 0.05, 0.5], dtype=torch.float64),
            ).tolist(),
            "episode_pair_zero_fill_count": int((fill == 0).sum()),
        }
    result["qualified"] = bool(
        result["cost_change_fraction"] <= -0.05
        and min(
            result[key]
            for key in (
                "fill_delta_pp",
                "service_delta_pp",
                "late_fill_delta_pp",
                "late_service_delta_pp",
            )
        )
        >= -0.5
        and all(
            result[window]["minimum_pair_mean_fill"] >= 0.9
            and result[window]["pair_fill_delta_pp_min"] >= -5
            and result[window]["zero_pair_mean_fill_count"] == 0
            for window in ("measurement", "late")
        )
    )
    return result


def main() -> None:
    """Run an explicitly seeded deployment ablation with native evaluation APIs."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=Path("configs/evaluation/retail2000_restart_development.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=DEPLOYMENT_MODES,
    )
    parser.add_argument("--action-seed", type=int, default=314159)
    parser.add_argument("--upstream-threshold", type=float)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    if args.bundle is not None and (
        args.mode is not None or args.upstream_threshold is not None
    ):
        parser.error("--bundle cannot override stored mode or upstream threshold")
    if args.checkpoint is not None and args.mode is None:
        parser.error("--checkpoint requires --mode")
    if args.control is not None and args.mode != "deterministic":
        parser.error("--control only applies to deterministic replay")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = read_protocol(args.evaluation)
    data = protocol.model_dump(mode="json")
    if args.episodes is not None:
        if (
            args.episodes % 2
            or args.episodes < 2
            or args.episodes > protocol.num_episodes
        ):
            parser.error(
                "--episodes must preserve complete pairs from the declared protocol"
            )
        data["num_episodes"] = args.episodes
        data["episode_seeds"] = data["episode_seeds"][: args.episodes]
    if args.smoke:
        data.update(warmup_steps=0, measurement_steps=8)
    protocol = type(protocol).model_validate(data)
    horizon = protocol.warmup_steps + protocol.measurement_steps
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=Path("configs/scenarios"), device="cpu"
    )
    checkpoint = args.checkpoint if args.bundle is None else args.bundle / "policy.pt"
    validate_policy_bundle_for_scenario(checkpoint, scenario_components=components)
    if args.bundle is not None:
        deployment = load_deployment_bundle(args.bundle, action_seed=args.action_seed)
    else:
        model = GatedPolicy.from_checkpoint(checkpoint).model
        deployment = DeploymentPolicy(
            model,
            mode=args.mode,
            action_seed=args.action_seed,
            upstream_threshold=(
                0.5 if args.upstream_threshold is None else args.upstream_threshold
            ),
        )
    policy = _GroupedPolicy(deployment, protocol.episode_seeds, horizon, args.control)
    runtime = RuntimeConfig(device="cpu", num_envs=2, world_size=1)
    identity = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "mode": deployment.mode,
        "action_seed": deployment.action_seed,
        "upstream_threshold": deployment.upstream_threshold,
    }
    input_paths = (checkpoint, args.evaluation)
    if args.bundle is not None:
        manifest_path = args.bundle / "deployment.json"
        identity["deployment_manifest_sha256"] = sha256(manifest_path)
        input_paths += (manifest_path,)
    provenance = evaluation_provenance(runtime, identity, input_paths)
    write_json(args.output / "provenance.json", provenance)
    graph = components.graph
    pair_axes = {
        "retailer_node_indices": graph.retailer_indices.tolist(),
        "sku_ids_by_index": sorted(graph.sku_id_to_idx, key=graph.sku_id_to_idx.get),
    }
    write_json(args.output / "pair-axes.json", pair_axes)
    write_json(args.output / "protocol.json", protocol.model_dump(mode="json"))
    ref_handoff = json.loads((args.reference / "handoff.json").read_text())
    revision = (
        (provenance["inventory_lab_direct_url"] or {})
        .get("vcs_info", {})
        .get("commit_id")
    )
    if revision != ref_handoff["inventory_lab_revision"]:
        raise ValueError("Reference Inventory Lab revision differs")
    expected_labels = ref_handoff["protocol"]["episode_seeds"][: protocol.num_episodes]
    if protocol.episode_seeds != expected_labels or ref_handoff[
        "runtime"
    ] != runtime.model_dump(mode="json"):
        raise ValueError("Reference runtime or ordered episode prefix differs")
    if not args.smoke and any(
        data[key] != ref_handoff["protocol"][key]
        for key in ("warmup_steps", "measurement_steps")
    ):
        raise ValueError("Reference measurement windows differ")
    started = time.monotonic()
    with torch.no_grad():
        result = run_scenario_evaluation(
            scenario_components=components,
            policy=policy,
            runtime=runtime,
            evaluation_protocol=protocol,
            horizon=horizon,
            store_trajectories=True,
            trajectory_fields=("demand", "lost_sales", "costs", "lead_times"),
            retain_rollout_results=True,
            include_node_sku_records=False,
        )
    if len(result.episode_records) != protocol.num_episodes:
        raise ValueError("Incomplete native episode records")
    if [
        int(row["master_seed"]) for row in result.episode_records
    ] != protocol.episode_seeds:
        raise ValueError("Native episode order differs from requested labels")
    if (
        len(result.rollout_results) != protocol.num_episodes // 2
        or policy.calls != protocol.num_episodes // 2 * horizon
    ):
        raise ValueError("Incomplete native groups or policy calls")
    reference_native = native_path(args.reference)
    reference_streams = {
        name: torch.load(
            reference_native / f"trajectories/{name}.pt", mmap=True, weights_only=True
        )
        for name in ("demand", "lead_times")
    }
    ref_handoff = json.loads((args.reference / "handoff.json").read_text())
    if result.execution_identity.to_dict() != ref_handoff["execution_identity"]:
        raise ValueError("Reference execution identity differs")
    windows: dict[str, list[torch.Tensor]] = {
        key: [] for key in ("fill", "service", "demand", "lost")
    }
    counters = []
    stream_proofs = []
    for group, rollout in enumerate(result.rollout_results):
        tensors = rollout.trajectories
        if tensors is None:
            raise RuntimeError("Native trajectories were not returned")
        start = group * 2
        streams = {}
        for name in ("demand", "lead_times"):
            if not torch.equal(
                tensors[name], reference_streams[name][start : start + 2, :horizon]
            ):
                raise ValueError(f"Exogenous stream mismatch: {group} {name}")
            streams[name] = _tensor_hash(tensors[name])
        stream_proofs.append(
            {
                "episode_labels": rollout.episode_seeds,
                "hashes": streams,
                "reference_equal": True,
            }
        )
        kpis = rollout.batched_kpis
        validate_counters(kpis, protocol.measurement_steps)
        for name, key in (
            ("demand", "cumulative_demand_by_node_sku"),
            ("lost_sales", "cumulative_lost_sales_by_node_sku"),
        ):
            torch.testing.assert_close(
                tensors[name][:, protocol.warmup_steps :].sum(1),
                kpis[key],
                rtol=2e-5,
                atol=0.1,
            )
        torch.testing.assert_close(
            tensors["costs"][:, protocol.warmup_steps :].sum(1),
            kpis["cost_by_component"],
            rtol=2e-5,
            atol=0.1,
        )
        counters.append({"episode_seeds": rollout.episode_seeds, "kpis": kpis})
        values: dict[str, list[torch.Tensor]] = {key: [] for key in windows}
        for begin in (protocol.warmup_steps, max(protocol.warmup_steps, horizon - 125)):
            demand = tensors["demand"][:, begin:].sum(1)
            lost = tensors["lost_sales"][:, begin:].sum(1)
            values["demand"].append(demand)
            values["lost"].append(lost)
            values["fill"].append(torch.where(demand > 0, 1 - lost / demand, torch.nan))
            values["service"].append(
                1 - (tensors["lost_sales"][:, begin:] > 0).float().mean(1)
            )
        for key in windows:
            windows[key].append(torch.stack(values[key]))
    compact = {key: torch.cat(values, dim=1) for key, values in windows.items()}
    torch.save(compact, args.output / "pair-windows.pt")
    torch.save(counters, args.output / "native-kpis.pt")
    episodes = pd.DataFrame(result.episode_records)
    episodes.to_parquet(args.output / "episodes.parquet", index=False)
    policy.hashes.append(policy.digest.hexdigest())
    write_json(
        args.output / "stream-proof.json",
        {
            "groups": stream_proofs,
            "action_hashes": policy.hashes,
            "action_hash_contract": "SHA256 concatenated float32 [2,24000] native-order action bytes for each 425-day group (8-day smoke separately declared).",
        },
    )
    report = {
        "identity": identity,
        "native_summary": result.summary,
        "execution_identity": result.execution_identity.to_dict(),
        "episodes": len(result.episode_records),
        "evidence_level": "screening" if protocol.num_episodes < 32 else "development",
        "horizon": horizon,
        "seconds": time.monotonic() - started,
        "native_counter_reconciliation": True,
        "exogenous_streams_equal": True,
        "deterministic_actions_equal": args.control is not None,
    }
    if not args.smoke:
        report["comparison"] = _compare(args.reference, episodes, compact, pair_axes)
        if protocol.num_episodes < 32:
            report["comparison"]["screening_criteria_met"] = report["comparison"][
                "qualified"
            ]
            report["comparison"]["qualified"] = False
    write_json(args.output / "results.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
