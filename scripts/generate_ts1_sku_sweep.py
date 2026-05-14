"""Generate TS1-derived SKU sweep benchmark inputs.

The generator preserves the checked-in TS1 topology and simulator semantics
while materializing larger SKU registries for benchmark timing. Generated
artifacts are intended to live under ``artifacts/`` or a temporary directory,
not under checked-in ``configs/`` fixtures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_NETWORK_DIR = REPO_ROOT / "configs" / "networks" / "test_structure_1"
BASE_DEMAND_PATH = REPO_ROOT / "configs" / "demand" / "normal_iid_ts1.yaml"
BASE_POLICY_PATH = REPO_ROOT / "configs" / "policies" / "ss_policy_ts1.yaml"
BASE_EXPERIMENT_PATH = REPO_ROOT / "configs" / "experiments" / "ts1_experiment.yaml"
DEFAULT_SKU_COUNTS = (50, 250, 500)
BASE_SKU_COUNT = 40
SCHEMA_VERSION = "1"

NETWORK_CSVS = (
    "compiled_graphs.csv",
    "compiled_nodes.csv",
    "compiled_edges.csv",
    "compiled_capacity_constraints.csv",
    "compiled_capacity_constraint_members.csv",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory that will contain k_050, k_100, ... generated artifacts.",
    )
    parser.add_argument(
        "--sku-counts",
        type=int,
        nargs="+",
        default=list(DEFAULT_SKU_COUNTS),
        help="SKU counts to generate. Defaults to 50 100 ... 500.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing generated files. Outputs are deterministic.",
    )
    args = parser.parse_args(argv)

    generate_sku_sweep(args.output_dir, args.sku_counts, force=args.force, argv=sys.argv)
    return 0


def generate_sku_sweep(
    output_dir: Path,
    sku_counts: list[int] | tuple[int, ...] = DEFAULT_SKU_COUNTS,
    *,
    force: bool = False,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Generate benchmark variants and return the top-level manifest."""

    output_dir = output_dir.resolve()
    sku_counts = _validate_sku_counts(sku_counts)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_edge_sku_rows = _read_csv(BASE_NETWORK_DIR / "compiled_edge_skus.csv")
    base_sku_ids = sorted({int(row["sku_id"]) for row in base_edge_sku_rows})
    if len(base_sku_ids) != BASE_SKU_COUNT:
        raise ValueError(f"TS1 base SKU count must be {BASE_SKU_COUNT}, got {len(base_sku_ids)}")

    rows_by_template_sku: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in base_edge_sku_rows:
        rows_by_template_sku[int(row["sku_id"])].append(row)

    base_demand = _read_yaml(BASE_DEMAND_PATH)
    base_policy = _read_yaml(BASE_POLICY_PATH)
    base_experiment = _read_yaml(BASE_EXPERIMENT_PATH)

    variants: list[dict[str, Any]] = []
    for sku_count in sku_counts:
        variants.append(
            _write_variant(
                output_dir=output_dir,
                sku_count=sku_count,
                base_sku_ids=base_sku_ids,
                rows_by_template_sku=rows_by_template_sku,
                base_demand=base_demand,
                base_policy=base_policy,
                base_experiment=base_experiment,
                force=force,
            )
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "ts1_ss_sku_sweep",
        "command": argv or sys.argv,
        "git_sha": _git_output(["git", "rev-parse", "HEAD"]),
        "dirty_worktree": bool(_git_output(["git", "status", "--short"])),
        "repo_root": str(REPO_ROOT),
        "output_dir": str(output_dir),
        "sku_counts": sku_counts,
        "base_sku_count": BASE_SKU_COUNT,
        "base_input_hashes": {
            _repo_path(path): _sha256_file(path)
            for path in (
                BASE_DEMAND_PATH,
                BASE_POLICY_PATH,
                BASE_EXPERIMENT_PATH,
                *(BASE_NETWORK_DIR / name for name in (*NETWORK_CSVS, "compiled_edge_skus.csv")),
            )
        },
        "generator_settings": {
            "generated_sku_start": 1001,
            "template_mapping": "1001 + ((generated_sku_id - 1001) % 40)",
            "force": force,
        },
        "benchmark_settings": {
            "episode_counts": [1000, 5000, 10000],
            "episode_horizon": 90,
            "devices": ["cpu", "cuda:all"],
            "warmups": 1,
            "repeats": 3,
        },
        "variants": variants,
    }
    run_dir = output_dir.parent if output_dir.name == "generated" else output_dir
    _write_json(run_dir / "manifest.json", manifest)
    return manifest


def _validate_sku_counts(raw_counts: list[int] | tuple[int, ...]) -> list[int]:
    counts = list(raw_counts)
    if not counts:
        raise ValueError("At least one SKU count is required.")
    for count in counts:
        if count <= 0:
            raise ValueError(f"SKU counts must be positive, got {count}.")
        if count < BASE_SKU_COUNT:
            raise ValueError(
                f"SKU count {count} is below the TS1 base count {BASE_SKU_COUNT}; "
                "this generator only expands or preserves the TS1 template."
            )
    if len(set(counts)) != len(counts):
        raise ValueError(f"SKU counts must be unique, got {counts}.")
    return counts


def _write_variant(
    *,
    output_dir: Path,
    sku_count: int,
    base_sku_ids: list[int],
    rows_by_template_sku: dict[int, list[dict[str, str]]],
    base_demand: dict[str, Any],
    base_policy: dict[str, Any],
    base_experiment: dict[str, Any],
    force: bool,
) -> dict[str, Any]:
    variant_id = f"ts1_ss_sku_sweep_k{sku_count:03d}"
    compiled_graph_id = f"ts1_sku_sweep_k{sku_count:03d}"
    graph_name = f"test_structure_1_k{sku_count:03d}"
    variant_dir = output_dir / f"k_{sku_count:03d}"
    network_dir = variant_dir / "network"
    demand_dir = variant_dir / "demand"
    policy_dir = variant_dir / "policies"
    experiment_dir = variant_dir / "experiments"
    for directory in (network_dir, demand_dir, policy_dir, experiment_dir):
        directory.mkdir(parents=True, exist_ok=True)

    generated_skus = [1001 + offset for offset in range(sku_count)]
    sku_template_map = {
        generated_sku: base_sku_ids[(generated_sku - 1001) % len(base_sku_ids)]
        for generated_sku in generated_skus
    }

    _copy_network_csvs(network_dir, compiled_graph_id, graph_name, force=force)
    _write_edge_skus(
        network_dir / "compiled_edge_skus.csv",
        compiled_graph_id,
        generated_skus,
        sku_template_map,
        rows_by_template_sku,
        force=force,
    )

    demand_path = demand_dir / f"normal_iid_ts1_k{sku_count:03d}.yaml"
    policy_path = policy_dir / f"ss_policy_ts1_k{sku_count:03d}.yaml"
    experiment_path = experiment_dir / f"ts1_experiment_k{sku_count:03d}.yaml"
    sku_map_path = variant_dir / "sku_template_map.csv"

    _write_yaml(
        demand_path,
        _generate_demand_config(base_demand, sku_template_map, variant_id, sku_count),
        force=force,
    )
    _write_yaml(
        policy_path,
        _generate_policy_config(base_policy, sku_template_map, variant_id, sku_count),
        force=force,
    )
    _write_yaml(
        experiment_path,
        _generate_experiment_config(
            base_experiment,
            variant_id,
            sku_count,
            network_dir,
            demand_path,
            policy_path,
        ),
        force=force,
    )
    _write_sku_template_map(sku_map_path, sku_template_map, force=force)

    file_hashes = _hash_variant_files(variant_dir)
    _write_json(variant_dir / "file_hashes.json", file_hashes)

    return {
        "variant_id": variant_id,
        "sku_count": sku_count,
        "compiled_graph_id": compiled_graph_id,
        "graph_name": graph_name,
        "variant_dir": str(variant_dir),
        "network_dir": str(network_dir),
        "experiment_config": str(experiment_path),
        "demand_config": str(demand_path),
        "policy_config": str(policy_path),
        "sku_template_map": str(sku_map_path),
        "file_hashes": str(variant_dir / "file_hashes.json"),
        "file_hashes_sha256": _sha256_file(variant_dir / "file_hashes.json"),
    }


def _copy_network_csvs(
    network_dir: Path,
    compiled_graph_id: str,
    graph_name: str,
    *,
    force: bool,
) -> None:
    for csv_name in NETWORK_CSVS:
        rows = _read_csv(BASE_NETWORK_DIR / csv_name)
        for row in rows:
            row["compiled_graph_id"] = compiled_graph_id
            if csv_name == "compiled_graphs.csv":
                row["graph_name"] = graph_name
        _write_csv(network_dir / csv_name, rows, force=force)


def _write_edge_skus(
    path: Path,
    compiled_graph_id: str,
    generated_skus: list[int],
    sku_template_map: dict[int, int],
    rows_by_template_sku: dict[int, list[dict[str, str]]],
    *,
    force: bool,
) -> None:
    rows: list[dict[str, str]] = []
    for generated_sku in generated_skus:
        template_sku = sku_template_map[generated_sku]
        for base_row in rows_by_template_sku[template_sku]:
            row = dict(base_row)
            row["compiled_graph_id"] = compiled_graph_id
            row["sku_id"] = str(generated_sku)
            rows.append(row)
    rows.sort(key=lambda row: (_edge_sort_key(row["edge_id"]), int(row["sku_id"])))
    _write_csv(path, rows, force=force)


def _generate_demand_config(
    base_demand: dict[str, Any],
    sku_template_map: dict[int, int],
    variant_id: str,
    sku_count: int,
) -> dict[str, Any]:
    demand = _json_clone(base_demand)
    demand["name"] = f"normal_iid_ts1_k{sku_count:03d}_demand"
    demand["target_nodes"] = {}
    for node_name, node_params in base_demand["target_nodes"].items():
        base_per_sku = node_params.get("per_sku") or {}
        generated_per_sku = {
            generated_sku: _json_clone(base_per_sku[template_sku])
            for generated_sku, template_sku in sku_template_map.items()
            if template_sku in base_per_sku
        }
        if generated_per_sku:
            demand["target_nodes"][node_name] = {"per_sku": generated_per_sku}
    demand["notes"] = _merge_notes(
        demand.get("notes"),
        variant_id=variant_id,
        generated_from=_repo_path(BASE_DEMAND_PATH),
    )
    return demand


def _generate_policy_config(
    base_policy: dict[str, Any],
    sku_template_map: dict[int, int],
    variant_id: str,
    sku_count: int,
) -> dict[str, Any]:
    policy = _json_clone(base_policy)
    policy["name"] = f"ss_ts1_k{sku_count:03d}_baseline"
    policy["parameters"] = {}
    for node_name, node_params in base_policy["parameters"].items():
        base_per_sku = node_params.get("per_sku") or {}
        generated_per_sku = {
            generated_sku: _json_clone(base_per_sku[template_sku])
            for generated_sku, template_sku in sku_template_map.items()
            if template_sku in base_per_sku
        }
        if generated_per_sku:
            policy["parameters"][node_name] = {"per_sku": generated_per_sku}
    policy["notes"] = _merge_notes(
        policy.get("notes"),
        variant_id=variant_id,
        generated_from=_repo_path(BASE_POLICY_PATH),
    )
    return policy


def _generate_experiment_config(
    base_experiment: dict[str, Any],
    variant_id: str,
    sku_count: int,
    network_dir: Path,
    demand_path: Path,
    policy_path: Path,
) -> dict[str, Any]:
    experiment = _json_clone(base_experiment)
    experiment["metadata"] = _json_clone(base_experiment["metadata"])
    experiment["metadata"]["name"] = variant_id
    experiment["metadata"]["description"] = (
        "TS1-derived (s,S) SKU sweep benchmark variant "
        f"with K={sku_count}; generated from test_structure_1."
    )
    tags = list(dict.fromkeys([*experiment["metadata"].get("tags", []), "sku_sweep"]))
    experiment["metadata"]["tags"] = tags
    experiment["network"] = _path_ref(network_dir)
    experiment["demand"] = _path_ref(demand_path)
    experiment["policy"] = _path_ref(policy_path)
    experiment["notes"] = _merge_notes(
        experiment.get("notes"),
        variant_id=variant_id,
        generated_from=_repo_path(BASE_EXPERIMENT_PATH),
    )
    return experiment


def _merge_notes(existing: Any, *, variant_id: str, generated_from: str) -> dict[str, Any]:
    notes = existing if isinstance(existing, dict) else {}
    return {
        **notes,
        "generated_variant": variant_id,
        "generated_from": generated_from,
        "template_rule": "template_sku_id = 1001 + ((generated_sku_id - 1001) % 40)",
    }


def _write_sku_template_map(
    path: Path,
    sku_template_map: dict[int, int],
    *,
    force: bool,
) -> None:
    rows = [
        {"generated_sku_id": str(generated_sku), "template_sku_id": str(template_sku)}
        for generated_sku, template_sku in sorted(sku_template_map.items())
    ]
    _write_csv(path, rows, force=force)


def _hash_variant_files(variant_dir: Path) -> dict[str, str]:
    paths = sorted(
        path
        for path in variant_dir.rglob("*")
        if path.is_file() and path.name != "file_hashes.json"
    )
    return {_relative_posix(path, variant_dir): _sha256_file(path) for path in paths}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]], *, force: bool) -> None:
    _ensure_can_write(path, force=force)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write empty CSV without a header: {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def _write_yaml(path: Path, data: dict[str, Any], *, force: bool) -> None:
    _ensure_can_write(path, force=force)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _ensure_can_write(path: Path, *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file without --force: {path}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _path_ref(path: Path) -> str:
    try:
        return _relative_posix(path.resolve(), REPO_ROOT)
    except ValueError:
        return str(path.resolve())


def _repo_path(path: Path) -> str:
    return _relative_posix(path.resolve(), REPO_ROOT)


def _relative_posix(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def _edge_sort_key(edge_id: str) -> tuple[str, int | str]:
    prefix, _, suffix = edge_id.partition("-")
    if suffix.isdigit():
        return (prefix, int(suffix))
    return (prefix, suffix)


def _json_clone(value: Any) -> Any:
    return json.loads(json.dumps(value))


if __name__ == "__main__":
    raise SystemExit(main())
