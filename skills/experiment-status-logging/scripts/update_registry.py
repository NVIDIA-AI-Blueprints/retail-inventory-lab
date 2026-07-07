#!/usr/bin/env python3
"""Safely update an Inventory Lab experiment dashboard registry."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


VALID_STATUSES = ("queued", "coding", "training", "tuning", "complete", "failed")


def utc_now() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered == "null":
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if any(char in value for char in ".eE"):
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_key_value(items: list[str] | None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"Expected KEY=VALUE, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"Empty key in: {item}")
        parsed[key] = parse_scalar(value.strip())
    return parsed


def load_patch(text: str | None) -> dict[str, Any]:
    if not text:
        return {}
    if text.startswith("@"):
        raw = Path(text[1:]).read_text(encoding="utf-8")
    else:
        raw = text
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise SystemExit("--experiment-json must decode to a JSON object")
    return data


def load_registry(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"updated_at": utc_now(), "experiments": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON; refusing to overwrite it: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must contain a JSON object")
    experiments = data.setdefault("experiments", [])
    if not isinstance(experiments, list):
        raise SystemExit(f"{path} field 'experiments' must be a list")
    return data


def append_unique(existing: list[Any], additions: list[Any]) -> list[Any]:
    output = list(existing)
    seen = {json.dumps(item, sort_keys=True) for item in output}
    for item in additions:
        marker = json.dumps(item, sort_keys=True)
        if marker not in seen:
            output.append(item)
            seen.add(marker)
    return output


def merge_experiment(existing: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    for key, value in patch.items():
        if key == "metrics" and isinstance(value, dict):
            base = merged.get("metrics")
            if not isinstance(base, dict):
                base = {}
            merged["metrics"] = {**base, **value}
        elif key == "artifacts" and isinstance(value, list):
            base = merged.get("artifacts")
            if not isinstance(base, list):
                base = []
            merged["artifacts"] = append_unique(base, value)
        else:
            merged[key] = value
    return merged


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        fsync_directory(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp_path.unlink()


def fsync_directory(path: Path) -> None:
    flags = getattr(os, "O_DIRECTORY", 0) | os.O_RDONLY
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def registry_lock(registry_path: Path):
    lock_path = registry_path.with_suffix(registry_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def build_patch(args: argparse.Namespace) -> dict[str, Any]:
    patch = load_patch(args.experiment_json)
    if args.id:
        patch["id"] = args.id
    if "id" not in patch or not patch["id"]:
        raise SystemExit("Provide --id or include id in --experiment-json")

    for attr, key in (
        ("name", "name"),
        ("status", "status"),
        ("rank", "rank"),
        ("readme_path", "readme_path"),
        ("note", "latest_note"),
    ):
        value = getattr(args, attr)
        if value is not None:
            patch[key] = value

    if args.root:
        patch["parent_id"] = None
    elif args.parent_id is not None:
        patch["parent_id"] = args.parent_id

    metrics = parse_key_value(args.metric)
    if metrics:
        patch["metrics"] = {**patch.get("metrics", {}), **metrics}

    fields = parse_key_value(args.field)
    patch.update(fields)

    if args.artifact:
        patch["artifacts"] = [*patch.get("artifacts", []), *args.artifact]

    patch["updated_at"] = args.updated_at or utc_now()
    return patch


def update_registry(path: Path, patch: dict[str, Any]) -> dict[str, Any]:
    with registry_lock(path):
        registry = load_registry(path)
        experiments = registry["experiments"]
        experiment_id = patch["id"]
        match_index = next(
            (idx for idx, exp in enumerate(experiments) if isinstance(exp, dict) and exp.get("id") == experiment_id),
            None,
        )

        if match_index is None:
            new_experiment = {
                "id": experiment_id,
                "name": patch.get("name", experiment_id),
                "status": patch.get("status", "queued"),
                "parent_id": patch.get("parent_id"),
                "rank": patch.get("rank"),
                "metrics": patch.get("metrics", {}),
                "readme_path": patch.get("readme_path", f"runs/{experiment_id}/README.html"),
                "artifacts": patch.get("artifacts", []),
                "updated_at": patch["updated_at"],
            }
            for key, value in patch.items():
                if key not in new_experiment:
                    new_experiment[key] = value
            experiments.append(new_experiment)
            updated = new_experiment
        else:
            current = experiments[match_index]
            if not isinstance(current, dict):
                raise SystemExit(f"Experiment entry at index {match_index} is not an object")
            updated = merge_experiment(current, patch)
            experiments[match_index] = updated

        registry["updated_at"] = patch["updated_at"]
        atomic_write_json(path, registry)
        return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="experiments/registry.json", help="Path to registry.json")
    parser.add_argument("--experiment-json", help="JSON object or @path containing experiment fields")
    parser.add_argument("--id", help="Experiment id, for example exp-004")
    parser.add_argument("--name", help="Human-readable experiment name")
    parser.add_argument("--status", choices=VALID_STATUSES, help="Experiment status")
    parser.add_argument("--parent-id", help="Parent experiment id")
    parser.add_argument("--root", action="store_true", help="Set parent_id to null")
    parser.add_argument("--rank", type=int, help="Leaderboard rank")
    parser.add_argument("--metric", action="append", help="Metric as KEY=VALUE; may be repeated")
    parser.add_argument("--artifact", action="append", help="Artifact path to append; may be repeated")
    parser.add_argument("--readme-path", help="Browser-facing README path")
    parser.add_argument("--note", help="Short latest_note for dashboard display")
    parser.add_argument("--field", action="append", help="Additional top-level field as KEY=VALUE")
    parser.add_argument("--updated-at", help="Override UTC timestamp")
    parser.add_argument("--print-experiment", action="store_true", help="Print updated experiment JSON")
    args = parser.parse_args()

    if args.parent_id and args.root:
        raise SystemExit("Use either --parent-id or --root, not both")

    patch = build_patch(args)
    updated = update_registry(Path(args.registry), patch)
    if args.print_experiment:
        print(json.dumps(updated, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
