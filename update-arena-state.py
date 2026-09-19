#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["diskcache==5.6.3"]
# ///
"""Migrate every Arena experiment registry from fixed KPIs to metric mappings."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

from diskcache import Index

_ARENA_STATE_ROOT = Path.home() / ".inventory-lab"
_DEFAULT_METRIC_KEYS = (
    "mean_total_cost",
    "mean_fill_rate_percentage",
    "mean_service_level_percentage",
    "total_cost_std",
    "cvar_95_total_cost",
)


def _metric_value(value: object, *, experiment_id: str, metric_name: str) -> float:
    """Validate and normalize one persisted KPI before migration."""
    if type(value) not in (int, float):
        raise ValueError(f"Experiment {experiment_id!r} has invalid KPI {metric_name!r}: {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"Experiment {experiment_id!r} has non-finite KPI {metric_name!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"Experiment {experiment_id!r} has non-finite KPI {metric_name!r}")
    return number


def _migrate_store(store_path: Path) -> int:
    """Back up and migrate one DiskCache experiment registry."""
    registry = Index(str(store_path))
    try:
        updates: dict[object, dict[object, object]] = {}
        original_records: dict[str, dict[object, object]] = {}

        # Validate every legacy record before changing the registry.
        for key, raw_record in registry.items():
            if not isinstance(raw_record, dict):
                raise ValueError(f"Registry {store_path} contains a non-object record at key {key!r}")
            record = dict(raw_record)
            experiment_id = record.get("id")
            if not isinstance(experiment_id, str):
                raise ValueError(f"Registry {store_path} contains a record without a string experiment ID")
            if "kpis" not in record:
                if "metrics" in record:
                    continue
                raise ValueError(f"Experiment {experiment_id!r} has neither legacy KPIs nor metrics")
            if "metrics" in record:
                raise ValueError(f"Experiment {experiment_id!r} contains both legacy KPIs and metrics")
            legacy_kpis = record.pop("kpis")
            if not isinstance(legacy_kpis, dict):
                raise ValueError(f"Experiment {experiment_id!r} has a non-object KPI value")
            if set(legacy_kpis) != set(_DEFAULT_METRIC_KEYS):
                raise ValueError(f"Experiment {experiment_id!r} does not contain the default KPI fields")

            # Omit unrecorded legacy values and normalize populated values to floats.
            metrics = {
                metric_name: _metric_value(
                    legacy_kpis[metric_name],
                    experiment_id=experiment_id,
                    metric_name=metric_name,
                )
                for metric_name in _DEFAULT_METRIC_KEYS
                if legacy_kpis[metric_name] is not None
            }
            record["metrics"] = metrics
            updates[key] = record
            original_records[str(key)] = dict(raw_record)

        if not updates:
            return 0

        # Preserve the exact legacy records beside the registry before mutation.
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        backup_path = store_path.parent / f"{store_path.name}.pre-metrics-{timestamp}.json"
        backup_path.write_text(
            json.dumps(original_records, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # DiskCache serializes each assignment transactionally.
        for key, record in updates.items():
            registry[key] = record
        print(f"Migrated {len(updates)} experiment(s) in {store_path}; backup: {backup_path}")
        return len(updates)
    finally:
        registry.cache.close()


def main() -> None:
    """Discover and migrate every Arena experiment registry."""
    # Prevent an old Arena process from restoring the legacy representation.
    for pid_path in _ARENA_STATE_ROOT.rglob("arena.pid"):
        try:
            pid = int(pid_path.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
        except (FileNotFoundError, ProcessLookupError, ValueError):
            continue
        except PermissionError:
            pass
        raise RuntimeError(f"Arena process {pid} from {pid_path} is still running; stop it before migrating state")

    stores = sorted(path.parent for path in _ARENA_STATE_ROOT.rglob("cache.db") if path.parent.name == "experiments")
    if not stores:
        print(f"No Arena experiment registries found below {_ARENA_STATE_ROOT}.")
        return

    migrated = sum(_migrate_store(store) for store in stores)
    print(f"Migration complete: {migrated} experiment(s) migrated across {len(stores)} registry store(s).")


if __name__ == "__main__":
    main()
