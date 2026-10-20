# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Move legacy project registries into the repository before services load them."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote

from pydantic import BaseModel

from .helpers import resolve_project_path
from .services.experiments.models import Experiment
from .services.inbox.models import JudgeInboxItem
from .services.subagents.models import SubagentJob

_ARTIFACT_PATH_FIELDS = frozenset({"plan_md_path", "src_dir_path", "run_dir_path", "report_md_path", "response_path"})
_RECORD_TYPES: dict[str, tuple[type[BaseModel], str]] = {
    "experiments": (Experiment, "id"),
    "subagents": (SubagentJob, "run_id"),
    "judge_inbox": (JudgeInboxItem, "event_id"),
}


def _normalize_state_paths(value: object, root: Path) -> object:
    """Normalize typed artifact fields, including copies in persisted event payloads."""
    if isinstance(value, list):
        return [_normalize_state_paths(item, root) for item in value]
    if not isinstance(value, dict):
        return value
    normalized: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("State record keys must be strings")
        if key in _ARTIFACT_PATH_FIELDS and isinstance(item, str):
            normalized[key] = resolve_project_path(root, item).relative_to(root).as_posix()
        else:
            normalized[key] = _normalize_state_paths(item, root)
    return normalized


def migrate_project_state(repo_root: Path, legacy_root: Path, stores: dict[str, Path], pid_file: Path) -> None:
    """Import legacy JSON registries atomically without merging divergent state."""
    # Only migrate defaults; explicit store overrides remain operator-owned.
    repo_root = repo_root.expanduser().resolve()
    destination = resolve_project_path(repo_root, ".arena")
    for store in stores.values():
        if store.is_relative_to(repo_root / ".arena"):
            resolve_project_path(repo_root, store)
    selected = [name for name in _RECORD_TYPES if stores[name].resolve() == destination / name]
    sources = [name for name in selected if (legacy_root / name).exists()]
    if not sources:
        return

    # A live legacy process must stop before its cached records can be migrated.
    if pid_file.is_file():
        metadata = json.loads(pid_file.read_text(encoding="utf-8"))
        pid = metadata["pid"]
        if not isinstance(pid, int) or pid <= 0:
            raise ValueError(f"Invalid Arena PID file: {pid_file}")
        if pid != os.getpid():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError("Stop the running Arena process before migrating project state")

    # Stage and validate every record before changing either location.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".arena-migration-") as temporary:
        staging = Path(temporary) / ".arena"
        staging.mkdir(mode=0o700)
        for name in sources:
            source = legacy_root / name
            if source.is_symlink():
                raise ValueError(f"Refusing to migrate a symlinked legacy store: {source}")
            target = staging / name
            existing = destination / name
            if existing.exists():
                if existing.is_symlink() or any(
                    entry.is_symlink() or not entry.is_file() or entry.suffix != ".json" for entry in existing.iterdir()
                ):
                    raise ValueError(f"Unexpected project registry entry in {existing}")
                shutil.copytree(existing, target)
            else:
                target.mkdir(mode=0o700)
            for record in source.iterdir():
                if record.is_symlink() or not record.is_file() or record.suffix != ".json":
                    raise ValueError(f"Unexpected legacy registry entry: {record}")
                data = json.loads(record.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError(f"Registry record must be an object: {record}")
                normalized = _normalize_state_paths(data, repo_root)
                model, key = _RECORD_TYPES[name]
                validated = model.model_validate(normalized)
                record_id = validated.model_dump()[key]
                if record.name != f"{quote(record_id, safe='')}.json":
                    raise ValueError(f"Registry filename does not match record ID: {record}")
                output = target / record.name
                if output.exists() and json.loads(output.read_text(encoding="utf-8")) != normalized:
                    raise ValueError(f"Conflicting legacy and project state: {name}/{record.name}")
                with output.open("w", encoding="utf-8") as stream:
                    stream.write(json.dumps(normalized, indent=2, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())

        # Keep completed imports retryable after a crash before source cleanup.
        destination.mkdir(mode=0o700, exist_ok=True)
        for name in sources:
            target = destination / name
            if target.exists():
                # Refuse two different histories even when their record IDs do not overlap.
                old_ids = {entry.name for entry in (legacy_root / name).iterdir()}
                new_ids = {entry.name for entry in target.iterdir()}
                if new_ids - old_ids:
                    raise ValueError(f"Both legacy and project state exist for {name}; reconcile them before startup")
        for name in sources:
            target = destination / name
            if target.exists():
                shutil.rmtree(target)
            (staging / name).rename(target)
        for name in sources:
            shutil.rmtree(legacy_root / name)
