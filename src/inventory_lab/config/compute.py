"""Authoritative compute-device configuration.

A single ``ComputeConfig`` carries the canonical device string used by every
sub-config in an experiment. Simulator and discovery sub-configs inherit the
device through the ``device_source: experiment_compute`` sentinel rather than
hard-coding ``cuda:0`` or ``cpu`` per file.

Flipping a host between GPU and CPU should require editing this one file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from .simulator import _DEVICE_RE

DEFAULT_COMPUTE_CONFIG_PATH = "configs/runtime/compute.yaml"
DEVICE_SOURCE_SENTINEL = "experiment_compute"


def find_repo_root(start: Path) -> Path:
    """Walk up from ``start`` to find the directory containing ``pyproject.toml``."""
    current = start.resolve()
    if not current.is_dir():
        current = current.parent
    for _ in range(12):
        if (current / "pyproject.toml").exists():
            return current
        parent = current.parent
        if parent == current:
            break
        current = parent
    raise FileNotFoundError(
        f"Could not find repository root (pyproject.toml not found above {start})"
    )


class ComputeConfig(BaseModel):
    """Single source of truth for the compute device used by an experiment."""

    model_config = ConfigDict(extra="forbid")

    name: str
    device: str
    notes: Any | None = None

    @field_validator("device")
    @classmethod
    def valid_device_string(cls, v: str) -> str:
        if not _DEVICE_RE.match(v):
            raise ValueError(
                f"Invalid device string '{v}'. "
                f"Must be 'cpu', 'cuda', or 'cuda:<N>' (e.g. 'cuda:0')."
            )
        return v


def load_compute_config(path: Path | str) -> ComputeConfig:
    """Load and validate a compute YAML from disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Compute config not found: {p}")
    with p.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Compute config must be a YAML mapping: {p}")
    return ComputeConfig(**raw)


def resolve_device_sentinel(
    raw_block: dict[str, Any],
    compute: ComputeConfig,
    *,
    context: str,
) -> dict[str, Any]:
    """Substitute the compute device into a raw config dict in place.

    If ``raw_block`` has ``device_source: experiment_compute``, set
    ``device = compute.device`` and drop ``device_source``. Raise on unknown
    sources or on simultaneous use of ``device`` and ``device_source``.
    """
    src = raw_block.get("device_source")
    has_literal = raw_block.get("device") is not None
    if src is None:
        return raw_block
    if src != DEVICE_SOURCE_SENTINEL:
        raise ValueError(
            f"{context} has unknown device_source={src!r}. Only "
            f"{DEVICE_SOURCE_SENTINEL!r} is supported."
        )
    if has_literal:
        raise ValueError(
            f"{context} sets both 'device' and 'device_source'. Choose one."
        )
    raw_block["device"] = compute.device
    raw_block.pop("device_source", None)
    return raw_block


__all__ = [
    "DEFAULT_COMPUTE_CONFIG_PATH",
    "DEVICE_SOURCE_SENTINEL",
    "ComputeConfig",
    "find_repo_root",
    "load_compute_config",
    "resolve_device_sentinel",
]
