"""Stable named random streams for simulator actual-process rollouts."""

from __future__ import annotations

import hashlib
from typing import Literal

import torch

RandomStreamName = Literal["demand", "actual_lead_time"]

RANDOMNESS_CONTRACT_VERSION = 3
RANDOMNESS_SCOPE = "rollout_group"

_STREAM_NAMESPACE = "inventory-lab-lead-time-v1"
_STREAM_NAMES = frozenset({"demand", "actual_lead_time"})
_STREAM_SEED_MASK = (1 << 63) - 1


def derive_named_stream_seed(
    rollout_group_seed: int,
    stream_name: RandomStreamName,
) -> int:
    """Derive the stable 63-bit seed for one supported exogenous stream."""
    if stream_name not in _STREAM_NAMES:
        raise ValueError(
            "stream_name must be 'demand' or 'actual_lead_time', "
            f"got {stream_name!r}"
        )
    payload_text = f"{_STREAM_NAMESPACE}:{rollout_group_seed}:{stream_name}"
    payload = bytes(payload_text, encoding="utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & _STREAM_SEED_MASK


def make_named_generator(
    rollout_group_seed: int,
    stream_name: RandomStreamName,
    device: torch.device | str,
) -> torch.Generator:
    """Return a device-compatible generator for one supported stream."""
    generator = torch.Generator(device=torch.device(device))
    generator.manual_seed(derive_named_stream_seed(rollout_group_seed, stream_name))
    return generator


__all__ = [
    "RANDOMNESS_CONTRACT_VERSION",
    "RANDOMNESS_SCOPE",
    "RandomStreamName",
    "derive_named_stream_seed",
    "make_named_generator",
]
