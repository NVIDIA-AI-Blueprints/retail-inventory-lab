# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable named random streams for simulator actual-process rollouts."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

import torch

RandomStreamName = Literal["demand", "actual_lead_time"]

RANDOMNESS_CONTRACT_VERSION = 4
RANDOMNESS_SCOPE = "fixed_execution_topology"

_STREAM_NAMESPACE = "inventory-lab-lead-time-v1"
_STREAM_NAMES = frozenset({"demand", "actual_lead_time"})
_STREAM_SEED_MASK = (1 << 63) - 1


def derive_rollout_group_seed(
    episode_seeds: list[int],
    rollout_batch_size: int,
) -> int:
    """Derive the stable seed for one fixed-topology rollout group.

    The version-4 encoding is SHA-256 over compact canonical JSON containing
    exactly the randomness contract version, allocated rollout batch size, and
    ordered episode seed identities. The first eight digest bytes are decoded
    as little-endian unsigned data and restricted to PyTorch's signed 63-bit
    seed range.
    """
    if not episode_seeds:
        raise ValueError("episode_seeds must not be empty")
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in episode_seeds):
        raise TypeError("episode_seeds must contain only integers")
    if not isinstance(rollout_batch_size, int) or isinstance(rollout_batch_size, bool):
        raise TypeError("rollout_batch_size must be an integer")
    if rollout_batch_size < 1:
        raise ValueError(
            f"rollout_batch_size must be at least 1, got {rollout_batch_size}"
        )
    if rollout_batch_size > len(episode_seeds):
        raise ValueError(
            "rollout_batch_size must not exceed episode seed count: "
            f"{rollout_batch_size} > {len(episode_seeds)}"
        )

    payload = json.dumps(
        {
            "contract_version": RANDOMNESS_CONTRACT_VERSION,
            "rollout_batch_size": rollout_batch_size,
            "episode_seeds": episode_seeds,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & _STREAM_SEED_MASK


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
    "derive_rollout_group_seed",
    "make_named_generator",
]
