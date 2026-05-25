"""Utilities for auditing candidate-visible hidden seed exposure."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_INT_TOKEN_RE = re.compile(r"(?<![0-9A-Za-z])\d+(?![0-9A-Za-z]|\.\d)")
_SAFE_HASH_RE = re.compile(r"[0-9A-Fa-f]{8,128}")
_HASH_FIELD_NAMES = frozenset(
    {
        "candidate_hash",
        "context_pack_hash",
        "decision_hash",
        "file_hash",
        "hash",
        "input_pool_hash",
        "prompt_hash",
        "response_hash",
        "sha256",
        "task_packet_hash",
    }
)
_REDACTED_HIDDEN_SEED = "[REDACTED_HIDDEN_PROMOTION_SEED]"


def _is_hash_field(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    normalized = key.strip().lower()
    return normalized in _HASH_FIELD_NAMES or normalized.endswith(("_hash", "_sha256"))


def _is_safe_hash_value(value: str) -> bool:
    return _SAFE_HASH_RE.fullmatch(value.strip()) is not None


def find_seed_id_leaks(value: Any, seed_ids: Iterable[int]) -> list[int]:
    """Return hidden seed IDs that appear as structured integers or string tokens."""
    hidden = {int(seed) for seed in seed_ids}
    leaked: set[int] = set()

    def walk(item: Any, *, hash_field: bool = False) -> None:
        if isinstance(item, Mapping):
            for key, nested in item.items():
                walk(key)
                walk(nested, hash_field=_is_hash_field(key))
            return
        if isinstance(item, (list, tuple, set, frozenset)):
            for nested in item:
                walk(nested, hash_field=hash_field)
            return
        if isinstance(item, bool):
            return
        if isinstance(item, int):
            if item in hidden:
                leaked.add(int(item))
            return
        if isinstance(item, str):
            if hash_field and _is_safe_hash_value(item):
                return
            for token in _INT_TOKEN_RE.findall(item):
                numeric = int(token)
                if numeric in hidden:
                    leaked.add(numeric)

    walk(value)
    return sorted(leaked)


def redact_seed_id_tokens(
    text: str,
    seed_ids: Iterable[int],
    *,
    replacement: str = _REDACTED_HIDDEN_SEED,
) -> str:
    """Redact standalone hidden seed tokens using the same matching rules as scans."""
    hidden = {int(seed) for seed in seed_ids}
    if not hidden:
        return text

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return replacement if int(token) in hidden else token

    return _INT_TOKEN_RE.sub(replace, text)


__all__ = ["find_seed_id_leaks", "redact_seed_id_tokens"]
