"""Utilities for auditing candidate-visible hidden seed exposure."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_INT_TOKEN_RE = re.compile(r"(?<![0-9A-Za-z._-])\d+(?![0-9A-Za-z_-]|\.\d)")
_REDACTED_HIDDEN_SEED = "[REDACTED_HIDDEN_PROMOTION_SEED]"


def find_seed_id_leaks(value: Any, seed_ids: Iterable[int]) -> list[int]:
    """Return hidden seed IDs that appear as structured integers or string tokens."""
    hidden = {int(seed) for seed in seed_ids}
    leaked: set[int] = set()

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, nested in item.items():
                walk(key)
                walk(nested)
            return
        if isinstance(item, (list, tuple, set, frozenset)):
            for nested in item:
                walk(nested)
            return
        if isinstance(item, bool):
            return
        if isinstance(item, int):
            if item in hidden:
                leaked.add(int(item))
            return
        if isinstance(item, str):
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
