"""General utility helpers for Inventory Lab Assistant."""

from collections.abc import Mapping
from typing import TypeVar, cast

_Key = TypeVar("_Key")


def nested_get(dict_obj: Mapping[_Key, object] | None, keys: tuple[_Key, ...]) -> object | None:
    """Return a nested dictionary value or None when the path is absent."""
    return _nested_get(dict_obj, keys, keys)


def _nested_get(dict_obj: object | None, keys: tuple[_Key, ...], lookup_keys: tuple[_Key, ...]) -> object | None:
    """Recursively return a nested dictionary value."""
    if dict_obj is None:
        return None
    if not keys:
        return dict_obj
    if not isinstance(dict_obj, Mapping):
        nested_keys = lookup_keys[: len(lookup_keys) - len(keys)]
        nested_path = ".".join(str(key) for key in nested_keys)
        lookup_path = ".".join(str(key) for key in lookup_keys)
        raise ValueError(f"nested value at {nested_path} is not a dict as expected while looking for {lookup_path}")
    nested_dict = cast(Mapping[_Key, object], dict_obj)
    return _nested_get(nested_dict.get(keys[0]), keys[1:], lookup_keys)


from .eventbus import (
    AssistantEvent,
    CheckpointerStopped,
    EventBus,
    EventCallback,
    EventDomains,
    EventFilter,
    EventSelector,
    EventTopics,
    EventType,
    RemoveListener,
    ServiceStopped,
    Shutdown,
)
from .services import AssistantService

__all__ = [
    "AssistantEvent",
    "AssistantService",
    "CheckpointerStopped",
    "EventBus",
    "EventCallback",
    "EventDomains",
    "EventFilter",
    "EventSelector",
    "EventTopics",
    "EventType",
    "RemoveListener",
    "ServiceStopped",
    "Shutdown",
    "nested_get",
]
