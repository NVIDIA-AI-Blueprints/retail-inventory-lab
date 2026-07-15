"""Agent package for Inventory Lab Assistant."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

_DISTRIBUTION_NAME = "inventory-lab-assistant"


def package_version() -> str:
    """Return the installed Inventory Lab Assistant package version."""
    try:
        return version(_DISTRIBUTION_NAME)
    except PackageNotFoundError:
        return "unknown"
