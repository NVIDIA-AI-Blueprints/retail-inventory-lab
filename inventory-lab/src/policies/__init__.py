"""Installable inventory-control policies."""

from inventory_lab.policies.dynamic_ss import DynamicSSPolicy
from inventory_lab.policies.factory import build_policy

__all__ = ["DynamicSSPolicy", "build_policy"]
