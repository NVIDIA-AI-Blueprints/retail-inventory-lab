"""Authoritative configuration-to-policy construction."""

from inventory_lab.config.policy import DynamicSSPolicyConfig
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.policies.dynamic_ss import DynamicSSPolicy


def build_policy(
    config: DynamicSSPolicyConfig,
    graph: CompiledGraph,
) -> DynamicSSPolicy:
    """Build the configured heuristic policy."""
    if not isinstance(config, DynamicSSPolicyConfig):
        raise TypeError(
            "policy config must be DynamicSSPolicyConfig, "
            f"got {type(config).__name__}"
        )
    return DynamicSSPolicy(graph)


__all__ = ["build_policy"]
