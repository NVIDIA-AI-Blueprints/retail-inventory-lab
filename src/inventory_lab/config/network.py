"""Network topology configuration models.

Defines the graph structure, node roles, edge connectivity, and structural
constraints for the inventory network. Maps to the MDP state variable space.

**Current status (Phase 1):** This module defines Pydantic models for a
future YAML-based network definition workflow.  The current data path uses
pre-compiled CSVs loaded directly by the graph compiler
(``graph/compiler.py``).  ``NetworkConfig`` is not used in the experiment
loading pipeline; it is reserved for a future phase where users may define
networks in YAML and compile them to CSVs.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator


class NodeConfig(BaseModel):
    """A single node in the inventory network."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: Literal["supplier", "warehouse", "retailer", "distribution_center"]
    capacity: float | None = None
    storage_capacity: float | None = None
    initial_inventory: float | None = None


class EdgeConfig(BaseModel):
    """A directed edge (lane) connecting two nodes."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    target: str
    default_lead_time_config: str | None = None


class NetworkConfig(BaseModel):
    """Full inventory network topology configuration.

    Defines nodes, edges, allocation rule, and lost-sales semantics.
    Validators enforce structural integrity before simulation starts.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    review_period: str = "daily"
    allocation_rule: Literal["proportional_rationing"] = "proportional_rationing"
    lost_sales: bool = True
    backorders: bool = False
    nodes: list[NodeConfig]
    edges: list[EdgeConfig]

    @model_validator(mode="after")
    def validate_network(self) -> NetworkConfig:
        node_ids = [n.id for n in self.nodes]

        # Node IDs must be unique
        if len(node_ids) != len(set(node_ids)):
            dupes = [nid for nid in node_ids if node_ids.count(nid) > 1]
            raise ValueError(f"Node IDs must be unique. Duplicates: {sorted(set(dupes))}")

        # Edge IDs must be unique
        edge_ids = [e.id for e in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            dupes = [eid for eid in edge_ids if edge_ids.count(eid) > 1]
            raise ValueError(f"Edge IDs must be unique. Duplicates: {sorted(set(dupes))}")

        # All edge endpoints must reference existing nodes
        node_id_set = set(node_ids)
        for edge in self.edges:
            if edge.source not in node_id_set:
                raise ValueError(
                    f"Edge '{edge.id}' source '{edge.source}' is not a known node ID"
                )
            if edge.target not in node_id_set:
                raise ValueError(
                    f"Edge '{edge.id}' target '{edge.target}' is not a known node ID"
                )

        # Lost sales and backorders cannot both be enabled simultaneously
        if self.lost_sales and self.backorders:
            raise ValueError(
                "lost_sales and backorders cannot both be True. "
                "Dual-mode is not currently supported."
            )

        # Initial inventory must not exceed storage capacity where defined
        for node in self.nodes:
            if (
                node.initial_inventory is not None
                and node.storage_capacity is not None
                and node.initial_inventory > node.storage_capacity
            ):
                raise ValueError(
                    f"Node '{node.id}': initial_inventory ({node.initial_inventory}) "
                    f"exceeds storage_capacity ({node.storage_capacity})"
                )

        return self


# Re-export for convenience
__all__ = ["EdgeConfig", "NetworkConfig", "NodeConfig"]


# Suppress unused import warning — Any is used in type hints in other modules
_: Any = None
