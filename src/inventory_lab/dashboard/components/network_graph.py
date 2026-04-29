"""Cytoscape network graph builder for the dashboard overview page.

Converts serialized graph-view metadata (node/edge records) into
dash-cytoscape elements with a layered layout by node type.
"""

from __future__ import annotations

from typing import Any

import dash_cytoscape as cyto

from inventory_lab.dashboard.data_loader import DashboardData, format_node_display_name

# Node type -> vertical tier (top to bottom)
_TYPE_TIER: dict[str, int] = {
    "supplier": 0,
    "warehouse": 1,
    "dc": 1,
    "retailer": 2,
}

# Node type -> color
_TYPE_COLOR: dict[str, str] = {
    "supplier": "#6c757d",
    "warehouse": "#0d6efd",
    "dc": "#198754",
    "retailer": "#dc3545",
}

_STYLESHEET: list[dict[str, Any]] = [
    {
        "selector": "node",
        "style": {
            "label": "data(display_label)",
            "text-valign": "center",
            "text-halign": "center",
            "background-color": "data(color)",
            "color": "#fff",
            "font-size": "11px",
            "width": "90px",
            "height": "35px",
            "shape": "round-rectangle",
            "text-wrap": "wrap",
            "text-max-width": "80px",
            "border-width": 1,
            "border-color": "#333",
        },
    },
    {
        "selector": "node:selected",
        "style": {
            "border-width": 3,
            "border-color": "#ffc107",
        },
    },
    {
        "selector": "edge",
        "style": {
            "curve-style": "bezier",
            "target-arrow-shape": "triangle",
            "target-arrow-color": "#adb5bd",
            "line-color": "#adb5bd",
            "width": 2,
            "arrow-scale": 0.8,
        },
    },
]


def build_cytoscape_elements(data: DashboardData) -> list[dict[str, Any]]:
    """Convert DashboardData graph metadata into Cytoscape elements.

    Each node element carries ``display_label``, ``node_type``, and ``color``
    in its data dict.  Each edge carries ``lead_time_mean``, ``lead_time_std``
    (when available), ``source``, ``target``, and ``label``.

    Returns an empty list when graph metadata is not present.
    """
    if not data.graph_nodes:
        return []

    elements: list[dict[str, Any]] = []

    # --- Nodes ---
    # Group nodes by tier for x-positioning
    tier_counts: dict[int, int] = {}
    tier_positions: dict[int, int] = {}
    for node in data.graph_nodes:
        tier = _TYPE_TIER.get(node.get("type", ""), 1)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    for node in data.graph_nodes:
        node_id = node["id"]
        node_type = node.get("type", "unknown")
        tier = _TYPE_TIER.get(node_type, 1)
        tier_positions[tier] = tier_positions.get(tier, 0) + 1
        count_in_tier = tier_counts.get(tier, 1)
        x_pos = tier_positions[tier]

        # Compute retailer demand summary for hover
        hover_lines = [format_node_display_name(node_id)]
        hover_lines.append(f"Type: {node_type}")
        if node_type == "retailer":
            demand_for_node = [d for d in data.retailer_demand if d.get("node") == node_id]
            if demand_for_node:
                n_skus = len(demand_for_node)
                means = [d["mean"] for d in demand_for_node]
                hover_lines.append(f"SKUs: {n_skus}")
                hover_lines.append(f"Demand \u03bc: {min(means):.1f}\u2013{max(means):.1f}")

        elements.append(
            {
                "data": {
                    "id": node_id,
                    "display_label": format_node_display_name(node_id),
                    "node_type": node_type,
                    "color": _TYPE_COLOR.get(node_type, "#6c757d"),
                    "hover_text": "\n".join(hover_lines),
                },
                "position": {
                    "x": x_pos * 180 - (count_in_tier * 180 / 2),
                    "y": tier * 150,
                },
            }
        )

    # --- Edges ---
    for edge in data.graph_edges:
        edge_data: dict[str, Any] = {
            "id": f"e{edge['idx']}",
            "source": edge["source"],
            "target": edge["target"],
            "label": edge.get("label", ""),
        }
        lt_mean = edge.get("lead_time_mean")
        lt_std = edge.get("lead_time_std")
        hover_parts = [edge.get("label", "")]
        if lt_mean is not None:
            edge_data["lead_time_mean"] = lt_mean
            hover_parts.append(f"LT \u03bc: {lt_mean}")
        if lt_std is not None:
            edge_data["lead_time_std"] = lt_std
            hover_parts.append(f"LT \u03c3: {lt_std}")
        edge_data["hover_text"] = " | ".join(hover_parts)

        elements.append({"data": edge_data})

    return elements


def build_graph_component(
    data: DashboardData,
    component_id: str = "overview-network-graph",
) -> cyto.Cytoscape:
    """Build a Cytoscape Dash component for the supply network graph.

    Parameters
    ----------
    data:
        Dashboard data with graph_nodes/graph_edges populated.
    component_id:
        HTML id for the Cytoscape component.
    """
    elements = build_cytoscape_elements(data)

    return cyto.Cytoscape(
        id=component_id,
        elements=elements,
        layout={"name": "preset"},
        stylesheet=_STYLESHEET,
        style={"width": "100%", "height": "400px"},
        userZoomingEnabled=True,
        userPanningEnabled=True,
        boxSelectionEnabled=False,
    )


__all__ = [
    "build_cytoscape_elements",
    "build_graph_component",
]
