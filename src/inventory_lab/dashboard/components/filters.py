"""Shared filter dropdown components for the KPI dashboard."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc


def node_dropdown(node_options: list[str], component_id: str = "node-dropdown") -> dbc.Col:
    """Create a node selector dropdown."""
    return dbc.Col(
        [
            dbc.Label("Node"),
            dcc.Dropdown(
                id=component_id,
                options=[{"label": n, "value": n} for n in node_options],
                value=node_options[0] if node_options else None,
                clearable=False,
                style={"color": "#000"},
            ),
        ],
        md=4,
    )


def sku_dropdown(sku_options: list[int], component_id: str = "sku-dropdown") -> dbc.Col:
    """Create a SKU selector dropdown."""
    return dbc.Col(
        [
            dbc.Label("SKU"),
            dcc.Dropdown(
                id=component_id,
                options=[{"label": f"SKU {s}", "value": s} for s in sku_options],
                value=sku_options[0] if sku_options else None,
                clearable=False,
                style={"color": "#000"},
            ),
        ],
        md=4,
    )


def episode_dropdown(num_episodes: int, component_id: str = "episode-dropdown") -> dbc.Col:
    """Create an episode selector dropdown."""
    options = list(range(min(num_episodes, 100)))  # Cap at 100 for UI sanity
    return dbc.Col(
        [
            dbc.Label("Episode"),
            dcc.Dropdown(
                id=component_id,
                options=[{"label": f"Episode {e}", "value": e} for e in options],
                value=0,
                clearable=False,
                style={"color": "#000"},
            ),
        ],
        md=4,
    )


__all__ = ["episode_dropdown", "node_dropdown", "sku_dropdown"]
