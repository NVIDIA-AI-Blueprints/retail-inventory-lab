"""Overview page — KPI summary cards, cost decomposition, and network graph."""

from __future__ import annotations

from typing import Any

import dash_bootstrap_components as dbc
from dash import Input, Output, callback, dcc, html, register_page

from inventory_lab.dashboard.components.figures import (
    cost_decomposition_bar,
    cost_waterfall,
    kpi_card_value,
)
from inventory_lab.dashboard.components.network_graph import build_graph_component
from inventory_lab.dashboard.data_loader import (
    format_node_display_name,
    get_cached_data,
)

register_page(__name__, path="/", name="Overview")  # type: ignore[no-untyped-call]

# KPI card definitions: (label, metric key)
_KPI_CARDS = [
    ("Total Cost", "total_cost"),
    ("Fill Rate", "fill_rate"),
    ("Service Level", "service_level"),
    ("VaR-95", "var_95"),
    ("CVaR-95", "cvar_95"),
    ("Inventory Turns", "inventory_turns"),
]


def _build_graph_section(data: Any) -> list[Any]:
    """Build the network graph section, or a placeholder if metadata is missing."""
    if not data.graph_nodes:
        return [
            dbc.Row(
                dbc.Col(
                    dbc.Alert(
                        "Network graph metadata not available for this run. "
                        "Re-run evaluation to generate graph metadata.",
                        color="info",
                        id="overview-graph-unavailable",
                    ),
                    md=12,
                ),
                className="mb-4",
            )
        ]

    graph_component = build_graph_component(data)

    return [
        html.Hr(),
        html.H5("Supply Network"),
        html.P(
            "Click a retailer node to see per-SKU demand parameters.",
            className="text-muted small",
        ),
        dbc.Row(
            [
                dbc.Col(graph_component, md=8),
                dbc.Col(
                    dbc.Card(
                        [
                            dbc.CardHeader("Retailer Demand Detail"),
                            dbc.CardBody(
                                html.Div(
                                    "Select a retailer node to view demand parameters.",
                                    id="overview-retailer-detail",
                                    className="text-muted",
                                ),
                            ),
                        ]
                    ),
                    md=4,
                ),
            ],
            className="mb-4",
        ),
    ]


def layout() -> html.Div:
    """Build the overview page layout."""
    data = get_cached_data()
    metrics = data.summary.get("metrics", {})

    # KPI Cards
    cards = []
    for label, key in _KPI_CARDS:
        stats = metrics.get(key, {})
        value_str = kpi_card_value(stats) if stats else "-"
        cards.append(
            dbc.Col(
                dbc.Card(
                    [
                        dbc.CardHeader(label),
                        dbc.CardBody(html.H4(value_str, className="card-title")),
                    ]
                ),
                md=2,
            )
        )

    # Experiment info
    exp_name = data.summary.get("experiment_name", "Unknown")
    num_eps = data.summary.get("num_episodes", len(data.episodes))

    # Graph section
    graph_section = _build_graph_section(data)

    return html.Div(
        [
            html.H3(f"Evaluation Overview — {exp_name}"),
            html.P(f"{num_eps} episodes"),
            html.Hr(),
            dbc.Row(cards, className="mb-4"),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(figure=cost_decomposition_bar(data.episodes)), md=6),
                    dbc.Col(dcc.Graph(figure=cost_waterfall(data.episodes)), md=6),
                ]
            ),
            *graph_section,
        ]
    )


@callback(
    Output("overview-retailer-detail", "children"),
    Input("overview-network-graph", "selectedNodeData"),
    prevent_initial_call=True,
)
def update_retailer_detail(
    selected_nodes: list[dict[str, Any]] | None,
) -> Any:
    """Update the retailer detail panel when a graph node is selected."""
    if not selected_nodes:
        return "Select a retailer node to view demand parameters."

    node_data = selected_nodes[0]
    node_type = node_data.get("node_type", "")
    node_id = node_data.get("id", "")

    if node_type != "retailer":
        display = format_node_display_name(node_id)
        return html.Div(
            [
                html.P(f"{display} ({node_type})", className="fw-bold"),
                html.P("Select a retailer node to see demand detail.", className="text-muted"),
            ]
        )

    data = get_cached_data()
    demand_for_node = [d for d in data.retailer_demand if d.get("node") == node_id]

    display_name = format_node_display_name(node_id)

    if not demand_for_node:
        return html.Div(
            [
                html.P(display_name, className="fw-bold"),
                html.P("No demand parameters available.", className="text-muted"),
            ]
        )

    # Build a table of per-SKU demand parameters
    rows = []
    for d in demand_for_node:
        sku = d.get("sku_id")
        sku_label = f"SKU {sku}" if sku is not None else "All SKUs"
        rows.append(
            html.Tr(
                [
                    html.Td(sku_label),
                    html.Td(f"{d['mean']:.1f}"),
                    html.Td(f"{d['std']:.1f}"),
                ]
            )
        )

    return html.Div(
        [
            html.P(display_name, className="fw-bold mb-2"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("SKU"),
                                html.Th("\u03bc"),
                                html.Th("\u03c3"),
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
                bordered=True,
                size="sm",
                className="mb-0",
            ),
        ]
    )
