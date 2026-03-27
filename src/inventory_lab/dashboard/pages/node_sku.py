"""Node & SKU drill-down page."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Input, Output, callback, dcc, html, register_page

from inventory_lab.dashboard.components.figures import (
    fill_rate_by_node_sku,
    stockout_heatmap,
)
from inventory_lab.dashboard.data_loader import get_cached_data

register_page(__name__, path="/node-sku", name="Node & SKU")


def layout() -> html.Div:
    """Build the node/SKU drill-down page layout."""
    data = get_cached_data()
    ns = data.node_sku_kpis

    nodes = sorted(ns["node"].unique()) if not ns.empty else []
    node_options = [{"label": n, "value": n} for n in nodes]

    return html.Div([
        html.H3("Node & SKU Drill-Down"),
        html.Hr(),
        dbc.Row([
            dbc.Col([
                dbc.Label("Filter by Node"),
                dcc.Dropdown(
                    id="ns-node-dropdown",
                    options=node_options,
                    value=None,
                    placeholder="All nodes",
                    style={"color": "#000"},
                ),
            ], md=4),
        ], className="mb-4"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="ns-fill-rate-chart"), md=6),
            dbc.Col(dcc.Graph(id="ns-heatmap-chart"), md=6),
        ]),
        dbc.Row([
            dbc.Col(id="ns-service-level-table", md=12),
        ], className="mt-4"),
    ])


@callback(  # type: ignore[untyped-decorator]
    Output("ns-fill-rate-chart", "figure"),
    Output("ns-heatmap-chart", "figure"),
    Output("ns-service-level-table", "children"),
    Input("ns-node-dropdown", "value"),
)
def update_node_sku(selected_node: str | None):  # type: ignore[no-untyped-def]
    """Update charts based on node filter."""
    data = get_cached_data()
    ns = data.node_sku_kpis

    if selected_node:
        ns = ns[ns["node"] == selected_node]

    fill_fig = fill_rate_by_node_sku(ns)
    heat_fig = stockout_heatmap(ns)

    # Per-node service level comparison table
    if not ns.empty:
        service_by_node = ns.groupby("node")["fill_rate"].mean().reset_index()
        service_by_node.columns = ["Node", "Avg Fill Rate"]
        service_by_node["Avg Fill Rate"] = service_by_node["Avg Fill Rate"].map(
            lambda x: f"{x:.4f}"
        )
        table = dbc.Table.from_dataframe(
            service_by_node,
            striped=True,
            bordered=True,
            hover=True,
            dark=True,
        )
    else:
        table = html.P("No data available for selected filter.", className="text-muted")

    return fill_fig, heat_fig, table
