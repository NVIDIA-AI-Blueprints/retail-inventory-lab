"""Node & SKU drill-down page."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, callback, dcc, html, register_page

from inventory_lab.dashboard.components.figures import (
    fill_rate_by_node_sku,
    stockout_heatmap,
)
from inventory_lab.dashboard.data_loader import (
    DashboardData,
    format_node_display_name,
    get_cached_data,
)

register_page(__name__, path="/node-sku", name="Node & SKU")  # type: ignore[no-untyped-call]


def layout() -> html.Div:
    """Build the node/SKU drill-down page layout."""
    data = get_cached_data()
    ns = data.node_sku_kpis

    nodes = sorted(ns["node"].unique()) if not ns.empty else []
    label_map = _node_label_map(data, ns)
    node_options = [{"label": label_map.get(n, n), "value": n} for n in nodes]

    return html.Div(
        [
            html.H3("Node & SKU Drill-Down"),
            html.Hr(),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Label("Filter by Node"),
                            dcc.Dropdown(
                                id="ns-node-dropdown",
                                options=node_options,
                                value=None,
                                placeholder="All nodes",
                                style={"color": "#000"},
                            ),
                        ],
                        md=4,
                    ),
                ],
                className="mb-4",
            ),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(id="ns-fill-rate-chart"), md=6),
                    dbc.Col(dcc.Graph(id="ns-heatmap-chart"), md=6),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(id="ns-service-level-table", md=12),
                ],
                className="mt-4",
            ),
        ]
    )


@callback(
    Output("ns-fill-rate-chart", "figure"),
    Output("ns-heatmap-chart", "figure"),
    Output("ns-service-level-table", "children"),
    Input("ns-node-dropdown", "value"),
)
def update_node_sku(selected_node: str | None):  # type: ignore[no-untyped-def]
    """Update charts based on node filter."""
    data = get_cached_data()
    ns = data.node_sku_kpis
    label_map = _node_label_map(data, ns)

    if selected_node:
        ns = ns[ns["node"] == selected_node]

    fill_fig = fill_rate_by_node_sku(
        ns,
        node_label_map=label_map,
        all_sku_ids=data.sku_ids_by_idx or None,
        serviceable_sku_ids_by_node=data.serviceable_sku_ids_by_node or None,
    )
    heat_fig = stockout_heatmap(
        ns,
        node_label_map=label_map,
        all_sku_ids=data.sku_ids_by_idx or None,
        serviceable_sku_ids_by_node=data.serviceable_sku_ids_by_node or None,
    )

    # Per-node service level comparison table
    if not ns.empty:
        service_by_node = ns.groupby("node")["fill_rate"].mean().reset_index()
        service_by_node["node"] = service_by_node["node"].map(
            lambda n: label_map.get(str(n), format_node_display_name(str(n)))
        )
        service_by_node.columns = ["Node", "Avg Fill Rate"]
        service_by_node["Avg Fill Rate"] = service_by_node["Avg Fill Rate"].map(
            lambda x: f"{x:.4f}"
        )
        table = dbc.Table.from_dataframe(
            service_by_node,
            striped=True,
            bordered=True,
            hover=True,
            color="dark",
        )
    else:
        table = html.P("No data available for selected filter.", className="text-muted")

    return fill_fig, heat_fig, table


def _node_label_map(data: DashboardData, ns: pd.DataFrame) -> dict[str, str]:
    """Map canonical node names to display labels for UI."""
    mapping: dict[str, str] = {}
    if ns.empty or "node" not in ns.columns:
        return mapping

    # Prefer stable node_idx -> label mapping from serialized metadata.
    if "node_idx" in ns.columns and data.node_display_labels_by_idx:
        unique_pairs = ns[["node", "node_idx"]].drop_duplicates()
        for row in unique_pairs.itertuples(index=False):
            node_name = str(row.node)
            node_idx = int(row.node_idx)
            if 0 <= node_idx < len(data.node_display_labels_by_idx):
                mapping[node_name] = data.node_display_labels_by_idx[node_idx]

    # Fallback formatting for any unresolved node names.
    for node_name in ns["node"].unique():
        node_name_str = str(node_name)
        if node_name_str not in mapping:
            mapping[node_name_str] = format_node_display_name(node_name_str)

    return mapping
