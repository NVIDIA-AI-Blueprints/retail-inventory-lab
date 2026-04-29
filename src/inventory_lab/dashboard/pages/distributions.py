"""Distributions page — cost distribution and tail-risk panels."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dash_table, dcc, html, register_page

from inventory_lab.dashboard.components.figures import (
    component_violin,
    cost_ecdf,
    cost_histogram,
)
from inventory_lab.dashboard.data_loader import get_cached_data

register_page(__name__, path="/distributions", name="Distributions")  # type: ignore[no-untyped-call]


def layout() -> html.Div:
    """Build the distributions page layout."""
    data = get_cached_data()
    metrics = data.summary.get("metrics", {})
    episodes = data.episodes

    # Extract VaR/CVaR for annotations
    var_95 = metrics.get("var_95", {}).get("value")
    cvar_95 = metrics.get("cvar_95", {}).get("value")

    # Quantile table
    quantile_data = []
    if "total_cost" in episodes.columns:
        tc = episodes["total_cost"]
        quantile_data = [
            {"Quantile": "5th", "Value": f"{tc.quantile(0.05):,.1f}"},
            {"Quantile": "25th", "Value": f"{tc.quantile(0.25):,.1f}"},
            {"Quantile": "50th", "Value": f"{tc.quantile(0.50):,.1f}"},
            {"Quantile": "75th", "Value": f"{tc.quantile(0.75):,.1f}"},
            {"Quantile": "95th", "Value": f"{tc.quantile(0.95):,.1f}"},
        ]

    return html.Div(
        [
            html.H3("Cost Distributions & Tail Risk"),
            html.Hr(),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Graph(figure=cost_histogram(episodes, var_95, cvar_95)),
                        md=6,
                    ),
                    dbc.Col(
                        dcc.Graph(figure=cost_ecdf(episodes, var_95)),
                        md=6,
                    ),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Graph(figure=component_violin(episodes)),
                        md=8,
                    ),
                    dbc.Col(
                        [
                            html.H5("Total Cost Quantiles"),
                            dash_table.DataTable(  # type: ignore[attr-defined]
                                data=quantile_data,
                                columns=[
                                    {"name": "Quantile", "id": "Quantile"},
                                    {"name": "Value", "id": "Value"},
                                ],
                                style_header={"backgroundColor": "#333", "color": "white"},
                                style_cell={"backgroundColor": "#222", "color": "white"},
                            ),
                        ],
                        md=4,
                    ),
                ],
                className="mt-4",
            ),
        ]
    )
