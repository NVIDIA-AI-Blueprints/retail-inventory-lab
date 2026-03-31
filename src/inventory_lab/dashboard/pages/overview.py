"""Overview page — KPI summary cards and cost decomposition."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html, register_page

from inventory_lab.dashboard.components.figures import (
    cost_decomposition_bar,
    cost_waterfall,
    kpi_card_value,
)
from inventory_lab.dashboard.data_loader import get_cached_data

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
                dbc.Card([
                    dbc.CardHeader(label),
                    dbc.CardBody(html.H4(value_str, className="card-title")),
                ]),
                md=2,
            )
        )

    # Experiment info
    exp_name = data.summary.get("experiment_name", "Unknown")
    num_eps = data.summary.get("num_episodes", len(data.episodes))

    return html.Div([
        html.H3(f"Evaluation Overview — {exp_name}"),
        html.P(f"{num_eps} episodes"),
        html.Hr(),
        dbc.Row(cards, className="mb-4"),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=cost_decomposition_bar(data.episodes)), md=6),
            dbc.Col(dcc.Graph(figure=cost_waterfall(data.episodes)), md=6),
        ]),
    ])
