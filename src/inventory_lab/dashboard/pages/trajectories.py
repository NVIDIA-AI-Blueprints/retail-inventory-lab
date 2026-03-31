"""Trajectory viewer page — time-series charts for per-step data."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Input, Output, callback, dcc, html, register_page

from inventory_lab.dashboard.components.figures import trajectory_line
from inventory_lab.dashboard.data_loader import DashboardData, get_cached_data

register_page(__name__, path="/trajectories", name="Trajectories")

_NO_TRAJECTORY_MSG = (
    "Trajectory data is not available for this evaluation run. "
    "To enable trajectory storage, re-run the evaluation with "
    "store_trajectories=True."
)


def layout() -> html.Div:
    """Build the trajectory viewer page layout."""
    data = get_cached_data()

    if not data.has_trajectories:
        return html.Div([
            html.H3("Trajectory Viewer"),
            html.Hr(),
            dbc.Alert(_NO_TRAJECTORY_MSG, color="info", className="mt-4"),
        ])

    # Determine available dimensions from trajectory data
    inv_data = data.trajectories.get("inventory")
    num_episodes = inv_data.shape[0] if inv_data is not None else 0
    num_nodes = inv_data.shape[2] if inv_data is not None and inv_data.dim() >= 3 else 0
    num_skus = inv_data.shape[3] if inv_data is not None and inv_data.dim() >= 4 else 0

    episode_opts = [{"label": f"Episode {i}", "value": i}
                    for i in range(min(num_episodes, 100))]
    node_opts = [
        {"label": _node_label_for_display(data, i), "value": i}
        for i in range(num_nodes)
    ]
    sku_opts = [{"label": f"SKU {i}", "value": i} for i in range(num_skus)]

    return html.Div([
        html.H3("Trajectory Viewer"),
        html.Hr(),
        dbc.Row([
            dbc.Col([
                dbc.Label("Episode"),
                dcc.Dropdown(id="traj-episode", options=episode_opts,
                             value=0, clearable=False, style={"color": "#000"}),
            ], md=3),
            dbc.Col([
                dbc.Label("Node"),
                dcc.Dropdown(id="traj-node", options=node_opts,
                             value=0, clearable=False, style={"color": "#000"}),
            ], md=3),
            dbc.Col([
                dbc.Label("SKU"),
                dcc.Dropdown(id="traj-sku", options=sku_opts,
                             value=0, clearable=False, style={"color": "#000"}),
            ], md=3),
        ], className="mb-4"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="traj-inventory"), md=6),
            dbc.Col(dcc.Graph(id="traj-demand"), md=6),
        ]),
        dbc.Row([
            dbc.Col(dcc.Graph(id="traj-costs"), md=6),
            dbc.Col(dcc.Graph(id="traj-actions"), md=6),
        ], className="mt-2"),
    ])


@callback(  # type: ignore[untyped-decorator]
    Output("traj-inventory", "figure"),
    Output("traj-demand", "figure"),
    Output("traj-costs", "figure"),
    Output("traj-actions", "figure"),
    Input("traj-episode", "value"),
    Input("traj-node", "value"),
    Input("traj-sku", "value"),
)
def update_trajectories(episode: int, node: int, sku: int):  # type: ignore[no-untyped-def]
    """Update trajectory charts based on selected episode/node/sku."""
    data = get_cached_data()
    traj = data.trajectories
    node_label = _node_label_for_display(data, node)

    inv_fig = trajectory_line(
        traj.get("inventory"), episode, node, sku,
        "inventory", f"On-Hand Inventory ({node_label}, SKU {sku})",
    )
    demand_fig = trajectory_line(
        traj.get("demand"), episode, node, sku,
        "demand", f"Demand & Lost Sales ({node_label}, SKU {sku})",
    )
    cost_fig = trajectory_line(
        traj.get("costs"), episode, 0, 0,
        "costs", "Cumulative Cost by Component",
    )
    action_fig = trajectory_line(
        traj.get("actions"), episode, 0, 0,
        "actions", "Total Replenishment Actions",
    )

    return inv_fig, demand_fig, cost_fig, action_fig


def _node_label_for_display(data: DashboardData, node_idx: int) -> str:
    """Return UI label for node index with legacy fallback."""
    labels = getattr(data, "node_display_labels_by_idx", [])
    if 0 <= node_idx < len(labels):
        return labels[node_idx]
    return f"Node {node_idx}"
