"""Trajectory viewer page — time-series charts for per-step data."""

from __future__ import annotations

from typing import Any

import dash_bootstrap_components as dbc
from dash import Input, Output, callback, dcc, html, register_page

from inventory_lab.dashboard.components.figures import (
    trajectory_line,
    trajectory_line_aggregate,
)
from inventory_lab.dashboard.data_loader import DashboardData, get_cached_data

register_page(__name__, path="/trajectories", name="Trajectories")  # type: ignore[no-untyped-call]

_NO_TRAJECTORY_MSG = (
    "Trajectory data is not available for this evaluation run. "
    "To enable trajectory storage, re-run the evaluation with "
    "store_trajectories=True."
)


def layout() -> html.Div:
    """Build the trajectory viewer page layout."""
    data = get_cached_data()

    if not data.has_trajectories:
        return html.Div(
            [
                html.H3("Trajectory Viewer"),
                html.Hr(),
                dbc.Alert(_NO_TRAJECTORY_MSG, color="info", className="mt-4"),
            ]
        )

    inv_data = data.trajectories.get("inventory")
    num_episodes = inv_data.shape[0] if inv_data is not None else 0
    num_nodes = inv_data.shape[2] if inv_data is not None and inv_data.dim() >= 3 else 0

    episode_opts: list[dict[str, str | int]] = [
        {"label": "All Episodes (Mean ± Std)", "value": "aggregate"},
    ]
    episode_opts += [{"label": f"Episode {i}", "value": i} for i in range(min(num_episodes, 20))]
    node_opts = [{"label": _node_label_for_display(data, i), "value": i} for i in range(num_nodes)]

    initial_sku_opts = _sku_options_for_node(data, 0)

    return html.Div(
        [
            html.H3("Trajectory Viewer"),
            html.Hr(),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Label("Episode"),
                            dcc.Dropdown(
                                id="traj-episode",
                                options=episode_opts,
                                value="aggregate",
                                clearable=False,
                                style={"color": "#000"},
                            ),
                        ],
                        md=3,
                    ),
                    dbc.Col(
                        [
                            dbc.Label("Node"),
                            dcc.Dropdown(
                                id="traj-node",
                                options=node_opts,
                                value=0,
                                clearable=False,
                                style={"color": "#000"},
                            ),
                        ],
                        md=3,
                    ),
                    dbc.Col(
                        [
                            dbc.Label("SKU"),
                            dcc.Dropdown(
                                id="traj-sku",
                                options=initial_sku_opts,
                                value=initial_sku_opts[0]["value"] if initial_sku_opts else 0,
                                clearable=False,
                                style={"color": "#000"},
                            ),
                        ],
                        md=3,
                    ),
                ],
                className="mb-4",
            ),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(id="traj-inventory"), md=6),
                    dbc.Col(dcc.Graph(id="traj-demand"), md=6),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(dcc.Graph(id="traj-costs"), md=6),
                    dbc.Col(dcc.Graph(id="traj-actions"), md=6),
                ],
                className="mt-2",
            ),
        ]
    )


@callback(
    Output("traj-sku", "options"),
    Output("traj-sku", "value"),
    Input("traj-node", "value"),
)
def update_sku_options(node: int) -> tuple[list[dict[str, str | int]], int]:
    """Filter SKU dropdown to only serviceable SKUs for the selected node."""
    data = get_cached_data()
    opts = _sku_options_for_node(data, node)
    value = opts[0]["value"] if opts else 0
    return opts, int(value)


@callback(
    Output("traj-inventory", "figure"),
    Output("traj-demand", "figure"),
    Output("traj-costs", "figure"),
    Output("traj-actions", "figure"),
    Input("traj-episode", "value"),
    Input("traj-node", "value"),
    Input("traj-sku", "value"),
)
def update_trajectories(
    episode: int | str,
    node: int,
    sku: int,
) -> tuple[object, object, object, object]:
    """Update trajectory charts based on selected episode/node/sku."""
    data = get_cached_data()
    traj = data.trajectories
    node_label = _node_label_for_display(data, node)
    sku_label = _sku_label(data, sku)
    aggregate = episode == "aggregate"
    ep_idx = 0 if aggregate else int(episode)

    inv_aa = traj.get("inventory_after_arrivals")
    if aggregate:
        inv_fig = trajectory_line_aggregate(
            traj.get("inventory"),
            node,
            sku,
            "inventory",
            f"Inventory ({node_label}, {sku_label})",
        )
        if inv_aa is not None:
            _overlay_inventory_after_arrivals_aggregate(inv_fig, inv_aa, node, sku)
    else:
        inv_fig = trajectory_line(
            traj.get("inventory"),
            ep_idx,
            node,
            sku,
            "inventory",
            f"Inventory ({node_label}, {sku_label})",
        )
        if inv_aa is not None:
            _overlay_inventory_after_arrivals(inv_fig, inv_aa, ep_idx, node, sku)

    retailer_dim = _node_to_retailer_dim(data, node)
    if retailer_dim is not None:
        if aggregate:
            demand_fig = _demand_and_lost_sales_aggregate(
                traj.get("demand"),
                traj.get("lost_sales"),
                retailer_dim,
                sku,
                f"Demand & Lost Sales ({node_label}, {sku_label})",
            )
        else:
            demand_fig = _demand_and_lost_sales_figure(
                traj.get("demand"),
                traj.get("lost_sales"),
                ep_idx,
                retailer_dim,
                sku,
                f"Demand & Lost Sales ({node_label}, {sku_label})",
            )
    else:
        demand_fig = _no_demand_figure(
            f"Demand & Lost Sales ({node_label}, {sku_label})",
        )

    costs_nk = traj.get("costs_by_node_sku")
    if aggregate:
        if costs_nk is not None:
            cost_fig = trajectory_line_aggregate(
                costs_nk,
                node,
                sku,
                "costs_by_node_sku",
                f"Cumulative Cost by Component ({node_label}, {sku_label})",
            )
        else:
            cost_fig = trajectory_line_aggregate(
                traj.get("costs"),
                0,
                0,
                "costs",
                "Cumulative Cost by Component (Global)",
            )
    else:
        if costs_nk is not None:
            cost_fig = trajectory_line(
                costs_nk,
                ep_idx,
                node,
                sku,
                "costs_by_node_sku",
                f"Cumulative Cost by Component ({node_label}, {sku_label})",
            )
        else:
            cost_fig = trajectory_line(
                traj.get("costs"),
                ep_idx,
                0,
                0,
                "costs",
                "Cumulative Cost by Component (Global)",
            )

    actions_nk = traj.get("actions_by_node_sku")
    if aggregate:
        if actions_nk is not None:
            action_fig = trajectory_line_aggregate(
                actions_nk,
                node,
                sku,
                "actions_by_node_sku",
                f"Inbound Replenishment ({node_label}, {sku_label})",
            )
        else:
            action_fig = trajectory_line_aggregate(
                traj.get("actions"),
                0,
                0,
                "actions",
                "Total Replenishment Actions (Global)",
            )
    else:
        if actions_nk is not None:
            action_fig = trajectory_line(
                actions_nk,
                ep_idx,
                node,
                sku,
                "actions_by_node_sku",
                f"Inbound Replenishment ({node_label}, {sku_label})",
            )
        else:
            action_fig = trajectory_line(
                traj.get("actions"),
                ep_idx,
                0,
                0,
                "actions",
                "Total Replenishment Actions (Global)",
            )

    return inv_fig, demand_fig, cost_fig, action_fig


def _sku_options_for_node(data: DashboardData, node_idx: int) -> list[dict[str, str | int]]:
    """Return SKU dropdown options filtered to serviceable SKUs for this node."""
    node_name = ""
    if 0 <= node_idx < len(data.node_labels_by_idx):
        node_name = data.node_labels_by_idx[node_idx]

    serviceable = data.serviceable_sku_ids_by_node.get(node_name)
    if serviceable and data.sku_ids_by_idx:
        opts: list[dict[str, str | int]] = []
        for k_idx, sku_id in enumerate(data.sku_ids_by_idx):
            if sku_id in serviceable:
                opts.append({"label": f"SKU {sku_id}", "value": k_idx})
        if opts:
            return opts

    # Fallback: show all SKU indices
    inv_data = data.trajectories.get("inventory")
    num_skus = inv_data.shape[3] if inv_data is not None and inv_data.dim() >= 4 else 0
    if data.sku_ids_by_idx:
        return [
            {"label": f"SKU {data.sku_ids_by_idx[i]}", "value": i}
            for i in range(min(num_skus, len(data.sku_ids_by_idx)))
        ]
    return [{"label": f"SKU {i}", "value": i} for i in range(num_skus)]


def _node_label_for_display(data: DashboardData, node_idx: int) -> str:
    """Return UI label for node index with legacy fallback."""
    labels: list[str] = getattr(data, "node_display_labels_by_idx", [])
    if 0 <= node_idx < len(labels):
        return labels[node_idx]
    return f"Node {node_idx}"


def _sku_label(data: DashboardData, sku_idx: int) -> str:
    """Return a display label for a SKU index."""
    if data.sku_ids_by_idx and 0 <= sku_idx < len(data.sku_ids_by_idx):
        return f"SKU {data.sku_ids_by_idx[sku_idx]}"
    return f"SKU {sku_idx}"


def _no_demand_figure(title: str) -> object:
    """Return an empty figure for non-retailer nodes."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(
        text="No demand at this node (not a retailer)",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color="gray"),
    )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def _node_to_retailer_dim(data: DashboardData, node_idx: int) -> int | None:
    """Map a global node index to the retailer dimension index, or None."""
    if not data.retailer_node_indices:
        return None
    try:
        return data.retailer_node_indices.index(node_idx)
    except ValueError:
        return None


def _demand_and_lost_sales_aggregate(
    demand_data: object,
    lost_sales_data: object,
    retailer_dim: int,
    sku_idx: int,
    title: str,
) -> object:
    """Mean ± STD aggregate demand chart with lost-sales overlay."""
    import numpy as np
    import plotly.graph_objects as go
    import torch

    fig = go.Figure()

    for tensor, name, color in [
        (demand_data, "Demand", "#636EFA"),
        (lost_sales_data, "Lost Sales", "#EF553B"),
    ]:
        if tensor is None or not isinstance(tensor, torch.Tensor) or tensor.dim() != 4:
            continue
        r_idx = min(retailer_dim, tensor.shape[2] - 1)
        k_idx = min(sku_idx, tensor.shape[3] - 1)
        all_ep = tensor[:, :, r_idx, k_idx].float()  # (B, T)
        mean = all_ep.mean(dim=0).numpy()
        std = all_ep.std(dim=0).numpy()
        T = len(mean)
        steps = list(range(T))
        upper = mean + std
        lower = mean - std

        r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
        fill_rgba = f"rgba({r},{g},{b},0.18)"
        x_rev = list(reversed(steps))
        lower_rev = list(np.flip(lower))

        fig.add_trace(
            go.Scatter(
                x=steps + x_rev,
                y=list(upper) + lower_rev,
                fill="toself",
                fillcolor=fill_rgba,
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=False,
                hoverinfo="skip",
                name=f"{name} \u00b11std",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=list(mean),
                mode="lines",
                name=name,
                line=dict(color=color),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Step",
        yaxis_title="Demand",
        template="plotly_dark",
    )
    return fig


def _demand_and_lost_sales_figure(
    demand_data: object,
    lost_sales_data: object,
    episode_idx: int,
    retailer_dim: int,
    sku_idx: int,
    title: str,
) -> object:
    """Build a demand chart with lost-sales overlay using the correct retailer dim."""
    import plotly.graph_objects as go
    import torch

    fig = go.Figure()
    template = "plotly_dark"

    for tensor, name, color in [
        (demand_data, "Demand", "#636EFA"),
        (lost_sales_data, "Lost Sales", "#EF553B"),
    ]:
        if tensor is None or not isinstance(tensor, torch.Tensor) or tensor.dim() != 4:
            continue
        r_idx = min(retailer_dim, tensor.shape[2] - 1)
        k_idx = min(sku_idx, tensor.shape[3] - 1)
        series = tensor[episode_idx, :, r_idx, k_idx].numpy()
        steps = list(range(len(series)))
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=series,
                mode="lines",
                name=name,
                line=dict(color=color),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Step",
        yaxis_title="Demand",
        template=template,
    )
    return fig


def _overlay_inventory_after_arrivals(
    fig: Any,  # plotly.graph_objects.Figure — plotly ships no type stubs
    inv_aa: object,
    episode_idx: int,
    node_idx: int,
    sku_idx: int,
) -> None:
    """Add a dashed line for inventory-after-arrivals on an existing inventory figure."""
    import plotly.graph_objects as go
    import torch

    if not isinstance(inv_aa, torch.Tensor) or inv_aa.dim() != 4:
        return
    n_idx = min(node_idx, inv_aa.shape[2] - 1)
    k_idx = min(sku_idx, inv_aa.shape[3] - 1)
    series = inv_aa[episode_idx, :, n_idx, k_idx].numpy()
    steps = list(range(len(series)))
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=series,
            mode="lines",
            name="After Arrivals (Pre-Demand)",
            line=dict(color="#FFA15A", dash="dash"),
        )
    )
    # Rename the existing trace for clarity
    if fig.data:
        fig.data[0].name = "End-of-Period"


def _overlay_inventory_after_arrivals_aggregate(
    fig: Any,  # plotly.graph_objects.Figure — plotly ships no type stubs
    inv_aa: object,
    node_idx: int,
    sku_idx: int,
) -> None:
    """Add a dashed mean line for inventory-after-arrivals on an aggregate inventory figure."""
    import torch

    if not isinstance(inv_aa, torch.Tensor) or inv_aa.dim() != 4:
        return
    n_idx = min(node_idx, inv_aa.shape[2] - 1)
    k_idx = min(sku_idx, inv_aa.shape[3] - 1)
    all_ep = inv_aa[:, :, n_idx, k_idx].float()  # (B, T)
    mean = all_ep.mean(dim=0).numpy()
    steps = list(range(len(mean)))

    import plotly.graph_objects as go

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=list(mean),
            mode="lines",
            name="After Arrivals (Mean)",
            line=dict(color="#FFA15A", dash="dash"),
        )
    )
    # Rename the existing mean trace for clarity
    for trace in fig.data:
        if getattr(trace, "name", "") == "Inventory":
            trace.name = "End-of-Period (Mean)"
            break
