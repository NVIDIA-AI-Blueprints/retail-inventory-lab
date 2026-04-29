"""Realized Demand & Lead-Time distributions page."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dash_bootstrap_components as dbc
from dash import Input, Output, callback, dcc, html, register_page

from inventory_lab.dashboard.components.figures import distribution_histogram
from inventory_lab.dashboard.data_loader import DashboardData, get_cached_data

if TYPE_CHECKING:
    import torch

register_page(__name__, path="/realizations", name="Realizations")  # type: ignore[no-untyped-call]

_NO_TRAJECTORY_MSG = (
    "Trajectory data is not available for this evaluation run. "
    "To enable trajectory storage, re-run the evaluation with "
    "store_trajectories=True."
)


def layout() -> html.Div:
    """Build the realizations page layout."""
    data = get_cached_data()

    if not data.has_trajectories:
        return html.Div(
            [
                html.H3("Realized Demand & Lead Times"),
                html.Hr(),
                dbc.Alert(_NO_TRAJECTORY_MSG, color="info", className="mt-4"),
            ]
        )

    demand = data.trajectories.get("demand")
    lead_times = data.trajectories.get("lead_times")

    # --- Demand filter options ---
    retailer_opts: list[dict[str, str | int]] = [
        {"label": "All Retailers", "value": -1},
    ]
    for r_idx in data.retailer_node_indices:
        label = _node_display_label(data, r_idx)
        # Use the retailer dimension index (position in retailer list)
        r_dim = data.retailer_node_indices.index(r_idx)
        retailer_opts.append({"label": label, "value": r_dim})

    sku_opts_demand = _sku_options(data, demand, dim_idx=3, label="All SKUs")

    # --- Lead-time filter options ---
    edge_opts: list[dict[str, str | int]] = [
        {"label": "All Edges", "value": -1},
    ]
    for e_idx, label in enumerate(data.edge_labels_by_idx):
        edge_opts.append({"label": label, "value": e_idx})

    sku_opts_lt = _sku_options(data, lead_times, dim_idx=3, label="All SKUs")

    has_demand = demand is not None
    has_lead_times = lead_times is not None

    children = [
        html.H3("Realized Demand & Lead Times"),
        html.Hr(),
    ]

    # --- Demand section ---
    if has_demand:
        children.extend(
            [
                html.H4("Demand Distribution", className="mt-3"),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Label("Retailer"),
                                dcc.Dropdown(
                                    id="real-demand-retailer",
                                    options=retailer_opts,
                                    value=-1,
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
                                    id="real-demand-sku",
                                    options=sku_opts_demand,
                                    value=-1,
                                    clearable=False,
                                    style={"color": "#000"},
                                ),
                            ],
                            md=3,
                        ),
                    ],
                    className="mb-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(id="real-demand-hist"), md=12),
                    ]
                ),
            ]
        )
    else:
        children.append(
            dbc.Alert("No demand trajectory data available.", color="warning"),
        )

    # --- Lead-time section ---
    if has_lead_times:
        children.extend(
            [
                html.H4("Lead-Time Distribution", className="mt-4"),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Label("Edge"),
                                dcc.Dropdown(
                                    id="real-lt-edge",
                                    options=edge_opts,
                                    value=-1,
                                    clearable=False,
                                    style={"color": "#000"},
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                dbc.Label("SKU"),
                                dcc.Dropdown(
                                    id="real-lt-sku",
                                    options=sku_opts_lt,
                                    value=-1,
                                    clearable=False,
                                    style={"color": "#000"},
                                ),
                            ],
                            md=3,
                        ),
                    ],
                    className="mb-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(id="real-lt-hist"), md=12),
                    ]
                ),
            ]
        )
    elif has_demand:
        children.append(
            dbc.Alert(
                "No lead-time trajectory data available. "
                "Re-run with a newer version to capture lead times.",
                color="warning",
                className="mt-4",
            ),
        )

    return html.Div(children)


# ---------------------------------------------------------------------------
# Demand callback
# ---------------------------------------------------------------------------


@callback(
    Output("real-demand-hist", "figure"),
    Input("real-demand-retailer", "value"),
    Input("real-demand-sku", "value"),
    prevent_initial_call=False,
)
def update_demand_histogram(
    retailer: int,
    sku: int,
) -> object:
    """Update the demand distribution histogram based on filters."""
    data = get_cached_data()
    demand = data.trajectories.get("demand")
    if demand is None:
        from inventory_lab.dashboard.components.figures import _empty_figure

        return _empty_figure("No demand data")

    # demand shape: (B, T, N_ret, K)
    title_parts = ["Realized Demand Distribution"]
    values = _select_eligible_demand_values(data, demand, retailer, sku)
    if retailer >= 0:
        title_parts.append(_retailer_label(data, retailer))
    if sku >= 0:
        title_parts.append(_sku_label(data, sku))

    return distribution_histogram(
        values,
        " — ".join(title_parts),
        "Demand",
    )


# ---------------------------------------------------------------------------
# Lead-time callback
# ---------------------------------------------------------------------------


@callback(
    Output("real-lt-hist", "figure"),
    Input("real-lt-edge", "value"),
    Input("real-lt-sku", "value"),
    prevent_initial_call=False,
)
def update_lead_time_histogram(
    edge: int,
    sku: int,
) -> object:
    """Update the lead-time distribution histogram based on filters."""
    data = get_cached_data()
    lead_times = data.trajectories.get("lead_times")
    if lead_times is None:
        from inventory_lab.dashboard.components.figures import _empty_figure

        return _empty_figure("No lead-time data")

    # lead_times shape: (B, T, E, K)
    values = lead_times
    title_parts = ["Realized Lead-Time Distribution"]
    if edge >= 0:
        values = values[:, :, edge, :]
        if data.edge_labels_by_idx and edge < len(data.edge_labels_by_idx):
            title_parts.append(data.edge_labels_by_idx[edge])
    if sku >= 0:
        values = values[:, :, :, sku] if values.dim() == 4 else values[:, :, sku]
        title_parts.append(_sku_label(data, sku))

    return distribution_histogram(
        values.numpy().ravel(),
        " — ".join(title_parts),
        "Lead Time (periods)",
        nbins=30,
        color="#00CC96",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _node_display_label(data: DashboardData, node_idx: int) -> str:
    labels: list[str] = getattr(data, "node_display_labels_by_idx", [])
    if 0 <= node_idx < len(labels):
        return labels[node_idx]
    return f"Node {node_idx}"


def _sku_label(data: DashboardData, sku_idx: int) -> str:
    if data.sku_ids_by_idx and 0 <= sku_idx < len(data.sku_ids_by_idx):
        return f"SKU {data.sku_ids_by_idx[sku_idx]}"
    return f"SKU {sku_idx}"


def _retailer_label(data: DashboardData, retailer_dim: int) -> str:
    if retailer_dim < len(data.retailer_node_indices):
        node_idx = data.retailer_node_indices[retailer_dim]
        return _node_display_label(data, node_idx)
    return f"Retailer {retailer_dim}"


def _select_eligible_demand_values(
    data: DashboardData,
    demand: object,
    retailer: int,
    sku: int,
) -> object:
    """Return flattened demand values filtered to eligible retailer-SKU pairs."""
    import torch

    if not isinstance(demand, torch.Tensor) or demand.dim() != 4:
        return demand

    values = demand
    if retailer >= 0:
        values = values[:, :, retailer : retailer + 1, :]
    if sku >= 0:
        values = values[:, :, :, sku : sku + 1]

    eligibility = _retailer_sku_eligibility_mask(data, demand)
    if eligibility is None:
        return values.numpy().ravel()

    selected_mask = eligibility
    if retailer >= 0:
        selected_mask = selected_mask[retailer : retailer + 1, :]
    if sku >= 0:
        selected_mask = selected_mask[:, sku : sku + 1]

    expanded_mask = selected_mask.view(1, 1, *selected_mask.shape).expand_as(values)
    return values[expanded_mask].numpy()


def _retailer_sku_eligibility_mask(
    data: DashboardData,
    demand: object,
) -> torch.Tensor | None:
    """Return a ``(N_ret, K)`` eligibility mask when metadata is available."""
    import torch

    if not isinstance(demand, torch.Tensor) or demand.dim() != 4:
        return None

    if (
        not data.retailer_node_indices
        or not data.node_labels_by_idx
        or not data.sku_ids_by_idx
        or not data.serviceable_sku_ids_by_node
    ):
        return None

    num_retailers = demand.shape[2]
    num_skus = demand.shape[3]
    if len(data.retailer_node_indices) < num_retailers or len(data.sku_ids_by_idx) < num_skus:
        return None

    mask = torch.zeros((num_retailers, num_skus), dtype=torch.bool)
    for retailer_dim in range(num_retailers):
        node_idx = data.retailer_node_indices[retailer_dim]
        if not (0 <= node_idx < len(data.node_labels_by_idx)):
            return None
        node_name = data.node_labels_by_idx[node_idx]
        serviceable = data.serviceable_sku_ids_by_node.get(node_name)
        if serviceable is None:
            return None
        serviceable_set = set(serviceable)
        for sku_idx in range(num_skus):
            mask[retailer_dim, sku_idx] = data.sku_ids_by_idx[sku_idx] in serviceable_set
    return mask


def _sku_options(
    data: DashboardData,
    tensor: object,
    dim_idx: int,
    label: str,
) -> list[dict[str, str | int]]:
    """Build SKU dropdown options from data metadata or tensor shape."""
    import torch

    opts: list[dict[str, str | int]] = [{"label": label, "value": -1}]

    num_skus = 0
    if isinstance(tensor, torch.Tensor) and tensor.dim() > dim_idx:
        num_skus = tensor.shape[dim_idx]

    if data.sku_ids_by_idx:
        for k_idx, sku_id in enumerate(data.sku_ids_by_idx):
            if k_idx < num_skus or num_skus == 0:
                opts.append({"label": f"SKU {sku_id}", "value": k_idx})
    else:
        for k in range(num_skus):
            opts.append({"label": f"SKU {k}", "value": k})

    return opts
