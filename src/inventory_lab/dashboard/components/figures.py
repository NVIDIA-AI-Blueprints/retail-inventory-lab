"""Reusable Plotly figure builders for the KPI dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

# Consistent color palette for cost components
COST_COMPONENTS = [
    ("holding_cost", "Holding", "#636EFA"),
    ("lost_sales_cost", "Lost Sales", "#EF553B"),
    ("fixed_cost", "Fixed Order", "#00CC96"),
    ("variable_cost", "Variable Order", "#AB63FA"),
    ("shipping_cost", "Shipping", "#FFA15A"),
]

_TEMPLATE = "plotly_dark"


def kpi_card_value(stats: dict[str, Any]) -> str:
    """Format a KPI stat dict into a display string."""
    if "value" in stats:
        return _fmt(stats["value"])
    mean = stats.get("mean")
    std = stats.get("std")
    if mean is not None and std is not None:
        return f"{_fmt(mean)} ± {_fmt(std)}"
    if mean is not None:
        return _fmt(mean)
    return "-"


def cost_decomposition_bar(episodes: pd.DataFrame) -> go.Figure:
    """Stacked bar chart of the 5 cost components with mean and error bars."""
    fig = go.Figure()
    for col, label, color in COST_COMPONENTS:
        if col in episodes.columns:
            mean_val = episodes[col].mean()
            std_val = episodes[col].std()
            fig.add_trace(
                go.Bar(
                    name=label,
                    x=[label],
                    y=[mean_val],
                    error_y=dict(type="data", array=[std_val], visible=True),
                    marker_color=color,
                )
            )
    fig.update_layout(
        title="Cost Decomposition (Mean ± Std)",
        yaxis_title="Cost",
        barmode="group",
        template=_TEMPLATE,
    )
    return fig


def cost_waterfall(episodes: pd.DataFrame) -> go.Figure:
    """Waterfall chart showing contribution of each component to total cost."""
    means = []
    labels = []
    for col, label, _color in COST_COMPONENTS:
        if col in episodes.columns:
            means.append(episodes[col].mean())
            labels.append(label)

    measures = ["relative"] * len(means) + ["total"]
    labels.append("Total")
    means.append(sum(means))

    fig = go.Figure(
        go.Waterfall(
            x=labels,
            y=[*means[:-1], 0],  # waterfall auto-computes total
            measure=measures,
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Cost Waterfall",
        yaxis_title="Cost",
        template=_TEMPLATE,
    )
    return fig


def cost_histogram(
    episodes: pd.DataFrame,
    var_95: float | None = None,
    cvar_95: float | None = None,
) -> go.Figure:
    """Histogram of total episode cost with VaR/CVaR vertical lines."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=episodes["total_cost"],
            nbinsx=50,
            name="Total Cost",
            marker_color="#636EFA",
            opacity=0.7,
        )
    )
    labels_tight = False
    if (
        var_95 is not None
        and cvar_95 is not None
        and "total_cost" in episodes.columns
        and not episodes.empty
    ):
        # If the tail markers are very close, increase y-shift separation.
        span = float(episodes["total_cost"].max() - episodes["total_cost"].min())
        if span > 0:
            labels_tight = abs(cvar_95 - var_95) <= (0.04 * span)

    var_yshift = 12 if not labels_tight else 24
    cvar_yshift = -12 if not labels_tight else -24

    if var_95 is not None:
        fig.add_vline(
            x=var_95,
            line_dash="dash",
            line_color="#EF553B",
            annotation_text=f"VaR-95: {var_95:,.1f}",
            annotation_position="top right",
            annotation_yshift=var_yshift,
            annotation_bgcolor="rgba(0,0,0,0.65)",
        )
    if cvar_95 is not None:
        fig.add_vline(
            x=cvar_95,
            line_dash="dot",
            line_color="#FFA15A",
            annotation_text=f"CVaR-95: {cvar_95:,.1f}",
            annotation_position="top left",
            annotation_yshift=cvar_yshift,
            annotation_bgcolor="rgba(0,0,0,0.65)",
        )
    fig.update_layout(
        title="Total Cost Distribution",
        xaxis_title="Total Episode Cost",
        yaxis_title="Count",
        template=_TEMPLATE,
    )
    return fig


def cost_ecdf(
    episodes: pd.DataFrame,
    var_95: float | None = None,
) -> go.Figure:
    """Empirical CDF of total cost with shaded tail region."""
    sorted_costs = episodes["total_cost"].sort_values().values
    n = len(sorted_costs)
    cdf = [(i + 1) / n for i in range(n)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sorted_costs,
            y=cdf,
            mode="lines",
            name="ECDF",
            line=dict(color="#636EFA"),
        )
    )

    if var_95 is not None:
        # Shade the tail region (above 95th percentile)
        tail_x = sorted_costs[sorted_costs >= var_95]
        tail_cdf = [c for c, x in zip(cdf, sorted_costs, strict=True) if x >= var_95]
        fig.add_trace(
            go.Scatter(
                x=tail_x,
                y=tail_cdf,
                fill="tozeroy",
                mode="lines",
                name="Tail (>95th)",
                fillcolor="rgba(239, 85, 59, 0.3)",
                line=dict(color="#EF553B"),
            )
        )

    fig.update_layout(
        title="Empirical CDF — Total Cost",
        xaxis_title="Total Episode Cost",
        yaxis_title="Cumulative Probability",
        template=_TEMPLATE,
    )
    return fig


def component_violin(episodes: pd.DataFrame) -> go.Figure:
    """Violin/box plots for each cost component."""
    fig = go.Figure()
    for col, label, color in COST_COMPONENTS:
        if col in episodes.columns:
            fig.add_trace(
                go.Violin(
                    y=episodes[col],
                    name=label,
                    box_visible=True,
                    meanline_visible=True,
                    marker_color=color,
                )
            )
    fig.update_layout(
        title="Per-Component Cost Distributions",
        yaxis_title="Cost",
        template=_TEMPLATE,
    )
    return fig


def fill_rate_by_node_sku(
    node_sku_kpis: pd.DataFrame,
    node_label_map: dict[str, str] | None = None,
    all_sku_ids: list[int] | None = None,
    serviceable_sku_ids_by_node: dict[str, list[int]] | None = None,
) -> go.Figure:
    """Grouped bar chart: fill rate by node, colored by SKU.

    When *all_sku_ids* and *serviceable_sku_ids_by_node* are provided,
    ineligible (node, SKU) pairs render as gaps (``None`` bar values)
    so every SKU occupies a consistent slot across nodes.
    """
    if node_sku_kpis.empty:
        return _empty_figure("No node-SKU data available")

    sku_col = "sku_id" if "sku_id" in node_sku_kpis.columns else "sku_idx"

    grouped = node_sku_kpis.groupby(["node", sku_col])["fill_rate"].mean().reset_index()
    nodes = sorted(grouped["node"].unique())
    skus = sorted(all_sku_ids) if all_sku_ids else sorted(grouped[sku_col].unique())

    node_label_map = node_label_map or {}
    display_nodes = [node_label_map.get(n, str(n)) for n in nodes]

    fig = go.Figure()
    for sku in skus:
        sku_data = grouped[grouped[sku_col] == sku]
        values: list[float | None] = []
        for n in nodes:
            svc = serviceable_sku_ids_by_node
            if svc is not None and sku not in svc.get(str(n), []):
                values.append(None)
            elif n in sku_data["node"].values:
                values.append(sku_data[sku_data["node"] == n]["fill_rate"].values[0])
            else:
                values.append(None)
        fig.add_trace(
            go.Bar(
                name=f"SKU {sku}",
                x=values,
                y=display_nodes,
                orientation="h",
            )
        )

    fig.update_layout(
        title="Fill Rate by Node and SKU",
        xaxis_title="Fill Rate",
        barmode="group",
        template=_TEMPLATE,
    )
    return fig


def stockout_heatmap(
    node_sku_kpis: pd.DataFrame,
    node_label_map: dict[str, str] | None = None,
    all_sku_ids: list[int] | None = None,
    serviceable_sku_ids_by_node: dict[str, list[int]] | None = None,
) -> go.Figure:
    """Heatmap of stockout rate by (node, SKU).

    When eligibility metadata is provided, ineligible cells are rendered
    as grey rectangles with an "N/A" annotation instead of a misleading
    zero-stockout color.
    """
    if node_sku_kpis.empty:
        return _empty_figure("No node-SKU data available")

    sku_col = "sku_id" if "sku_id" in node_sku_kpis.columns else "sku_idx"

    grouped = node_sku_kpis.groupby(["node", sku_col])["fill_rate"].mean().reset_index()
    grouped["stockout_rate"] = 1.0 - grouped["fill_rate"]

    nodes = sorted(grouped["node"].unique())
    skus = sorted(all_sku_ids) if all_sku_ids else sorted(grouped[sku_col].unique())

    z = []
    ineligible_cells: list[tuple[int, int]] = []
    for row_idx, node in enumerate(nodes):
        row: list[float | None] = []
        for col_idx, sku in enumerate(skus):
            svc = serviceable_sku_ids_by_node
            if svc is not None and sku not in svc.get(str(node), []):
                row.append(None)
                ineligible_cells.append((row_idx, col_idx))
            else:
                match = grouped[(grouped["node"] == node) & (grouped[sku_col] == sku)]
                row.append(float(match["stockout_rate"].values[0]) if len(match) > 0 else 0)
        z.append(row)

    node_label_map = node_label_map or {}
    display_nodes = [node_label_map.get(n, str(n)) for n in nodes]
    sku_labels = [f"SKU {s}" for s in skus]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=sku_labels,
            y=display_nodes,
            colorscale="RdYlGn_r",
            colorbar_title="Stockout Rate",
            hoverongaps=False,
        )
    )

    for row_idx, col_idx in ineligible_cells:
        fig.add_shape(
            type="rect",
            x0=col_idx - 0.5,
            x1=col_idx + 0.5,
            y0=row_idx - 0.5,
            y1=row_idx + 0.5,
            fillcolor="rgba(128,128,128,0.5)",
            line_width=0,
        )
        fig.add_annotation(
            x=sku_labels[col_idx],
            y=display_nodes[row_idx],
            text="N/A",
            showarrow=False,
            font=dict(size=10, color="white"),
        )

    fig.update_layout(
        title="Stockout Rate Heatmap (Node x SKU)",
        template=_TEMPLATE,
    )
    return fig


def trajectory_line(
    data: Any,
    episode_idx: int,
    node_idx: int,
    sku_idx: int,
    key: str,
    title: str,
) -> go.Figure:
    """Time-series line chart for a trajectory tensor.

    Parameters
    ----------
    data : Tensor
        Shape depends on key:
        - inventory: (B, T, N, K)
        - demand/lost_sales: (B, T, N_ret, K)
        - costs: (B, T, 5)
        - actions: (B, T, |F|)
    """
    import torch

    if data is None or not isinstance(data, torch.Tensor):
        return _empty_figure(f"No {key} trajectory data available")

    if data.dim() < 2:
        return _empty_figure(f"Unexpected shape for {key}")

    fig = go.Figure()

    if key == "costs_by_node_sku" and data.dim() == 5:
        # (B, T, N, K, 5) — per-node x SKU cost decomposition
        n_idx = min(node_idx, data.shape[2] - 1)
        k_idx = min(sku_idx, data.shape[3] - 1)
        ep_data = data[episode_idx, :, n_idx, k_idx, :]  # (T, 5)
        T = ep_data.shape[0]
        steps = list(range(T))
        component_names = ["Holding", "Lost Sales", "Fixed", "Variable", "Shipping"]
        colors = [c for _, _, c in COST_COMPONENTS]
        for i, (name, color) in enumerate(zip(component_names, colors, strict=True)):
            if i < ep_data.shape[1]:
                cumulative = ep_data[:, i].cumsum(0).numpy()
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=cumulative,
                        mode="lines",
                        name=name,
                        line=dict(color=color),
                    )
                )
        fig.update_layout(
            title=title, xaxis_title="Step", yaxis_title="Cumulative Cost", template=_TEMPLATE
        )
    elif key == "costs" and data.dim() == 3:
        # (B, T, 5) — plot all 5 cost components (global fallback)
        ep_data = data[episode_idx]  # (T, 5)
        T = ep_data.shape[0]
        steps = list(range(T))
        component_names = ["Holding", "Lost Sales", "Fixed", "Variable", "Shipping"]
        colors = [c for _, _, c in COST_COMPONENTS]
        for i, (name, color) in enumerate(zip(component_names, colors, strict=True)):
            if i < ep_data.shape[1]:
                cumulative = ep_data[:, i].cumsum(0).numpy()
                fig.add_trace(
                    go.Scatter(
                        x=steps,
                        y=cumulative,
                        mode="lines",
                        name=name,
                        line=dict(color=color),
                    )
                )
        fig.update_layout(
            title=title, xaxis_title="Step", yaxis_title="Cumulative Cost", template=_TEMPLATE
        )
    elif key == "actions_by_node_sku" and data.dim() == 4:
        # (B, T, N, K) — inbound realized shipments per node x SKU
        n_idx = min(node_idx, data.shape[2] - 1)
        k_idx = min(sku_idx, data.shape[3] - 1)
        ep_data = data[episode_idx, :, n_idx, k_idx].numpy()
        T = len(ep_data)
        steps = list(range(T))
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=ep_data,
                mode="lines",
                name="Inbound Replenishment",
                line=dict(color="#636EFA"),
            )
        )
        fig.update_layout(
            title=title, xaxis_title="Step", yaxis_title="Inbound Replenishment", template=_TEMPLATE
        )
    elif key == "actions" and data.dim() == 3:
        # (B, T, |F|) — sum actions for the selected episode
        ep_data = data[episode_idx]  # (T, |F|)
        T = ep_data.shape[0]
        steps = list(range(T))
        total_actions = ep_data.sum(dim=1).numpy()
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=total_actions,
                mode="lines",
                name="Total Actions",
                line=dict(color="#636EFA"),
            )
        )
        fig.update_layout(
            title=title, xaxis_title="Step", yaxis_title="Total Actions", template=_TEMPLATE
        )
    elif data.dim() == 4:
        # (B, T, N, K) — single node/sku
        n_idx = min(node_idx, data.shape[2] - 1)
        k_idx = min(sku_idx, data.shape[3] - 1)
        ep_data = data[episode_idx, :, n_idx, k_idx].numpy()
        T = len(ep_data)
        steps = list(range(T))
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=ep_data,
                mode="lines",
                name=key.replace("_", " ").title(),
                line=dict(color="#636EFA"),
            )
        )
        fig.update_layout(
            title=title,
            xaxis_title="Step",
            yaxis_title=key.replace("_", " ").title(),
            template=_TEMPLATE,
        )
    else:
        return _empty_figure(f"Unsupported shape for {key}: {data.shape}")

    return fig


def trajectory_line_aggregate(
    data: Any,
    node_idx: int,
    sku_idx: int,
    key: str,
    title: str,
) -> go.Figure:
    """Aggregate time-series chart: mean line with ±1 STD shaded band.

    Same key/shape branching as ``trajectory_line`` but aggregates over the
    episode (batch) dimension instead of selecting a single episode.
    """
    import torch

    if data is None or not isinstance(data, torch.Tensor):
        return _empty_figure(f"No {key} trajectory data available")

    if data.dim() < 2:
        return _empty_figure(f"Unexpected shape for {key}")

    fig = go.Figure()

    if key == "costs_by_node_sku" and data.dim() == 5:
        n_idx = min(node_idx, data.shape[2] - 1)
        k_idx = min(sku_idx, data.shape[3] - 1)
        all_ep = data[:, :, n_idx, k_idx, :]  # (B, T, 5)
        T = all_ep.shape[1]
        steps = list(range(T))
        component_names = ["Holding", "Lost Sales", "Fixed", "Variable", "Shipping"]
        colors = [c for _, _, c in COST_COMPONENTS]
        for i, (name, color) in enumerate(zip(component_names, colors, strict=True)):
            if i < all_ep.shape[2]:
                cumulative = all_ep[:, :, i].cumsum(1)  # (B, T)
                _add_mean_std_traces(fig, cumulative, steps, name, color)
        fig.update_layout(
            title=title, xaxis_title="Step", yaxis_title="Cumulative Cost", template=_TEMPLATE
        )

    elif key == "costs" and data.dim() == 3:
        all_ep = data  # (B, T, 5)
        T = all_ep.shape[1]
        steps = list(range(T))
        component_names = ["Holding", "Lost Sales", "Fixed", "Variable", "Shipping"]
        colors = [c for _, _, c in COST_COMPONENTS]
        for i, (name, color) in enumerate(zip(component_names, colors, strict=True)):
            if i < all_ep.shape[2]:
                cumulative = all_ep[:, :, i].cumsum(1)  # (B, T)
                _add_mean_std_traces(fig, cumulative, steps, name, color)
        fig.update_layout(
            title=title, xaxis_title="Step", yaxis_title="Cumulative Cost", template=_TEMPLATE
        )

    elif key == "actions_by_node_sku" and data.dim() == 4:
        n_idx = min(node_idx, data.shape[2] - 1)
        k_idx = min(sku_idx, data.shape[3] - 1)
        all_ep = data[:, :, n_idx, k_idx]  # (B, T)
        T = all_ep.shape[1]
        steps = list(range(T))
        _add_mean_std_traces(fig, all_ep, steps, "Inbound Replenishment", "#636EFA")
        fig.update_layout(
            title=title, xaxis_title="Step", yaxis_title="Inbound Replenishment", template=_TEMPLATE
        )

    elif key == "actions" and data.dim() == 3:
        all_ep = data.sum(dim=2)  # (B, T)
        T = all_ep.shape[1]
        steps = list(range(T))
        _add_mean_std_traces(fig, all_ep, steps, "Total Actions", "#636EFA")
        fig.update_layout(
            title=title, xaxis_title="Step", yaxis_title="Total Actions", template=_TEMPLATE
        )

    elif data.dim() == 4:
        n_idx = min(node_idx, data.shape[2] - 1)
        k_idx = min(sku_idx, data.shape[3] - 1)
        all_ep = data[:, :, n_idx, k_idx]  # (B, T)
        T = all_ep.shape[1]
        steps = list(range(T))
        _add_mean_std_traces(
            fig,
            all_ep,
            steps,
            key.replace("_", " ").title(),
            "#636EFA",
        )
        fig.update_layout(
            title=title,
            xaxis_title="Step",
            yaxis_title=key.replace("_", " ").title(),
            template=_TEMPLATE,
        )

    else:
        return _empty_figure(f"Unsupported shape for {key}: {data.shape}")

    return fig


def _add_mean_std_traces(
    fig: go.Figure,
    episodes: Any,
    steps: list[int],
    name: str,
    color: str,
) -> None:
    """Add mean line with ±1 STD shaded band for *episodes* shaped ``(B, T)``.

    Uses a transparent upper-bound trace and a ``fill='tonexty'`` lower-bound
    trace to create the band, with the mean line drawn on top.
    """
    import numpy as np

    mean = episodes.float().mean(dim=0).numpy()
    std = episodes.float().std(dim=0).numpy()
    upper = mean + std
    lower = mean - std

    # Extract RGB components for the fill color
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


def distribution_histogram(
    values: Any,
    title: str,
    xaxis_title: str,
    nbins: int = 50,
    color: str = "#636EFA",
) -> go.Figure:
    """Generic histogram for realized exogenous data (demand, lead times).

    Parameters
    ----------
    values : array-like
        1-D array or flattened tensor of values to plot.
    title :
        Chart title.
    xaxis_title :
        X-axis label.
    nbins :
        Number of bins.
    color :
        Bar color.
    """
    import numpy as np

    arr = np.asarray(values).ravel()
    if arr.size == 0:
        return _empty_figure(f"No data for {title}")

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=arr,
            nbinsx=nbins,
            name=xaxis_title,
            marker_color=color,
            opacity=0.7,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title="Count",
        template=_TEMPLATE,
    )
    return fig


def _empty_figure(message: str) -> go.Figure:
    """Return an empty figure with an annotation message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color="gray"),
    )
    fig.update_layout(
        template=_TEMPLATE,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def _fmt(value: float | None) -> str:
    """Format a float for display."""
    if value is None:
        return "-"
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


__all__ = [
    "COST_COMPONENTS",
    "component_violin",
    "cost_decomposition_bar",
    "cost_ecdf",
    "cost_histogram",
    "cost_waterfall",
    "distribution_histogram",
    "fill_rate_by_node_sku",
    "kpi_card_value",
    "stockout_heatmap",
    "trajectory_line",
    "trajectory_line_aggregate",
]
