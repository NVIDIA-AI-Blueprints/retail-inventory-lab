"""Dash app factory, layout composition, and server config.

Launch::

    python -m inventory_lab.dashboard.app <results-dir> [--port 8050]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
from dash import html

from inventory_lab.dashboard.data_loader import DashboardData, load_artifacts, set_cached_data

_log = logging.getLogger(__name__)

_COMPARISON_METRICS = (
    ("total_cost", "Total Cost"),
    ("holding_cost", "Holding Cost"),
    ("lost_sales_cost", "Lost Sales Cost"),
    ("fixed_cost", "Fixed Cost"),
    ("variable_cost", "Variable Cost"),
    ("shipping_cost", "Shipping Cost"),
    ("fill_rate", "Fill Rate"),
    ("service_level", "Service Level"),
    ("inventory_turns", "Inventory Turns"),
    ("working_capital_proxy", "Working Capital"),
    ("var_95", "VaR-95"),
    ("cvar_95", "CVaR-95"),
)


def create_app(
    results_dir: str | Path,
    *,
    context_dir: str | Path | None = None,
) -> dash.Dash:
    """Create and configure the Dash application.

    Parameters
    ----------
    results_dir:
        Path to the evaluation results directory.
    context_dir:
        Optional directory containing evaluator context artifacts such as
        score.json and candidate_record.json.

    Returns
    -------
    dash.Dash
        Configured Dash application ready to run.
    """
    # Load and cache data before creating the app
    data = load_artifacts(results_dir, context_dir=context_dir)
    set_cached_data(data)

    app = dash.Dash(
        __name__,
        use_pages=True,
        pages_folder=str(Path(__file__).parent / "pages"),
        external_stylesheets=[dbc.themes.DARKLY],
        suppress_callback_exceptions=True,
    )

    app.layout = dbc.Container(
        [
            dbc.NavbarSimple(
                brand="Inventory Lab — KPI Dashboard",
                brand_href="/",
                color="primary",
                dark=True,
                children=[
                    dbc.NavItem(dbc.NavLink("Overview", href="/")),
                    dbc.NavItem(dbc.NavLink("Distributions", href="/distributions")),
                    dbc.NavItem(dbc.NavLink("Node & SKU", href="/node-sku")),
                    dbc.NavItem(dbc.NavLink("Trajectories", href="/trajectories")),
                    dbc.NavItem(dbc.NavLink("Realizations", href="/realizations")),
                ],
            ),
            _render_dashboard_context(data),
            dbc.Container(
                dash.page_container,
                fluid=True,
                className="mt-4",
            ),
            html.Footer(
                html.Small(f"Results: {data.results_dir}"),
                className="text-muted mt-4 mb-2",
            ),
        ],
        fluid=True,
    )

    return app


def _render_dashboard_context(data: DashboardData) -> html.Div:
    """Render optional evaluator provenance without deriving KPI rankings."""
    context = data.context
    if not context.has_context:
        return html.Div(
            dbc.Alert(
                "No evaluator context artifacts found. KPI views are loaded from "
                "summary.json, episodes.parquet, and node_sku_kpis.parquet only.",
                color="secondary",
                className="mt-3 mb-0",
                id="dashboard-context-empty",
            ),
            id="dashboard-context-panel",
        )

    score = context.score
    record = context.candidate_record
    badges = [
        dbc.Badge(context.candidate_label, color="secondary", className="me-2"),
    ]
    for key, color in (
        ("status", "success"),
        ("seed_split", "info"),
        ("scenario", "primary"),
    ):
        value = score.get(key)
        if value:
            badges.append(dbc.Badge(f"{key}: {value}", color=color, className="me-2"))
    representation = record.get("representation") or record.get("policy_search_representation")
    if representation:
        badges.append(dbc.Badge(f"representation: {representation}", color="dark"))

    metric_row = _render_primary_metric(data)
    runtime_hardware = _render_runtime_hardware(data)
    kpi_context = _render_candidate_baseline_kpis(data)
    score_metrics = _render_score_metrics(data)
    comparisons = _render_baseline_comparisons(data)
    ts1_readiness = _render_ts1_readiness(data)
    validation = _render_validation_commands(data)
    artifacts = _render_context_artifacts(data)
    issues = [
        dbc.Alert(issue, color="warning", className="py-2 my-2")
        for issue in context.issues
    ]

    return html.Div(
        dbc.Card(
            [
                dbc.CardHeader("Evaluator Context"),
                dbc.CardBody(
                    [
                        html.Div(badges),
                        metric_row,
                        runtime_hardware,
                        kpi_context,
                        score_metrics,
                        comparisons,
                        ts1_readiness,
                        validation,
                        artifacts,
                        *issues,
                    ]
                ),
            ],
            className="mt-3",
        ),
        id="dashboard-context-panel",
    )


def _render_primary_metric(data: DashboardData) -> html.Div:
    """Render evaluator-owned primary metric context when score.json is present."""
    context = data.context
    primary_metric = context.score.get("primary_metric")
    if not primary_metric:
        return html.Div(
            "No score.json primary metric loaded; ranking is not inferred in the UI.",
            className="text-muted small mt-2",
        )

    value = context.mean_total_cost
    value_text = "-" if value is None else f"{value:,.4g}"
    return html.Div(
        [
            html.Span("Primary metric: ", className="text-muted"),
            html.Strong(str(primary_metric)),
            html.Span(" | mean_total_cost: ", className="text-muted ms-2"),
            html.Strong(value_text),
        ],
        className="mt-2",
        id="dashboard-primary-metric",
    )


def _render_runtime_hardware(data: DashboardData) -> html.Div:
    """Render runtime and hardware provenance from evaluator artifacts."""
    context = data.context
    fields: list[tuple[str, object]] = [
        ("score.runtime_sec", context.score.get("runtime_sec")),
        ("score.peak_memory_bytes", context.score.get("peak_memory_bytes")),
    ]
    hardware = context.score.get("hardware")
    if isinstance(hardware, dict):
        fields.extend((f"hardware.{key}", value) for key, value in sorted(hardware.items()))
    for key in ("git_sha", "git_dirty", "device", "run_type", "wall_clock_seconds"):
        value = context.manifest.get(key)
        if value is not None:
            fields.append((f"manifest.{key}", value))

    rows = [
        html.Tr([html.Td(name), html.Td(_format_context_value(value))])
        for name, value in fields
        if value is not None
    ]
    if not rows:
        return html.Div(
            "No hardware or runtime metadata was loaded.",
            className="text-muted small mt-2",
            id="dashboard-runtime-hardware-empty",
        )

    return html.Div(
        [
            html.Div("Runtime And Hardware", className="fw-bold mt-3 mb-2"),
            dbc.Table(
                [
                    html.Thead(html.Tr([html.Th("Field"), html.Th("Value")])),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
                id="dashboard-runtime-hardware",
            ),
        ]
    )


def _render_candidate_baseline_kpis(data: DashboardData) -> html.Div:
    """Render candidate/baseline KPI context from evaluator summary artifacts."""
    context = data.context
    selected_summary = (
        _summary_metrics(context.candidate_summary)
        if context.candidate_summary
        else _summary_metrics(data.summary)
    )
    baseline_summary = _summary_metrics(context.baseline_summary)
    if not selected_summary and not baseline_summary:
        return html.Div()

    selected_label = "Candidate" if context.candidate_id else "Selected Evaluation"
    rows = []
    for metric, label in _COMPARISON_METRICS:
        selected_value = _summary_metric_value(selected_summary, metric)
        baseline_value = _summary_metric_value(baseline_summary, metric)
        if selected_value == "-" and baseline_value == "-":
            continue
        rows.append(
            html.Tr(
                [
                    html.Td(label),
                    html.Td(selected_value),
                    html.Td(baseline_value),
                ]
            )
        )
    if not rows:
        return html.Div()

    return html.Div(
        [
            html.Div(
                "Candidate And Baseline KPI Artifacts",
                className="fw-bold mt-3 mb-2",
            ),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Metric"),
                                html.Th(selected_label),
                                html.Th("Baseline"),
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
                id="dashboard-kpi-context",
            ),
        ]
    )


def _render_score_metrics(data: DashboardData) -> html.Div:
    """Render score.json metrics used by evaluator-owned guardrails."""
    raw_metrics = data.context.score.get("metrics")
    if not isinstance(raw_metrics, dict) or not raw_metrics:
        return html.Div()

    rows = [
        html.Tr([html.Td(str(name)), html.Td(_format_number(value))])
        for name, value in sorted(raw_metrics.items())
    ]
    return html.Div(
        [
            html.Div("Evaluator Metrics", className="fw-bold mt-3 mb-2"),
            dbc.Table(
                [
                    html.Thead(html.Tr([html.Th("Metric"), html.Th("Value")])),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
                id="dashboard-score-metrics",
            ),
        ]
    )


def _render_baseline_comparisons(data: DashboardData) -> html.Div:
    """Render score.json baseline comparisons without recomputing deltas."""
    comparisons = data.context.baseline_comparisons
    if not comparisons:
        return html.Div(
            "No candidate-vs-baseline comparisons were loaded from score.json.",
            className="text-muted small mt-2",
            id="dashboard-baseline-comparisons-empty",
        )

    rows = []
    for comparison in comparisons:
        delta = comparison.get("delta_mean_total_cost")
        percent_delta = comparison.get("percent_delta_mean_total_cost")
        rows.append(
            html.Tr(
                [
                    html.Td(str(comparison.get("baseline_id", "-"))),
                    html.Td(_format_number(delta)),
                    html.Td(_format_percent_delta(percent_delta)),
                    html.Td("yes" if comparison.get("common_random_numbers") else "no"),
                ]
            )
        )
    return html.Div(
        [
            html.Div("Candidate vs Baseline", className="fw-bold mt-3 mb-2"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Baseline"),
                                html.Th("Delta Mean Total Cost"),
                                html.Th("Percent Delta"),
                                html.Th("CRN"),
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
                id="dashboard-baseline-comparisons",
            ),
        ]
    )


def _render_ts1_readiness(data: DashboardData) -> html.Div:
    """Render TS1 readiness limitations when evaluator artifacts provide them."""
    readiness = data.context.ts1_readiness
    if not readiness:
        return html.Div()
    rows = [
        html.Tr([html.Td(str(key)), html.Td(_format_context_value(value))])
        for key, value in sorted(readiness.items())
    ]
    return html.Div(
        [
            html.Div("TS1 Readiness", className="fw-bold mt-3 mb-2"),
            dbc.Table(
                [
                    html.Thead(html.Tr([html.Th("Field"), html.Th("Value")])),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
                id="dashboard-ts1-readiness",
            ),
        ]
    )


def _render_validation_commands(data: DashboardData) -> html.Div:
    """Render validation commands recorded by promotion or context artifacts."""
    commands = data.context.validation_commands
    if not commands:
        return html.Div(
            "No validation commands were loaded from evaluator artifacts.",
            className="text-muted small mt-2",
            id="dashboard-validation-commands-empty",
        )
    return html.Div(
        [
            html.Div("Validation Commands", className="fw-bold mt-3 mb-2"),
            html.Ul(
                [html.Li(html.Code(command)) for command in commands],
                id="dashboard-validation-commands",
                className="small",
            ),
        ]
    )


def _render_context_artifacts(data: DashboardData) -> html.Details:
    """Render loaded optional artifact paths as provenance."""
    rows = [
        html.Tr([html.Td(name), html.Td(path)])
        for name, path in data.context.referenced_artifacts.items()
    ]
    return html.Details(
        [
            html.Summary("Artifact Provenance"),
            dbc.Table(
                [
                    html.Thead(html.Tr([html.Th("Artifact"), html.Th("Path")])),
                    html.Tbody(rows),
                ],
                bordered=True,
                responsive=True,
                size="sm",
                className="mt-2",
            ),
        ],
        className="mt-3",
        id="dashboard-artifact-provenance",
    )


def _format_number(value: object) -> str:
    if isinstance(value, int | float):
        return f"{float(value):,.4g}"
    return "-"


def _format_percent_delta(value: object) -> str:
    if isinstance(value, int | float):
        return f"{float(value):,.2f}%"
    return "-"


def _summary_metrics(payload: dict[str, object]) -> dict[str, object]:
    metrics = payload.get("metrics")
    if isinstance(metrics, dict):
        return metrics
    return payload


def _summary_metric_value(summary: dict[str, object], metric: str) -> str:
    stats = summary.get(metric)
    if isinstance(stats, dict):
        if isinstance(stats.get("mean"), int | float):
            return _format_number(stats.get("mean"))
        if isinstance(stats.get("value"), int | float):
            return _format_number(stats.get("value"))
    if isinstance(stats, int | float):
        return _format_number(stats)
    return "-"


def _format_context_value(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        return _format_number(value)
    if isinstance(value, (dict, list)):
        import json

        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def main() -> None:
    """CLI entrypoint for the dashboard."""
    parser = argparse.ArgumentParser(description="Launch the Inventory Lab KPI Dashboard")
    parser.add_argument(
        "results_dir",
        type=str,
        help="Path to the evaluation results directory",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port to serve the dashboard on (default: 8050)",
    )
    parser.add_argument(
        "--context-dir",
        type=str,
        default=None,
        help="Optional evaluator context directory with score.json and candidate_record.json",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    app = create_app(args.results_dir, context_dir=args.context_dir)
    _log.info("Starting dashboard on port %d", args.port)
    app.run(debug=args.debug, port=args.port)


if __name__ == "__main__":
    main()
