"""Dash shell for the read-only researcher artifact browser."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, callback, dcc, html

from inventory_lab.researcher_ui.artifact_browser import (
    ArtifactBrowserState,
    ArtifactIssue,
    ArtifactPreview,
    ArtifactRun,
    CandidatePreview,
    ExperimentNodePreview,
    artifact_payload_for_display,
    candidate_leaderboard,
    candidate_triage_labels,
    experiment_nodes_by_type,
    load_browser_state,
    representation_families,
    split_candidate_groups,
    ts1_limitation_messages,
)

_log = logging.getLogger(__name__)
_cached_state: ArtifactBrowserState | None = None


def create_app(artifact_root: str | Path = "artifacts") -> dash.Dash:
    """Create the read-only researcher UI shell."""
    state = load_browser_state(artifact_root)
    set_cached_state(state)

    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        suppress_callback_exceptions=True,
    )
    app.title = "Inventory Lab Artifact Browser"
    app.layout = _layout(state)
    return app


def set_cached_state(state: ArtifactBrowserState) -> None:
    """Cache browser state for callbacks."""
    global _cached_state
    _cached_state = state


def get_cached_state() -> ArtifactBrowserState:
    """Return cached browser state."""
    if _cached_state is None:
        raise RuntimeError("Artifact browser state not loaded. Call create_app() first.")
    return _cached_state


def _layout(state: ArtifactBrowserState) -> dbc.Container:
    options = [
        {
            "label": f"{run.kind}: {run.run_id}",
            "value": run.key,
        }
        for run in state.runs
    ]
    selected = options[0]["value"] if options else None

    return dbc.Container(
        [
            dbc.NavbarSimple(
                brand="Inventory Lab Artifact Browser",
                brand_href="/",
                color="primary",
                dark=True,
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.H5("Runs", className="mt-3"),
                            dcc.Dropdown(
                                id="artifact-run-picker",
                                options=options,
                                value=selected,
                                clearable=False,
                                style={"color": "#111"},
                            ),
                            html.Div(_render_issues(state.issues), className="mt-3"),
                        ],
                        md=3,
                    ),
                    dbc.Col(
                        html.Div(
                            _render_selected_run(selected),
                            id="artifact-run-detail",
                        ),
                        md=9,
                    ),
                ],
                className="g-4",
            ),
            html.Footer(
                html.Small(f"Artifact root: {state.root}"),
                className="text-muted mt-4 mb-2 d-block",
            ),
        ],
        fluid=True,
    )


@callback(
    Output("artifact-run-detail", "children"),
    Input("artifact-run-picker", "value"),
)
def update_artifact_run(run_key: str | None) -> Any:
    """Render the selected run."""
    return _render_selected_run(run_key)


def _render_selected_run(run_key: str | None) -> Any:
    state = get_cached_state()
    run = state.get_run(run_key)
    if run is None:
        return dbc.Alert("No artifact runs found.", color="warning", className="mt-3")
    return _render_run(run)


def _render_run(run: ArtifactRun) -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.H3(run.run_id, className="mt-3 mb-1"),
                    html.Div(
                        [
                            dbc.Badge(run.kind, color="secondary", className="me-2"),
                            *_status_badges(run),
                            *_split_badges(run),
                        ]
                    ),
                    html.Small(str(run.path), className="text-muted"),
                ]
            ),
            html.Div(_render_issues(run.issues), className="mt-3"),
            _render_dashboard_command(run),
            _render_launch_preview_section(run),
            *_render_failure_taxonomy(run),
            _render_discovery_workbench(run),
            _render_artifact_section(run.artifacts),
            _render_candidate_section(run),
        ]
    )


def _status_badges(run: ArtifactRun) -> list[dbc.Badge]:
    badges: list[dbc.Badge] = []
    for status, count in sorted(run.status_counts.items()):
        color = "success" if status in {"passed", "dashboard_ready"} else "danger"
        if status in {"unknown", "incomplete"}:
            color = "warning"
        badges.append(dbc.Badge(f"{status}: {count}", color=color, className="me-2"))
    return badges


def _split_badges(run: ArtifactRun) -> list[dbc.Badge]:
    colors = {
        "search": "info",
        "validation": "primary",
        "promotion": "warning",
        "unknown": "secondary",
    }
    return [
        dbc.Badge(
            f"{split}: {count}",
            color=colors.get(split, "secondary"),
            className="me-2",
        )
        for split, count in sorted(run.seed_split_counts.items())
    ]


def _render_failure_taxonomy(run: ArtifactRun) -> list[Any]:
    if not run.failure_categories:
        return []
    rows = [
        html.Tr([html.Td(category), html.Td(str(count))])
        for category, count in sorted(run.failure_categories.items())
    ]
    return [
        html.H5("Failure Taxonomy", className="mt-4"),
        dbc.Table(
            [html.Thead(html.Tr([html.Th("Category"), html.Th("Count")])), html.Tbody(rows)],
            bordered=True,
            hover=True,
            size="sm",
        ),
    ]


def _render_dashboard_command(run: ArtifactRun) -> Any:
    if not run.dashboard_command:
        return html.Div()
    command = " ".join(run.dashboard_command)
    return dbc.Card(
        [
            dbc.CardHeader("KPI Dashboard"),
            dbc.CardBody(
                html.Code(
                    command,
                    id="artifact-dashboard-command",
                    className="text-light",
                )
            ),
        ],
        className="mt-4",
    )


def _render_launch_preview_section(run: ArtifactRun) -> Any:
    if not run.launch_previews:
        return html.Div()
    return html.Div(
        [
            html.H5("Config Composer And Launch Preview", className="mt-4"),
            html.Div(
                [_render_launch_preview(preview) for preview in run.launch_previews],
                className="d-grid gap-3",
            ),
        ],
        id="config-composer-launch-preview",
    )


def _render_launch_preview(preview: Any) -> Any:
    status_color = {
        "passed": "success",
        "failed": "danger",
        "not_run": "secondary",
    }.get(preview.dry_run_status, "secondary")
    permission_color = {
        "preview_only": "info",
        "approved": "success",
        "denied": "danger",
    }.get(preview.permission_state, "secondary")
    children: list[Any] = [
        dbc.CardHeader(
            [
                html.Span(preview.label, className="me-2"),
                dbc.Badge(preview.command_kind, color="secondary", className="me-2"),
                dbc.Badge(
                    f"dry-run: {preview.dry_run_status}",
                    color=status_color,
                    className="me-2",
                ),
                dbc.Badge(
                    preview.permission_state.replace("_", " "),
                    color=permission_color,
                    className="me-2",
                ),
            ]
        ),
        dbc.CardBody(
            [
                html.Code(" ".join(preview.command_preview), className="text-light"),
                *_render_launch_preview_issues(preview.issues),
                _render_launch_preview_metadata(preview),
            ]
        ),
    ]
    return dbc.Card(children)


def _render_launch_preview_metadata(preview: Any) -> Any:
    rows = [
        html.Tr([html.Th("Output Root"), html.Td(preview.output_root or "-")]),
        html.Tr(
            [
                html.Th("Expected Outputs"),
                html.Td(", ".join(preview.expected_outputs) if preview.expected_outputs else "-"),
            ]
        ),
    ]
    if preview.config_snapshot_sha256:
        rows.append(
            html.Tr(
                [
                    html.Th("Config Snapshot"),
                    html.Td(
                        [
                            html.Div(preview.config_snapshot_path or "-"),
                            html.Small(preview.config_snapshot_sha256, className="text-muted"),
                        ]
                    ),
                ]
            )
        )
    summary = None
    if preview.validation is not None and preview.validation.summary:
        summary = html.Details(
            [
                html.Summary("Validated Config Summary"),
                html.Pre(
                    artifact_payload_for_display(
                        ArtifactPreview(
                            name="validated_config_summary",
                            path=preview.validation.config_path,
                            kind="json",
                            exists=True,
                            content=preview.validation.summary,
                        )
                    ),
                    className="bg-dark text-light p-3 mt-2",
                ),
            ],
            className="mt-2",
        )
    return html.Div(
        [
            dbc.Table(
                [html.Tbody(rows)],
                bordered=True,
                responsive=True,
                size="sm",
                className="mt-3 mb-0",
            ),
            summary or html.Div(),
        ]
    )


def _render_launch_preview_issues(issues: tuple[Any, ...]) -> list[Any]:
    alerts = []
    color_by_severity = {"info": "info", "warning": "warning", "error": "danger"}
    for issue in issues:
        message = issue.message
        if issue.field:
            message = f"{message} (field={issue.field})"
        if issue.path:
            message = f"{message} ({issue.path})"
        alerts.append(
            dbc.Alert(
                message,
                color=color_by_severity.get(issue.severity, "secondary"),
                className="py-2 my-2",
            )
        )
    return alerts


def _render_discovery_workbench(run: ArtifactRun) -> Any:
    if run.kind != "discovery" or (not run.candidates and not run.experiment_nodes):
        return html.Div()

    children: list[Any] = [
        html.H5("Discovery Workbench", className="mt-4"),
        *[
            dbc.Alert(message, color="warning", className="py-2 my-2")
            for message in ts1_limitation_messages(run)
        ],
    ]
    if run.candidates:
        children.append(_render_leaderboard_tabs(run))
        children.append(_render_lineage_table(run))
        children.append(_render_baseline_comparison_table(run))
    if run.experiment_nodes:
        children.append(_render_experiment_tree_tabs(run))
    return html.Div(children, id="discovery-workbench")


def _render_leaderboard_tabs(run: ArtifactRun) -> Any:
    tabs = [
        dbc.Tab(
            _render_leaderboard_table(run, candidate_leaderboard(run)),
            label=f"all ({len(run.candidates)})",
            tab_id="leaderboard-all",
        )
    ]
    for representation in representation_families(run):
        candidates = candidate_leaderboard(run, representation=representation)
        tabs.append(
            dbc.Tab(
                _render_leaderboard_table(run, candidates),
                label=f"{representation} ({len(candidates)})",
                tab_id=f"leaderboard-{representation}",
            )
        )
    return html.Div(
        [
            html.H6("Leaderboard", className="mt-3"),
            dbc.Tabs(tabs, id="discovery-leaderboard-tabs"),
        ]
    )


def _render_leaderboard_table(
    run: ArtifactRun,
    candidates: list[CandidatePreview],
) -> Any:
    rows = [
        html.Tr(
            [
                html.Td(candidate.candidate_id),
                html.Td(_format_triage_badges(candidate_triage_labels(run, candidate))),
                html.Td(candidate.status),
                html.Td(candidate.seed_split),
                html.Td(candidate.representation or "-"),
                html.Td(_format_metric(candidate.primary_metric_value)),
                html.Td(_format_delta(candidate.baseline_delta)),
                html.Td(_format_kpis(candidate)),
                html.Td(_format_gates(candidate)),
                html.Td(_format_seconds(candidate.runtime_sec)),
                html.Td(_format_bytes(candidate.peak_memory_bytes)),
                html.Td(candidate.failure_category or "-"),
            ]
        )
        for candidate in candidates
    ]
    return dbc.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("Candidate"),
                        html.Th("Triage"),
                        html.Th("Status"),
                        html.Th("Split"),
                        html.Th("Representation"),
                        html.Th("Mean Cost"),
                        html.Th("Baseline Delta"),
                        html.Th("KPI Guardrails"),
                        html.Th("Gates"),
                        html.Th("Runtime"),
                        html.Th("Memory"),
                        html.Th("Failure"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        bordered=True,
        hover=True,
        responsive=True,
        size="sm",
        className="mt-3",
    )


def _render_lineage_table(run: ArtifactRun) -> Any:
    rows = []
    for candidate in sorted(
        run.candidates,
        key=lambda item: (
            item.generation if item.generation is not None else 10**9,
            item.node_id or item.candidate_id,
        ),
    ):
        rows.append(
            html.Tr(
                [
                    html.Td(candidate.node_id or "-"),
                    html.Td(candidate.candidate_id),
                    html.Td(_format_optional(candidate.generation)),
                    html.Td(candidate.mutation_kind or "-"),
                    html.Td(", ".join(candidate.parent_ids) if candidate.parent_ids else "-"),
                    html.Td(candidate.status),
                    html.Td(candidate.hypothesis or "-"),
                    html.Td(_format_journal_events(candidate)),
                ]
            )
        )
    return html.Div(
        [
            html.H6("Lineage And Mutations", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Node"),
                                html.Th("Candidate"),
                                html.Th("Generation"),
                                html.Th("Mutation"),
                                html.Th("Parents"),
                                html.Th("Status"),
                                html.Th("Hypothesis"),
                                html.Th("Journal"),
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
            ),
        ]
    )


def _render_baseline_comparison_table(run: ArtifactRun) -> Any:
    rows = []
    for candidate in candidate_leaderboard(run):
        for comparison in candidate.baseline_comparisons:
            rows.append(
                html.Tr(
                    [
                        html.Td(candidate.candidate_id),
                        html.Td(candidate.representation or "-"),
                        html.Td(str(comparison.get("baseline_id") or "-")),
                        html.Td(_format_delta(comparison.get("delta_mean_total_cost"))),
                        html.Td(_format_delta(comparison.get("percent_delta_mean_total_cost"))),
                        html.Td(_format_bool(comparison.get("common_random_numbers"))),
                        html.Td(_artifact_path_list(candidate.artifact_paths)),
                    ]
                )
            )
    if not rows:
        return html.Div()
    return html.Div(
        [
            html.H6("Candidate Vs Baseline", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Candidate"),
                                html.Th("Representation"),
                                html.Th("Baseline"),
                                html.Th("Mean Cost Delta"),
                                html.Th("Percent Delta"),
                                html.Th("CRN"),
                                html.Th("Evidence"),
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
            ),
        ]
    )


def _render_experiment_tree_tabs(run: ArtifactRun) -> Any:
    groups = experiment_nodes_by_type(run)
    ordered_types = [
        node_type
        for node_type in (
            "viability",
            "tuning",
            "main_run",
            "ablation",
            "replication",
            "aggregation",
        )
        if node_type in groups
    ]
    ordered_types.extend(
        node_type for node_type in sorted(groups) if node_type not in ordered_types
    )
    tabs = [
        dbc.Tab(
            _render_experiment_node_table(groups[node_type]),
            label=f"{node_type} ({len(groups[node_type])})",
            tab_id=f"experiment-tree-{node_type}",
        )
        for node_type in ordered_types
    ]
    return html.Div(
        [
            html.H6("Experiment Tree", className="mt-3"),
            dbc.Tabs(tabs, id="experiment-tree-tabs"),
        ]
    )


def _render_experiment_node_table(nodes: list[ExperimentNodePreview]) -> Any:
    rows = [
        html.Tr(
            [
                html.Td(node.node_id),
                html.Td(node.status),
                html.Td(node.candidate_node_id or node.evaluator_candidate_id or "-"),
                html.Td(node.seed_split or "-"),
                html.Td(node.gate_name or "-"),
                html.Td(node.command or "-"),
                html.Td(_format_metric(node.primary_metric_value)),
                html.Td(_format_delta(node.baseline_delta)),
                html.Td(_format_seconds(node.runtime_sec)),
                html.Td(_format_bytes(node.peak_memory_bytes)),
                html.Td(node.failure_category or "-"),
                html.Td(_artifact_path_list(node.artifact_paths)),
            ]
        )
        for node in nodes
    ]
    return dbc.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("Node"),
                        html.Th("Status"),
                        html.Th("Candidate"),
                        html.Th("Split"),
                        html.Th("Gate"),
                        html.Th("Command"),
                        html.Th("Mean Cost"),
                        html.Th("Baseline Delta"),
                        html.Th("Runtime"),
                        html.Th("Memory"),
                        html.Th("Failure"),
                        html.Th("Artifacts"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        bordered=True,
        hover=True,
        responsive=True,
        size="sm",
        className="mt-3",
    )


def _render_artifact_section(artifacts: tuple[ArtifactPreview, ...]) -> html.Div:
    return html.Div(
        [
            html.H5("Artifacts", className="mt-4"),
            html.Div(
                [_render_artifact(artifact) for artifact in artifacts],
                className="d-grid gap-2",
            ),
        ]
    )


def _render_artifact(artifact: ArtifactPreview) -> Any:
    color = "success" if artifact.exists else "secondary"
    if artifact.issues:
        color = "warning"
    title = html.Summary(
        [
            dbc.Badge(artifact.kind, color=color, className="me-2"),
            html.Span(artifact.name),
            html.Small(f"  {artifact.path}", className="text-muted ms-2"),
            _redaction_badge(artifact),
        ]
    )
    children: list[Any] = [title]
    children.extend(_render_issues(artifact.issues))
    payload = artifact_payload_for_display(artifact)
    if payload:
        children.append(html.Pre(payload, className="bg-dark text-light p-3 mt-2"))
    return html.Details(children, open=False, className="border rounded p-2")


def _render_candidate_section(run: ArtifactRun) -> Any:
    if not run.candidates:
        return html.Div()
    groups = split_candidate_groups(run)
    tabs = []
    for split in ("search", "validation", "promotion", "unknown"):
        candidates = groups[split]
        if not candidates:
            continue
        tabs.append(
            dbc.Tab(
                _render_candidate_table(candidates),
                label=f"{split} ({len(candidates)})",
                tab_id=f"candidate-split-{split}",
            )
        )
    return html.Div([html.H5("Candidates", className="mt-4"), dbc.Tabs(tabs)])


def _render_candidate_table(candidates: list[CandidatePreview]) -> Any:
    rows = []
    for candidate in candidates:
        metric_value = "-"
        if candidate.primary_metric_value is not None:
            metric_value = f"{candidate.primary_metric_value:.4g}"
        rows.append(
            html.Tr(
                [
                    html.Td(candidate.candidate_id),
                    html.Td(candidate.status),
                    html.Td(candidate.representation or "-"),
                    html.Td(candidate.scenario or "-"),
                    html.Td(candidate.primary_metric or "-"),
                    html.Td(metric_value),
                    html.Td(candidate.failure_category or "-"),
                    html.Td(_candidate_artifact_details(candidate)),
                ]
            )
        )
    return dbc.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("Candidate"),
                        html.Th("Status"),
                        html.Th("Representation"),
                        html.Th("Scenario"),
                        html.Th("Metric"),
                        html.Th("Value"),
                        html.Th("Failure"),
                        html.Th("Artifacts"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        bordered=True,
        hover=True,
        responsive=True,
        size="sm",
        className="mt-3",
    )


def _candidate_artifact_details(candidate: CandidatePreview) -> Any:
    children: list[Any] = []
    for artifact in (candidate.score, candidate.record):
        if artifact is not None:
            children.append(_render_artifact(artifact))
    if candidate.gates:
        children.append(
            html.Details(
                [
                    html.Summary("gates"),
                    html.Pre(
                        artifact_payload_for_display(
                            ArtifactPreview(
                                name="gates",
                                path="",
                                kind="json",
                                exists=True,
                                content=list(candidate.gates),
                            )
                        ),
                        className="bg-dark text-light p-3 mt-2",
                    ),
                ],
                className="mt-2",
            )
        )
    if candidate.artifact_paths:
        children.append(
            html.Ul(
                [html.Li(path) for path in candidate.artifact_paths],
                className="small text-muted mb-0",
            )
        )
    return html.Div(children)


def _artifact_path_list(paths: tuple[str, ...]) -> Any:
    if not paths:
        return "-"
    return html.Ul(
        [html.Li(path) for path in paths[:5]],
        className="small text-muted mb-0 ps-3",
    )


def _format_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4g}"


def _format_delta(value: Any) -> str:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return "-"
    sign = "+" if parsed > 0 else ""
    return f"{sign}{parsed:.4g}"


def _format_seconds(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}s"


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "-"
    if value < 1024:
        return f"{value} B"
    mib = value / (1024 * 1024)
    if mib < 1024:
        return f"{mib:.2f} MiB"
    return f"{mib / 1024:.2f} GiB"


def _format_bool(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return "-"


def _format_optional(value: Any) -> str:
    if value is None:
        return "-"
    return str(value)


def _format_gates(candidate: CandidatePreview) -> str:
    if not candidate.gates:
        return "-"
    labels = []
    for gate in candidate.gates:
        name = gate.get("name") or "gate"
        status = gate.get("status") or "unknown"
        labels.append(f"{name}: {status}")
    return ", ".join(labels)


def _format_kpis(candidate: CandidatePreview) -> str:
    if not candidate.kpi_metrics:
        return "-"
    return ", ".join(f"{name}: {value:.4g}" for name, value in candidate.kpi_metrics)


def _format_journal_events(candidate: CandidatePreview) -> Any:
    if not candidate.journal_events:
        return "-"
    return html.Ul(
        [
            html.Li(
                [
                    html.Strong(event.event_type),
                    html.Span(f": {event.summary}"),
                ]
            )
            for event in candidate.journal_events[:4]
        ],
        className="small text-muted mb-0 ps-3",
    )


def _format_triage_badges(labels: tuple[str, ...]) -> Any:
    if not labels:
        return "-"
    colors = {
        "promising": "success",
        "promotion-ready": "primary",
        "blocked": "warning",
        "failed": "danger",
        "repaired": "info",
        "passed": "secondary",
    }
    return html.Span(
        [
            dbc.Badge(
                label,
                color=colors.get(label, "secondary"),
                className="me-1 mb-1",
            )
            for label in labels
        ]
    )


def _render_issues(issues: tuple[ArtifactIssue, ...]) -> list[Any]:
    alerts = []
    color_by_severity = {"info": "info", "warning": "warning", "error": "danger"}
    for issue in issues:
        message = issue.message if issue.path is None else f"{issue.message} ({issue.path})"
        alerts.append(
            dbc.Alert(
                message,
                color=color_by_severity[issue.severity],
                className="py-2 my-2",
            )
        )
    return alerts


def _redaction_badge(artifact: ArtifactPreview) -> Any:
    if not artifact.redacted:
        return None
    return dbc.Badge("redacted", color="warning", className="ms-2")


def main() -> None:
    """CLI entrypoint for ``python -m inventory_lab.researcher_ui.app``."""
    parser = argparse.ArgumentParser(description="Launch the Inventory Lab artifact browser")
    parser.add_argument(
        "artifact_root",
        nargs="?",
        default="artifacts",
        help="Artifact root or run directory to browse (default: artifacts)",
    )
    parser.add_argument("--port", type=int, default=8051, help="Port to serve on")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    app = create_app(args.artifact_root)
    _log.info("Starting artifact browser on port %d", args.port)
    app.run(debug=args.debug, port=args.port)


if __name__ == "__main__":
    main()


__all__ = ["create_app", "get_cached_state", "set_cached_state"]
