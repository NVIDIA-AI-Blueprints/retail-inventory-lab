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
    artifact_payload_for_display,
    load_browser_state,
    split_candidate_groups,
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
            *_render_failure_taxonomy(run),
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
