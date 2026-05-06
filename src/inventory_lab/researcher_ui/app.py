"""Dash shell for the read-only researcher artifact browser."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, dcc, html

from inventory_lab.researcher_ui.agent_copilot import (
    AgentActionCard,
    AgentCopilotContext,
    AgentCopilotSettings,
    agent_settings_from_env,
    build_copilot_context,
    build_mock_agent_action_cards,
    build_requested_agent_action_card,
    write_agent_action_card,
)
from inventory_lab.researcher_ui.artifact_browser import (
    ArtifactBrowserState,
    ArtifactIssue,
    ArtifactPreview,
    ArtifactRun,
    CandidatePreview,
    ExperimentNodePreview,
    PromotionChecklistItem,
    PromotionReviewPackage,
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
_cached_agent_settings: AgentCopilotSettings | None = None


def create_app(
    artifact_root: str | Path = "artifacts",
    *,
    agent_settings: AgentCopilotSettings | None = None,
) -> dash.Dash:
    """Create the read-only researcher UI shell."""
    state = load_browser_state(artifact_root)
    set_cached_state(state)
    set_cached_agent_settings(agent_settings or agent_settings_from_env())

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


def set_cached_agent_settings(settings: AgentCopilotSettings) -> None:
    """Cache agent settings for callbacks."""
    global _cached_agent_settings
    _cached_agent_settings = settings


def get_cached_agent_settings() -> AgentCopilotSettings:
    """Return cached agent settings."""
    if _cached_agent_settings is None:
        return agent_settings_from_env()
    return _cached_agent_settings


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


@callback(
    Output("agent-copilot-result", "children"),
    Input("agent-copilot-generate", "n_clicks"),
    State("artifact-run-picker", "value"),
    State("agent-copilot-candidate", "value"),
    State("agent-copilot-role", "value"),
    State("agent-copilot-request", "value"),
    State("agent-copilot-artifacts", "value"),
    State("agent-copilot-persist", "value"),
    prevent_initial_call=True,
)
def run_agent_copilot(
    n_clicks: int | None,
    run_key: str | None,
    candidate_id: str | None,
    role: str | None,
    requested_action: str | None,
    artifact_names: list[str] | None,
    persist_values: list[str] | None,
) -> Any:
    """Generate one explicit artifact-grounded action card."""
    if not n_clicks:
        return html.Div()
    state = get_cached_state()
    run = state.get_run(run_key)
    if run is None:
        return dbc.Alert("No artifact run is selected.", color="warning", className="mt-3")
    selected_role = role if role in _AGENT_ROLE_OPTIONS else "triage"
    settings = get_cached_agent_settings()
    context = build_copilot_context(
        run,
        candidate_id=candidate_id or None,
        artifact_names=artifact_names,
        settings=settings,
    )
    card = build_requested_agent_action_card(
        run,
        context,
        role=selected_role,  # type: ignore[arg-type]
        requested_action=requested_action or selected_role.replace("_", " "),
    )
    children: list[Any] = [_render_agent_action_card(card)]
    if persist_values and "persist" in persist_values:
        audit_root = settings.audit_root or str(run.path / "agent_actions")
        path = write_agent_action_card(card, audit_root=audit_root)
        children.append(
            dbc.Alert(
                f"Agent action card written to {path}",
                color="success",
                className="py-2 my-2",
            )
        )
    return html.Div(children)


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
            _render_agent_copilot_section(run),
            _render_promotion_review_room(run),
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


def _render_agent_copilot_section(run: ArtifactRun) -> Any:
    context = build_copilot_context(run, settings=get_cached_agent_settings())
    cards = build_mock_agent_action_cards(run, context)
    status_color = "success" if context.enabled else "secondary"
    children: list[Any] = [
        html.H5("Artifact-Grounded Agent Copilot", className="mt-4"),
        html.Div(
            [
                dbc.Badge(
                    "enabled" if context.enabled else "disabled",
                    color=status_color,
                    className="me-2",
                ),
                dbc.Badge(context.permissions.replace("_", " "), color="info", className="me-2"),
                dbc.Badge(context.endpoint_class.replace("_", " "), color="secondary"),
            ]
        ),
        html.Div(_render_agent_issues(context.issues), className="mt-2"),
        _render_agent_context_table(context),
        _render_agent_controls(run, context),
        html.Div(id="agent-copilot-result", className="mt-3"),
        _render_agent_artifact_table(context),
    ]
    if cards:
        children.append(html.H6("Action Cards", className="mt-3"))
        children.append(html.Div([_render_agent_action_card(card) for card in cards]))
    return html.Div(children, id="artifact-grounded-agent-copilot")


_AGENT_ROLE_OPTIONS = {
    "triage": "Summarize",
    "repair_proposal": "Repair Proposal",
    "next_experiment": "Next Experiment",
    "review_draft": "Review Draft",
}


def _render_agent_controls(run: ArtifactRun, context: AgentCopilotContext) -> Any:
    candidate_options = [
        {
            "label": f"{candidate.candidate_id} ({candidate.status})",
            "value": candidate.candidate_id,
        }
        for candidate in run.candidates
    ]
    selected_candidate = context.scope.candidate_id
    role_options = [
        {"label": label, "value": value}
        for value, label in _AGENT_ROLE_OPTIONS.items()
    ]
    artifact_options = [
        {"label": artifact.name, "value": artifact.name}
        for artifact in run.artifacts
        if artifact.exists
    ]
    default_artifacts = [option["value"] for option in artifact_options[:5]]
    return dbc.Card(
        dbc.CardBody(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label("Candidate", htmlFor="agent-copilot-candidate"),
                                dcc.Dropdown(
                                    id="agent-copilot-candidate",
                                    options=candidate_options,
                                    value=selected_candidate,
                                    clearable=True,
                                    style={"color": "#111"},
                                ),
                            ],
                            md=5,
                        ),
                        dbc.Col(
                            [
                                html.Label("Action", htmlFor="agent-copilot-role"),
                                dcc.Dropdown(
                                    id="agent-copilot-role",
                                    options=role_options,
                                    value="triage",
                                    clearable=False,
                                    style={"color": "#111"},
                                ),
                            ],
                            md=3,
                        ),
                        dbc.Col(
                            [
                                html.Label("Audit", htmlFor="agent-copilot-persist"),
                                dcc.Checklist(
                                    id="agent-copilot-persist",
                                    options=[
                                        {
                                            "label": "Write action card",
                                            "value": "persist",
                                        }
                                    ],
                                    value=[],
                                ),
                            ],
                            md=4,
                        ),
                    ],
                    className="g-3",
                ),
                html.Label(
                    "Request",
                    htmlFor="agent-copilot-request",
                    className="mt-3",
                ),
                dcc.Textarea(
                    id="agent-copilot-request",
                    value="Summarize the selected artifacts and cite evidence.",
                    style={"width": "100%", "minHeight": "90px"},
                ),
                html.Label(
                    "Artifacts",
                    htmlFor="agent-copilot-artifacts",
                    className="mt-3",
                ),
                dcc.Checklist(
                    id="agent-copilot-artifacts",
                    options=artifact_options,
                    value=default_artifacts,
                    className="small",
                ),
                dbc.Button(
                    "Generate Action Card",
                    id="agent-copilot-generate",
                    color="primary",
                    className="mt-3",
                    disabled=not context.enabled,
                ),
            ]
        ),
        className="mt-3",
    )


def _render_agent_context_table(context: AgentCopilotContext) -> Any:
    rows = [
        html.Tr([html.Th("Run"), html.Td(context.scope.run_id or "-")]),
        html.Tr([html.Th("Candidate"), html.Td(context.scope.candidate_id or "-")]),
        html.Tr(
            [
                html.Th("Model Profile"),
                html.Td(context.model_profile or "-"),
            ]
        ),
        html.Tr(
            [
                html.Th("Endpoint"),
                html.Td(context.endpoint_class.replace("_", " ")),
            ]
        ),
        html.Tr(
            [
                html.Th("Promotion Seeds Visible"),
                html.Td(_format_bool(context.seed_redaction["promotion_seed_ids_visible"])),
            ]
        ),
        html.Tr(
            [
                html.Th("Hidden Stress Paths Visible"),
                html.Td(_format_bool(context.seed_redaction["hidden_stress_paths_visible"])),
            ]
        ),
    ]
    return dbc.Table(
        [html.Tbody(rows)],
        bordered=True,
        responsive=True,
        size="sm",
        className="mt-3 mb-0",
    )


def _render_agent_artifact_table(context: AgentCopilotContext) -> Any:
    if not context.artifacts:
        return html.Div()
    rows = [
        html.Tr(
            [
                html.Td(artifact.name),
                html.Td(artifact.artifact_kind),
                html.Td(artifact.seed_split or "-"),
                html.Td(_format_bool(artifact.redacted)),
                html.Td(artifact.artifact_id),
            ]
        )
        for artifact in context.artifacts
    ]
    return dbc.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("Artifact"),
                        html.Th("Kind"),
                        html.Th("Split"),
                        html.Th("Redacted"),
                        html.Th("ID"),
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


def _render_agent_action_card(card: AgentActionCard) -> Any:
    impact_color = "warning" if card.mdp_impact == "modeling_proposal" else "success"
    children: list[Any] = [
        dbc.CardHeader(
            [
                html.Span(card.requested_action, className="me-2"),
                dbc.Badge(card.agent_role, color="secondary", className="me-2"),
                dbc.Badge(card.status, color="info", className="me-2"),
                dbc.Badge(card.mdp_impact, color=impact_color),
            ]
        ),
        dbc.CardBody(
            [
                html.P(card.response_summary, className="mb-2"),
                _render_agent_card_metadata(card),
                *_render_agent_issues(card.issues),
            ]
        ),
    ]
    return dbc.Card(children, className="mt-2")


def _render_agent_card_metadata(card: AgentActionCard) -> Any:
    rows = [
        html.Tr(
            [
                html.Th("Citations"),
                html.Td(_artifact_path_list(tuple(card.artifact_citations))),
            ]
        )
    ]
    if card.proposed_command is not None:
        rows.append(
            html.Tr(
                [
                    html.Th("Command"),
                    html.Td(html.Code(" ".join(card.proposed_command), className="text-light")),
                ]
            )
        )
    if card.proposed_config_diff is not None:
        rows.append(
            html.Tr(
                [
                    html.Th("Config Diff"),
                    html.Td(
                        html.Pre(
                            artifact_payload_for_display(
                                ArtifactPreview(
                                    name="agent_config_diff",
                                    path="",
                                    kind="json",
                                    exists=True,
                                    content=dict(card.proposed_config_diff),
                                )
                            ),
                            className="bg-dark text-light p-3 mb-0",
                        )
                    ),
                ]
            )
        )
    return dbc.Table(
        [html.Tbody(rows)],
        bordered=True,
        responsive=True,
        size="sm",
        className="mb-0",
    )


def _render_agent_issues(issues: tuple[Any, ...]) -> list[Any]:
    alerts = []
    color_by_severity = {"info": "info", "warning": "warning", "error": "danger"}
    for issue in issues:
        message = issue.message
        if issue.artifact_id:
            message = f"{message} ({issue.artifact_id})"
        alerts.append(
            dbc.Alert(
                message,
                color=color_by_severity.get(issue.severity, "secondary"),
                className="py-2 my-2",
            )
        )
    return alerts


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


def _render_promotion_review_room(run: ArtifactRun) -> Any:
    if run.kind != "discovery" or not run.promotion_packages:
        return html.Div()
    return html.Div(
        [
            html.H5("Promotion Review Room", className="mt-4"),
            html.Div(
                [_render_promotion_package(package) for package in run.promotion_packages],
                className="d-grid gap-3",
            ),
        ],
        id="promotion-review-room",
    )


def _render_promotion_package(package: PromotionReviewPackage) -> Any:
    return dbc.Card(
        [
            dbc.CardHeader(
                [
                    html.Span(package.candidate_node_id, className="me-2"),
                    dbc.Badge(
                        package.status.replace("_", " "),
                        color=_promotion_status_color(package.status),
                        className="me-2",
                    ),
                    dbc.Badge(
                        "human review required"
                        if package.human_review_required
                        else "human review missing",
                        color="warning" if package.human_review_required else "danger",
                        className="me-2",
                    ),
                    dbc.Badge("no approval authority", color="secondary"),
                ]
            ),
            dbc.CardBody(
                [
                    _render_promotion_checklist(package.checklist),
                    _render_promotion_mdp(package),
                    _render_promotion_seed_policy(package),
                    _render_promotion_evidence(package),
                    _render_promotion_baselines(package),
                    _render_promotion_kpis(package),
                    _render_promotion_runtime(package),
                    _render_promotion_findings(package),
                    _render_promotion_string_list(
                        "Validation Commands",
                        package.validation_commands,
                        code=True,
                    ),
                    _render_promotion_string_list("Failure Modes", package.failure_modes),
                    _render_promotion_string_list("Risks", package.risks),
                    _render_promotion_source_artifacts(package),
                    _render_promotion_pr_draft(package),
                ]
            ),
        ],
        className="mt-3",
    )


def _render_promotion_checklist(checklist: tuple[PromotionChecklistItem, ...]) -> Any:
    rows = [
        html.Tr(
            [
                html.Td(item.label),
                html.Td(
                    dbc.Badge(
                        item.status,
                        color=_promotion_readiness_color(item.status),
                    )
                ),
                html.Td(item.message),
            ]
        )
        for item in checklist
    ]
    return html.Div(
        [
            html.H6("Review Readiness", className="mt-1"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr([html.Th("Check"), html.Th("State"), html.Th("Evidence")])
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


def _render_promotion_mdp(package: PromotionReviewPackage) -> Any:
    declaration = (
        html.Details(
            [
                html.Summary("MDP Declaration"),
                html.Pre(
                    artifact_payload_for_display(
                        ArtifactPreview(
                            name="mdp_declaration",
                            path=package.review.path,
                            kind="json",
                            exists=True,
                            content=package.mdp_declaration,
                        )
                    ),
                    className="bg-dark text-light p-3 mt-2",
                ),
            ],
            className="mt-2",
        )
        if package.mdp_declaration
        else html.Div()
    )
    return html.Div(
        [
            html.H6("MDP Effects", className="mt-3"),
            dbc.Table(
                [
                    html.Tbody(
                        [
                            html.Tr([html.Th("Summary"), html.Td(package.mdp_summary or "-")]),
                            html.Tr(
                                [
                                    html.Th("Declared Changes"),
                                    html.Td(
                                        ", ".join(package.declared_mdp_changes)
                                        if package.declared_mdp_changes
                                        else "none"
                                    ),
                                ]
                            ),
                        ]
                    )
                ],
                bordered=True,
                responsive=True,
                size="sm",
            ),
            declaration,
        ]
    )


def _render_promotion_seed_policy(package: PromotionReviewPackage) -> Any:
    return html.Div(
        [
            html.H6("Held-Out Evidence Summary", className="mt-3"),
            html.Pre(
                artifact_payload_for_display(
                    ArtifactPreview(
                        name="seed_policy",
                        path=package.review.path,
                        kind="json",
                        exists=True,
                        content=package.seed_policy,
                    )
                ),
                className="bg-dark text-light p-3",
            ),
        ]
    )


def _render_promotion_evidence(package: PromotionReviewPackage) -> Any:
    if not package.evidence:
        return dbc.Alert("No promotion evidence nodes found.", color="warning", className="py-2")
    rows = []
    for node in package.evidence:
        metrics = node.get("metrics") if isinstance(node.get("metrics"), Mapping) else {}
        rows.append(
            html.Tr(
                [
                    html.Td(str(node.get("node_type") or "-")),
                    html.Td(str(node.get("status") or "-")),
                    html.Td(str(node.get("seed_split") or "-")),
                    html.Td(str(node.get("gate_name") or "-")),
                    html.Td(str(node.get("scenario") or "-")),
                    html.Td(_format_metric(_coerce_float(metrics.get("mean_total_cost")))),
                    html.Td(_format_delta(_first_baseline_delta(node))),
                    html.Td(_format_seconds(_coerce_float(node.get("runtime_sec")))),
                    html.Td(_format_bytes(_coerce_int(node.get("peak_memory_bytes")))),
                    html.Td(_artifact_path_list(_artifact_paths_from_mapping(node))),
                ]
            )
        )
    return html.Div(
        [
            html.H6("Ablations, Replication, And Aggregation", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Stage"),
                                html.Th("Status"),
                                html.Th("Split"),
                                html.Th("Gate"),
                                html.Th("Scenario"),
                                html.Th("Mean Cost"),
                                html.Th("Baseline Delta"),
                                html.Th("Runtime"),
                                html.Th("Memory"),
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
            ),
        ]
    )


def _render_promotion_baselines(package: PromotionReviewPackage) -> Any:
    if not package.baseline_comparisons:
        return dbc.Alert(
            "No baseline comparison artifacts found.",
            color="warning",
            className="py-2",
        )
    rows = [
        html.Tr(
            [
                html.Td(str(comparison.get("baseline_id") or "-")),
                html.Td(_format_delta(comparison.get("delta_mean_total_cost"))),
                html.Td(_format_delta(comparison.get("percent_delta_mean_total_cost"))),
                html.Td(_format_bool(comparison.get("common_random_numbers"))),
                html.Td(str(comparison.get("reason") or "-")),
            ]
        )
        for comparison in package.baseline_comparisons
    ]
    return html.Div(
        [
            html.H6("Baseline Comparisons", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Baseline"),
                                html.Th("Mean Cost Delta"),
                                html.Th("Percent Delta"),
                                html.Th("CRN"),
                                html.Th("Reason"),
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


def _render_promotion_kpis(package: PromotionReviewPackage) -> Any:
    if not package.kpi_decomposition:
        return dbc.Alert("No KPI decomposition found.", color="warning", className="py-2")
    rows = [
        html.Tr([html.Td(name), html.Td(str(value))])
        for name, value in package.kpi_decomposition
    ]
    return html.Div(
        [
            html.H6("KPI Decomposition", className="mt-3"),
            dbc.Table(
                [html.Thead(html.Tr([html.Th("Metric"), html.Th("Value")])), html.Tbody(rows)],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
            ),
        ]
    )


def _render_promotion_runtime(package: PromotionReviewPackage) -> Any:
    by_node = package.runtime_memory.get("by_node")
    rows = [
        html.Tr(
            [
                html.Th("Total Runtime"),
                html.Td(_format_seconds(_coerce_float(package.runtime_memory.get("total_runtime_sec")))),
            ]
        ),
        html.Tr(
            [
                html.Th("Max Peak Memory"),
                html.Td(_format_bytes(_coerce_int(package.runtime_memory.get("max_peak_memory_bytes")))),
            ]
        ),
    ]
    details = html.Div()
    if isinstance(by_node, list) and by_node:
        details = html.Details(
            [
                html.Summary("Runtime And Memory By Node"),
                html.Pre(
                    artifact_payload_for_display(
                        ArtifactPreview(
                            name="runtime_memory_by_node",
                            path=package.review.path,
                            kind="json",
                            exists=True,
                            content=by_node,
                        )
                    ),
                    className="bg-dark text-light p-3 mt-2",
                ),
            ],
            className="mt-2",
        )
    return html.Div(
        [
            html.H6("Runtime And Memory", className="mt-3"),
            dbc.Table([html.Tbody(rows)], bordered=True, responsive=True, size="sm"),
            details,
        ]
    )


def _render_promotion_findings(package: PromotionReviewPackage) -> Any:
    if not package.promotion_findings:
        return html.Div()
    rows = [
        html.Tr(
            [
                html.Td(str(finding.get("severity") or "-")),
                html.Td(str(finding.get("category") or "-")),
                html.Td(str(finding.get("message") or "-")),
            ]
        )
        for finding in package.promotion_findings
    ]
    return html.Div(
        [
            html.H6("Promotion Findings", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr([html.Th("Severity"), html.Th("Category"), html.Th("Message")])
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


def _render_promotion_string_list(
    title: str,
    values: tuple[str, ...],
    *,
    code: bool = False,
) -> Any:
    if not values:
        return html.Div()
    items = [
        html.Li(html.Code(value, className="text-light") if code else value)
        for value in values
    ]
    return html.Div([html.H6(title, className="mt-3"), html.Ul(items, className="mb-0")])


def _render_promotion_source_artifacts(package: PromotionReviewPackage) -> Any:
    rows = [
        html.Tr([html.Td("champion_review"), html.Td(package.review.path)]),
    ]
    if package.pr_draft is not None:
        rows.append(html.Tr([html.Td("champion_pr"), html.Td(package.pr_draft.path)]))
    rows.extend(html.Tr([html.Td(name), html.Td(path)]) for name, path in package.source_artifacts)
    return html.Div(
        [
            html.H6("Source Artifacts", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(html.Tr([html.Th("Artifact"), html.Th("Path")])),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
            ),
        ]
    )


def _render_promotion_pr_draft(package: PromotionReviewPackage) -> Any:
    if package.pr_draft is None or not package.pr_draft.exists:
        return html.Div()
    return html.Details(
        [
            html.Summary("PR Draft Text"),
            html.Pre(
                artifact_payload_for_display(package.pr_draft, max_chars=12000),
                className="bg-dark text-light p-3 mt-2",
            ),
        ],
        className="mt-3",
    )


def _promotion_status_color(status: str) -> str:
    return {
        "needs_human_review": "warning",
        "blocked": "danger",
    }.get(status, "secondary")


def _promotion_readiness_color(status: str) -> str:
    return {
        "ready": "success",
        "warning": "warning",
        "blocked": "danger",
    }.get(status, "secondary")


def _first_baseline_delta(node: dict[str, Any]) -> Any:
    comparisons = node.get("baseline_comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        return None
    first = comparisons[0]
    if not isinstance(first, Mapping):
        return None
    return first.get("delta_mean_total_cost")


def _artifact_paths_from_mapping(payload: Mapping[str, Any]) -> tuple[str, ...]:
    raw_paths = payload.get("artifact_paths")
    if isinstance(raw_paths, Mapping):
        return tuple(str(value) for value in raw_paths.values() if isinstance(value, str))
    if isinstance(raw_paths, list | tuple):
        return tuple(str(value) for value in raw_paths if isinstance(value, str))
    return ()


def _coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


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
