"""Dash shell for the read-only researcher artifact browser."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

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
    OpsAlert,
    OpsLaunchRecord,
    OpsTelemetryRecord,
    OpsThroughputView,
    PromotionChecklistItem,
    PromotionReviewPackage,
    artifact_payload_for_display,
    candidate_leaderboard,
    candidate_triage_labels,
    experiment_nodes_by_type,
    load_browser_state,
    ops_throughput_view,
    representation_families,
    split_candidate_groups,
    ts1_limitation_messages,
)
from inventory_lab.researcher_ui.discovery_console import (
    ConsoleStepLaunchSpec,
    StepBlueprint,
    StepContext,
    build_phase4_step_launch_spec,
    phase4_console_blueprints,
)
from inventory_lab.researcher_ui.step_runner import (
    StepRunHandle,
    StepRunner,
    StepRunState,
    build_selection_event,
)

_log = logging.getLogger(__name__)
_cached_state: ArtifactBrowserState | None = None
_cached_agent_settings: AgentCopilotSettings | None = None
_active_step_handles: dict[str, StepRunHandle] = {}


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
            dcc.Store(id="artifact-browser-root", data=str(state.root)),
            dcc.Store(id="discovery-console-approvals", data={}),
            dcc.Interval(
                id="discovery-console-poll",
                interval=2_000,
                n_intervals=0,
            ),
            dcc.Tabs(
                id="artifact-browser-tabs",
                value="artifact-browser-tab",
                children=[
                    dcc.Tab(
                        label="Artifact Browser",
                        value="artifact-browser-tab",
                        children=_browser_tab_layout(state, options, selected),
                    ),
                    dcc.Tab(
                        label="Discovery Loop Console",
                        value="discovery-console-tab",
                        children=_discovery_console_tab_layout(state, options, selected),
                    ),
                ],
                className="mt-3",
            ),
            html.Footer(
                html.Small(f"Artifact root: {state.root}"),
                className="text-muted mt-4 mb-2 d-block",
            ),
        ],
        fluid=True,
    )


def _browser_tab_layout(
    state: ArtifactBrowserState,
    options: list[dict[str, str]],
    selected: str | None,
) -> list[Any]:
    return [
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
        )
    ]


def _discovery_console_tab_layout(
    state: ArtifactBrowserState,
    options: list[dict[str, str]],
    selected: str | None,
) -> list[Any]:
    discovery_options = [
        option
        for option in options
        if state.get_run(option["value"]) is not None
        and state.get_run(option["value"]).kind == "discovery"
    ]
    selected_discovery = (
        selected
        if selected is not None
        and state.get_run(selected) is not None
        and state.get_run(selected).kind == "discovery"
        else (discovery_options[0]["value"] if discovery_options else None)
    )
    return [
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.H5("Discovery Loop Console", className="mt-3"),
                        dcc.Dropdown(
                            id="discovery-console-run-picker",
                            options=discovery_options,
                            value=selected_discovery,
                            clearable=False,
                            style={"color": "#111"},
                        ),
                        html.Div(id="discovery-console-action-result", className="mt-3"),
                    ],
                    md=3,
                ),
                dbc.Col(
                    html.Div(
                        _render_discovery_console(selected_discovery, approvals={}),
                        id="discovery-console-body",
                    ),
                    md=9,
                ),
            ],
            className="g-4",
        )
    ]


@callback(
    Output("artifact-run-picker", "options"),
    Output("artifact-run-picker", "value"),
    Output("artifact-run-detail", "children"),
    Input("discovery-console-poll", "n_intervals"),
    Input("artifact-run-picker", "value"),
    State("artifact-browser-root", "data"),
)
def update_artifact_run(
    _n_intervals: int | None,
    run_key: str | None,
    artifact_root: str | None,
) -> tuple[list[dict[str, str]], str | None, Any]:
    """Refresh artifact state and render the selected browser run."""
    state = _reload_browser_state(artifact_root)
    options = _run_options(state.runs)
    selected = _valid_run_key(state, run_key)
    return options, selected, _render_selected_run(selected)


@callback(
    Output("discovery-console-run-picker", "options"),
    Output("discovery-console-run-picker", "value"),
    Output("discovery-console-body", "children"),
    Input("discovery-console-poll", "n_intervals"),
    Input("discovery-console-run-picker", "value"),
    Input("discovery-console-approvals", "data"),
    Input("discovery-console-idea-picker", "value"),
    Input("discovery-console-task-packet-picker", "value"),
    Input("discovery-console-candidate-node-picker", "value"),
    Input("discovery-console-runner-gate", "value"),
    Input("discovery-console-runner-options", "value"),
    Input("discovery-console-runner-max-candidates", "value"),
    Input("discovery-console-runner-max-workers", "value"),
    Input("discovery-console-human-decision", "value"),
    Input("discovery-console-human-reviewer", "value"),
    Input("discovery-console-human-rationale", "value"),
    Input("discovery-console-human-confirm", "value"),
    State("artifact-browser-root", "data"),
)
def update_discovery_console(
    _n_intervals: int | None,
    run_key: str | None,
    approvals: Mapping[str, str] | None,
    selected_idea_ids: list[str] | str | None,
    selected_task_packet: str | None,
    selected_candidate_node: str | None,
    runner_gate: str | None,
    runner_options: list[str] | str | None,
    runner_max_candidates: int | float | str | None,
    runner_max_workers: int | float | str | None,
    human_decision: str | None,
    human_reviewer: str | None,
    human_rationale: str | None,
    human_confirm: list[str] | str | None,
    artifact_root: str | None,
) -> tuple[list[dict[str, str]], str | None, Any]:
    """Refresh runner state and render the Discovery Loop Console tab."""
    state = _reload_browser_state(artifact_root)
    _poll_active_handles(state)
    options = _run_options(tuple(run for run in state.runs if run.kind == "discovery"))
    selected = _valid_discovery_run_key(state, run_key)
    return (
        options,
        selected,
        _render_discovery_console(
            selected,
            approvals=approvals or {},
            selected_idea_ids=_selected_strings(selected_idea_ids),
            selected_task_packet=selected_task_packet,
            selected_candidate_node=selected_candidate_node,
            runner_gate=runner_gate,
            runner_single_gate="single_gate" in _selected_strings(runner_options),
            runner_resume=_resume_control_value(runner_options),
            runner_max_candidates=_optional_positive_int(runner_max_candidates),
            runner_max_workers=_optional_positive_int(runner_max_workers),
            human_decision=human_decision,
            human_reviewer=human_reviewer or "",
            human_rationale=human_rationale or "",
            human_accepted_confirmed="accepted_confirmed"
            in _selected_strings(human_confirm),
        ),
    )


@callback(
    Output("discovery-console-approvals", "data"),
    Input({"type": "discovery-step-approve", "step_id": ALL}, "n_clicks"),
    Input({"type": "discovery-step-deny", "step_id": ALL}, "n_clicks"),
    State("discovery-console-run-picker", "value"),
    State("discovery-console-approvals", "data"),
    prevent_initial_call=True,
)
def update_discovery_step_approval(
    _approve_clicks: list[int | None],
    _deny_clicks: list[int | None],
    run_key: str | None,
    approvals: Mapping[str, str] | None,
) -> dict[str, str]:
    """Store explicit per-run approval or denial for a console step."""
    triggered = ctx.triggered_id
    if not isinstance(triggered, dict) or run_key is None:
        return dict(approvals or {})
    step_id = str(triggered.get("step_id") or "")
    action = str(triggered.get("type") or "")
    if not step_id:
        return dict(approvals or {})
    next_approvals = dict(approvals or {})
    key = _approval_key(run_key, step_id)
    if action == "discovery-step-approve":
        next_approvals[key] = "approved"
    elif action == "discovery-step-deny":
        next_approvals[key] = "denied"
    return next_approvals


@callback(
    Output("discovery-console-action-result", "children"),
    Input({"type": "discovery-step-run", "step_id": ALL}, "n_clicks"),
    Input({"type": "discovery-step-cancel", "step_id": ALL}, "n_clicks"),
    State("discovery-console-run-picker", "value"),
    State("discovery-console-approvals", "data"),
    State("discovery-console-idea-picker", "value"),
    State("discovery-console-task-packet-picker", "value"),
    State("discovery-console-candidate-node-picker", "value"),
    State("discovery-console-runner-gate", "value"),
    State("discovery-console-runner-options", "value"),
    State("discovery-console-runner-max-candidates", "value"),
    State("discovery-console-runner-max-workers", "value"),
    State("discovery-console-human-decision", "value"),
    State("discovery-console-human-reviewer", "value"),
    State("discovery-console-human-rationale", "value"),
    State("discovery-console-human-confirm", "value"),
    State("artifact-browser-root", "data"),
    prevent_initial_call=True,
)
def run_or_cancel_discovery_step(
    _run_clicks: list[int | None],
    _cancel_clicks: list[int | None],
    run_key: str | None,
    approvals: Mapping[str, str] | None,
    selected_idea_ids: list[str] | str | None,
    selected_task_packet: str | None,
    selected_candidate_node: str | None,
    runner_gate: str | None,
    runner_options: list[str] | str | None,
    runner_max_candidates: int | float | str | None,
    runner_max_workers: int | float | str | None,
    human_decision: str | None,
    human_reviewer: str | None,
    human_rationale: str | None,
    human_confirm: list[str] | str | None,
    artifact_root: str | None,
) -> Any:
    """Launch or cancel one approved console step through the persistent runner."""
    triggered = ctx.triggered_id
    if not isinstance(triggered, dict) or run_key is None:
        return no_update
    step_id = str(triggered.get("step_id") or "")
    action = str(triggered.get("type") or "")
    state = _reload_browser_state(artifact_root)
    run = state.get_run(run_key)
    if run is None or run.kind != "discovery":
        return dbc.Alert("Select a discovery run before launching a console step.", color="warning")
    spec = _build_console_step_spec(
        run,
        step_id,
        selected_idea_ids=_selected_strings(selected_idea_ids),
        selected_task_packet=selected_task_packet,
        selected_candidate_node=selected_candidate_node,
        runner_gate=runner_gate,
        runner_single_gate="single_gate" in _selected_strings(runner_options),
        runner_resume=_resume_control_value(runner_options),
        runner_max_candidates=_optional_positive_int(runner_max_candidates),
        runner_max_workers=_optional_positive_int(runner_max_workers),
        human_decision=human_decision,
        human_reviewer=human_reviewer or "",
        human_rationale=human_rationale or "",
        human_accepted_confirmed="accepted_confirmed" in _selected_strings(human_confirm),
    )
    if spec is None:
        return dbc.Alert(f"Unknown Phase 4 console step: {step_id}", color="danger")
    runner = StepRunner(run.path.parent)
    active_state = _matching_step_state(runner, spec.preview)
    if action == "discovery-step-cancel":
        if active_state is None or active_state.reservation_status != "running":
            return dbc.Alert("No running launch exists for that step.", color="warning")
        cancelled = runner.cancel(
            active_state.launch_id,
            handle=_active_step_handles.get(active_state.launch_id),
        )
        return dbc.Alert(
            f"Cancelled {spec.blueprint.title}: {cancelled.execution_status}",
            color="warning",
        )

    approval_state = dict(approvals or {}).get(_approval_key(run_key, step_id), "preview_only")
    block = _launch_block_reason(spec, approval_state, active_state)
    if block is not None:
        return dbc.Alert(block, color="warning")

    selection_events = _selection_events_for_step(spec)
    handle = runner.launch(
        spec.preview,
        context=spec.context,
        readiness=spec.readiness,
        selection_events=selection_events,
    )
    _active_step_handles[handle.launch_id] = handle
    launched = handle.state
    color = "danger" if launched.execution_status == "failed" else "success"
    return dbc.Alert(
        f"{spec.blueprint.title}: {launched.reservation_status} ({launched.execution_status})",
        color=color,
    )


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
            _render_ops_throughput_view(run),
            _render_promotion_review_room(run),
            *_render_failure_taxonomy(run),
            _render_discovery_workbench(run),
            _render_artifact_section(run.artifacts),
            _render_candidate_section(run),
        ]
    )


def _render_discovery_console(
    run_key: str | None,
    *,
    approvals: Mapping[str, str],
    selected_idea_ids: tuple[str, ...] = (),
    selected_task_packet: str | None = None,
    selected_candidate_node: str | None = None,
    runner_gate: str | None = None,
    runner_single_gate: bool = False,
    runner_resume: bool | None = None,
    runner_max_candidates: int | None = None,
    runner_max_workers: int | None = None,
    human_decision: str | None = None,
    human_reviewer: str = "",
    human_rationale: str = "",
    human_accepted_confirmed: bool = False,
) -> Any:
    state = get_cached_state()
    run = state.get_run(run_key)
    if run is None or run.kind != "discovery":
        return dbc.Alert(
            "No discovery run is selected. Create or select a discovery artifact run first.",
            color="warning",
            className="mt-3",
        )

    idea_options = _idea_picker_options(run.path)
    task_packet_options = _task_packet_picker_options(run.path)
    candidate_options = _candidate_node_picker_options(run.path)
    gate_options = _gate_picker_options(run.path)
    selected_task = selected_task_packet
    children: list[Any] = [
        html.Div(
            [
                html.H3("Discovery Loop Console", className="mt-3 mb-1"),
                html.Div(
                    [
                        dbc.Badge("smoke tier", color="info", className="me-2"),
                        dbc.Badge("TS1 step-through", color="primary", className="me-2"),
                        dbc.Badge("runner", color="warning", className="me-2"),
                        dbc.Badge("promotion review", color="danger", className="me-2"),
                        dbc.Badge("artifact-grounded", color="secondary"),
                    ],
                    className="mb-2",
                ),
                html.Small(str(run.path), className="text-muted"),
            ]
        ),
        _render_console_picker_controls(
            idea_options,
            selected_idea_ids=selected_idea_ids,
            task_packet_options=task_packet_options,
            selected_task_packet=selected_task,
            candidate_options=candidate_options,
            selected_candidate_node=selected_candidate_node,
            gate_options=gate_options,
            runner_gate=runner_gate,
            runner_single_gate=runner_single_gate,
            runner_resume=runner_resume,
            runner_max_candidates=runner_max_candidates,
            runner_max_workers=runner_max_workers,
            human_decision=human_decision,
            human_reviewer=human_reviewer,
            human_rationale=human_rationale,
            human_accepted_confirmed=human_accepted_confirmed,
        ),
    ]
    grouped = _phase4_specs_by_workflow(
        run,
        selected_idea_ids=selected_idea_ids,
        selected_task_packet=selected_task,
        selected_candidate_node=selected_candidate_node,
        runner_gate=runner_gate,
        runner_single_gate=runner_single_gate,
        runner_resume=runner_resume,
        runner_max_candidates=runner_max_candidates,
        runner_max_workers=runner_max_workers,
        human_decision=human_decision,
        human_reviewer=human_reviewer,
        human_rationale=human_rationale,
        human_accepted_confirmed=human_accepted_confirmed,
    )
    for workflow, specs in grouped.items():
        title = _workflow_title(workflow)
        children.append(html.H5(title, className="mt-4"))
        children.append(
            html.Div(
                [
                    _render_discovery_step_card(
                        run_key=run.key,
                        spec=spec,
                        approval_state=approvals.get(
                            _approval_key(run.key, spec.blueprint.step_id),
                            "preview_only",
                        ),
                    )
                    for spec in specs
                ],
                className="d-grid gap-3",
            )
        )
    return html.Div(children, id="discovery-loop-console")


def _render_console_picker_controls(
    idea_options: list[dict[str, str]],
    *,
    selected_idea_ids: tuple[str, ...],
    task_packet_options: list[dict[str, str]],
    selected_task_packet: str | None,
    candidate_options: list[dict[str, str]],
    selected_candidate_node: str | None,
    gate_options: list[dict[str, str]],
    runner_gate: str | None,
    runner_single_gate: bool,
    runner_resume: bool | None,
    runner_max_candidates: int | None,
    runner_max_workers: int | None,
    human_decision: str | None,
    human_reviewer: str,
    human_rationale: str,
    human_accepted_confirmed: bool,
) -> Any:
    runner_option_values = []
    if runner_single_gate:
        runner_option_values.append("single_gate")
    if runner_resume is True:
        runner_option_values.append("resume")
    elif runner_resume is False:
        runner_option_values.append("no_resume")
    return dbc.Card(
        dbc.CardBody(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label("Ideas", htmlFor="discovery-console-idea-picker"),
                                dcc.Dropdown(
                                    id="discovery-console-idea-picker",
                                    options=idea_options,
                                    value=list(selected_idea_ids),
                                    multi=True,
                                    clearable=True,
                                    placeholder="Select explicit idea IDs",
                                    style={"color": "#111"},
                                ),
                            ],
                            md=6,
                        ),
                        dbc.Col(
                            [
                                html.Label(
                                    "Task Packet",
                                    htmlFor="discovery-console-task-packet-picker",
                                ),
                                dcc.Dropdown(
                                    id="discovery-console-task-packet-picker",
                                    options=task_packet_options,
                                    value=selected_task_packet,
                                    clearable=True,
                                    placeholder="Select a task packet",
                                    style={"color": "#111"},
                                ),
                            ],
                            md=6,
                        ),
                    ],
                    className="g-3",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label(
                                    "Candidate Node",
                                    htmlFor="discovery-console-candidate-node-picker",
                                ),
                                dcc.Dropdown(
                                    id="discovery-console-candidate-node-picker",
                                    options=candidate_options,
                                    value=selected_candidate_node,
                                    clearable=True,
                                    placeholder="Select candidate node",
                                    style={"color": "#111"},
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Label("Runner Gate", htmlFor="discovery-console-runner-gate"),
                                dcc.Dropdown(
                                    id="discovery-console-runner-gate",
                                    options=gate_options,
                                    value=runner_gate,
                                    clearable=True,
                                    placeholder="Use config default gate",
                                    style={"color": "#111"},
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Label(
                                    "Runner Options",
                                    htmlFor="discovery-console-runner-options",
                                ),
                                dcc.Checklist(
                                    id="discovery-console-runner-options",
                                    options=[
                                        {"label": "Single gate", "value": "single_gate"},
                                        {"label": "Resume", "value": "resume"},
                                        {"label": "No resume", "value": "no_resume"},
                                    ],
                                    value=runner_option_values,
                                    className="small",
                                ),
                            ],
                            md=4,
                        ),
                    ],
                    className="g-3 mt-2",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label(
                                    "Max Candidates",
                                    htmlFor="discovery-console-runner-max-candidates",
                                ),
                                dcc.Input(
                                    id="discovery-console-runner-max-candidates",
                                    type="number",
                                    min=1,
                                    step=1,
                                    value=runner_max_candidates,
                                    placeholder="Config default",
                                    className="form-control",
                                ),
                            ],
                            md=3,
                        ),
                        dbc.Col(
                            [
                                html.Label(
                                    "Max Workers",
                                    htmlFor="discovery-console-runner-max-workers",
                                ),
                                dcc.Input(
                                    id="discovery-console-runner-max-workers",
                                    type="number",
                                    min=1,
                                    step=1,
                                    value=runner_max_workers,
                                    placeholder="Config default",
                                    className="form-control",
                                ),
                            ],
                            md=3,
                        ),
                        dbc.Col(
                            [
                                html.Label(
                                    "Human Decision",
                                    htmlFor="discovery-console-human-decision",
                                ),
                                dcc.Dropdown(
                                    id="discovery-console-human-decision",
                                    options=[
                                        {"label": "Accepted", "value": "accepted"},
                                        {"label": "Rejected", "value": "rejected"},
                                    ],
                                    value=human_decision,
                                    clearable=True,
                                    placeholder="Select decision",
                                    style={"color": "#111"},
                                ),
                            ],
                            md=3,
                        ),
                        dbc.Col(
                            [
                                html.Label(
                                    "Reviewer",
                                    htmlFor="discovery-console-human-reviewer",
                                ),
                                dcc.Input(
                                    id="discovery-console-human-reviewer",
                                    type="text",
                                    value=human_reviewer,
                                    placeholder="Reviewer",
                                    className="form-control",
                                ),
                            ],
                            md=3,
                        ),
                    ],
                    className="g-3 mt-2",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label(
                                    "Rationale",
                                    htmlFor="discovery-console-human-rationale",
                                ),
                                dcc.Textarea(
                                    id="discovery-console-human-rationale",
                                    value=human_rationale,
                                    style={"width": "100%", "minHeight": "70px"},
                                ),
                            ],
                            md=8,
                        ),
                        dbc.Col(
                            [
                                html.Label(
                                    "Confirmation",
                                    htmlFor="discovery-console-human-confirm",
                                ),
                                dcc.Checklist(
                                    id="discovery-console-human-confirm",
                                    options=[
                                        {
                                            "label": "Accepted decision confirmed",
                                            "value": "accepted_confirmed",
                                        }
                                    ],
                                    value=(
                                        ["accepted_confirmed"]
                                        if human_accepted_confirmed
                                        else []
                                    ),
                                    className="small",
                                ),
                            ],
                            md=4,
                        ),
                    ],
                    className="g-3 mt-2",
                )
            ]
        ),
        className="mt-3",
    )


def _render_discovery_step_card(
    *,
    run_key: str,
    spec: ConsoleStepLaunchSpec,
    approval_state: str,
) -> Any:
    runner = StepRunner(Path(spec.context.artifact_root or spec.context.run_dir or "."))
    latest_state = _matching_step_state(runner, spec.preview)
    active = latest_state is not None and latest_state.reservation_status == "running"
    blocked = _launch_block_reason(spec, approval_state, latest_state)
    run_disabled = blocked is not None
    cancel_disabled = not active
    header = dbc.CardHeader(
        [
            html.Span(spec.blueprint.title, className="me-2"),
            dbc.Badge(spec.blueprint.command_kind, color="secondary", className="me-2"),
            dbc.Badge(
                "complete" if spec.readiness.step_complete else "not complete",
                color="success" if spec.readiness.step_complete else "secondary",
                className="me-2",
            ),
            dbc.Badge(
                "launch ready" if spec.readiness.launch_ready else "blocked",
                color="success" if spec.readiness.launch_ready else "danger",
                className="me-2",
            ),
            dbc.Badge(
                approval_state.replace("_", " "),
                color=_launch_permission_color(approval_state),
                className="me-2",
            ),
            dbc.Badge(
                latest_state.execution_status if latest_state is not None else "not started",
                color=_launch_status_color(
                    latest_state.execution_status if latest_state is not None else "not_started"
                ),
            ),
        ]
    )
    return dbc.Card(
        [
            header,
            dbc.CardBody(
                [
                    html.P(spec.blueprint.description, className="mb-2"),
                    _render_step_command_preview(spec.preview),
                    *_render_launch_preview_issues(spec.preview.issues),
                    _render_step_checks("Prerequisites", spec.readiness.input_checks),
                    _render_step_checks("Local Preflight", spec.readiness.preflight_checks),
                    _render_step_outputs(spec.readiness.output_checks),
                    _render_runner_state(latest_state),
                    _render_step_controls(
                        spec.blueprint,
                        run_disabled=run_disabled,
                        cancel_disabled=cancel_disabled,
                        block_reason=blocked,
                    ),
                ]
            ),
        ],
        className="discovery-console-step-card",
    )


def _render_step_command_preview(preview: Any) -> Any:
    return html.Div(
        [
            html.H6("Command Preview", className="mt-2"),
            html.Code(" ".join(preview.command_preview), className="text-light"),
        ],
        className="mb-2",
    )


def _render_step_checks(label: str, checks: tuple[Any, ...]) -> Any:
    if not checks:
        return html.Div()
    rows = [
        html.Tr(
            [
                html.Td(check.label),
                html.Td(dbc.Badge(check.status, color=_check_status_color(check.status))),
                html.Td(_finding_summary(check.findings)),
                html.Td(_artifact_evidence_links(getattr(check, "evidence", ()))),
            ]
        )
        for check in checks
    ]
    return html.Div(
        [
            html.H6(label, className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Check"),
                                html.Th("Status"),
                                html.Th("Findings"),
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


def _render_step_outputs(checks: tuple[Any, ...]) -> Any:
    if not checks:
        return html.Div()
    return _render_step_checks("Expected Outputs", checks)


def _render_runner_state(state: StepRunState | None) -> Any:
    if state is None:
        return html.Div()
    last_journal = state.journal_tail[-1] if state.journal_tail else None
    service_rows = []
    if state.launch_kind == "service":
        service_rows = [
            html.Tr(
                [
                    html.Th("Service Endpoint"),
                    html.Td(
                        state.service_endpoint.get("url")
                        if isinstance(state.service_endpoint, Mapping)
                        else "-"
                    ),
                ]
            ),
            html.Tr(
                [
                    html.Th("Service Health"),
                    html.Td(state.service_health.get("status") or "-"),
                ]
            ),
            html.Tr([html.Th("Stop State"), html.Td(state.service_stop_state)]),
        ]
    return html.Div(
        [
            html.H6("Runner State", className="mt-3"),
            dbc.Table(
                [
                    html.Tbody(
                        [
                            html.Tr([html.Th("Launch"), html.Td(state.launch_id)]),
                            html.Tr(
                                [
                                    html.Th("Reservation"),
                                    html.Td(state.reservation_status),
                                ]
                            ),
                            html.Tr([html.Th("Execution"), html.Td(state.execution_status)]),
                            *service_rows,
                            html.Tr(
                                [
                                    html.Th("Artifact Heartbeat"),
                                    html.Td(
                                        f"{len(state.artifact_snapshot)} files, "
                                        f"{len(state.artifact_changes)} recent changes"
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    html.Th("Last Journal Event"),
                                    html.Td(
                                        artifact_payload_for_display(
                                            ArtifactPreview(
                                                name="last_journal_event",
                                                path="journal.jsonl",
                                                kind="json",
                                                exists=last_journal is not None,
                                                content=last_journal or {},
                                            ),
                                            max_chars=800,
                                        )
                                        if last_journal is not None
                                        else "-"
                                    ),
                                ]
                            ),
                            html.Tr([html.Th("Typed Outputs"), html.Td(state.validator_status)]),
                        ]
                    )
                ],
                bordered=True,
                responsive=True,
                size="sm",
            ),
            _render_runner_tail("stdout", state.stdout_tail),
            _render_runner_tail("stderr", state.stderr_tail),
            _render_runner_output_checks(state),
        ]
    )


def _render_runner_tail(label: str, text: str) -> Any:
    if not text:
        return html.Div()
    return html.Details(
        [
            html.Summary(f"{label} tail"),
            html.Pre(text, className="bg-dark text-light p-3 mt-2"),
        ],
        className="mt-2",
    )


def _render_runner_output_checks(state: StepRunState) -> Any:
    if not state.output_checks:
        return html.Div()
    rows = [
        html.Tr(
            [
                html.Td(str(check.get("label") or check.get("check_id") or "-")),
                html.Td(
                    dbc.Badge(
                        str(check.get("status") or "unknown"),
                        color=_check_status_color(str(check.get("status") or "unknown")),
                    )
                ),
                html.Td(_finding_dict_summary(check.get("findings"))),
            ]
        )
        for check in state.output_checks
    ]
    return dbc.Table(
        [
            html.Thead(html.Tr([html.Th("Output"), html.Th("Status"), html.Th("Findings")])),
            html.Tbody(rows),
        ],
        bordered=True,
        hover=True,
        responsive=True,
        size="sm",
        className="mt-2",
    )


def _render_step_controls(
    blueprint: StepBlueprint,
    *,
    run_disabled: bool,
    cancel_disabled: bool,
    block_reason: str | None,
) -> Any:
    return html.Div(
        [
            dbc.Button(
                "Approve",
                id={"type": "discovery-step-approve", "step_id": blueprint.step_id},
                color="success",
                size="sm",
                className="me-2",
            ),
            dbc.Button(
                "Deny",
                id={"type": "discovery-step-deny", "step_id": blueprint.step_id},
                color="secondary",
                size="sm",
                className="me-2",
            ),
            dbc.Button(
                "Run",
                id={"type": "discovery-step-run", "step_id": blueprint.step_id},
                color="primary",
                size="sm",
                disabled=run_disabled,
                className="me-2",
            ),
            dbc.Button(
                "Cancel",
                id={"type": "discovery-step-cancel", "step_id": blueprint.step_id},
                color="danger",
                size="sm",
                disabled=cancel_disabled,
            ),
            (
                html.Div(block_reason, className="small text-warning mt-2")
                if block_reason is not None
                else html.Div()
            ),
        ],
        className="mt-3",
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
        {"label": label, "value": value} for value, label in _AGENT_ROLE_OPTIONS.items()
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
                html.Th("Service Endpoint"),
                html.Td(
                    preview.service_endpoint.get("url")
                    if isinstance(preview.service_endpoint, Mapping)
                    else "-"
                ),
            ]
        ),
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


def _render_ops_throughput_view(run: ArtifactRun) -> Any:
    view = ops_throughput_view(run)
    if view is None:
        return html.Div()
    return html.Div(
        [
            html.H5("Ops And Throughput View", className="mt-4"),
            html.Div(
                [
                    dbc.Badge("operational telemetry", color="info", className="me-2"),
                    dbc.Badge("not ranking evidence", color="secondary", className="me-2"),
                    dbc.Badge(view.scenario or "unknown scenario", color="secondary"),
                ],
                className="mb-2",
            ),
            _render_ops_alerts(view.alerts),
            _render_ops_summary(view),
            _render_ops_queue_table(view),
            _render_ops_launch_audits(view),
            _render_ops_scheduler_state(view),
            _render_ops_failure_tables(view),
            _render_ops_runtime_memory(view),
            _render_ops_gpu_visibility(view),
            _render_ops_gate_timings(view),
            _render_ops_model_telemetry(view),
            _render_ops_artifact_links(view),
        ],
        id="ops-throughput-view",
    )


def _render_ops_alerts(alerts: tuple[OpsAlert, ...]) -> Any:
    if not alerts:
        return dbc.Alert("No ops alerts from loaded artifacts.", color="success", className="py-2")
    color_by_severity = {"info": "info", "warning": "warning", "error": "danger"}
    return html.Div(
        [
            dbc.Alert(
                [
                    html.Strong(alert.category.replace("_", " ")),
                    html.Span(f": {alert.message}"),
                    html.Small(
                        f" ({alert.evidence_path})" if alert.evidence_path else "",
                        className="text-muted",
                    ),
                ],
                color=color_by_severity.get(alert.severity, "secondary"),
                className="py-2 my-2",
            )
            for alert in alerts
        ]
    )


def _render_ops_summary(view: OpsThroughputView) -> Any:
    rows = [
        html.Tr([html.Th("Execution"), html.Td(_ops_execution_label(view))]),
        html.Tr([html.Th("Evaluated"), html.Td(_format_optional(view.evaluated_count))]),
        html.Tr(
            [
                html.Th("Evaluated This Run"),
                html.Td(_format_optional(view.evaluated_this_run)),
            ]
        ),
        html.Tr([html.Th("Passed"), html.Td(_format_optional(view.passed_count))]),
        html.Tr([html.Th("Failed"), html.Td(_format_optional(view.failed_count))]),
        html.Tr([html.Th("Valid Rate"), html.Td(_format_rate(view.valid_rate))]),
        html.Tr([html.Th("Timeout Rate"), html.Td(_format_rate(view.timeout_rate))]),
        html.Tr(
            [
                html.Th("Candidates Per Hour"),
                html.Td(_format_number(view.candidates_per_hour)),
            ]
        ),
        html.Tr(
            [
                html.Th("GPU Hours Per Valid Candidate"),
                html.Td(_format_number(view.gpu_hours_per_valid_candidate)),
            ]
        ),
        html.Tr([html.Th("Diversity"), html.Td(_ops_diversity_label(view.diversity))]),
    ]
    return html.Div(
        [
            html.H6("Throughput Summary", className="mt-3"),
            dbc.Table([html.Tbody(rows)], bordered=True, responsive=True, size="sm"),
        ]
    )


def _render_ops_queue_table(view: OpsThroughputView) -> Any:
    if not view.queue_counts:
        return html.Div()
    rows = [
        html.Tr([html.Td(status), html.Td(str(count))])
        for status, count in sorted(view.queue_counts.items())
    ]
    return html.Div(
        [
            html.H6("Queue State", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(html.Tr([html.Th("Status"), html.Th("Count")])),
                    html.Tbody(rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
            ),
        ]
    )


def _render_ops_launch_audits(view: OpsThroughputView) -> Any:
    if not view.launch_records:
        return html.Div()
    rows = [_render_ops_launch_row(record) for record in view.launch_records]
    return html.Div(
        [
            html.H6("Launch Audits", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Audit"),
                                html.Th("Command"),
                                html.Th("Permission"),
                                html.Th("Dry Run"),
                                html.Th("Execution"),
                                html.Th("Output"),
                                html.Th("Expected Outputs"),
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


def _render_ops_launch_row(record: OpsLaunchRecord) -> html.Tr:
    command = " ".join(record.command_preview) if record.command_preview else "-"
    endpoint = (
        record.service_endpoint.get("url")
        if isinstance(record.service_endpoint, Mapping)
        else None
    )
    return html.Tr(
        [
            html.Td([html.Div(record.audit_id), html.Small(record.source_path)]),
            html.Td(
                [
                    html.Div(record.command_kind or "-"),
                    html.Code(command, className="text-light"),
                ]
            ),
            html.Td(
                dbc.Badge(
                    record.permission_state.replace("_", " "),
                    color=_launch_permission_color(record.permission_state),
                )
            ),
            html.Td(
                dbc.Badge(
                    record.dry_run_status.replace("_", " "),
                    color=_launch_status_color(record.dry_run_status),
                )
            ),
            html.Td(
                dbc.Badge(
                    record.execution_status.replace("_", " "),
                    color=_launch_status_color(record.execution_status),
                )
            ),
            html.Td(record.output_root or endpoint or "-"),
            html.Td(", ".join(record.expected_outputs) if record.expected_outputs else "-"),
        ]
    )


def _render_ops_scheduler_state(view: OpsThroughputView) -> Any:
    if not view.scheduler and not view.scheduler_artifacts:
        return html.Div()
    rows = [
        html.Tr([html.Th(str(key)), html.Td(str(value))])
        for key, value in sorted(view.scheduler.items())
    ]
    artifact_rows = [
        html.Tr([html.Td(artifact.name), html.Td(artifact.path)])
        for artifact in view.scheduler_artifacts
    ]
    children: list[Any] = [html.H6("Scheduler State", className="mt-3")]
    if rows:
        children.append(dbc.Table([html.Tbody(rows)], bordered=True, responsive=True, size="sm"))
    if artifact_rows:
        children.append(
            dbc.Table(
                [
                    html.Thead(html.Tr([html.Th("Artifact"), html.Th("Path")])),
                    html.Tbody(artifact_rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
            )
        )
    return html.Div(children)


def _render_ops_failure_tables(view: OpsThroughputView) -> Any:
    if not view.failure_categories and not view.failure_domains:
        return html.Div()
    category_rows = [
        html.Tr(
            [
                html.Td(category),
                html.Td(_failure_domain_label(category, view.failure_domains)),
                html.Td(str(count)),
            ]
        )
        for category, count in sorted(view.failure_categories.items())
    ]
    domain_rows = [
        html.Tr([html.Td(domain), html.Td(str(count))])
        for domain, count in sorted(view.failure_domains.items())
    ]
    return html.Div(
        [
            html.H6("Failure Mix", className="mt-3"),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Table(
                            [
                                html.Thead(
                                    html.Tr(
                                        [
                                            html.Th("Category"),
                                            html.Th("Domain"),
                                            html.Th("Count"),
                                        ]
                                    )
                                ),
                                html.Tbody(category_rows),
                            ],
                            bordered=True,
                            hover=True,
                            responsive=True,
                            size="sm",
                        ),
                        md=8,
                    ),
                    dbc.Col(
                        dbc.Table(
                            [
                                html.Thead(html.Tr([html.Th("Domain"), html.Th("Count")])),
                                html.Tbody(domain_rows),
                            ],
                            bordered=True,
                            hover=True,
                            responsive=True,
                            size="sm",
                        ),
                        md=4,
                    ),
                ],
                className="g-3",
            ),
        ]
    )


def _render_ops_runtime_memory(view: OpsThroughputView) -> Any:
    rows = [
        html.Tr(
            [
                html.Th("Wall Clock"),
                html.Td(_format_seconds(_coerce_float(view.runtime.get("wall_clock_sec")))),
            ]
        ),
        html.Tr(
            [
                html.Th("Candidate Runtime Total"),
                html.Td(
                    _format_seconds(_coerce_float(view.runtime.get("candidate_runtime_sec_total")))
                ),
            ]
        ),
        html.Tr(
            [
                html.Th("Candidate Runtime Mean"),
                html.Td(
                    _format_seconds(_coerce_float(view.runtime.get("candidate_runtime_sec_mean")))
                ),
            ]
        ),
        html.Tr(
            [
                html.Th("Candidate Runtime Max"),
                html.Td(
                    _format_seconds(_coerce_float(view.runtime.get("candidate_runtime_sec_max")))
                ),
            ]
        ),
        html.Tr(
            [
                html.Th("Peak Memory Max"),
                html.Td(_format_bytes(_coerce_int(view.memory.get("peak_memory_bytes_max")))),
            ]
        ),
        html.Tr(
            [
                html.Th("Peak Memory Mean"),
                html.Td(_format_bytes(_coerce_int(view.memory.get("peak_memory_bytes_mean")))),
            ]
        ),
        html.Tr(
            [
                html.Th("GPU Runtime Total"),
                html.Td(_format_seconds(view.gpu_runtime_sec_total)),
            ]
        ),
    ]
    return html.Div(
        [
            html.H6("Runtime And Memory", className="mt-3"),
            dbc.Table([html.Tbody(rows)], bordered=True, responsive=True, size="sm"),
        ]
    )


def _render_ops_gpu_visibility(view: OpsThroughputView) -> Any:
    if not view.gpu_visibility and not view.hardware:
        return html.Div()
    visibility_rows = [
        html.Tr([html.Th(str(key)), html.Td(str(value))])
        for key, value in sorted(view.gpu_visibility.items())
        if key != "devices"
    ]
    device_rows = []
    devices = view.gpu_visibility.get("devices")
    if isinstance(devices, list):
        for device in devices:
            if isinstance(device, Mapping):
                device_rows.append(
                    html.Tr(
                        [
                            html.Td(str(device.get("index") or "-")),
                            html.Td(str(device.get("name") or "-")),
                        ]
                    )
                )
    hardware_rows = [
        html.Tr(
            [
                html.Td(row.get("candidate_id") or "-"),
                html.Td(row.get("seed_split") or "-"),
                html.Td(
                    artifact_payload_for_display(
                        ArtifactPreview(
                            name="hardware",
                            path=str(row.get("score_path") or ""),
                            kind="json",
                            exists=True,
                            content=row.get("hardware"),
                        ),
                        max_chars=1200,
                    )
                ),
            ]
        )
        for row in view.hardware[:8]
    ]
    children: list[Any] = [
        html.H6("GPU Budget And Hardware", className="mt-3"),
        dbc.Table([html.Tbody(visibility_rows)], bordered=True, responsive=True, size="sm"),
    ]
    if device_rows:
        children.append(
            dbc.Table(
                [
                    html.Thead(html.Tr([html.Th("Index"), html.Th("Device")])),
                    html.Tbody(device_rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
            )
        )
    if hardware_rows:
        children.append(
            dbc.Table(
                [
                    html.Thead(
                        html.Tr([html.Th("Candidate"), html.Th("Split"), html.Th("Hardware")])
                    ),
                    html.Tbody(hardware_rows),
                ],
                bordered=True,
                hover=True,
                responsive=True,
                size="sm",
            )
        )
    return html.Div(children)


def _render_ops_gate_timings(view: OpsThroughputView) -> Any:
    if not view.gate_timings:
        return html.Div()
    rows = [
        html.Tr(
            [
                html.Td(str(row.get("candidate_id") or "-")),
                html.Td(str(row.get("gate") or "-")),
                html.Td(str(row.get("status") or "-")),
                html.Td(_format_seconds(_coerce_float(row.get("runtime_sec")))),
                html.Td(_format_bytes(_coerce_int(row.get("peak_memory_bytes")))),
                html.Td(str(row.get("failure_category") or "-")),
                html.Td(str(row.get("score_path") or "-")),
            ]
        )
        for row in view.gate_timings[:25]
    ]
    return html.Div(
        [
            html.H6("Gate Timings", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Candidate"),
                                html.Th("Gate"),
                                html.Th("Status"),
                                html.Th("Runtime"),
                                html.Th("Memory"),
                                html.Th("Failure"),
                                html.Th("Score"),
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


def _render_ops_model_telemetry(view: OpsThroughputView) -> Any:
    if not view.telemetry:
        return html.Div()
    rows = [_render_ops_telemetry_row(record) for record in view.telemetry]
    return html.Div(
        [
            html.H6("NAT And Model Telemetry", className="mt-3"),
            dbc.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Artifact"),
                                html.Th("Status"),
                                html.Th("Model"),
                                html.Th("Endpoint"),
                                html.Th("Latency"),
                                html.Th("Retries"),
                                html.Th("Tokens"),
                                html.Th("Tool Calls"),
                                html.Th("Failures"),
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


def _render_ops_telemetry_row(record: OpsTelemetryRecord) -> html.Tr:
    tokens = record.total_tokens
    if tokens is None and (record.input_tokens is not None or record.output_tokens is not None):
        tokens = (record.input_tokens or 0) + (record.output_tokens or 0)
    return html.Tr(
        [
            html.Td(record.source_name),
            html.Td(record.status),
            html.Td(record.model_profile or "-"),
            html.Td(record.endpoint_class or "-"),
            html.Td(_format_latency_ms(record.latency_ms)),
            html.Td(_format_optional(record.retry_count)),
            html.Td(_format_optional(tokens)),
            html.Td(_format_optional(record.tool_call_count)),
            html.Td(str(record.failure_count)),
        ]
    )


def _render_ops_artifact_links(view: OpsThroughputView) -> Any:
    if not view.artifact_links:
        return html.Div()
    rows = [html.Tr([html.Td(name), html.Td(path)]) for name, path in view.artifact_links[:30]]
    return html.Div(
        [
            html.H6("Ops Evidence Links", className="mt-3"),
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


def _ops_execution_label(view: OpsThroughputView) -> str:
    if not view.execution:
        return "-"
    pieces = [
        str(view.execution.get("mode") or "unknown"),
        f"workers={view.execution.get('max_workers') or '-'}",
        f"executor={view.execution.get('executor_type') or '-'}",
    ]
    scheduler = view.execution.get("distributed_scheduler")
    if scheduler:
        pieces.append(f"scheduler={scheduler}")
    return ", ".join(pieces)


def _ops_diversity_label(diversity: Mapping[str, Any]) -> str:
    if not diversity:
        return "-"
    unique = diversity.get("unique_keys")
    by_key = diversity.get("by_key")
    if isinstance(by_key, Mapping) and by_key:
        parts = ", ".join(f"{key}: {value}" for key, value in sorted(by_key.items()))
        return f"{unique or len(by_key)} unique ({parts})"
    return f"{unique} unique" if unique is not None else "-"


def _failure_domain_label(category: str, domains: Mapping[str, int]) -> str:
    normalized = category.lower()
    if any(token in normalized for token in ("scheduler", "queue", "worker", "dispatch")):
        return "scheduler"
    if any(token in normalized for token in ("agent", "nat", "model", "llm", "tool")):
        return "agent workflow"
    if "artifact" in normalized or "write" in normalized:
        return "artifact I/O"
    if domains:
        return "evaluator"
    return "-"


def _launch_permission_color(permission_state: str) -> str:
    return {
        "approved": "success",
        "preview_only": "info",
        "denied": "danger",
    }.get(permission_state, "secondary")


def _launch_status_color(status: str) -> str:
    return {
        "passed": "success",
        "approved": "success",
        "running": "warning",
        "failed": "danger",
        "cancelled": "danger",
        "denied": "danger",
        "not_started": "secondary",
        "not_run": "secondary",
        "preview_only": "info",
    }.get(status, "secondary")


def _check_status_color(status: str) -> str:
    return {
        "passed": "success",
        "warning": "warning",
        "failed": "danger",
        "not_applicable": "secondary",
        "not_run": "secondary",
        "unknown": "secondary",
    }.get(status, "secondary")


def _reload_browser_state(artifact_root: str | None) -> ArtifactBrowserState:
    root = artifact_root or str(get_cached_state().root)
    state = load_browser_state(root)
    set_cached_state(state)
    return state


def _run_options(runs: tuple[ArtifactRun, ...]) -> list[dict[str, str]]:
    return [{"label": f"{run.kind}: {run.run_id}", "value": run.key} for run in runs]


def _valid_run_key(state: ArtifactBrowserState, run_key: str | None) -> str | None:
    if not state.runs:
        return None
    if run_key is not None and any(run.key == run_key for run in state.runs):
        return run_key
    return state.runs[0].key


def _valid_discovery_run_key(state: ArtifactBrowserState, run_key: str | None) -> str | None:
    discovery_runs = tuple(run for run in state.runs if run.kind == "discovery")
    if not discovery_runs:
        return None
    if run_key is not None and any(run.key == run_key for run in discovery_runs):
        return run_key
    return discovery_runs[0].key


def _selected_strings(value: list[str] | str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    return tuple(str(item).strip() for item in value if str(item).strip())


def _optional_positive_int(value: int | float | str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _resume_control_value(value: list[str] | str | None) -> bool | None:
    selected = set(_selected_strings(value))
    if "resume" in selected and "no_resume" in selected:
        return None
    if "resume" in selected:
        return True
    if "no_resume" in selected:
        return False
    return None


def _workflow_title(workflow: str) -> str:
    return {
        "smoke": "Smoke Tier",
        "ts1_step_through": "TS1 Step-Through Tier",
        "one_click_runner": "Long-Running Runner",
        "ts2_stress": "TS2 Stress",
        "promotion_review": "Promotion Review",
    }.get(workflow, workflow.replace("_", " ").title())


def _phase4_specs_by_workflow(
    run: ArtifactRun,
    *,
    selected_idea_ids: tuple[str, ...],
    selected_task_packet: str | None,
    selected_candidate_node: str | None,
    runner_gate: str | None,
    runner_single_gate: bool,
    runner_resume: bool | None,
    runner_max_candidates: int | None,
    runner_max_workers: int | None,
    human_decision: str | None,
    human_reviewer: str,
    human_rationale: str,
    human_accepted_confirmed: bool,
) -> dict[str, list[ConsoleStepLaunchSpec]]:
    specs: dict[str, list[ConsoleStepLaunchSpec]] = {}
    for blueprint in phase4_console_blueprints():
        spec = _build_console_step_spec(
            run,
            blueprint.step_id,
            selected_idea_ids=selected_idea_ids,
            selected_task_packet=selected_task_packet,
            selected_candidate_node=selected_candidate_node,
            runner_gate=runner_gate,
            runner_single_gate=runner_single_gate,
            runner_resume=runner_resume,
            runner_max_candidates=runner_max_candidates,
            runner_max_workers=runner_max_workers,
            human_decision=human_decision,
            human_reviewer=human_reviewer,
            human_rationale=human_rationale,
            human_accepted_confirmed=human_accepted_confirmed,
        )
        if spec is not None:
            specs.setdefault(blueprint.workflow, []).append(spec)
    return {key: value for key, value in specs.items() if value}


def _build_console_step_spec(
    run: ArtifactRun,
    step_id: str,
    *,
    selected_idea_ids: tuple[str, ...],
    selected_task_packet: str | None,
    selected_candidate_node: str | None,
    runner_gate: str | None,
    runner_single_gate: bool,
    runner_resume: bool | None,
    runner_max_candidates: int | None,
    runner_max_workers: int | None,
    human_decision: str | None,
    human_reviewer: str,
    human_rationale: str,
    human_accepted_confirmed: bool,
) -> ConsoleStepLaunchSpec | None:
    try:
        blueprint = next(step for step in phase4_console_blueprints() if step.step_id == step_id)
    except StopIteration:
        return None
    context = StepContext(
        run_dir=run.path,
        artifact_root=run.path.parent,
        discovery_config_path=_console_discovery_config_path(run),
        task_packet_path=Path(selected_task_packet) if selected_task_packet else None,
        candidate_node_id=selected_candidate_node,
    )
    decision = human_decision if human_decision in {"accepted", "rejected"} else None
    return build_phase4_step_launch_spec(
        blueprint,
        context,
        selected_idea_ids=selected_idea_ids,
        task_packet=selected_task_packet,
        candidate_node_id=selected_candidate_node,
        runner_gate=runner_gate,
        runner_single_gate=runner_single_gate,
        runner_resume=runner_resume,
        runner_max_candidates=runner_max_candidates,
        runner_max_workers=runner_max_workers,
        human_decision=decision,
        human_reviewer=human_reviewer,
        human_rationale=human_rationale,
        human_accepted_confirmed=human_accepted_confirmed,
    )


def _console_discovery_config_path(run: ArtifactRun) -> Path | None:
    for artifact in run.artifacts:
        if not artifact.exists or artifact.name not in {
            "run_summary.json",
            "manifest.json",
            "resolved_config.json",
        }:
            continue
        payload = artifact.content if isinstance(artifact.content, Mapping) else {}
        for key in ("discovery_config", "discovery_config_path", "config_path", "config"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return _run_relative_path(run.path, value)
        nested = payload.get("paths")
        if isinstance(nested, Mapping):
            value = nested.get("discovery_config") or nested.get("config_path")
            if isinstance(value, str) and value.strip():
                return _run_relative_path(run.path, value)
    return None


def _run_relative_path(run_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    candidate = run_dir / path
    return candidate if candidate.exists() else path


def _idea_picker_options(run_dir: Path) -> list[dict[str, str]]:
    index_path = run_dir / "ideas" / "index.jsonl"
    if not index_path.exists():
        return []
    options: list[dict[str, str]] = []
    try:
        lines = index_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines[:200]:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, Mapping):
            continue
        idea_id = row.get("idea_id")
        if not isinstance(idea_id, str) or not idea_id:
            continue
        visibility = row.get("visibility") or row.get("catalog_visibility") or "active"
        status = row.get("status") or row.get("lifecycle_status") or "proposed"
        label = f"{idea_id} ({status}, {visibility})"
        options.append({"label": label, "value": idea_id})
    return options


def _task_packet_picker_options(run_dir: Path) -> list[dict[str, str]]:
    packet_dir = run_dir / "task_packets"
    if not packet_dir.exists():
        return []
    options: list[dict[str, str]] = []
    for path in sorted(packet_dir.glob("*.json"))[:200]:
        label = path.name
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        if isinstance(payload, Mapping) and isinstance(payload.get("task_packet_id"), str):
            label = f"{payload['task_packet_id']} ({path.name})"
        options.append({"label": label, "value": path.relative_to(run_dir).as_posix()})
    return options


def _candidate_node_picker_options(run_dir: Path) -> list[dict[str, str]]:
    path = run_dir / "candidate_store.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    nodes = raw.get("nodes") if isinstance(raw, Mapping) else raw
    if not isinstance(nodes, list):
        return []
    options: list[dict[str, str]] = []
    for node in nodes[:300]:
        if not isinstance(node, Mapping):
            continue
        node_id = node.get("node_id")
        if not isinstance(node_id, str) or not node_id.strip():
            continue
        status = node.get("status") or "unknown"
        metric = node.get("primary_metric")
        metric_label = f", metric={metric}" if metric is not None else ""
        options.append({"label": f"{node_id} ({status}{metric_label})", "value": node_id})
    return options


def _gate_picker_options(run_dir: Path) -> list[dict[str, str]]:
    names: set[str] = set()
    for artifact_name in ("discovery_gate_catalog.json", "resolved_config.json"):
        path = run_dir / artifact_name
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        gates = raw.get("gates") if isinstance(raw, Mapping) else None
        if isinstance(gates, list):
            for gate in gates:
                if isinstance(gate, Mapping) and isinstance(gate.get("name"), str):
                    names.add(str(gate["name"]))
    names.update({"baseline_smoke", "ts1_search_ranking", "ts2_scaled_stress"})
    return [{"label": name, "value": name} for name in sorted(names)]


def _matching_step_state(
    runner: StepRunner,
    preview: Any,
) -> StepRunState | None:
    if getattr(preview, "launch_kind", "batch") == "service":
        endpoint = preview.service_endpoint or {}
        url = endpoint.get("url") if isinstance(endpoint, Mapping) else None
        matches = [
            state
            for state in runner.list_states()
            if state.command_kind == preview.command_kind
            and state.launch_kind == "service"
            and isinstance(state.service_endpoint, Mapping)
            and state.service_endpoint.get("url") == url
        ]
        if not matches:
            return None
        return max(matches, key=lambda state: state.updated_at or state.created_at)
    if not preview.output_root:
        return None
    output_root = Path(preview.output_root).resolve(strict=False)
    matches = [
        state
        for state in runner.list_states()
        if state.command_kind == preview.command_kind
        and Path(state.intended_output_root).resolve(strict=False) == output_root
    ]
    if not matches:
        return None
    return max(matches, key=lambda state: state.updated_at or state.created_at)


def _poll_active_handles(state: ArtifactBrowserState) -> None:
    for launch_id, handle in list(_active_step_handles.items()):
        try:
            refreshed = handle.poll()
        except (OSError, ValueError, json.JSONDecodeError):
            _active_step_handles.pop(launch_id, None)
            continue
        if refreshed.is_terminal:
            _active_step_handles.pop(launch_id, None)
    for discovery_run in (run for run in state.runs if run.kind == "discovery"):
        runner = StepRunner(discovery_run.path.parent)
        for run_state in runner.list_states():
            if run_state.is_terminal or run_state.launch_id in _active_step_handles:
                continue
            try:
                runner.reattach(run_state.launch_id).poll()
            except (OSError, ValueError, json.JSONDecodeError):
                continue


def _launch_block_reason(
    spec: ConsoleStepLaunchSpec,
    approval_state: str,
    active_state: StepRunState | None,
) -> str | None:
    if active_state is not None and active_state.reservation_status == "running":
        return "This step already has a running launch."
    if spec.preview.launch_kind == "resolver_only":
        return "Resolver-only cards display artifact-grounded selection and are not launched."
    if spec.preview.dry_run_status != "passed":
        return "Preview validation must pass before launch."
    if any(issue.severity == "error" for issue in spec.preview.issues):
        return "Dry-run issues must be resolved before launch."
    if not spec.readiness.launch_ready:
        return _first_readiness_blocker(spec.readiness.findings)
    if approval_state != "approved":
        return "Explicit approval is required before launch."
    return None


def _first_readiness_blocker(findings: tuple[Any, ...]) -> str:
    for finding in findings:
        if finding.severity == "error":
            return finding.message
    return "Prerequisite artifacts and local preflight checks must pass before launch."


def _selection_events_for_step(spec: ConsoleStepLaunchSpec) -> tuple[Any, ...]:
    if spec.blueprint.step_id != "ts1-plan-candidates":
        return tuple(spec.selection_events)
    event = spec.context.idea_selection_event
    if event is None or spec.context.run_dir is None:
        return tuple(spec.selection_events)
    index_path = spec.context.run_dir / "ideas" / "index.jsonl"
    if not index_path.exists():
        return tuple(spec.selection_events)
    return (
        build_selection_event(
            event_kind="ui_idea_selection",
            selected_ids=event.selected_idea_ids,
            source_artifact_paths=[index_path],
        ),
    )


def _approval_key(run_key: str, step_id: str) -> str:
    return f"{run_key}|{step_id}"


def _finding_summary(findings: tuple[Any, ...]) -> Any:
    if not findings:
        return "-"
    return html.Ul(
        [html.Li(finding.message) for finding in findings[:4]],
        className="small mb-0 ps-3",
    )


def _finding_dict_summary(findings: Any) -> Any:
    if not isinstance(findings, list) or not findings:
        return "-"
    return html.Ul(
        [
            html.Li(str(finding.get("message") or finding.get("code") or "finding"))
            for finding in findings[:4]
            if isinstance(finding, Mapping)
        ],
        className="small mb-0 ps-3",
    )


def _artifact_evidence_links(evidence: tuple[Any, ...]) -> Any:
    if not evidence:
        return "-"
    return html.Ul(
        [
            html.Li(
                html.A(
                    Path(item.path).name or item.kind,
                    href=f"#{_artifact_dom_id(item.path)}",
                )
            )
            for item in evidence[:4]
        ],
        className="small mb-0 ps-3",
    )


def _artifact_dom_id(path: str) -> str:
    return f"artifact-preview-{sha256(path.encode('utf-8')).hexdigest()[:16]}"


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
                    html.Thead(html.Tr([html.Th("Check"), html.Th("State"), html.Th("Evidence")])),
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
        html.Tr([html.Td(name), html.Td(str(value))]) for name, value in package.kpi_decomposition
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
                html.Td(
                    _format_seconds(_coerce_float(package.runtime_memory.get("total_runtime_sec")))
                ),
            ]
        ),
        html.Tr(
            [
                html.Th("Max Peak Memory"),
                html.Td(
                    _format_bytes(_coerce_int(package.runtime_memory.get("max_peak_memory_bytes")))
                ),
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
        html.Li(html.Code(value, className="text-light") if code else value) for value in values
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
    return html.Details(
        children,
        id=_artifact_dom_id(artifact.path),
        open=False,
        className="border rounded p-2",
    )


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


def _format_rate(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100.0:.1f}%"


def _format_number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4g}"


def _format_latency_ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f} ms"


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
