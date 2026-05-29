"""Artifact-grounded agent copilot tests."""

from __future__ import annotations

import json
from pathlib import Path

from inventory_lab.researcher_ui.agent_copilot import (
    AgentCopilotSettings,
    agent_settings_from_env,
    build_agent_action_card,
    build_agent_telemetry_record,
    build_agent_trace_record,
    build_copilot_context,
    build_mock_agent_action_cards,
    build_requested_agent_action_card,
    write_agent_action_card,
    write_agent_telemetry_record,
)
from inventory_lab.researcher_ui.app import create_app, run_agent_copilot
from inventory_lab.researcher_ui.artifact_browser import load_discovery_run


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _score_payload(
    *,
    candidate_id: str,
    status: str,
    seed_split: str,
    failure_category: str | None = None,
    failure_reason: str | None = None,
) -> dict:
    return {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "status": status,
        "primary_metric": "mean_total_cost",
        "metrics": {
            "mean_total_cost": 20.0,
            "std_total_cost": 1.0,
            "fill_rate": 0.7,
            "service_level": 0.6,
            "var_95": 24.0,
            "cvar_95": 25.0,
        },
        "baseline_comparisons": [
            {
                "baseline_id": "ss_policy_ts1",
                "delta_mean_total_cost": 5.0,
                "percent_delta_mean_total_cost": 33.3,
                "common_random_numbers": True,
            }
        ],
        "seed_split": seed_split,
        "scenario": "test_structure_1",
        "failure_category": failure_category,
        "failure_reason": failure_reason,
        "runtime_sec": 1.0,
        "peak_memory_bytes": 1024,
        "gates": [
            {
                "name": "ts1_search_ranking",
                "runtime_sec": 1.0,
                "peak_memory_bytes": 1024,
                "status": status,
                "details": {"seed_ids": [999991], "hidden_stress_paths": ["hidden.yaml"]},
            }
        ],
        "hardware": {"device": "cpu"},
        "artifacts": {"trace": "artifacts/discovery/run/hidden_promotion/999991.pt"},
    }


def _record_payload(candidate_id: str, *, mdp_changes: bool = False) -> dict:
    changes = ["transition function"] if mdp_changes else []
    return {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "family": "direct_policy",
        "representation": "gnn_policy",
        "hypothesis": "synthetic copilot candidate",
        "lineage": {"parent_ids": [], "mutation_kind": "seed"},
        "hashes": {
            "candidate_code": "code_hash",
            "candidate_config": "config_hash",
            "resolved_config": "resolved_hash",
        },
        "mdp_declaration": {
            "transition_function": {"reads": "simulator outputs only", "changes": changes}
        },
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy"],
        "budgets": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
        "prompt_summary": "Promotion seeds withheld.",
        "artifact_paths": {},
    }


def _write_discovery_run(tmp_path: Path, *, mdp_changes: bool = False) -> Path:
    run_dir = tmp_path / "discovery" / "run-001"
    _write_json(
        run_dir / "candidate_store.json",
        [
            {
                "schema_version": 1,
                "node_id": "node_promotion",
                "sequence": 0,
                "generation": 0,
                "candidate_ref": "builtin:base_stock",
                "source_kind": "builtin",
                "family": "direct_policy",
                "representation": "gnn_policy",
                "mutation_kind": "seed",
                "parent_ids": [],
                "diversity_key": "gnn_policy",
                "hypothesis": "promotion candidate",
                "status": "failed",
                "failure_category": "timeout",
                "failure_reason": "candidate referenced hidden seed 999991",
                "evaluator_candidate_id": "candidate_promotion",
                "score_path": str(run_dir / "evaluations/node_promotion/score.json"),
                "candidate_record_path": str(
                    run_dir / "evaluations/node_promotion/candidate_record.json"
                ),
            }
        ],
    )
    _write_json(
        run_dir / "run_summary.json",
        {
            "schema_version": 1,
            "run_dir": str(run_dir),
            "evaluated_count": 1,
            "passed_count": 0,
            "failed_count": 1,
        },
    )
    score_dir = run_dir / "evaluations" / "node_promotion"
    _write_json(
        score_dir / "score.json",
        _score_payload(
            candidate_id="candidate_promotion",
            status="failed",
            seed_split="promotion",
            failure_category="timeout",
            failure_reason="candidate referenced hidden seed 999991",
        ),
    )
    _write_json(
        score_dir / "candidate_record.json",
        _record_payload("candidate_promotion", mdp_changes=mdp_changes),
    )
    return run_dir


def test_copilot_context_redacts_promotion_seed_details(tmp_path: Path) -> None:
    run = load_discovery_run(_write_discovery_run(tmp_path))
    settings = AgentCopilotSettings(
        enabled=True,
        model_profile="mock/triage",
        endpoint_class="mock",
        permissions="propose_only",
        disabled_reason=None,
    )

    context = build_copilot_context(
        run,
        candidate_id="candidate_promotion",
        settings=settings,
    )

    rendered = json.dumps(
        [artifact.content_preview for artifact in context.artifacts],
        sort_keys=True,
    )
    assert context.enabled
    assert context.scope.candidate_id == "candidate_promotion"
    assert context.seed_redaction == {
        "promotion_seed_ids_visible": False,
        "hidden_stress_paths_visible": False,
    }
    assert "999991" not in rendered
    assert "hidden_promotion" not in rendered
    assert any(artifact.redacted for artifact in context.artifacts)


def test_disabled_agent_context_produces_no_mock_cards(tmp_path: Path) -> None:
    run = load_discovery_run(_write_discovery_run(tmp_path))

    context = build_copilot_context(run, settings=AgentCopilotSettings(enabled=False))
    cards = build_mock_agent_action_cards(run, context)

    assert not context.enabled
    assert not cards
    assert any("disabled" in issue.message for issue in context.issues)


def test_mock_repair_card_cites_artifacts_and_labels_mdp_proposals(tmp_path: Path) -> None:
    run = load_discovery_run(_write_discovery_run(tmp_path, mdp_changes=True))
    context = build_copilot_context(
        run,
        candidate_id="candidate_promotion",
        settings=AgentCopilotSettings(
            enabled=True,
            model_profile="mock/repair",
            endpoint_class="mock",
            permissions="propose_only",
            disabled_reason=None,
        ),
    )

    cards = build_mock_agent_action_cards(
        run,
        context,
        now="2026-05-06T00:00:00+00:00",
    )
    repair = next(card for card in cards if card.agent_role == "repair_proposal")

    assert repair.artifact_citations
    assert repair.proposed_config_diff is not None
    assert repair.mdp_impact == "modeling_proposal"
    assert not [issue for issue in repair.issues if issue.severity == "error"]
    assert "999991" not in json.dumps(repair.to_record(), sort_keys=True)


def test_action_recommendations_require_citations_and_preview(tmp_path: Path) -> None:
    run = load_discovery_run(_write_discovery_run(tmp_path))
    context = build_copilot_context(
        run,
        settings=AgentCopilotSettings(
            enabled=True,
            model_profile="mock/repair",
            endpoint_class="mock",
            permissions="propose_only",
            disabled_reason=None,
        ),
    )

    card = build_agent_action_card(
        role="repair_proposal",
        context=context,
        requested_action="propose_candidate_repair",
        response_summary="repair candidate",
        artifact_citations=(),
        created_at="2026-05-06T00:00:00+00:00",
    )

    messages = [issue.message for issue in card.issues]
    assert any("cite" in message for message in messages)
    assert any("command preview or config diff" in message for message in messages)


def test_agent_action_card_writes_auditable_artifact(tmp_path: Path) -> None:
    run = load_discovery_run(_write_discovery_run(tmp_path))
    context = build_copilot_context(
        run,
        candidate_id="candidate_promotion",
        settings=AgentCopilotSettings(
            enabled=True,
            model_profile="mock/triage",
            endpoint_class="mock",
            permissions="propose_only",
            disabled_reason=None,
        ),
    )
    card = build_mock_agent_action_cards(
        run,
        context,
        now="2026-05-06T00:00:00+00:00",
    )[0]

    path = write_agent_action_card(card, audit_root=tmp_path / "agent_actions")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["action_id"] == card.action_id
    assert payload["input_artifact_ids"] == list(context.scope.artifact_ids)
    assert payload["seed_redaction"]["promotion_seed_ids_visible"] is False


def test_agent_telemetry_record_writes_ops_safe_metadata(tmp_path: Path) -> None:
    run = load_discovery_run(_write_discovery_run(tmp_path))
    context = build_copilot_context(
        run,
        candidate_id="candidate_promotion",
        settings=AgentCopilotSettings(
            enabled=True,
            model_profile="nvidia/nemotron-test",
            endpoint_class="nvidia_inference_api",
            permissions="propose_only",
            disabled_reason=None,
        ),
    )

    record = build_agent_telemetry_record(
        context=context,
        action_id="agent_action_test",
        telemetry_id="agent_telemetry_test",
        status="passed",
        latency_ms=123.4,
        retry_count=2,
        input_tokens=100,
        output_tokens=25,
        tool_call_count=3,
        failures=(),
        created_at="2026-05-06T00:00:00+00:00",
    )
    path = write_agent_telemetry_record(record, audit_root=tmp_path / "agent_actions")
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert path.name == "agent_telemetry_test.json"
    assert payload["model_profile"] == "nvidia/nemotron-test"
    assert payload["endpoint_class"] == "nvidia_inference_api"
    assert payload["telemetry"]["latency_ms"] == 123.4
    assert payload["telemetry"]["retry_count"] == 2
    assert payload["telemetry"]["token_usage"]["total_tokens"] == 125
    assert payload["telemetry"]["tool_call_count"] == 3
    assert payload["seed_redaction"]["promotion_seed_ids_visible"] is False
    assert "999991" not in json.dumps(payload, sort_keys=True)


def test_agent_copilot_builds_agent_trace_without_seed_leak(tmp_path: Path) -> None:
    run = load_discovery_run(_write_discovery_run(tmp_path))
    context = build_copilot_context(
        run,
        candidate_id="candidate_promotion",
        settings=AgentCopilotSettings(
            enabled=True,
            model_profile="mock/triage",
            endpoint_class="mock",
            permissions="propose_only",
            disabled_reason=None,
        ),
    )

    trace = build_agent_trace_record(
        context=context,
        workflow_config_path="configs/discovery/deep_agents/analyze.yaml",
        agent_role="triage",
        proposed_command_or_task="summarize selected artifacts",
        output_artifact_ids=["agent_trace"],
        created_at="2026-05-06T00:00:00+00:00",
    )
    rendered = json.dumps(trace.model_dump(mode="json"), sort_keys=True)

    assert trace.agent_runtime == "deep_agents"
    assert trace.endpoint_class == "mock"
    assert trace.input_artifact_ids
    assert "999991" not in rendered


def test_requested_remote_card_uses_configured_endpoint_without_credential_leak(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = load_discovery_run(_write_discovery_run(tmp_path))
    settings = AgentCopilotSettings(
        enabled=True,
        model_profile="nvidia/nemotron",
        endpoint_class="nvidia_inference_api",
        endpoint_url="https://example.test/v1/chat/completions",
        credential_env="inf_key",
        permissions="propose_only",
        timeout_sec=3.0,
        disabled_reason=None,
    )
    context = build_copilot_context(
        run,
        candidate_id="candidate_promotion",
        settings=settings,
    )

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "Use artifact citations only."}}]}
            ).encode("utf-8")

    captured = {}

    def _fake_urlopen(request, timeout):
        captured["headers"] = dict(request.headers)
        captured["timeout"] = timeout
        captured["body"] = request.data.decode("utf-8")
        return _FakeResponse()

    monkeypatch.setenv("inf_key", "secret-value")
    monkeypatch.setattr(
        "inventory_lab.researcher_ui.agent_copilot.urllib.request.urlopen",
        _fake_urlopen,
    )

    card = build_requested_agent_action_card(
        run,
        context,
        role="triage",
        requested_action="Summarize selected evidence.",
        created_at="2026-05-06T00:00:00+00:00",
    )

    rendered = json.dumps(card.to_record(), sort_keys=True)
    assert card.response_summary == "Use artifact citations only."
    assert captured["timeout"] == 3.0
    assert captured["headers"]["Authorization"] == "Bearer secret-value"
    assert "secret-value" not in captured["body"]
    assert "secret-value" not in rendered


def test_ui_callback_generates_and_persists_agent_action_card(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_dir = _write_discovery_run(tmp_path)
    audit_root = tmp_path / "agent_audit"

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "Use artifact citations only."}}]}
            ).encode("utf-8")

    monkeypatch.setenv("inf_key", "secret-value")
    monkeypatch.setattr(
        "inventory_lab.researcher_ui.agent_copilot.urllib.request.urlopen",
        lambda *args, **kwargs: _FakeResponse(),
    )
    create_app(
        tmp_path,
        agent_settings=AgentCopilotSettings(
            enabled=True,
            model_profile="nvidia/nemotron",
            endpoint_class="nvidia_inference_api",
            endpoint_url="https://example.test/v1/chat/completions",
            credential_env="inf_key",
            permissions="propose_only",
            audit_root=str(audit_root),
            disabled_reason=None,
        ),
    )

    result = run_agent_copilot(
        1,
        f"discovery:{run_dir.as_posix()}",
        "candidate_promotion",
        "repair_proposal",
        "Propose a candidate-local repair.",
        ["candidate_store.json", "run_summary.json"],
        ["persist"],
    )

    written = list(audit_root.glob("agent_action_*.json"))
    assert result is not None
    assert len(written) == 1
    payload = json.loads(written[0].read_text(encoding="utf-8"))
    assert payload["agent_role"] == "repair_proposal"
    assert payload["proposed_config_diff"]["mutation_scope"] == ["candidate_policy"]
    assert payload["seed_redaction"]["promotion_seed_ids_visible"] is False


def test_agent_settings_from_env_keeps_credentials_out_of_profile_metadata() -> None:
    settings = agent_settings_from_env(
        {
            "INVENTORY_LAB_AGENT_COPILOT_ENABLED": "true",
            "INVENTORY_LAB_AGENT_MODEL_PROFILE": "nvidia/nemotron",
            "INVENTORY_LAB_AGENT_ENDPOINT_CLASS": "nvidia_inference_api",
            "inf_key": "secret-value",
        }
    )

    assert settings.enabled
    assert settings.model_profile == "nvidia/nemotron"
    assert settings.endpoint_class == "nvidia_inference_api"
    assert "secret" not in json.dumps(settings.__dict__, sort_keys=True)


def test_agent_settings_from_env_disables_invalid_endpoint_class() -> None:
    settings = agent_settings_from_env(
        {
            "INVENTORY_LAB_AGENT_COPILOT_ENABLED": "true",
            "INVENTORY_LAB_AGENT_MODEL_PROFILE": "mock/triage",
            "INVENTORY_LAB_AGENT_ENDPOINT_CLASS": "mock",
        }
    )

    assert not settings.enabled
    assert settings.endpoint_class == "disabled"
    assert settings.disabled_reason == "Agent endpoint class is invalid or missing."
