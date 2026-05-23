"""NAT tool schema tests for deterministic analysis ownership."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from inventory_lab.discovery.models import AnalysisReport
from inventory_lab.discovery.nat_tools import NatAnalysisReportInput, NatArtifactRef


def test_nat_analysis_report_schema_exposes_prose_only_fields() -> None:
    schema = NatAnalysisReportInput.model_json_schema()
    proposal = schema["$defs"]["NatAnalysisReportProposal"]["properties"]
    required = set(schema["$defs"]["NatAnalysisReportProposal"].get("required", []))

    assert {"candidate_id", "prose_summary", "mechanism_interpretation"}.issubset(required)
    assert "risk_wording" in proposal
    for deterministic_field in (
        "baseline_comparison",
        "kpi_movement",
        "candidate_status",
        "credible_scientific_improvement",
        "input_score_hashes",
        "input_review_hash",
        "candidate_record_hash",
    ):
        assert deterministic_field not in proposal


def test_nat_analysis_report_input_rejects_deterministic_authority_fields(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError):
        NatAnalysisReportInput(
            run_dir=str(tmp_path),
            input_artifacts=_analysis_evidence_refs(),
            output_artifact_ids=["analysis/latest", "nat_trace"],
            analysis_report={
                "candidate_id": "candidate_001",
                "prose_summary": "This candidate appears promising in prose only.",
                "mechanism_interpretation": "Mechanism interpretation only.",
                "candidate_status": "promotion_candidate",
                "baseline_comparison": {"better_than_baseline": True},
                "kpi_movement": {"metrics": {"edit_accuracy": 0.99}},
                "credible_scientific_improvement": True,
                "input_score_hashes": {"score.json": "hash"},
                "candidate_record_hash": "hash",
            },
        )


@pytest.mark.parametrize(
    "wrong_domain_key",
    ["edit_accuracy", "parameter_efficiency", "compute_overhead"],
)
def test_analysis_report_rejects_wrong_domain_kpi_fields(wrong_domain_key: str) -> None:
    payload = _analysis_report_payload()
    payload["kpi_movement"]["metrics"][wrong_domain_key] = 0.9

    with pytest.raises(ValidationError, match="wrong-domain KPI"):
        AnalysisReport.model_validate(payload)


def test_analysis_report_rejects_wrong_domain_primary_metric() -> None:
    payload = _analysis_report_payload()
    payload["kpi_movement"]["primary_metric"] = "edit_accuracy"

    with pytest.raises(ValidationError, match="wrong-domain primary_metric"):
        AnalysisReport.model_validate(payload)


def _analysis_evidence_refs() -> list[NatArtifactRef]:
    return [
        NatArtifactRef(
            artifact_id="analysis_evidence/analysis_evidence_pack.json",
            artifact_kind="analysis_evidence_pack",
            path="analysis_evidence/analysis_evidence_pack.json",
            hash="evidence_hash",
        )
    ]


def _analysis_report_payload() -> dict[str, Any]:
    return {
        "analysis_report_id": "analysis_candidate_001",
        "created_at": "2026-05-07T00:00:00+00:00",
        "candidate_id": "candidate_001",
        "hypothesis": "inventory policy hypothesis",
        "implementation_summary": "candidate-local policy implementation",
        "mdp_effects_declaration": {"simulator_semantics_changed": False},
        "baseline_comparison": {
            "status": "present",
            "better_than_baseline": False,
            "comparisons": [],
        },
        "kpi_movement": {
            "status": "passed",
            "primary_metric": "mean_total_cost",
            "primary_metric_value": 100.0,
            "metrics": {
                "mean_total_cost": 100.0,
                "fill_rate": 0.95,
                "service_level": 0.9,
            },
        },
        "statistical_reproducibility_notes": "search split only",
        "guardrail_status": "passed",
        "runtime_memory": {"runtime_sec": 1.0, "peak_memory_bytes": 0},
        "failure_modes": [],
        "scientific_diagnosis": {"category": "valid_but_worse"},
        "mechanism_plausibility": "blocked_or_not_yet_supported",
        "candidate_status": "valid_but_worse",
        "credible_scientific_improvement": False,
        "artifact_citations": ["evaluations/candidate_001/score.json"],
        "analysis_hash": "analysis_hash",
        "input_score_hashes": {"evaluations/candidate_001/score.json": "score_hash"},
        "input_review_hash": "review_hash",
        "candidate_record_hash": "record_hash",
    }
