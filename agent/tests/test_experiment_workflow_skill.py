"""Contract checks for the bundled generic experiment workflow skill."""

from __future__ import annotations

from pathlib import Path

import yaml

SKILL_DIR = (
    Path(__file__).resolve().parents[1] / "src/skills/experiment-workflow"
)
SKILL_PATH = SKILL_DIR / "SKILL.md"
UI_METADATA_PATH = SKILL_DIR / "agents/openai.yaml"
WORKER_CONTRACT_PATH = SKILL_DIR / "references/worker-contract.md"


def _frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---\n")
    _, raw, _ = text.split("---\n", maxsplit=2)
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return parsed


def test_experiment_workflow_skill_contract_is_generic_and_poc_scoped() -> None:
    skill = SKILL_PATH.read_text(encoding="utf-8")
    metadata = _frontmatter(skill)
    ui_metadata = yaml.safe_load(UI_METADATA_PATH.read_text(encoding="utf-8"))
    worker_contract = WORKER_CONTRACT_PATH.read_text(encoding="utf-8")
    combined = "\n".join((skill, worker_contract, str(ui_metadata))).lower()

    assert metadata["name"] == "experiment-workflow"
    for term in (
        "matched policy",
        "lead-time-information",
        "execute",
        "monitor",
        "analyze",
        "report",
    ):
        assert term in metadata["description"]
    assert ui_metadata["interface"] == {
        "display_name": "Experiment Workflow",
        "short_description": "Run matched policy and lead-time POC treatments",
        "default_prompt": (
            "Use $experiment-workflow to design, validate, execute, monitor, "
            "analyze, and report matched runtime policy or lead-time-information "
            "treatments through the trusted-local POC worker."
        ),
    }

    assert "references/worker-contract.md" in skill
    for heading in (
        "## Design the Experiment",
        "## Validate Before Execution",
        "## Execute and Monitor",
        "## Verify and Analyze",
        "## Report and Preserve",
        "## POC Boundary",
    ):
        assert heading in skill
    for argument in (
        "--experiment",
        "--base-dir",
        "--driver",
        "--treatment-id",
        "--parameters-json",
        "--output-dir",
        "--validate-only",
    ):
        assert argument in skill
        assert argument in worker_contract

    assert "one treatment per worker process" in combined
    assert "trusted local" in combined
    assert "lead_time_forecaster_active" in combined
    assert "named demand and actual-lead-time stream provenance" in combined
    assert "master and rollout seeds" in combined
    assert "do not claim named-stream evidence" in combined
    assert "arbitrary configuration-backed factor" in combined
    for unsupported in (
        "authentication",
        "automatic retry",
        "remote artifact",
        "sandbox",
        "scheduler",
    ):
        assert unsupported in combined
    assert "forecast-bias" not in combined
    assert "static bias" not in combined
