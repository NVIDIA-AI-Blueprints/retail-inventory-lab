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
    combined = " ".join(
        "\n".join((skill, worker_contract, str(ui_metadata))).lower().split()
    )

    assert metadata["name"] == "experiment-workflow"
    for term in (
        "matched dynamic policy-input",
        "execute",
        "monitor",
        "analyze",
        "report",
    ):
        assert term in metadata["description"]
    assert ui_metadata["interface"] == {
        "display_name": "Experiment Workflow",
        "short_description": "Run matched dynamic policy-input POC treatments",
        "default_prompt": (
            "Use $experiment-workflow to design, validate, execute, monitor, "
            "analyze, and report matched dynamic policy-input treatments through "
            "the trusted-local POC worker."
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
    assert "worker contract version 2" in combined
    for driver_field in (
        "policy_input_provider",
        "action_metric_mask",
        "metadata",
    ):
        assert driver_field in combined
    assert "the experiment config owns policy selection. the worker builds that policy." in combined
    assert "do not return a policy" in combined
    assert "named `demand` and `actual_lead_time`" in combined
    assert "both named streams unconditionally" in combined
    assert "master_seed" in combined
    assert "rollout_seed" in combined
    for unsupported in (
        "authentication",
        "automatic retry",
        "remote artifact",
        "provider registry",
        "provider serialization",
        "sandbox",
        "schedule schema",
        "scheduler",
    ):
        assert unsupported in combined
    assert "lead_time_forecaster_active" not in combined
    assert "lead-time-information" not in combined
    assert "forecast-bias" not in combined
    assert "static bias" not in combined
