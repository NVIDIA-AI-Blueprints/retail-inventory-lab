"""Contract checks for the bundled immutable-claim workflow skill."""

from __future__ import annotations

from pathlib import Path

import yaml

SKILL_DIR = Path(__file__).resolve().parents[1] / "src/skills/experiment-workflow"
SKILL_PATH = SKILL_DIR / "SKILL.md"
WORKER_CONTRACT_PATH = SKILL_DIR / "references/worker-contract.md"


def _frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---\n")
    _, raw, _ = text.split("---\n", maxsplit=2)
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return parsed


def test_experiment_workflow_skill_uses_immutable_claims() -> None:
    skill = SKILL_PATH.read_text(encoding="utf-8")
    contract = WORKER_CONTRACT_PATH.read_text(encoding="utf-8")
    metadata = _frontmatter(skill)
    combined = " ".join(f"{skill}\n{contract}".lower().split())

    assert metadata["name"] == "experiment-workflow"
    for term in ("claim", "execute", "analyze", "report", "immutable runspecs"):
        assert term in metadata["description"].lower()
    for heading in ("## Design", "## Claim", "## Execute", "## Analyze And Finalize", "## Boundary"):
        assert heading in skill
    for argument in ("--experiment-id", "--run-id"):
        assert argument in skill
        assert argument in contract
    for forbidden in (
        "--base-dir",
        "--driver",
        "--treatment-id",
        "--parameters-json",
        "--output-dir",
        "--validate-only",
    ):
        assert forbidden not in combined
    for required in ("trusted local", "receipt", "immutable", "before simulator allocation"):
        assert required in combined
    for unsupported in ("authentication", "sandbox", "plugins", "schedulers", "retries"):
        assert unsupported in combined



def test_experiment_workflow_promotes_configured_metrics() -> None:
    skill = SKILL_PATH.read_text(encoding="utf-8")
    assert "flat `metrics` mapping" in skill
    assert "all configured promoted metrics" in skill
    assert "all five promoted KPIs" not in skill
    assert "empty catalog still requires" in skill
