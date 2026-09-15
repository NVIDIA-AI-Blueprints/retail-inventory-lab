"""CPU integration coverage for the assistant immutable-claim worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
WORKER_PATH = REPOSITORY_ROOT / "agent/src/skills/experiment-workflow/scripts/run_treatment.py"


def test_claimed_dynamic_run_writes_minimal_receipt(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    (repository / ".git").mkdir()
    agent_root = tmp_path / "agent-root"
    agent_root.mkdir()
    agent_config = agent_root / "config.yaml"
    agent_config.write_text(
        """
model:
  url: http://localhost:11434/v1
  name: test-model
agent: {}
subagents:
  researcher:
    type: aiq
    url: http://localhost:8000
  developer:
    type: acp
    command: npx
""".lstrip(),
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["AGENT_ROOT"] = str(agent_root)
    environment["AGENT_CONFIG"] = str(agent_config)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    setup = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
from pathlib import Path
from inventory_lab.config import load_scenario
from inventory_lab_assistant.config import REPO_ROOT
from inventory_lab_assistant.experiments import ExperimentService

assert REPO_ROOT == Path.cwd().resolve()
service = ExperimentService.from_config()
experiment = service.create(name="CPU receipt smoke", slug="receipt-smoke")
assert experiment.src_dir_path == REPO_ROOT / "src/receipt-smoke"
assert experiment.plan_md_path == REPO_ROOT / "plans/receipt-smoke.md"
experiment.plan_md_path.write_text("# Approved plan\\n", encoding="utf-8")
service.write_run_spec(experiment.id, {
    "schema_version": 1,
    "mode": "evaluate",
    "metadata": {"experiment_id": experiment.id},
    "base_seed": 7,
    "horizon": 1,
    "scenario": {"id": "baseline"},
    "scenario_digest": load_scenario("baseline").digest,
    "policy": {"kind": "dynamic_ss_policy"},
    "runtime": {"device": "cpu", "num_envs": 1},
    "tracking": {
        "backends": [
            {
                "kind": "tensorboard",
                "log_dir": "runs/r1/output/tracking",
            }
        ]
    },
    "treatment": {"kind": "none"},
    "artifacts": {"run_output_dir": "runs/r1/output"},
    "evaluation_protocol": {
        "num_episodes": 1,
        "episode_seeds": [101],
        "measurement_steps": 1,
        "metrics": ["total_cost"],
    },
})
service.claim_run(experiment.id, "r1")
print(json.dumps({"experiment_id": experiment.id, "workspace": str(experiment.workspace_path)}))
""",
        ],
        cwd=repository,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert setup.returncode == 0, setup.stderr
    identity = json.loads(setup.stdout)
    workspace = Path(identity["workspace"])
    assert workspace.resolve().is_relative_to(agent_root.resolve())
    assert (repository / "src/receipt-smoke").is_dir()
    assert (repository / "plans/receipt-smoke.md").is_file()
    cwd_entries_before = sorted(path.relative_to(repository) for path in repository.rglob("*"))
    completed = subprocess.run(
        [
            sys.executable,
            str(WORKER_PATH),
            "--experiment-id",
            identity["experiment_id"],
            "--run-id",
            "r1",
        ],
        cwd=repository,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "completed"
    receipt = json.loads((workspace / "runs/r1/receipt.json").read_text(encoding="utf-8"))
    assert set(receipt) == {
        "approved_plan_digest",
        "artifacts",
        "experiment_id",
        "inventory_lab_version",
        "run_id",
        "run_spec_digest",
        "scenario_digest",
        "schema_version",
    }
    assert receipt["run_id"] == "r1"
    assert receipt["inventory_lab_version"] == "0.2.0"
    assert receipt["artifacts"]
    artifact_paths = [artifact["path"] for artifact in receipt["artifacts"]]
    assert all((workspace / path).resolve().is_relative_to(workspace.resolve()) for path in artifact_paths)
    assert any(
        path.startswith("runs/r1/output/tracking/") and "/events.out.tfevents" in path
        for path in artifact_paths
    )
    assert sorted(path.relative_to(repository) for path in repository.rglob("*")) == cwd_entries_before
