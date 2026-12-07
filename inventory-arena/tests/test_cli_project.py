# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Inventory Agent project commands."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tomllib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from inventory_arena import config
from inventory_arena.cli import project as project_cli
from inventory_arena.cli import project_setup
from inventory_arena.cli.runtime import main
from inventory_arena.services.experiments.models import Experiment, ExperimentStatus
from inventory_arena.services.registry import Registry


@pytest.fixture(autouse=True)
def isolated_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep project initialization independent of developer Git settings."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    (tmp_path / ".arena").mkdir()
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)


@pytest.fixture(autouse=True)
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an offline uv subprocess that materializes representative files."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "uv"
    executable.write_text(
        """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
with Path(os.environ["FAKE_UV_LOG"]).open("a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")

if os.environ.get("FAKE_UV_FAIL") == args[0]:
    print(f"simulated uv {args[0]} failure", file=sys.stderr)
    raise SystemExit(17)

root = Path.cwd()
if args[0] == "init":
    (root / "pyproject.toml").write_text(
        '[project]\\nname = "inventory-project"\\nversion = "0.1.0"\\n'
        'requires-python = ">=3.11"\\ndependencies = []\\n',
        encoding="utf-8",
    )
elif args[0] == "add":
    requirement = args[-1]
    project_file = root / "pyproject.toml"
    project_content = project_file.read_text(encoding="utf-8")
    if requirement not in project_content:
        project_content = project_content.replace(
            "dependencies = []",
            f"dependencies = [{json.dumps(requirement)}]",
        )
        project_file.write_text(project_content, encoding="utf-8")
    (root / "uv.lock").write_text("version = 1\\n", encoding="utf-8")
    environment = root / ".venv"
    environment.mkdir(exist_ok=True)
    (environment / "installed-from-remote").touch()
else:
    raise SystemExit(f"unexpected uv command: {args}")
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    log_path = tmp_path / "uv-commands.jsonl"
    monkeypatch.setenv("FAKE_UV_LOG", str(log_path))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log_path


@pytest.fixture(autouse=True)
def fake_npx(tmp_path: Path, fake_uv: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep upstream skill installation offline while recording its project scope."""
    executable = tmp_path / "bin" / "npx"
    executable.write_text(
        """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

root = Path.cwd()
Path(os.environ["FAKE_NPX_LOG"]).write_text(json.dumps({"cwd": str(root), "args": sys.argv[1:]}))
if os.environ.get("FAKE_NPX_FAIL"):
    print("simulated skills failure", file=sys.stderr)
    raise SystemExit(19)
(root / "skills-lock.json").write_text('{"version": 1}\\n')
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    log_path = tmp_path / "npx-command.json"
    monkeypatch.setenv("FAKE_NPX_LOG", str(log_path))
    return log_path


@pytest.mark.parametrize("agent_type", project_setup.AGENT_TYPES)
def test_project_init_installs_upstream_cuopt_skills(tmp_path: Path, fake_npx: Path, agent_type: str) -> None:
    """Every manager installs upstream skills into the shared project directory."""
    project = tmp_path / "cuopt-project"

    result = CliRunner().invoke(main, ["project", "init", agent_type, str(project)])

    assert result.exit_code == 0, result.output
    assert (project / ".agents" / "skills" / "inventory-agent-manager" / "SKILL.md").is_file()
    command = json.loads(fake_npx.read_text(encoding="utf-8"))
    assert command == {
        "cwd": str(project),
        "args": [
            "--yes",
            "skills@latest",
            "add",
            "NVIDIA/cuopt",
            "--skill",
            "cuopt-install",
            "cuopt-multi-objective-exploration",
            "cuopt-numerical-optimization-api",
            "cuopt-numerical-optimization-formulation",
            "cuopt-routing-api-python",
            "cuopt-server-api-python",
            "--agent",
            "universal",
            "--yes",
        ],
    }
    assert _git(project, "ls-files", "skills-lock.json") == "skills-lock.json"
    if agent_type != "claude-code":
        assert not (project / ".claude").exists()


@pytest.mark.parametrize("agent_types", [("claude-code",), ("codex", "claude-code")])
def test_project_init_shares_skills_with_claude(tmp_path: Path, agent_types: tuple[str, ...]) -> None:
    """Claude discovers shared skills after repeated initialization and relocation."""
    project = tmp_path / "shared-skills-project"
    runner = CliRunner()
    for _ in range(2):
        result = runner.invoke(main, ["project", "init", *agent_types, str(project)])
        assert result.exit_code == 0, result.output

    # Both harness paths expose the same files, including future custom skills.
    shared_skills = project / ".agents" / "skills"
    claude_skills = project / ".claude" / "skills"
    custom_skill = shared_skills / "custom" / "SKILL.md"
    custom_skill.parent.mkdir()
    custom_skill.write_text("custom workflow\n", encoding="utf-8")
    assert claude_skills.is_symlink()
    assert not claude_skills.readlink().is_absolute()
    assert (claude_skills / "custom" / "SKILL.md").samefile(custom_skill)
    assert (claude_skills / "inventory-agent-manager" / "SKILL.md").is_file()

    # Relative links remain usable when the complete project moves.
    moved_project = project.rename(tmp_path / "moved-project")
    assert (moved_project / ".claude" / "skills" / "custom" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == "custom workflow\n"


@pytest.mark.parametrize("existing_kind", ["directory", "file", "symlink", "dangling_symlink"])
def test_project_init_preserves_conflicting_claude_skills(
    tmp_path: Path,
    fake_npx: Path,
    existing_kind: str,
) -> None:
    """Conflicting Claude skill paths survive initialization with an actionable error."""
    project = tmp_path / "existing-skills-project"
    claude_skills = project / ".claude" / "skills"
    claude_skills.parent.mkdir(parents=True)
    external_skills = tmp_path / "external-skills"
    if existing_kind == "directory":
        claude_skills.mkdir()
        (claude_skills / "custom.md").write_text("custom workflow\n", encoding="utf-8")
    elif existing_kind == "file":
        claude_skills.write_text("custom workflow\n", encoding="utf-8")
    else:
        if existing_kind == "symlink":
            external_skills.mkdir()
            (external_skills / "custom.md").write_text("custom workflow\n", encoding="utf-8")
        claude_skills.symlink_to(external_skills, target_is_directory=True)

    result = CliRunner().invoke(main, ["project", "init", "claude-code", str(project)])

    assert result.exit_code != 0
    assert "existing path does not link to" in result.output
    assert ".agents/skills" in result.output
    assert not fake_npx.exists()
    if existing_kind == "file":
        assert claude_skills.read_text(encoding="utf-8") == "custom workflow\n"
    elif existing_kind == "dangling_symlink":
        assert claude_skills.is_symlink()
        assert claude_skills.readlink() == external_skills
        assert not external_skills.exists()
    else:
        assert (claude_skills / "custom.md").read_text(encoding="utf-8") == "custom workflow\n"
        if existing_kind == "symlink":
            assert claude_skills.readlink() == external_skills


def test_project_update_restores_claude_skill_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Updating an older Claude project adds the alias and retains custom shared skills."""
    project = tmp_path / "legacy-claude-project"
    runner = CliRunner()
    initialized = runner.invoke(main, ["project", "init", "claude-code", str(project)])
    assert initialized.exit_code == 0, initialized.output

    # Older projects installed shared skills without a Claude discovery path.
    claude_skills = project / ".claude" / "skills"
    claude_skills.unlink()
    custom_skill = project / ".agents" / "skills" / "custom" / "SKILL.md"
    custom_skill.parent.mkdir()
    custom_skill.write_text("custom workflow\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", project)
    for _ in range(2):
        updated = runner.invoke(main, ["project", "update"])
        assert updated.exit_code == 0, updated.output

    assert claude_skills.is_symlink()
    assert (claude_skills / "custom" / "SKILL.md").samefile(custom_skill)
    assert (claude_skills / "inventory-agent-manager" / "SKILL.md").is_file()


@pytest.mark.parametrize("agent_types", [("dcode",), ("codex", "dcode")])
def test_dcode_project_update_does_not_create_claude_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_types: tuple[str, ...],
) -> None:
    """A shared MCP filename does not turn dcode projects into Claude projects."""
    project = tmp_path / "dcode-project"
    runner = CliRunner()
    initialized = runner.invoke(main, ["project", "init", *agent_types, str(project)])
    assert initialized.exit_code == 0, initialized.output
    assert not (project / ".claude").exists()

    # Repeated updates must retain dcode's own harness identity and shared skills.
    monkeypatch.setattr(config, "REPO_ROOT", project)
    for _ in range(2):
        updated = runner.invoke(main, ["project", "update"])
        assert updated.exit_code == 0, updated.output
        assert "dcode" in updated.output
        assert "claude-code" not in updated.output
        assert not (project / ".claude").exists()
        assert (project / ".agents" / "skills" / "inventory-agent-manager" / "SKILL.md").is_file()


def test_project_init_requires_npx_before_creating_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing skills installer fails before creating project files."""
    project = tmp_path / "missing-npx"
    which = project_cli.shutil.which
    monkeypatch.setattr(project_cli.shutil, "which", lambda name: None if name == "npx" else which(name))

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 1
    assert "npx (Node.js and npm) is required" in result.output
    assert not project.exists()


def test_project_init_skills_failure_prevents_initial_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Upstream installer errors remain visible and prevent an initial commit."""
    project = tmp_path / "failed-skills"
    monkeypatch.setenv("FAKE_NPX_FAIL", "1")

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 1
    assert "cuOpt skills installation failed with exit status 19" in result.output
    assert "simulated skills failure" in capfd.readouterr().err
    assert subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=project, capture_output=True).returncode != 0


def test_project_init_creates_and_commits_project(tmp_path: Path) -> None:
    """Project initialization creates the complete skeleton and first commit."""
    subprocess.run(["git", "config", "--global", "user.name", "Inventory Agent Test"], check=True)
    subprocess.run(["git", "config", "--global", "user.email", "inventory-agent@example.com"], check=True)
    project = tmp_path / "inventory-project"

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 0, result.output
    assert {path.relative_to(project) for path in _project_paths(project)} >= {
        Path(".agents"),
        Path(".arena/.gitkeep"),
        Path(".arena/subagents/activity/.gitignore"),
        Path(".agents/skills"),
        Path(".agents/skills/inventory-policy-development/SKILL.md"),
        Path(".agents/skills/inventory-agent-manager/SKILL.md"),
        Path(".agents/skills/inventory-agent-manager/references/arena-lifecycle.md"),
        Path(".agents/skills/inventory-agent-manager/references/cli-and-projects.md"),
        Path(".agents/skills/inventory-agent-manager/references/configuration-and-scope.md"),
        Path(".agents/skills/inventory-agent-manager/references/dashboard-and-logs.md"),
        Path(".agents/skills/inventory-policy-development/references/configuration.md"),
        Path(".agents/skills/inventory-policy-development/references/experiment-report.md"),
        Path(".agents/skills/python-development/SKILL.md"),
        Path(".agents/skills/python-development/agents/openai.yaml"),
        Path(".agents/skills/run-slurm-cluster/SKILL.md"),
        Path(".agents/skills/run-slurm-cluster/references/cluster-setup.md"),
        Path(".agents/skills/run-slurm-cluster/scripts/submit_slurm_job.sh"),
        Path(".agents/skills/run-slurm-cluster/scripts/sync_to_cluster.sh"),
        Path(".agents/skills/sequential-decision-analytics/SKILL.md"),
        Path(".agents/skills/sequential-decision-analytics/scripts/compile_decision_graph.py"),
        Path(".agents/skills/sequential-decision-analytics/scripts/render_decision_graph_html.py"),
        Path(".codex/config.toml"),
        Path("configs"),
        Path("configs/.gitkeep"),
        Path("plans"),
        Path("plans/.gitkeep"),
        Path("runs"),
        Path("runs/.gitkeep"),
        Path("evaluation/run.sh"),
        Path("evaluation/evaluate_inventory_lab.py"),
        Path("evaluation/evaluation_contract.py"),
        Path("evaluation/protocol.sample.yaml"),
        Path("evaluation/secrets"),
        Path("evaluation/secrets/.gitkeep"),
        Path("evaluation/secrets/protocol.yaml"),
        Path("src"),
        Path("src/.gitkeep"),
        Path("AGENTS.md"),
        Path(".gitignore"),
        Path(".gitattributes"),
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path(".venv"),
    }
    assert not (project / ".vscode").exists()
    assert not (project / "reports").exists()
    assert not (project / "research").exists()
    assert (project / ".codex" / "config.toml").read_text(encoding="utf-8") == (
        '[mcp_servers.arena]\nurl = "http://127.0.0.1:57341/mcp"\ndefault_tools_approval_mode = "writes"\n'
    )
    assert ".venv/" in (project / ".gitignore").read_text(encoding="utf-8")
    agents_content = (project / "AGENTS.md").read_text(encoding="utf-8")
    assert agents_content.startswith("# Inventory Agent Project")
    assert "## Experiment Workflow" not in agents_content
    assert "Dispatch exactly one initial job" not in agents_content
    assert "Unless the current session is explicitly identified" in agents_content
    assert ".agents/skills/inventory-agent-manager/SKILL.md" in agents_content
    assert "## Manager Configuration Ownership" in agents_content
    assert "without creating an Arena experiment or dispatching a worker job" in " ".join(agents_content.split())
    assert "## Policy and Evidence Standards" in agents_content
    assert "## Project Layout" in agents_content
    assert "plans/<slug>.md" in agents_content
    assert "src/<slug>/" in agents_content
    assert "src/<slug>/README.md" in agents_content
    assert "retail-inventory-lab/tree/main/docs/lab" in agents_content
    assert "retail-inventory-lab/tree/main/examples" in agents_content
    assert "retail-inventory-lab/tree/main/examples/configs" in agents_content
    skills_root = project / ".agents" / "skills"
    expected_skills = {
        "inventory-agent-manager",
        "inventory-policy-development",
        "python-development",
        "run-slurm-cluster",
        "sequential-decision-analytics",
    }
    assert {path.name for path in skills_root.iterdir()} == expected_skills
    for installed_file in skills_root.rglob("*"):
        if installed_file.is_file():
            packaged_file = project_setup._PROJECT_TEMPLATE.joinpath(
                ".agents", "skills", *installed_file.relative_to(skills_root).parts
            )
            assert installed_file.read_bytes() == packaged_file.read_bytes()
    arena_lifecycle = (
        project / ".agents" / "skills" / "inventory-agent-manager" / "references" / "arena-lifecycle.md"
    ).read_text(encoding="utf-8")
    for tool in ("move_experiment", "block_experiment", "delete_experiment"):
        assert tool in arena_lifecycle
    for removed in ("dispatch_experiment", "restart_experiment", "finish_experiment", "resume_judge_item"):
        assert removed not in arena_lifecycle
    assert os.access(
        project / ".agents" / "skills" / "run-slurm-cluster" / "scripts" / "submit_slurm_job.sh",
        os.X_OK,
    )
    assert os.access(project / "evaluation" / "run.sh", os.X_OK)
    assert _git(project, "log", "-1", "--pretty=%s") == "Initialize Inventory Agent project"
    assert _git(project, "branch", "--show-current") == "main"
    assert _git(project, "status", "--porcelain") == ""
    assert _git(project, "ls-files", ".venv") == ""
    assert _git(project, "ls-files", ".arena/.gitkeep") == ".arena/.gitkeep"
    # Run activity logs stay out of Git, while the rule itself is committed.
    activity_rule = ".arena/subagents/activity/.gitignore"
    assert _git(project, "ls-files", activity_rule) == activity_rule
    activity_log = ".arena/subagents/activity/subagent-run-1.jsonl"
    assert _git(project, "check-ignore", activity_log) == activity_log
    assert _git(project, "ls-files", "evaluation/run.sh") == "evaluation/run.sh"
    assert _git(project, "ls-files", "evaluation/secrets/.gitkeep") == "evaluation/secrets/.gitkeep"
    assert _git(project, "ls-files", "evaluation/secrets/protocol.yaml") == "evaluation/secrets/protocol.yaml"
    assert _git(project, "ls-files", "evaluation/protocol.sample.yaml") == "evaluation/protocol.sample.yaml"
    assert _git(project, "ls-files", ".gitattributes") == ".gitattributes"
    assert not (project / "configs" / "evaluation.yaml").exists()
    assert not (project / ".arena" / "project.json").exists()
    project_data = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assert project_data["project"]["dependencies"] == [project_cli._INVENTORY_LAB_REQUIREMENT]
    assert "build-system" not in project_data
    assert "tool" not in project_data
    assert "\n\nNext steps:\n\n" in result.output
    assert f"Configured Inventory Agent project in {project}" in result.output
    assert f"cd {project}" in result.output
    assert "inventory-arena start" in result.output
    assert "codex  # Launch the selected manager" in result.output
    assert "uv run python" not in result.output


@pytest.mark.parametrize("source", ["project_template", "examples"])
def test_project_git_defaults_track_only_final_policy_bundles(tmp_path: Path, source: str) -> None:
    """Policy bundles survive inherited artifact exclusions and use LFS for weights."""
    repository = tmp_path / "repository"
    project = repository / "project"
    project.mkdir(parents=True)
    subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
    (repository / ".gitignore").write_text("runs/\n*.pt\n*.ckpt\n*.log\n", encoding="utf-8")
    if source == "project_template":
        source_root = project_setup._PROJECT_TEMPLATE
    else:
        source_root = Path(__file__).resolve().parents[2] / "examples"
    for name in (".gitignore", ".gitattributes"):
        (project / name).write_bytes(source_root.joinpath(name).read_bytes())

    tracked_paths = [
        "runs/.gitkeep",
        "runs/policy/policy-bundle/policy.py",
        "runs/policy/policy-bundle/model.pt",
        "runs/policy/policy-bundle/assets/embedding.pt",
        "runs/policy/policy-bundle/checkpoints/model.ckpt",
        "runs/policy/policy-bundle/eval/attempt/evaluation.json",
        "runs/policy/policy-bundle/load.log",
    ]
    ignored_paths = [
        "runs/training.log",
        "runs/policy/progress.json",
        "runs/policy/train-42/model.pt",
        "runs/policy/other/policy-bundle/policy.py",
        "runs/other/checkpoints/latest.pt",
        "runs/not-directory/policy-bundle",
    ]
    for relative_path in [*tracked_paths, *ignored_paths]:
        path = project / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    # Only real bundle directories are portable handoffs; Git records links as links.
    symlink = project / "runs" / "linked" / "policy-bundle"
    symlink.parent.mkdir()
    symlink.symlink_to("../policy/policy-bundle", target_is_directory=True)
    ignored_paths.append("runs/linked/policy-bundle")
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin"],
        cwd=project,
        input="\n".join([*tracked_paths, *ignored_paths]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ignored.returncode == 0, ignored.stderr
    assert set(ignored.stdout.splitlines()) == set(ignored_paths)
    assert _git(project, "check-attr", "filter", "diff", "merge", "text", "--", tracked_paths[2]).splitlines() == [
        f"{tracked_paths[2]}: filter: lfs",
        f"{tracked_paths[2]}: diff: lfs",
        f"{tracked_paths[2]}: merge: lfs",
        f"{tracked_paths[2]}: text: unset",
    ]


def test_project_update_reinstalls_guidance_and_verifies_detected_harnesses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_uv: Path,
) -> None:
    """Project updates replace bundled guidance while preserving custom skills."""
    project = tmp_path / "existing-project"
    initialized = CliRunner().invoke(main, ["project", "init", "codex", str(project)])
    assert initialized.exit_code == 0, initialized.output

    # Simulate locally stale managed guidance alongside a project-owned custom skill.
    (project / "AGENTS.md").write_text("stale guidance\n", encoding="utf-8")
    manager_skill = project / ".agents" / "skills" / "inventory-agent-manager"
    (manager_skill / "SKILL.md").write_text("stale manager skill\n", encoding="utf-8")
    (manager_skill / "obsolete.md").write_text("obsolete\n", encoding="utf-8")
    custom_skill = project / ".agents" / "skills" / "custom-project-skill" / "SKILL.md"
    custom_skill.parent.mkdir()
    custom_skill.write_text("custom\n", encoding="utf-8")
    python_skill = project / ".agents" / "skills" / "python-development"
    shutil.rmtree(python_skill)

    # A second supported harness config should be detected and repaired in the same update.
    gemini_config = project / ".gemini" / "settings.json"
    gemini_config.parent.mkdir()
    gemini_config.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", project)

    result = CliRunner().invoke(main, ["project", "update"])

    assert result.exit_code == 0, result.output
    assert "Verified harness MCP configuration: codex, gemini-cli" in result.output
    assert (project / "AGENTS.md").read_text(encoding="utf-8") == project_setup._PROJECT_TEMPLATE.joinpath(
        "AGENTS.md"
    ).read_text(encoding="utf-8")
    assert manager_skill.joinpath("SKILL.md").read_text(encoding="utf-8") == project_setup._PROJECT_TEMPLATE.joinpath(
        ".agents", "skills", "inventory-agent-manager", "SKILL.md"
    ).read_text(encoding="utf-8")
    assert not (manager_skill / "obsolete.md").exists()
    assert custom_skill.read_text(encoding="utf-8") == "custom\n"
    assert (python_skill / "SKILL.md").read_text(encoding="utf-8") == project_setup._PROJECT_TEMPLATE.joinpath(
        ".agents", "skills", "python-development", "SKILL.md"
    ).read_text(encoding="utf-8")
    for reference in ("cli-and-projects.md", "configuration-and-scope.md", "dashboard-and-logs.md"):
        assert (manager_skill / "references" / reference).read_bytes() == project_setup._PROJECT_TEMPLATE.joinpath(
            ".agents", "skills", "inventory-agent-manager", "references", reference
        ).read_bytes()
    assert json.loads(gemini_config.read_text(encoding="utf-8")) == {
        "theme": "dark",
        "mcpServers": {"arena": {"httpUrl": "http://127.0.0.1:57341/mcp"}},
    }
    assert set(project_setup._HARNESS_MCP_CONFIG_PATHS) == set(project_cli.AGENT_TYPES)
    commands = [json.loads(line) for line in fake_uv.read_text(encoding="utf-8").splitlines()]
    assert [command[0] for command in commands] == ["init", "add"]


@pytest.mark.parametrize("runner_kind", ["missing", "file", "symlink", "dangling_symlink"])
def test_project_update_installs_only_missing_evaluation_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_kind: str,
) -> None:
    """Updates add the default runner and retain project-owned scripts and links."""
    project = tmp_path / "runner-project"
    cli_runner = CliRunner()
    initialized = cli_runner.invoke(main, ["project", "init", "codex", str(project)])
    assert initialized.exit_code == 0, initialized.output
    evaluation_runner = project / "evaluation" / "run.sh"
    evaluation_runner.unlink()
    custom_content = "#!/usr/bin/env bash\n# Site-specific SSH and Slurm commands.\n"
    linked_runner = tmp_path / "site-runner.sh"
    if runner_kind == "file":
        evaluation_runner.write_text(custom_content, encoding="utf-8")
        evaluation_runner.chmod(0o640)
    elif runner_kind in {"symlink", "dangling_symlink"}:
        if runner_kind == "symlink":
            linked_runner.write_text(custom_content, encoding="utf-8")
        evaluation_runner.symlink_to(linked_runner)
    monkeypatch.setattr(config, "REPO_ROOT", project)

    updated = cli_runner.invoke(main, ["project", "update"])

    assert updated.exit_code == 0, updated.output
    if runner_kind == "missing":
        assert (
            evaluation_runner.read_bytes()
            == project_setup._PROJECT_TEMPLATE.joinpath("evaluation", "run.sh").read_bytes()
        )
        assert os.access(evaluation_runner, os.X_OK)
    elif runner_kind == "file":
        assert evaluation_runner.read_text(encoding="utf-8") == custom_content
        assert evaluation_runner.stat().st_mode & 0o777 == 0o640
    else:
        assert evaluation_runner.is_symlink()
        assert evaluation_runner.readlink() == linked_runner
        if runner_kind == "dangling_symlink":
            assert not linked_runner.exists()
        else:
            assert linked_runner.read_text(encoding="utf-8") == custom_content


@pytest.mark.parametrize(
    "legacy_marker", ['{"evaluator": "inventory-lab"}', '{"evaluator": "custom"}', "obsolete marker"]
)
def test_project_update_adds_evaluation_folder_without_removing_legacy_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy_marker: str,
) -> None:
    """The new folder is additive and leaves previous project-owned execution files intact."""
    project = tmp_path / "older-project"
    runner = CliRunner()
    initialized = runner.invoke(main, ["project", "init", "codex", str(project)])
    assert initialized.exit_code == 0, initialized.output
    shutil.rmtree(project / "evaluation")
    legacy_runner = project / "scripts" / "run-evaluation.sh"
    legacy_runner.parent.mkdir(exist_ok=True)
    legacy_runner.write_text("# Existing site-specific runner.\n", encoding="utf-8")
    legacy_config = project / "configs" / "evaluation.yaml"
    legacy_config.write_text("site_setting: preserve\n", encoding="utf-8")
    marker = project / ".arena" / "project.json"
    marker.write_text(legacy_marker, encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", project)

    updated = runner.invoke(main, ["project", "update"])

    assert updated.exit_code == 0, updated.output
    assert legacy_runner.read_text() == "# Existing site-specific runner.\n"
    assert legacy_config.read_text() == "site_setting: preserve\n"
    assert os.access(project / "evaluation" / "run.sh", os.X_OK)
    assert (project / "evaluation" / "evaluation_contract.py").is_file()
    assert (project / "evaluation" / "protocol.sample.yaml").is_file()
    assert (project / "evaluation" / "secrets" / ".gitkeep").is_file()
    assert (project / "evaluation" / "secrets" / "protocol.yaml").is_file()
    assert (project / "evaluation" / "evaluate_inventory_lab.py").is_file()
    assert marker.read_text(encoding="utf-8") == legacy_marker


def test_project_update_rejects_conflicting_mcp_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project updates report an existing Arena endpoint conflict."""
    project = tmp_path / "conflicting-project"
    project.mkdir()
    (project / ".arena").mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    codex_config = project / ".codex" / "config.toml"
    codex_config.parent.mkdir()
    codex_config.write_text(
        '[mcp_servers.arena]\nurl = "http://example.test/mcp"\ndefault_tools_approval_mode = "writes"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "REPO_ROOT", project)

    result = CliRunner().invoke(main, ["project", "update"])

    assert result.exit_code == 1
    assert "conflicts with the required project settings" in result.output


def test_project_init_defaults_to_current_empty_directory() -> None:
    """The default project path is the current directory."""
    runner = CliRunner()
    with runner.isolated_filesystem():
        result = runner.invoke(main, ["project", "init", "codex"])
        root = Path.cwd()

        assert result.exit_code == 0, result.output
        assert (root / ".git").is_dir()
        assert (root / ".codex" / "config.toml").is_file()


def test_project_init_preserves_populated_directory(tmp_path: Path, fake_uv: Path) -> None:
    """Project initialization adds missing files without replacing existing content."""
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    (existing / "pyproject.toml").write_text(
        '[project]\nname = "existing-project"\nversion = "1.2.3"\n'
        'requires-python = ">=3.11"\ndependencies = []\n\n'
        '[tool.existing]\nvalue = "preserve"\n',
        encoding="utf-8",
    )
    (existing / ".gitignore").write_text("custom-output/\n", encoding="utf-8")
    (existing / "AGENTS.md").write_text("custom instructions\n", encoding="utf-8")
    existing_skill = existing / ".agents" / "skills" / "inventory-policy-development" / "SKILL.md"
    existing_skill.parent.mkdir(parents=True)
    existing_skill.write_text("custom skill\n", encoding="utf-8")
    evaluation_runner = existing / "evaluation" / "run.sh"
    evaluation_runner.parent.mkdir()
    evaluation_runner.write_text("custom evaluation runner\n", encoding="utf-8")
    evaluation_runner.chmod(0o640)

    result = CliRunner().invoke(main, ["project", "init", "codex", str(existing)])

    assert result.exit_code == 0, result.output
    assert marker.read_text(encoding="utf-8") == "keep"
    assert (existing / "AGENTS.md").read_text(encoding="utf-8") == "custom instructions\n"
    assert existing_skill.read_text(encoding="utf-8") == "custom skill\n"
    assert evaluation_runner.read_text(encoding="utf-8") == "custom evaluation runner\n"
    assert evaluation_runner.stat().st_mode & 0o777 == 0o640
    assert (existing / ".git").is_dir()
    assert (existing / ".gitignore").read_text(encoding="utf-8") == "custom-output/\n"
    project_data = tomllib.loads((existing / "pyproject.toml").read_text(encoding="utf-8"))
    assert project_data["project"]["name"] == "existing-project"
    assert project_data["tool"]["existing"]["value"] == "preserve"
    assert project_data["project"]["dependencies"] == [project_cli._INVENTORY_LAB_REQUIREMENT]
    commands = [json.loads(line) for line in fake_uv.read_text(encoding="utf-8").splitlines()]
    assert [command[0] for command in commands] == ["add"]
    assert "were not staged or committed" in result.output
    assert _git(existing, "status", "--porcelain")
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=existing,
        capture_output=True,
        check=False,
        text=True,
    )
    assert head.returncode != 0


@pytest.mark.parametrize("operation", ["init", "update"])
@pytest.mark.parametrize("legacy_marker", ['{"evaluator": "custom"}', "obsolete marker"])
def test_project_setup_preserves_custom_execution_and_ignores_legacy_marker(
    tmp_path: Path,
    fake_uv: Path,
    fake_npx: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    legacy_marker: str,
) -> None:
    """Setup adds Lab defaults without replacing a project's existing evaluator."""
    project = tmp_path / "custom-domain"
    marker = project / ".arena" / "project.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(legacy_marker, encoding="utf-8")
    adapter = project / "evaluation" / "evaluate_custom.py"
    adapter.parent.mkdir()
    runner_script = adapter.parent / "run.sh"
    runner_script.write_text('#!/usr/bin/env bash\nexec custom-evaluator "$@"\n', encoding="utf-8")
    runner_script.chmod(0o640)
    config_file = project / "evaluation" / "custom-settings.json"
    adapter.write_text("# Project-specific adapter implementation.\n", encoding="utf-8")
    config_file.write_text("custom_setting: 7\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", project)
    arguments = ["project", "init", "codex", str(project)] if operation == "init" else ["project", "update"]

    result = CliRunner().invoke(main, arguments)

    assert result.exit_code == 0, result.output
    assert runner_script.read_text(encoding="utf-8") == '#!/usr/bin/env bash\nexec custom-evaluator "$@"\n'
    assert runner_script.stat().st_mode & 0o777 == 0o640
    assert adapter.read_text(encoding="utf-8") == "# Project-specific adapter implementation.\n"
    assert config_file.read_text(encoding="utf-8") == "custom_setting: 7\n"
    assert marker.read_text(encoding="utf-8") == legacy_marker
    assert (project / "evaluation" / "evaluate_inventory_lab.py").is_file()
    assert (project / "evaluation" / "evaluation_contract.py").is_file()
    assert (project / "evaluation" / "protocol.sample.yaml").is_file()
    assert (project / "evaluation" / "secrets" / ".gitkeep").is_file()
    assert (project / "evaluation" / "secrets" / "protocol.yaml").is_file()
    assert (project / ".agents" / "skills" / "inventory-policy-development" / "SKILL.md").is_file()
    if operation == "init":
        assert [json.loads(line)[0] for line in fake_uv.read_text().splitlines()] == ["init", "add"]
        assert fake_npx.exists()
    else:
        assert not fake_uv.exists()
        assert not fake_npx.exists()


@pytest.mark.parametrize("evaluator", ["inventory-lab", "custom"])
def test_project_init_rejects_removed_evaluator_option(tmp_path: Path, evaluator: str) -> None:
    """The CLI has one scaffold and rejects the obsolete selector before writing."""
    project = tmp_path / "removed-option"

    result = CliRunner().invoke(main, ["project", "init", "--evaluator", evaluator, "codex", str(project)])

    assert result.exit_code == 2
    assert "No such option" in result.output
    assert "--evaluator" in result.output
    assert not project.exists()


def test_project_init_requires_uv_before_creating_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing uv executable fails before creating a new project."""
    project = tmp_path / "missing-uv"
    git = project_cli.shutil.which("git")
    monkeypatch.setattr(project_cli.shutil, "which", lambda name: git if name == "git" else None)

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 1
    assert "uv is required" in result.output
    assert not project.exists()


def test_project_init_uses_standalone_remote_only_uv_commands(tmp_path: Path, fake_uv: Path) -> None:
    """uv initialization cannot discover or install local workspace packages."""
    project = tmp_path / "uv-command-project"

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 0, result.output
    commands = [json.loads(line) for line in fake_uv.read_text(encoding="utf-8").splitlines()]
    assert commands == [
        ["init", "--bare", "--no-workspace", "--vcs", "none", "."],
        [
            "add",
            "--raw",
            "--no-workspace",
            "--no-install-project",
            "--no-install-workspace",
            "--no-install-local",
            project_cli._INVENTORY_LAB_REQUIREMENT,
        ],
    ]
    serialized_commands = json.dumps(commands)
    assert str(Path(__file__).parents[2] / "inventory-lab") not in serialized_commands
    assert "path =" not in (project / "pyproject.toml").read_text(encoding="utf-8")


def test_project_init_uv_failure_prevents_initial_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A failed dependency installation surfaces uv's error without committing."""
    project = tmp_path / "failed-uv-project"
    monkeypatch.setenv("FAKE_UV_FAIL", "add")

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 1
    assert "uv add" in result.output
    assert "exit status 17" in result.output
    assert "simulated uv add failure" in capfd.readouterr().err
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=project,
        capture_output=True,
        check=False,
        text=True,
    )
    assert head.returncode != 0


def test_run_uv_streams_stdout_and_stderr(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """uv progress and diagnostics remain attached to the invoking terminal."""
    uv = tmp_path / "uv"
    uv.write_text(
        "#!/usr/bin/env bash\nprintf 'uv stdout\\n'\nprintf 'uv stderr\\n' >&2\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)

    project_cli._run_uv(str(uv), tmp_path, "sync")

    captured = capfd.readouterr()
    assert captured.out == "uv stdout\n"
    assert captured.err == "uv stderr\n"


def test_project_init_adds_files_without_modifying_existing_git_repository(tmp_path: Path) -> None:
    """An existing empty Git repository receives files without Git commands."""
    project = tmp_path / "existing-repository"
    project.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 0, result.output
    assert (project / ".codex" / "config.toml").is_file()
    assert (project / "pyproject.toml").is_file()
    assert (project / "uv.lock").is_file()
    status = _git(project, "status", "--porcelain")
    assert "?? .codex/" in status
    assert "?? pyproject.toml" in status
    assert all(line.startswith("??") for line in status.splitlines())


def test_project_init_is_idempotent(tmp_path: Path, fake_uv: Path) -> None:
    """Running initialization twice produces no second repository change or commit."""
    subprocess.run(["git", "config", "--global", "user.name", "Inventory Agent Test"], check=True)
    subprocess.run(["git", "config", "--global", "user.email", "inventory-agent@example.com"], check=True)
    project = tmp_path / "repeatable-project"
    runner = CliRunner()

    first = runner.invoke(main, ["project", "init", "codex", str(project)])
    assert first.exit_code == 0, first.output
    first_files = {path.relative_to(project): path.read_bytes() for path in _project_paths(project) if path.is_file()}
    second = runner.invoke(main, ["project", "init", "codex", str(project)])
    assert second.exit_code == 0, second.output
    second_files = {path.relative_to(project): path.read_bytes() for path in _project_paths(project) if path.is_file()}

    assert second_files == first_files
    assert _git(project, "status", "--porcelain") == ""
    assert _git(project, "rev-list", "--count", "HEAD") == "1"
    commands = [json.loads(line) for line in fake_uv.read_text(encoding="utf-8").splitlines()]
    assert [command[0] for command in commands] == ["init", "add", "add"]


def test_project_init_merges_existing_codex_configuration(tmp_path: Path) -> None:
    """Codex initialization appends Arena without replacing other project settings."""
    project = tmp_path / "codex-project"
    project.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    codex_config = project / ".codex" / "config.toml"
    codex_config.parent.mkdir()
    codex_config.write_text(
        'model = "gpt-existing"\n\n[mcp_servers.other]\nurl = "http://example.test/mcp"\n',
        encoding="utf-8",
    )

    first = CliRunner().invoke(main, ["project", "init", "codex", str(project)])
    second = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    content = codex_config.read_text(encoding="utf-8")
    config_data = tomllib.loads(content)
    assert config_data["model"] == "gpt-existing"
    assert config_data["mcp_servers"]["other"]["url"] == "http://example.test/mcp"
    assert config_data["mcp_servers"]["arena"]["url"] == "http://127.0.0.1:57341/mcp"
    assert config_data["mcp_servers"]["arena"]["default_tools_approval_mode"] == "writes"
    assert content.count("[mcp_servers.arena]") == 1


def test_project_init_adds_policy_to_existing_codex_arena_configuration(tmp_path: Path) -> None:
    """Codex initialization adds the write policy to an existing Arena table."""
    project = tmp_path / "codex-arena-project"
    project.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    codex_config = project / ".codex" / "config.toml"
    codex_config.parent.mkdir()
    codex_config.write_text(
        '[mcp_servers.arena]\nurl = "http://127.0.0.1:57341/mcp"\n',
        encoding="utf-8",
    )

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 0, result.output
    config_data = tomllib.loads(codex_config.read_text(encoding="utf-8"))
    assert config_data["mcp_servers"]["arena"]["default_tools_approval_mode"] == "writes"


def test_project_init_merges_existing_vscode_mcp_configuration(tmp_path: Path) -> None:
    """VS Code initialization preserves existing files and MCP servers."""
    project = tmp_path / "vscode-project"
    project.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    vscode = project / ".vscode"
    vscode.mkdir()
    (vscode / "extensions.json").write_text(
        json.dumps({"recommendations": ["existing.extension"]}),
        encoding="utf-8",
    )
    (vscode / "settings.json").write_text(
        json.dumps({"editor.fontSize": 14}),
        encoding="utf-8",
    )
    (vscode / "mcp.json").write_text(
        json.dumps({"servers": {"other": {"url": "http://example.test/mcp"}}}),
        encoding="utf-8",
    )

    result = CliRunner().invoke(main, ["project", "init", "vscode-copilot", str(project)])

    assert result.exit_code == 0, result.output
    extensions = json.loads((vscode / "extensions.json").read_text(encoding="utf-8"))
    settings = json.loads((vscode / "settings.json").read_text(encoding="utf-8"))
    mcp = json.loads((vscode / "mcp.json").read_text(encoding="utf-8"))
    assert extensions["recommendations"] == ["existing.extension"]
    assert settings["editor.fontSize"] == 14
    assert "acp.agents" not in settings
    assert mcp["servers"]["other"]["url"] == "http://example.test/mcp"
    assert mcp["servers"]["arena"] == {
        "type": "http",
        "url": "http://127.0.0.1:57341/mcp",
    }


def test_project_init_skips_commit_when_git_identity_is_missing(tmp_path: Path) -> None:
    """Missing Git identity leaves generated files staged with a warning."""
    project = tmp_path / "uncommitted-project"

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 0, result.output
    assert "initial commit skipped" in result.output
    assert f"git -C {project} config --local user.name 'Your Name'" in result.output
    assert f"git -C {project} config --local user.email you@example.com" in result.output
    assert f"git -C {project} commit -m 'Initialize Inventory Agent project'" in result.output
    assert all(line.startswith("A ") for line in _git(project, "status", "--porcelain").splitlines())


def test_project_init_returns_only_the_missing_identity_command(tmp_path: Path) -> None:
    """The warning omits setup commands for configured identity values."""
    subprocess.run(["git", "config", "--global", "user.name", "Configured User"], check=True)
    project = tmp_path / "missing-email-project"

    result = CliRunner().invoke(main, ["project", "init", "codex", str(project)])

    assert result.exit_code == 0, result.output
    assert "config --local user.name" not in result.output
    assert f"git -C {project} config --local user.email you@example.com" in result.output


@pytest.mark.parametrize(
    ("agent_type", "config_path", "expected", "launch_command"),
    [
        (
            "claude-code",
            ".mcp.json",
            {"mcpServers": {"arena": {"type": "http", "url": "http://127.0.0.1:57341/mcp"}}},
            "claude",
        ),
        (
            "dcode",
            ".mcp.json",
            {"mcpServers": {"arena": {"type": "http", "url": "http://127.0.0.1:57341/mcp"}}},
            "dcode",
        ),
        (
            "opencode",
            "opencode.json",
            {
                "$schema": "https://opencode.ai/config.json",
                "mcp": {"arena": {"type": "remote", "url": "http://127.0.0.1:57341/mcp", "enabled": True}},
                "permissions": [
                    *(
                        {"action": f"arena_{tool_name}", "resource": "*", "effect": "allow"}
                        for tool_name in project_setup._READ_ONLY_ARENA_TOOLS
                    ),
                    *(
                        {"action": f"arena_{tool_name}", "resource": "*", "effect": "ask"}
                        for tool_name in project_setup._MUTATING_ARENA_TOOLS
                    ),
                ],
            },
            "opencode",
        ),
        (
            "zed",
            ".zed/settings.json",
            {
                "context_servers": {"arena": {"url": "http://127.0.0.1:57341/mcp"}},
                "agent": {
                    "tool_permissions": {
                        "tools": {
                            **{
                                f"mcp:arena:{tool_name}": {"default": "allow"}
                                for tool_name in project_setup._READ_ONLY_ARENA_TOOLS
                            },
                            **{
                                f"mcp:arena:{tool_name}": {"default": "confirm"}
                                for tool_name in project_setup._MUTATING_ARENA_TOOLS
                            },
                        }
                    }
                },
            },
            "zed .",
        ),
        (
            "cursor",
            ".cursor/mcp.json",
            {"mcpServers": {"arena": {"url": "http://127.0.0.1:57341/mcp"}}},
            "cursor .",
        ),
        (
            "gemini-cli",
            ".gemini/settings.json",
            {"mcpServers": {"arena": {"httpUrl": "http://127.0.0.1:57341/mcp"}}},
            "gemini",
        ),
        (
            "vscode-copilot",
            ".vscode/mcp.json",
            {"servers": {"arena": {"type": "http", "url": "http://127.0.0.1:57341/mcp"}}},
            "code .",
        ),
    ],
)
def test_project_init_writes_selected_agent_mcp_config(
    tmp_path: Path,
    agent_type: str,
    config_path: str,
    expected: dict[str, object],
    launch_command: str,
) -> None:
    """Project initialization writes the selected client's native MCP shape."""
    project = tmp_path / agent_type

    result = CliRunner().invoke(main, ["project", "init", agent_type, str(project)])

    assert result.exit_code == 0, result.output
    assert json.loads((project / config_path).read_text(encoding="utf-8")) == expected
    if agent_type == "claude-code":
        settings = json.loads((project / ".claude" / "settings.json").read_text(encoding="utf-8"))
        assert settings == {
            "permissions": {"allow": [f"mcp__arena__{tool_name}" for tool_name in project_setup._READ_ONLY_ARENA_TOOLS]}
        }
    elif agent_type == "cursor":
        permissions = json.loads((project / ".cursor" / "permissions.json").read_text(encoding="utf-8"))
        assert permissions == {
            "mcpAllowlist": [f"arena:{tool_name}" for tool_name in project_setup._READ_ONLY_ARENA_TOOLS]
        }
    assert f"{launch_command}  # Launch the selected manager" in result.output


def test_project_init_configures_multiple_manager_harnesses(tmp_path: Path) -> None:
    """Project initialization installs every selected harness configuration."""
    project = tmp_path / "multiple-harnesses"

    result = CliRunner().invoke(
        main,
        ["project", "init", "codex", "gemini-cli", str(project)],
    )

    assert result.exit_code == 0, result.output
    codex_config = tomllib.loads((project / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert codex_config["mcp_servers"]["arena"]["url"] == "http://127.0.0.1:57341/mcp"
    gemini_config = json.loads((project / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    assert gemini_config["mcpServers"]["arena"]["httpUrl"] == "http://127.0.0.1:57341/mcp"
    assert "codex  # Launch codex" in result.output
    assert "gemini  # Launch gemini-cli" in result.output


def test_project_init_requires_supported_agent_type() -> None:
    """Project initialization requires an explicit supported client selector."""
    result = CliRunner().invoke(main, ["project", "init"])

    assert result.exit_code == 2
    assert "AGENT_TYPE" in result.output
    assert "vscode-copilot" in result.output


def test_project_status_prints_static_ascii_kanban(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project status prints persisted experiments in lifecycle columns."""
    registry = _experiment_registry(tmp_path, monkeypatch)
    registry.save(
        Experiment(
            id="experiment-draft",
            **_EXPERIMENT_PATHS,
            name="Draft policy",
            status=ExperimentStatus.DRAFT,
        )
    )
    registry.save(
        Experiment(
            id="experiment-develop",
            **_EXPERIMENT_PATHS,
            name="Develop policy",
            status=ExperimentStatus.DEVELOP,
        )
    )

    result = CliRunner().invoke(main, ["project", "status"])

    assert result.exit_code == 0, result.output
    assert "Experiment Kanban" in result.output
    assert "+" in result.output
    assert "Draft (1)" in result.output
    assert "Develop (1)" in result.output
    assert "Draft policy" in result.output
    assert "Develop policy" in result.output


def test_project_status_json_preserves_columns_and_orders_recent_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON output is an ordered machine-readable board snapshot."""
    registry = _experiment_registry(tmp_path, monkeypatch)
    for experiment in (
        Experiment(
            id="experiment-older",
            **_EXPERIMENT_PATHS,
            name="Older",
            updated_at=datetime(2026, 1, 1, tzinfo=UTC),
        ),
        Experiment(
            id="experiment-newer",
            **_EXPERIMENT_PATHS,
            name="Newer",
            updated_at=datetime(2026, 1, 2, tzinfo=UTC),
        ),
    ):
        registry.save(experiment)

    result = CliRunner().invoke(main, ["project", "status", "--json"])

    assert result.exit_code == 0, result.output
    columns = json.loads(result.output)["columns"]
    assert [column["status"] for column in columns] == [status.value for status in ExperimentStatus]
    assert [experiment["id"] for experiment in columns[0]["experiments"]] == [
        "experiment-newer",
        "experiment-older",
    ]


def _experiment_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Registry[Experiment]:
    """Point the project status command at an isolated experiment registry."""
    monkeypatch.setattr(config, "EXPERIMENT_STORE", tmp_path / "experiments")
    return Registry(tmp_path / "experiments", record_type=Experiment, key=lambda experiment: experiment.id)


_EXPERIMENT_PATHS = {
    "plan_md_path": Path("plans/a.md"),
    "src_dir_path": Path("src/a"),
    "run_dir_path": Path("runs/a"),
    "report_md_path": Path("src/a/README.md"),
}


def _project_paths(project: Path) -> Iterator[Path]:
    """Enumerate project paths without entering Git's changing internal storage."""
    for entry in project.iterdir():
        # Filter before recursion so background Git maintenance cannot race the scan.
        if entry.name == ".git":
            continue
        yield entry
        if entry.is_dir():
            yield from entry.rglob("*")


def _git(project: Path, *args: str) -> str:
    """Run a read-only Git assertion command."""
    return subprocess.run(
        ["git", *args],
        cwd=project,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()
