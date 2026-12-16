# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for agent configuration loading and persistence."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from inventory_arena import config as inventory_config
from inventory_arena.config import (
    SUBAGENT_DESCRIPTIONS,
    ACPSubagentConfig,
    APIConfig,
    ClaudeCodeSubagentConfig,
    CodexSubagentConfig,
    EvaluationConfig,
    InventoryAgentConfig,
    InventoryAgentConfigError,
    LoggingConfig,
    SubagentsConfig,
)
from inventory_arena.services.subagents import SessionOptions


def test_repository_state_defaults_to_repository_root() -> None:
    """Project state belongs to the checkout while PID metadata stays machine-local."""
    expected_root = inventory_config.REPO_ROOT / ".arena"

    assert expected_root == inventory_config.PROJECT_STATE_ROOT
    assert Path(os.environ["AGENT_EXPERIMENT_STORE"]) == inventory_config.EXPERIMENT_STORE
    assert Path(os.environ["AGENT_SUBAGENT_STORE"]) == inventory_config.SUBAGENT_STORE
    pid_root = inventory_config.AGENT_ROOT / "projects" / inventory_config.REPO_KEY
    assert pid_root / "arena.pid" == inventory_config.ARENA_PID
    assert inventory_config.LOG_DIR == inventory_config.AGENT_ROOT / "logs"


def test_get_path_exports_selected_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Path selection writes the usable value back to the process environment."""
    env_var = "TEST_AGENT_CONFIG_PATH"
    monkeypatch.delenv(env_var, raising=False)

    default_path = inventory_config._get_path("config.yaml", env_var, root=tmp_path / "default")

    assert default_path == tmp_path / "default" / "config.yaml"
    assert os.environ[env_var] == str(default_path)

    override_path = tmp_path / "override" / "assistant.yaml"
    monkeypatch.setenv(env_var, str(override_path))

    selected_path = inventory_config._get_path("ignored.yaml", env_var, root=tmp_path / "ignored")

    assert selected_path == override_path
    assert os.environ[env_var] == str(override_path)
    assert override_path.parent.is_dir()


def test_relative_store_override_uses_project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Relative state overrides use the project root without creating stores at import."""
    root = tmp_path / "repo"
    nested = root / "nested"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    monkeypatch.setattr(inventory_config, "REPO_ROOT", root)
    monkeypatch.setattr(inventory_config, "PROJECT_STATE_ROOT", root / ".arena")
    monkeypatch.setenv("TEST_PROJECT_STORE", ".arena/custom")

    selected = inventory_config._get_path(
        "experiments", "TEST_PROJECT_STORE", kind="dir", root=root / ".arena", create=False,
    )

    assert selected == root / ".arena/custom"
    assert not selected.exists()


def test_find_project_root_uses_nearest_arena_directory(tmp_path: Path) -> None:
    """Nested Arena projects override outer project and Git boundaries."""
    repo_root = tmp_path / "repo"
    project = repo_root / "examples"
    nested = project / "src" / "policy"
    nested.mkdir(parents=True)
    (repo_root / ".git").touch()
    (repo_root / ".arena").mkdir()
    (project / ".arena").mkdir()

    assert inventory_config._find_project_root(nested) == project
    assert inventory_config._find_project_root(project) == project


def test_project_discovery_ignores_git_and_does_not_search_children(tmp_path: Path) -> None:
    """Neither a Git root nor a descendant Arena project selects the current folder."""
    (tmp_path / ".git").mkdir()
    (tmp_path / "examples" / ".arena").mkdir(parents=True)

    assert inventory_config._find_project_root(tmp_path) is None


def test_project_discovery_crosses_nested_git_boundary(tmp_path: Path) -> None:
    """A nested Git checkout does not hide an ancestor Arena project."""
    (tmp_path / ".arena").mkdir()
    nested = tmp_path / "checkout"
    nested.mkdir()
    (nested / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")

    assert inventory_config._find_project_root(nested) == tmp_path


@pytest.mark.parametrize("escape", ["state_root", "store"])
def test_project_store_rejects_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, escape: str,
) -> None:
    """Default stores cannot redirect project state outside the checkout."""
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    state = root / ".arena"
    if escape == "state_root":
        state.symlink_to(outside, target_is_directory=True)
    else:
        state.mkdir()
        (state / "experiments").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(inventory_config, "REPO_ROOT", root)
    monkeypatch.setattr(inventory_config, "PROJECT_STATE_ROOT", state)
    monkeypatch.delenv("TEST_DEFAULT_STORE", raising=False)

    with pytest.raises(ValueError, match="outside the project root"):
        inventory_config._get_path("experiments", "TEST_DEFAULT_STORE", kind="dir", root=state, create=False)
    assert not list(outside.iterdir())


def test_repo_key_is_readable_and_path_specific(tmp_path: Path) -> None:
    """Repository keys combine a readable name with a stable path digest."""
    first = tmp_path / "Inventory Lab"
    second = tmp_path / "other" / "Inventory Lab"

    assert inventory_config._repo_key(first).startswith("Inventory-Lab-")
    assert inventory_config._repo_key(first) == inventory_config._repo_key(first)
    assert inventory_config._repo_key(first) != inventory_config._repo_key(second)


def test_api_config_uses_local_defaults() -> None:
    """APIConfig defaults to a local development server."""
    config = APIConfig()

    assert config.host == "127.0.0.1"
    assert config.port == 57341


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("127.0.0.1", "http://127.0.0.1:9000/mcp-judge/"),
        ("0.0.0.0", "http://127.0.0.1:9000/mcp-judge/"),
        ("::", "http://[::1]:9000/mcp-judge/"),
        ("[::]", "http://[::1]:9000/mcp-judge/"),
        ("::1", "http://[::1]:9000/mcp-judge/"),
        ("arena.local", "http://arena.local:9000/mcp-judge/"),
    ],
)
def test_api_local_url_reaches_the_bound_api(host: str, url: str) -> None:
    """Local clients reach a wildcard bind through the loopback address of its family."""
    assert APIConfig(host=host, port=9000).local_url("/mcp-judge/") == url


def test_logging_config_has_bounded_defaults() -> None:
    """File logging is bounded without requiring explicit configuration."""
    config = LoggingConfig()

    assert config.max_bytes == 10 * 1024 * 1024
    assert config.backup_count == 5


def test_subagents_config_defaults_max_concurrent() -> None:
    """SubagentsConfig defaults to four concurrent jobs."""
    config = SubagentsConfig(
        developer=ACPSubagentConfig(type="acp", command="npx"),
    )

    assert config.max_concurrent == 4
    assert isinstance(config.developer, ACPSubagentConfig)
    assert config.developer.model is None
    assert config.developer.model_config_id == "model"
    assert config.developer.resumable is True
    assert config.developer.read_only_mode is None


def test_subagents_config_exposes_one_subagent_per_agent_stage() -> None:
    """The developer, evaluator, and judge entries build the stage backends."""
    config = SubagentsConfig(developer=ACPSubagentConfig(type="acp", command="npx"))

    assert config.backend_configs() == {
        "developer": config.developer,
        "evaluator": config.evaluator,
        "judge": config.judge,
        "assistant": config.assistant,
    }
    assert config.backend_descriptions() == SUBAGENT_DESCRIPTIONS
    assert set(SUBAGENT_DESCRIPTIONS) == {"developer", "evaluator", "judge", "assistant"}


def test_default_judge_is_the_codex_preset_declining_permission_requests() -> None:
    """An omitted judge is Codex; the Judge stage makes its sessions read-only, isolated, and connected to Arena."""
    judge = SubagentsConfig(developer=CodexSubagentConfig()).judge

    assert judge == CodexSubagentConfig(permission_policy="deny")
    assert judge.read_only_mode == "read-only"


@pytest.mark.parametrize(
    ("config", "read_only_mode"),
    [(CodexSubagentConfig(), "read-only"), (ClaudeCodeSubagentConfig(), "plan")],
)
def test_agent_presets_name_their_read_only_mode(config: CodexSubagentConfig, read_only_mode: str) -> None:
    """Each preset knows which of its session modes keeps a read-only stage read-only."""
    assert config.read_only_mode == read_only_mode


def test_default_evaluator_runs_the_project_script() -> None:
    """An omitted evaluator runs evaluation/run.sh through the process backend."""
    evaluator = SubagentsConfig(developer=CodexSubagentConfig()).evaluator

    assert evaluator == EvaluationConfig(type="process", runner=["bash", "evaluation/run.sh"])


def test_subagents_config_loads_custom_judge_and_evaluator() -> None:
    """Every agent stage takes its subagent from configuration."""
    config = SubagentsConfig.model_validate({
        "developer": {"type": "codex"},
        "evaluator": {"type": "process", "runner": ["bash", "scripts/cluster.sh"]},
        "judge": {"type": "claude-code", "permission_policy": "deny"},
    })

    assert config.evaluator.runner == ["bash", "scripts/cluster.sh"]
    assert isinstance(config.judge, ClaudeCodeSubagentConfig)
    assert config.judge.permission_policy == "deny"


@pytest.mark.parametrize("entry", ["developer", "judge", "assistant"])
def test_only_the_evaluator_may_use_the_process_type(entry: str) -> None:
    """The evaluation process backend is reserved for the evaluator."""
    data: dict[str, object] = {"developer": {"type": "codex"}}
    data[entry] = {"type": "process", "runner": ["bash", "evaluation/run.sh"]}

    with pytest.raises(ValidationError, match=rf"{entry}\n.*'process'"):
        SubagentsConfig.model_validate(data)


@pytest.mark.parametrize("evaluator", [{"type": "codex"}, {"type": "acp", "command": "agent"}])
def test_evaluator_must_use_the_process_type(evaluator: dict[str, object]) -> None:
    """The evaluator cannot be replaced by an agent."""
    with pytest.raises(ValidationError, match="evaluator"):
        SubagentsConfig.model_validate({"developer": {"type": "codex"}, "evaluator": evaluator})


def test_arena_mcp_matches_session_isolation() -> None:
    """A per-run credential can only be added to a session that belongs to one run."""
    with pytest.raises(ValidationError, match="The judge endpoint requires an isolated session"):
        SessionOptions(arena_mcp="judge")

    with pytest.raises(ValidationError, match="manager endpoint"):
        SessionOptions(isolated=True, arena_mcp="manager")
    assert SessionOptions(arena_mcp="manager").isolated is False
    assert SessionOptions(isolated=True, arena_mcp="judge").arena_mcp == "judge"


@pytest.mark.parametrize("field", ["isolated", "arena_mcp"])
def test_session_requirements_belong_to_stages_not_agent_config(field: str) -> None:
    """Isolation and the Arena endpoint are properties of a stage, so agent configuration rejects them."""
    with pytest.raises(ValidationError, match=f"{field}\n  Extra inputs are not permitted"):
        ACPSubagentConfig.model_validate({"type": "acp", "command": "agent", field: True})


def test_arena_mcp_accepts_only_known_endpoints() -> None:
    """Configuration can name only an Arena MCP endpoint that exists."""
    with pytest.raises(ValidationError, match="arena_mcp"):
        ACPSubagentConfig.model_validate({"type": "acp", "command": "agent", "isolated": True, "arena_mcp": "mcp"})


@pytest.mark.parametrize(
    ("section", "value"),
    [
        ("judge", {"model": {"url": "http://localhost:11434/v1", "name": "judge-model"}}),
        ("evaluation", {"runner": ["bash", "evaluation/run.sh"]}),
    ],
)
def test_removed_root_sections_are_rejected(section: str, value: dict[str, object]) -> None:
    """The root judge and evaluation sections moved under subagents without a compatibility path."""
    with pytest.raises(ValidationError, match=section):
        InventoryAgentConfig.model_validate({section: value, "subagents": {"developer": {"type": "codex"}}})


def test_subagents_config_rejects_removed_developer_description() -> None:
    """Subagent descriptions are fixed per stage entry."""
    with pytest.raises(ValidationError, match="developer_description"):
        SubagentsConfig.model_validate({"developer": {"type": "codex"}, "developer_description": "Custom."})


@pytest.mark.parametrize("backend", ["aiq", "disabled"])
def test_subagents_config_rejects_removed_researcher(backend: str) -> None:
    """Old researcher configuration is rejected instead of silently enabling a stage."""
    with pytest.raises(ValidationError, match="researcher"):
        SubagentsConfig.model_validate({"developer": {"type": "codex"}, "researcher": {"type": backend}})


def test_subagents_config_rejects_disabled_developer() -> None:
    """The developer role cannot use the disabled backend marker."""
    with pytest.raises(ValidationError, match="developer"):
        SubagentsConfig.model_validate({"developer": {"type": "disabled"}})


def test_codex_subagent_config_provides_acp_defaults() -> None:
    """Codex configuration provides an opinionated ACP adapter preset."""
    config = CodexSubagentConfig(model="gpt-5.4")

    assert config.type == "codex"
    assert config.command == "codex-acp"
    assert config.args == []
    assert config.env == ["OPENAI_API_KEY"]
    assert config.model == "gpt-5.4"
    assert config.model_config_id == "model"
    assert config.session_mode == "agent"
    assert config.permission_policy == "ask"
    assert config.resumable is True


def test_claude_code_subagent_config_provides_acp_defaults() -> None:
    """Claude Code configuration provides an opinionated ACP adapter preset."""
    config = ClaudeCodeSubagentConfig(model="claude-opus-4-6")

    assert config.type == "claude-code"
    assert config.command == "claude-agent-acp"
    assert config.args == []
    assert config.env == ["ANTHROPIC_API_KEY"]
    assert config.model == "claude-opus-4-6"
    assert config.model_config_id == "model"
    assert config.session_mode == "auto"
    assert config.permission_policy == "ask"
    assert config.resumable is True


def test_custom_acp_subagent_defaults_to_allow_once_permissions() -> None:
    """Custom ACP configurations retain their permissive compatibility default."""
    config = ACPSubagentConfig(type="acp", command="custom-acp")

    assert config.permission_policy == "allow_once"


def test_acp_subagent_config_can_disable_thread_resume() -> None:
    """ACP configurations may explicitly disable thread resumption."""
    config = ACPSubagentConfig(type="acp", command="custom-acp", resumable=False)

    assert config.resumable is False


def test_opinionated_subagent_config_has_static_thread_resume() -> None:
    """Opinionated ACP configurations expose fixed thread-resume support."""
    config = CodexSubagentConfig()

    assert config.resumable is True
    assert "resumable" not in CodexSubagentConfig.model_fields
    assert "resumable" not in config.model_dump()
    with pytest.raises(ValidationError, match="resumable"):
        CodexSubagentConfig(resumable=False)


@pytest.mark.parametrize(
    ("config_type", "override"),
    [
        (CodexSubagentConfig, {"command": "npx"}),
        (CodexSubagentConfig, {"args": ["other-adapter"]}),
        (CodexSubagentConfig, {"setup_command": "echo other"}),
        (ClaudeCodeSubagentConfig, {"setup_command": None}),
        (CodexSubagentConfig, {"session_mode": "read-only"}),
        (CodexSubagentConfig, {"session_mode": None}),
        (ClaudeCodeSubagentConfig, {"env": ["OTHER_API_KEY"]}),
        (ClaudeCodeSubagentConfig, {"model_config_id": "other-model"}),
        (ClaudeCodeSubagentConfig, {"session_mode": "acceptEdits"}),
        (ClaudeCodeSubagentConfig, {"session_mode": None}),
    ],
)
def test_opinionated_subagent_config_rejects_default_overrides(
    config_type: type[CodexSubagentConfig] | type[ClaudeCodeSubagentConfig],
    override: dict[str, str | list[str] | None],
) -> None:
    """Opinionated ACP presets reject overridden launch settings."""
    with pytest.raises(ValidationError, match="subagent preset does not allow overriding"):
        config_type(**override)


def test_opinionated_subagent_config_error_recommends_equivalent_custom_acp_block() -> None:
    """Preset override errors provide a copyable generic ACP configuration."""
    with pytest.raises(ValidationError) as exc_info:
        CodexSubagentConfig(
            args=["@zed-industries/codex-acp@latest"],
            model="gpt-5.6-terra",
        )

    message = str(exc_info.value)
    assert "the 'codex' subagent preset does not allow overriding: args" in message
    assert "replace that subagent block with:" in message
    assert "type: acp" in message
    assert "command: codex-acp" in message
    assert "- '@zed-industries/codex-acp@latest'" in message
    assert "- OPENAI_API_KEY" in message
    assert "model: gpt-5.6-terra" in message
    assert "session_mode: agent" in message
    assert "permission_policy: ask" in message


def test_inventory_arena_config_parses_codex_subagent_type(tmp_path: Path) -> None:
    """Inventory Agent configuration recognizes the built-in Codex discriminator."""
    path = tmp_path / "config.yaml"
    path.write_text(
        """
subagents:
  developer:
    type: codex
    model: gpt-5.4
""".lstrip(),
        encoding="utf-8",
    )

    config = InventoryAgentConfig.from_yaml_file(path)

    assert isinstance(config.subagents.developer, CodexSubagentConfig)
    assert config.subagents.developer.model == "gpt-5.4"
    assert config.subagents.evaluator.runner == ["bash", "evaluation/run.sh"]


def test_evaluation_config_preserves_explicit_runner_arguments() -> None:
    """Runner configuration keeps argument boundaries without shell parsing."""
    runner = ["bash", "scripts/site runner.sh", "--partition=gpu;literal"]

    parsed = EvaluationConfig.model_validate({"runner": runner})

    assert parsed.runner == runner


def test_inventory_arena_config_loads_custom_evaluation_runner(tmp_path: Path) -> None:
    """A site runner is selectable through the public YAML configuration."""
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump({
            "subagents": {
                "developer": {"type": "codex"},
                "evaluator": {"runner": ["bash", "scripts/cluster.sh", "--partition=gpu"]},
            },
        }),
        encoding="utf-8",
    )

    parsed = InventoryAgentConfig.from_yaml_file(path)

    assert parsed.subagents.evaluator.type == "process"
    assert parsed.subagents.evaluator.runner == ["bash", "scripts/cluster.sh", "--partition=gpu"]


@pytest.mark.parametrize("runner", [[], "bash script.sh", [""], ["bash", "  "], ["bash", "bad\0path"], [7]])
def test_evaluation_config_rejects_invalid_runner_arguments(runner: object) -> None:
    """Malformed commands fail configuration validation before job dispatch."""
    with pytest.raises(ValidationError):
        EvaluationConfig.model_validate({"runner": runner})


def test_inventory_arena_config_parses_claude_code_subagent_type(tmp_path: Path) -> None:
    """Inventory Agent configuration recognizes the built-in Claude Code discriminator."""
    path = tmp_path / "config.yaml"
    path.write_text(
        """
subagents:
  developer:
    type: claude-code
    model: claude-opus-4-6
""".lstrip(),
        encoding="utf-8",
    )

    config = InventoryAgentConfig.from_yaml_file(path)

    assert isinstance(config.subagents.developer, ClaudeCodeSubagentConfig)
    assert config.subagents.developer.model == "claude-opus-4-6"


def test_inventory_arena_config_requires_subagents() -> None:
    """InventoryAgentConfig requires the subagent section and developer backend."""
    with pytest.raises(ValidationError, match="subagents"):
        InventoryAgentConfig.model_validate({})
    with pytest.raises(ValidationError, match="developer"):
        InventoryAgentConfig.model_validate({"subagents": {}})


def test_subagents_config_validates_max_concurrent() -> None:
    """SubagentsConfig requires at least one active subagent slot."""
    with pytest.raises(ValidationError, match="max_concurrent"):
        InventoryAgentConfig.model_validate(
            {
                "subagents": {
                    "max_concurrent": 0,
                    "developer": {"type": "acp", "command": "npx"},
                },
            }
        )


def test_subagent_config_requires_backend_fields() -> None:
    """Subagent specs require the field needed by their backend type."""
    with pytest.raises(ValidationError, match="command"):
        InventoryAgentConfig.model_validate(
            {
                "subagents": {
                    "developer": {"type": "acp"},
                },
            }
        )


def test_inventory_arena_config_requires_existing_yaml(tmp_path: Path) -> None:
    """InventoryAgentConfig raises when the YAML file does not exist."""
    with pytest.raises(FileNotFoundError):
        InventoryAgentConfig.from_yaml_file(tmp_path / "missing.yaml")


def test_inventory_arena_config_reports_malformed_yaml_with_path(tmp_path: Path) -> None:
    """InventoryAgentConfig identifies malformed YAML and its source file."""
    path = tmp_path / "config.yaml"
    path.write_text("model: [\n", encoding="utf-8")

    with pytest.raises(InventoryAgentConfigError, match=f"Invalid YAML in Inventory Agent config file {path}"):
        InventoryAgentConfig.from_yaml_file(path)


def test_inventory_arena_config_reports_schema_errors_with_path(tmp_path: Path) -> None:
    """InventoryAgentConfig identifies schema failures and their source file."""
    path = tmp_path / "config.yaml"
    path.write_text("model: {}\n", encoding="utf-8")

    with pytest.raises(InventoryAgentConfigError, match=f"Invalid Inventory Agent config file {path}"):
        InventoryAgentConfig.from_yaml_file(path)


def test_inventory_arena_config_reports_read_errors_with_path(tmp_path: Path) -> None:
    """InventoryAgentConfig identifies files that cannot be read."""
    path = tmp_path / "config.yaml"
    path.mkdir()

    with pytest.raises(InventoryAgentConfigError, match=f"Unable to read Inventory Agent config file {path}"):
        InventoryAgentConfig.from_yaml_file(path)


@pytest.mark.parametrize(
    ("experiments", "expected"),
    [
        ({}, "mean_total_cost"),
        ({"metric_catalog": {}}, "mean_total_cost"),
        ({"metric_catalog": {"metrics": []}}, None),
        (
            {
                "metric_catalog": {
                    "metrics": [
                        {
                            "key": "reward",
                            "label": "Reward",
                            "format": "number",
                            "direction": "maximize",
                            "display_order": 0,
                            "leaderboard_priority": 1,
                        }
                    ]
                }
            },
            "reward",
        ),
    ],
)
def test_config_loads_metric_catalog(
    tmp_path: Path,
    experiments: dict[str, object],
    expected: str | None,
) -> None:
    """Configuration loads default, empty, and custom metric catalogs."""
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "subagents": {"developer": {"type": "codex"}},
                "experiments": experiments,
            }
        ),
        encoding="utf-8",
    )

    metrics = InventoryAgentConfig.from_yaml_file(path).experiments.metric_catalog.metrics

    assert (metrics[0].key if metrics else None) == expected


def test_config_rejects_invalid_metric_catalog_on_load(tmp_path: Path) -> None:
    """Configuration rejects a nonempty catalog without a primary metric."""
    path = tmp_path / "config.yaml"
    path.write_text(
        "subagents: {developer: {type: codex}}\n"
        "experiments:\n  metric_catalog:\n"
        "    metrics:\n      - {key: reward, label: Reward, format: number, "
        "direction: maximize, display_order: 0}\n",
        encoding="utf-8",
    )
    with pytest.raises(InventoryAgentConfigError, match="priority-1"):
        InventoryAgentConfig.from_yaml_file(path)
