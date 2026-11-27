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
    SandboxConfig,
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
    }
    assert config.backend_descriptions() == SUBAGENT_DESCRIPTIONS
    assert set(SUBAGENT_DESCRIPTIONS) == {"developer", "evaluator", "judge"}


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


@pytest.mark.parametrize("entry", ["developer", "judge"])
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


def test_arena_mcp_requires_isolated_sessions() -> None:
    """A per-run credential can only be added to a session that belongs to one run."""
    with pytest.raises(ValidationError, match="arena_mcp requires an isolated session"):
        SessionOptions(arena_mcp="judge")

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
    assert config.command == "npx"
    assert config.args == ["-y", "@agentclientprotocol/codex-acp@latest"]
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
    assert config.command == "npx"
    assert config.args == ["-y", "@agentclientprotocol/claude-agent-acp@latest"]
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
        (CodexSubagentConfig, {"command": "codex-acp"}),
        (CodexSubagentConfig, {"args": ["other-adapter"]}),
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
    assert "command: npx" in message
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


_DEVELOPER_ACP = {"developer": {"type": "acp", "command": "npx"}}


def test_openshell_and_sandbox_default_to_absent() -> None:
    """Configurations without the OpenShell keys keep running agents on the host."""
    config = InventoryAgentConfig.model_validate({"subagents": _DEVELOPER_ACP})

    assert config.openshell is None
    assert config.sandbox is None


def test_default_config_template_names_the_openshell_switch() -> None:
    """The generated configuration sets openshell to auto and stays valid."""
    from inventory_arena.cli import editors

    assert "openshell: auto" in editors._DEFAULT_CONFIG.splitlines()
    config = InventoryAgentConfig.model_validate(yaml.safe_load(editors._DEFAULT_CONFIG))

    assert config.openshell == "auto"


@pytest.mark.parametrize("value", [True, False, "auto", None])
def test_openshell_accepts_switch_values(value: bool | str | None) -> None:
    """The openshell switch accepts true, false, auto, and an omitted value."""
    config = InventoryAgentConfig.model_validate({"openshell": value, "subagents": _DEVELOPER_ACP})

    assert config.openshell == value


@pytest.mark.parametrize("value", ["true", "false", "yes", "on", "AUTO", "", 1, 0, "enabled"])
def test_openshell_rejects_other_values(value: object) -> None:
    """Strings other than auto and integers are not valid openshell settings."""
    with pytest.raises(ValidationError, match="openshell"):
        InventoryAgentConfig.model_validate({"openshell": value, "subagents": _DEVELOPER_ACP})


def test_sandbox_section_loads_documented_shape() -> None:
    """A complete sandbox section keeps each documented field."""
    config = InventoryAgentConfig.model_validate({
        "openshell": "auto",
        "sandbox": {
            "image": "registry.example.com/arena/agent@sha256:" + "a" * 64,
            "providers": ["arena-model"],
            "gpus": 2,
            "gateway": "openshell",
            "listener_host": "172.17.0.1",
            "listener_port": 8765,
        },
        "subagents": _DEVELOPER_ACP,
    })

    assert config.sandbox == SandboxConfig(
        image="registry.example.com/arena/agent@sha256:" + "a" * 64,
        providers=["arena-model"],
        gpus=2,
        gateway="openshell",
        listener_host="172.17.0.1",
        listener_port=8765,
    )


def test_sandbox_config_defaults() -> None:
    """An empty sandbox section has no image, no providers, all GPUs, and auto listener settings."""
    sandbox = SandboxConfig()

    assert sandbox.image is None
    assert sandbox.providers == []
    assert sandbox.gpus == "all"
    assert sandbox.gateway is None
    assert sandbox.listener_host == "auto"
    assert sandbox.listener_port == 0


@pytest.mark.parametrize("gpus", ["all", "none", 1, 64])
def test_sandbox_gpus_accepts_all_none_and_counts(gpus: str | int) -> None:
    """GPU selection is all, none, or an integer count from 1 to 64."""
    assert SandboxConfig(gpus=gpus).gpus == gpus


@pytest.mark.parametrize("gpus", ["some", "ALL", "", 0, 65, -1, True, "4", 2.0])
def test_sandbox_gpus_rejects_other_values(gpus: object) -> None:
    """GPU selection rejects unknown names, out-of-range counts, booleans, and strings."""
    with pytest.raises(ValidationError, match="gpus"):
        SandboxConfig(gpus=gpus)


@pytest.mark.parametrize("port", [0, 1, 65535])
def test_sandbox_listener_port_accepts_tcp_range(port: int) -> None:
    """The listener port accepts 0 and every TCP port number."""
    assert SandboxConfig(listener_port=port).listener_port == port


@pytest.mark.parametrize("port", [-1, 65536, "8080", None])
def test_sandbox_listener_port_rejects_out_of_range_values(port: object) -> None:
    """The listener port rejects numbers outside 0 to 65535 and non-integers."""
    with pytest.raises(ValidationError, match="listener_port"):
        SandboxConfig(listener_port=port)


@pytest.mark.parametrize("host", ["auto", "127.0.0.1", "172.17.0.1"])
def test_sandbox_listener_host_accepts_auto_or_ipv4(host: str) -> None:
    """The listener host is auto or an IPv4 address literal."""
    assert SandboxConfig(listener_host=host).listener_host == host


@pytest.mark.parametrize("host", ["localhost", "::1", "999.1.1.1", "", "10.0.0", "host.openshell.internal"])
def test_sandbox_listener_host_rejects_other_values(host: str) -> None:
    """Hostnames, IPv6 literals, and malformed IPv4 addresses are rejected."""
    with pytest.raises(ValidationError, match="listener_host"):
        SandboxConfig(listener_host=host)


@pytest.mark.parametrize(
    ("field", "value"),
    [("image", ""), ("image", "  "), ("image", "registry/agent latest"), ("gateway", ""), ("gateway", "a b")],
)
def test_sandbox_image_and_gateway_must_be_single_tokens(field: str, value: str) -> None:
    """Image and gateway names are nonblank references without whitespace."""
    with pytest.raises(ValidationError, match=field):
        SandboxConfig.model_validate({field: value})


@pytest.mark.parametrize("providers", [[""], [" "], ["arena model"], ["arena-model", ""]])
def test_sandbox_providers_must_be_nonblank_names(providers: list[str]) -> None:
    """Each provider name is nonblank and has no whitespace."""
    with pytest.raises(ValidationError, match="provider names"):
        SandboxConfig(providers=providers)


def test_sandbox_config_rejects_unknown_fields() -> None:
    """The sandbox section rejects keys outside its documented shape."""
    with pytest.raises(ValidationError, match="network"):
        SandboxConfig.model_validate({"network": "host"})
    with pytest.raises(ValidationError, match="extra"):
        InventoryAgentConfig.model_validate({
            "sandbox": {"image": "agent:latest", "extra": True},
            "subagents": _DEVELOPER_ACP,
        })


def test_sandbox_config_is_frozen() -> None:
    """Sandbox settings are immutable once loaded."""
    sandbox = SandboxConfig(image="agent:latest")

    with pytest.raises(ValidationError):
        sandbox.image = "other:latest"  # pyright: ignore[reportAttributeAccessIssue]


def test_codex_and_claude_presets_name_their_container_paths() -> None:
    """Each preset fixes its state directory and the variable its adapter reads it from."""
    assert CodexSubagentConfig().container_path == "/arena/state/codex"
    assert CodexSubagentConfig.state_env_var == "CODEX_HOME"
    assert ClaudeCodeSubagentConfig().container_path == "/arena/state/claude"
    assert ClaudeCodeSubagentConfig.state_env_var == "CLAUDE_CONFIG_DIR"


@pytest.mark.parametrize(
    ("config_type", "path"),
    [(CodexSubagentConfig, "/elsewhere/codex"), (ClaudeCodeSubagentConfig, "/arena/state/other")],
)
def test_preset_rejects_overridden_container_path(
    config_type: type[CodexSubagentConfig] | type[ClaudeCodeSubagentConfig], path: str
) -> None:
    """A preset's container path is locked like its launch settings."""
    with pytest.raises(ValidationError, match="does not allow overriding: container_path"):
        config_type(container_path=path)


def test_preset_accepts_its_own_container_path_explicitly() -> None:
    """Restating a preset's fixed container path is not an override."""
    assert CodexSubagentConfig(container_path="/arena/state/codex").container_path == "/arena/state/codex"


def test_custom_acp_may_leave_container_path_unset() -> None:
    """Custom ACP entries without a container path stay valid for host runs."""
    config = ACPSubagentConfig(type="acp", command="custom-acp")

    assert config.container_path is None


@pytest.mark.parametrize(
    "path",
    ["/arena/state/custom", "/opt/adapter-state/"],
)
def test_custom_acp_accepts_absolute_container_paths(path: str) -> None:
    """Custom ACP entries may name any absolute container path."""
    assert ACPSubagentConfig(type="acp", command="custom-acp", container_path=path).container_path == path


@pytest.mark.parametrize(
    "path",
    ["relative/state", "", " ", "/arena/../etc", "../state", "/arena/state/..", "/arena/\0x"],
)
def test_container_path_rejects_relative_or_parent_paths(path: str) -> None:
    """Container paths are absolute POSIX paths without parent-directory segments."""
    with pytest.raises(ValidationError, match="container_path"):
        ACPSubagentConfig(type="acp", command="custom-acp", container_path=path)


def test_container_path_validation_applies_through_the_subagents_section() -> None:
    """Invalid container paths fail the whole configuration load."""
    with pytest.raises(ValidationError, match="container_path"):
        InventoryAgentConfig.model_validate({
            "subagents": {
                "developer": {"type": "acp", "command": "npx", "container_path": "state"},
            },
        })

