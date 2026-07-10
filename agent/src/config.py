"""Load and persist configuration for the inventory-lab policy discovery agent."""

from __future__ import annotations

import os
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr

AGENT_ROOT_DEFAULT = "~/.inventory-lab-agent"
AGENT_ROOT_ENV_VAR = "AGENT_ROOT"
CHECKPOINTS_DB_DEFAULT = "checkpoints.db"
CHECKPOINTS_DB_ENV_VAR = "AGENT_CHECKPOINTS_DB"
CHAT_HISTORY_DEFAULT = "chat_history"
CHAT_HISTORY_ENV_VAR = "AGENT_CHAT_HISTORY"
CONFIG_FILE_DEFAULT = "config.yaml"
CONFIG_FILE_ENV_VAR = "AGENT_CONFIG"
ENV_FILE_DEFAULT = ".env"
ENV_FILE_ENV_VAR = "AGENT_ENV_FILE"
SKILLS_DEFAULT = "skills"
SKILLS_ENV_VAR = "AGENT_SKILLS"

_PathKind = Literal["file", "dir"]


class ModelConfig(BaseModel):
    """OpenAI-compatible model settings for the policy discovery agent."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(
        min_length=1,
        description="Base URL for the OpenAI-compatible chat completion API.",
    )
    name: str = Field(
        min_length=1,
        description="Model identifier to pass to the chat completion API.",
    )
    api_key_var: str | None = Field(
        default=None,
        min_length=1,
        description="Optional Buddy env variable name containing the model API key.",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum number of model request retries.",
    )
    timeout: float = Field(
        default=120,
        gt=0,
        description="Model request timeout in seconds.",
    )

    @property
    def api_key(self) -> SecretStr | None:
        """Return the configured API key from the process environment."""
        if self.api_key_var is None:
            return None
        env_value = os.environ.get(self.api_key_var)
        return SecretStr(env_value) if env_value else None

    @property
    def api_key_never_null(self) -> SecretStr:
        """Return the configured API key from the process environment."""
        return self.api_key or SecretStr("not-set")


class BuddyConfig(BaseModel):
    """Top-level agent configuration."""

    model_config = ConfigDict(extra="forbid")

    model: ModelConfig

    @classmethod
    def from_yaml_file(cls, path: Path) -> BuddyConfig:
        """Load values from a yaml file."""
        path = path.expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Agent config file does not exist: {path}")

        with path.open(encoding="utf-8") as file:
            data: Any = yaml.safe_load(file)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"Agent config must be a YAML mapping: {path}")
        return cls.model_validate(data)

    def to_yaml_file(self, path: Path) -> None:
        """Save values to a yaml file."""
        path = path.expanduser()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                self.model_dump(mode="json"),
                file,
                sort_keys=False,
            )


# Determine the proper agent root
AGENT_ROOT = Path(os.environ.get(AGENT_ROOT_ENV_VAR, AGENT_ROOT_DEFAULT)).expanduser()
AGENT_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)


# Calculate paths to locations in root
def _get_path(default_name: str, env_var: str, kind: _PathKind = "file") -> Path:
    """Return a configured path under the agent root."""
    path = Path(os.environ.get(env_var, str(AGENT_ROOT / default_name))).expanduser()
    parent = path if kind == "dir" else path.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


ENV_FILE = _get_path(ENV_FILE_DEFAULT, ENV_FILE_ENV_VAR, kind="file")
CONFIG_FILE = _get_path(CONFIG_FILE_DEFAULT, CONFIG_FILE_ENV_VAR, kind="file")
CHECKPOINTS_DB = _get_path(CHECKPOINTS_DB_DEFAULT, CHECKPOINTS_DB_ENV_VAR, kind="file")
CHAT_HISTORY = _get_path(CHAT_HISTORY_DEFAULT, CHAT_HISTORY_ENV_VAR, kind="file")
SKILLS = _get_path(SKILLS_DEFAULT, SKILLS_ENV_VAR, kind="dir")


# Load Configuration
CONFIG = BuddyConfig.from_yaml_file(CONFIG_FILE)


# Find Bundled Assets
def _bundled_skills_dir() -> Path:
    """Return the filesystem path to bundled agent skills."""
    skills = files("inventory_lab_agent").joinpath("skills")
    with as_file(skills) as path:
        return path


BUNDLED_SKILLS = _bundled_skills_dir()
