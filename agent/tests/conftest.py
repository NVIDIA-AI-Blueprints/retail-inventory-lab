"""Shared test environment for the inventory-lab assistant package."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_AGENT_TEST_ROOT = Path(tempfile.mkdtemp(prefix="inventory-lab-assistant-tests-"))
_AGENT_CONFIG = _AGENT_TEST_ROOT / "config.yaml"
_AGENT_CONFIG.write_text(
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

os.environ["AGENT_ROOT"] = str(_AGENT_TEST_ROOT)
os.environ["AGENT_CONFIG"] = str(_AGENT_CONFIG)
os.environ["AGENT_ENV_FILE"] = str(_AGENT_TEST_ROOT / ".env")
os.environ["AGENT_CHECKPOINTS_DB"] = str(_AGENT_TEST_ROOT / "checkpoints.db")
os.environ["AGENT_CHAT_HISTORY"] = str(_AGENT_TEST_ROOT / "chat_history")


def pytest_sessionfinish() -> None:
    """Remove the temporary agent test root."""
    shutil.rmtree(_AGENT_TEST_ROOT, ignore_errors=True)
