"""Tests for assistant process logging configuration."""

from __future__ import annotations

import logging
import os
import subprocess
import sys

from inventory_agent import logging as assistant_logging


def test_logging_routes_root_and_uvicorn_loggers_to_files(monkeypatch) -> None:
    """Logging configuration keeps ACP stdout free of log records."""
    configurations: list[dict[str, object]] = []
    monkeypatch.setattr(assistant_logging.logging.config, "dictConfig", configurations.append)
    monkeypatch.setattr(assistant_logging.logging, "captureWarnings", lambda _: None)

    assistant_logging.configure_logging()

    config = configurations[0]
    handlers = config["handlers"]
    loggers = config["loggers"]
    assert isinstance(handlers, dict)
    assert isinstance(loggers, dict)
    assert all(
        handler["class"] == "concurrent_log_handler.ConcurrentRotatingFileHandler"
        for handler in handlers.values()
    )
    assert all(handler["maxBytes"] == 10 * 1024 * 1024 for handler in handlers.values())
    assert all(handler["backupCount"] == 5 for handler in handlers.values())
    assert all("stream" not in handler for handler in handlers.values())
    assert str(handlers["assistant"]["filename"]).endswith("logs/assistant.log")
    assert str(handlers["uvicorn"]["filename"]).endswith("logs/api.log")
    assert str(handlers["uvicorn_error"]["filename"]).endswith("logs/api.error.log")
    assert str(handlers["uvicorn_access"]["filename"]).endswith("logs/api.access.log")
    assert "root" not in config
    assert loggers["inventory_agent"]["handlers"] == ["assistant"]
    assert all(logger["propagate"] is False for logger in loggers.values())


def test_arena_logging_uses_its_own_application_log(monkeypatch) -> None:
    """Arena can separate its application records from assistant records."""
    configurations: list[dict[str, object]] = []
    monkeypatch.setattr(assistant_logging.logging.config, "dictConfig", configurations.append)
    monkeypatch.setattr(assistant_logging.logging, "captureWarnings", lambda _: None)

    assistant_logging.configure_logging(role="arena")

    handlers = configurations[0]["handlers"]
    assert isinstance(handlers, dict)
    assert str(handlers["assistant"]["filename"]).endswith("logs/arena.log")


def test_logging_writes_once_when_configured_repeatedly(tmp_path, monkeypatch) -> None:
    """Repeated configuration replaces handlers instead of duplicating records."""
    assistant_log = tmp_path / "assistant.log"
    monkeypatch.setattr(assistant_logging, "_ASSISTANT_LOG", assistant_log)
    monkeypatch.setattr(assistant_logging, "_UVICORN_LOG", tmp_path / "api.log")
    monkeypatch.setattr(assistant_logging, "_UVICORN_ERROR_LOG", tmp_path / "api.error.log")
    monkeypatch.setattr(assistant_logging, "_UVICORN_ACCESS_LOG", tmp_path / "api.access.log")

    assistant_logging.configure_logging()
    assistant_logging.configure_logging()
    logger = logging.getLogger("inventory_agent.test")
    logger.info("lifecycle event")
    assistant_logging.shutdown_logging()

    contents = assistant_log.read_text(encoding="utf-8")
    assert contents.count("INFO inventory_agent.test: lifecycle event") == 1
    assert logging.getLogger("inventory_agent").handlers == []


def test_concurrent_log_handler_bounds_multi_process_output(tmp_path) -> None:
    """Multiple writers share bounded rollover files without corruption errors."""
    log_path = tmp_path / "shared.log"
    program = """
import logging
import os
from concurrent_log_handler import ConcurrentRotatingFileHandler

handler = ConcurrentRotatingFileHandler(os.environ["TEST_LOG"], maxBytes=1024, backupCount=2, encoding="utf-8")
logger = logging.getLogger(os.environ["TEST_WRITER"])
logger.addHandler(handler)
logger.setLevel(logging.INFO)
for index in range(200):
    logger.info("record %s %s", index, "x" * 80)
handler.close()
"""
    processes: list[subprocess.Popen[str]] = []
    for writer in ("one", "two"):
        env = dict(os.environ)
        env.update({"TEST_LOG": str(log_path), "TEST_WRITER": writer})
        processes.append(
            subprocess.Popen(
                [sys.executable, "-c", program],
                env=env,
                stderr=subprocess.PIPE,
                text=True,
            )
        )

    for process in processes:
        _stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, stderr
    logs = sorted(tmp_path.glob("shared.log*"))
    assert log_path in logs
    assert len(logs) <= 4  # active log, two backups, and the handler lock file
