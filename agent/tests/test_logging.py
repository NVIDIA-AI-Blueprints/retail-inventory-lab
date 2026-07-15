"""Tests for assistant process logging configuration."""

from __future__ import annotations

import logging

from inventory_lab_assistant import logging as assistant_logging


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
    assert all(handler["class"] == "logging.FileHandler" for handler in handlers.values())
    assert all("stream" not in handler for handler in handlers.values())
    assert str(handlers["assistant"]["filename"]).endswith("logs/assistant.log")
    assert str(handlers["uvicorn"]["filename"]).endswith("logs/api.log")
    assert str(handlers["uvicorn_error"]["filename"]).endswith("logs/api.error.log")
    assert str(handlers["uvicorn_access"]["filename"]).endswith("logs/api.access.log")
    assert "root" not in config
    assert loggers["inventory_lab_assistant"]["handlers"] == ["assistant"]
    assert all(logger["propagate"] is False for logger in loggers.values())


def test_logging_writes_once_when_configured_repeatedly(tmp_path, monkeypatch) -> None:
    """Repeated configuration replaces handlers instead of duplicating records."""
    assistant_log = tmp_path / "assistant.log"
    monkeypatch.setattr(assistant_logging, "_ASSISTANT_LOG", assistant_log)
    monkeypatch.setattr(assistant_logging, "_UVICORN_LOG", tmp_path / "api.log")
    monkeypatch.setattr(assistant_logging, "_UVICORN_ERROR_LOG", tmp_path / "api.error.log")
    monkeypatch.setattr(assistant_logging, "_UVICORN_ACCESS_LOG", tmp_path / "api.access.log")

    assistant_logging.configure_logging()
    assistant_logging.configure_logging()
    logger = logging.getLogger("inventory_lab_assistant.test")
    logger.info("lifecycle event")
    assistant_logging.shutdown_logging()

    contents = assistant_log.read_text(encoding="utf-8")
    assert contents.count("INFO inventory_lab_assistant.test: lifecycle event") == 1
    assert logging.getLogger("inventory_lab_assistant").handlers == []
