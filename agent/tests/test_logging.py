"""Tests for assistant process logging configuration."""

from __future__ import annotations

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
    assert config["root"] == {"handlers": ["assistant"], "level": "INFO"}
    assert all(logger["propagate"] is False for logger in loggers.values())
