# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Inventory Agent logging configuration."""

from __future__ import annotations

import logging
import os
import subprocess
import sys

from inventory_arena import logging as inventory_logging


def test_logging_routes_application_and_uvicorn_loggers_to_files_and_stdout(monkeypatch) -> None:
    """Logging configuration routes records to bounded files and stdout."""
    configurations: list[dict[str, object]] = []
    monkeypatch.setattr(inventory_logging.logging.config, "dictConfig", configurations.append)
    monkeypatch.setattr(inventory_logging.logging, "captureWarnings", lambda _: None)

    inventory_logging.configure_logging()

    config = configurations[0]
    handlers = config["handlers"]
    loggers = config["loggers"]
    assert isinstance(handlers, dict)
    assert isinstance(loggers, dict)
    file_handlers = {name: handler for name, handler in handlers.items() if name not in {"console", "console_access"}}
    assert all(
        handler["class"] == "concurrent_log_handler.ConcurrentRotatingFileHandler"
        for handler in file_handlers.values()
    )
    assert all(handler["maxBytes"] == 10 * 1024 * 1024 for handler in file_handlers.values())
    assert all(handler["backupCount"] == 5 for handler in file_handlers.values())
    assert all("stream" not in handler for handler in file_handlers.values())
    assert handlers["console"] == {
        "class": "logging.StreamHandler",
        "formatter": "default",
        "stream": "ext://sys.stdout",
    }
    assert handlers["console_access"]["stream"] == "ext://sys.stdout"
    assert handlers["console_access"]["formatter"] == "access"
    assert str(handlers["application"]["filename"]).endswith("logs/arena.log")
    assert str(handlers["uvicorn"]["filename"]).endswith("logs/api.log")
    assert str(handlers["uvicorn_error"]["filename"]).endswith("logs/api.error.log")
    assert str(handlers["uvicorn_access"]["filename"]).endswith("logs/api.access.log")
    assert "root" not in config
    assert loggers["inventory_arena"]["handlers"] == ["application", "console"]
    assert loggers["uvicorn.access"]["handlers"] == ["uvicorn_access", "console_access"]
    assert all(any(handler.startswith("console") for handler in logger["handlers"]) for logger in loggers.values())
    assert all(logger["propagate"] is False for logger in loggers.values())


def test_logging_writes_once_when_configured_repeatedly(tmp_path, monkeypatch, capsys) -> None:
    """Repeated configuration writes once to the file and stdout."""
    application_log = tmp_path / "arena.log"
    monkeypatch.setattr(inventory_logging, "_APPLICATION_LOG", application_log)
    monkeypatch.setattr(inventory_logging, "_UVICORN_LOG", tmp_path / "api.log")
    monkeypatch.setattr(inventory_logging, "_UVICORN_ERROR_LOG", tmp_path / "api.error.log")
    monkeypatch.setattr(inventory_logging, "_UVICORN_ACCESS_LOG", tmp_path / "api.access.log")

    inventory_logging.configure_logging()
    inventory_logging.configure_logging()
    logger = logging.getLogger("inventory_arena.test")
    logger.info("lifecycle event")
    inventory_logging.shutdown_logging()

    contents = application_log.read_text(encoding="utf-8")
    assert contents.count("INFO inventory_arena.test: lifecycle event") == 1
    assert capsys.readouterr().out.count("INFO inventory_arena.test: lifecycle event") == 1
    assert logging.getLogger("inventory_arena").handlers == []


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
