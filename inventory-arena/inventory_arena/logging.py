# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure file and stdout logging for Inventory Agent processes."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path

from .config import LOG_DIR, LoggingConfig

_APPLICATION_LOG = LOG_DIR / "arena.log"
_UVICORN_LOG = LOG_DIR / "api.log"
_UVICORN_ERROR_LOG = LOG_DIR / "api.error.log"
_UVICORN_ACCESS_LOG = LOG_DIR / "api.access.log"
_CONFIGURED_LOGGERS = (
    "inventory_arena",
    "py.warnings",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
)


def application_log_path() -> Path:
    """Return the application log path."""
    return _APPLICATION_LOG


def configure_logging(
    config: LoggingConfig | None = None,
) -> None:
    """Route application and Uvicorn logs to files and stdout."""
    config = config or LoggingConfig()
    handler_defaults = {
        "class": "concurrent_log_handler.ConcurrentRotatingFileHandler",
        "maxBytes": config.max_bytes,
        "backupCount": config.backup_count,
        "encoding": "utf-8",
    }
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(asctime)s %(levelname)s %(name)s: %(message)s",
                },
                "access": {
                    "()": "uvicorn.logging.AccessFormatter",
                    "fmt": '%(asctime)s %(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
                    "use_colors": False,
                },
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "stream": "ext://sys.stdout",
                },
                "console_access": {
                    "class": "logging.StreamHandler",
                    "formatter": "access",
                    "stream": "ext://sys.stdout",
                },
                "application": {
                    **handler_defaults,
                    "formatter": "default",
                    "filename": str(application_log_path()),
                },
                "uvicorn": {
                    **handler_defaults,
                    "formatter": "default",
                    "filename": str(_UVICORN_LOG),
                },
                "uvicorn_error": {
                    **handler_defaults,
                    "formatter": "default",
                    "filename": str(_UVICORN_ERROR_LOG),
                },
                "uvicorn_access": {
                    **handler_defaults,
                    "formatter": "access",
                    "filename": str(_UVICORN_ACCESS_LOG),
                },
            },
            "loggers": {
                "inventory_arena": {
                    "handlers": ["application", "console"],
                    "level": "INFO",
                    "propagate": False,
                },
                "py.warnings": {"handlers": ["application", "console"], "level": "WARNING", "propagate": False},
                "uvicorn": {"handlers": ["uvicorn", "console"], "level": "INFO", "propagate": False},
                "uvicorn.error": {"handlers": ["uvicorn_error", "console"], "level": "INFO", "propagate": False},
                "uvicorn.access": {
                    "handlers": ["uvicorn_access", "console_access"],
                    "level": "INFO",
                    "propagate": False,
                },
            },
        }
    )
    logging.captureWarnings(True)


def shutdown_logging() -> None:
    """Flush, detach, and close application-owned logging handlers."""
    logging.captureWarnings(False)
    handlers: set[logging.Handler] = set()
    for logger_name in _CONFIGURED_LOGGERS:
        logger = logging.getLogger(logger_name)
        handlers.update(logger.handlers)
        logger.handlers.clear()
        logger.setLevel(logging.NOTSET)
        logger.propagate = True
    for handler in handlers:
        handler.flush()
        handler.close()
