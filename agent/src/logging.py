"""Configure file logging for Inventory Agent processes."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path
from typing import Literal

from .config import LOG_DIR, LoggingConfig

LoggingRole = Literal["arena", "assistant"]
_ARENA_LOG = LOG_DIR / "arena.log"
_ASSISTANT_LOG = LOG_DIR / "assistant.log"
_UVICORN_LOG = LOG_DIR / "api.log"
_UVICORN_ERROR_LOG = LOG_DIR / "api.error.log"
_UVICORN_ACCESS_LOG = LOG_DIR / "api.access.log"
_CONFIGURED_LOGGERS = (
    "inventory_agent",
    "py.warnings",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
)


def application_log_path(role: LoggingRole = "assistant") -> Path:
    """Return the application log used by one process role."""
    return _ARENA_LOG if role == "arena" else _ASSISTANT_LOG


def configure_logging(
    config: LoggingConfig | None = None,
    *,
    role: LoggingRole = "assistant",
) -> None:
    """Route application and Uvicorn logs to their configured files."""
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
                "assistant": {
                    **handler_defaults,
                    "formatter": "default",
                    "filename": str(application_log_path(role)),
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
                "inventory_agent": {
                    "handlers": ["assistant"],
                    "level": "INFO",
                    "propagate": False,
                },
                "py.warnings": {"handlers": ["assistant"], "level": "WARNING", "propagate": False},
                "uvicorn": {"handlers": ["uvicorn"], "level": "INFO", "propagate": False},
                "uvicorn.error": {"handlers": ["uvicorn_error"], "level": "INFO", "propagate": False},
                "uvicorn.access": {"handlers": ["uvicorn_access"], "level": "INFO", "propagate": False},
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
