"""Configure file logging for Inventory Lab Assistant processes."""

from __future__ import annotations

import logging
import logging.config

from .config import LOG_DIR

_ASSISTANT_LOG = LOG_DIR / "assistant.log"
_UVICORN_LOG = LOG_DIR / "api.log"
_UVICORN_ERROR_LOG = LOG_DIR / "api.error.log"
_UVICORN_ACCESS_LOG = LOG_DIR / "api.access.log"
_CONFIGURED_LOGGERS = (
    "inventory_lab_assistant",
    "py.warnings",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
)


def configure_logging() -> None:
    """Route application and Uvicorn logs to their configured files."""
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
                    "class": "logging.FileHandler",
                    "formatter": "default",
                    "filename": str(_ASSISTANT_LOG),
                    "encoding": "utf-8",
                },
                "uvicorn": {
                    "class": "logging.FileHandler",
                    "formatter": "default",
                    "filename": str(_UVICORN_LOG),
                    "encoding": "utf-8",
                },
                "uvicorn_error": {
                    "class": "logging.FileHandler",
                    "formatter": "default",
                    "filename": str(_UVICORN_ERROR_LOG),
                    "encoding": "utf-8",
                },
                "uvicorn_access": {
                    "class": "logging.FileHandler",
                    "formatter": "access",
                    "filename": str(_UVICORN_ACCESS_LOG),
                    "encoding": "utf-8",
                },
            },
            "loggers": {
                "inventory_lab_assistant": {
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
