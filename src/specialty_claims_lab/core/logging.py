"""Package-wide logging configuration.

Modules call :func:`get_logger(__name__)`; applications call :func:`configure_logging` once.
Library code never configures the root logger itself.
"""

from __future__ import annotations

import logging
import os

_LOGGER_NAME = "specialty_claims_lab"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: str | int | None = None) -> None:
    """Configure the package logger (idempotent). Level defaults to ``$SCL_LOG_LEVEL`` or INFO."""
    level = level or os.environ.get("SCL_LOG_LEVEL", "INFO")
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    if not any(getattr(h, "_scl", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler._scl = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of the package logger."""
    if not name.startswith(_LOGGER_NAME):
        name = f"{_LOGGER_NAME}.{name}"
    return logging.getLogger(name)
