"""
Centralized logging configuration for CoraCortex.

Features:
- Structured JSON or human-readable console output.
- Automatic redaction of API keys, tokens, and credentials.
- Configurable log level and destination.

Usage::

    from src.logging_config import setup_logging
    setup_logging(level="INFO", json_format=False)
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional


# ---------------------------------------------------------------------------
# Credential redaction
# ---------------------------------------------------------------------------

# Patterns that look like secrets / API keys / tokens.
_REDACT_PATTERNS: list[re.Pattern] = [
    # Generic API key assignments: api_key="sk-..." or API_KEY = '...'
    re.compile(
        r'(?i)(api[_-]?key|apikey|token|secret|password|credential|auth)'
        r'\s*[=:]\s*["\']?([A-Za-z0-9_\-\.]{8,})["\']?',
    ),
    # Bearer tokens
    re.compile(r'(Bearer\s+)([A-Za-z0-9_\-\.]{20,})', re.IGNORECASE),
    # Ocp-Apim-Subscription-Key style headers
    re.compile(
        r'(Ocp-Apim-Subscription-Key\s*[=:]\s*["\']?)([A-Za-z0-9_\-]{16,})',
        re.IGNORECASE,
    ),
    # Connection strings with passwords
    re.compile(
        r'(?i)(://[^:]+:)([^@\s]{8,})(@)',
        re.IGNORECASE,
    ),
]

_REDACTED = "***REDACTED***"


class CredentialRedactor(logging.Filter):
    """Logging filter that redacts secrets from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: self._redact(str(v)) for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(str(a)) if isinstance(a, str) else a
                    for a in record.args
                )
        return True

    @staticmethod
    def _redact(text: str) -> str:
        for pattern in _REDACT_PATTERNS:
            text = pattern.sub(_REDACTED, text)
        return text


# ---------------------------------------------------------------------------
# Log format helpers
# ---------------------------------------------------------------------------

_HUMAN_FORMAT = (
    "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
)
_HUMAN_DATE_FMT = "%Y-%m-%d %H:%M:%S"

_JSON_KEYS = (
    "asctime", "levelname", "name", "message",
    "filename", "lineno", "funcName",
)


class JSONFormatter(logging.Formatter):
    """Minimal JSON log formatter (no external dependencies)."""

    def format(self, record: logging.LogRecord) -> str:
        import json as _json

        # getMessage() resolves %s args into the final string
        payload = {
            "asctime": self.formatTime(record, self.datefmt),
            "levelname": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
            "filename": record.filename,
            "lineno": record.lineno,
            "funcName": record.funcName,
        }
        if record.exc_info and record.exc_info[1] is not None:
            payload["exception"] = self.formatException(record.exc_info)
        return _json.dumps(payload, default=str)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def setup_logging(
    level: str = "INFO",
    json_format: bool = False,
    log_file: Optional[str] = None,
) -> None:
    """Configure the root logger for the entire application.

    Parameters
    ----------
    level:
        Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    json_format:
        If True, emit logs as JSON lines.  Otherwise use human-readable format.
    log_file:
        Optional file path to also write logs to (in addition to stderr).
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove any existing handlers to avoid duplicates
    root.handlers.clear()

    # Redaction filter (applied to all handlers)
    redactor = CredentialRedactor()

    # Console handler
    console = logging.StreamHandler()
    console.addFilter(redactor)
    if json_format:
        console.setFormatter(JSONFormatter(datefmt=_HUMAN_DATE_FMT))
    else:
        console.setFormatter(logging.Formatter(_HUMAN_FORMAT, _HUMAN_DATE_FMT))
    root.addHandler(console)

    # Optional file handler
    if log_file:
        from logging.handlers import RotatingFileHandler

        parent = os.path.dirname(str(log_file))
        if parent:
            os.makedirs(parent, exist_ok=True)

        file_handler = RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8",
        )
        file_handler.addFilter(redactor)
        if json_format:
            file_handler.setFormatter(JSONFormatter(datefmt=_HUMAN_DATE_FMT))
        else:
            file_handler.setFormatter(
                logging.Formatter(_HUMAN_FORMAT, _HUMAN_DATE_FMT)
            )
        root.addHandler(file_handler)

    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    # APScheduler's INFO is pure job-tick spam — "Running job … executed
    # successfully" every 10s — and it drowned the app's own INFO traces on
    # the console while debugging the shopping loop (observed 2026-10-06).
    # Warnings and errors still surface; app loggers keep their level.
    logging.getLogger("apscheduler").setLevel(logging.WARNING)

    logging.info("Logging configured — level=%s, json=%s, file=%s", level, json_format, log_file or "(none)")
