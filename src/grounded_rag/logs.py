"""JSON logs. Question text is never logged."""

from __future__ import annotations

import json
import logging

_FIELDS = ("reason", "input_tokens", "output_tokens", "latency_s", "attempt")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload |= {k: getattr(record, k) for k in _FIELDS if hasattr(record, k)}
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("grounded_rag")
    logger.handlers = [handler]
    logger.setLevel(level)
    logger.propagate = False
