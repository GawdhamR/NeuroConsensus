from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

try:
    import structlog  # type: ignore
except ImportError:  # package-mirror failure must not disable local safety tests
    structlog = None


def configure_logging() -> None:
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
    if structlog is not None:
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        )


class JsonLogger:
    def __init__(self, name: str) -> None:
        self._logger = logging.getLogger(name)

    def _emit(self, level: int, event: str, **fields) -> None:
        payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        self._logger.log(level, json.dumps(payload, sort_keys=True, default=str))

    def info(self, event: str, **fields) -> None:
        self._emit(logging.INFO, event, **fields)

    def exception(self, event: str, **fields) -> None:
        self._emit(logging.ERROR, event, **fields)


def get_logger(name: str):
    if structlog is not None:
        return structlog.get_logger(name)
    return JsonLogger(name)
