"""Structured JSON logging for one in-memory Solving invocation."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

PROJECT_DIR = Path(__file__).resolve().parents[2]
LOG_FILE = PROJECT_DIR / "log.json"

_ACTIVE_RUN: ContextVar[dict[str, Any] | None] = ContextVar("solving_log_run", default=None)
_WRITE_LOCK = threading.Lock()


def record_solving_event(step: str, phase: str, details: Any) -> None:
    """Append a structured event to the active run without writing to the console."""

    record_agent_event("solving", step, phase, details)


def record_agent_event(agent: str, step: str, phase: str, details: Any) -> None:
    """Append major-step data and LLM diagnostics to the active invocation."""

    if phase not in {
        "input",
        "output",
        "llm_raw_output",
        "llm_error",
        "json_error",
        "validation_error",
    } or step.startswith("route_"):
        return
    run = _ACTIVE_RUN.get()
    if run is None:
        return
    snapshot = _sanitize_log_value(details)
    run["events"].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "step": step,
            "phase": phase,
            "details": snapshot,
        }
    )


def _sanitize_log_value(value: Any) -> Any:
    """Convert log values to JSON-safe data while excluding embedding vectors."""

    if isinstance(value, dict):
        return {
            key: _sanitize_log_value(item)
            for key, item in value.items()
            if str(key).casefold() not in {"embedding", "embeddings"}
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_log_value(item) for item in value]
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return str(value)


def _write_latest_run(run: dict[str, Any]) -> None:
    log = {
        "format_version": 2,
        "run_id": run["run_id"],
        "entrypoint": run["entrypoint"],
        "started_at": run["started_at"],
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "status": run["status"],
        "events": run["events"],
    }
    if run.get("error") is not None:
        log["error"] = run["error"]
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    with _WRITE_LOCK:
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=LOG_FILE.parent,
                prefix=f".{LOG_FILE.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = file.name
                json.dump(log, file, ensure_ascii=False, indent=2)
                file.write("\n")
            os.replace(temporary_path, LOG_FILE)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)


@contextmanager
def solving_log_session(agent: str = "solving") -> Iterator[None]:
    """Capture one graph invocation and overwrite log.json with its pretty JSON record."""

    existing_run = _ACTIVE_RUN.get()
    if existing_run is not None:
        yield
        return

    started_at = datetime.now(timezone.utc).isoformat()
    run: dict[str, Any] = {
        "run_id": str(uuid.uuid4()),
        "entrypoint": agent,
        "started_at": started_at,
        "status": "running",
        "events": [],
    }
    token = _ACTIVE_RUN.set(run)
    try:
        yield
    except BaseException as error:
        run["status"] = "failed"
        run["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    else:
        run["status"] = "completed"
    finally:
        _ACTIVE_RUN.reset(token)
        if run["events"] or run.get("error") is not None:
            _write_latest_run(run)


class LoggedGraph:
    """Delegate graph operations while capturing direct and nested invocations."""

    def __init__(self, graph: Any, *, agent: str) -> None:
        self._graph = graph
        self._agent = agent

    def __getattr__(self, name: str) -> Any:
        return getattr(self._graph, name)

    def __call__(self, input: Any, config: Any = None) -> Any:
        return self.invoke(input, config=config)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        with solving_log_session(self._agent):
            return self._graph.invoke(input, config=config, **kwargs)

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        with solving_log_session(self._agent):
            return await self._graph.ainvoke(input, config=config, **kwargs)

    def stream(self, input: Any, config: Any = None, **kwargs: Any) -> Iterator[Any]:
        with solving_log_session(self._agent):
            yield from self._graph.stream(input, config=config, **kwargs)

    async def astream(
        self, input: Any, config: Any = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        with solving_log_session(self._agent):
            async for item in self._graph.astream(input, config=config, **kwargs):
                yield item
