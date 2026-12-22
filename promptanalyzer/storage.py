"""Persistence layer: prompt versioning + a non-blocking background writer.

The public entry point is :func:`enqueue_run`, called by the tracking decorator.
Writes happen on a dedicated daemon thread so the caller's request path pays
only the cost of putting an item on a queue (sub-millisecond).

Every failure is swallowed and logged — persistence problems must never
propagate into the user's application.
"""

from __future__ import annotations

import atexit
import contextlib
import queue
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import Config, get_config
from .db import session_scope
from .hashing import normalize_prompt, prompt_hash
from .logging_utils import debug, warn
from .models import Project, PromptVersion, Run

__all__ = [
    "RunPayload",
    "enqueue_run",
    "record_run",
    "record_runs",
    "get_writer",
    "shutdown_writer",
]


@dataclass
class RunPayload:
    """A pending run to be persisted."""

    project: str
    function_name: str | None = None
    provider: str | None = None
    model: str | None = None
    system_prompt: str | None = None
    user_input: str | None = None
    response: str | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None
    tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    error: str | None = None
    env: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    parent_span_id: str | None = None
    kind: str | None = None
    span_name: str | None = None
    started_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# --------------------------------------------------------------------------- #
# Versioning + write helpers (synchronous core)
# --------------------------------------------------------------------------- #


def _get_or_create_project(session: Session, name: str) -> Project:
    project = session.scalar(select(Project).where(Project.name == name))
    if project is None:
        project = Project(name=name)
        session.add(project)
        session.flush()
    return project


def _get_or_create_version(
    session: Session, project: Project, system_prompt: str | None
) -> PromptVersion | None:
    """Return the prompt version for ``system_prompt``, creating one if new.

    Returns ``None`` when there is no system prompt to version.
    """
    if system_prompt is None or normalize_prompt(system_prompt) == "":
        return None
    digest = prompt_hash(system_prompt)
    existing = session.scalar(
        select(PromptVersion).where(
            PromptVersion.project_id == project.id, PromptVersion.hash == digest
        )
    )
    if existing is not None:
        return existing
    max_version = session.scalar(
        select(func.max(PromptVersion.version)).where(PromptVersion.project_id == project.id)
    )
    version = PromptVersion(
        project_id=project.id,
        version=(max_version or 0) + 1,
        hash=digest,
        system_prompt=normalize_prompt(system_prompt),
    )
    session.add(version)
    session.flush()
    return version


def _make_run(
    session: Session, payload: RunPayload, cfg: Config, cache: dict[Any, Any] | None = None
) -> Run:
    cache = {} if cache is None else cache
    project = cache.get(("p", payload.project))
    if project is None:
        project = cache[("p", payload.project)] = _get_or_create_project(session, payload.project)
    vkey = ("v", project.id, prompt_hash(payload.system_prompt) if payload.system_prompt else None)
    if vkey in cache:
        version = cache[vkey]
    else:
        version = cache[vkey] = _get_or_create_version(session, project, payload.system_prompt)
    return Run(
        project_id=project.id,
        prompt_version_id=version.id if version else None,
        function_name=payload.function_name,
        provider=payload.provider,
        model=payload.model,
        system_prompt=payload.system_prompt if cfg.save_responses else None,
        user_input=payload.user_input if cfg.save_responses else None,
        response=payload.response if cfg.save_responses else None,
        latency_ms=payload.latency_ms,
        input_tokens=payload.input_tokens if cfg.log_tokens else None,
        output_tokens=payload.output_tokens if cfg.log_tokens else None,
        total_tokens=payload.total_tokens if cfg.log_tokens else None,
        cost=payload.cost if cfg.log_cost else None,
        tags=payload.tags,
        run_metadata=payload.metadata,
        error=payload.error,
        env=payload.env,
        trace_id=payload.trace_id,
        span_id=payload.span_id,
        parent_span_id=payload.parent_span_id,
        kind=payload.kind,
        span_name=payload.span_name,
        started_at=payload.started_at,
        created_at=payload.created_at,
    )


def _materialize(item: Any) -> RunPayload | None:
    """Payloads may be lazy (a callable) so extraction runs off the hot path."""
    if callable(item):
        try:
            return item()
        except Exception as exc:
            warn("could not build run payload (%s)", exc)
            return None
    return item


def record_run(payload: RunPayload | Any, config: Config | None = None) -> int | None:
    """Persist a run synchronously. Returns the new run id, or ``None`` on failure.

    This is the synchronous core used by the background writer and available for
    callers who want a blocking write (e.g. tests).
    """
    cfg = config or get_config()
    payload = _materialize(payload)
    if payload is None:
        return None
    try:
        with session_scope() as session:
            run = _make_run(session, payload, cfg)
            session.add(run)
            session.flush()
            run_id = run.id
        return run_id
    except Exception as exc:
        warn("storage unavailable, continuing application execution (%s)", exc)
        debug("record_run failed: %s", exc)
        return None


def record_runs(items: list[Any], config: Config | None = None) -> None:
    """Persist many runs in one transaction (falls back to one-by-one on error)."""
    cfg = config or get_config()
    payloads = [p for p in (_materialize(i) for i in items) if p is not None]
    if not payloads:
        return
    try:
        with session_scope() as session:
            cache: dict[Any, Any] = {}
            for payload in payloads:
                session.add(_make_run(session, payload, cfg, cache))
        return
    except Exception as exc:
        debug("batch write failed, retrying individually: %s", exc)
    for payload in payloads:
        record_run(payload, cfg)


# --------------------------------------------------------------------------- #
# Background writer
# --------------------------------------------------------------------------- #


class BackgroundWriter:
    """A single daemon thread draining a queue of :class:`RunPayload` objects."""

    _SENTINEL = object()

    def __init__(self, maxsize: int = 10_000) -> None:
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run, name="promptanalyzer-writer", daemon=True
            )
            self._thread.start()
            self._started.set()

    _BATCH = 500

    def _run(self) -> None:
        while True:
            batch = [self._queue.get()]
            while len(batch) < self._BATCH:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            stop = any(item is self._SENTINEL for item in batch)
            try:
                record_runs([i for i in batch if i is not self._SENTINEL])
            except Exception as exc:  # defensive: never kill the writer thread
                warn("background write failed (%s)", exc)
            finally:
                for _ in batch:
                    self._queue.task_done()
            if stop:
                return

    def submit(self, payload: RunPayload | Any) -> None:
        self.start()
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            warn("log queue full, dropping run to protect the application")

    def flush(self, timeout: float | None = 5.0) -> None:
        """Block until the queue is drained (used by tests and CLI export)."""
        if self._thread is None:
            return
        deadline_join = self._queue.join
        if timeout is None:
            deadline_join()
        else:
            done = threading.Event()

            def _waiter() -> None:
                deadline_join()
                done.set()

            threading.Thread(target=_waiter, daemon=True).start()
            done.wait(timeout)

    def shutdown(self, timeout: float = 5.0) -> None:
        if self._thread is None:
            return
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(self._SENTINEL)
        self._thread.join(timeout)


_writer: BackgroundWriter | None = None
_writer_lock = threading.Lock()


def get_writer() -> BackgroundWriter:
    global _writer
    if _writer is None:
        with _writer_lock:
            if _writer is None:
                _writer = BackgroundWriter()
                atexit.register(_writer.shutdown)
    return _writer


def enqueue_run(payload: RunPayload | Any) -> None:
    """Queue a run for asynchronous persistence (non-blocking, error-safe)."""
    try:
        get_writer().submit(payload)
    except Exception as exc:
        warn("could not enqueue run (%s)", exc)


def shutdown_writer() -> None:
    global _writer
    if _writer is not None:
        _writer.shutdown()
        _writer = None
