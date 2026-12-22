"""Framework-agnostic tracing: traces made of nested spans.

A single LLM call is easy to log. Agents are not: one user request fans out into
an agent loop, many LLM calls, tool calls, retrievals, sub-agents and handoffs —
often across threads or asyncio tasks. PromptAnalyzer models that the way every
tracing system does:

* a **trace** is one end-to-end request (``trace_id``);
* a **span** is one unit of work inside it (``span_id`` + ``parent_span_id``),
  with a ``kind`` such as ``agent``, ``llm``, ``tool``, ``retriever``, ``chain``,
  ``embedding``, ``handoff`` or ``function``.

Every span is stored as a row in ``runs`` so all existing analytics (tokens,
cost, prompt versions, search) keep working; the trace view stitches the rows
back into a tree.

The current span lives in a :class:`~contextvars.ContextVar`, so nesting works
across ``await`` boundaries and asyncio tasks automatically, and across threads
when submitted through :class:`concurrent.futures.ThreadPoolExecutor` (patched
to copy the context only while a span is active), or via :func:`wrap_context`.

Public API::

    from promptanalyzer import span, trace

    with trace("support-request", project="support-bot"):
        docs = retrieve(query)          # @span(kind="retriever")
        answer = agent.run(query, docs)  # SDK calls become child LLM spans

    @span(kind="tool")
    def search_web(q): ...
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import functools
import inspect
import json
import random
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from .config import get_config
from .logging_utils import debug
from .normalize import NormalizedRecord
from .pricing import estimate_cost
from .storage import RunPayload, enqueue_run

__all__ = [
    "Span",
    "SpanKind",
    "span",
    "trace",
    "current_span",
    "current_trace_id",
    "start_span",
    "log_span",
    "wrap_context",
    "new_trace_id",
    "new_span_id",
]

MAX_FIELD_CHARS = 100_000


class SpanKind:
    """Well-known span kinds (free-form strings are accepted too)."""

    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    CHAIN = "chain"
    RETRIEVER = "retriever"
    EMBEDDING = "embedding"
    HANDOFF = "handoff"
    GUARDRAIL = "guardrail"
    FUNCTION = "function"


_current: ContextVar[Span | None] = ContextVar("promptanalyzer_span", default=None)


def new_trace_id() -> str:
    # ``random`` is re-seeded after fork and ~40x cheaper than uuid4 on the hot path.
    return f"{random.getrandbits(128):032x}"


def new_span_id() -> str:
    return f"{random.getrandbits(64):016x}"


def current_span() -> Span | None:
    """Return the active span in this context, if any."""
    return _current.get()


def current_trace_id() -> str | None:
    sp = _current.get()
    return sp.trace_id if sp else None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(eq=False)
class Span:
    """One unit of work inside a trace. Mutable until :meth:`end` is called."""

    name: str | None = None
    kind: str = SpanKind.FUNCTION
    project: str | None = None
    trace_id: str = field(default_factory=new_trace_id)
    span_id: str = field(default_factory=new_span_id)
    parent_id: str | None = None
    function_name: str | None = None
    tags: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    record: NormalizedRecord = field(default_factory=NormalizedRecord)
    input: Any = None
    output: Any = None
    error: str | None = None
    started_at: datetime = field(default_factory=_utcnow)
    latency_ms: float | None = None

    # Behaviour flags
    merge_single_llm: bool = False  # @track: one LLM call ⇒ store as one run
    absorb_llm: bool = False  # an externally-traced LLM span: SDK calls fill it in

    # Internal bookkeeping
    parent: Span | None = field(default=None, repr=False)
    ended: bool = False
    _t0: float = field(default_factory=time.perf_counter, repr=False)
    _llm_children: list[Span] = field(default_factory=list, repr=False)
    _other_children: int = 0
    # Extraction work deferred to the background writer (keeps the hot path cheap)
    _deferred: list[Callable[[], NormalizedRecord | None]] = field(default_factory=list, repr=False)
    _merged: Span | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -- mutation helpers -------------------------------------------------- #

    def set_input(self, value: Any) -> Span:
        self.input = value
        return self

    def set_output(self, value: Any) -> Span:
        self.output = value
        return self

    def set_metadata(self, **values: Any) -> Span:
        self.metadata.update(values)
        return self

    def set_error(self, error: BaseException | str | None) -> Span:
        if error is None:
            return self
        self.error = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        return self

    def set_llm(self, record: NormalizedRecord) -> Span:
        """Merge LLM fields (model, prompts, tokens…) into this span."""
        self.record.merge(record)
        return self

    def defer_llm(self, fn: Callable[[], NormalizedRecord | None]) -> Span:
        """Queue an extraction to run on the writer thread (merged like :meth:`set_llm`)."""
        self._deferred.append(fn)
        return self

    def resolve(self) -> None:
        """Run deferred extractions and fold in a merged single LLM child."""
        pending, self._deferred = self._deferred, []
        for fn in pending:
            try:
                rec = fn()
                if rec is not None:
                    self.record.merge(rec)
            except Exception as exc:
                debug("deferred extraction failed: %s", exc)
        only, self._merged = self._merged, None
        if only is not None:
            only.resolve()
            self.record.merge(only.record)
            for k, v in only.metadata.items():
                self.metadata.setdefault(k, v)
            if only.error and not self.error:
                self.error = only.error

    # -- lifecycle ---------------------------------------------------------- #

    def child(self, name: str | None = None, kind: str = SpanKind.FUNCTION, **kw: Any) -> Span:
        return start_span(name, kind=kind, parent=self, **kw)

    def end(self, error: BaseException | str | None = None) -> None:
        """Finish the span and hand it to the background writer (idempotent)."""
        with self._lock:
            if self.ended:
                return
            self.ended = True
            if error is not None:
                self.set_error(error)
            if self.latency_ms is None:
                self.latency_ms = (time.perf_counter() - self._t0) * 1000.0
            children = list(self._llm_children)
            self._llm_children.clear()
        try:
            if self.merge_single_llm and len(children) == 1 and self._other_children == 0:
                self._merged = children[0]
                self.kind = SpanKind.LLM
            else:
                for c in children:
                    c._emit()
            self._emit()
        except Exception as exc:  # never break the caller
            debug("span end failed: %s", exc)

    def _on_child_ended(self, child: Span) -> bool:
        """Buffer an ended LLM child (for single-call merging). True if buffered."""
        with self._lock:
            if self.ended or not self.merge_single_llm:
                return False
            self._llm_children.append(child)
            return True

    def _emit(self) -> None:
        if not get_config().enabled:
            return
        enqueue_run(self._build_payload)  # built lazily on the writer thread

    def _build_payload(self) -> RunPayload:
        cfg = get_config()
        self.resolve()
        rec = self.record
        rec.finalize()
        if rec.cost is None and cfg.log_cost and rec.model:
            rec.cost = estimate_cost(rec.model, rec.input_tokens, rec.output_tokens)
        user_input = rec.user_prompt if rec.user_prompt not in (None, "") else _to_text(self.input)
        response = rec.response if rec.response not in (None, "") else _to_text(self.output)
        meta = {**self.metadata, **rec.metadata} or None
        return RunPayload(
            project=self.project or cfg.project,
            function_name=self.function_name,
            provider=rec.provider,
            model=rec.model,
            system_prompt=clip(rec.system_prompt),
            user_input=clip(user_input),
            response=clip(response),
            latency_ms=round(self.latency_ms or 0.0, 3),
            input_tokens=rec.input_tokens,
            output_tokens=rec.output_tokens,
            total_tokens=rec.total_tokens,
            cost=rec.cost,
            tags=self.tags,
            metadata=_jsonable(meta) if meta else None,
            error=self.error,
            env=cfg.env,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_id,
            kind=self.kind,
            span_name=self.name,
            started_at=self.started_at,
            created_at=self.started_at + timedelta(milliseconds=self.latency_ms or 0.0),
        )


# --------------------------------------------------------------------------- #
# External parent resolution (OpenTelemetry bridge etc.)
# --------------------------------------------------------------------------- #

# Each resolver returns ``(trace_id, parent_span_id, project)`` or ``None``.
_external_parent_resolvers: list[Callable[[], tuple[str, str, str | None] | None]] = []


def _resolve_external_parent() -> tuple[str, str, str | None] | None:
    for resolver in _external_parent_resolvers:
        try:
            found = resolver()
        except Exception:
            found = None
        if found:
            return found
    return None


def start_span(
    name: str | None = None,
    *,
    kind: str = SpanKind.FUNCTION,
    project: str | None = None,
    parent: Span | None = None,
    trace_id: str | None = None,
    parent_id: str | None = None,
    span_id: str | None = None,
    new_trace: bool = False,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    input: Any = None,
    function_name: str | None = None,
    merge_single_llm: bool = False,
    absorb_llm: bool = False,
    started_at: datetime | None = None,
) -> Span:
    """Create (but do not activate) a span, parented to the current one by default."""
    if parent is None and not new_trace and trace_id is None:
        parent = _current.get()
    sp = Span(
        name=name,
        kind=kind,
        tags=list(tags) if tags else None,
        metadata=dict(metadata or {}),
        input=input,
        function_name=function_name,
        merge_single_llm=merge_single_llm,
        absorb_llm=absorb_llm,
    )
    if span_id:
        sp.span_id = span_id
    if started_at is not None:
        sp.started_at = started_at
    if parent is not None:
        sp.parent = parent
        sp.trace_id = parent.trace_id
        sp.parent_id = parent.span_id
        sp.project = project or parent.project
        if parent.tags and not sp.tags:
            sp.tags = list(parent.tags)
        if kind != SpanKind.LLM:
            with parent._lock:
                parent._other_children += 1
    else:
        sp.project = project
        if trace_id:
            sp.trace_id = trace_id
            sp.parent_id = parent_id
        elif not new_trace:
            ext = _resolve_external_parent()
            if ext is not None:
                sp.trace_id, sp.parent_id = ext[0], ext[1]
                sp.project = project or ext[2]
    return sp


def finish_span(sp: Span, error: BaseException | str | None = None) -> None:
    """End ``sp``; LLM children of an ``@track`` parent are buffered for merging."""
    if error is not None:
        sp.set_error(error)
    if sp.kind == SpanKind.LLM and sp.parent is not None and not sp.ended:
        if sp.latency_ms is None:
            sp.latency_ms = (time.perf_counter() - sp._t0) * 1000.0
        if sp.parent._on_child_ended(sp):
            sp.ended = True
            return
    sp.end()


def log_span(
    *,
    name: str | None = None,
    kind: str = SpanKind.FUNCTION,
    project: str | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_id: str | None = None,
    record: NormalizedRecord | None = None,
    input: Any = None,
    output: Any = None,
    error: str | None = None,
    started_at: datetime | None = None,
    latency_ms: float | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Record an already-finished span (used by framework bridges)."""
    sp = Span(
        name=name,
        kind=kind,
        project=project,
        trace_id=trace_id or new_trace_id(),
        span_id=span_id or new_span_id(),
        parent_id=parent_id,
        tags=tags,
        metadata=dict(metadata or {}),
        input=input,
        output=output,
        error=error,
        latency_ms=latency_ms,
    )
    if started_at is not None:
        sp.started_at = started_at
    if record is not None:
        sp.record = record
    sp.end()


# --------------------------------------------------------------------------- #
# span() — context manager *and* decorator
# --------------------------------------------------------------------------- #


class span:  # noqa: N801 — lowercase like contextlib helpers
    """Open a span: ``with span("step"):`` or ``@span(kind="tool")``.

    As a decorator it supports sync, async, generator and async-generator
    functions; the function's arguments become the span input and its return
    value the output.
    """

    def __init__(
        self,
        name: str | None = None,
        *,
        kind: str = SpanKind.FUNCTION,
        project: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        input: Any = None,
        new_trace: bool = False,
        capture_io: bool = True,
    ) -> None:
        self.name = name
        self.kind = kind
        self.project = project
        self.tags = tags
        self.metadata = metadata
        self.input = input
        self.new_trace = new_trace
        self.capture_io = capture_io
        self._stack: list[tuple[Span, contextvars.Token[Span | None]]] = []

    # context manager ------------------------------------------------------- #

    def _open(self, name: str | None = None, input: Any = None, fn: str | None = None) -> Span:
        from .instrument import install_all

        install_all()
        sp = start_span(
            name or self.name,
            kind=self.kind,
            project=self.project,
            tags=self.tags,
            metadata=self.metadata,
            input=input if input is not None else self.input,
            new_trace=self.new_trace,
            function_name=fn,
        )
        return sp

    def __enter__(self) -> Span:
        sp = self._open()
        self._stack.append((sp, _current.set(sp)))
        return sp

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        sp, token = self._stack.pop()
        _safe_reset(token, sp.parent)
        finish_span(sp, exc)

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        self.__exit__(exc_type, exc, tb)

    # decorator ------------------------------------------------------------- #

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        name = self.name or getattr(func, "__qualname__", getattr(func, "__name__", "span"))
        fn_name = getattr(func, "__name__", None)
        capture = self.capture_io
        opener = self._open

        def _inputs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            return bound_arguments(func, args, kwargs) if capture else None

        if inspect.isasyncgenfunction(func):

            @functools.wraps(func)
            async def agen_wrapper(*args: Any, **kwargs: Any) -> Any:
                sp = opener(name, _inputs(args, kwargs), fn_name)
                items: list[Any] = []
                err: BaseException | None = None
                try:
                    gen = func(*args, **kwargs)
                    while True:
                        token = _current.set(sp)
                        try:
                            item = await gen.__anext__()
                        except StopAsyncIteration:
                            break
                        finally:
                            _safe_reset(token, sp.parent)
                        if capture and len(items) < 1000:
                            items.append(item)
                        yield item
                except BaseException as exc:
                    err = exc
                    raise
                finally:
                    if capture:
                        sp.set_output(_join_stream(items))
                    finish_span(sp, err)

            return agen_wrapper

        if inspect.isgeneratorfunction(func):

            @functools.wraps(func)
            def gen_wrapper(*args: Any, **kwargs: Any) -> Any:
                sp = opener(name, _inputs(args, kwargs), fn_name)
                items: list[Any] = []
                err: BaseException | None = None
                try:
                    gen = func(*args, **kwargs)
                    while True:
                        token = _current.set(sp)
                        try:
                            item = next(gen)
                        except StopIteration as stop:
                            if capture and stop.value is not None:
                                items.append(stop.value)
                            break
                        finally:
                            _safe_reset(token, sp.parent)
                        if capture and len(items) < 1000:
                            items.append(item)
                        yield item
                except BaseException as exc:
                    err = exc
                    raise
                finally:
                    if capture:
                        sp.set_output(_join_stream(items))
                    finish_span(sp, err)

            return gen_wrapper

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                sp = opener(name, _inputs(args, kwargs), fn_name)
                token = _current.set(sp)
                err: BaseException | None = None
                try:
                    result = await func(*args, **kwargs)
                    if capture:
                        sp.set_output(result)
                    return result
                except BaseException as exc:
                    err = exc
                    raise
                finally:
                    _safe_reset(token, sp.parent)
                    finish_span(sp, err)

            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            sp = opener(name, _inputs(args, kwargs), fn_name)
            token = _current.set(sp)
            err: BaseException | None = None
            try:
                result = func(*args, **kwargs)
                if capture:
                    sp.set_output(result)
                return result
            except BaseException as exc:
                err = exc
                raise
            finally:
                _safe_reset(token, sp.parent)
                finish_span(sp, err)

        return sync_wrapper


def trace(
    name: str | None = None,
    *,
    project: str | None = None,
    kind: str = SpanKind.CHAIN,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    input: Any = None,
) -> span:
    """Start a new trace (a root span). Usable as ``with`` or as a decorator."""
    return span(
        name,
        kind=kind,
        project=project,
        tags=tags,
        metadata=metadata,
        input=input,
        new_trace=_current.get() is None,
    )


def activate(sp: Span | None) -> contextvars.Token[Span | None]:
    """Make ``sp`` the current span (for integrations); returns a reset token."""
    return _current.set(sp)


def _safe_reset(token: contextvars.Token[Span | None], fallback: Span | None) -> None:
    try:
        _current.reset(token)
    except (ValueError, RuntimeError):  # token from another context
        _current.set(fallback)


# --------------------------------------------------------------------------- #
# Context propagation across threads
# --------------------------------------------------------------------------- #


def wrap_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Bind ``fn`` to the current context so spans nest when run on another thread."""
    ctx = contextvars.copy_context()

    @functools.wraps(fn)
    def runner(*args: Any, **kwargs: Any) -> Any:
        return ctx.run(fn, *args, **kwargs)

    return runner


_thread_patch_lock = threading.Lock()
_thread_patched = False


def patch_thread_pools() -> None:
    """Copy the active span into ``ThreadPoolExecutor`` tasks.

    Only acts while a span is active, so code outside traces is untouched.
    Many agent frameworks (LangGraph, CrewAI, AutoGen…) run tools on pools.
    """
    global _thread_patched
    if _thread_patched:
        return
    with _thread_patch_lock:
        if _thread_patched:
            return
        original = concurrent.futures.ThreadPoolExecutor.submit
        if getattr(original, "_promptanalyzer_patched", False):
            _thread_patched = True
            return

        @functools.wraps(original)  # type: ignore[arg-type]
        def submit(self: Any, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
            if _current.get() is not None:
                ctx = contextvars.copy_context()
                return original(self, ctx.run, fn, *args, **kwargs)
            return original(self, fn, *args, **kwargs)

        submit._promptanalyzer_patched = True  # type: ignore[attr-defined]
        concurrent.futures.ThreadPoolExecutor.submit = submit  # type: ignore[method-assign]
        _thread_patched = True


# --------------------------------------------------------------------------- #
# Serialization helpers
# --------------------------------------------------------------------------- #


def clip(text: Any) -> str | None:
    if text is None:
        return None
    if not isinstance(text, str):
        text = str(text)
    if len(text) > MAX_FIELD_CHARS:
        return text[:MAX_FIELD_CHARS] + "…[truncated]"
    return text


def _to_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return json.dumps(_jsonable(value), ensure_ascii=False, default=str)
    except Exception:
        return repr(value)


def _jsonable(value: Any, depth: int = 0) -> Any:
    """Best-effort conversion of SDK objects / pydantic models to JSON data."""
    if depth > 8:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= 20_000 else value[:20_000] + "…[truncated]"
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in list(value.items())[:200]}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v, depth + 1) for v in list(value)[:200]]
    if isinstance(value, (datetime,)):
        return value.isoformat()
    for attr in ("model_dump", "dict", "to_dict", "_asdict"):
        fn = getattr(value, attr, None)
        if callable(fn):
            try:
                return _jsonable(fn(), depth + 1)
            except Exception:
                continue
    if hasattr(value, "__dict__") and not inspect.isroutine(value) and not inspect.isclass(value):
        try:
            return {
                k: _jsonable(v, depth + 1)
                for k, v in list(vars(value).items())[:100]
                if not k.startswith("_")
            }
        except Exception:
            pass
    return repr(value)


def bound_arguments(func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Name a call's arguments (dropping ``self``/``cls``) for display as span input."""
    try:
        bound = inspect.signature(func).bind_partial(*args, **kwargs)
        data = {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
    except (TypeError, ValueError):
        data = {"args": list(args), **kwargs} if args else dict(kwargs)
    if len(data) == 1:
        return next(iter(data.values()))
    return data


def _join_stream(items: list[Any]) -> Any:
    if items and all(isinstance(i, str) for i in items):
        return "".join(items)
    return items


def iter_ancestors(sp: Span | None) -> Iterator[Span]:
    while sp is not None:
        yield sp
        sp = sp.parent
