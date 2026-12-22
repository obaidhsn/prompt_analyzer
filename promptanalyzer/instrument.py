"""Automatic SDK instrumentation — every LLM call becomes an ``llm`` span.

PromptAnalyzer transparently wraps the call methods of supported SDK clients
(OpenAI chat/responses/completions/embeddings, Anthropic, Google GenAI, Mistral,
Groq, Ollama, LiteLLM). Because virtually every agent framework (LangChain,
LangGraph, CrewAI, LlamaIndex, OpenAI Agents SDK, Pydantic AI, AutoGen,
smolagents, DSPy, Haystack…) ultimately calls one of these SDKs, this layer
captures *every* model call an agent makes — including streaming calls, tool
calls and errors — and nests it under whatever span is active.

A call is recorded when any of these hold:

* a span is active (``@track``, ``span()``, ``trace()`` or a framework bridge),
* :func:`autolog` was enabled (standalone calls become one-span traces),
* the OpenTelemetry bridge is active and an OTel span is current.

Nested SDK calls (e.g. LiteLLM → OpenAI) are de-duplicated: only the outermost
call is recorded. Everything is defensive and opt-out
(``PROMPTANALYZER_INSTRUMENT=false``).
"""

from __future__ import annotations

import functools
import importlib
import inspect
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from .logging_utils import debug
from .normalize import NormalizedRecord

__all__ = [
    "CallCapture",
    "autolog",
    "capture_context",
    "install_all",
    "instrument_function",
    "instrument_method",
    "instrumentation_enabled",
]

_PATCH_MARKER = "_promptanalyzer_patched"
_active_capture: ContextVar[CallCapture | None] = ContextVar("promptanalyzer_capture", default=None)
_in_llm_call: ContextVar[bool] = ContextVar("promptanalyzer_in_llm_call", default=False)
_install_lock = threading.Lock()
_done_targets: set[tuple[str, str, str]] = set()
_scan_state = {"modules": -1}

_autolog: dict[str, Any] = {"enabled": None, "project": None}


@dataclass
class RecordedCall:
    """A single intercepted client call."""

    request: dict[str, Any]
    result: Any
    provider: str | None = None


@dataclass
class CallCapture:
    """Collects client calls made during one block (kept for backwards compatibility)."""

    calls: list[RecordedCall] = field(default_factory=list)

    def record(self, request: dict[str, Any], result: Any, provider: str | None) -> None:
        self.calls.append(RecordedCall(request=dict(request), result=result, provider=provider))

    @property
    def last(self) -> RecordedCall | None:
        return self.calls[-1] if self.calls else None


def instrumentation_enabled() -> bool:
    raw = os.environ.get("PROMPTANALYZER_INSTRUMENT")
    if raw is None:
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def autolog(enabled: bool = True, *, project: str | None = None) -> None:
    """Record *every* LLM SDK call, even outside ``@track`` / spans.

    Ideal for frameworks you don't want to decorate: call it once at startup.
    Also enabled by ``PROMPTANALYZER_AUTOLOG=true``.
    """
    _autolog["enabled"] = enabled
    _autolog["project"] = project
    if enabled:
        install_all()


def _autolog_on() -> bool:
    if _autolog["enabled"] is not None:
        return bool(_autolog["enabled"])
    raw = os.environ.get("PROMPTANALYZER_AUTOLOG") or ""
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@contextmanager
def capture_context() -> Iterator[CallCapture]:
    """Arm capture for the duration of the block (context-local, nesting-safe)."""
    capture = CallCapture()
    token = _active_capture.set(capture)
    try:
        yield capture
    finally:
        _active_capture.reset(token)


# --------------------------------------------------------------------------- #
# Recording one call
# --------------------------------------------------------------------------- #


class _CallScope:
    """Lifecycle of one intercepted SDK call."""

    __slots__ = ("provider", "request", "span", "absorb_into", "kind", "_finished")

    def __init__(self, provider: str, request: dict[str, Any], kind: str) -> None:
        from . import tracing

        self.provider = provider
        self.request = request
        self.kind = kind
        self.span = None
        self.absorb_into = None
        self._finished = False

        current = tracing.current_span()
        if current is not None and current.absorb_llm:
            self.absorb_into = current
            return
        if current is None:
            ext = tracing._resolve_external_parent()
            if ext is None and not _autolog_on():
                return
        self.span = tracing.start_span(
            _span_name(provider, request, kind),
            kind=kind,
            project=_autolog["project"] if current is None else None,
        )

    @property
    def active(self) -> bool:
        return self.span is not None or self.absorb_into is not None

    def finish(
        self, result: Any, error: BaseException | None, record: NormalizedRecord | None = None
    ) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            capture = _active_capture.get()
            if capture is not None and result is not None:
                capture.record(self.request, result, self.provider)
            if not self.active:
                return
            from .tracing import finish_span

            target = self.absorb_into if self.absorb_into is not None else self.span
            assert target is not None
            if record is not None:
                target.set_llm(record)
            elif result is not None or error is None:
                provider, request = self.provider, self.request

                def _extract() -> NormalizedRecord:
                    from .extract import extract_llm

                    return extract_llm(provider, request, result)

                target.defer_llm(_extract)  # parsed on the writer thread
            else:
                target.defer_llm(lambda: _request_only(self.provider, self.request))
            if self.absorb_into is not None:
                return
            assert self.span is not None
            if self.request.get("stream"):
                self.span.metadata.setdefault("stream", True)
            finish_span(self.span, error)
        except Exception as exc:  # recording must never break the client call
            debug("call capture failed: %s", exc)


def _request_only(provider: str, request: dict[str, Any]) -> NormalizedRecord:
    from .extract import extract_llm

    return extract_llm(provider, request, None)


def _span_name(provider: str, request: dict[str, Any], kind: str) -> str:
    model = request.get("model")
    label = "embedding" if kind == "embedding" else "chat"
    return f"{provider}.{label} {model}" if model else f"{provider}.{label}"


def _should_capture() -> bool:
    from . import tracing

    return (
        tracing.current_span() is not None
        or _active_capture.get() is not None
        or _autolog_on()
        or bool(tracing._external_parent_resolvers)
    )


def _as_request(
    sig: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Name every argument of the SDK call (positional ones included)."""
    if sig is None or not args or (len(args) == 1 and "self" in sig.parameters):
        return dict(kwargs)
    try:
        data = dict(sig.bind_partial(*args, **kwargs).arguments)
    except TypeError:
        return dict(kwargs)
    data.pop("self", None)
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD and isinstance(data.get(name), dict):
            data.update(data.pop(name))
        elif param.kind is inspect.Parameter.VAR_POSITIONAL:
            data.pop(name, None)
    return data


def _wrap(
    original: Callable[..., Any], provider: str, kind: str, *, is_method: bool, force_stream: bool
) -> Callable[..., Any]:
    try:
        sig: inspect.Signature | None = inspect.signature(original)
    except (TypeError, ValueError):
        sig = None

    def _request(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        req = _as_request(sig, args, kwargs)
        if force_stream:
            req["stream"] = True
        return req

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            if _in_llm_call.get() or not _should_capture():
                return await original(*args, **kwargs)
            scope = _CallScope(provider, _request(args, kwargs), kind)
            token = _in_llm_call.set(True)
            try:
                result = await original(*args, **kwargs)
            except BaseException as exc:
                scope.finish(None, exc)
                raise
            finally:
                _in_llm_call.reset(token)
            if _is_stream(scope.request, result):
                return _wrap_stream(result, scope)
            scope.finish(result, None)
            return result

        wrapper: Callable[..., Any] = async_wrapper
    else:

        @functools.wraps(original)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            if _in_llm_call.get() or not _should_capture():
                return original(*args, **kwargs)
            scope = _CallScope(provider, _request(args, kwargs), kind)
            token = _in_llm_call.set(True)
            try:
                result = original(*args, **kwargs)
            except BaseException as exc:
                scope.finish(None, exc)
                raise
            finally:
                _in_llm_call.reset(token)
            if inspect.isawaitable(result):  # sync def returning a coroutine
                return _await_then_finish(result, scope)
            if _is_stream(scope.request, result):
                return _wrap_stream(result, scope)
            scope.finish(result, None)
            return result

        wrapper = sync_wrapper
    setattr(wrapper, _PATCH_MARKER, True)
    return wrapper


async def _await_then_finish(awaitable: Any, scope: _CallScope) -> Any:
    try:
        result = await awaitable
    except BaseException as exc:
        scope.finish(None, exc)
        raise
    if _is_stream(scope.request, result):
        return _wrap_stream(result, scope)
    scope.finish(result, None)
    return result


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #


def _is_stream(request: dict[str, Any], result: Any) -> bool:
    if isinstance(result, (str, bytes, dict, list)):
        return False
    if request.get("stream") is True:
        return hasattr(result, "__iter__") or hasattr(result, "__aiter__")
    name = type(result).__name__
    return "Stream" in name and (hasattr(result, "__iter__") or hasattr(result, "__aiter__"))


class _StreamAccumulator:
    """Rebuilds a normalized record from streamed chunks of any major provider."""

    def __init__(self, provider: str, request: dict[str, Any]) -> None:
        self.provider = provider
        self.request = request
        self.text: list[str] = []
        self.model: str | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.total_tokens: int | None = None
        self.tool_calls: dict[Any, dict[str, Any]] = {}
        self.final: Any = None
        self.chunks = 0

    def add(self, chunk: Any) -> None:
        from .adapters.base import _get

        self.chunks += 1
        try:
            if isinstance(chunk, str):
                self.text.append(chunk)
                return
            model = _get(chunk, "model")
            if isinstance(model, str):
                self.model = model
            etype = _get(chunk, "type")
            # --- OpenAI Responses API events ---
            if etype == "response.output_text.delta":
                d = _get(chunk, "delta")
                if isinstance(d, str):
                    self.text.append(d)
                return
            if etype in ("response.completed", "response.done"):
                self.final = _get(chunk, "response")
                return
            # --- Anthropic events ---
            if etype == "message_start":
                msg = _get(chunk, "message")
                self.model = _get(msg, "model") or self.model
                usage = _get(msg, "usage")
                if usage is not None:
                    self.input_tokens = _get(usage, "input_tokens")
                return
            if etype == "content_block_start":
                block = _get(chunk, "content_block")
                if _get(block, "type") == "tool_use":
                    self.tool_calls[_get(chunk, "index")] = {
                        "id": _get(block, "id"),
                        "name": _get(block, "name"),
                        "arguments": "",
                    }
                return
            if etype == "content_block_delta":
                delta = _get(chunk, "delta")
                text = _get(delta, "text")
                if isinstance(text, str):
                    self.text.append(text)
                pj = _get(delta, "partial_json")
                if isinstance(pj, str) and _get(chunk, "index") in self.tool_calls:
                    self.tool_calls[_get(chunk, "index")]["arguments"] += pj
                return
            if etype == "message_delta":
                usage = _get(chunk, "usage")
                if usage is not None:
                    self.output_tokens = _get(usage, "output_tokens")
                    it = _get(usage, "input_tokens")
                    if isinstance(it, int) and it:
                        self.input_tokens = it
                return
            # --- OpenAI-style chat chunks (OpenAI, LiteLLM, Groq, vLLM, Mistral…) ---
            data = _get(chunk, "data")  # mistral wraps chunks in .data
            src = data if data is not None and _get(chunk, "choices") is None else chunk
            choices = _get(src, "choices")
            if isinstance(choices, list) and choices:
                delta = _get(choices[0], "delta")
                if delta is not None:
                    c = _get(delta, "content")
                    if isinstance(c, str):
                        self.text.append(c)
                    for tc in _get(delta, "tool_calls") or []:
                        idx = _get(tc, "index")
                        entry = self.tool_calls.setdefault(
                            idx, {"id": None, "name": None, "arguments": ""}
                        )
                        entry["id"] = entry["id"] or _get(tc, "id")
                        fn = _get(tc, "function")
                        if fn is not None:
                            entry["name"] = entry["name"] or _get(fn, "name")
                            a = _get(fn, "arguments")
                            if isinstance(a, str):
                                entry["arguments"] += a
            usage = _get(src, "usage") or _get(src, "usage_metadata")
            if usage is not None:
                self.input_tokens = (
                    _get(usage, "prompt_tokens", "input_tokens", "prompt_token_count")
                    or self.input_tokens
                )
                self.output_tokens = (
                    _get(usage, "completion_tokens", "output_tokens", "candidates_token_count")
                    or self.output_tokens
                )
                self.total_tokens = (
                    _get(usage, "total_tokens", "total_token_count") or self.total_tokens
                )
            if not choices:
                # Google GenAI chunks / Ollama chunks
                t = _get(src, "text")
                if isinstance(t, str) and _get(src, "candidates") is not None:
                    self.text.append(t)
                msg = _get(src, "message")
                mc = _get(msg, "content") if msg is not None else None
                if isinstance(mc, str):
                    self.text.append(mc)
                r = _get(src, "response")
                if isinstance(r, str):
                    self.text.append(r)
                if _get(src, "done") is True:
                    self.input_tokens = _get(src, "prompt_eval_count") or self.input_tokens
                    self.output_tokens = _get(src, "eval_count") or self.output_tokens
        except Exception as exc:
            debug("stream chunk parse failed: %s", exc)

    def record(self) -> NormalizedRecord:
        from .extract import extract_llm, summarize_tool_calls

        if self.final is not None:
            rec = extract_llm(self.provider, self.request, self.final)
        else:
            rec = extract_llm(self.provider, self.request, None)
            rec.response = "".join(self.text) or rec.response
            rec.model = self.model or rec.model
            rec.input_tokens = (
                self.input_tokens if self.input_tokens is not None else rec.input_tokens
            )
            rec.output_tokens = (
                self.output_tokens if self.output_tokens is not None else rec.output_tokens
            )
            rec.total_tokens = (
                self.total_tokens if self.total_tokens is not None else rec.total_tokens
            )
            if self.tool_calls:
                from .extract import _parse_args

                calls = [
                    {**c, "arguments": _parse_args(c.get("arguments"))}
                    for c in self.tool_calls.values()
                    if c.get("name")
                ]
                if calls:
                    rec.metadata["tool_calls"] = calls
                    if not rec.response:
                        rec.response = summarize_tool_calls(calls)
        rec.metadata["stream_chunks"] = self.chunks
        return rec


def _wrap_stream(stream: Any, scope: _CallScope) -> Any:
    if not scope.active and _active_capture.get() is None:
        return stream
    acc = _StreamAccumulator(scope.provider, scope.request)
    if hasattr(stream, "__aiter__") and not hasattr(stream, "__iter__"):
        return _AsyncStreamProxy(stream, acc, scope)
    return _StreamProxy(stream, acc, scope)


class _StreamProxy:
    """Transparent proxy over a sync stream that records once it's consumed."""

    def __init__(self, inner: Any, acc: _StreamAccumulator, scope: _CallScope) -> None:
        self._pa_inner = inner
        self._pa_acc = acc
        self._pa_scope = scope
        self._pa_iter: Any = None

    def _pa_done(self, error: BaseException | None = None) -> None:
        self._pa_scope.finish(None if error else SimpleNamespace(), error, self._pa_acc.record())

    def __iter__(self) -> Any:
        return self

    def __next__(self) -> Any:
        if self._pa_iter is None:
            self._pa_iter = iter(self._pa_inner)
        try:
            chunk = next(self._pa_iter)
        except StopIteration:
            self._pa_done()
            raise
        except BaseException as exc:
            self._pa_done(exc)
            raise
        self._pa_acc.add(chunk)
        return chunk

    def __enter__(self) -> Any:
        enter = getattr(self._pa_inner, "__enter__", None)
        if enter is not None:
            enter()
        return self

    def __exit__(self, *exc: Any) -> Any:
        self._pa_done(exc[1] if len(exc) > 1 else None)
        ex = getattr(self._pa_inner, "__exit__", None)
        return ex(*exc) if ex is not None else None

    def close(self) -> Any:
        self._pa_done()
        fn = getattr(self._pa_inner, "close", None)
        return fn() if fn else None

    def __del__(self) -> None:
        with suppress(Exception):
            self._pa_done()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pa_inner, name)


class _AsyncStreamProxy:
    """Transparent proxy over an async stream that records once it's consumed."""

    def __init__(self, inner: Any, acc: _StreamAccumulator, scope: _CallScope) -> None:
        self._pa_inner = inner
        self._pa_acc = acc
        self._pa_scope = scope
        self._pa_iter: Any = None

    def _pa_done(self, error: BaseException | None = None) -> None:
        self._pa_scope.finish(None if error else SimpleNamespace(), error, self._pa_acc.record())

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        if self._pa_iter is None:
            self._pa_iter = self._pa_inner.__aiter__()
        try:
            chunk = await self._pa_iter.__anext__()
        except StopAsyncIteration:
            self._pa_done()
            raise
        except BaseException as exc:
            self._pa_done(exc)
            raise
        self._pa_acc.add(chunk)
        return chunk

    async def __aenter__(self) -> Any:
        enter = getattr(self._pa_inner, "__aenter__", None)
        if enter is not None:
            await enter()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        self._pa_done(exc[1] if len(exc) > 1 else None)
        ex = getattr(self._pa_inner, "__aexit__", None)
        return (await ex(*exc)) if ex is not None else None

    async def aclose(self) -> Any:
        self._pa_done()
        fn = getattr(self._pa_inner, "aclose", None) or getattr(self._pa_inner, "close", None)
        if fn is None:
            return None
        res = fn()
        return (await res) if inspect.isawaitable(res) else res

    def __del__(self) -> None:
        with suppress(Exception):
            self._pa_done()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pa_inner, name)


# --------------------------------------------------------------------------- #
# Patching
# --------------------------------------------------------------------------- #


def instrument_method(
    cls: type, method_name: str, provider: str, *, kind: str = "llm", stream: bool = False
) -> bool:
    """Wrap ``cls.method_name`` so each call is recorded. Returns True if newly patched.

    Idempotent and defensive — safe to call on any class, including in tests.
    """
    try:
        original = cls.__dict__.get(method_name)
        if original is None:
            original = getattr(cls, method_name, None)
        if original is None or getattr(original, _PATCH_MARKER, False):
            return False
        if isinstance(original, (staticmethod, classmethod)):
            return False
        setattr(
            cls, method_name, _wrap(original, provider, kind, is_method=True, force_stream=stream)
        )
        return True
    except Exception as exc:  # patching must never raise
        debug("failed to instrument %s.%s: %s", getattr(cls, "__name__", cls), method_name, exc)
        return False


def instrument_function(module: Any, func_name: str, provider: str, *, kind: str = "llm") -> bool:
    """Wrap a module-level function such as ``litellm.completion``."""
    try:
        original = getattr(module, func_name, None)
        if original is None or getattr(original, _PATCH_MARKER, False):
            return False
        setattr(
            module, func_name, _wrap(original, provider, kind, is_method=False, force_stream=False)
        )
        return True
    except Exception as exc:
        debug("failed to instrument %s.%s: %s", getattr(module, "__name__", module), func_name, exc)
        return False


# (module, attribute, method-or-"" for module functions, provider, kind, force_stream)
_TARGETS: tuple[tuple[str, str, str, str, str, bool], ...] = (
    # OpenAI (also covers Azure OpenAI, OpenRouter, vLLM, Together, DeepSeek… via base_url)
    ("openai.resources.chat.completions", "Completions", "create", "openai", "llm", False),
    ("openai.resources.chat.completions", "AsyncCompletions", "create", "openai", "llm", False),
    ("openai.resources.chat.completions", "Completions", "parse", "openai", "llm", False),
    ("openai.resources.chat.completions", "AsyncCompletions", "parse", "openai", "llm", False),
    ("openai.resources.beta.chat.completions", "Completions", "parse", "openai", "llm", False),
    ("openai.resources.beta.chat.completions", "AsyncCompletions", "parse", "openai", "llm", False),
    ("openai.resources.responses", "Responses", "create", "openai", "llm", False),
    ("openai.resources.responses", "AsyncResponses", "create", "openai", "llm", False),
    ("openai.resources.responses", "Responses", "parse", "openai", "llm", False),
    ("openai.resources.responses", "AsyncResponses", "parse", "openai", "llm", False),
    ("openai.resources.completions", "Completions", "create", "openai", "llm", False),
    ("openai.resources.completions", "AsyncCompletions", "create", "openai", "llm", False),
    ("openai.resources.embeddings", "Embeddings", "create", "openai", "embedding", False),
    ("openai.resources.embeddings", "AsyncEmbeddings", "create", "openai", "embedding", False),
    # Anthropic
    ("anthropic.resources.messages", "Messages", "create", "anthropic", "llm", False),
    ("anthropic.resources.messages", "AsyncMessages", "create", "anthropic", "llm", False),
    ("anthropic.resources.beta.messages", "Messages", "create", "anthropic", "llm", False),
    ("anthropic.resources.beta.messages", "AsyncMessages", "create", "anthropic", "llm", False),
    # Google GenAI
    ("google.genai.models", "Models", "generate_content", "google", "llm", False),
    ("google.genai.models", "AsyncModels", "generate_content", "google", "llm", False),
    ("google.genai.models", "Models", "generate_content_stream", "google", "llm", True),
    ("google.genai.models", "AsyncModels", "generate_content_stream", "google", "llm", True),
    ("google.genai.models", "Models", "embed_content", "google", "embedding", False),
    # Mistral
    ("mistralai.chat", "Chat", "complete", "mistral", "llm", False),
    ("mistralai.chat", "Chat", "complete_async", "mistral", "llm", False),
    ("mistralai.chat", "Chat", "stream", "mistral", "llm", True),
    ("mistralai.chat", "Chat", "stream_async", "mistral", "llm", True),
    # Groq
    ("groq.resources.chat.completions", "Completions", "create", "groq", "llm", False),
    ("groq.resources.chat.completions", "AsyncCompletions", "create", "groq", "llm", False),
    # Ollama
    ("ollama", "Client", "chat", "ollama", "llm", False),
    ("ollama", "Client", "generate", "ollama", "llm", False),
    ("ollama", "AsyncClient", "chat", "ollama", "llm", False),
    ("ollama", "AsyncClient", "generate", "ollama", "llm", False),
    # LiteLLM (module functions; used by CrewAI, smolagents, DSPy, Aider…)
    ("litellm", "completion", "", "litellm", "llm", False),
    ("litellm", "acompletion", "", "litellm", "llm", False),
    ("litellm", "embedding", "", "litellm", "embedding", False),
    ("litellm", "aembedding", "", "litellm", "embedding", False),
)


def install_all() -> None:
    """Patch every SDK that is *already imported*. Cheap; safe to call often.

    SDKs imported later are picked up on the next call (from any span or
    ``@track`` invocation), so import order never matters.
    """
    if not instrumentation_enabled():
        return
    n_modules = len(sys.modules)
    if n_modules == _scan_state["modules"]:
        return  # nothing new imported since the last scan
    _scan_state["modules"] = n_modules
    from .tracing import patch_thread_pools

    patch_thread_pools()
    pending = [t for t in _TARGETS if (t[0], t[1], t[2]) not in _done_targets]
    if not pending:
        return
    with _install_lock:
        for module_path, attr, method, provider, kind, force_stream in pending:
            key = (module_path, attr, method)
            if key in _done_targets:
                continue
            if module_path.split(".")[0] not in sys.modules:
                continue  # SDK not imported (yet) — never import it ourselves
            try:
                module = importlib.import_module(module_path)
                if method:
                    cls = getattr(module, attr, None)
                    if cls is not None:
                        instrument_method(cls, method, provider, kind=kind, stream=force_stream)
                else:
                    instrument_function(module, attr, provider, kind=kind)
            except Exception as exc:  # layout changed in this SDK version
                debug("skipping %s.%s (%s)", module_path, attr, exc)
            _done_targets.add(key)
