"""The ``@track`` decorator — the entire public capture API.

Design guarantees:

* **Never crashes the caller.** All PromptAnalyzer logic is wrapped so that an
  internal error is logged and swallowed; the user's function result (or its
  exception) is always propagated faithfully.
* **Sub-millisecond overhead.** The only synchronous work is timing plus
  adapter extraction; persistence is handed to a background thread.
* **Sync and async.** Coroutine functions are wrapped with an async wrapper.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from .adapters import Adapter, GenericAdapter, detect_adapter, get_adapter
from .config import get_config
from .instrument import install_all
from .logging_utils import debug
from .normalize import NormalizedRecord
from .tracing import (
    Span,
    SpanKind,
    _current,
    _safe_reset,
    bound_arguments,
    finish_span,
    start_span,
)

__all__ = ["track"]

F = TypeVar("F", bound=Callable[..., Any])


def track(
    name: str | None = None,
    *,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    provider: str | None = None,
    project: str | None = None,
    kind: str | None = None,
    system: Callable[[tuple[Any, ...], dict[str, Any]], Any] | None = None,
    user: Callable[[tuple[Any, ...], dict[str, Any]], Any] | None = None,
    response: Callable[[Any], Any] | None = None,
    model: Callable[[tuple[Any, ...], dict[str, Any], Any], Any] | None = None,
) -> Callable[[F], F]:
    """Decorate an LLM-calling function — or a whole agent — to capture it.

    * A function that makes **one** LLM call is stored as a single run (prompt,
      response, model, tokens, cost, prompt version) — exactly as before.
    * A function that makes **several** LLM calls, calls tools, or calls other
      tracked/spanned functions (an agent loop, a chain, a graph) becomes a
      **trace**: this function is the parent span and every LLM call, tool and
      sub-agent is a child span, viewable as a tree in the dashboard.

    Parameters
    ----------
    name:
        Project name this function's runs are grouped under. Falls back to the
        ``PROMPTANALYZER_PROJECT`` environment variable, then ``"default"``.
        Nested tracked functions inherit the outer project unless given one.
    tags, metadata:
        Free-form labels and structured metadata stored with every run.
    provider:
        Force a specific adapter (e.g. ``"anthropic"``). When omitted the adapter
        is auto-detected from the return value.
    project:
        Explicit project name; takes precedence over ``name``.
    kind:
        Span kind when this function has children (default ``"agent"``),
        e.g. ``"chain"``, ``"tool"``, ``"retriever"``.
    system, user, response, model:
        Optional extractor callables enabling the generic adapter for custom
        libraries. Any provided extractor activates the generic adapter.
    """

    custom_extractors = any(x is not None for x in (system, user, response, model))

    def decorator(func: F) -> F:
        resolved_name = project or name
        func_name = getattr(func, "__name__", None)
        try:
            signature = inspect.signature(func)
        except (TypeError, ValueError):  # builtins / C functions
            signature = None

        def _resolve_adapter(args: tuple[Any, ...], kwargs: dict[str, Any], result: Any) -> Adapter:
            if custom_extractors:
                return GenericAdapter(
                    provider=provider,
                    system=system,
                    user=user,
                    response=response,
                    model=model,
                )
            if provider:
                chosen = get_adapter(provider)
                if chosen is not None:
                    return chosen
            return detect_adapter(args, kwargs, result)

        def _bound_kwargs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
            """Expose positional arguments by name so extractors can find them."""
            if signature is None:
                return kwargs
            try:
                bound = signature.bind_partial(*args, **kwargs)
                return dict(bound.arguments)
            except TypeError:
                return kwargs

        def _extract_direct(
            args: tuple[Any, ...], kwargs: dict[str, Any], result: Any
        ) -> NormalizedRecord:
            """Extract from the decorated function's own arguments / return value."""
            record = NormalizedRecord()
            eff_kwargs = _bound_kwargs(args, kwargs)
            try:
                adapter = _resolve_adapter(args, eff_kwargs, result)
                record.merge(adapter.from_call(args, eff_kwargs))
                if result is not None:
                    record.merge(adapter.from_response(result))
            except Exception as exc:  # extraction must never break tracking
                debug("adapter extraction failed: %s", exc)
            return record

        def _named_inputs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            if signature is None:
                return bound_arguments(func, args, kwargs)
            try:
                data = dict(signature.bind_partial(*args, **kwargs).arguments)
            except TypeError:
                return {"args": list(args), **kwargs}
            data.pop("self", None)
            data.pop("cls", None)
            return next(iter(data.values())) if len(data) == 1 else data

        def _open(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Span | None:
            if not get_config().enabled:
                return None
            try:
                install_all()
                sp = start_span(
                    func_name,
                    kind=kind or SpanKind.AGENT,
                    project=resolved_name,
                    tags=tags,
                    metadata=metadata,
                    function_name=func_name,
                    merge_single_llm=True,
                )
                if sp.project is None:
                    sp.project = get_config().project
                return sp
            except Exception as exc:
                debug("tracking failed to start: %s", exc)
                return None

        def _close(
            sp: Span | None,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            result: Any,
            error: BaseException | None,
        ) -> None:
            if sp is None:
                return
            try:
                has_llm_child = bool(sp._llm_children)
                has_children = has_llm_child or sp._other_children > 0
                if custom_extractors:
                    sp.set_llm(_extract_direct(args, kwargs, result))
                elif not has_children:
                    # No intercepted calls: the function returns/receives the
                    # LLM objects itself (or wraps an un-instrumented library).
                    # Parsed on the writer thread to keep the hot path cheap.
                    sp.defer_llm(lambda: _extract_direct(args, kwargs, result))
                if not has_children or (custom_extractors and not sp._other_children):
                    sp.kind = SpanKind.LLM if kind is None else kind
                will_merge = len(sp._llm_children) == 1 and sp._other_children == 0
                if has_children and not will_merge:
                    sp.set_input(_named_inputs(args, kwargs))
                    sp.set_output(result)
                finish_span(sp, error)
            except Exception as exc:  # final safety net
                debug("tracking failed: %s", exc)

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                sp = _open(args, kwargs)
                token = _current.set(sp) if sp is not None else None
                error: BaseException | None = None
                result: Any = None
                try:
                    result = await func(*args, **kwargs)
                    return result
                except BaseException as exc:  # noqa: BLE001 — re-raised below
                    error = exc
                    raise
                finally:
                    if token is not None:
                        _safe_reset(token, sp.parent if sp else None)
                    _close(sp, args, kwargs, result, error)

            return async_wrapper  # type: ignore[return-value]

        if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
            from .tracing import span as _span_cls

            wrapped = _span_cls(
                func_name,
                kind=kind or SpanKind.AGENT,
                project=resolved_name,
                tags=tags,
                metadata=metadata,
            )(func)
            return wrapped  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            sp = _open(args, kwargs)
            token = _current.set(sp) if sp is not None else None
            error: BaseException | None = None
            result: Any = None
            try:
                result = func(*args, **kwargs)
                return result
            except BaseException as exc:  # noqa: BLE001 — re-raised below
                error = exc
                raise
            finally:
                if token is not None:
                    _safe_reset(token, sp.parent if sp else None)
                _close(sp, args, kwargs, result, error)

        return sync_wrapper  # type: ignore[return-value]

    return decorator
