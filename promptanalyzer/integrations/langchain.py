"""LangChain / LangGraph integration via the callback system.

Usage — globally (every chain, agent and graph in the process)::

    from promptanalyzer.integrations.langchain import instrument_langchain
    instrument_langchain(project="my-agent")

or per call::

    from promptanalyzer.integrations.langchain import PromptAnalyzerCallbackHandler
    graph.invoke(inputs, config={"callbacks": [PromptAnalyzerCallbackHandler("my-agent")]})

Chains, LangGraph nodes, agents, tools, retrievers and LLM calls each become a
span. The underlying SDK call (OpenAI, Anthropic…) is folded into the LLM span
rather than recorded twice. Internal plumbing runnables LangChain marks as
hidden are skipped and their children re-parented.
"""

from __future__ import annotations

import contextvars
from contextvars import ContextVar
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from ..logging_utils import debug
from ..normalize import NormalizedRecord
from ..tracing import Span, SpanKind, _current, finish_span, start_span

__all__ = ["PromptAnalyzerCallbackHandler", "instrument_langchain"]

_ROLE = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool", "function": "tool"}
_AGENT_NAMES = ("agentexecutor", "langgraph", "agent", "react")


class PromptAnalyzerCallbackHandler(BaseCallbackHandler):
    """Maps LangChain run events onto PromptAnalyzer spans."""

    run_inline = True  # keep async callbacks in the caller's context
    raise_error = False

    def __init__(
        self,
        project: str | None = None,
        *,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.project = project
        self.tags = tags
        self.extra_metadata = metadata or {}
        self._spans: dict[UUID, tuple[Span | None, contextvars.Token[Any] | None, Span | None]] = {}

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    def _parent(self, parent_run_id: UUID | None) -> Span | None:
        if parent_run_id is not None and parent_run_id in self._spans:
            sp, _, alias = self._spans[parent_run_id]
            return sp or alias
        return _current.get()

    def _start(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        name: str,
        kind: str,
        *,
        input: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        absorb: bool = False,
    ) -> Span | None:
        try:
            parent = self._parent(parent_run_id)
            if tags and any(t.startswith("langsmith:hidden") for t in tags):
                self._spans[run_id] = (None, None, parent)
                return None
            meta = {**self.extra_metadata}
            for k, v in (metadata or {}).items():
                if k.startswith(("langgraph_", "ls_")) or k in ("thread_id", "checkpoint_ns"):
                    meta[k] = v
            sp = start_span(
                name,
                kind=kind,
                project=self.project,
                parent=parent,
                new_trace=parent is None,
                tags=self.tags,
                metadata=meta,
                input=input,
                absorb_llm=absorb,
            )
            if sp.project is None:
                sp.project = self.project
            token = _current.set(sp)
            self._spans[run_id] = (sp, token, parent)
            return sp
        except Exception as exc:
            debug("langchain span start failed: %s", exc)
            return None

    def _end(
        self, run_id: UUID, *, output: Any = None, error: BaseException | None = None
    ) -> Span | None:
        entry = self._spans.pop(run_id, None)
        if entry is None:
            return None
        sp, token, parent = entry
        if sp is None:
            return None
        try:
            if token is not None:
                try:
                    _current.reset(token)
                except (ValueError, RuntimeError):
                    _current.set(parent)
            if output is not None:
                sp.set_output(output)
            finish_span(sp, error)
        except Exception as exc:
            debug("langchain span end failed: %s", exc)
        return sp

    @staticmethod
    def _name(serialized: dict[str, Any] | None, kwargs: dict[str, Any], default: str) -> str:
        if kwargs.get("name"):
            return str(kwargs["name"])
        if serialized:
            if serialized.get("name"):
                return str(serialized["name"])
            ident = serialized.get("id")
            if isinstance(ident, list) and ident:
                return str(ident[-1])
        return default

    # ------------------------------------------------------------------ #
    # chains / graphs / agents
    # ------------------------------------------------------------------ #

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = self._name(serialized, kwargs, "chain")
        lname = name.lower()
        kind = SpanKind.AGENT if any(a in lname for a in _AGENT_NAMES) else SpanKind.CHAIN
        if parent_run_id is None and kind == SpanKind.CHAIN and _current.get() is None:
            kind = SpanKind.AGENT if "graph" in lname else kind
        self._start(
            run_id, parent_run_id, name, kind, input=_simplify(inputs), tags=tags, metadata=metadata
        )

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, output=_simplify(outputs))

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    def on_agent_action(self, action: Any, *, run_id: UUID, **kwargs: Any) -> None:
        sp = self._spans.get(run_id, (None, None, None))[0]
        if sp is not None:
            sp.metadata.setdefault("agent_actions", []).append(
                {
                    "tool": getattr(action, "tool", None),
                    "input": _simplify(getattr(action, "tool_input", None)),
                }
            )

    def on_agent_finish(self, finish: Any, *, run_id: UUID, **kwargs: Any) -> None:
        sp = self._spans.get(run_id, (None, None, None))[0]
        if sp is not None:
            sp.set_output(_simplify(getattr(finish, "return_values", None)))

    # ------------------------------------------------------------------ #
    # LLMs
    # ------------------------------------------------------------------ #

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        msgs = messages[0] if messages else []
        rec = _record_from_start(serialized, kwargs, metadata)
        system, user = None, None
        for m in msgs:
            role = _ROLE.get(getattr(m, "type", ""), getattr(m, "type", None))
            text = _text(getattr(m, "content", None))
            if role == "system" and system is None:
                system = text
            elif role == "user":
                user = text
        rec.system_prompt, rec.user_prompt = system, user
        if len(msgs) > 1:
            rec.metadata["messages"] = [
                {
                    "role": _ROLE.get(getattr(m, "type", ""), getattr(m, "type", None)),
                    "content": _text(getattr(m, "content", None)),
                }
                for m in msgs[-100:]
            ]
        sp = self._start(
            run_id,
            parent_run_id,
            self._name(serialized, kwargs, "chat_model"),
            SpanKind.LLM,
            tags=tags,
            metadata=metadata,
            absorb=True,
        )
        if sp is not None:
            sp.set_llm(rec)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        rec = _record_from_start(serialized, kwargs, metadata)
        rec.user_prompt = prompts[-1] if prompts else None
        sp = self._start(
            run_id,
            parent_run_id,
            self._name(serialized, kwargs, "llm"),
            SpanKind.LLM,
            tags=tags,
            metadata=metadata,
            absorb=True,
        )
        if sp is not None:
            sp.set_llm(rec)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        sp = self._spans.get(run_id, (None, None, None))[0]
        if sp is not None:
            try:
                sp.set_llm(_record_from_result(response))
            except Exception as exc:
                debug("langchain llm result parse failed: %s", exc)
        self._end(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    # ------------------------------------------------------------------ #
    # tools / retrievers
    # ------------------------------------------------------------------ #

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start(
            run_id,
            parent_run_id,
            self._name(serialized, kwargs, "tool"),
            SpanKind.TOOL,
            input=inputs if inputs is not None else input_str,
            tags=tags,
            metadata=metadata,
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, output=_simplify(getattr(output, "content", output)))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start(
            run_id,
            parent_run_id,
            self._name(serialized, kwargs, "retriever"),
            SpanKind.RETRIEVER,
            input=query,
            tags=tags,
            metadata=metadata,
        )

    def on_retriever_end(self, documents: Any, *, run_id: UUID, **kwargs: Any) -> None:
        docs = [
            {
                "content": (getattr(d, "page_content", str(d)) or "")[:2000],
                "metadata": getattr(d, "metadata", None),
            }
            for d in list(documents or [])[:50]
        ]
        self._end(run_id, output=docs)

    def on_retriever_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)


def _record_from_start(
    serialized: dict[str, Any] | None, kwargs: dict[str, Any], metadata: dict[str, Any] | None
) -> NormalizedRecord:
    params = kwargs.get("invocation_params") or {}
    meta = metadata or {}
    model = (
        params.get("model")
        or params.get("model_name")
        or params.get("model_id")
        or meta.get("ls_model_name")
    )
    provider = meta.get("ls_provider") or params.get("_type")
    rec = NormalizedRecord(
        provider=str(provider) if provider else None, model=str(model) if model else None
    )
    tools = params.get("tools")
    if isinstance(tools, list) and tools:
        names = []
        for t in tools:
            if isinstance(t, dict):
                names.append(t.get("name") or (t.get("function") or {}).get("name"))
        rec.metadata["tools"] = [n for n in names if n]
    return rec


def _record_from_result(response: Any) -> NormalizedRecord:
    rec = NormalizedRecord()
    gens = getattr(response, "generations", None) or []
    first = gens[0][0] if gens and gens[0] else None
    if first is not None:
        message = getattr(first, "message", None)
        rec.response = _text(getattr(message, "content", None)) if message is not None else None
        if not rec.response:
            rec.response = getattr(first, "text", None) or None
        usage = getattr(message, "usage_metadata", None) if message is not None else None
        if isinstance(usage, dict):
            rec.input_tokens = usage.get("input_tokens")
            rec.output_tokens = usage.get("output_tokens")
            rec.total_tokens = usage.get("total_tokens")
        calls = getattr(message, "tool_calls", None) if message is not None else None
        if calls:
            from ..extract import summarize_tool_calls

            tc = [
                {"id": c.get("id"), "name": c.get("name"), "arguments": c.get("args")}
                for c in calls
                if isinstance(c, dict)
            ]
            rec.metadata["tool_calls"] = tc
            if not rec.response:
                rec.response = summarize_tool_calls(tc)
        resp_meta = getattr(message, "response_metadata", None) if message is not None else None
        if isinstance(resp_meta, dict) and resp_meta.get("model_name"):
            rec.model = resp_meta["model_name"]
    out = getattr(response, "llm_output", None) or {}
    if isinstance(out, dict):
        usage = out.get("token_usage") or out.get("usage") or {}
        if isinstance(usage, dict):
            rec.input_tokens = (
                rec.input_tokens or usage.get("prompt_tokens") or usage.get("input_tokens")
            )
            rec.output_tokens = (
                rec.output_tokens or usage.get("completion_tokens") or usage.get("output_tokens")
            )
            rec.total_tokens = rec.total_tokens or usage.get("total_tokens")
        rec.model = rec.model or out.get("model_name") or out.get("model")
    return rec


def _text(content: Any) -> str | None:
    from ..adapters.base import _content_to_text

    return _content_to_text(content)


def _simplify(value: Any) -> Any:
    """Make LangChain messages/state JSON-friendly and readable."""
    if hasattr(value, "type") and hasattr(value, "content") and not isinstance(value, dict):
        return {"role": _ROLE.get(value.type, value.type), "content": _text(value.content)}
    if isinstance(value, dict):
        return {k: _simplify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_simplify(v) for v in value]
    return value


_handler_var: ContextVar[PromptAnalyzerCallbackHandler | None] | None = None


def instrument_langchain(
    project: str | None = None, **kwargs: Any
) -> PromptAnalyzerCallbackHandler:
    """Attach a PromptAnalyzer handler to *every* LangChain / LangGraph run."""
    global _handler_var
    from langchain_core.tracers.context import register_configure_hook

    from ..instrument import install_all

    install_all()
    handler = PromptAnalyzerCallbackHandler(project, **kwargs)
    if _handler_var is None:
        _handler_var = ContextVar("promptanalyzer_langchain_handler", default=handler)
        register_configure_hook(_handler_var, inheritable=True)
    else:  # re-configure: swap the process-wide default
        _handler_var.set(handler)
    return handler
