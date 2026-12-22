"""OpenAI Agents SDK integration (``pip install openai-agents``).

    from promptanalyzer.integrations.openai_agents import instrument_openai_agents
    instrument_openai_agents(project="travel-agent")

Agents, generations/responses, function tools, handoffs, guardrails, MCP tool
listing and custom spans are mirrored as PromptAnalyzer spans with the same
tree shape. The underlying OpenAI SDK call is folded into its response span.
"""

from __future__ import annotations

import contextlib
import contextvars
from datetime import datetime
from typing import Any

from ..logging_utils import debug
from ..normalize import NormalizedRecord
from ..tracing import Span, SpanKind, _current, finish_span, start_span

__all__ = ["PromptAnalyzerTracingProcessor", "instrument_openai_agents"]

_KIND = {
    "agent": SpanKind.AGENT,
    "function": SpanKind.TOOL,
    "generation": SpanKind.LLM,
    "response": SpanKind.LLM,
    "handoff": SpanKind.HANDOFF,
    "guardrail": SpanKind.GUARDRAIL,
    "mcp_tools": SpanKind.TOOL,
    "custom": SpanKind.FUNCTION,
    "task": SpanKind.CHAIN,
    "turn": SpanKind.CHAIN,
    "transcription": SpanKind.LLM,
    "speech": SpanKind.LLM,
    "speech_group": SpanKind.CHAIN,
}


class PromptAnalyzerTracingProcessor:
    """A ``agents.tracing.TracingProcessor`` that writes to PromptAnalyzer."""

    def __init__(self, project: str | None = None) -> None:
        self.project = project
        self._spans: dict[Any, tuple[Span, contextvars.Token[Any] | None, Span | None]] = {}

    # -- traces ------------------------------------------------------------ #

    def on_trace_start(self, trace: Any) -> None:
        try:
            tid = getattr(trace, "trace_id", None)
            sp = start_span(
                getattr(trace, "name", None) or "agent run",
                kind=SpanKind.CHAIN,
                project=self.project,
                span_id=tid,
                metadata={
                    k: v
                    for k, v in {
                        "group_id": getattr(trace, "group_id", None),
                        **(getattr(trace, "metadata", None) or {}),
                    }.items()
                    if v is not None
                },
            )
            if sp.project is None:
                sp.project = self.project
            self._spans[tid] = (sp, _current.set(sp), sp.parent)
        except Exception as exc:
            debug("agents trace start failed: %s", exc)

    def on_trace_end(self, trace: Any) -> None:
        self._finish(getattr(trace, "trace_id", None))

    # -- spans ------------------------------------------------------------- #

    def on_span_start(self, span: Any) -> None:
        try:
            data = span.span_data
            stype = getattr(data, "type", "custom")
            parent_key = getattr(span, "parent_id", None) or getattr(span, "trace_id", None)
            entry = self._spans.get(parent_key)
            parent = entry[0] if entry is not None else _current.get()
            sp = start_span(
                _name(data, stype),
                kind=_KIND.get(stype, SpanKind.FUNCTION),
                project=self.project,
                parent=parent,
                span_id=getattr(span, "span_id", None),
                absorb_llm=stype in ("response", "generation"),
                started_at=_ts(getattr(span, "started_at", None)),
            )
            self._spans[span.span_id] = (sp, _current.set(sp), parent)
        except Exception as exc:
            debug("agents span start failed: %s", exc)

    def on_span_end(self, span: Any) -> None:
        entry = self._spans.get(getattr(span, "span_id", None))
        if entry is not None:
            try:
                _apply(entry[0], span)
            except Exception as exc:
                debug("agents span parse failed: %s", exc)
        self._finish(getattr(span, "span_id", None))

    def _finish(self, key: str | None) -> None:
        entry = self._spans.pop(key, None) if key else None
        if entry is None:
            return
        sp, token, parent = entry
        if token is not None:
            try:
                _current.reset(token)
            except (ValueError, RuntimeError):
                _current.set(parent)
        finish_span(sp)

    def shutdown(self) -> None:
        for key in list(self._spans):
            self._finish(key)

    def force_flush(self) -> None:
        from ..storage import get_writer

        get_writer().flush(timeout=5.0)


def _name(data: Any, stype: str) -> str:
    if stype == "handoff":
        return f"handoff {getattr(data, 'from_agent', '?')} → {getattr(data, 'to_agent', '?')}"
    if stype in ("response", "generation"):
        model = getattr(data, "model", None)
        return f"{stype} {model}" if model else stype
    return getattr(data, "name", None) or stype


def _apply(sp: Span, span: Any) -> None:
    data = span.span_data
    stype = getattr(data, "type", "custom")
    err = getattr(span, "error", None)
    if err:
        msg = err.get("message") if isinstance(err, dict) else str(err)
        sp.set_error(str(msg))
        if isinstance(err, dict) and err.get("data"):
            sp.metadata["error_data"] = err["data"]
    if stype == "agent":
        sp.set_metadata(
            **{
                k: v
                for k, v in {
                    "tools": getattr(data, "tools", None),
                    "handoffs": getattr(data, "handoffs", None),
                    "output_type": getattr(data, "output_type", None),
                }.items()
                if v
            }
        )
    elif stype == "function":
        sp.set_input(_maybe_json(getattr(data, "input", None)))
        sp.set_output(getattr(data, "output", None))
        if getattr(data, "mcp_data", None):
            sp.metadata["mcp"] = data.mcp_data
    elif stype == "response":
        from ..extract import extract_llm

        resp = getattr(data, "response", None)
        inp = getattr(data, "input", None)
        req: dict[str, Any] = {"input": inp} if inp is not None else {}
        instructions = getattr(resp, "instructions", None)
        if isinstance(instructions, str):
            req["instructions"] = instructions
        sp.set_llm(extract_llm("openai", req, resp))
    elif stype == "generation":
        from ..adapters.base import extract_messages

        inp = list(getattr(data, "input", None) or [])
        system, user = extract_messages({"messages": inp})
        out = getattr(data, "output", None) or []
        text = None
        for item in out:
            if isinstance(item, dict) and item.get("content"):
                text = item["content"] if isinstance(item["content"], str) else str(item["content"])
        usage = getattr(data, "usage", None) or {}
        rec = NormalizedRecord(
            provider="openai",
            model=getattr(data, "model", None),
            system_prompt=system,
            user_prompt=user,
            response=text,
            input_tokens=usage.get("input_tokens") or usage.get("prompt_tokens"),
            output_tokens=usage.get("output_tokens") or usage.get("completion_tokens"),
        )
        if getattr(data, "model_config", None):
            rec.metadata["model_config"] = data.model_config
        sp.set_llm(rec)
    elif stype == "guardrail":
        sp.set_metadata(triggered=getattr(data, "triggered", None))
    elif stype == "handoff":
        sp.set_metadata(
            from_agent=getattr(data, "from_agent", None), to_agent=getattr(data, "to_agent", None)
        )
    elif stype == "mcp_tools":
        sp.set_metadata(server=getattr(data, "server", None))
        sp.set_output(getattr(data, "result", None))
    elif stype == "custom":
        sp.set_output(getattr(data, "data", None))
    elif stype not in _KIND:  # unknown future span type: keep its data
        with contextlib.suppress(Exception):
            sp.set_output(data.export())


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        import json

        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


_installed: PromptAnalyzerTracingProcessor | None = None


def instrument_openai_agents(project: str | None = None) -> PromptAnalyzerTracingProcessor:
    """Register the processor with the Agents SDK (alongside its default exporter)."""
    global _installed
    from agents import add_trace_processor

    from ..instrument import install_all

    install_all()
    if _installed is not None:
        _installed.project = project
        return _installed
    _installed = PromptAnalyzerTracingProcessor(project)
    add_trace_processor(_installed)  # type: ignore[arg-type, unused-ignore]
    return _installed
