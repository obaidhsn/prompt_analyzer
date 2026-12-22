"""OpenTelemetry bridge — ingest GenAI spans from any instrumented framework.

    from promptanalyzer.integrations.otel import setup_opentelemetry
    setup_opentelemetry(project="research-crew")

Understands the three conventions agent frameworks emit:

* **OpenTelemetry GenAI semantic conventions** (``gen_ai.*``) — Pydantic AI,
  Google ADK, Strands, Semantic Kernel, AutoGen, Microsoft Agent Framework…
* **OpenInference** (``openinference.span.kind``, ``llm.*``, ``input.value``) —
  Arize instrumentors for CrewAI, LlamaIndex, smolagents, DSPy, Haystack, Agno,
  Bedrock, Mistral, Groq…
* **OpenLLMetry / Traceloop** (``gen_ai.prompt.N.*``, ``traceloop.span.kind``).

LLM SDK calls captured by PromptAnalyzer itself are nested under the current
OTel span; when an OTel span is itself an LLM span, token usage is counted on
exactly one of the two so totals never double.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from ..logging_utils import debug
from ..normalize import NormalizedRecord
from ..tracing import SpanKind, _external_parent_resolvers, log_span

__all__ = ["PromptAnalyzerSpanExporter", "setup_opentelemetry", "span_to_record"]

_OI_KIND = {
    "llm": SpanKind.LLM,
    "chain": SpanKind.CHAIN,
    "tool": SpanKind.TOOL,
    "agent": SpanKind.AGENT,
    "retriever": SpanKind.RETRIEVER,
    "embedding": SpanKind.EMBEDDING,
    "reranker": SpanKind.RETRIEVER,
    "guardrail": SpanKind.GUARDRAIL,
    "evaluator": SpanKind.FUNCTION,
    "workflow": SpanKind.CHAIN,
    "task": SpanKind.CHAIN,
}
_GENAI_OP_KIND = {
    "chat": SpanKind.LLM,
    "text_completion": SpanKind.LLM,
    "generate_content": SpanKind.LLM,
    "embeddings": SpanKind.EMBEDDING,
    "execute_tool": SpanKind.TOOL,
    "invoke_agent": SpanKind.AGENT,
    "create_agent": SpanKind.AGENT,
}


def _hex_trace(v: int) -> str:
    return format(v, "032x")


def _hex_span(v: int) -> str:
    return format(v, "016x")


def _is_llm_attrs(attrs: Any) -> bool:
    if not attrs:
        return False
    kind = str(attrs.get("openinference.span.kind", "")).lower()
    if kind:
        return kind == "llm"
    op = attrs.get("gen_ai.operation.name")
    if op:
        return _GENAI_OP_KIND.get(str(op)) == SpanKind.LLM
    return "gen_ai.request.model" in attrs or "llm.model_name" in attrs


class PromptAnalyzerSpanExporter(SpanExporter):
    """OTel exporter writing spans into the PromptAnalyzer database."""

    def __init__(self, project: str | None = None) -> None:
        self.project = project
        self._sdk_parents: set[str] = set()
        self._lock = threading.Lock()

    # Called by PromptAnalyzer's SDK instrumentation when no PA span is active.
    def resolve_parent(self) -> tuple[str, str, str | None] | None:
        span = otel_trace.get_current_span()
        ctx = span.get_span_context()
        if not ctx.is_valid:
            return None
        sid = _hex_span(ctx.span_id)
        if _is_llm_attrs(getattr(span, "attributes", None)):
            with self._lock:
                self._sdk_parents.add(sid)
        return _hex_trace(ctx.trace_id), sid, self.project

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for s in spans:
            try:
                self._export_one(s)
            except Exception as exc:
                debug("otel span export failed: %s", exc)
        return SpanExportResult.SUCCESS

    def _export_one(self, s: ReadableSpan) -> None:
        ctx = s.get_span_context()
        assert ctx is not None
        sid = _hex_span(ctx.span_id)
        kind, rec, inp, out, meta = span_to_record(s)
        with self._lock:
            sdk_child = sid in self._sdk_parents
            self._sdk_parents.discard(sid)
        if sdk_child:  # usage was already recorded on the captured SDK call
            rec.input_tokens = rec.output_tokens = rec.total_tokens = None
            rec.cost = None
            meta["usage_recorded_on_child"] = True
        project = self.project
        if project is None:
            res = getattr(s, "resource", None)
            svc = res.attributes.get("service.name") if res is not None else None
            if svc and not str(svc).startswith("unknown_service"):
                project = str(svc)
        error = None
        status = getattr(s, "status", None)
        if status is not None and getattr(status.status_code, "name", "") == "ERROR":
            error = status.description or "error"
            for ev in getattr(s, "events", ()) or ():
                if ev.name == "exception":
                    a = ev.attributes or {}
                    error = (
                        f"{a.get('exception.type', 'Exception')}: {a.get('exception.message', '')}"
                    )
        start = s.start_time or 0
        end = s.end_time or start
        log_span(
            name=s.name,
            kind=kind,
            project=project,
            trace_id=_hex_trace(ctx.trace_id),
            span_id=sid,
            parent_id=_hex_span(s.parent.span_id) if s.parent is not None else None,
            record=rec,
            input=inp,
            output=out,
            error=error,
            started_at=datetime.fromtimestamp(start / 1e9, tz=timezone.utc),
            latency_ms=(end - start) / 1e6,
            metadata=meta,
        )

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        from ..storage import get_writer

        get_writer().flush(timeout=timeout_millis / 1000)
        return True


def span_to_record(s: Any) -> tuple[str, NormalizedRecord, Any, Any, dict[str, Any]]:
    """Map one OTel span's attributes → (kind, llm record, input, output, metadata)."""
    a: dict[str, Any] = dict(getattr(s, "attributes", None) or {})
    oi = str(a.get("openinference.span.kind") or a.get("traceloop.span.kind") or "").lower()
    op = a.get("gen_ai.operation.name")
    if oi in _OI_KIND:
        kind = _OI_KIND[oi]
    elif op and str(op) in _GENAI_OP_KIND:
        kind = _GENAI_OP_KIND[str(op)]
    elif "gen_ai.request.model" in a or "llm.model_name" in a:
        kind = SpanKind.LLM
    else:
        kind = SpanKind.FUNCTION

    rec = NormalizedRecord(
        provider=_first(a, "gen_ai.provider.name", "gen_ai.system", "llm.provider", "llm.system"),
        model=_first(a, "gen_ai.response.model", "gen_ai.request.model", "llm.model_name"),
        input_tokens=_int(
            _first(
                a,
                "gen_ai.usage.input_tokens",
                "gen_ai.usage.prompt_tokens",
                "llm.token_count.prompt",
            )
        ),
        output_tokens=_int(
            _first(
                a,
                "gen_ai.usage.output_tokens",
                "gen_ai.usage.completion_tokens",
                "llm.token_count.completion",
            )
        ),
        total_tokens=_int(_first(a, "llm.token_count.total", "llm.usage.total_tokens")),
    )

    messages = _input_messages(a)
    for m in messages:
        if m.get("role") == "system" and rec.system_prompt is None:
            rec.system_prompt = m.get("content")
        elif m.get("role") == "user":
            rec.user_prompt = m.get("content")
    sys_instr = a.get("gen_ai.system_instructions")
    if rec.system_prompt is None and sys_instr:
        rec.system_prompt = _parts_text(_loads(sys_instr))
    outputs = _output_messages(a)
    if outputs:
        rec.response = (
            "\n".join(m.get("content") or "" for m in outputs if m.get("content")) or None
        )
    if len(messages) > 1:
        rec.metadata["messages"] = messages[-100:]

    inp = (
        _loads(a.get("input.value"))
        if "input.value" in a
        else _loads(a.get("gen_ai.tool.call.arguments") or a.get("traceloop.entity.input"))
    )
    out = (
        _loads(a.get("output.value"))
        if "output.value" in a
        else _loads(a.get("gen_ai.tool.call.result") or a.get("traceloop.entity.output"))
    )
    if kind == SpanKind.LLM:
        if rec.user_prompt is None and isinstance(inp, str):
            rec.user_prompt = inp
        if rec.response is None and isinstance(out, str):
            rec.response = out

    meta: dict[str, Any] = {}
    for key in (
        "gen_ai.agent.name",
        "gen_ai.tool.name",
        "tool.name",
        "gen_ai.conversation.id",
        "session.id",
        "user.id",
        "gen_ai.response.finish_reasons",
        "gen_ai.request.temperature",
    ):
        if key in a:
            meta[key.split(".", 1)[-1] if key.startswith("gen_ai.") else key] = a[key]
    meta["otel.scope"] = getattr(getattr(s, "instrumentation_scope", None), "name", None)
    return kind, rec, inp, out, {k: v for k, v in meta.items() if v is not None}


def _input_messages(a: dict[str, Any]) -> list[dict[str, Any]]:
    raw = a.get("gen_ai.input.messages")
    if raw:
        return _norm_msgs(_loads(raw))
    msgs = _indexed(a, "llm.input_messages.", ".message.role", ".message.content")
    if msgs:
        return msgs
    return _indexed(a, "gen_ai.prompt.", ".role", ".content")


def _output_messages(a: dict[str, Any]) -> list[dict[str, Any]]:
    raw = a.get("gen_ai.output.messages")
    if raw:
        return _norm_msgs(_loads(raw))
    msgs = _indexed(a, "llm.output_messages.", ".message.role", ".message.content")
    if msgs:
        return msgs
    return _indexed(a, "gen_ai.completion.", ".role", ".content")


def _indexed(
    a: dict[str, Any], prefix: str, role_sfx: str, content_sfx: str
) -> list[dict[str, Any]]:
    out = []
    i = 0
    while f"{prefix}{i}{role_sfx}" in a or f"{prefix}{i}{content_sfx}" in a:
        out.append(
            {"role": a.get(f"{prefix}{i}{role_sfx}"), "content": a.get(f"{prefix}{i}{content_sfx}")}
        )
        i += 1
    return out


def _norm_msgs(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    out = []
    for m in value:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if content is None and "parts" in m:
            content = _parts_text(m["parts"])
        out.append(
            {
                "role": m.get("role"),
                "content": content
                if isinstance(content, str) or content is None
                else json.dumps(content, default=str),
            }
        )
    return out


def _parts_text(parts: Any) -> str | None:
    if isinstance(parts, str):
        return parts
    if isinstance(parts, list):
        texts = []
        for p in parts:
            if isinstance(p, dict):
                t = p.get("content") or p.get("text")
                if isinstance(t, str):
                    texts.append(t)
                elif p.get("type") == "tool_call":
                    texts.append(
                        f"→ {p.get('name')}({json.dumps(p.get('arguments'), default=str)})"
                    )
            elif isinstance(p, str):
                texts.append(p)
        return "\n".join(texts) or None
    return None


def _loads(v: Any) -> Any:
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _first(a: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if a.get(k) not in (None, ""):
            return a[k]
    return None


def _int(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


_exporter: PromptAnalyzerSpanExporter | None = None


def setup_opentelemetry(
    project: str | None = None, tracer_provider: Any = None
) -> PromptAnalyzerSpanExporter:
    """Attach PromptAnalyzer to an OTel tracer provider (global by default)."""
    global _exporter
    from ..instrument import install_all

    install_all()
    if _exporter is not None:
        _exporter.project = project or _exporter.project
        return _exporter
    provider = tracer_provider or otel_trace.get_tracer_provider()
    if not hasattr(provider, "add_span_processor"):
        provider = TracerProvider()
        otel_trace.set_tracer_provider(provider)
    exporter = PromptAnalyzerSpanExporter(project)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    _external_parent_resolvers.append(exporter.resolve_parent)
    _exporter = exporter
    return exporter
