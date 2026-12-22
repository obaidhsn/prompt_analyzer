"""Provider-agnostic extraction of one LLM call into a :class:`NormalizedRecord`.

Adapters handle each provider's main shape; this module layers universal
fallbacks on top so new SDK features and versions still get captured:

* OpenAI Responses API (``instructions`` / ``input`` / ``output_text``),
* Google GenAI ``config.system_instruction``,
* tool / function calls requested by the model (all major shapes),
* the full input message list and the tools offered, for agent debugging.

Everything is duck-typed and defensive — a failure yields missing fields, never
an exception.
"""

from __future__ import annotations

import json
from typing import Any

from .adapters import detect_adapter, get_adapter
from .adapters.base import _content_to_text, _get, extract_messages
from .logging_utils import debug
from .normalize import NormalizedRecord

__all__ = ["extract_llm", "extract_tool_calls", "summarize_tool_calls"]

_MAX_MESSAGES = 100


def extract_llm(provider: str | None, request: dict[str, Any], result: Any) -> NormalizedRecord:
    rec = NormalizedRecord(provider=provider)
    try:
        adapter = (get_adapter(provider) if provider else None) or detect_adapter(
            (), request, result
        )
        rec.merge(adapter.from_call((), request))
        if result is not None:
            rec.merge(adapter.from_response(result))
    except Exception as exc:
        debug("adapter extraction failed: %s", exc)
    try:
        _fallbacks(rec, request, result)
    except Exception as exc:
        debug("fallback extraction failed: %s", exc)
    if provider and rec.provider in (None, "", "openai") and provider != "openai":
        rec.provider = provider
    return rec


def _fallbacks(rec: NormalizedRecord, request: dict[str, Any], result: Any) -> None:
    if not rec.model:
        rec.model = request.get("model") or _get(result, "model")
    if not isinstance(rec.model, str) and rec.model is not None:
        rec.model = str(rec.model)

    # --- system prompt ---
    if not rec.system_prompt:
        system = request.get("instructions") or request.get("system_instruction")
        config = request.get("config")
        if system is None and config is not None:
            system = _get(config, "system_instruction")
        text = _as_text(system)
        if text:
            rec.system_prompt = text

    # --- user prompt ---
    if not rec.user_prompt:
        inp = request.get("input")
        if isinstance(inp, list):
            _, user = extract_messages({"messages": inp})
            rec.user_prompt = user
        elif inp is not None:
            rec.user_prompt = _as_text(inp)
        if not rec.user_prompt and request.get("contents") is not None:
            rec.user_prompt = _as_text(request.get("contents"))

    # --- response text ---
    if not rec.response and result is not None:
        text = _get(result, "output_text")
        if isinstance(text, str) and text:
            rec.response = text
        elif isinstance(_get(result, "message"), (dict, object)):  # ollama chat
            msg = _get(result, "message")
            content = _get(msg, "content") if msg is not None else None
            if isinstance(content, str) and content:
                rec.response = content

    # --- usage ---
    usage = _get(result, "usage") if result is not None else None
    if usage is not None:
        if rec.input_tokens is None:
            rec.input_tokens = _int(_get(usage, "input_tokens", "prompt_tokens"))
        if rec.output_tokens is None:
            rec.output_tokens = _int(_get(usage, "output_tokens", "completion_tokens"))
        if rec.total_tokens is None:
            rec.total_tokens = _int(_get(usage, "total_tokens"))
        cached = _get(usage, "cache_read_input_tokens")
        if cached is None:
            details = _get(usage, "prompt_tokens_details", "input_tokens_details")
            cached = _get(details, "cached_tokens") if details is not None else None
        if isinstance(cached, int) and cached:
            rec.metadata.setdefault("cached_tokens", cached)

    # --- tool calls requested by the model ---
    calls = extract_tool_calls(result) if result is not None else []
    if calls:
        rec.metadata.setdefault("tool_calls", calls)
        if not rec.response:
            rec.response = summarize_tool_calls(calls)

    stop = _stop_reason(result)
    if stop:
        rec.metadata.setdefault("finish_reason", stop)

    # --- the full conversation and tools offered (agent context) ---
    messages = request.get("messages")
    if messages is None and isinstance(request.get("input"), list):
        messages = request.get("input")
    if isinstance(messages, list) and len(messages) > 1:
        from .tracing import _jsonable

        rec.metadata.setdefault("messages", _jsonable(messages[-_MAX_MESSAGES:]))
    tools = request.get("tools")
    if isinstance(tools, list) and tools:
        names = [n for n in (_tool_name(t) for t in tools) if n]
        if names:
            rec.metadata.setdefault("tools", names)


def extract_tool_calls(result: Any) -> list[dict[str, Any]]:
    """Return ``[{"id", "name", "arguments"}]`` for every tool call in a response."""
    calls: list[dict[str, Any]] = []
    try:
        # OpenAI / LiteLLM / Groq / Mistral / vLLM chat completions
        choices = _get(result, "choices")
        if isinstance(choices, list) and choices:
            msg = _get(choices[0], "message")
            for tc in _get(msg, "tool_calls") or [] if msg is not None else []:
                fn = _get(tc, "function")
                calls.append(
                    {
                        "id": _get(tc, "id"),
                        "name": _get(fn, "name") if fn is not None else _get(tc, "name"),
                        "arguments": _parse_args(_get(fn, "arguments") if fn else None),
                    }
                )
            return calls
        # Anthropic content blocks
        content = _get(result, "content")
        if isinstance(content, list):
            for block in content:
                if _get(block, "type") == "tool_use":
                    calls.append(
                        {
                            "id": _get(block, "id"),
                            "name": _get(block, "name"),
                            "arguments": _get(block, "input"),
                        }
                    )
            if calls:
                return calls
        # OpenAI Responses API output items
        output = _get(result, "output")
        if isinstance(output, list):
            for item in output:
                if _get(item, "type") in ("function_call", "custom_tool_call"):
                    calls.append(
                        {
                            "id": _get(item, "call_id", "id"),
                            "name": _get(item, "name"),
                            "arguments": _parse_args(_get(item, "arguments", "input")),
                        }
                    )
            if calls:
                return calls
        # Google GenAI function calls
        fcs = _get(result, "function_calls")
        if isinstance(fcs, list):
            for fc in fcs:
                calls.append(
                    {"id": _get(fc, "id"), "name": _get(fc, "name"), "arguments": _get(fc, "args")}
                )
        # Ollama chat
        msg = _get(result, "message")
        if msg is not None and not calls:
            for tc in _get(msg, "tool_calls") or []:
                fn = _get(tc, "function")
                calls.append(
                    {"id": None, "name": _get(fn, "name"), "arguments": _get(fn, "arguments")}
                )
    except Exception as exc:
        debug("tool call extraction failed: %s", exc)
    from .tracing import _jsonable

    return [_jsonable(c) for c in calls if c.get("name")]


def summarize_tool_calls(calls: list[dict[str, Any]]) -> str:
    parts = []
    for c in calls:
        args = c.get("arguments")
        try:
            args_s = json.dumps(args, ensure_ascii=False, default=str)
        except Exception:
            args_s = str(args)
        if len(args_s) > 300:
            args_s = args_s[:300] + "…"
        parts.append(f"→ {c.get('name')}({args_s})")
    return "\n".join(parts)


def _stop_reason(result: Any) -> str | None:
    if result is None:
        return None
    reason = _get(result, "stop_reason")
    if reason is None:
        choices = _get(result, "choices")
        if isinstance(choices, list) and choices:
            reason = _get(choices[0], "finish_reason")
    return reason if isinstance(reason, str) else None


def _tool_name(tool: Any) -> str | None:
    name = _get(tool, "name")
    if name is None:
        fn = _get(tool, "function")
        name = _get(fn, "name") if fn is not None else None
    if name is None:
        decls = _get(tool, "function_declarations")
        if isinstance(decls, list):
            return ",".join(str(_get(d, "name")) for d in decls)
    return name if isinstance(name, str) else None


def _parse_args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    text = _content_to_text(value) if isinstance(value, list) else None
    if text:
        return text
    parts = _get(value, "parts")
    if isinstance(parts, list):
        return _content_to_text(parts)
    t = _get(value, "text")
    if isinstance(t, str):
        return t
    return str(value)


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None
