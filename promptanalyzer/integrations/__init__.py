"""Framework bridges.

PromptAnalyzer captures agents at three layers, so it works with any framework:

1. **SDK layer** (automatic): every OpenAI / Anthropic / Gemini / Mistral / Groq /
   Ollama / LiteLLM call becomes an ``llm`` span. Every framework ends up here.
2. **Native framework hooks** (structure): agents, tools, chains, handoffs —
   :mod:`.langchain` (LangChain + LangGraph), :mod:`.openai_agents`
   (OpenAI Agents SDK).
3. **OpenTelemetry** (universal): :mod:`.otel` ingests any OTel GenAI /
   OpenInference / OpenLLMetry spans — CrewAI, LlamaIndex, Pydantic AI, Google
   ADK, Strands, Semantic Kernel, Haystack, AutoGen, smolagents, DSPy, Mastra…

:func:`promptanalyzer.init` wires up everything that is installed in one call.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from ..logging_utils import debug

__all__ = ["init"]


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def init(
    project: str | None = None,
    *,
    autolog: bool = True,
    langchain: bool | None = None,
    openai_agents: bool | None = None,
    opentelemetry: bool | None = None,
) -> dict[str, bool]:
    """Turn on tracing for every installed framework. Returns what was enabled.

    ``None`` means "enable if the package is installed". OpenTelemetry is only
    auto-enabled when ``opentelemetry-sdk`` is installed; it attaches to the
    global tracer provider (creating one if none is configured).
    """
    from ..instrument import autolog as _autolog
    from ..instrument import install_all

    enabled: dict[str, bool] = {"sdk": True}
    install_all()
    if autolog:
        _autolog(True, project=project)
    enabled["autolog"] = autolog

    def _try(flag: bool | None, pkg: str, name: str, fn: Any) -> None:
        if flag is False or (flag is None and not _installed(pkg)):
            enabled[name] = False
            return
        try:
            fn()
            enabled[name] = True
        except Exception as exc:
            debug("could not enable %s integration: %s", name, exc)
            enabled[name] = False

    def _lc() -> None:
        from .langchain import instrument_langchain

        instrument_langchain(project=project)

    def _oa() -> None:
        from .openai_agents import instrument_openai_agents

        instrument_openai_agents(project=project)

    def _ot() -> None:
        from .otel import setup_opentelemetry

        setup_opentelemetry(project=project)

    _try(langchain, "langchain_core", "langchain", _lc)
    _try(openai_agents, "agents", "openai_agents", _oa)
    _try(opentelemetry, "opentelemetry.sdk", "opentelemetry", _ot)
    return enabled
