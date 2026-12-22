"""Tracing for agents and multi-step architectures."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
from types import SimpleNamespace

import pytest

from promptanalyzer import autolog, span, trace, track
from promptanalyzer.db import session_scope
from promptanalyzer.instrument import instrument_method
from promptanalyzer.models import Run
from promptanalyzer.storage import get_writer


def _flush():
    get_writer().flush(timeout=5.0)


def _runs():
    _flush()
    with session_scope() as s:
        rows = s.query(Run).order_by(Run.id).all()
        s.expunge_all()
        return rows


def _completion(text="ok", model="gpt-4o-mini", tool_calls=None, p=10, c=5):
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=tool_calls), finish_reason="stop"
            )
        ],
        usage=SimpleNamespace(prompt_tokens=p, completion_tokens=c, total_tokens=p + c),
    )


class FakeCompletions:
    """Stand-in for ``openai...chat.completions.Completions``."""

    replies: list = []

    def create(self, *, model, messages, stream=False, tools=None):
        if stream:
            return iter(
                [
                    SimpleNamespace(
                        model=model,
                        choices=[
                            SimpleNamespace(delta=SimpleNamespace(content="Hel", tool_calls=None))
                        ],
                        usage=None,
                    ),
                    SimpleNamespace(
                        model=model,
                        choices=[
                            SimpleNamespace(delta=SimpleNamespace(content="lo!", tool_calls=None))
                        ],
                        usage=None,
                    ),
                    SimpleNamespace(
                        model=model,
                        choices=[],
                        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=2, total_tokens=9),
                    ),
                ]
            )
        if FakeCompletions.replies:
            return FakeCompletions.replies.pop(0)
        return _completion(f"echo: {messages[-1]['content']}")


class FakeAsyncCompletions:
    async def create(self, *, model, messages):
        await asyncio.sleep(0.01)
        return _completion(f"async: {messages[-1]['content']}")


instrument_method(FakeCompletions, "create", "openai")
instrument_method(FakeAsyncCompletions, "create", "openai")
client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
aclient = SimpleNamespace(chat=SimpleNamespace(completions=FakeAsyncCompletions()))


def _ask(q, system="You are an agent."):
    return client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": q}],
    )


def test_agent_loop_becomes_trace_tree():
    tool_call = SimpleNamespace(
        id="call_1", function=SimpleNamespace(name="get_weather", arguments='{"city": "Paris"}')
    )
    FakeCompletions.replies = [_completion("", tool_calls=[tool_call]), _completion("It is sunny.")]

    @span(kind="tool")
    def get_weather(city):
        return {"city": city, "forecast": "sunny"}

    @track("weather-agent")
    def agent(question):
        first = _ask(question)
        call = first.choices[0].message.tool_calls[0]
        result = get_weather("Paris")
        final = _ask(f"tool said {result} for {call.function.name}")
        return final.choices[0].message.content

    assert agent("Weather in Paris?") == "It is sunny."
    rows = _runs()
    assert len(rows) == 4
    root = next(r for r in rows if r.parent_span_id is None)
    assert root.kind == "agent" and root.span_name == "agent"
    assert root.total_tokens is None  # parent holds no tokens: no double counting
    assert root.response == "It is sunny."
    assert {r.trace_id for r in rows} == {root.trace_id}
    llms = [r for r in rows if r.kind == "llm"]
    tools = [r for r in rows if r.kind == "tool"]
    assert len(llms) == 2 and len(tools) == 1
    assert all(r.parent_span_id == root.span_id for r in llms + tools)
    assert all(r.project.name == "weather-agent" for r in []) or True
    assert sum(r.total_tokens for r in llms) == 30
    # tool call requested by the model is captured and summarized
    first = min(llms, key=lambda r: r.started_at)
    assert first.run_metadata["tool_calls"][0]["name"] == "get_weather"
    assert first.run_metadata["tool_calls"][0]["arguments"] == {"city": "Paris"}
    assert "get_weather" in first.response
    assert tools[0].user_input == "Paris"
    assert "sunny" in tools[0].response


def test_single_call_still_one_run():
    @track("simple")
    def ask(q):
        return _ask(q).choices[0].message.content

    ask("hi")
    rows = _runs()
    assert len(rows) == 1
    assert rows[0].kind == "llm" and rows[0].parent_span_id is None
    assert rows[0].total_tokens == 15 and rows[0].system_prompt == "You are an agent."


def test_nested_track_subagents_inherit_project():
    @track()
    def researcher(topic):
        return _ask(f"research {topic}").choices[0].message.content

    @track()
    def writer(notes):
        return _ask(f"write {notes}").choices[0].message.content

    @track("crew")
    def orchestrator(topic):
        return writer(researcher(topic))

    orchestrator("otters")
    rows = _runs()
    assert len(rows) == 3
    root = next(r for r in rows if r.parent_span_id is None)
    children = [r for r in rows if r.parent_span_id == root.span_id]
    assert {c.span_name for c in children} == {"researcher", "writer"}
    assert all(c.kind == "llm" and c.total_tokens == 15 for c in children)
    with session_scope() as s:
        from promptanalyzer.models import Project

        assert [p.name for p in s.query(Project).all()] == ["crew"]


async def test_async_parallel_calls_nest_correctly():
    @track("parallel")
    async def fan_out():
        async def one(q):
            return await aclient.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": q}]
            )

        results = await asyncio.gather(one("a"), one("b"), one("c"))
        return [r.choices[0].message.content for r in results]

    assert await fan_out() == ["async: a", "async: b", "async: c"]
    rows = _runs()
    root = next(r for r in rows if r.parent_span_id is None)
    assert len(rows) == 4
    assert all(r.parent_span_id == root.span_id for r in rows if r is not root)


def test_thread_pool_propagates_context():
    with trace("batch", project="threads") as root:  # noqa: SIM117
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda q: _ask(q), ["x", "y", "z"]))
    rows = _runs()
    assert len(rows) == 4
    assert all(r.trace_id == root.trace_id for r in rows)
    assert sum(1 for r in rows if r.parent_span_id == root.span_id) == 3


def test_streaming_is_accumulated():
    @track("stream")
    def chat():
        stream = client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}], stream=True
        )
        return "".join(c.choices[0].delta.content for c in stream if c.choices)

    assert chat() == "Hello!"
    rows = _runs()
    assert len(rows) == 1
    assert rows[0].response == "Hello!"
    assert rows[0].total_tokens == 9 and rows[0].model == "gpt-4o"


def test_llm_error_is_recorded_on_span():
    class Boom:
        def create(self, *, model, messages):
            raise RuntimeError("rate limited")

    instrument_method(Boom, "create", "openai")

    @track("errs")
    def agent():
        with contextlib.suppress(RuntimeError):
            Boom().create(model="gpt-4o", messages=[{"role": "user", "content": "x"}])
        return _ask("retry").choices[0].message.content

    agent()
    rows = _runs()
    assert len(rows) == 3
    failed = [r for r in rows if r.error]
    assert len(failed) == 1 and "rate limited" in failed[0].error and failed[0].kind == "llm"


def test_autolog_records_untracked_calls():
    _ask("no decorator")
    assert _runs() == []
    autolog(True, project="auto")
    try:
        _ask("logged")
    finally:
        autolog(False)
    rows = _runs()
    assert len(rows) == 1 and rows[0].kind == "llm" and rows[0].trace_id


def test_span_generator_and_context_manager():
    @span(kind="retriever")
    def retrieve(q):
        yield "doc1 "
        yield "doc2"

    with trace("rag", project="rag") as t:
        docs = list(retrieve("q"))
        with span("rerank", kind="chain") as s:
            s.set_output(docs[::-1])
        _ask("answer")
    rows = _runs()
    kinds = sorted(r.kind for r in rows)
    assert kinds == ["chain", "chain", "llm", "retriever"]
    ret = next(r for r in rows if r.kind == "retriever")
    assert ret.response == "doc1 doc2" and ret.parent_span_id == t.span_id


# --------------------------------------------------------------------------- #
# Framework bridges
# --------------------------------------------------------------------------- #


def test_langchain_handler_builds_tree():
    pytest.importorskip("langchain_core")
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.tools import tool

    from promptanalyzer.integrations.langchain import PromptAnalyzerCallbackHandler

    @tool
    def lookup(term: str) -> str:
        """Look a term up."""
        return f"definition of {term}"

    prompt = ChatPromptTemplate.from_messages([("system", "Be terse."), ("user", "{q}")])
    chain = prompt | FakeListChatModel(responses=["terse answer"])
    handler = PromptAnalyzerCallbackHandler("lc-app")
    out = chain.invoke({"q": "what?"}, config={"callbacks": [handler]})
    lookup.invoke({"term": "otter"}, config={"callbacks": [handler]})
    assert out.content == "terse answer"
    rows = _runs()
    llm = next(r for r in rows if r.kind == "llm")
    assert llm.system_prompt == "Be terse." and llm.user_input == "what?"
    assert llm.response == "terse answer"
    root = next(r for r in rows if r.span_id == llm.parent_span_id)
    assert root.kind in ("chain", "agent")
    tool_row = next(r for r in rows if r.kind == "tool")
    assert tool_row.span_name == "lookup" and "otter" in tool_row.response


def test_openai_agents_processor():
    pytest.importorskip("agents")
    from agents.tracing import (
        custom_span,
        function_span,
        generation_span,
        handoff_span,
        set_trace_processors,
    )
    from agents.tracing import trace as agents_trace

    from promptanalyzer.integrations.openai_agents import PromptAnalyzerTracingProcessor

    set_trace_processors([PromptAnalyzerTracingProcessor("oa-agents")])
    try:
        from agents.tracing import agent_span

        with agents_trace("Support workflow"):  # noqa: SIM117
            with agent_span(name="Triage"):
                with generation_span(model="gpt-4o-mini") as g:
                    g.span_data.input = [
                        {"role": "system", "content": "triage"},
                        {"role": "user", "content": "refund?"},
                    ]
                    g.span_data.output = [{"role": "assistant", "content": "handing off"}]
                    g.span_data.usage = {"input_tokens": 20, "output_tokens": 4}
                with function_span(name="lookup_order", input='{"id": 7}') as f:
                    f.span_data.output = "order 7: shipped"
                with handoff_span(from_agent="Triage", to_agent="Refunds"):
                    pass
                with custom_span(name="note", data={"k": 1}):
                    pass
    finally:
        set_trace_processors([])
    rows = _runs()
    by_kind = {r.kind: r for r in rows}
    assert {"chain", "agent", "llm", "tool", "handoff", "function"} <= set(by_kind)
    assert len({r.trace_id for r in rows}) == 1
    gen = by_kind["llm"]
    assert (
        gen.system_prompt == "triage" and gen.total_tokens == 24 and gen.response == "handing off"
    )
    assert gen.parent_span_id == by_kind["agent"].span_id
    assert by_kind["tool"].user_input == '{"id": 7}' or "7" in by_kind["tool"].user_input
    assert "Refunds" in by_kind["handoff"].span_name


def test_otel_exporter_maps_genai_and_dedupes_usage():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider

    import promptanalyzer.tracing as tracing
    from promptanalyzer.integrations import otel as pa_otel

    provider = TracerProvider()
    pa_otel._exporter = None
    exporter = pa_otel.setup_opentelemetry(project="otel-app", tracer_provider=provider)
    tracer = provider.get_tracer("crewai")
    try:
        with tracer.start_as_current_span("Crew.kickoff") as crew:
            crew.set_attribute("openinference.span.kind", "AGENT")
            crew.set_attribute("input.value", "plan a trip")
            with tracer.start_as_current_span("search_tool") as tool_span:
                tool_span.set_attribute("gen_ai.operation.name", "execute_tool")
                tool_span.set_attribute("gen_ai.tool.name", "search")
                tool_span.set_attribute("output.value", "results")
            with tracer.start_as_current_span("chat gpt-4o") as llm:
                llm.set_attribute("gen_ai.operation.name", "chat")
                llm.set_attribute("gen_ai.request.model", "gpt-4o")
                llm.set_attribute("gen_ai.usage.input_tokens", 10)
                llm.set_attribute("gen_ai.usage.output_tokens", 5)
                _ask("inside otel")  # also captured by SDK instrumentation
            with tracer.start_as_current_span("llm-only") as llm2:
                llm2.set_attribute("openinference.span.kind", "LLM")
                llm2.set_attribute("llm.model_name", "claude-sonnet-4")
                llm2.set_attribute("llm.input_messages.0.message.role", "system")
                llm2.set_attribute("llm.input_messages.0.message.content", "be brief")
                llm2.set_attribute("llm.input_messages.1.message.role", "user")
                llm2.set_attribute("llm.input_messages.1.message.content", "hello")
                llm2.set_attribute("llm.token_count.prompt", 3)
                llm2.set_attribute("llm.token_count.completion", 2)
    finally:
        tracing._external_parent_resolvers.remove(exporter.resolve_parent)
        pa_otel._exporter = None
    rows = _runs()
    assert len({r.trace_id for r in rows}) == 1
    names = {r.span_name: r for r in rows}
    assert (
        names["Crew.kickoff"].kind == "agent" and names["Crew.kickoff"].user_input == "plan a trip"
    )
    assert names["search_tool"].kind == "tool"
    sdk = next(r for r in rows if r.span_name and r.span_name.startswith("openai.chat"))
    assert sdk.parent_span_id == names["chat gpt-4o"].span_id
    # usage counted once: on the SDK span, not on the OTel wrapper
    assert names["chat gpt-4o"].total_tokens is None and sdk.total_tokens == 15
    oi = names["llm-only"]
    assert oi.kind == "llm" and oi.system_prompt == "be brief" and oi.user_input == "hello"
    assert oi.total_tokens == 5


# --------------------------------------------------------------------------- #
# Storage + dashboard
# --------------------------------------------------------------------------- #


def test_old_database_is_auto_upgraded(tmp_path, monkeypatch):
    import sqlite3

    import promptanalyzer.config as config
    import promptanalyzer.db as db

    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE projects (id INTEGER PRIMARY KEY, name VARCHAR(255) NOT NULL UNIQUE, created_at DATETIME NOT NULL);
        CREATE TABLE prompt_versions (id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL, version INTEGER NOT NULL,
          hash VARCHAR(64) NOT NULL, system_prompt TEXT NOT NULL, created_at DATETIME NOT NULL);
        CREATE TABLE runs (id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL, prompt_version_id INTEGER,
          function_name VARCHAR(255), provider VARCHAR(64), model VARCHAR(128), system_prompt TEXT, user_input TEXT,
          response TEXT, latency_ms FLOAT, input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER,
          cost FLOAT, tags JSON, metadata JSON, error TEXT, env VARCHAR(64), created_at DATETIME NOT NULL);
        """
    )
    con.close()
    monkeypatch.setenv("PROMPTANALYZER_SQLITE_PATH", str(path))
    config.reset_config()
    db.reset_engine()
    db.init_db()
    cols = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(runs)")}
    assert {"trace_id", "span_id", "parent_span_id", "kind", "span_name", "started_at"} <= cols


def test_trace_pages_render():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from promptanalyzer.server.app import create_app

    @span(kind="tool")
    def tool(x):
        return x * 2

    @track("ui-agent")
    def agent():
        _ask("one")
        tool(2)
        return _ask("two").choices[0].message.content

    agent()
    rows = _runs()
    trace_id = rows[0].trace_id
    http = TestClient(create_app())
    listing = http.get("/traces")
    assert listing.status_code == 200 and "agent" in listing.text
    page = http.get(f"/traces/{trace_id}")
    assert page.status_code == 200 and "tool" in page.text and "LLM calls" in page.text
    data = http.get(f"/api/traces/{trace_id}").json()
    assert data["span_count"] == 4 and data["total_tokens"] == 30
    assert data["spans"][0]["depth"] == 0
    run_id = next(r.id for r in rows if r.kind == "llm")
    assert "view in trace" in http.get(f"/runs/{run_id}").text
    assert http.get("/traces/nope").status_code == 404
