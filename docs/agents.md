# Agents, tools & multi-step pipelines

A single LLM call is one row. An agent isn't: one request turns into a loop of
LLM calls, tool calls, retrievals, sub-agents and handoffs, often spread across
threads and asyncio tasks. PromptAnalyzer records all of that as a **trace**: a
tree of **spans**. The dashboard shows the tree with a timing waterfall, plus
token and cost totals for each subtree.

```
agent  support-bot                  2.1 s   Σ 3,412 tok  $0.0041
├─ llm      openai.chat gpt-4o       640 ms   1,204 tok   → lookup_order({"id": 7})
├─ tool     lookup_order              12 ms
├─ agent    refunds-subagent         1.3 s   Σ 2,208 tok
│  ├─ retriever  policy_search        80 ms
│  └─ llm   anthropic.chat sonnet    1.2 s   2,208 tok
└─ ...
```

Every span is stored as a row in `runs`, so tokens, cost, prompt versions,
search and export keep working as before. Only LLM spans carry tokens and cost,
so totals are never counted twice.

## How capture works (three layers)

| Layer | What it gives you | How to turn it on |
|---|---|---|
| **SDK instrumentation** | Every model call: prompts, full message list, response, **tool calls**, tokens, cost, errors, **streaming** | Automatic inside any span; `autolog()` for everywhere |
| **Native framework hooks** | Agent / chain / tool / retriever / handoff structure | `promptanalyzer.init()` or the specific `instrument_*` function |
| **OpenTelemetry bridge** | Anything that emits OTel GenAI, OpenInference or OpenLLMetry spans | `promptanalyzer.init()` or `setup_opentelemetry()` |

Every framework ends up calling a provider SDK, so the first layer captures
every model call no matter which framework made it. The other two layers add
the structure around those calls. When layers overlap, for example LangChain's
`ChatOpenAI` span sitting on top of the OpenAI SDK call, the duplicate is merged
and recorded once.

### Instrumented SDK methods

OpenAI: `chat.completions.create/parse`, `responses.create/parse`, `completions.create` and
`embeddings.create`, sync and async. The same methods cover Azure OpenAI, OpenRouter, vLLM,
Together, DeepSeek, Fireworks and any other OpenAI-compatible `base_url`.
Anthropic: `messages.create` and `beta.messages.create`.
Google GenAI: `models.generate_content(_stream)` and `embed_content`.
Mistral: `chat.complete/stream`. Groq: `chat.completions.create`.
Ollama: `chat` and `generate`.
LiteLLM: `completion`, `acompletion`, `embedding`.

Streaming responses are wrapped in a transparent proxy that rebuilds the text,
tool calls and usage once the stream has been consumed. SDKs are only patched
after your code imports them; PromptAnalyzer never imports them itself, and
import order does not matter.

## The one-liner

```python
import promptanalyzer

promptanalyzer.init(project="my-agent")
```

`init()` turns on SDK auto-logging. It also enables the LangChain/LangGraph,
OpenAI Agents SDK and OpenTelemetry bridges for whichever of those packages are
installed, and returns a dict saying what it enabled. Each part can be switched
off: `init(autolog=False, opentelemetry=False, ...)`.

## Your own agent code

`@track` handles agents with no extra setup. A function that makes one LLM call
is still stored as one run, exactly as before. A function that makes several
calls, calls tools, or calls other tracked functions becomes the root of a
trace:

```python
from promptanalyzer import span, track


@span(kind="tool")
def get_weather(city: str) -> dict: ...


@span(kind="retriever")
def search_docs(query: str) -> list[str]: ...


@track()  # inherits the project of whoever calls it
def researcher(topic): ...


@track("travel-agent")
def agent(question: str) -> str:
    while True:
        reply = client.chat.completions.create(model="gpt-4o", messages=msgs, tools=TOOLS)
        if not reply.choices[0].message.tool_calls:
            return reply.choices[0].message.content
        for call in reply.choices[0].message.tool_calls:
            msgs.append(run_tool(call))  # @span(kind="tool") functions nest automatically
```

Other building blocks:

```python
from promptanalyzer import current_span, trace, span

with trace("nightly-eval", project="evals"):  # explicit root span
    with span("rerank", kind="chain") as s:
        s.set_output(ranked)
        s.set_metadata(k=5)
    current_span()  # the active span, if any
```

* `span(...)` is both a context manager and a decorator, and works on sync,
  async, generator and async-generator functions.
* `kind` is free-form. The well-known kinds are `agent`, `llm`, `tool`, `chain`,
  `retriever`, `embedding`, `handoff`, `guardrail` and `function`.
* `log_span(...)` records a span that has already finished, for example one
  imported from another system.

### Concurrency

Spans live in a `ContextVar`, so they follow `await`, `asyncio.gather` and
`asyncio.create_task` automatically. `ThreadPoolExecutor.submit` is patched to
carry the active span into worker threads, and it only does this while a span
is active. For hand-made threads, wrap the target with
`promptanalyzer.wrap_context(fn)`.

## Frameworks

### LangChain and LangGraph

```python
from promptanalyzer.integrations.langchain import instrument_langchain

instrument_langchain(project="my-graph")  # every chain, agent and graph in the process
```

You can also pass `PromptAnalyzerCallbackHandler("my-graph")` in
`config={"callbacks": [...]}` for a single run. Graph nodes, chains, agents,
tools, retrievers and chat models each become a span. LangGraph node metadata
(`langgraph_node`, `langgraph_step`, `thread_id`) is kept. Internal runnables
that LangChain marks as hidden are skipped and their children are re-parented.

### OpenAI Agents SDK

```python
from promptanalyzer.integrations.openai_agents import instrument_openai_agents

instrument_openai_agents(project="support")
```

Agents, responses/generations, function tools, handoffs, guardrails, MCP tool
listing and custom spans keep the SDK's own tree. The processor is *added*, so
the SDK's default exporter keeps working.

### CrewAI, LlamaIndex, Pydantic AI, Google ADK, Strands, Semantic Kernel, AutoGen, smolagents, DSPy, Haystack, Agno…

Two options, and they combine:

1. **No setup.** These frameworks call OpenAI, Anthropic, Gemini, LiteLLM and
   other SDKs, so `promptanalyzer.init()` (or wrapping your entry point in
   `@track` / `trace()`) already records every LLM call, grouped under your
   span.
2. **Full structure through OpenTelemetry.** Turn on the framework's OTel
   instrumentation, then:

   ```python
   from promptanalyzer.integrations.otel import setup_opentelemetry

   setup_opentelemetry(project="research-crew")
   ```

   | Framework | Turn on its spans with |
   |---|---|
   | Pydantic AI | `Agent.instrument_all()` |
   | Google ADK, Strands, Semantic Kernel, AutoGen, MS Agent Framework | built-in OTel (on by default or via env flag) |
   | CrewAI, LlamaIndex, smolagents, DSPy, Haystack, Agno, Bedrock… | `openinference-instrumentation-<name>` |
   | anything with OpenLLMetry | `traceloop-sdk` instrumentors |

   The bridge maps `gen_ai.*`, OpenInference (`openinference.span.kind`,
   `llm.*`, `input.value`) and OpenLLMetry (`gen_ai.prompt.N.*`) attributes
   onto spans. SDK calls that PromptAnalyzer captures are nested under the
   active OTel span. When both describe the same LLM call, tokens are counted
   only once.

### Anything else (other languages, custom runtimes)

Use `log_span(...)` with your own IDs, or send OTel spans through the bridge.

## Dashboard

* **Traces**: one row per request, with span, LLM-call and tool-call counts,
  duration, total tokens, cost and errors.
* **Trace detail**: an indented tree with a timing waterfall. Click any span to
  see its prompts, the full conversation sent to the model, the tool calls it
  requested, its input/output, metadata and subtree totals.
* `GET /api/traces/{trace_id}` returns the same data as JSON.
* Run Logs still lists every span. Non-LLM spans carry a kind badge and a
  *view in trace* link.

## Upgrading

Existing databases are upgraded in place on first use: the new nullable
columns `trace_id`, `span_id`, `parent_span_id`, `kind`, `span_name` and
`started_at` are added. For PostgreSQL deployments managed with Alembic, run
`promptanalyzer migrate` (revision `7b3f9e2c4a10`). Old runs show up as
single-span traces and keep working everywhere.
