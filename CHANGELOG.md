# Changelog

All notable changes to PromptAnalyzer are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-22

### Added
- **Tracing for agents and multi-step architectures.** Runs are now spans in a
  trace tree (`trace_id`, `span_id`, `parent_span_id`, `kind`). A tracked function
  with several LLM calls, tool calls or nested tracked functions becomes a trace;
  single-call functions are still stored as one run.
- `span()` / `trace()` context managers and decorators (sync, async, generators),
  `current_span()`, `log_span()`, `wrap_context()`, `SpanKind`.
- `promptanalyzer.init()` enables every installed integration in one call, and
  `autolog()` (or `PROMPTANALYZER_AUTOLOG=true`) records LLM calls made outside
  `@track`.
- Every SDK call becomes its own `llm` span (previously only the last call of a
  tracked function was kept). New instrumentation targets: OpenAI Responses,
  legacy Completions, Embeddings and `parse`; Anthropic beta; Google GenAI; Mistral;
  Groq; Ollama; LiteLLM. Nested SDK calls (LiteLLM → OpenAI) are de-duplicated.
- Streaming responses (sync and async) are captured: text, tool calls and usage.
- Tool calls requested by the model, the full input conversation, offered tools,
  finish reason and cached tokens are stored with each LLM span.
- Integrations: LangChain/LangGraph callback handler, OpenAI Agents SDK tracing
  processor, and an OpenTelemetry exporter understanding GenAI semantic
  conventions, OpenInference and OpenLLMetry (CrewAI, LlamaIndex, Pydantic AI,
  Google ADK, Strands, Semantic Kernel, AutoGen, smolagents, DSPy, Haystack…).
- Dashboard: **Traces** list, trace detail with span tree, timing waterfall and
  subtree rollups, `GET /api/traces/{trace_id}`; run pages link to their trace.
- Active spans propagate into `ThreadPoolExecutor` workers.

### Changed
- SDK response parsing and JSON serialization now run on the background writer
  thread, and the writer commits in batches: lower hot-path overhead and higher
  write throughput.
- Releases are automatic: merging a version bump to `main` publishes to PyPI and
  creates the GitHub Release.
- Existing databases are upgraded in place with the new nullable columns; Alembic
  revision `7b3f9e2c4a10` adds them for managed deployments.

### Fixed
- "x ago" timestamps in the dashboard were offset by the local UTC offset.

## [0.1.1] - 2026-08-30

### Added
- **Automatic client instrumentation** for OpenAI and Anthropic: `@track` now
  captures the real request (system/user prompts, model) and response (text,
  tokens, cost) from the SDK call *inside* the decorated function — even when the
  function returns only the answer string. Opt out with
  `PROMPTANALYZER_INSTRUMENT=false`.
- Positional function arguments are now bound by name for extractor fallback.

## [0.1.0] - 2026-08-04

### Added
- `@track` decorator for zero-config LLM observability (sync + async).
- Automatic **prompt versioning** via SHA-256 content hashing.
- Provider adapters: OpenAI, Anthropic, Google Gemini, Ollama, vLLM, LiteLLM,
  OpenRouter, Groq, Mistral, Azure OpenAI, plus a generic/custom adapter.
- Normalized inference record shared across all providers.
- Token usage and USD cost estimation with per-model pricing.
- Non-blocking **background writer** so tracking adds sub-millisecond overhead.
- SQLite (default) and PostgreSQL storage with indexes for 100k+ runs.
- Local **dashboard** (FastAPI + Jinja2 + HTMX + Alpine.js + Chart.js): overview
  with charts, projects, prompt versions, GitHub-style diff viewer, run logs,
  run detail, and global search with filters.
- Export to JSON / CSV / Markdown (CLI and API).
- CLI: `init`, `dashboard`, `migrate`, `export`, `doctor`, `reset`.
- Full environment-variable configuration with `PROMPTANALYZER_*`
  (and legacy `PROMPTLOG_*`) support.
- Fail-safe design: logging failures never crash the host application.

[Unreleased]: https://github.com/obaidhsn/prompt_analyzer/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/obaidhsn/prompt_analyzer/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/obaidhsn/prompt_analyzer/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/obaidhsn/prompt_analyzer/releases/tag/v0.1.0
