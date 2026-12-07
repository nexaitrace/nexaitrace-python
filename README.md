# nexaitrace

Send your AI agent's OpenTelemetry traces to [NexAITrace](https://nexaitrace.com) in one line. NexAITrace is a
self-hosted monitoring tool for AI agents: it shows runs, model calls, tokens, cost, tools and failures, including
runs that answered after a tool failed.

This package only sets up the standard OpenTelemetry SDK. Your traces stay plain OpenTelemetry, so any
OpenTelemetry instrumentation works with it.

```bash
pip install nexaitrace
```

## Use

```python
import nexaitrace

nexaitrace.init(service_name="support-bot")   # reads NEXAITRACE_ENDPOINT and NEXAITRACE_KEY
```

| Setting | Argument | Environment variable | Default |
|---|---|---|---|
| Your NexAITrace address | `endpoint` | `NEXAITRACE_ENDPOINT` | `http://localhost:8000` |
| Project ingestion key (`nxt_...`, from the Projects page) | `key` | `NEXAITRACE_KEY` | none: tracing is off, with a warning |
| App name | `service_name` | `OTEL_SERVICE_NAME` | `my-agent` |
| Release, to compare releases | `version` | `NEXAITRACE_VERSION` | none |
| Environment (`prod`, `dev`) | `environment` | `NEXAITRACE_ENVIRONMENT` | none |

Use `batch=False` in short scripts and notebooks, so each span is sent at once.

### With a framework

Call `init()` first, then turn on your framework's instrumentation as usual. For example, LangChain/LangGraph with
OpenLLMetry:

```python
import nexaitrace
from opentelemetry.instrumentation.langchain import LangchainInstrumentor

nexaitrace.init(service_name="support-bot")
LangchainInstrumentor().instrument()
```

Which instrumentation to use for each framework (OpenAI Agents SDK, CrewAI, LlamaIndex, Pydantic AI, Semantic
Kernel, AutoGen, Anthropic and more): [framework guide](https://nexaitrace.com/docs/frameworks), also
[on GitHub](https://github.com/nexaitrace/docs).

### Your own agent loop

Instrumentations for model SDKs (OpenAI, Anthropic) record model calls only. Mark the run and its tools, so
NexAITrace shows one run with its steps, and tool failures:

```python
with nexaitrace.agent_span("support-bot", request_id=request_id):
    ...                                            # model calls
    with nexaitrace.tool_span("lookup_order"):
        result = lookup_order(order_id)            # an exception here marks the tool and the run as failed
```

`agent_span()` also takes `user_id` and `conversation_id`.

## Don't have NexAITrace yet?

It runs in your own cloud with Docker Compose or Helm: see the
[quick start](https://nexaitrace.com/docs/quick-start). The Community edition is free. Working examples for 9
frameworks are at [nexaitrace/examples](https://github.com/nexaitrace/examples).

## Licence

MIT. NexAITrace itself is a separate product: see [nexaitrace.com](https://nexaitrace.com).
