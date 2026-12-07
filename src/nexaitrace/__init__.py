"""Send your AI agent's OpenTelemetry traces to NexAITrace in one line.

    import nexaitrace
    nexaitrace.init(service_name="support-bot")   # reads NEXAITRACE_ENDPOINT and NEXAITRACE_KEY

Then add an instrumentation for your framework (OpenLLMetry or OpenInference), or mark the run and its tools
yourself with agent_span() and tool_span(). Docs: https://nexaitrace.com/docs/frameworks
"""

import atexit
import os
import warnings
from contextlib import contextmanager
from typing import Iterator, Optional

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

__version__ = "0.1.0"
__all__ = ["init", "agent_span", "tool_span", "__version__"]

DEFAULT_ENDPOINT = "http://localhost:8000"
_TRACER = "nexaitrace"


def init(
    service_name: Optional[str] = None,
    *,
    endpoint: Optional[str] = None,
    key: Optional[str] = None,
    version: Optional[str] = None,
    environment: Optional[str] = None,
    batch: bool = True,
    set_global: bool = True,
) -> Optional[TracerProvider]:
    """Set up OpenTelemetry tracing that sends to NexAITrace. Returns the TracerProvider (None without a key).

    service_name  your app's name (default: OTEL_SERVICE_NAME, else "my-agent")
    endpoint      your NexAITrace address (default: NEXAITRACE_ENDPOINT, else http://localhost:8000)
    key           a project's ingestion key, nxt_... (default: NEXAITRACE_KEY)
    version       your release, to compare releases (default: NEXAITRACE_VERSION)
    environment   e.g. prod or dev (default: NEXAITRACE_ENVIRONMENT)
    batch         send spans in batches (False sends each span at once: for scripts and notebooks)
    set_global    make this the global TracerProvider, so instrumentations use it
    """
    key = (key or os.environ.get("NEXAITRACE_KEY", "")).strip()
    if not key:
        # A missing key should not stop the app: it runs, untraced, with a warning.
        warnings.warn("nexaitrace.init(): no key. Set NEXAITRACE_KEY to a project's ingestion key (nxt_...). "
                      "Tracing is off.", stacklevel=2)
        return None
    endpoint = (endpoint or os.environ.get("NEXAITRACE_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")

    attributes = {"service.name": service_name or os.environ.get("OTEL_SERVICE_NAME") or "my-agent"}
    version = version or os.environ.get("NEXAITRACE_VERSION")
    environment = environment or os.environ.get("NEXAITRACE_ENVIRONMENT")
    if version:
        attributes["service.version"] = version
    if environment:
        attributes["deployment.environment.name"] = environment

    provider = TracerProvider(resource=Resource.create(attributes))
    exporter = OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces", headers={"Authorization": f"Bearer {key}"})
    provider.add_span_processor(BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter))
    if set_global:
        trace.set_tracer_provider(provider)
    atexit.register(provider.shutdown)  # sends the last spans when the program ends
    return provider


@contextmanager
def agent_span(name: str, request_id: Optional[str] = None, user_id: Optional[str] = None,
               conversation_id: Optional[str] = None) -> Iterator[trace.Span]:
    """One agent run. Model calls and tools inside it show up as its steps; an exception marks the run failed."""
    attributes = {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": name}
    if request_id:
        attributes["nexaitrace.request_id"] = request_id
    if user_id:
        attributes["enduser.id"] = user_id
    if conversation_id:
        attributes["gen_ai.conversation.id"] = conversation_id
    with trace.get_tracer(_TRACER, __version__).start_as_current_span(f"invoke_agent {name}",
                                                                       attributes=attributes) as span:
        yield span


@contextmanager
def tool_span(name: str) -> Iterator[trace.Span]:
    """One tool call. An exception inside marks the tool, and so the run, failed."""
    attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name}
    with trace.get_tracer(_TRACER, __version__).start_as_current_span(f"execute_tool {name}",
                                                                       attributes=attributes) as span:
        yield span
