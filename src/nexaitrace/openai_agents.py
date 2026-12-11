"""Send OpenAI Agents SDK traces to NexAITrace.

The Agents SDK has its own tracing. This module adds a tracing processor to it that turns each Agents SDK trace into
OpenTelemetry spans with the GenAI semantic conventions, sent through the provider that ``nexaitrace.init()`` set up:

    import nexaitrace
    from nexaitrace.openai_agents import instrument

    nexaitrace.init(service_name="support-bot")
    instrument()

Needs ``pip install "nexaitrace[openai-agents]"``.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Any

from agents.tracing import TracingProcessor, add_trace_processor, set_trace_processors
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from . import __version__

__all__ = ["NexAITraceProcessor", "instrument"]

_MAX_CONTENT = 4000  # characters of a tool's arguments or result, when include_content=True
_CUT_OFF_REASONS = ("max_output_tokens", "max_tokens", "length")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def instrument(*, include_content: bool = False, replace_default: bool = False,
               tracer_provider: trace.TracerProvider | None = None) -> NexAITraceProcessor:
    """Add the NexAITrace processor to the Agents SDK. Call it once, after ``nexaitrace.init()``.

    The Agents SDK keeps sending traces to OpenAI's own dashboard as well; ``replace_default=True`` sends them to
    NexAITrace only. ``include_content=True`` also records tool arguments and results (off by default: they can hold
    personal data).
    """
    processor = NexAITraceProcessor(include_content=include_content, tracer_provider=tracer_provider)
    if replace_default:
        set_trace_processors([processor])
    else:
        add_trace_processor(processor)
    return processor


class NexAITraceProcessor(TracingProcessor):
    """An Agents SDK tracing processor that records each trace as OpenTelemetry spans.

    The trace becomes a ``workflow`` span (the run); agents become ``invoke_agent`` spans, function tools
    ``execute_tool`` spans and model calls ``chat`` spans with model name and tokens. A tool that fails stays marked
    as failed even when the agent answers anyway, so NexAITrace can flag the run.
    """

    def __init__(self, *, include_content: bool = False, tracer_provider: trace.TracerProvider | None = None):
        self.include_content = include_content
        self._provider = tracer_provider
        self._spans: dict[str, trace.Span] = {}  # Agents SDK trace or span ID -> open OpenTelemetry span
        self._skipped: dict[str, trace.Span | None] = {}  # spans not recorded -> the span their children go under
        self._lock = threading.Lock()

    def _tracer(self) -> trace.Tracer:
        # Looked up on each use, so instrument() may run before nexaitrace.init().
        provider = self._provider or trace.get_tracer_provider()
        return provider.get_tracer("nexaitrace.openai_agents", __version__)

    # Traces

    def on_trace_start(self, agents_trace: Any) -> None:
        name = getattr(agents_trace, "name", None) or "Agent workflow"
        attributes = {"gen_ai.operation.name": "workflow", "openai_agents.trace_id": agents_trace.trace_id}
        group_id = getattr(agents_trace, "group_id", None)
        if group_id:
            attributes["gen_ai.conversation.id"] = str(group_id)
        # Started in the caller's context, so a run inside a traced web request is a child of that request.
        # Same clock and precision (microseconds) as the Agents SDK's span times, so no step starts before its run.
        span = self._tracer().start_span(name, attributes=attributes, start_time=_ns(_now()))
        with self._lock:
            self._spans[agents_trace.trace_id] = span

    def on_trace_end(self, agents_trace: Any) -> None:
        with self._lock:
            span = self._spans.pop(agents_trace.trace_id, None)
        if span is not None:
            span.end()

    # Spans

    def on_span_start(self, span: Any) -> None:
        with self._lock:
            parent_id = span.parent_id or ""
            parent = self._spans.get(parent_id) or self._skipped.get(parent_id) or self._spans.get(span.trace_id)
            if getattr(span.span_data, "type", None) == "task":  # repeats the trace (same name), so not recorded
                self._skipped[span.span_id] = parent
                return
        ctx = trace.set_span_in_context(parent) if parent is not None else otel_context.Context()
        name, attributes = _describe(span.span_data)
        otel_span = self._tracer().start_span(name, context=ctx, attributes=attributes,
                                              start_time=_ns(span.started_at))
        with self._lock:
            self._spans[span.span_id] = otel_span

    def on_function_tool_call_id(self, span: Any, call_id: str) -> None:
        with self._lock:
            otel_span = self._spans.get(span.span_id)
        if otel_span is not None and call_id:
            otel_span.set_attribute("gen_ai.tool.call.id", call_id)

    def on_span_end(self, span: Any) -> None:
        with self._lock:
            self._skipped.pop(span.span_id, None)
            otel_span = self._spans.pop(span.span_id, None)
        if otel_span is None:
            return
        name, attributes = _describe(span.span_data)  # values such as usage are only known at the end
        otel_span.update_name(name)
        otel_span.set_attributes(attributes)
        otel_span.set_attributes(_finish_attributes(span.span_data, self.include_content))
        error = span.error
        if error:
            message = str(error.get("message") or "error")
            data = error.get("data")
            detail = data.get("error") if isinstance(data, dict) else None  # e.g. the tool's exception text
            otel_span.set_status(Status(StatusCode.ERROR, f"{message}: {detail}" if detail else message))
            otel_span.set_attribute("error.type", message[:200])
        otel_span.end(end_time=_ns(span.ended_at))

    def shutdown(self) -> None:
        self.force_flush()

    def force_flush(self) -> None:
        provider = self._provider or trace.get_tracer_provider()
        flush = getattr(provider, "force_flush", None)
        if flush is not None:
            flush()


def _describe(data: Any) -> tuple[str, dict[str, Any]]:
    """Span name and GenAI attributes for one kind of Agents SDK span data."""
    kind = getattr(data, "type", "custom")
    if kind == "agent":
        return f"invoke_agent {data.name}", {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": data.name}
    if kind == "function":
        return f"execute_tool {data.name}", {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": data.name}
    if kind == "generation":
        attributes = {"gen_ai.operation.name": "chat"}
        if data.model:
            attributes["gen_ai.request.model"] = str(data.model)
        attributes.update(_usage(data.usage))
        return f"chat {data.model}" if data.model else "chat", attributes
    if kind == "response":
        attributes = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai"}
        response = data.response
        model = getattr(response, "model", None)
        if model:
            attributes["gen_ai.response.model"] = str(model)
        if getattr(response, "id", None):
            attributes["gen_ai.response.id"] = response.id
        usage = data.usage or _usage_object(getattr(response, "usage", None))
        attributes.update(_usage(usage))
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if reason in _CUT_OFF_REASONS:
            attributes["gen_ai.response.finish_reasons"] = [reason]
        return f"chat {model}" if model else "chat", attributes
    if kind == "handoff":
        attributes = {}
        if data.from_agent:
            attributes["openai_agents.handoff.from_agent"] = data.from_agent
        if data.to_agent:
            attributes["openai_agents.handoff.to_agent"] = data.to_agent
        return f"handoff to {data.to_agent or 'agent'}", attributes
    if kind == "guardrail":
        return f"guardrail {data.name}", {"openai_agents.guardrail.triggered": bool(data.triggered)}
    if kind == "turn":
        return f"turn {data.turn} {data.agent_name}", {"gen_ai.agent.name": data.agent_name}
    if kind == "mcp_tools":
        return f"mcp list_tools {getattr(data, 'server', None) or ''}".strip(), {}
    name = getattr(data, "name", None)
    return str(name or kind), {}


def _finish_attributes(data: Any, include_content: bool) -> dict[str, Any]:
    if not include_content or getattr(data, "type", None) != "function":
        return {}
    attributes = {}
    if data.input is not None:
        attributes["gen_ai.tool.call.arguments"] = _text(data.input)
    if data.output is not None:
        attributes["gen_ai.tool.call.result"] = _text(data.output)
    return attributes


def _usage(usage: Any) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {}
    attributes = {}
    for key in ("input_tokens", "output_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            attributes[f"gen_ai.usage.{key}"] = value
    return attributes


def _usage_object(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    return {"input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None)}


def _text(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text[:_MAX_CONTENT]


def _ns(iso_time: str | None) -> int | None:
    """Agents SDK timestamps are ISO 8601 strings; OpenTelemetry wants nanoseconds since the epoch."""
    if not iso_time:
        return None
    try:
        moment = datetime.fromisoformat(iso_time)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    delta = moment - _EPOCH  # whole numbers, so no rounding of a float
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
