import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("agents")

from agents import Agent, Runner, function_tool, set_trace_processors  # noqa: E402
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from agents.tracing import (  # noqa: E402
    SpanError, agent_span, function_span, generation_span, guardrail_span, handoff_span, response_span, trace)
from agents.usage import Usage  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText)
from opentelemetry import trace as otel_trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.trace import StatusCode  # noqa: E402

from nexaitrace.openai_agents import NexAITraceProcessor, _ns  # noqa: E402


@pytest.fixture
def exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    exporter.provider = provider
    yield exporter
    set_trace_processors([])


def use(exporter, **options):
    processor = NexAITraceProcessor(tracer_provider=exporter.provider, **options)
    set_trace_processors([processor])
    return processor


def spans_by_name(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


def test_trace_becomes_run_with_agent_tool_and_model_call(exporter):
    use(exporter)
    with trace("support-bot run", group_id="chat-7"):
        with agent_span(name="support-bot"):
            with generation_span(model="gpt-4.1-mini", usage={"input_tokens": 120, "output_tokens": 30}):
                pass
            with function_span(name="lookup_order", input='{"order_id": "A1"}', output="shipped"):
                pass

    spans = spans_by_name(exporter)
    root = spans["support-bot run"]
    agent = spans["invoke_agent support-bot"]
    model = spans["chat gpt-4.1-mini"]
    tool = spans["execute_tool lookup_order"]
    assert root.parent is None
    assert root.attributes["gen_ai.operation.name"] == "workflow"
    assert root.attributes["gen_ai.conversation.id"] == "chat-7"
    assert agent.parent.span_id == root.context.span_id
    assert agent.attributes["gen_ai.agent.name"] == "support-bot"
    assert model.parent.span_id == agent.context.span_id and tool.parent.span_id == agent.context.span_id
    assert model.attributes["gen_ai.usage.input_tokens"] == 120
    assert model.attributes["gen_ai.usage.output_tokens"] == 30
    assert tool.attributes["gen_ai.tool.name"] == "lookup_order"
    assert len({s.context.trace_id for s in spans.values()}) == 1


def test_tool_content_is_off_unless_asked(exporter):
    use(exporter)
    with trace("run"), agent_span(name="a"), function_span(name="t", input="secret", output="data"):
        pass
    assert "gen_ai.tool.call.arguments" not in spans_by_name(exporter)["execute_tool t"].attributes

    exporter.clear()
    use(exporter, include_content=True)
    with trace("run"), agent_span(name="a"), function_span(name="t", input="secret", output="data"):
        pass
    tool = spans_by_name(exporter)["execute_tool t"]
    assert tool.attributes["gen_ai.tool.call.arguments"] == "secret"
    assert tool.attributes["gen_ai.tool.call.result"] == "data"


def test_failed_tool_is_marked_failed(exporter):
    use(exporter)
    with trace("run"), agent_span(name="a"):
        with function_span(name="lookup_order") as tool:
            tool.set_error(SpanError(message="Error running tool", data={"error": "timed out"}))
    tool = spans_by_name(exporter)["execute_tool lookup_order"]
    assert tool.status.status_code == StatusCode.ERROR
    assert tool.status.description == "Error running tool: timed out"
    assert spans_by_name(exporter)["run"].status.status_code != StatusCode.ERROR


def test_response_span_records_model_usage_and_cut_off(exporter):
    use(exporter)
    response = SimpleNamespace(id="resp_1", model="gpt-4.1", usage=SimpleNamespace(input_tokens=50, output_tokens=200),
                               incomplete_details=SimpleNamespace(reason="max_output_tokens"))
    with trace("run"), agent_span(name="a"):
        with response_span() as span:
            span.span_data.response = response
    model = spans_by_name(exporter)["chat gpt-4.1"]
    assert model.attributes["gen_ai.operation.name"] == "chat"
    assert model.attributes["gen_ai.response.model"] == "gpt-4.1"
    assert model.attributes["gen_ai.provider.name"] == "openai"
    assert model.attributes["gen_ai.usage.input_tokens"] == 50
    assert model.attributes["gen_ai.usage.output_tokens"] == 200
    assert list(model.attributes["gen_ai.response.finish_reasons"]) == ["max_output_tokens"]


def test_handoff_and_guardrail_spans(exporter):
    use(exporter)
    with trace("run"), agent_span(name="triage"):
        with handoff_span(from_agent="triage", to_agent="billing"):
            pass
        with guardrail_span(name="no_pii", triggered=True):
            pass
    spans = spans_by_name(exporter)
    assert spans["handoff to billing"].attributes["openai_agents.handoff.from_agent"] == "triage"
    assert spans["guardrail no_pii"].attributes["openai_agents.guardrail.triggered"] is True


def test_run_joins_the_current_request_span(exporter):
    use(exporter)
    tracer = exporter.provider.get_tracer("web")
    with tracer.start_as_current_span("POST /chat") as request:
        with trace("run"), agent_span(name="a"):
            pass
    assert spans_by_name(exporter)["run"].parent.span_id == request.get_span_context().span_id


def test_iso_times_convert_exactly():
    assert _ns("1970-01-01T00:00:01.000001+00:00") == 1_000_001_000
    assert _ns("2026-12-11T10:00:00.123456+00:00") % 1_000_000_000 == 123_456_000
    assert _ns(None) is None and _ns("not a time") is None


class FakeModel(Model):
    """Asks for one tool call, then answers: no network, no API key."""

    def __init__(self):
        self.calls = 0

    async def get_response(self, *args, **kwargs):
        self.calls += 1
        with generation_span(model="fake-model", usage={"input_tokens": 10, "output_tokens": 5}):
            if self.calls == 1:
                output = [ResponseFunctionToolCall(type="function_call", call_id="call_1", name="lookup_order",
                                                   arguments='{"order_id": "A1"}', id="fc_1")]
            else:
                text = ResponseOutputText(type="output_text", text="Your order is on the way.", annotations=[])
                output = [ResponseOutputMessage(id="msg_1", type="message", role="assistant", status="completed",
                                                content=[text])]
        return ModelResponse(output=output, usage=Usage(requests=1, input_tokens=10, output_tokens=5,
                                                        total_tokens=15), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    raise TimeoutError("order service timed out")


def test_real_run_where_the_tool_failed_but_the_agent_answered(exporter):
    use(exporter)
    agent = Agent(name="support-bot", model=FakeModel(), tools=[lookup_order])
    result = asyncio.run(Runner.run(agent, "Where is order A1?"))
    assert result.final_output == "Your order is on the way."

    spans = exporter.get_finished_spans()
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 1 and roots[0].attributes["gen_ai.operation.name"] == "workflow"
    assert roots[0].status.status_code != StatusCode.ERROR
    tools = [s for s in spans if s.attributes.get("gen_ai.operation.name") == "execute_tool"]
    assert len(tools) == 1 and tools[0].status.status_code == StatusCode.ERROR
    assert tools[0].status.description.startswith("Error running tool")  # details follow the SDK's redaction setting
    assert tools[0].attributes["gen_ai.tool.call.id"] == "call_1"
    models = [s for s in spans if s.attributes.get("gen_ai.operation.name") == "chat"]
    assert len(models) == 2
    assert all(s.start_time >= roots[0].start_time for s in spans)


def test_instrument_uses_the_global_provider(exporter, monkeypatch):
    from nexaitrace import openai_agents

    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: exporter.provider)
    added = []
    monkeypatch.setattr(openai_agents, "add_trace_processor", added.append)
    processor = openai_agents.instrument()
    assert added == [processor]
    set_trace_processors([processor])
    with trace("run"), agent_span(name="a"):
        pass
    assert "invoke_agent a" in spans_by_name(exporter)
