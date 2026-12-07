import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import nexaitrace


class Receiver:
    """A local stand-in for NexAITrace: records the path and Authorization header of each POST."""

    def __init__(self):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests.append((self.path, self.headers.get("Authorization"),
                                       self.headers.get("Content-Type")))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def receiver():
    r = Receiver()
    yield r
    r.close()


@pytest.fixture
def memory(monkeypatch):
    """Spans from agent_span()/tool_span() go to an in-memory exporter."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(nexaitrace.trace, "get_tracer", provider.get_tracer)
    return exporter


def test_no_key_warns_and_returns_none(monkeypatch):
    monkeypatch.delenv("NEXAITRACE_KEY", raising=False)
    with pytest.warns(UserWarning, match="NEXAITRACE_KEY"):
        assert nexaitrace.init("x", set_global=False) is None


def test_sends_to_v1_traces_with_bearer_key(receiver, monkeypatch):
    monkeypatch.setenv("NEXAITRACE_ENDPOINT", receiver.url + "/")
    monkeypatch.setenv("NEXAITRACE_KEY", "nxt_test")
    provider = nexaitrace.init("support-bot", batch=False, set_global=False)
    provider.get_tracer("t").start_span("hello").end()
    provider.shutdown()
    assert receiver.requests == [("/v1/traces", "Bearer nxt_test", "application/x-protobuf")]


def test_resource_attributes(monkeypatch):
    monkeypatch.setenv("NEXAITRACE_KEY", "nxt_test")
    monkeypatch.setenv("NEXAITRACE_ENVIRONMENT", "prod")
    provider = nexaitrace.init("support-bot", version="1.4.2", set_global=False)
    attrs = provider.resource.attributes
    assert attrs["service.name"] == "support-bot"
    assert attrs["service.version"] == "1.4.2"
    assert attrs["deployment.environment.name"] == "prod"
    provider.shutdown()


def test_arguments_beat_environment(receiver, monkeypatch):
    monkeypatch.setenv("NEXAITRACE_ENDPOINT", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("NEXAITRACE_KEY", "nxt_env")
    provider = nexaitrace.init(endpoint=receiver.url, key="nxt_arg", batch=False, set_global=False)
    provider.get_tracer("t").start_span("hello").end()
    provider.shutdown()
    assert receiver.requests[0][1] == "Bearer nxt_arg"
    assert provider.resource.attributes["service.name"] == "my-agent"


def test_agent_and_tool_spans(memory):
    with nexaitrace.agent_span("weather-agent", request_id="req-1", user_id="u-7", conversation_id="c-3"):
        with nexaitrace.tool_span("get_weather"):
            pass
    tool, agent = memory.get_finished_spans()
    assert agent.name == "invoke_agent weather-agent"
    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert agent.attributes["gen_ai.agent.name"] == "weather-agent"
    assert agent.attributes["nexaitrace.request_id"] == "req-1"
    assert agent.attributes["enduser.id"] == "u-7"
    assert agent.attributes["gen_ai.conversation.id"] == "c-3"
    assert tool.name == "execute_tool get_weather"
    assert tool.attributes["gen_ai.tool.name"] == "get_weather"
    assert tool.parent.span_id == agent.context.span_id


def test_tool_exception_marks_tool_and_run_failed(memory):
    with pytest.raises(RuntimeError):
        with nexaitrace.agent_span("weather-agent"):
            with nexaitrace.tool_span("get_weather"):
                raise RuntimeError("weather service unavailable")
    tool, agent = memory.get_finished_spans()
    assert tool.status.status_code == StatusCode.ERROR
    assert agent.status.status_code == StatusCode.ERROR
    assert "weather service unavailable" in json.dumps([e.attributes for e in tool.events], default=str)
