"""Runs the real LangChain and Google client code against a small local server."""

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from pydantic import SecretStr

from ctie.agent.llm import GeminiModel, InvalidOutputError, ModelUnavailableError
from ctie.agent.schemas import QueryPlan, Usage
from ctie.config import Settings


class FakeGemini(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.replies: list[tuple[int, str]] = []
        self.requests: list[dict[str, Any]] = []


class _Handler(BaseHTTPRequestHandler):
    server: FakeGemini

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append(json.loads(body))
        status, text = self.server.replies.pop(0)
        payload: dict[str, Any] = {"error": {"code": status, "message": text, "status": "X"}}
        if status == 200:
            payload = {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": text}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 900,
                    "candidatesTokenCount": 100,
                    "thoughtsTokenCount": 20,
                    "totalTokenCount": 1020,
                },
            }
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[FakeGemini]:
    with FakeGemini() as fake:
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        yield fake
        fake.shutdown()


def _generate(server: FakeGemini, settings: Settings) -> tuple[QueryPlan, Usage]:
    configured = settings.model_copy(
        update={"google_api_key": SecretStr("test-key"), "llm_max_attempts": 2}
    )
    model = GeminiModel(configured, base_url=f"http://127.0.0.1:{server.server_port}")
    return asyncio.run(model.generate(QueryPlan, "system text", "user text"))


def test_request_and_reply(server: FakeGemini, settings: Settings) -> None:
    server.replies = [(200, '{"route": "structured", "filters": {"phases": ["PHASE3"]}}')]
    plan, usage = _generate(server, settings)
    assert plan.filters.phases == ["PHASE3"]
    # Thinking tokens are billed as output, so they must be counted.
    assert usage == Usage(llm_calls=1, input_tokens=900, output_tokens=120)
    request = server.requests[0]
    assert "system text" in json.dumps(request["systemInstruction"])
    assert request["generationConfig"]["responseMimeType"] == "application/json"
    assert "semantic_query" in json.dumps(request["generationConfig"])


def test_temporary_errors_are_retried(server: FakeGemini, settings: Settings) -> None:
    server.replies = [(503, "busy"), (200, '{"route": "out_of_scope"}')]
    assert _generate(server, settings)[0].route == "out_of_scope"


@pytest.mark.parametrize("replies", [[(400, "bad key")], [(429, "slow down")] * 2])
def test_lasting_errors_are_reported(
    server: FakeGemini, settings: Settings, replies: list[tuple[int, str]]
) -> None:
    server.replies = replies
    with pytest.raises(ModelUnavailableError):
        _generate(server, settings)
    assert not server.replies


@pytest.mark.parametrize("text", ["not json", '{"route": "nonsense"}', '{"route": "semantic"}'])
def test_replies_in_the_wrong_shape_are_rejected(
    server: FakeGemini, settings: Settings, text: str
) -> None:
    server.replies = [(200, text)]
    with pytest.raises(InvalidOutputError) as caught:
        _generate(server, settings)
    assert caught.value.usage.input_tokens == 900


def test_a_missing_key_is_reported(settings: Settings) -> None:
    with pytest.raises(ModelUnavailableError, match="GOOGLE_API_KEY"):
        GeminiModel(settings.model_copy(update={"google_api_key": None}))
