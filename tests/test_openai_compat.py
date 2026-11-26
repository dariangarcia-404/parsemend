"""OpenAICompatLLM against a mocked HTTP transport (no server, no network)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from parsemend import FakeLLM, LLMError, MemoryStore, Mender, min_records
from parsemend.llm.openai_compat import OpenAICompatLLM
from parsemend.prompts import extract_request, repair_request

from .conftest import GOOD_V2, Product, expected, hand_parser, page_v2

openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx2")  # the HTTP library the openai SDK is built on


def completion(content: str | None, finish: str = "stop") -> dict[str, Any]:
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "local-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }


class Server:
    """Records request bodies and answers from a script of (status, body) pairs."""

    def __init__(self, *replies: tuple[int, dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        status, body = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return httpx.Response(status, json=body)

    def llm(self, **kw: Any) -> OpenAICompatLLM:
        transport = httpx.MockTransport(self.handler)
        client = openai.OpenAI(
            base_url="http://local.test/v1",
            api_key="x",
            http_client=httpx.Client(transport=transport),
            max_retries=0,
        )
        return OpenAICompatLLM(client=client, **kw)

    def async_llm(self, **kw: Any) -> OpenAICompatLLM:
        async def handle(request: httpx.Request) -> httpx.Response:
            return self.handler(request)

        client = openai.AsyncOpenAI(
            base_url="http://local.test/v1",
            api_key="x",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            max_retries=0,
        )
        return OpenAICompatLLM(async_client=client, **kw)


def records_json(records: list[dict[str, Any]] | None = None) -> str:
    return json.dumps({"records": expected() if records is None else records})


def extract_req() -> Any:
    return extract_request(Product, "<li>doc</li>")


def test_extraction_uses_json_schema_and_validates() -> None:
    server = Server((200, completion(records_json())))
    llm = server.llm(extract_model="small", repair_model="big")
    response = llm.complete(extract_req())
    body = server.bodies[0]
    assert body["model"] == "small"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"]["title"] == "ProductRecords"
    assert body["messages"][0]["role"] == "system"
    assert "<li>doc</li>" in body["messages"][1]["content"]
    assert json.loads(response.text)["records"] == expected()
    assert (response.input_tokens, response.output_tokens) == (120, 30)
    assert response.cost_usd is None


def test_steps_down_when_json_schema_is_unsupported() -> None:
    error = {"error": {"message": "response_format json_schema not supported", "type": "invalid"}}
    server = Server(
        (400, error), (400, error), (200, completion("Sure:\n```json\n" + records_json() + "\n```"))
    )
    llm = server.llm()
    response = llm.complete(extract_req())
    kinds = [b.get("response_format", {}).get("type") for b in server.bodies]
    assert kinds == ["json_schema", "json_object", None]
    assert json.loads(response.text)["records"] == expected()
    assert llm.structured == "none"  # remembered for the next call


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("not json at all", "no JSON|invalid JSON"),
        ('{"records": [{"sku": "A"}]}', "does not match the schema"),
        ('{"items": []}', "does not match the schema"),
    ],
)
def test_invalid_extraction_fails_closed(content: str, match: str) -> None:
    llm = Server((200, completion(content))).llm()
    with pytest.raises(LLMError, match=match):
        llm.complete(extract_req())


@pytest.mark.parametrize(
    ("content", "finish", "match"),
    [
        ("partial", "length", "cut off"),
        (None, "stop", "no content"),
        ("x", "content_filter", "filter"),
    ],
)
def test_bad_finishes_raise(content: str | None, finish: str, match: str) -> None:
    llm = Server((200, completion(content, finish))).llm()
    with pytest.raises(LLMError, match=match):
        llm.complete(extract_req())


def test_repair_has_no_response_format_and_passes_options() -> None:
    server = Server((200, completion("```python\ndef parse(raw):\n    return []\n```")))
    llm = server.llm(repair_model="coder", repair_options={"reasoning_effort": "low"})
    req = repair_request(Product, "<doc/>", expected(), {"bs4"}, None)
    response = llm.complete(req)
    body = server.bodies[0]
    assert body["model"] == "coder"
    assert body["reasoning_effort"] == "low"
    assert "response_format" not in body
    assert "def parse" in response.text


def test_http_errors_become_llm_errors() -> None:
    llm = Server((404, {"error": {"message": "model not found"}})).llm()
    with pytest.raises(LLMError, match="not found"):
        llm.complete(repair_request(Product, "<doc/>", expected(), {"bs4"}, None))


def test_async_complete() -> None:
    server = Server((200, completion(records_json())))
    response = asyncio.run(server.async_llm().acomplete(extract_req()))
    assert json.loads(response.text)["records"] == expected()


def test_full_heal_through_the_openai_compat_backend() -> None:
    """End to end: a Mender healing through the HTTP backend (mocked server)."""
    fake = FakeLLM(extract=expected(), repairs=[GOOD_V2])

    def answer(body: dict[str, Any]) -> str:
        purpose = "extract" if "response_format" in body else "repair"
        from parsemend.llm.base import LLMRequest

        return fake.complete(LLMRequest(purpose=purpose, system="", context="", prompt="")).text

    class Echo(Server):
        def handler(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.bodies.append(body)
            return httpx.Response(200, json=completion(answer(body)))

    server = Echo((200, {}))
    mender = Mender(
        "shop",
        Product,
        parser=hand_parser,
        validators=[min_records(3)],
        store=MemoryStore(),
        llm=server.llm(),
    )
    result = mender.run(page_v2())
    assert result.status == "repaired"
    assert [p.model_dump() for p in result.records] == expected()
    assert len(server.bodies) == 2


def test_invalid_mode_rejected() -> None:
    with pytest.raises(ValueError, match="structured"):
        OpenAICompatLLM(structured="xml")  # type: ignore[arg-type]
