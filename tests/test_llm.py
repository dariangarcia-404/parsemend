from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import pytest

from parsemend import AnthropicLLM, FakeLLM, LLMError, RecordingLLM, ReplayLLM
from parsemend.llm.pricing import estimate_cost
from parsemend.prompts import extract_code, extract_request, repair_request

from .conftest import Product, expected

# ------------------------------------------------------- a stub Anthropic SDK


def message(
    text: str = "ok", stop_reason: str = "end_turn", model: str = "claude-haiku-5-5"
) -> Any:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        stop_details=None if stop_reason != "refusal" else {"category": "cyber"},
        model=model,
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=200,
            cache_read_input_tokens=5000,
            cache_creation_input_tokens=0,
        ),
        _request_id="req_test",
    )


class StubStream:
    def __init__(self, msg: Any) -> None:
        self.msg = msg

    def __enter__(self) -> StubStream:
        return self

    def __exit__(self, *a: Any) -> None:
        return None

    async def __aenter__(self) -> StubStream:
        return self

    async def __aexit__(self, *a: Any) -> None:
        return None

    def get_final_message(self) -> Any:
        return self.msg


class AsyncStubStream(StubStream):
    async def get_final_message(self) -> Any:  # type: ignore[override]
        return self.msg


class StubMessages:
    def __init__(self, owner: StubClient, kind: str) -> None:
        self.owner = owner
        self.kind = kind

    def stream(self, **kwargs: Any) -> StubStream:
        self.owner.calls.append((self.kind, kwargs))
        if self.owner.error is not None:
            raise self.owner.error
        cls = AsyncStubStream if self.owner.is_async else StubStream
        return cls(self.owner.reply)


class StubClient:
    def __init__(self, reply: Any, is_async: bool = False, error: Exception | None = None) -> None:
        self.reply = reply
        self.is_async = is_async
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.messages = StubMessages(self, "messages")
        self.beta = SimpleNamespace(messages=StubMessages(self, "beta"))


def extract_req() -> Any:
    return extract_request(Product, "<li>doc</li>")


def repair_req() -> Any:
    return repair_request(Product, "<li>doc</li>", expected(), {"bs4", "re"}, None)


# ------------------------------------------------------------- AnthropicLLM


def test_extract_request_shape() -> None:
    client = StubClient(message('{"records": []}'))
    llm = AnthropicLLM(client=client)  # type: ignore[arg-type]
    response = llm.complete(extract_req())
    kind, kw = client.calls[0]
    assert kind == "messages"  # no beta: Haiku has no server-side refusal fallback
    assert kw["model"] == "claude-haiku-5-5"
    assert kw["output_config"] == {"effort": "low"}
    assert kw["output_format"].__name__ == "ProductRecords"
    assert "thinking" not in kw
    content = kw["messages"][0]["content"]
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert "<li>doc</li>" in content[1]["text"]
    assert response.text == '{"records": []}'
    assert response.cache_read_tokens == 5000
    assert response.meta["request_id"] == "req_test"


def test_repair_request_uses_strong_model_with_refusal_fallback() -> None:
    client = StubClient(
        message("```python\ndef parse(raw):\n    return []\n```", model="claude-opus-5-5")
    )
    llm = AnthropicLLM(client=client)  # type: ignore[arg-type]
    response = llm.complete(repair_req())
    kind, kw = client.calls[0]
    assert kind == "beta"
    assert kw["model"] == "claude-opus-5-5"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert kw["output_config"] == {"effort": "high"}
    assert kw["max_tokens"] >= 32_000
    assert "output_format" not in kw
    assert "budget_tokens" not in json.dumps(kw, default=str)
    assert extract_code(response.text) == "def parse(raw):\n    return []\n"
    assert response.cost_usd == pytest.approx(estimate_cost("claude-opus-5-5", 1000, 200, 5000))


def test_refusal_fallback_can_be_disabled_or_unsupported() -> None:
    client = StubClient(message("x"))
    AnthropicLLM(client=client, refusal_fallback=False).complete(repair_req())  # type: ignore[arg-type]
    AnthropicLLM(client=client, repair_model="claude-haiku-5-5").complete(repair_req())  # type: ignore[arg-type]
    assert [k for k, _ in client.calls] == ["messages", "messages"]
    assert all("fallbacks" not in kw for _, kw in client.calls)


@pytest.mark.parametrize(("stop", "match"), [("refusal", "declined"), ("max_tokens", "cut off")])
def test_bad_stop_reasons_raise(stop: str, match: str) -> None:
    llm = AnthropicLLM(client=StubClient(message("x", stop_reason=stop)))  # type: ignore[arg-type]
    with pytest.raises(LLMError, match=match):
        llm.complete(repair_req())


def test_api_errors_are_wrapped() -> None:
    err = anthropic.APIConnectionError(
        request=anthropic._base_client.httpx2.Request("POST", "https://x.test")
    )  # type: ignore[attr-defined]
    llm = AnthropicLLM(client=StubClient(message(), error=err))  # type: ignore[arg-type]
    with pytest.raises(LLMError, match="connection failed"):
        llm.complete(extract_req())


def test_async_complete() -> None:
    client = StubClient(message('{"records": []}'), is_async=True)
    llm = AnthropicLLM(async_client=client)  # type: ignore[arg-type]
    response = asyncio.run(llm.acomplete(extract_req()))
    assert response.text == '{"records": []}'
    assert client.calls[0][0] == "messages"


def test_custom_models_and_prices() -> None:
    from parsemend.llm.pricing import Price

    client = StubClient(message("x", model="my-model"))
    llm = AnthropicLLM(
        client=client,  # type: ignore[arg-type]
        extract_model="my-model",
        prices={"my-model": Price(1, 2, 0, 0)},
    )
    response = llm.complete(extract_req())
    assert response.model == "my-model"
    assert response.cost_usd == pytest.approx((1000 * 1 + 200 * 2) / 1e6)


def test_unknown_model_has_no_cost() -> None:
    assert estimate_cost("some-other-model", 100, 100) is None


def test_haiku_long_context_pricing() -> None:
    short = estimate_cost("claude-haiku-5-5", 50_000, 1000)
    long = estimate_cost("claude-haiku-5-5", 150_000, 1000)
    assert short == pytest.approx((50_000 * 0.10 + 1000 * 0.50) / 1e6)
    assert long == pytest.approx((150_000 * 0.50 + 1000 * 2.50) / 1e6)


# ------------------------------------------------------- fake, record, replay


def test_fake_llm_scripts() -> None:
    llm = FakeLLM(extract=expected(), repairs=["a", "b"])
    assert json.loads(llm.complete(extract_req()).text)["records"] == expected()
    texts = [extract_code(llm.complete(repair_req()).text) for _ in range(3)]
    assert texts == ["a\n", "b\n", "b\n"]
    assert [c.purpose for c in llm.calls] == ["extract", "repair", "repair", "repair"]
    with pytest.raises(LLMError):
        FakeLLM().complete(extract_req())


def test_fake_llm_callables() -> None:
    llm = FakeLLM(extract=lambda r: [{"n": len(r.prompt)}], repairs=lambda r, n: f"# attempt {n}")
    assert json.loads(llm.complete(extract_req()).text)["records"][0]["n"] > 0
    assert "# attempt 0" in llm.complete(repair_req()).text


def test_record_then_replay(tmp_path: Path) -> None:
    path = tmp_path / "rec.json"
    recorder = RecordingLLM(FakeLLM(extract=expected(), repairs=["code"]), path)
    recorder.complete(extract_req())
    recorder.complete(repair_req())
    data = json.loads(path.read_text())
    assert data["format"] == "parsemend-recording/1"
    assert [e["purpose"] for e in data["entries"]] == ["extract", "repair"]

    replay = ReplayLLM(path)
    # Out of order: matched by fingerprint, not position.
    assert "code" in replay.complete(repair_req()).text
    assert json.loads(replay.complete(extract_req()).text)["records"] == expected()
    with pytest.raises(LLMError, match="no recorded"):
        replay.complete(extract_req())


def test_replay_falls_back_to_purpose_order_unless_strict(tmp_path: Path) -> None:
    path = tmp_path / "rec.json"
    path.write_text(
        json.dumps({"entries": [{"purpose": "repair", "text": "x", "fingerprint": "nope"}]})
    )
    assert ReplayLLM(path).complete(repair_req()).text == "x"
    with pytest.raises(LLMError):
        ReplayLLM(path, strict=True).complete(repair_req())


def test_async_recording(tmp_path: Path) -> None:
    recorder = RecordingLLM(FakeLLM(extract=expected()), tmp_path / "r.json")
    asyncio.run(recorder.acomplete(extract_req()))
    assert len(json.loads((tmp_path / "r.json").read_text())["entries"]) == 1


# ------------------------------------------------------------------ prompts


def test_extract_code_takes_last_fenced_block() -> None:
    reply = "Here:\n```python\nold\n```\nfixed:\n```python\nnew = 1\n```\n"
    assert extract_code(reply) == "new = 1\n"
    assert extract_code("def parse(raw): ...") == "def parse(raw): ...\n"


def test_repair_prompt_includes_feedback_and_last_code() -> None:
    from parsemend.prompts import AttemptFeedback

    req = repair_request(
        Product,
        "<doc/>",
        expected() * 3,
        {"bs4"},
        "def parse(raw): pass",
        [
            AttemptFeedback(1, "static gate failed: x", "code1"),
            AttemptFeedback(2, "agreement", "code2"),
        ],
    )
    assert "first 15 of 24" in req.context
    assert "Attempt 1: static gate failed: x" in req.prompt
    assert "code2" in req.prompt
    assert "code1" not in req.prompt
    assert "Import only: bs4." in req.system
    assert req.fingerprint() != repair_req().fingerprint()
