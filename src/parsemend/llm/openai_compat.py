"""Backend for any OpenAI-compatible chat-completions server.

Works with local servers such as Ollama (``http://localhost:11434/v1``),
vLLM or llama.cpp, and with hosted OpenAI-compatible APIs. Uses the official
``openai`` SDK with a ``base_url``.

Structured output for extraction, in order of preference:

1. ``response_format={"type": "json_schema", ...}`` with the request's schema;
2. ``{"type": "json_object"}`` if the server rejects JSON-schema mode;
3. no constraint, if the server rejects that too.

Whatever the server does, the reply is parsed as JSON and validated against
the request's Pydantic type here. A reply that does not validate raises
:class:`~parsemend.errors.LLMError`: the backend fails closed and never passes
unvalidated text on as records.
"""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from ..errors import LLMError
from .base import LLMRequest, LLMResponse
from .pricing import Price, estimate_cost

if TYPE_CHECKING:
    import openai

StructuredMode = Literal["json_schema", "json_object", "none"]
_MODES: tuple[StructuredMode, ...] = ("json_schema", "json_object", "none")


class OpenAICompatLLM:
    """OpenAI-compatible backend.

    Args:
        base_url: e.g. ``"http://localhost:11434/v1"`` for Ollama.
        extract_model / repair_model: model names on that server.
        api_key: defaults to ``OPENAI_API_KEY``, or a placeholder for local
            servers that ignore it.
        structured: the first structured-output mode to try for extraction.
            The backend steps down (see the module docstring) if the server
            returns 400 for a mode, and remembers what worked.
        extract_options / repair_options: extra keyword arguments for
            ``chat.completions.create`` per purpose, e.g.
            ``{"reasoning_effort": "low"}`` or ``{"temperature": 0}``.
        extra_body: sent with every request (server-specific settings).
        timeout: seconds per request. Local models can be slow.
        prices: optional price table; without one, cost is ``None``.
        client / async_client: pre-built SDK clients (tests, proxies).
    """

    def __init__(
        self,
        base_url: str | None = None,
        extract_model: str = "gpt-oss:20b",
        repair_model: str = "gpt-oss:20b",
        api_key: str | None = None,
        structured: StructuredMode = "json_schema",
        extract_options: dict[str, Any] | None = None,
        repair_options: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 900.0,
        prices: dict[str, Price] | None = None,
        client: openai.OpenAI | None = None,
        async_client: openai.AsyncOpenAI | None = None,
    ) -> None:
        if structured not in _MODES:
            raise ValueError(f"structured must be one of {_MODES}")
        self.base_url = base_url
        self.extract_model = extract_model
        self.repair_model = repair_model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or "not-needed"
        self.structured: StructuredMode = structured
        self.extract_options = dict(extract_options or {})
        self.repair_options = dict(repair_options or {})
        self.extra_body = dict(extra_body or {})
        self.timeout = timeout
        self.prices = prices
        self._client = client
        self._async_client = async_client

    # ---------------------------------------------------------------- clients

    @property
    def client(self) -> openai.OpenAI:
        if self._client is None:
            self._client = _sdk().OpenAI(
                base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=1
            )
        return self._client

    @property
    def async_client(self) -> openai.AsyncOpenAI:
        if self._async_client is None:
            self._async_client = _sdk().AsyncOpenAI(
                base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=1
            )
        return self._async_client

    # ---------------------------------------------------------------- request

    def build(self, request: LLMRequest, mode: StructuredMode | None = None) -> dict[str, Any]:
        """Keyword arguments for ``chat.completions.create`` (exposed for tests)."""
        is_extract = request.purpose == "extract"
        user = request.context + ("\n\n" + request.prompt if request.prompt else "")
        kwargs: dict[str, Any] = {
            "model": self.extract_model if is_extract else self.repair_model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": user},
            ],
            "max_tokens": request.max_tokens,
            **(self.extract_options if is_extract else self.repair_options),
        }
        if self.extra_body:
            kwargs["extra_body"] = dict(self.extra_body)
        mode = mode or self.structured
        if is_extract and request.json_schema is not None and mode != "none":
            if mode == "json_schema":
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "records", "schema": request.json_schema},
                }
            else:
                kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def _modes(self, request: LLMRequest) -> list[StructuredMode]:
        if request.purpose != "extract":
            return [self.structured]
        return list(_MODES[_MODES.index(self.structured) :])

    def complete(self, request: LLMRequest) -> LLMResponse:
        sdk = _sdk()
        last: Exception | None = None
        for mode in self._modes(request):
            kwargs = self.build(request, mode)
            try:
                completion = self.client.chat.completions.create(**kwargs)
            except sdk.BadRequestError as e:
                if "response_format" in kwargs:
                    last = e
                    continue  # server does not support this mode: step down
                raise LLMError(f"bad request: {e}") from e
            except sdk.APIError as e:
                raise LLMError(_describe(e)) from e
            if mode != self.structured:
                self.structured = mode
            return self._response(completion, request, kwargs["model"])
        raise LLMError(f"server rejected every structured-output mode: {last}")

    async def acomplete(self, request: LLMRequest) -> LLMResponse:
        sdk = _sdk()
        last: Exception | None = None
        for mode in self._modes(request):
            kwargs = self.build(request, mode)
            try:
                completion = await self.async_client.chat.completions.create(**kwargs)
            except sdk.BadRequestError as e:
                if "response_format" in kwargs:
                    last = e
                    continue
                raise LLMError(f"bad request: {e}") from e
            except sdk.APIError as e:
                raise LLMError(_describe(e)) from e
            if mode != self.structured:
                self.structured = mode
            return self._response(completion, request, kwargs["model"])
        raise LLMError(f"server rejected every structured-output mode: {last}")

    # --------------------------------------------------------------- response

    def _response(self, completion: Any, request: LLMRequest, model: str) -> LLMResponse:
        if not getattr(completion, "choices", None):
            raise LLMError("the server returned no choices")
        choice = completion.choices[0]
        finish = getattr(choice, "finish_reason", None)
        if finish == "length":
            raise LLMError("the model's reply was cut off at max_tokens")
        if finish == "content_filter":
            raise LLMError("the server's content filter blocked the reply")
        text = getattr(choice.message, "content", None) or ""
        if not text.strip():
            raise LLMError(f"the model returned no content (finish_reason={finish!r})")
        if request.purpose == "extract" and request.output_type is not None:
            text = _validated_json(text, request)
        usage = getattr(completion, "usage", None)
        inp = int(getattr(usage, "prompt_tokens", 0) or 0)
        out = int(getattr(usage, "completion_tokens", 0) or 0)
        served = getattr(completion, "model", None) or model
        return LLMResponse(
            text=text,
            model=served,
            input_tokens=inp,
            output_tokens=out,
            cost_usd=estimate_cost(served, inp, out, prices=self.prices) if self.prices else None,
            meta={"finish_reason": finish, "structured": self.structured},
        )


_FENCED = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)


def _validated_json(text: str, request: LLMRequest) -> str:
    """Parse and validate an extraction reply; raise LLMError if it is not valid."""
    assert request.output_type is not None
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCED.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    problem = "no JSON object found"
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError as e:
            problem = f"invalid JSON: {e}"
            continue
        try:
            return request.output_type.model_validate(data).model_dump_json()
        except ValidationError as e:
            problem = f"JSON does not match the schema: {str(e)[:300]}"
    raise LLMError(f"extraction reply rejected ({problem})")


def _sdk() -> Any:
    try:
        import openai
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise LLMError(
            "OpenAICompatLLM needs the 'openai' package: pip install 'parsemend[openai]'"
        ) from e
    return openai


def _describe(e: Exception) -> str:
    sdk = _sdk()
    if isinstance(e, sdk.APITimeoutError):
        return "OpenAI-compatible server: request timed out"
    if isinstance(e, sdk.APIConnectionError):
        return "OpenAI-compatible server: connection failed (is it running?)"
    if isinstance(e, sdk.NotFoundError):
        return f"OpenAI-compatible server: not found (unknown model?): {e}"
    if isinstance(e, sdk.APIStatusError):
        return f"OpenAI-compatible server error {e.status_code}: {e}"
    return f"OpenAI-compatible server error: {e}"
