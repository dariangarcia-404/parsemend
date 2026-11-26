"""Anthropic (Claude) backend, using the official ``anthropic`` SDK.

* ``extract`` requests go to a cheap, fast model (default ``claude-haiku-5-5``)
  with structured output: the SDK turns the Pydantic output type into a JSON
  schema (``output_format=``) and the reply is guaranteed to match it.
* ``repair`` requests go to a strong model (default ``claude-opus-5-5``) at
  high effort. For models that support it, the server-side refusal fallback
  is enabled (``fallbacks="default"``), so a safety decline is retried on a
  fallback model inside the same call.
* Both stream (``.stream()`` + ``get_final_message()``) so long outputs do not
  hit HTTP timeouts, and both mark the stable ``context`` block with
  ``cache_control`` so repeated repair attempts reuse the cached prefix.

Credentials are resolved by the SDK (``ANTHROPIC_API_KEY``,
``ANTHROPIC_AUTH_TOKEN`` or an ``ant auth login`` profile).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..errors import LLMError
from .base import LLMRequest, LLMResponse
from .pricing import Price, estimate_cost

if TYPE_CHECKING:
    import anthropic

DEFAULT_EXTRACT_MODEL = "claude-haiku-5-5"
DEFAULT_REPAIR_MODEL = "claude-opus-5-5"

# Models that accept the server-side refusal fallback (`fallbacks="default"`).
FALLBACK_MODELS = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
    }
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicLLM:
    """Claude backend.

    Args:
        extract_model: model for keeping data fresh (structured extraction).
        repair_model: model that writes replacement parsers.
        extract_effort / repair_effort: ``output_config.effort`` per purpose.
        refusal_fallback: enable the server-side refusal fallback on repair
            requests when the repair model supports it.
        client / async_client: pre-configured SDK clients (for proxies,
            timeouts, tests). Created lazily when omitted.
        prices: override the price table used for cost estimates.
    """

    def __init__(
        self,
        extract_model: str = DEFAULT_EXTRACT_MODEL,
        repair_model: str = DEFAULT_REPAIR_MODEL,
        extract_effort: str = "low",
        repair_effort: str = "high",
        refusal_fallback: bool = True,
        client: anthropic.Anthropic | None = None,
        async_client: anthropic.AsyncAnthropic | None = None,
        prices: dict[str, Price] | None = None,
    ) -> None:
        self.extract_model = extract_model
        self.repair_model = repair_model
        self.extract_effort = extract_effort
        self.repair_effort = repair_effort
        self.refusal_fallback = refusal_fallback
        self._client = client
        self._async_client = async_client
        self.prices = prices

    # ---------------------------------------------------------------- clients

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = _sdk().Anthropic()
        return self._client

    @property
    def async_client(self) -> anthropic.AsyncAnthropic:
        if self._async_client is None:
            self._async_client = _sdk().AsyncAnthropic()
        return self._async_client

    # ---------------------------------------------------------------- request

    def build(self, request: LLMRequest) -> tuple[bool, dict[str, Any]]:
        """Return ``(use_beta, kwargs)`` for ``messages.stream``.

        Exposed so tests (and curious users) can inspect the exact request.
        """
        is_extract = request.purpose == "extract"
        model = self.extract_model if is_extract else self.repair_model
        content: list[dict[str, Any]] = [
            {"type": "text", "text": request.context, "cache_control": {"type": "ephemeral"}},
        ]
        if request.prompt:
            content.append({"type": "text", "text": request.prompt})
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": self.extract_effort if is_extract else self.repair_effort},
        }
        if is_extract and request.output_type is not None:
            kwargs["output_format"] = request.output_type
        use_beta = (not is_extract) and self.refusal_fallback and model in FALLBACK_MODELS
        if use_beta:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return use_beta, kwargs

    def complete(self, request: LLMRequest) -> LLMResponse:
        sdk = _sdk()
        use_beta, kwargs = self.build(request)
        api = self.client.beta.messages if use_beta else self.client.messages
        try:
            with api.stream(**kwargs) as stream:
                message = stream.get_final_message()
        except sdk.APIError as e:
            raise LLMError(_describe_api_error(e)) from e
        return self._response(message, kwargs["model"])

    async def acomplete(self, request: LLMRequest) -> LLMResponse:
        sdk = _sdk()
        use_beta, kwargs = self.build(request)
        api = self.async_client.beta.messages if use_beta else self.async_client.messages
        try:
            async with api.stream(**kwargs) as stream:
                message = await stream.get_final_message()
        except sdk.APIError as e:
            raise LLMError(_describe_api_error(e)) from e
        return self._response(message, kwargs["model"])

    # --------------------------------------------------------------- response

    def _response(self, message: Any, requested_model: str) -> LLMResponse:
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            raise LLMError(f"the model declined the request (refusal): {details}")
        if message.stop_reason == "max_tokens":
            raise LLMError("the model's reply was cut off at max_tokens")
        text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text")
        usage = message.usage
        served = getattr(message, "model", None) or requested_model
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        cache_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        return LLMResponse(
            text=text,
            model=served,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cost_usd=estimate_cost(
                served, input_tokens, output_tokens, cache_read, cache_write, self.prices
            ),
            meta={
                "request_id": getattr(message, "_request_id", None),
                "stop_reason": message.stop_reason,
            },
        )


def _sdk() -> Any:
    try:
        import anthropic
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise LLMError(
            "AnthropicLLM needs the 'anthropic' package: pip install 'parsemend[anthropic]'"
        ) from e
    return anthropic


def _describe_api_error(e: Exception) -> str:
    sdk = _sdk()
    # Most specific first: these are the cases a caller can act on.
    if isinstance(e, sdk.AuthenticationError):
        return "Anthropic API: authentication failed (check ANTHROPIC_API_KEY)"
    if isinstance(e, sdk.RateLimitError):
        return "Anthropic API: rate limited (429); retry later"
    if isinstance(e, sdk.NotFoundError):
        return f"Anthropic API: not found (unknown model?): {e}"
    if isinstance(e, sdk.BadRequestError):
        return f"Anthropic API: bad request: {e}"
    if isinstance(e, sdk.APIStatusError):
        return f"Anthropic API error {e.status_code}: {e}"
    if isinstance(e, sdk.APIConnectionError):
        return "Anthropic API: connection failed"
    return f"Anthropic API error: {e}"
