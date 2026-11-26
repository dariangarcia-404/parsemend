"""The LLM backend protocol.

parsemend owns the prompts and the conversation; a backend only has to turn
one :class:`LLMRequest` into one :class:`LLMResponse`. That keeps backends
tiny (Anthropic, a fake for tests, a replay of recorded responses, or your
own provider) and makes every heal reproducible from its requests.

Each request is single-turn. Repair attempts do not build a growing chat;
instead the next request repeats the stable context (``context``: schema,
sample input, reference records) and appends what went wrong before
(``prompt``). Backends that support prompt caching can cache ``context``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel

Purpose = Literal["extract", "repair"]


@dataclass(frozen=True)
class LLMRequest:
    """One call to a model.

    Attributes:
        purpose: ``"extract"`` (cheap model, structured output) or
            ``"repair"`` (strong model, writes code).
        system: system prompt.
        context: the large, stable part of the user message (cacheable).
        prompt: the part that changes between attempts.
        output_type: for ``extract``, a Pydantic model the reply must match.
        json_schema: the same schema as plain JSON Schema, for backends that
            do not use Pydantic.
        max_tokens: output budget.
    """

    purpose: Purpose
    system: str
    context: str
    prompt: str
    output_type: type[BaseModel] | None = None
    json_schema: dict[str, Any] | None = None
    max_tokens: int = 32_000

    def fingerprint(self) -> str:
        """Stable hash of the request content (used to match recordings)."""
        blob = json.dumps(
            [self.purpose, self.system, self.context, self.prompt, self.json_schema],
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LLMResponse:
    """A model's reply plus what it cost."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None
    """Estimated cost; ``None`` when unknown (fakes, unpriced models)."""
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLM(Protocol):
    """A synchronous backend."""

    def complete(self, request: LLMRequest) -> LLMResponse: ...


@runtime_checkable
class AsyncLLM(Protocol):
    """An asynchronous backend. Backends may implement both protocols."""

    async def acomplete(self, request: LLMRequest) -> LLMResponse: ...
