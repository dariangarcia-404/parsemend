"""Deterministic backends for tests, demos and offline benchmarks.

* :class:`FakeLLM` returns scripted answers: records for ``extract`` and a
  sequence of parser sources for ``repair``.
* :class:`RecordingLLM` wraps a real backend and saves every response to a
  JSON file.
* :class:`ReplayLLM` plays such a file back, offline, matching requests by
  fingerprint and falling back to order of appearance.

None of these call a model. Results produced with them measure parsemend's
plumbing, not model quality, and should be labelled that way.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..errors import LLMError
from .base import LLM, LLMRequest, LLMResponse

ExtractScript = Sequence[dict[str, Any]] | Callable[[LLMRequest], Sequence[dict[str, Any]]]
RepairScript = Sequence[str] | Callable[[LLMRequest, int], str]


class FakeLLM:
    """Scripted backend.

    Args:
        extract: records to return for every extraction request, or a
            function ``(request) -> records``.
        repairs: parser sources returned in order (one per repair request;
            the last one repeats), or a function ``(request, n) -> source``
            where ``n`` counts repair requests from 0.
        model: model name reported in responses.
        cost_usd: estimated cost reported on every response (``None``: unknown,
            like an unpriced model). For testing cost accounting.
        delay: seconds each call takes (``time.sleep`` in :meth:`complete`,
            ``asyncio.sleep`` in :meth:`acomplete`). For testing concurrency.

    ``calls`` records every request, for assertions.
    """

    def __init__(
        self,
        extract: ExtractScript | None = None,
        repairs: RepairScript | None = None,
        model: str = "fake",
        cost_usd: float | None = None,
        delay: float = 0.0,
    ) -> None:
        self.extract = extract
        self.repairs = repairs
        self.model = model
        self.cost_usd = cost_usd
        self.delay = delay
        self.calls: list[LLMRequest] = []
        self._repair_count = 0
        self._lock = threading.Lock()

    def complete(self, request: LLMRequest) -> LLMResponse:
        if self.delay:
            time.sleep(self.delay)
        return self._answer(request)

    async def acomplete(self, request: LLMRequest) -> LLMResponse:
        if self.delay:
            await asyncio.sleep(self.delay)
        return self._answer(request)

    def _answer(self, request: LLMRequest) -> LLMResponse:
        with self._lock:
            self.calls.append(request)
            if request.purpose == "extract":
                if self.extract is None:
                    raise LLMError("FakeLLM has no extraction script")
                records = self.extract(request) if callable(self.extract) else self.extract
                text = json.dumps({"records": list(records)})
            else:
                if self.repairs is None:
                    raise LLMError("FakeLLM has no repair script")
                n = self._repair_count
                self._repair_count += 1
                if callable(self.repairs):
                    code = self.repairs(request, n)
                else:
                    if not self.repairs:
                        raise LLMError("FakeLLM repair script is empty")
                    code = self.repairs[min(n, len(self.repairs) - 1)]
                text = f"```python\n{code}\n```"
        return LLMResponse(text=text, model=self.model, cost_usd=self.cost_usd)


class RecordingLLM:
    """Wrap a backend and append every response to ``path`` (JSON)."""

    def __init__(self, inner: LLM, path: str | Path) -> None:
        self.inner = inner
        self.path = Path(path)
        self._entries: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def complete(self, request: LLMRequest) -> LLMResponse:
        response = self.inner.complete(request)
        self._record(request, response)
        return response

    async def acomplete(self, request: LLMRequest) -> LLMResponse:
        acomplete = getattr(self.inner, "acomplete", None)
        if acomplete is not None:
            response: LLMResponse = await acomplete(request)
        else:
            import asyncio

            response = await asyncio.to_thread(self.inner.complete, request)
        self._record(request, response)
        return response

    def _record(self, request: LLMRequest, response: LLMResponse) -> None:
        with self._lock:
            self._entries.append(
                {
                    "purpose": request.purpose,
                    "fingerprint": request.fingerprint(),
                    **asdict(response),
                }
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"format": "parsemend-recording/1", "entries": self._entries}
            self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")


class ReplayLLM:
    """Play back a recording made by :class:`RecordingLLM` (or written by hand).

    A request is answered by the first unused entry with the same fingerprint;
    if there is none and ``strict`` is False, by the next unused entry with the
    same purpose. That keeps recordings usable when prompt wording changes.
    """

    def __init__(self, path: str | Path, strict: bool = False) -> None:
        data = json.loads(Path(path).read_text("utf-8"))
        self.entries: list[dict[str, Any]] = list(data["entries"])
        self.strict = strict
        self._used: set[int] = set()
        self._lock = threading.Lock()

    def complete(self, request: LLMRequest) -> LLMResponse:
        fp = request.fingerprint()
        with self._lock:
            index = self._find(lambda e: e.get("fingerprint") == fp)
            if index is None and not self.strict:
                index = self._find(lambda e: e.get("purpose") == request.purpose)
            if index is None:
                raise LLMError(f"no recorded {request.purpose} response left to replay")
            self._used.add(index)
            e = self.entries[index]
        return LLMResponse(
            text=e["text"],
            model=e.get("model", "replay"),
            input_tokens=e.get("input_tokens", 0),
            output_tokens=e.get("output_tokens", 0),
            cache_read_tokens=e.get("cache_read_tokens", 0),
            cache_write_tokens=e.get("cache_write_tokens", 0),
            cost_usd=e.get("cost_usd"),
            meta={"replayed": True, **(e.get("meta") or {})},
        )

    async def acomplete(self, request: LLMRequest) -> LLMResponse:
        return self.complete(request)

    def _find(self, pred: Callable[[dict[str, Any]], bool]) -> int | None:
        for i, e in enumerate(self.entries):
            if i not in self._used and pred(e):
                return i
        return None
