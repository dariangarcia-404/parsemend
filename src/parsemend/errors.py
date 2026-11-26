"""Exceptions raised by parsemend."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .results import MendResult


class ParsemendError(Exception):
    """Base class for all parsemend errors."""


class SandboxUnavailable(ParsemendError):
    """The requested isolation level cannot be provided on this platform."""


class LLMError(ParsemendError):
    """An LLM backend failed (refusal, truncated output, API error, bad JSON)."""


class StoreError(ParsemendError):
    """The parser store is unreadable or was tampered with."""


class HealError(ParsemendError):
    """Every parser failed validation and healing could not produce fresh data.

    ``last_good`` holds the records from the most recent successful run (empty
    if there never was one), so callers can keep serving stale-but-valid data.
    ``result`` has the full trace of what was tried and why it failed.
    """

    def __init__(self, message: str, result: MendResult[Any]) -> None:
        super().__init__(message)
        self.result = result

    @property
    def last_good(self) -> list[Any]:
        return self.result.records
