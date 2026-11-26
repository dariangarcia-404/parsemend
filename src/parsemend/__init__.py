"""parsemend: self-healing parsers.

When validation says a parser's output is broken (a site redesign, schema
drift), parsemend keeps the data fresh with a cheap model, asks a strong model
to write a replacement parser, and accepts it only after it passes a set of
gates inside a sandbox. Accepted parsers are stored as versioned files with
provenance and tried first next time.

    from parsemend import Mender, AnthropicLLM, min_records

    mender = Mender("shop", schema=Product, parser=parse_products,
                    validators=[min_records(5)], llm=AnthropicLLM())
    products = mender.parse(html)
"""

import logging

from ._version import __version__
from .compare import Agreement, agreement
from .control import HealPolicy, HealState
from .errors import HealError, LLMError, ParsemendError, SandboxUnavailable, StoreError
from .fingerprint import structural_fingerprint
from .gates import GateResult
from .llm import (
    AnthropicLLM,
    FakeLLM,
    LLMRequest,
    LLMResponse,
    OpenAICompatLLM,
    RecordingLLM,
    ReplayLLM,
)
from .llm.base import LLM, AsyncLLM
from .mender import MendableParser, Mender, mendable
from .policy import DEFAULT_ALLOWED_IMPORTS, check_source
from .results import Attempt, HealReport, HealSkipped, MendResult, ParserTrial
from .sandbox import Sandbox, SandboxLimits, SandboxResult, sandbox_capabilities
from .slim import LEAN_KEEP_ATTRS, chunk_text, slim, slim_html, slim_json
from .store import FileStore, MemoryStore, ParserStore, StoredParser
from .validators import (
    ValidationReport,
    Validator,
    in_range,
    max_records,
    min_records,
    not_blank,
    rows,
    unique,
)

__all__ = [
    "DEFAULT_ALLOWED_IMPORTS",
    "LEAN_KEEP_ATTRS",
    "LLM",
    "Agreement",
    "AnthropicLLM",
    "AsyncLLM",
    "Attempt",
    "FakeLLM",
    "FileStore",
    "GateResult",
    "HealError",
    "HealPolicy",
    "HealReport",
    "HealSkipped",
    "HealState",
    "LLMError",
    "LLMRequest",
    "LLMResponse",
    "MemoryStore",
    "MendResult",
    "MendableParser",
    "Mender",
    "OpenAICompatLLM",
    "ParsemendError",
    "ParserStore",
    "ParserTrial",
    "RecordingLLM",
    "ReplayLLM",
    "Sandbox",
    "SandboxLimits",
    "SandboxResult",
    "SandboxUnavailable",
    "StoreError",
    "StoredParser",
    "ValidationReport",
    "Validator",
    "__version__",
    "agreement",
    "check_source",
    "chunk_text",
    "in_range",
    "max_records",
    "mendable",
    "min_records",
    "not_blank",
    "rows",
    "sandbox_capabilities",
    "slim",
    "slim_html",
    "slim_json",
    "structural_fingerprint",
    "unique",
]

# Libraries should not configure logging; callers opt in with logging.basicConfig().
logging.getLogger("parsemend").addHandler(logging.NullHandler())
