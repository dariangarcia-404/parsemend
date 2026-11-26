"""Versioned storage for healed parsers and last-good data.

:class:`FileStore` layout (one directory per mender name)::

    .parsemend/
      shop-products/
        parsers/
          v0001.py      # the accepted parser, with a provenance header comment
          v0001.json    # provenance: model, date, input hash, scores, sha256
          v0002.py
          v0002.json
        last_good.json  # records from the most recent successful run

Versions are immutable and numbered; a new version never overwrites an old
one (claimed with ``O_CREAT | O_EXCL``, so concurrent processes cannot both
write ``v0003``). Each provenance file records the SHA-256 of its code file,
and :meth:`FileStore.versions` skips any version whose code no longer matches
(edited by hand, corrupted, or tampered with) unless ``verify=False``.

Stored parsers are code, so they are only ever executed inside the sandbox,
exactly like fresh candidates.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .errors import StoreError

log = logging.getLogger("parsemend")

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_name(name: str) -> str:
    if not _NAME_RE.match(name) or ".." in name:
        raise ValueError(
            f"invalid mender name {name!r}: use letters, digits, '_', '-' and '.' (max 100)"
        )
    return name


@dataclass(frozen=True)
class StoredParser:
    """One accepted parser version."""

    name: str
    version: int
    code: str
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"v{self.version:04d}"


@dataclass(frozen=True)
class LastGood:
    """Records from the most recent run that passed validation."""

    records: list[dict[str, Any]]
    saved_at: str
    source: str


@runtime_checkable
class ParserStore(Protocol):
    """Where accepted parsers and last-good data live."""

    def versions(self, name: str) -> list[StoredParser]:
        """All usable versions, newest first."""
        ...

    def save(self, name: str, code: str, provenance: dict[str, Any]) -> StoredParser:
        """Store a newly accepted parser as the next version."""
        ...

    def load_last_good(self, name: str) -> LastGood | None: ...

    def save_last_good(self, name: str, records: Sequence[dict[str, Any]], source: str) -> None: ...


def _header(name: str, version: int, provenance: dict[str, Any]) -> str:
    lines = [
        f"# parsemend healed parser: {name} v{version:04d}",
        "# Written by an LLM backend and accepted by parsemend's gates. Runs only in the sandbox.",
    ]
    for key in ("created_at", "model", "input_sha256", "agreement", "attempt"):
        if key in provenance:
            lines.append(f"# {key}: {provenance[key]}")
    lines.append(
        "# Full provenance is in the matching .json file. Do not edit: the sha256 is checked."
    )
    return "\n".join(lines) + "\n\n"


class FileStore:
    """Store parsers and last-good data as plain files under ``root``."""

    def __init__(self, root: str | os.PathLike[str] = ".parsemend", verify: bool = True) -> None:
        self.root = Path(root)
        self.verify = verify

    def _dir(self, name: str) -> Path:
        return self.root / check_name(name)

    def versions(self, name: str) -> list[StoredParser]:
        pdir = self._dir(name) / "parsers"
        if not pdir.is_dir():
            return []
        out = []
        for meta_path in sorted(pdir.glob("v*.json"), reverse=True):
            m = re.fullmatch(r"v(\d+)\.json", meta_path.name)
            if not m:
                continue
            code_path = meta_path.with_suffix(".py")
            try:
                provenance = json.loads(meta_path.read_text("utf-8"))
                code = code_path.read_text("utf-8")
            except (OSError, ValueError) as e:
                log.warning("parsemend: skipping unreadable %s: %s", code_path, e)
                continue
            if self.verify and provenance.get("code_sha256") != sha256(code):
                log.warning(
                    "parsemend: skipping %s: sha256 does not match its provenance "
                    "(edited or tampered with)",
                    code_path,
                )
                continue
            if provenance.get("retired"):
                continue
            out.append(StoredParser(name, int(m.group(1)), code, provenance))
        return out

    def save(self, name: str, code: str, provenance: dict[str, Any]) -> StoredParser:
        pdir = self._dir(name) / "parsers"
        pdir.mkdir(parents=True, exist_ok=True)
        existing = [
            int(m.group(1))
            for p in pdir.glob("v*.py")
            if (m := re.fullmatch(r"v(\d+)\.py", p.name))
        ]
        version = max(existing, default=0) + 1
        for _ in range(1000):
            code_path = pdir / f"v{version:04d}.py"
            try:
                fd = os.open(code_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                version += 1
                continue
            break
        else:  # pragma: no cover - would need 1000 concurrent writers
            raise StoreError(f"could not claim a version number in {pdir}")
        full = _header(name, version, provenance) + code
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(full)
        meta = {
            **provenance,
            "name": name,
            "version": version,
            "code_sha256": sha256(full),
        }
        _atomic_write(code_path.with_suffix(".json"), json.dumps(meta, indent=2, sort_keys=True))
        return StoredParser(name, version, full, meta)

    def retire(self, name: str, version: int, reason: str) -> None:
        """Mark a version as no longer to be tried (it stays on disk for audit)."""
        meta_path = self._dir(name) / "parsers" / f"v{version:04d}.json"
        meta = json.loads(meta_path.read_text("utf-8"))
        meta["retired"] = {"at": _now(), "reason": reason}
        _atomic_write(meta_path, json.dumps(meta, indent=2, sort_keys=True))

    def load_last_good(self, name: str) -> LastGood | None:
        path = self._dir(name) / "last_good.json"
        try:
            data = json.loads(path.read_text("utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            log.warning("parsemend: unreadable %s: %s", path, e)
            return None
        return LastGood(data.get("records", []), data.get("saved_at", ""), data.get("source", ""))

    def save_last_good(self, name: str, records: Sequence[dict[str, Any]], source: str) -> None:
        path = self._dir(name) / "last_good.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_at": _now(),
            "source": source,
            "count": len(records),
            "records": list(records),
        }
        _atomic_write(path, json.dumps(payload, ensure_ascii=False, default=str))


class MemoryStore:
    """In-memory store for tests and one-off scripts."""

    def __init__(self) -> None:
        self._parsers: dict[str, list[StoredParser]] = {}
        self._last_good: dict[str, LastGood] = {}

    def versions(self, name: str) -> list[StoredParser]:
        return list(reversed(self._parsers.get(name, [])))

    def save(self, name: str, code: str, provenance: dict[str, Any]) -> StoredParser:
        items = self._parsers.setdefault(name, [])
        sp = StoredParser(name, len(items) + 1, code, {**provenance, "code_sha256": sha256(code)})
        items.append(sp)
        return sp

    def load_last_good(self, name: str) -> LastGood | None:
        return self._last_good.get(name)

    def save_last_good(self, name: str, records: Sequence[dict[str, Any]], source: str) -> None:
        self._last_good[name] = LastGood(list(records), _now(), source)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def iter_provenance(store: FileStore, name: str) -> Iterator[dict[str, Any]]:
    """Provenance of every stored version (including retired ones), oldest first."""
    pdir = store.root / check_name(name) / "parsers"
    for meta_path in sorted(pdir.glob("v*.json")):
        yield json.loads(meta_path.read_text("utf-8"))
