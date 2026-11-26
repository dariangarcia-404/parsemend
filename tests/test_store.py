from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from parsemend import FileStore, MemoryStore
from parsemend.store import iter_provenance, sha256

CODE = "def parse(raw):\n    return []\n"


def test_versions_increment_newest_first(file_store: FileStore) -> None:
    a = file_store.save("shop", CODE, {"model": "m1"})
    b = file_store.save("shop", CODE.replace("[]", "[ ]"), {"model": "m2"})
    assert (a.version, b.version) == (1, 2)
    assert [v.version for v in file_store.versions("shop")] == [2, 1]
    assert file_store.versions("other") == []


def test_files_and_provenance(file_store: FileStore) -> None:
    sp = file_store.save(
        "shop", CODE, {"model": "claude-x", "created_at": "2026-01-01", "agreement": 0.97}
    )
    pdir = file_store.root / "shop" / "parsers"
    code = (pdir / "v0001.py").read_text()
    meta = json.loads((pdir / "v0001.json").read_text())
    assert code.startswith("# parsemend healed parser: shop v0001")
    assert "# model: claude-x" in code
    assert code.endswith(CODE)
    assert meta["code_sha256"] == sha256(code)
    assert meta["model"] == "claude-x"
    assert meta["version"] == 1
    assert sp.label == "v0001"
    assert next(iter(iter_provenance(file_store, "shop")))["model"] == "claude-x"


def test_tampered_versions_are_skipped(
    file_store: FileStore, caplog: pytest.LogCaptureFixture
) -> None:
    file_store.save("shop", CODE, {})
    file_store.save("shop", CODE, {})
    path = file_store.root / "shop" / "parsers" / "v0002.py"
    path.write_text(path.read_text() + "\nimport os\n")
    assert [v.version for v in file_store.versions("shop")] == [1]
    assert "tampered" in caplog.text
    assert [v.version for v in FileStore(file_store.root, verify=False).versions("shop")] == [2, 1]


def test_unreadable_provenance_is_skipped(file_store: FileStore) -> None:
    file_store.save("shop", CODE, {})
    (file_store.root / "shop" / "parsers" / "v0001.json").write_text("{not json")
    assert file_store.versions("shop") == []


def test_retire(file_store: FileStore) -> None:
    file_store.save("shop", CODE, {})
    file_store.save("shop", CODE, {})
    file_store.retire("shop", 2, "site reverted")
    assert [v.version for v in file_store.versions("shop")] == [1]
    meta = json.loads((file_store.root / "shop" / "parsers" / "v0002.json").read_text())
    assert meta["retired"]["reason"] == "site reverted"


def test_concurrent_saves_get_distinct_versions(file_store: FileStore) -> None:
    results = []

    def save() -> None:
        results.append(file_store.save("shop", CODE, {}).version)

    threads = [threading.Thread(target=save) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == list(range(1, 13))
    assert len(file_store.versions("shop")) == 12


def test_last_good_roundtrip(file_store: FileStore) -> None:
    assert file_store.load_last_good("shop") is None
    file_store.save_last_good("shop", [{"a": 1}], "hand")
    lg = file_store.load_last_good("shop")
    assert lg is not None
    assert lg.records == [{"a": 1}]
    assert lg.source == "hand"
    assert lg.saved_at
    (file_store.root / "shop" / "last_good.json").write_text("garbage")
    assert file_store.load_last_good("shop") is None


@pytest.mark.parametrize("name", ["../escape", "a/b", "", ".hidden", "x" * 101, "a b"])
def test_names_cannot_escape_the_root(tmp_path: Path, name: str) -> None:
    store = FileStore(tmp_path)
    with pytest.raises(ValueError, match="invalid mender name"):
        store.save(name, CODE, {})


def test_memory_store() -> None:
    store = MemoryStore()
    store.save("a", CODE, {"x": 1})
    store.save("a", CODE, {"x": 2})
    assert [v.provenance["x"] for v in store.versions("a")] == [2, 1]
    store.save_last_good("a", [{"r": 1}], "v0002")
    assert store.load_last_good("a").records == [{"r": 1}]  # type: ignore[union-attr]
