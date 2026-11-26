"""The per-parser heal lock: thread, asyncio and file layers."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

from parsemend._locks import FileLock, HealLock


def test_file_lock_excludes_a_second_holder(tmp_path: Path) -> None:
    path = tmp_path / "d" / "heal.lock"
    first, second = FileLock(path), FileLock(path)
    assert first.try_acquire()
    assert first.held
    assert not second.try_acquire()  # separate open file descriptions conflict
    first.release()
    first.release()  # idempotent
    assert second.try_acquire()
    with pytest.raises(RuntimeError, match="already held"):
        second.try_acquire()
    second.release()


def test_heal_locks_with_equal_keys_share_one_lock(tmp_path: Path) -> None:
    a = HealLock(("k", 1))
    b = HealLock(("k", 1))
    held = a.acquire(timeout=1)
    assert held is not None
    assert b.acquire(timeout=0) is None
    assert HealLock(("k", 2)).acquire(timeout=0) is not None  # other key: independent
    held.release()
    held.release()  # idempotent
    again = b.acquire(timeout=0)
    assert again is not None
    again.release()


def test_acquire_waits_for_the_holder(tmp_path: Path) -> None:
    lock = HealLock(("wait", str(tmp_path)), lambda: FileLock(tmp_path / "heal.lock"))
    held = lock.acquire(timeout=1)
    assert held is not None
    threading.Timer(0.2, held.release).start()
    started = time.monotonic()
    second = lock.acquire(timeout=5)
    assert second is not None
    assert time.monotonic() - started >= 0.15
    second.release()


def test_file_layer_times_out_and_releases_the_thread_layer(tmp_path: Path) -> None:
    path = tmp_path / "heal.lock"
    outsider = FileLock(path)  # stands in for another process
    assert outsider.try_acquire()
    lock = HealLock(("file-timeout", str(tmp_path)), lambda: FileLock(path))
    assert lock.acquire(timeout=0.1) is None
    assert asyncio.run(lock.aacquire(timeout=0.1)) is None
    outsider.release()
    held = lock.acquire(timeout=1)  # the thread layer was not left held
    assert held is not None
    held.release()


def test_async_waiters_take_turns_without_blocking_the_loop(tmp_path: Path) -> None:
    lock = HealLock(("async", str(tmp_path)), lambda: FileLock(tmp_path / "heal.lock"))
    inside = 0
    peak = 0

    async def worker() -> None:
        nonlocal inside, peak
        held = await lock.aacquire(timeout=5)
        assert held is not None
        try:
            inside += 1
            peak = max(peak, inside)
            await asyncio.sleep(0.05)
            inside -= 1
        finally:
            held.release()

    async def main() -> None:
        await asyncio.gather(*(worker() for _ in range(5)))

    asyncio.run(main())
    assert peak == 1


def test_cancelled_async_waiter_leaves_nothing_held(tmp_path: Path) -> None:
    path = tmp_path / "heal.lock"
    lock = HealLock(("cancel", str(tmp_path)), lambda: FileLock(path))
    outsider = FileLock(path)
    assert outsider.try_acquire()

    async def main() -> None:
        task = asyncio.create_task(lock.aacquire(timeout=10))
        await asyncio.sleep(0.1)  # now holds the thread layer, polling the file layer
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    outsider.release()
    held = lock.acquire(timeout=0)
    assert held is not None
    held.release()
