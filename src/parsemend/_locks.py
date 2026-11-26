"""Per-parser heal locks: one heal at a time per (store, parser name).

A :class:`HealLock` combines two layers:

* an in-process :class:`threading.Lock`, shared by every :class:`Mender` in the
  process that uses the same store and name (looked up in a registry by key),
  so threads and asyncio tasks do not start duplicate heals;
* an optional inter-process lock from the store (``FileStore`` uses an
  advisory ``flock`` on ``<root>/<name>/heal.lock``), so separate processes
  sharing a store directory do not either.

The synchronous path blocks on the thread lock and polls the file lock. The
asynchronous path polls both with ``asyncio.sleep`` so the event loop keeps
running, and a cancelled waiter never leaves a lock held.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import threading
import time
from collections.abc import Callable, Hashable
from pathlib import Path
from typing import Protocol, runtime_checkable

POLL_INTERVAL = 0.02


@runtime_checkable
class InterProcessLock(Protocol):
    """A non-blocking lock that also excludes other processes.

    A store returns a fresh object for every acquisition attempt.
    """

    def try_acquire(self) -> bool:
        """Take the lock if it is free; never block."""
        ...

    def release(self) -> None: ...


class FileLock:
    """Advisory exclusive lock on a file (``flock`` on POSIX).

    The lock belongs to the open file description, so it is released when the
    holder calls :meth:`release`, closes the file, or dies. One object holds
    at most one acquisition.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._fd: int | None = None

    def try_acquire(self) -> bool:
        if self._fd is not None:
            raise RuntimeError(f"{self.path} is already held by this object")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if not _lock_fd(fd):
                os.close(fd)
                return False
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return True

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            _unlock_fd(fd)
        finally:
            os.close(fd)

    @property
    def held(self) -> bool:
        return self._fd is not None


if sys.platform == "win32":  # pragma: no cover - Windows is not tested
    import msvcrt

    def _lock_fd(fd: int) -> bool:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock_fd(fd: int) -> None:
        with contextlib.suppress(OSError):
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_fd(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _unlock_fd(fd: int) -> None:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)


# ------------------------------------------------------------ in-process part

_registry: dict[Hashable, threading.Lock] = {}
_registry_guard = threading.Lock()


def _thread_lock(key: Hashable) -> threading.Lock:
    with _registry_guard:
        lock = _registry.get(key)
        if lock is None:
            lock = _registry[key] = threading.Lock()
        return lock


class HeldLock:
    """A heal lock that was acquired. :meth:`release` is idempotent."""

    def __init__(self, thread_lock: threading.Lock, file_lock: InterProcessLock | None) -> None:
        self._thread_lock: threading.Lock | None = thread_lock
        self._file_lock = file_lock

    def release(self) -> None:
        thread_lock, self._thread_lock = self._thread_lock, None
        if thread_lock is None:
            return
        try:
            if self._file_lock is not None:
                self._file_lock.release()
        finally:
            thread_lock.release()


class HealLock:
    """The heal lock of one parser.

    Args:
        key: identifies the (store, name) pair; every ``HealLock`` with an
            equal key shares one thread lock.
        file_lock: factory for a fresh inter-process lock, or ``None`` when
            the store has none (e.g. ``MemoryStore``, which lives in one
            process anyway).
    """

    def __init__(
        self,
        key: Hashable,
        file_lock: Callable[[], InterProcessLock] | None = None,
        poll: float = POLL_INTERVAL,
    ) -> None:
        self.key = key
        self._thread_lock = _thread_lock(key)
        self._file_lock = file_lock
        self.poll = poll

    def acquire(self, timeout: float) -> HeldLock | None:
        """Block for up to ``timeout`` seconds. ``None`` if it timed out."""
        deadline = time.monotonic() + max(0.0, timeout)
        remaining = deadline - time.monotonic()
        got = (
            self._thread_lock.acquire(timeout=remaining)
            if remaining > 0
            else self._thread_lock.acquire(blocking=False)
        )
        if not got:
            return None
        try:
            if self._file_lock is None:
                return HeldLock(self._thread_lock, None)
            while True:
                file_lock = self._file_lock()
                if file_lock.try_acquire():
                    return HeldLock(self._thread_lock, file_lock)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._thread_lock.release()
                    return None
                time.sleep(min(self.poll, remaining))
        except BaseException:
            self._thread_lock.release()
            raise

    async def aacquire(self, timeout: float) -> HeldLock | None:
        """Like :meth:`acquire`, but waits with ``asyncio.sleep``."""
        deadline = time.monotonic() + max(0.0, timeout)
        while not self._thread_lock.acquire(blocking=False):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(self.poll, remaining))
        try:
            if self._file_lock is None:
                return HeldLock(self._thread_lock, None)
            while True:
                file_lock = self._file_lock()
                if file_lock.try_acquire():
                    return HeldLock(self._thread_lock, file_lock)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._thread_lock.release()
                    return None
                await asyncio.sleep(min(self.poll, remaining))
        except BaseException:  # includes cancellation while waiting
            self._thread_lock.release()
            raise
