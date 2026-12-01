"""Cache of compiled kernels (one per kernel, per device and per argument types)."""

from __future__ import annotations

import threading
import weakref
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Hashable, TypeVar

Compiled = TypeVar("Compiled")


class CompilationCache(ABC):
    """Remember compilation results, per owner (a kernel) and per key."""

    @abstractmethod
    def get_or_compile(self, owner: Any, key: Hashable,
                       compile_: Callable[[], Compiled]) -> Compiled:
        """Find a result, or compile it on first use.

        :param owner: object to which the result belongs (a kernel).
        :param key: what tells the results of one owner apart (device, argument types).
        :param compile_: called without argument when there is no result yet.
        :return: the remembered result, or that of ``compile_()``.
        """

    @abstractmethod
    def __len__(self) -> int:
        """Count the results remembered.

        :return: number of results, all owners together.
        """


class WeakCompilationCache(CompilationCache):
    """Entries attached to their owner through a weak reference: they
    disappear with it."""

    def __init__(self) -> None:
        """Start without any result."""
        self._entries: weakref.WeakKeyDictionary[Any, Dict[Hashable, Any]] = \
            weakref.WeakKeyDictionary()
        self._lock = threading.Lock()

    def get_or_compile(self, owner: Any, key: Hashable,
                       compile_: Callable[[], Compiled]) -> Compiled:
        """Compile outside the lock: if several threads compile the same key, they all receive the
        first result stored."""
        with self._lock:
            entries = self._entries.setdefault(owner, {})
            if key in entries:
                return entries[key]
        compiled = compile_()
        with self._lock:
            return entries.setdefault(key, compiled)

    def __len__(self) -> int:
        """Count the entries of the owners that still exist."""
        return sum(len(entries) for entries in self._entries.values())
