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
        """Cached result for ``(owner, key)``, or ``compile_()`` on first use."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of results remembered."""


class WeakCompilationCache(CompilationCache):
    """Entries attached to their owner through a weak reference: they
    disappear with it."""

    def __init__(self) -> None:
        self._entries: weakref.WeakKeyDictionary[Any, Dict[Hashable, Any]] = \
            weakref.WeakKeyDictionary()
        self._lock = threading.Lock()

    def get_or_compile(self, owner: Any, key: Hashable,
                       compile_: Callable[[], Compiled]) -> Compiled:
        with self._lock:
            entries = self._entries.setdefault(owner, {})
            if key in entries:
                return entries[key]
        compiled = compile_()
        with self._lock:
            return entries.setdefault(key, compiled)

    def __len__(self) -> int:
        return sum(len(entries) for entries in self._entries.values())
