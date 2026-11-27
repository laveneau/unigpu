"""Cache of compiled kernels (one per kernel, per device and per argument types)."""

from __future__ import annotations

import threading
import weakref
from typing import Any, Callable, Dict, Hashable, TypeVar

Compiled = TypeVar("Compiled")


class CompilationCache:
    """Remember compilation results.

    Entries are attached to the kernel through a weak reference: they
    disappear with it.
    """

    def __init__(self) -> None:
        self._entries: weakref.WeakKeyDictionary[Any, Dict[Hashable, Any]] = \
            weakref.WeakKeyDictionary()
        self._lock = threading.Lock()

    def get_or_compile(self, owner: Any, key: Hashable,
                       compile_: Callable[[], Compiled]) -> Compiled:
        """Cached result for ``(owner, key)``, or ``compile_()`` on first use."""
        with self._lock:
            entries = self._entries.setdefault(owner, {})
            if key in entries:
                return entries[key]
        compiled = compile_()
        with self._lock:
            return entries.setdefault(key, compiled)

    def __len__(self) -> int:
        return sum(len(entries) for entries in self._entries.values())
