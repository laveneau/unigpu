"""Writing indented C code."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List


class CodeWriter:
    """Accumulate lines of C code, handling the indentation of ``{ }`` blocks."""

    INDENT = "    "

    def __init__(self, level: int = 1):
        self._level = level
        self._lines: List[str] = []

    @property
    def lines(self) -> List[str]:
        """Lines written (copy)."""
        return list(self._lines)

    def line(self, text: str) -> None:
        """Write a line at the current indentation level."""
        self._lines.append(self.INDENT * self._level + text)

    def open(self, header: str = "") -> None:
        """Open a block: ``header {`` (or just ``{`` for an anonymous scope)."""
        self.line(f"{header} {{" if header else "{")
        self._level += 1

    def reopen(self, header: str) -> None:
        """Close the current block and open another one: ``} header {`` (else, else if)."""
        self._level -= 1
        self.line(f"}} {header} {{")
        self._level += 1

    def close(self) -> None:
        """Close the current block: ``}``."""
        self._level -= 1
        self.line("}")

    @contextmanager
    def block(self, header: str) -> Iterator[None]:
        """Block ``header { ... }`` as a context manager."""
        self.open(header)
        yield
        self.close()
