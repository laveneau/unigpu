"""Writing indented C code."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import ContextManager, Iterator, List


class CodeWriter(ABC):
    """Accumulate lines of C code, handling the indentation of ``{ }`` blocks."""

    @property
    @abstractmethod
    def lines(self) -> List[str]:
        """Lines written (copy)."""

    @abstractmethod
    def line(self, text: str) -> None:
        """Write a line at the current indentation level."""

    @abstractmethod
    def open(self, header: str = "") -> None:
        """Open a block: ``header {`` (or just ``{`` for an anonymous scope)."""

    @abstractmethod
    def reopen(self, header: str) -> None:
        """Close the current block and open another one: ``} header {`` (else, else if)."""

    @abstractmethod
    def close(self) -> None:
        """Close the current block: ``}``."""

    @abstractmethod
    def block(self, header: str) -> ContextManager[None]:
        """Block ``header { ... }`` as a context manager."""


class IndentedWriter(CodeWriter):
    """Writer that indents the lines by four spaces per open block."""

    INDENT = "    "

    def __init__(self, level: int = 1):
        self._level = level
        self._lines: List[str] = []

    @property
    def lines(self) -> List[str]:
        return list(self._lines)

    def line(self, text: str) -> None:
        self._lines.append(self.INDENT * self._level + text)

    def open(self, header: str = "") -> None:
        self.line(f"{header} {{" if header else "{")
        self._level += 1

    def reopen(self, header: str) -> None:
        self._level -= 1
        self.line(f"}} {header} {{")
        self._level += 1

    def close(self) -> None:
        self._level -= 1
        self.line("}")

    @contextmanager
    def block(self, header: str) -> Iterator[None]:
        self.open(header)
        yield
        self.close()
