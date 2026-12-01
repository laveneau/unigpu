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
        """Write a line at the current indentation level.

        :param text: the line, without its indentation.
        """

    @abstractmethod
    def open(self, header: str = "") -> None:
        """Open a block: ``header {`` (or just ``{`` for an anonymous scope).

        :param header: what precedes the brace.
        """

    @abstractmethod
    def reopen(self, header: str) -> None:
        """Close the current block and open another one: ``} header {`` (else, else if).

        :param header: what is between the braces.
        """

    @abstractmethod
    def close(self) -> None:
        """Close the current block: ``}``."""

    @abstractmethod
    def block(self, header: str) -> ContextManager[None]:
        """Write a block ``header { ... }``.

        :param header: what precedes the brace.
        :return: context manager: the block holds the lines written inside the ``with``.
        """


class IndentedWriter(CodeWriter):
    """Writer that indents the lines by four spaces per open block.

    :param level: indentation level of the first line.
    """

    INDENT = "    "

    def __init__(self, level: int = 1):
        """Start without any line; by default, the lines belong to the body of a function."""
        self._level = level
        self._lines: List[str] = []

    @property
    def lines(self) -> List[str]:
        """Copied, with their indentation."""
        return list(self._lines)

    def line(self, text: str) -> None:
        """Add the spaces of the open blocks."""
        self._lines.append(self.INDENT * self._level + text)

    def open(self, header: str = "") -> None:
        """Indent the lines that follow."""
        self.line(f"{header} {{" if header else "{")
        self._level += 1

    def reopen(self, header: str) -> None:
        """Write the braces one level above the lines of both blocks."""
        self._level -= 1
        self.line(f"}} {header} {{")
        self._level += 1

    def close(self) -> None:
        """Write the brace one level above the lines of the block."""
        self._level -= 1
        self.line("}")

    @contextmanager
    def block(self, header: str) -> Iterator[None]:
        """Open the block, then close it if no error is raised inside."""
        self.open(header)
        yield
        self.close()
