"""Inspection of the bytecode of kernels: names they use, device functions they call.

Works without the source code (unlike :mod:`unigpu.compiler.source`): the
backends use it to decide, before compiling, what a kernel needs.
"""

from __future__ import annotations

import dis
import inspect
from types import CodeType
from typing import Any, Callable, Iterator, Optional, Set

#: Instructions that read a global or a closure variable.
_LOAD_INSTRUCTIONS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF", "LOAD_CLASSDEREF"})


def nested_codes(function: Callable[..., Any]) -> Iterator[CodeType]:
    """Code of ``function`` and of the code nested in it (comprehensions, lambdas...)."""
    codes = [function.__code__]
    while codes:
        code = codes.pop()
        yield code
        codes.extend(c for c in code.co_consts if inspect.iscode(c))


def code_names(function: Callable[..., Any]) -> Set[str]:
    """Global names and attributes used by ``function`` (``gpu``, ``threadIdx``, ``x``...)."""
    return {name for code in nested_codes(function) for name in code.co_names}


def loaded_names(function: Callable[..., Any]) -> Set[str]:
    """Global and closure variables read by ``function`` (not the attributes)."""
    return {instruction.argval for code in nested_codes(function)
            for instruction in dis.get_instructions(code)
            if instruction.opname in _LOAD_INSTRUCTIONS}


def referenced(function: Callable[..., Any], name: str) -> Any:
    """Value of the closure or global variable ``name`` of ``function`` (``None`` if absent)."""
    code = function.__code__
    if name in code.co_freevars:
        try:
            return (function.__closure__ or ())[code.co_freevars.index(name)].cell_contents
        except ValueError:  # variable of the enclosing function not assigned yet
            return None
    return function.__globals__.get(name)


def names_with_callees(function: Callable[..., Any],
                       seen: Optional[Set[int]] = None) -> Set[str]:
    """:func:`code_names` and closure variables of ``function`` and of the device
    functions it calls, recursively."""
    seen = set() if seen is None else seen
    if id(function) in seen:
        return set()
    seen.add(id(function))
    names = code_names(function) | set(function.__code__.co_freevars)
    for name in list(names):
        callee = referenced(function, name)
        if getattr(callee, "__unigpu_device__", False):
            names |= names_with_callees(callee.py_func, seen)
    return names
