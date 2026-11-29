"""Features that a numba package does not provide (numba-hip), detected before compiling."""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional, Set

from ... import lang
from ...compiler.source import FunctionSource, ParsedSource, SourceReader
from ...core.code import code_names, names_with_callees, referenced
from ...core.driver import KernelSpec
from ...errors import CompilationError, UnigpuError


class Limitations(ABC):
    """Features of the kernel language that a numba package does not provide."""

    library: str
    features: Mapping[str, str]
    advice: str
    dynamic_shared: str

    @abstractmethod
    def check(self, kernel: KernelSpec) -> None:
        """:raises CompilationError: if ``kernel`` (or a device function) uses one of them."""


@dataclass(frozen=True)
class PackageLimitations(Limitations):
    """Limitations listed for one numba package.

    :param library: name of the package, for the messages.
    :param features: name revealing the feature in a kernel → description.
    :param advice: what to do instead.
    """

    library: str = ""
    features: Mapping[str, str] = field(default_factory=dict)
    advice: str = ""
    #: description of dynamic shared memory, if the package does not provide it
    dynamic_shared: str = ""

    def check(self, kernel: KernelSpec) -> None:
        used = names_with_callees(kernel.py_func)
        missing = [text for name, text in self.features.items() if name in used]
        if self.dynamic_shared and uses_dynamic_shared(kernel.py_func):
            missing.append(self.dynamic_shared)
        if missing:
            raise CompilationError(f"{kernel.py_func.__name__}(): {self.library} does not "
                                   f"support {', '.join(missing)}. {self.advice}")


#: numba-cuda provides the whole kernel language.
NO_LIMITATIONS = PackageLimitations()

#: numba's simulator (``NUMBA_ENABLE_CUDASIM=1``) only has the barriers of the block.
CUDA_SIMULATOR_LIMITATIONS = PackageLimitations(
    library="numba's CUDA simulator", features={"syncwarp": "syncwarp()"},
    advice="The simulator of unigpu supports it: gpu.select_device(\"sim\").")

#: Limitations listed by numba-hip itself (README, "Numba HIP: Limitations").
HIP_LIMITATIONS = PackageLimitations(
    library="numba-hip",
    features={"atomic": "atomic operations on arrays (gpu.atomic...)",
              "print": "print() in a kernel", "float16": "float16 (half precision)"},
    dynamic_shared="dynamic shared memory (shared.array(0, ...))",
    advice="On an AMD GPU, the OpenCL backend (ROCm's OpenCL) supports them: "
           "gpu.select_device(\"opencl\").")


def uses_dynamic_shared(function: Callable[..., Any], seen: Optional[Set[int]] = None,
                        sources: SourceReader = ParsedSource) -> bool:
    """True if ``function``, or a device function it calls, declares dynamic shared
    memory (``shared.array(0, dtype)``). A function without source code counts as not.

    :param seen: the functions already examined (by their ``id``).
    :param sources: reading of the source of a function.
    """
    seen = set() if seen is None else seen
    if id(function) in seen:
        return False
    seen.add(id(function))
    return _declares_dynamic_shared(function, sources) or any(
        uses_dynamic_shared(callee.py_func, seen, sources) for callee in _device_callees(function))


def _declares_dynamic_shared(function: Callable[..., Any], sources: SourceReader) -> bool:
    """The source of ``function`` itself declares dynamic shared memory."""
    try:
        source = sources(function)
    except UnigpuError:
        return False
    return any(_is_dynamic_shared(node, source) for node in ast.walk(source.tree))


def _device_callees(function: Callable[..., Any]) -> Iterator[Any]:
    """The device functions that ``function`` refers to."""
    names = code_names(function) | set(function.__code__.co_freevars)
    callees = (referenced(function, name) for name in names)
    return (callee for callee in callees if getattr(callee, "__unigpu_device__", False))


def _is_dynamic_shared(node: ast.AST, source: FunctionSource) -> bool:
    """``node`` is ``shared.array(0, ...)`` (or ``gpu.shared.array(shape=0, ...)``)."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "array" and _value(node.func.value, source) is lang.shared):
        return False
    shape = node.args[0] if node.args else next(
        (keyword.value for keyword in node.keywords if keyword.arg == "shape"), None)
    return isinstance(shape, ast.Constant) and shape.value == 0


def _value(node: ast.AST, source: FunctionSource) -> Any:
    """Value of a global name or of an attribute of one (``gpu.shared``), else ``None``."""
    if isinstance(node, ast.Name):
        value = source.lookup(node.id)
        return None if source.is_missing(value) else value
    if isinstance(node, ast.Attribute):
        base = _value(node.value, source)
        return None if base is None else getattr(base, node.attr, None)
    return None
