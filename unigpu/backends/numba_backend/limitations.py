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
        """Refuse a kernel that uses, itself or through a device function, a missing feature.

        :param kernel: kernel to examine, before its compilation.
        :raises CompilationError: if it uses one; the message gives them all.
        """


@dataclass(frozen=True)
class PackageLimitations(Limitations):
    """Limitations listed for one numba package.

    :param library: name of the package, for the messages.
    :param features: name revealing the feature in a kernel → description.
    :param advice: what to do instead.
    :param dynamic_shared: description of dynamic shared memory, if the package does not provide
        it.
    """

    library: str = ""
    features: Mapping[str, str] = field(default_factory=dict)
    advice: str = ""
    dynamic_shared: str = ""

    def check(self, kernel: KernelSpec) -> None:
        """Look for the names of the features, then for dynamic shared memory, which has no name of
        its own."""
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

#: Limitations listed by numba-hip itself (README, "Numba HIP: Limitations"), and dynamic shared
#: memory, which is not in this list: numba-hip 0.2.1 raises ``NotImplementedError`` for it.
HIP_LIMITATIONS = PackageLimitations(
    library="numba-hip",
    features={"atomic": "atomic operations on arrays (gpu.atomic...)",
              "print": "print() in a kernel", "float16": "float16 (half precision)"},
    dynamic_shared="dynamic shared memory (shared.array(0, ...))",
    advice="On an AMD GPU, the OpenCL backend (ROCm's OpenCL) supports them: "
           "gpu.select_device(\"opencl\").")


def uses_dynamic_shared(function: Callable[..., Any], seen: Optional[Set[int]] = None,
                        sources: SourceReader = ParsedSource) -> bool:
    """Look for dynamic shared memory (``shared.array(0, dtype)``) in a function and in the device
    functions it calls.

    :param function: function to examine.
    :param seen: the functions already examined (by their ``id``).
    :param sources: reading of the source of a function.
    :return: true if one of them declares it; those without source code count as not.
    """
    seen = set() if seen is None else seen
    if id(function) in seen:
        return False
    seen.add(id(function))
    return _declares_dynamic_shared(function, sources) or any(
        uses_dynamic_shared(callee.py_func, seen, sources) for callee in _device_callees(function))


def _declares_dynamic_shared(function: Callable[..., Any], sources: SourceReader) -> bool:
    """Look for dynamic shared memory in the source of a function, without those it calls.

    :param function: function to examine.
    :param sources: reading of the source of a function.
    :return: true if it declares it, false without source code.
    """
    try:
        source = sources(function)
    except UnigpuError:
        return False
    return any(_is_dynamic_shared(node, source) for node in ast.walk(source.tree))


def _device_callees(function: Callable[..., Any]) -> Iterator[Any]:
    """Find the device functions that a function refers to.

    :param function: function to examine.
    :return: the device functions, as objects of unigpu.
    """
    names = code_names(function) | set(function.__code__.co_freevars)
    callees = (referenced(function, name) for name in names)
    return (callee for callee in callees if getattr(callee, "__unigpu_device__", False))


def _is_dynamic_shared(node: ast.AST, source: FunctionSource) -> bool:
    """Recognize ``shared.array(0, ...)`` (or ``gpu.shared.array(shape=0, ...)``).

    :param node: node of the source.
    :param source: source that contains the node.
    :return: true for such a call.
    """
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "array" and _value(node.func.value, source) is lang.shared):
        return False
    shape = node.args[0] if node.args else next(
        (keyword.value for keyword in node.keywords if keyword.arg == "shape"), None)
    return isinstance(shape, ast.Constant) and shape.value == 0


def _value(node: ast.AST, source: FunctionSource) -> Any:
    """Find the value of a global name or of an attribute of one (``gpu.shared``).

    :param node: node of the source.
    :param source: source that contains the node.
    :return: the value, ``None`` for anything else.
    """
    if isinstance(node, ast.Name):
        value = source.lookup(node.id)
        return None if source.is_missing(value) else value
    if isinstance(node, ast.Attribute):
        base = _value(node.value, source)
        return None if base is None else getattr(base, node.attr, None)
    return None
