"""numba objects that replace the primitives of unigpu in a kernel."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict

from ... import lang
from ...core.code import loaded_names, referenced

#: Primitives that numba only knows as attributes of its module (``cuda.threadIdx``,
#: ``cuda.shared``...), by the identity of the unigpu object.
_MODULE_ATTRIBUTES = {
    id(getattr(lang, name)): name for name in lang.PRIMITIVE_NAMES
    if isinstance(getattr(lang, name), (lang.GeometryStub, lang.Namespace))}


class NumbaEquivalents(ABC):
    """numba objects replacing the primitives and the types of unigpu."""

    @abstractmethod
    def of(self, value: Any) -> Any:
        """numba equivalent of a primitive or a type of unigpu (``value`` itself otherwise)."""

    @abstractmethod
    def namespaces_on_their_own(self, py_func: Callable[..., Any]) -> Dict[str, str]:
        """Names read by ``py_func`` that designate ``threadIdx``, ``shared``,
        ``syncthreads``... imported on their own (``from unigpu import shared``), which
        numba only types as attributes of its module: ``{name: primitive}``."""


class ObjectEquivalents(NumbaEquivalents):
    """Equivalents found by the identity of the objects of unigpu.

    The namespaces on their own are kept: numba's simulator runs Python, where
    they work.

    :param objects: identity of an object of unigpu → its equivalent.
    """

    def __init__(self, objects: Dict[int, Any]):
        self._objects = objects

    def of(self, value: Any) -> Any:
        return self._objects.get(id(value), value)

    def namespaces_on_their_own(self, py_func: Callable[..., Any]) -> Dict[str, str]:
        return {}


class ModuleEquivalents(ObjectEquivalents):
    """Attributes of a numba module that compiles (``numba.cuda``, ``numba.hip``).

    :param module: the numba module, with every scalar type of unigpu.
    """

    def __init__(self, module: Any):
        super().__init__({id(getattr(lang, name)): getattr(module, name)
                          for name in lang.PRIMITIVE_NAMES if hasattr(module, name)})
        # numba types its stubs (classes: cuda.syncthreads, hip.shared...) as
        # attributes of its module; numba-hip, unlike numba-cuda, not on their own
        self._attributes_only = {
            id(getattr(lang, name)): name for name in lang.PRIMITIVE_NAMES
            if id(getattr(lang, name)) in _MODULE_ATTRIBUTES
            or isinstance(getattr(module, name, None), type)}

    def namespaces_on_their_own(self, py_func: Callable[..., Any]) -> Dict[str, str]:
        found = {}
        for name in loaded_names(py_func):
            value = referenced(py_func, name)
            primitive = self._attributes_only.get(id(value))
            if primitive is not None and value is getattr(lang, primitive):
                found[name] = primitive
        return found
