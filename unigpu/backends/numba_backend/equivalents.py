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
        """Replace a primitive or a type of unigpu.

        :param value: any object used by a kernel.
        :return: its numba equivalent, ``value`` itself if it has none.
        """

    @abstractmethod
    def namespaces_on_their_own(self, py_func: Callable[..., Any]) -> Dict[str, str]:
        """Find the names that numba only types as attributes of its module, such as ``threadIdx``,
        ``shared`` or ``syncthreads`` imported on their own (``from unigpu import shared``).

        :param py_func: function whose names are examined.
        :return: ``{name: primitive}``, for the names that ``py_func`` reads.
        """


class ObjectEquivalents(NumbaEquivalents):
    """Equivalents found by the identity of the objects of unigpu.

    The namespaces on their own are kept: numba's simulator runs Python, where
    they work.

    :param objects: identity of an object of unigpu → its equivalent.
    """

    def __init__(self, objects: Dict[int, Any]):
        """Keep the equivalents."""
        self._objects = objects

    def of(self, value: Any) -> Any:
        """Look for the identity of the object: it may have no hash, or be equal to another one."""
        return self._objects.get(id(value), value)

    def namespaces_on_their_own(self, py_func: Callable[..., Any]) -> Dict[str, str]:
        """Nothing to rewrite for this module."""
        return {}


class ModuleEquivalents(ObjectEquivalents):
    """Attributes of a numba module that compiles (``numba.cuda``, ``numba.hip``).

    :param module: the numba module, with every scalar type of unigpu.
    """

    def __init__(self, module: Any):
        """Associate each primitive with the attribute of the same name, and note those that only
        work as attributes."""
        super().__init__({id(getattr(lang, name)): getattr(module, name)
                          for name in lang.PRIMITIVE_NAMES if hasattr(module, name)})
        # numba types its stubs (classes: cuda.syncthreads, hip.shared...) as
        # attributes of its module; numba-hip, unlike numba-cuda, not on their own
        self._attributes_only = {
            id(getattr(lang, name)): name for name in lang.PRIMITIVE_NAMES
            if id(getattr(lang, name)) in _MODULE_ATTRIBUTES
            or isinstance(getattr(module, name, None), type)}

    def namespaces_on_their_own(self, py_func: Callable[..., Any]) -> Dict[str, str]:
        """Recognize the objects of unigpu themselves, even renamed (``shared as sh``)."""
        found = {}
        for name in loaded_names(py_func):
            value = referenced(py_func, name)
            primitive = self._attributes_only.get(id(value))
            if primitive is not None and value is getattr(lang, primitive):
                found[name] = primitive
        return found
