"""ctypes-style skin (rubicon-objc, objc_util) of the fake Metal GPU of ``fakes.metal``.

The fake GPU of ``fakes.metal`` follows PyObjC's conventions. This skin
exposes the same objects with the conventions of the bridges built on ctypes:

* properties are read without a call (``device.name``); with ``properties=True``,
  **every** message without arguments is a property (rubicon-objc does so for
  those that the private class declares as properties: ``buffer.contents``);
* an ``NSArray`` looks like a Python list (``len``, ``[i]``), whose ``count``
  is the method ``list.count(value)``, as with rubicon-objc;
* C objects are designated by pointers (integers), converted by ``ObjCInstance``;
* ``contents()`` returns a raw pointer (``c_void_p``) to the buffer's memory;
* errors are written to a pointer passed with ``ctypes.byref``.
"""

from __future__ import annotations

import ctypes
import inspect
from typing import Any, Dict

PROPERTIES = frozenset({
    "name", "maxThreadsPerThreadgroup", "maxThreadgroupMemoryLength",
    "recommendedMaxWorkingSetSize", "maxBufferLength", "length", "error",
    "localizedDescription",
    "maxTotalThreadsPerThreadgroup", "staticThreadgroupMemoryLength",
})
_ERROR_METHODS = ("newLibraryWithSource_options_error_",
                  "newComputePipelineStateWithFunction_error_")


class MTLSize(ctypes.Structure):
    """Structure returned by a property (anonymous fields, as with rubicon)."""

    _fields_ = [("field_0", ctypes.c_uint64), ("field_1", ctypes.c_uint64),
                ("field_2", ctypes.c_uint64)]


class PointerRegistry:
    """Associate "pointers" (integers) with fake objects.

    :param properties: if true, messages without arguments are properties.
    """

    def __init__(self, *, properties: bool = False) -> None:
        self._objects: Dict[int, Any] = {}
        self.properties = properties

    def pointer_to(self, obj: Any) -> int:
        address = id(obj)
        self._objects[address] = obj
        return address

    def instance(self, pointer: Any) -> Any:
        address = getattr(pointer, "value", pointer)
        return skin_for(self._objects[address], self)


class Skin:
    """Present a fake PyObjC object with the conventions of the ctypes bridges."""

    def __init__(self, inner: Any, registry: PointerRegistry):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_registry", registry)

    def __bool__(self) -> bool:
        return True

    def __getattr__(self, name: str) -> Any:
        if name in PROPERTIES:
            return self._wrap(getattr(self._inner, name)())
        if name == "contents":
            return self._contents() if self._registry.properties else self._contents
        if name in _ERROR_METHODS:
            return lambda *args: self._with_error_pointer(name, *args)
        attribute = getattr(self._inner, name)
        if callable(attribute) and self._registry.properties and _no_arguments(attribute):
            return self._wrap(attribute())  # message sent as soon as the attribute is read
        if callable(attribute):
            return lambda *args: self._wrap(attribute(*[_unwrap(a) for a in args]))
        return self._wrap(attribute)

    def _wrap(self, value: Any) -> Any:
        if value is None or isinstance(value, (int, float, str, bytes)):
            return value
        if hasattr(value, "width") and hasattr(value, "depth"):
            return MTLSize(value.width, value.height, value.depth)
        return skin_for(value, self._registry)

    def _contents(self) -> ctypes.c_void_p:
        storage = self._inner._storage
        view = (ctypes.c_char * len(storage)).from_buffer(storage)
        return ctypes.c_void_p(ctypes.addressof(view))

    def _with_error_pointer(self, name: str, *args: Any) -> Any:
        *arguments, error_reference = args
        result, error = getattr(self._inner, name)(*[_unwrap(a) for a in arguments], None)
        if error is not None:
            error_reference._obj.value = self._registry.pointer_to(error)
        return self._wrap(result)


class ListSkin(Skin):
    """``NSArray`` as rubicon-objc sees it (``ObjCListInstance``): a Python list."""

    def __len__(self) -> int:
        return object.__getattribute__(self, "_inner").count()

    def __getitem__(self, index: int) -> Any:
        return self.objectAtIndex_(index)

    def count(self, value: Any) -> int:
        """Like ``list.count``: occurrences of ``value`` (and not the ``count`` property)."""
        return sum(1 for i in range(len(self)) if self[i] == value)


def skin_for(obj: Any, registry: PointerRegistry) -> Skin:
    """Skin suited to ``obj``: a list for an ``NSArray``, an object otherwise."""
    return (ListSkin if isinstance(obj, FakeNSArray) else Skin)(obj, registry)


def _no_arguments(function: Any) -> bool:
    """True for a method that takes no arguments (a possible getter)."""
    try:
        return not inspect.signature(function).parameters
    except (TypeError, ValueError):  # native function without a signature
        return False


def _unwrap(value: Any) -> Any:
    if isinstance(value, Skin):
        return object.__getattribute__(value, "_inner")
    if isinstance(value, tuple) and len(value) == 3:
        from fakes.metal import MTLSizeMake
        return MTLSizeMake(*value)
    return value


class FakeNSArray:
    """Fake ``NSArray`` (``count`` and ``objectAtIndex:``)."""

    def __init__(self, items, registry: PointerRegistry):
        self._items, self._registry = list(items), registry

    def count(self):
        return len(self._items)

    def objectAtIndex_(self, index):
        return self._items[index]


class FakeCFunction:
    """C function of a framework (ctypes' ``restype``/``argtypes`` attributes)."""

    def __init__(self, result):
        self._result = result
        self.restype = self.argtypes = None

    def __call__(self):
        return self._result()


def ctypes_api(devices, *, copy_all: bool = True, properties: bool = False):
    """Namespace imitating rubicon-objc / objc_util for ``CtypesBridge``.

    :param properties: messages without arguments presented as properties.
    """
    from types import SimpleNamespace

    from fakes.metal import FakeCompileOptions

    registry = PointerRegistry(properties=properties)
    symbols = SimpleNamespace(MTLCreateSystemDefaultDevice=FakeCFunction(
        lambda: registry.pointer_to(devices[0]) if devices else None))
    if copy_all:
        symbols.MTLCopyAllDevices = FakeCFunction(
            lambda: registry.pointer_to(FakeNSArray(devices, registry)))
    classes = {"MTLCompileOptions": FakeCompileOptions}
    return SimpleNamespace(registry=registry, symbols=symbols,
                           objc_class=lambda name: Skin(classes[name], registry),
                           objc_instance=registry.instance)
