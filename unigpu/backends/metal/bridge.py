"""Bridges to Objective-C: PyObjC (macOS) and rubicon-objc (macOS, iPadOS, iOS).

The Metal driver only uses the "flat" call syntax shared by both libraries
(``device.newBufferWithLength_options_(n, mode)``), and the function
:func:`objc_send` for messages without arguments. The few operations that
really differ (list of GPUs, error parameters, access to a buffer's memory)
are grouped in :class:`ObjCBridge`, one class per library (Adapter pattern).
"""

from __future__ import annotations

import ctypes
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

import numpy as np

from .imports import import_module

#: Value of ``MTLResourceStorageModeShared`` (memory shared by CPU and GPU).
STORAGE_MODE_SHARED = 0


def objc_send(obj: Any, selector: str) -> Any:
    """Send ``obj`` the message ``selector``, which has no arguments; return the result.

    PyObjC and objc_util present these messages as methods to call
    (``buffer.contents()``). rubicon-objc turns them into properties whose
    value is already there (``buffer.contents``) as soon as the class, often a
    private Apple class, declares them so: this cannot be known in advance.
    This function works in both cases; the message is sent once.
    """
    value = getattr(obj, selector)
    return value() if callable(value) else value


#: Reading an Objective-C property means sending the message of its getter.
objc_property = objc_send


def array_length(array: Any) -> int:
    """Number of elements of an ``NSArray``.

    ``len()`` first: rubicon-objc presents an ``NSArray`` as a Python list,
    whose ``count`` attribute is the method ``list.count(value)`` and not the
    Objective-C property. Otherwise (``objc_util``...), the ``count`` property.
    """
    try:
        return len(array)
    except TypeError:
        return int(objc_property(array, "count"))


def size_tuple(value: Any) -> Tuple[int, int, int]:
    """Components ``(width, height, depth)`` of an ``MTLSize``."""
    if hasattr(value, "width"):
        return int(value.width), int(value.height), int(value.depth)
    return tuple(int(getattr(value, field[0])) for field in value._fields_)[:3]


def describe_error(error: Any) -> Optional[str]:
    """Text of an ``NSError`` (``None`` if there is no error)."""
    return None if error is None else str(objc_property(error, "localizedDescription"))


class ObjCBridge(ABC):
    """Metal operations that depend on the Objective-C library in use."""

    #: Name of the library (shown by ``detect()``).
    name = "?"

    @abstractmethod
    def devices(self) -> List[Any]:
        """Available Metal GPUs."""

    @abstractmethod
    def compile_options(self) -> Any:
        """New ``MTLCompileOptions`` object."""

    @abstractmethod
    def new_library(self, device: Any, source: str, options: Any) -> Tuple[Any, Optional[str]]:
        """Compile Metal Shading Language: ``(library or None, error)``."""

    @abstractmethod
    def new_pipeline(self, device: Any, function: Any) -> Tuple[Any, Optional[str]]:
        """Create a compute pipeline: ``(pipeline or None, error)``."""

    @abstractmethod
    def host_view(self, buffer: Any) -> np.ndarray:
        """Bytes of an ``MTLBuffer`` seen from the host (writable view, no copy)."""

    def size(self, width: int, height: int, depth: int) -> Any:
        """``MTLSize`` value (a tuple is enough for both libraries)."""
        return (width, height, depth)


class PyObjCBridge(ObjCBridge):
    """PyObjC bridge (``pip install pyobjc-framework-Metal``, macOS).

    :param metal: PyObjC's ``Metal`` module (or a test double).
    """

    name = "PyObjC"

    def __init__(self, metal: Any):
        self.metal = metal

    def devices(self) -> List[Any]:
        copy_all = getattr(self.metal, "MTLCopyAllDevices", None)
        devices = list(copy_all()) if copy_all else []
        if not devices:
            default = self.metal.MTLCreateSystemDefaultDevice()
            devices = [default] if default is not None else []
        return devices

    def compile_options(self) -> Any:
        return self.metal.MTLCompileOptions.new()

    def new_library(self, device, source, options):
        library, error = device.newLibraryWithSource_options_error_(source, options, None)
        return library, describe_error(error)

    def new_pipeline(self, device, function):
        pipeline, error = device.newComputePipelineStateWithFunction_error_(function, None)
        return pipeline, describe_error(error)

    def host_view(self, buffer) -> np.ndarray:
        length = objc_property(buffer, "length")
        return np.frombuffer(buffer.contents().as_buffer(length), dtype=np.uint8)

    def size(self, width, height, depth):
        return self.metal.MTLSizeMake(width, height, depth)


class CtypesBridge(ObjCBridge):
    """Generic bridge for the Objective-C libraries built on ctypes.

    Serves rubicon-objc (macOS, iPadOS, iOS: Pyto, a-Shell, Carnets...) and
    ``objc_util`` (Pythonista, iPadOS). Both accept PyObjC's flat syntax; only
    the way to find Metal's C functions and the type of pointers differ.

    :param name: displayed name of the library.
    :param objc_class: Objective-C class constructor (``ObjCClass``).
    :param objc_instance: wrapper of an object pointer (``ObjCInstance``).
    :param symbols: object giving access to the C functions of the Metal framework.
    :param pointer_type: ctypes type of an object pointer (``objc_id``...).
    """

    def __init__(self, name: str, *, objc_class: Any, objc_instance: Any, symbols: Any,
                 pointer_type: Any = ctypes.c_void_p):
        self.name = name
        self._class = objc_class
        self._wrap = objc_instance
        self._pointer = pointer_type
        self._functions = {}
        for symbol in ("MTLCreateSystemDefaultDevice", "MTLCopyAllDevices"):
            function = getattr(symbols, symbol, None)
            if function is not None:
                function.restype, function.argtypes = pointer_type, []
                self._functions[symbol] = function

    def _instance(self, pointer: Any) -> Any:
        return self._wrap(pointer) if pointer else None

    def devices(self) -> List[Any]:
        copy_all = self._functions.get("MTLCopyAllDevices")
        array = self._instance(copy_all()) if copy_all else None
        devices = ([array.objectAtIndex_(i) for i in range(array_length(array))]
                   if array is not None else [])
        if not devices:
            default = self._instance(self._functions["MTLCreateSystemDefaultDevice"]())
            devices = [default] if default is not None else []
        return devices

    def compile_options(self) -> Any:
        return objc_send(self._class("MTLCompileOptions"), "new")

    def _call_with_error(self, method: Any, *args: Any) -> Tuple[Any, Optional[str]]:
        error = self._pointer()
        result = method(*args, ctypes.byref(error))
        return result, describe_error(self._instance(error) if error.value else None)

    def new_library(self, device, source, options):
        return self._call_with_error(device.newLibraryWithSource_options_error_, source,
                                     options)

    def new_pipeline(self, device, function):
        return self._call_with_error(device.newComputePipelineStateWithFunction_error_,
                                     function)

    def host_view(self, buffer) -> np.ndarray:
        length = objc_property(buffer, "length")
        address = objc_send(buffer, "contents")  # a property for rubicon on iPad
        memory = (ctypes.c_uint8 * length).from_address(getattr(address, "value", address))
        return np.ctypeslib.as_array(memory)


def rubicon_bridge() -> CtypesBridge:
    """rubicon-objc bridge (``pip install rubicon-objc``, pure Python).

    rubicon-objc is found even when Python does not see its installation
    folder yet (see :mod:`.imports`).

    :raises ImportError: if rubicon-objc is not installed, or if Python has no ``ctypes``.
    """
    objc = import_module("rubicon.objc")
    runtime = import_module("rubicon.objc.runtime")
    return CtypesBridge("rubicon-objc", objc_class=objc.ObjCClass,
                        objc_instance=objc.ObjCInstance,
                        symbols=runtime.load_library("Metal"), pointer_type=runtime.objc_id)


def pythonista_bridge() -> CtypesBridge:
    """``objc_util`` bridge, shipped with Pythonista (iPadOS, iOS).

    :raises ImportError: outside Pythonista.
    """
    import objc_util
    objc_util.load_framework("Metal")
    return CtypesBridge("objc_util (Pythonista)", objc_class=objc_util.ObjCClass,
                        objc_instance=objc_util.ObjCInstance, symbols=objc_util.c)
