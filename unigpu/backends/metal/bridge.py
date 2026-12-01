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
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .imports import import_module

#: Value of ``MTLResourceStorageModeShared`` (memory shared by CPU and GPU).
STORAGE_MODE_SHARED = 0


def objc_send(obj: Any, selector: str) -> Any:
    """Send a message without any argument to an object.

    PyObjC and objc_util present these messages as methods to call (``buffer.contents()``).
    rubicon-objc turns them into properties whose value is already there (``buffer.contents``) as
    soon as the class, often a private Apple class, declares them so: this cannot be known in
    advance. This function works in both cases; the message is sent once.

    :param obj: Objective-C object.
    :param selector: name of the message.
    :return: result of the message.
    """
    value = getattr(obj, selector)
    return value() if callable(value) else value


#: Reading an Objective-C property means sending the message of its getter.
objc_property = objc_send


def array_length(array: Any) -> int:
    """Count the elements of an ``NSArray``.

    ``len()`` first: rubicon-objc presents an ``NSArray`` as a Python list, whose ``count``
    attribute is the method ``list.count(value)`` and not the Objective-C property. Otherwise
    (``objc_util``...), the ``count`` property.

    :param array: the ``NSArray``.
    :return: number of elements.
    """
    try:
        return len(array)
    except TypeError:
        return int(objc_property(array, "count"))


def size_tuple(value: Any) -> Tuple[int, int, int]:
    """Read an ``MTLSize``, as an object with named attributes or as a ctypes structure.

    :param value: the size, given by any bridge.
    :return: components ``(width, height, depth)``.
    """
    if hasattr(value, "width"):
        return int(value.width), int(value.height), int(value.depth)
    width, height, depth = (int(getattr(value, field[0])) for field in value._fields_[:3])
    return width, height, depth


def describe_error(error: Any) -> Optional[str]:
    """Read the text of an ``NSError``.

    :param error: the error, ``None`` if there is none.
    :return: its localized description, ``None`` if there is no error.
    """
    return None if error is None else str(objc_property(error, "localizedDescription"))


class ObjCBridge(ABC):
    """Metal operations that depend on the Objective-C library in use."""

    #: Name of the library (shown by ``detect()``).
    name = "?"

    @abstractmethod
    def devices(self) -> List[Any]:
        """List the available Metal GPUs.

        :return: an ``MTLDevice`` per GPU.
        """

    @abstractmethod
    def compile_options(self) -> Any:
        """Create compilation options.

        :return: new ``MTLCompileOptions`` object.
        """

    @abstractmethod
    def new_library(self, device: Any, source: str, options: Any) -> Tuple[Any, Optional[str]]:
        """Compile Metal Shading Language.

        :param device: the ``MTLDevice``.
        :param source: code to compile.
        :param options: the ``MTLCompileOptions``.
        :return: the ``MTLLibrary`` (``None`` if it fails), and the text of the error or the
            warning, if there is one.
        """

    @abstractmethod
    def new_pipeline(self, device: Any, function: Any) -> Tuple[Any, Optional[str]]:
        """Create a compute pipeline.

        :param device: the ``MTLDevice``.
        :param function: the ``MTLFunction`` of the kernel.
        :return: the pipeline (``None`` if it fails), and the text of the error, if there is one.
        """

    @abstractmethod
    def host_view(self, buffer: Any) -> np.ndarray:
        """See the bytes of a buffer from the host.

        :param buffer: ``MTLBuffer`` in shared storage.
        :return: writable view (no copy).
        """

    def size(self, width: int, height: int, depth: int) -> Any:
        """Make an ``MTLSize`` value (a tuple is enough for the libraries built on ctypes).

        :param width: size along x.
        :param height: size along y.
        :param depth: size along z.
        :return: value to give to the messages.
        """
        return (width, height, depth)


class PyObjCBridge(ObjCBridge):
    """PyObjC bridge (``pip install pyobjc-framework-Metal``, macOS).

    :param metal: PyObjC's ``Metal`` module (or a test double).
    """

    name = "PyObjC"

    def __init__(self, metal: Any):
        """Keep the module, which gives the C functions and the classes."""
        self.metal = metal

    def devices(self) -> List[Any]:
        """Ask for all the GPUs, or only for the default one if the list is missing or empty."""
        copy_all = getattr(self.metal, "MTLCopyAllDevices", None)
        devices = list(copy_all()) if copy_all else []
        if not devices:
            default = self.metal.MTLCreateSystemDefaultDevice()
            devices = [default] if default is not None else []
        return devices

    def compile_options(self) -> Any:
        """Create the object from its class."""
        return self.metal.MTLCompileOptions.new()

    def new_library(self, device, source, options):
        """PyObjC returns the error after the library."""
        library, error = device.newLibraryWithSource_options_error_(source, options, None)
        return library, describe_error(error)

    def new_pipeline(self, device, function):
        """PyObjC returns the error after the pipeline."""
        pipeline, error = device.newComputePipelineStateWithFunction_error_(function, None)
        return pipeline, describe_error(error)

    def host_view(self, buffer) -> np.ndarray:
        """Use the Python buffer that PyObjC makes from the address."""
        length = objc_property(buffer, "length")
        return np.frombuffer(buffer.contents().as_buffer(length), dtype=np.uint8)

    def size(self, width, height, depth):
        """Make a real ``MTLSize``."""
        return self.metal.MTLSizeMake(width, height, depth)


class ObjCRuntime(ABC):
    """What an Objective-C library built on ctypes gives to reach the objects."""

    #: displayed name of the library
    name: str
    #: Objective-C class constructor (``ObjCClass``)
    objc_class: Any
    #: wrapper of an object pointer (``ObjCInstance``)
    objc_instance: Any
    #: ctypes type of an object pointer (``objc_id``...)
    pointer_type: Any


@dataclass(frozen=True)
class CtypesRuntime(ObjCRuntime):
    """The constructors and the pointer type of an Objective-C library built on ctypes."""

    name: str
    objc_class: Any
    objc_instance: Any
    pointer_type: Any = ctypes.c_void_p


#: C functions of the Metal framework that give the GPUs.
DEVICE_FUNCTIONS = ("MTLCreateSystemDefaultDevice", "MTLCopyAllDevices")


class CtypesBridge(ObjCBridge):
    """Generic bridge for the Objective-C libraries built on ctypes.

    Serves rubicon-objc (macOS, iPadOS, iOS: Pyto, a-Shell, Carnets...) and
    ``objc_util`` (Pythonista, iPadOS). Both accept PyObjC's flat syntax; only
    the way to find Metal's C functions and the type of pointers differ.

    :param runtime: the constructors and the pointer type of the library.
    :param symbols: object giving access to the C functions of the Metal framework.
    """

    def __init__(self, runtime: ObjCRuntime, symbols: Any):
        """Find the C functions of Metal, and give them their types."""
        self.name = runtime.name
        self._class = runtime.objc_class
        self._wrap = runtime.objc_instance
        self._pointer = runtime.pointer_type
        self._functions = _device_functions(symbols, runtime.pointer_type)

    def _instance(self, pointer: Any) -> Any:
        """Wrap the pointer of an object.

        :param pointer: pointer given by a C function or an error parameter.
        :return: the Objective-C object, ``None`` for a null pointer.
        """
        return self._wrap(pointer) if pointer else None

    def devices(self) -> List[Any]:
        """Ask for all the GPUs, or only for the default one if the list is missing or empty."""
        copy_all = self._functions.get("MTLCopyAllDevices")
        array = self._instance(copy_all()) if copy_all else None
        devices = ([array.objectAtIndex_(i) for i in range(array_length(array))]
                   if array is not None else [])
        if not devices:
            default = self._instance(self._functions["MTLCreateSystemDefaultDevice"]())
            devices = [default] if default is not None else []
        return devices

    def compile_options(self) -> Any:
        """Create the object from its class."""
        return objc_send(self._class("MTLCompileOptions"), "new")

    def _call_with_error(self, method: Any, *args: Any) -> Tuple[Any, Optional[str]]:
        """Call a method whose last parameter receives an error.

        :param method: method of an Objective-C object.
        :param args: its other arguments.
        :return: the result, and the text of the error, if there is one.
        """
        error = self._pointer()
        result = method(*args, ctypes.byref(error))
        return result, describe_error(self._instance(error) if error.value else None)

    def new_library(self, device, source, options):
        """Pass a pointer, where Metal writes the error."""
        return self._call_with_error(device.newLibraryWithSource_options_error_, source,
                                     options)

    def new_pipeline(self, device, function):
        """Pass a pointer, where Metal writes the error."""
        return self._call_with_error(device.newComputePipelineStateWithFunction_error_,
                                     function)

    def host_view(self, buffer) -> np.ndarray:
        """Make a ctypes array at the address of the buffer."""
        length = objc_property(buffer, "length")
        address = objc_send(buffer, "contents")  # a property for rubicon on iPad
        memory = (ctypes.c_uint8 * length).from_address(getattr(address, "value", address))
        return np.ctypeslib.as_array(memory)


def _device_functions(symbols: Any, pointer_type: Any) -> Dict[str, Any]:
    """Find the functions of :data:`DEVICE_FUNCTIONS`, and give them their types for ctypes.

    :param symbols: object giving access to the C functions.
    :param pointer_type: ctypes type of an object pointer.
    :return: the functions found, by name.
    """
    functions = {}
    for symbol in DEVICE_FUNCTIONS:
        function = getattr(symbols, symbol, None)
        if function is not None:
            function.restype, function.argtypes = pointer_type, []
            functions[symbol] = function
    return functions


def rubicon_bridge() -> CtypesBridge:
    """Create the rubicon-objc bridge (``pip install rubicon-objc``, pure Python).

    rubicon-objc is found even when Python does not see its installation folder yet (see
    :mod:`.imports`).

    :return: the bridge.
    :raises ImportError: if rubicon-objc is not installed, or if Python has no ``ctypes``.
    """
    objc = import_module("rubicon.objc")
    runtime = import_module("rubicon.objc.runtime")
    return CtypesBridge(CtypesRuntime("rubicon-objc", objc.ObjCClass, objc.ObjCInstance,
                                      runtime.objc_id), runtime.load_library("Metal"))


def pythonista_bridge() -> CtypesBridge:
    """Create the ``objc_util`` bridge, shipped with Pythonista (iPadOS, iOS).

    :return: the bridge.
    :raises ImportError: outside Pythonista.
    """
    import objc_util
    objc_util.load_framework("Metal")
    return CtypesBridge(CtypesRuntime("objc_util (Pythonista)", objc_util.ObjCClass,
                                      objc_util.ObjCInstance), objc_util.c)
