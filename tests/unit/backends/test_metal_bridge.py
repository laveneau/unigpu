"""Bridges to Objective-C (unit: the runtime of the ctypes libraries is a mock of its
interface; the Metal module, the C functions and the Objective-C objects, which have no Python
interface, are plain mocks)."""

import ctypes
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from unigpu.backends.metal import bridge as module
from unigpu.backends.metal.bridge import (DEVICE_FUNCTIONS, CtypesBridge, CtypesRuntime,
                                          ObjCBridge, ObjCRuntime, PyObjCBridge, array_length,
                                          describe_error, objc_property, objc_send, size_tuple)

from ..mocks import mock_of, patched, realizes


def test_a_message_is_a_method_or_a_property():
    assert objc_property(SimpleNamespace(count=3), "count") == 3
    assert objc_send(SimpleNamespace(count=lambda: 4), "count") == 4


def test_the_length_of_an_array_is_its_len_or_its_count():
    # rubicon-objc: an NSArray is a Python list, "count" is list.count(value)
    assert array_length(["gpu0", "gpu1"]) == 2
    # objc_util: no len(), the count property is an Objective-C method
    assert array_length(SimpleNamespace(count=lambda: 3)) == 3


class Size(ctypes.Structure):
    """``MTLSize`` seen through ctypes."""

    _fields_ = [("width", ctypes.c_ulong), ("height", ctypes.c_ulong),
                ("depth", ctypes.c_ulong)]


class Fields:
    """Structure whose fields have other names (``objc_util``)."""

    _fields_ = [("w", None), ("h", None), ("d", None)]
    w, h, d = 4, 5, 6


def test_a_size_has_three_components():
    assert size_tuple(SimpleNamespace(width=1, height=2, depth=3)) == (1, 2, 3)
    assert size_tuple(Size(7, 8, 9)) == (7, 8, 9)
    assert size_tuple(Fields()) == (4, 5, 6)


def test_an_error_is_described_by_its_text():
    assert describe_error(None) is None
    assert describe_error(SimpleNamespace(localizedDescription=lambda: "bad")) == "bad"


def test_the_bridges_realize_their_interfaces():
    assert realizes(PyObjCBridge, ObjCBridge) and realizes(CtypesBridge, ObjCBridge)
    assert realizes(CtypesRuntime, ObjCRuntime)


@pytest.fixture
def metal():
    return Mock(name="Metal")


def test_pyobjc_gives_every_gpu(metal):
    metal.MTLCopyAllDevices.return_value = ("gpu0", "gpu1")
    assert PyObjCBridge(metal).devices() == ["gpu0", "gpu1"]


@pytest.mark.parametrize("default, devices", [("gpu", ["gpu"]), (None, [])])
def test_pyobjc_falls_back_to_the_default_gpu(default, devices):
    metal = Mock(spec=["MTLCreateSystemDefaultDevice"])
    metal.MTLCreateSystemDefaultDevice.return_value = default
    assert PyObjCBridge(metal).devices() == devices


def test_pyobjc_takes_the_default_gpu_when_the_list_is_empty(metal):
    metal.MTLCopyAllDevices.return_value = ()
    metal.MTLCreateSystemDefaultDevice.return_value = "gpu"
    assert PyObjCBridge(metal).devices() == ["gpu"]


def test_pyobjc_compiles_with_its_error_parameters(metal):
    device = Mock(name="MTLDevice")
    error = SimpleNamespace(localizedDescription=lambda: "syntax")
    device.newLibraryWithSource_options_error_.return_value = (None, error)
    device.newComputePipelineStateWithFunction_error_.return_value = ("pipeline", None)
    bridge = PyObjCBridge(metal)
    assert bridge.compile_options() is metal.MTLCompileOptions.new.return_value
    assert bridge.new_library(device, "src", "options") == (None, "syntax")
    device.newLibraryWithSource_options_error_.assert_called_once_with("src", "options", None)
    assert bridge.new_pipeline(device, "f") == ("pipeline", None)


def test_pyobjc_views_the_memory_of_a_buffer_and_makes_sizes(metal):
    storage = bytearray(4)
    buffer = Mock(name="MTLBuffer")
    buffer.length.return_value = 4
    buffer.contents.return_value.as_buffer.side_effect = lambda length: storage
    view = PyObjCBridge(metal).host_view(buffer)
    view[1] = 9
    assert storage[1] == 9 and view.dtype == np.uint8
    assert PyObjCBridge(metal).size(1, 2, 3) is metal.MTLSizeMake.return_value


def objects(table):
    """``ObjCInstance`` of a ctypes runtime: the object of each pointer of ``table``."""
    return lambda pointer: table[getattr(pointer, "value", pointer)]


def ctypes_bridge(table=None, **functions):
    """Bridge of a ctypes runtime whose Metal functions return ``functions``; its
    ``ObjCClass``, and the symbols of the framework."""
    symbols = Mock(spec=list(functions))
    for name, pointer in functions.items():
        getattr(symbols, name).return_value = pointer
    objc_class = Mock(name="ObjCClass")
    runtime = mock_of(ObjCRuntime, name="library", objc_class=objc_class,
                      objc_instance=objects(table or {}), pointer_type=ctypes.c_void_p)
    return CtypesBridge(runtime, symbols), objc_class, symbols


def test_the_functions_of_metal_are_typed_for_ctypes():
    _, _, symbols = ctypes_bridge(MTLCreateSystemDefaultDevice=0)
    assert symbols.MTLCreateSystemDefaultDevice.restype is ctypes.c_void_p
    assert symbols.MTLCreateSystemDefaultDevice.argtypes == []
    assert "MTLCopyAllDevices" in DEVICE_FUNCTIONS


def test_a_ctypes_bridge_gives_every_gpu():
    array = Mock(spec=["count", "objectAtIndex_"])
    array.count.return_value = 2
    array.objectAtIndex_.side_effect = lambda i: f"gpu{i}"
    bridge, _, _ = ctypes_bridge({5: array}, MTLCopyAllDevices=5, MTLCreateSystemDefaultDevice=0)
    assert bridge.devices() == ["gpu0", "gpu1"] and bridge.name == "library"


@pytest.mark.parametrize("copy_all, default, devices", [
    ({"MTLCopyAllDevices": 0}, 7, ["default"]), ({}, 7, ["default"]), ({}, 0, []),
])
def test_a_ctypes_bridge_falls_back_to_the_default_gpu(copy_all, default, devices):
    bridge, _, _ = ctypes_bridge({7: "default"}, MTLCreateSystemDefaultDevice=default,
                                 **copy_all)
    assert bridge.devices() == devices


def test_a_ctypes_bridge_creates_its_compile_options():
    bridge, objc_class, _ = ctypes_bridge(MTLCreateSystemDefaultDevice=0)
    assert bridge.compile_options() is objc_class.return_value.new.return_value
    objc_class.assert_called_once_with("MTLCompileOptions")


def method(error=None, result=None):
    """Objective-C method that returns ``result`` and sets its error parameter to ``error``."""
    def call(*args):
        if error is not None:
            args[-1]._obj.value = error
        return result
    return call


def test_a_ctypes_bridge_reads_the_error_parameter():
    error = SimpleNamespace(localizedDescription=lambda: "syntax")
    bridge, _, _ = ctypes_bridge({9: error}, MTLCreateSystemDefaultDevice=0)
    device = SimpleNamespace(newLibraryWithSource_options_error_=method(error=9),
                             newComputePipelineStateWithFunction_error_=method(result="state"))
    assert bridge.new_library(device, "src", "options") == (None, "syntax")
    assert bridge.new_pipeline(device, "f") == ("state", None)


@pytest.mark.parametrize("wrapped", [ctypes.c_void_p, int])
def test_a_ctypes_bridge_views_the_memory_of_a_buffer(wrapped):
    storage = (ctypes.c_uint8 * 4)()
    buffer = SimpleNamespace(length=4, contents=wrapped(ctypes.addressof(storage)))
    bridge, _, _ = ctypes_bridge(MTLCreateSystemDefaultDevice=0)
    bridge.host_view(buffer)[2] = 5
    assert storage[2] == 5 and bridge.size(1, 2, 3) == (1, 2, 3)


@pytest.fixture
def built(monkeypatch):
    """The runtime and the bridge built by the factories, mocked."""
    return (patched(monkeypatch, module, "CtypesRuntime"),
            patched(monkeypatch, module, "CtypesBridge"))


def test_rubicon_is_found_by_the_imports_of_unigpu(monkeypatch, built):
    runtime_class, bridge_class = built
    objc = SimpleNamespace(ObjCClass="class", ObjCInstance="instance")
    runtime = SimpleNamespace(objc_id="objc_id", load_library=Mock(return_value="symbols"))
    monkeypatch.setattr(module, "import_module",
                        {"rubicon.objc": objc, "rubicon.objc.runtime": runtime}.__getitem__)
    assert module.rubicon_bridge() is bridge_class.return_value
    runtime_class.assert_called_once_with("rubicon-objc", "class", "instance", "objc_id")
    bridge_class.assert_called_once_with(runtime_class.return_value, "symbols")
    runtime.load_library.assert_called_once_with("Metal")


def test_pythonista_loads_the_metal_framework(monkeypatch, built):
    runtime_class, bridge_class = built
    objc_util = types.ModuleType("objc_util")
    objc_util.load_framework = Mock()
    objc_util.ObjCClass, objc_util.ObjCInstance, objc_util.c = "class", "instance", "symbols"
    monkeypatch.setitem(sys.modules, "objc_util", objc_util)
    assert module.pythonista_bridge() is bridge_class.return_value
    name = runtime_class.call_args.args[0]
    assert "Pythonista" in name
    runtime_class.assert_called_once_with(name, "class", "instance")
    bridge_class.assert_called_once_with(runtime_class.return_value, "symbols")
    objc_util.load_framework.assert_called_once_with("Metal")
