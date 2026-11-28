"""Contract of the bridges to Objective-C: what the Metal driver may expect of every library
(Liskov substitution), checked on each realization. The Metal framework, its GPUs and its
buffers are fakes that answer as each library presents them."""

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from unigpu.backends.metal.bridge import CtypesBridge, CtypesRuntime, ObjCBridge, PyObjCBridge

from unit.mocks import realizes


def ns_error(text):
    """``NSError`` whose description is ``text``."""
    return None if text is None else SimpleNamespace(localizedDescription=lambda: text)


class NSArray(list):
    """``NSArray`` as rubicon-objc presents it: a Python list that also answers messages."""

    def objectAtIndex_(self, index):
        return self[index]


class BridgeContract:
    """What every bridge guarantees; a realization makes the bridge, its GPUs and buffers."""

    realization: type

    def bridge(self, gpus, default=None):
        """Bridge of a system listing ``gpus``, whose default GPU is ``default``."""
        raise NotImplementedError

    def device(self, result, error):
        """GPU whose compilations give ``result`` and the error ``error`` (or none)."""
        raise NotImplementedError

    def buffer(self, storage):
        """``MTLBuffer`` over the bytes of ``storage``."""
        raise NotImplementedError

    def components(self, size):
        """``(width, height, depth)`` of an ``MTLSize`` given to the library."""
        raise NotImplementedError

    def test_it_is_a_bridge(self):
        assert realizes(self.realization, ObjCBridge)
        assert isinstance(self.bridge([]), self.realization) and self.bridge([]).name

    def test_it_gives_every_gpu(self):
        assert self.bridge(["gpu0", "gpu1"], "gpu0").devices() == ["gpu0", "gpu1"]

    @pytest.mark.parametrize("default, devices", [("gpu", ["gpu"]), (None, [])])
    def test_without_listed_gpu_it_gives_the_default_one(self, default, devices):
        assert self.bridge([], default).devices() == devices

    def test_it_creates_compile_options(self):
        assert self.bridge([]).compile_options() is not None

    @pytest.mark.parametrize("result, error", [("compiled", None), (None, "syntax")])
    def test_a_compilation_gives_its_result_or_the_text_of_its_error(self, result, error):
        bridge, device = self.bridge([]), self.device(result, error)
        assert bridge.new_library(device, "src", "options") == (result, error)
        assert bridge.new_pipeline(device, "function") == (result, error)

    def test_the_bytes_of_a_buffer_are_seen_without_copy(self):
        storage = (ctypes.c_uint8 * 4)(1, 2, 3, 4)
        view = self.bridge([]).host_view(self.buffer(storage))
        view[2] = 9
        assert view.dtype == np.uint8 and list(view) == [1, 2, 9, 4] and storage[2] == 9

    def test_it_makes_sizes(self):
        assert self.components(self.bridge([]).size(1, 2, 3)) == (1, 2, 3)


class TestPyObjCBridge(BridgeContract):
    realization = PyObjCBridge

    def bridge(self, gpus, default=None):
        return PyObjCBridge(SimpleNamespace(
            MTLCopyAllDevices=lambda: tuple(gpus), MTLCreateSystemDefaultDevice=lambda: default,
            MTLCompileOptions=SimpleNamespace(new=lambda: "options"),
            MTLSizeMake=lambda *size: SimpleNamespace(width=size[0], height=size[1],
                                                      depth=size[2])))

    def device(self, result, error):
        return SimpleNamespace(
            newLibraryWithSource_options_error_=lambda *args: (result, ns_error(error)),
            newComputePipelineStateWithFunction_error_=lambda *args: (result, ns_error(error)))

    def buffer(self, storage):
        contents = SimpleNamespace(as_buffer=lambda length: memoryview(storage)[:length])
        return SimpleNamespace(length=lambda: len(storage), contents=lambda: contents)

    def components(self, size):
        return size.width, size.height, size.depth


class TestCtypesBridge(BridgeContract):
    realization = CtypesBridge

    @pytest.fixture(autouse=True)
    def runtime(self):
        """Objects of the fake Objective-C runtime, by pointer."""
        self.objects = {}

    def pointer(self, obj):
        """Pointer of ``obj`` in the fake Objective-C runtime (0 for ``None``)."""
        if obj is None:
            return 0
        self.objects[len(self.objects) + 1] = obj
        return len(self.objects)

    def instance(self, pointer):
        return self.objects[getattr(pointer, "value", pointer)]

    def bridge(self, gpus, default=None):
        listed, default_pointer = self.pointer(NSArray(gpus)), self.pointer(default)
        symbols = SimpleNamespace(MTLCopyAllDevices=lambda: listed,
                                  MTLCreateSystemDefaultDevice=lambda: default_pointer)
        classes = {"MTLCompileOptions": SimpleNamespace(new="options")}
        return CtypesBridge(CtypesRuntime("library", classes.__getitem__, self.instance),
                            symbols)

    def device(self, result, error):
        def method(*args):
            args[-1]._obj.value = self.pointer(ns_error(error)) or None
            return result
        return SimpleNamespace(newLibraryWithSource_options_error_=method,
                               newComputePipelineStateWithFunction_error_=method)

    def buffer(self, storage):
        return SimpleNamespace(length=len(storage),
                               contents=ctypes.c_void_p(ctypes.addressof(storage)))

    def components(self, size):
        return tuple(size)
