"""numba objects replacing those of unigpu, by module."""

from types import SimpleNamespace

import pytest

import unigpu as gpu
from unigpu import shared as block_memory
from unigpu import syncthreads, threadIdx
from unigpu.backends.numba_backend.equivalents import (ModuleEquivalents, NumbaEquivalents,
                                                       ObjectEquivalents)

from ..mocks import realizes


def kernel_with_imported_namespaces(out):
    cache = block_memory.array(4, gpu.float32)
    out[threadIdx.x] = cache[0]


def kernel_with_an_imported_barrier(out):
    syncthreads()


@pytest.mark.parametrize("realization", [ObjectEquivalents, ModuleEquivalents])
def test_the_realizations_of_the_equivalents(realization):
    assert realizes(realization, NumbaEquivalents)


class TestObjectEquivalents:
    def test_an_object_is_found_by_its_identity(self):
        equivalents = ObjectEquivalents({id(gpu.grid): "numba-grid"})
        assert equivalents.of(gpu.grid) == "numba-grid"
        assert equivalents.of(gpu.threadIdx) is gpu.threadIdx

    def test_the_namespaces_on_their_own_are_kept(self):
        equivalents = ObjectEquivalents({})
        assert equivalents.namespaces_on_their_own(kernel_with_imported_namespaces) == {}


class TestModuleEquivalents:
    def test_the_primitives_are_the_attributes_of_the_module(self):
        equivalents = ModuleEquivalents(SimpleNamespace(grid="numba-grid"))
        assert equivalents.of(gpu.grid) == "numba-grid"
        assert equivalents.of(gpu.syncthreads) is gpu.syncthreads

    def test_the_namespaces_on_their_own_are_found(self):
        equivalents = ModuleEquivalents(SimpleNamespace())
        assert equivalents.namespaces_on_their_own(kernel_with_imported_namespaces) == {
            "block_memory": "shared", "threadIdx": "threadIdx"}

    def test_a_stub_typed_as_a_class_is_an_attribute_of_the_module(self):
        class Barrier:
            pass

        with_class = ModuleEquivalents(SimpleNamespace(syncthreads=Barrier))
        with_function = ModuleEquivalents(SimpleNamespace(syncthreads=lambda: None))
        assert with_class.namespaces_on_their_own(kernel_with_an_imported_barrier) == {
            "syncthreads": "syncthreads"}
        assert with_function.namespaces_on_their_own(kernel_with_an_imported_barrier) == {}
