"""numba objects replacing those of unigpu, by module (unit: the inspection of the code of the
kernels is mocked; the primitives of unigpu are only compared by their identity)."""

from types import SimpleNamespace

import pytest

import unigpu as gpu
from unigpu.backends.numba_backend import equivalents as module
from unigpu.backends.numba_backend.equivalents import (ModuleEquivalents, NumbaEquivalents,
                                                       ObjectEquivalents)

from ..mocks import patched, realizes


def kernel(out):
    """Kernel whose code is inspected."""


@pytest.fixture
def reads(monkeypatch):
    """The kernel reads the variables of a dictionary, set by the test."""
    variables = {}
    patched(monkeypatch, module, "loaded_names", side_effect=lambda function: set(variables))
    patched(monkeypatch, module, "referenced",
            side_effect=lambda function, name: variables[name])
    return variables


@pytest.mark.parametrize("realization", [ObjectEquivalents, ModuleEquivalents])
def test_the_realizations_of_the_equivalents(realization):
    assert realizes(realization, NumbaEquivalents)


class TestObjectEquivalents:
    def test_an_object_is_found_by_its_identity(self):
        equivalents = ObjectEquivalents({id(gpu.grid): "numba-grid"})
        assert equivalents.of(gpu.grid) == "numba-grid"
        assert equivalents.of(gpu.threadIdx) is gpu.threadIdx

    def test_the_namespaces_on_their_own_are_kept(self):
        assert ObjectEquivalents({}).namespaces_on_their_own(kernel) == {}


class TestModuleEquivalents:
    def test_the_primitives_are_the_attributes_of_the_module(self):
        equivalents = ModuleEquivalents(SimpleNamespace(grid="numba-grid"))
        assert equivalents.of(gpu.grid) == "numba-grid"
        assert equivalents.of(gpu.syncthreads) is gpu.syncthreads

    def test_the_namespaces_on_their_own_are_found(self, reads):
        reads.update(block_memory=gpu.shared, threadIdx=gpu.threadIdx, gpu=gpu, n=None)
        equivalents = ModuleEquivalents(SimpleNamespace())
        assert equivalents.namespaces_on_their_own(kernel) == {
            "block_memory": "shared", "threadIdx": "threadIdx"}

    def test_a_stub_typed_as_a_class_is_an_attribute_of_the_module(self, reads):
        class Barrier:
            pass

        reads.update(syncthreads=gpu.syncthreads)
        with_class = ModuleEquivalents(SimpleNamespace(syncthreads=Barrier))
        with_function = ModuleEquivalents(SimpleNamespace(syncthreads=lambda: None))
        assert with_class.namespaces_on_their_own(kernel) == {"syncthreads": "syncthreads"}
        assert with_function.namespaces_on_their_own(kernel) == {}
