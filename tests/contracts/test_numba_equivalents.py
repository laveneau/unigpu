"""Contract of the numba equivalents: what the rebinding of a kernel may expect of every way to
find the numba objects replacing those of unigpu (Liskov substitution), checked on each
realization. The numba modules are fakes holding a few primitives."""

from types import SimpleNamespace

import pytest

from unigpu import lang
from unigpu.backends.numba_backend.equivalents import (ModuleEquivalents, NumbaEquivalents,
                                                       ObjectEquivalents)

from unit.mocks import realizes

threadIdx = lang.threadIdx
syncthreads = lang.syncthreads


def uses_primitives(out):
    """Kernel reading primitives imported on their own."""
    syncthreads()
    out[threadIdx.x] = 1


def uses_none(out):
    """Kernel reading no primitive."""
    out[0] = len(out)


class EquivalentsContract:
    """What all equivalents guarantee; a realization maps ``threadIdx`` and ``syncthreads``."""

    realization: type

    def equivalents(self):
        """Equivalents mapping ``threadIdx`` and ``syncthreads`` to their name in capitals."""
        raise NotImplementedError

    def test_they_are_numba_equivalents(self):
        assert realizes(self.realization, NumbaEquivalents)
        assert isinstance(self.equivalents(), self.realization)

    @pytest.mark.parametrize("primitive, equivalent", [(threadIdx, "THREADIDX"),
                                                       (syncthreads, "SYNCTHREADS")])
    def test_a_primitive_is_replaced_by_its_equivalent(self, primitive, equivalent):
        assert self.equivalents().of(primitive) == equivalent

    @pytest.mark.parametrize("value", [lang.blockIdx, len, 3, "threadIdx"])
    def test_anything_else_is_kept(self, value):
        assert self.equivalents().of(value) is value

    def test_the_namespaces_on_their_own_are_primitives_read_by_the_kernel(self):
        found = self.equivalents().namespaces_on_their_own(uses_primitives)
        assert all(primitive in lang.PRIMITIVE_NAMES and
                   uses_primitives.__globals__[name] is getattr(lang, primitive)
                   for name, primitive in found.items())

    def test_a_kernel_without_primitives_has_no_namespace_on_its_own(self):
        assert self.equivalents().namespaces_on_their_own(uses_none) == {}


class TestObjectEquivalents(EquivalentsContract):
    realization = ObjectEquivalents

    def equivalents(self):
        return ObjectEquivalents({id(threadIdx): "THREADIDX", id(syncthreads): "SYNCTHREADS"})


class TestModuleEquivalents(EquivalentsContract):
    realization = ModuleEquivalents

    def equivalents(self):
        return ModuleEquivalents(SimpleNamespace(threadIdx="THREADIDX",
                                                 syncthreads="SYNCTHREADS"))
