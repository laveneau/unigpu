"""The runtime of the kernel being run, that the primitives delegate to (unit: the runtimes
are mocked)."""

import pytest

from unigpu.errors import KernelContextError
from unigpu.lang import KernelRuntime, activated, current_runtime

from ..mocks import mock_of


def test_there_is_no_runtime_outside_a_kernel():
    with pytest.raises(KernelContextError, match="kernel"):
        current_runtime()


def test_activation_is_nested_and_restored():
    outer, inner = mock_of(KernelRuntime), mock_of(KernelRuntime)
    with activated(outer) as active:
        with activated(inner):
            assert current_runtime() is inner
        assert current_runtime() is outer and active is outer
    with pytest.raises(KernelContextError):
        current_runtime()
