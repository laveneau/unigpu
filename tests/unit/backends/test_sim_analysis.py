"""Detection of the barriers of a kernel (unit: the analysis of the code is mocked)."""

import pytest

from unigpu.backends.sim import analysis

from ..mocks import patched


@pytest.mark.parametrize("names, expected", [
    ({"syncthreads_or", "x"}, True), ({"syncwarp"}, True), ({"x", "laneid"}, False)])
def test_a_kernel_uses_a_barrier_if_it_names_one(monkeypatch, names, expected):
    names_with_callees = patched(monkeypatch, analysis, "names_with_callees", return_value=names)
    assert analysis.uses_barrier(len) is expected
    names_with_callees.assert_called_once_with(len)
