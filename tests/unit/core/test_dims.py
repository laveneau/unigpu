"""Dimensions of the grids and of the blocks (unit: the triples built by ``normalize_dim`` are
mocked)."""

import numpy as np
import pytest

from unigpu.core import dims
from unigpu.core.dims import Dim3, Extent3, normalize_dim
from unigpu.errors import LaunchError

from ..mocks import patched


def test_a_triple_of_extents_is_a_tuple_with_named_axes():
    extent = Extent3(4, 2)
    assert isinstance(extent, Dim3) and extent == (4, 2, 1) and hash(extent) == hash((4, 2, 1))
    assert (extent.x, extent.y, extent.z, extent.size) == (4, 2, 1, 8)


@pytest.mark.parametrize("value, extents", [(8, (8,)), (np.int64(8), (8,)), ((2, 3), (2, 3)),
                                            ([1, 2, 3], (1, 2, 3))])
def test_an_integer_or_up_to_three_of_them_are_extents(monkeypatch, value, extents):
    triple = patched(monkeypatch, dims, "Extent3")
    assert normalize_dim(value, "x") is triple.return_value
    triple.assert_called_once_with(*extents)


@pytest.mark.parametrize("value, message", [
    ("abc", "integer"), (None, "integer"), ((1.5, "x"), "integer"), ((), "1 to 3"),
    ((1, 2, 3, 4), "1 to 3"), (0, "positive"), ((4, -1), "positive"),
])
def test_other_values_are_not_extents(value, message):
    with pytest.raises(LaunchError, match=f"the grid .*{message}"):
        normalize_dim(value, "the grid")
