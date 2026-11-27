import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.typeof import is_array_like, typeof
from unigpu.errors import UnigpuError


@pytest.mark.parametrize("value, expected", [
    (True, T.BOOL), (np.bool_(False), T.BOOL), (3, T.INT64), (2.5, T.FLOAT64),
    (np.float32(1), T.FLOAT32), (np.uint16(1), T.UINT16),
])
def test_scalars_follow_numba(value, expected):
    assert typeof(value, T.FLOAT64) == expected


def test_python_float_without_double_precision():
    assert typeof(1.0, T.FLOAT32) == T.FLOAT32


def test_arrays():
    assert typeof(np.zeros((2, 3), np.int16), T.FLOAT64) == T.ContiguousArrayType(T.INT16, 2)
    assert typeof(np.zeros(3, bool), T.FLOAT64) == T.ContiguousArrayType(T.UINT8, 1)
    assert is_array_like(np.zeros(1)) and not is_array_like(np.float32(1))


def test_rejected_values():
    with pytest.raises(UnigpuError, match="0-dimensional"):
        typeof(np.array(1.0), T.FLOAT64)
    with pytest.raises(UnigpuError, match="unsupported"):
        typeof("text", T.FLOAT64)
