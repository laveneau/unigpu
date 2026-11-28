"""Types of the arguments of a launch (unit: the types are mocked)."""

import importlib

import numpy as np
import pytest

from unigpu.compiler.typeof import is_array_like, typeof
from unigpu.errors import UnigpuError

from .value_doubles import (BOOL, BY_NAME, FLOAT32, FLOAT64, INT16, INT64, UINT8, UINT16,
                            patched_types)

#: The module (the package of the compiler exports its function under the same name).
module = importlib.import_module("unigpu.compiler.typeof")


@pytest.fixture(autouse=True)
def types(monkeypatch):
    """The types are mocks; the type of a NumPy dtype is that of its name, booleans are stored
    as ``uint8``."""
    types = patched_types(monkeypatch, module)
    types.scalar_from_dtype.side_effect = lambda dtype: BY_NAME[np.dtype(dtype).name]
    types.storage_type.side_effect = lambda ty: UINT8 if ty is BOOL else ty
    return types


@pytest.mark.parametrize("value, expected", [
    (True, BOOL), (np.bool_(False), BOOL), (3, INT64), (2.5, FLOAT64),
    (np.float32(1), FLOAT32), (np.uint16(1), UINT16),
])
def test_scalars_follow_numba(value, expected):
    assert typeof(value, FLOAT64) is expected


def test_a_python_float_has_the_default_float_type():
    assert typeof(1.0, FLOAT32) is FLOAT32


@pytest.mark.parametrize("array, dtype, ndim", [(np.zeros((2, 3), np.int16), INT16, 2),
                                                (np.zeros(3, bool), UINT8, 1)])
def test_an_array_has_its_storage_type_and_its_dimensions(types, array, dtype, ndim):
    aty = typeof(array, FLOAT64)
    assert (aty.dtype, aty.ndim) == (dtype, ndim)
    types.ContiguousArrayType.assert_called_with(dtype, ndim)


def test_the_arrays_are_recognized_by_their_attributes():
    assert is_array_like(np.zeros(1)) and not is_array_like(np.float32(1))
    assert not is_array_like([1, 2])


@pytest.mark.parametrize("value, message", [(np.array(1.0), "0-dimensional"),
                                            ("text", "unsupported argument type: str")])
def test_other_values_are_rejected(value, message):
    with pytest.raises(UnigpuError, match=message):
        typeof(value, FLOAT64)
