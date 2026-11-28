import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.errors import TranslationError

from ..mocks import realizes


@pytest.mark.parametrize("a, b, expected", [
    (T.INT32, T.INT32, T.INT32),
    (T.FLOAT32, T.INT32, T.FLOAT32),
    (T.INT64, T.FLOAT32, T.FLOAT32),
    (T.FLOAT32, T.FLOAT64, T.FLOAT64),
    (T.INT8, T.INT32, T.INT32),
    (T.UINT8, T.UINT32, T.UINT32),
    (T.UINT32, T.INT32, T.INT64),
    (T.UINT8, T.INT32, T.INT32),
    (T.UINT64, T.INT64, T.INT64),
    (T.BOOL, T.BOOL, T.BOOL),
    (T.BOOL, T.INT8, T.INT32),
    (T.BOOL, T.INT32, T.INT32),
    (T.BOOL, T.FLOAT32, T.FLOAT32),
])
def test_promote(a, b, expected):
    assert T.promote(a, b) == expected
    assert T.promote(b, a) == expected


@pytest.mark.parametrize("a, aw, b, bw, expected", [
    (T.FLOAT32, False, T.FLOAT64, True, (T.FLOAT32, False)),   # 2.0 * x stays float32
    (T.INT32, False, T.FLOAT64, True, (T.FLOAT64, False)),     # float literal + integer
    (T.INT64, True, T.INT32, False, (T.INT32, False)),         # weak integer literal
    (T.BOOL, False, T.INT32, True, (T.INT32, False)),
    (T.INT32, True, T.INT32, True, (T.INT32, True)),
    (T.INT32, True, T.FLOAT32, True, (T.FLOAT32, True)),
    (T.BOOL, True, T.BOOL, False, (T.BOOL, False)),
])
def test_unify_with_weak_literals(a, aw, b, bw, expected):
    assert T.unify((a, aw), (b, bw), T.FLOAT64) == expected


def test_unify_all():
    assert T.unify_all([(T.INT32, True), (T.FLOAT32, False), (T.INT64, False)],
                       T.FLOAT64) == (T.FLOAT32, False)


def test_scalar_properties():
    assert T.INT32.is_int and T.INT32.is_signed and not T.INT32.is_float
    assert T.UINT16.is_unsigned and T.BOOL.is_bool and T.FLOAT16.is_float
    assert T.FLOAT32.np_dtype == np.float32 and str(T.INT64) == "int64"


def test_scalar_from_dtype():
    assert T.scalar_from_dtype(np.float32) is T.FLOAT32
    assert T.scalar_from_dtype("uint8") is T.UINT8
    assert T.scalar_from_dtype(np.bool_) is T.BOOL
    with pytest.raises(TranslationError, match="not supported"):
        T.scalar_from_dtype(np.complex64)


def test_integer_type_and_storage():
    assert T.integer_type(True, 16) is T.INT16 and T.integer_type(False, 64) is T.UINT64
    assert T.storage_type(T.BOOL) is T.UINT8 and T.storage_type(T.FLOAT32) is T.FLOAT32


def test_array_type():
    aty = T.ContiguousArrayType(T.FLOAT32, 2)
    assert aty.space is T.MemorySpace.GLOBAL and not aty.read_only
    constant = aty.in_space(T.MemorySpace.CONSTANT)
    assert constant.read_only and constant.dtype is T.FLOAT32
    assert str(aty) == "float32[:, :] (global)"
    same = T.ContiguousArrayType(T.FLOAT32, 2)
    assert aty == same and hash(aty) == hash(same)


def test_each_type_realizes_its_interface():
    assert realizes(T.NumpyScalarType, T.ScalarType)
    assert realizes(T.ContiguousArrayType, T.ArrayType)
