"""The type system alone: the scalar types, the array types and the promotion rules (unit: the
types given to the rules and the constants they read are mocked)."""

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.errors import TranslationError

from ..mocks import realizes
from .value_doubles import (BOOL, BY_NAME, FLOAT32, FLOAT64, INT8, INT16, INT32, INT64,
                            UINT8, UINT32, UINT64)


@pytest.fixture
def constants(monkeypatch):
    """The types that the rules read in their module are the doubles."""
    monkeypatch.setattr(T, "_BY_NAME", BY_NAME)
    monkeypatch.setattr(T, "INT32", INT32)
    monkeypatch.setattr(T, "UINT8", UINT8)


@pytest.mark.parametrize("a, b, expected", [
    (INT32, INT32, INT32),
    (FLOAT32, INT32, FLOAT32),
    (INT64, FLOAT32, FLOAT32),
    (FLOAT32, FLOAT64, FLOAT64),
    (INT8, INT32, INT32),
    (UINT8, UINT32, UINT32),
    (UINT32, INT32, INT64),
    (UINT8, INT32, INT32),
    (UINT64, INT64, INT64),
    (BOOL, BOOL, BOOL),
    (BOOL, INT8, INT32),
    (BOOL, INT32, INT32),
    (BOOL, FLOAT32, FLOAT32),
])
def test_promote(a, b, expected, constants):
    assert T.promote(a, b) is expected
    assert T.promote(b, a) is expected


@pytest.mark.parametrize("a, aw, b, bw, expected", [
    (FLOAT32, False, FLOAT64, True, (FLOAT32, False)),   # 2.0 * x stays float32
    (INT32, False, FLOAT64, True, (FLOAT64, False)),     # float literal + integer
    (INT64, True, INT32, False, (INT32, False)),         # weak integer literal
    (BOOL, False, INT32, True, (INT32, False)),
    (INT32, True, INT32, True, (INT32, True)),
    (INT32, True, FLOAT32, True, (FLOAT32, True)),
    (BOOL, True, BOOL, False, (BOOL, False)),
])
def test_unify_with_weak_literals(a, aw, b, bw, expected, constants):
    assert T.unify((a, aw), (b, bw), FLOAT64) == expected


def test_unify_all(constants):
    assert T.unify_all([(INT32, True), (FLOAT32, False), (INT64, False)],
                       FLOAT64) == (FLOAT32, False)


def test_scalar_properties():
    signed = T.NumpyScalarType("int32", T.ScalarKind.SIGNED, 32)
    assert signed.is_int and signed.is_signed and not signed.is_float and not signed.is_bool
    assert T.NumpyScalarType("uint16", T.ScalarKind.UNSIGNED, 16).is_unsigned
    assert T.NumpyScalarType("bool", T.ScalarKind.BOOL, 8).is_bool
    half = T.NumpyScalarType("float16", T.ScalarKind.FLOAT, 16)
    assert half.is_float and half.np_dtype == np.float16 and str(half) == "float16"


def test_the_module_names_every_scalar_type():
    assert [ty.name for ty in T.SCALAR_TYPES] == list(BY_NAME)
    assert all(isinstance(ty, T.NumpyScalarType) for ty in T.SCALAR_TYPES)


def test_scalar_from_dtype(constants):
    assert T.scalar_from_dtype(np.float32) is FLOAT32
    assert T.scalar_from_dtype("uint8") is UINT8
    assert T.scalar_from_dtype(np.bool_) is BOOL
    with pytest.raises(TranslationError, match="not supported"):
        T.scalar_from_dtype(np.complex64)


def test_integer_type_and_storage(constants):
    assert T.integer_type(True, 16) is INT16 and T.integer_type(False, 64) is UINT64
    assert T.storage_type(BOOL) is UINT8 and T.storage_type(FLOAT32) is FLOAT32


def test_array_type():
    aty = T.ContiguousArrayType(FLOAT32, 2)
    assert aty.space is T.MemorySpace.GLOBAL and not aty.read_only
    constant = aty.in_space(T.MemorySpace.CONSTANT)
    assert constant.read_only and constant.dtype is FLOAT32
    assert str(aty) == "float32[:, :] (global)"
    same = T.ContiguousArrayType(FLOAT32, 2)
    assert aty == same and hash(aty) == hash(same)


def test_each_type_realizes_its_interface():
    assert realizes(T.NumpyScalarType, T.ScalarType)
    assert realizes(T.ContiguousArrayType, T.ArrayType)
