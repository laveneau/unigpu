"""C names and literals of the scalar types (unit: the types are mocked)."""

import math

import pytest

from unigpu.compiler.dialects import scalars
from unigpu.compiler.dialects.scalars import c_literal, c_name

from ..value_doubles import (BOOL, FLOAT16, FLOAT32, FLOAT64, INT8, INT32, INT64, UINT8, UINT16,
                             UINT32, UINT64, patched_types)


@pytest.fixture(autouse=True)
def types(monkeypatch):
    return patched_types(monkeypatch, scalars)


@pytest.mark.parametrize("ty, name", [(BOOL, "bool"), (UINT16, "ushort"), (INT64, "long"),
                                      (FLOAT16, "half"), (FLOAT64, "double")])
def test_each_scalar_type_has_its_c_name(ty, name):
    assert c_name(ty) == name


@pytest.mark.parametrize("value, ty, expected", [
    (True, BOOL, "true"), (0, BOOL, "false"),
    (1.5, FLOAT32, "1.5f"), (2.0, FLOAT64, "2.0"), (-0.5, FLOAT32, "(-0.5f)"),
    (1e-10, FLOAT64, "1e-10"), (math.inf, FLOAT32, "INFINITY"),
    (-math.inf, FLOAT32, "(-INFINITY)"), (math.nan, FLOAT64, "NAN"),
    (1.0, FLOAT16, "((half)1.0f)"), (2, FLOAT64, "2.0"),
    (3, INT32, "3"), (-3, INT32, "(-3)"), (3, INT64, "3L"), (3, UINT32, "3u"),
    (3, UINT64, "3ul"), (3, INT8, "((char)3)"), (3, UINT8, "((uchar)3u)"), (True, INT32, "1"),
])
def test_literals(value, ty, expected):
    assert c_literal(value, ty) == expected
