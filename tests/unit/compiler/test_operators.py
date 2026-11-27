"""Operators: Python semantics and readability of the generated code."""

import pytest

from unigpu.compiler import types as T
from unigpu.errors import TranslationError

from .helpers import A, opencl


def k_arith(a, b, out):
    out[0] = a[0] + b[0] * 2 - 1
    out[1] = a[0] / b[0]
    out[2] = a[0] // b[0]
    out[3] = a[0] % b[0]
    out[4] = a[0] ** 3
    out[5] = a[0] // 8 + a[0] % 8
    out[6] = (a[0] & b[0]) | (a[0] ^ b[0]) | (a[0] << 1) | (a[0] >> 2)
    out[7] = -a[0] + (+b[0]) + ~a[0]


def test_integer_operators():
    src = opencl(k_arith, A(T.INT32), A(T.INT32), A(T.INT32))
    assert "out[0] = (a[0] + (b[0] * 2)) - 1;" in src
    assert "out[1] = (int)(((double)(a[0])) / ((double)(b[0])));" in src
    assert "_ug_floordiv_int(a[0], b[0])" in src and "_ug_mod_int(a[0], b[0])" in src
    assert "_ug_ipow_int(a[0], 3)" in src
    assert "out[5] = (a[0] >> 3) + (a[0] & 7);" in src
    assert "(a[0] << 1)" in src and "(~a[0])" in src
    assert src.count("int _ug_floordiv_int(int a, int b)") == 1


def test_unsigned_division_is_native():
    src = opencl(k_arith, A(T.UINT32), A(T.UINT32), A(T.UINT32))
    assert "out[2] = a[0] / b[0];" in src and "out[3] = a[0] % b[0];" in src


def k_float(x, out):
    out[0] = x[0] // 2.0
    out[1] = x[0] % 2.0
    out[2] = x[0] ** 2
    out[3] = x[0] ** 0.5
    out[4] = 1 / x[0]


def test_float_operators():
    src = opencl(k_float, A(), A())
    assert "floor(x[0] / 2.0f)" in src and "_ug_mod_float(x[0], 2.0f)" in src
    assert "fmod(a, b)" in src
    assert "pow(x[0], 2.0f)" in src and "pow(x[0], 0.5f)" in src
    assert "out[4] = 1.0f / x[0];" in src


def k_square(x, out):
    v = x[0]
    out[0] = v ** 2


def test_square_of_a_variable_is_a_multiplication():
    assert "out[0] = v * v;" in opencl(k_square, A(), A())


def k_bitwise_float(x):
    x[0] = x[0] & 1


def test_bitwise_on_floats_is_rejected():
    with pytest.raises(TranslationError, match="integers"):
        opencl(k_bitwise_float, A())


def k_invert_float(x):
    x[0] = ~x[0]


def test_invert_on_floats_is_rejected():
    with pytest.raises(TranslationError, match="integers"):
        opencl(k_invert_float, A())


def k_compare(a, out):
    out[0] = 0 < a[0] <= 10
    out[1] = a[0] == 1 or not a[1] != 2
    out[2] = a[0] if a[1] > 0 else -1
    out[3] = (a[0] > 0) & (a[1] > 0)


def test_comparisons_and_logic():
    src = opencl(k_compare, A(T.INT32), A(T.INT32))
    assert "out[0] = (int)((0 < a[0]) && (a[0] <= 10));" in src
    assert "out[1] = (int)((a[0] == 1) || (!(a[1] != 2)));" in src
    assert "out[2] = (a[1] > 0) ? a[0] : (-1);" in src
    assert "out[3] = (int)((a[0] > 0) & (a[1] > 0));" in src


def k_folding(out):
    t = 4
    out[0] = 3 * 4 + 1
    out[1] = 7 // 2 + (-3) % 5
    out[t] = -(2 ** 3)


def test_constant_folding():
    src = opencl(k_folding, A(T.INT32))
    assert "out[0] = 13;" in src and "out[1] = 5;" in src


def k_div_zero(out):
    out[0] = 1 // 0


def test_folding_skips_division_by_zero():
    assert "_ug_floordiv_int(1, 0)" in opencl(k_div_zero, A(T.INT32))


def k_bools(flags, out):
    a = flags[0] > 0
    out[0] = a + a
    out[1] = -a


def test_booleans_behave_like_integers():
    src = opencl(k_bools, A(T.INT32), A(T.INT32))
    assert "out[0] = ((int)(a)) + ((int)(a));" in src
    assert "out[1] = -((int)(a));" in src
