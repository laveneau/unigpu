"""Built-in functions and type conversions (unit: the call site, its context and its
dialect are mocked)."""

import builtins

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.intrinsics import builtins as module
from unigpu.compiler.intrinsics.builtins import (Absolute, Conversion, Length, MinMax, Print,
                                                 RangeOutsideLoop)
from unigpu.compiler.intrinsics.registry import Intrinsic, IntrinsicRegistry
from unigpu.compiler.values import (CExpression, CompileTimeObject, PointerArray, ScalarTuple,
                                    VoidCall)
from unigpu.errors import TranslationError

from ...mocks import mock_of
from .site_doubles import context, site

N = CExpression("i", T.INT32, weak=True)
J = CExpression("j", T.INT64)
U = CExpression("u", T.UINT32)
B = CExpression("b", T.BOOL)
F = CExpression("f", T.FLOAT32)
H = CExpression("h", T.FLOAT16)


def text(value):
    return CompileTimeObject(value)


@pytest.mark.parametrize("values, code, ty, weak", [
    ((N, J), "min(int64(i), j)", T.INT64, False),
    ((N, N, F), "fmin(fmin(float32(i), float32(i)), f)", T.FLOAT32, False),
    ((B, B), "min(int32(b), int32(b))", T.INT32, False),
])
def test_min_is_computed_in_the_common_type(values, code, ty, weak):
    call = site("min(" + ", ".join("x" for _ in values) + ")", values)
    assert MinMax("min").lower(call) == CExpression(code, ty, weak)


@pytest.mark.parametrize("call_text", ["max(x)", "max(x, y, key=k)"])
def test_max_needs_two_arguments(call_text):
    with pytest.raises(TranslationError, match=r"max\(\) expects at least two scalar arguments"):
        MinMax("max").lower(site(call_text, (N, N)))


@pytest.mark.parametrize("value, expected", [
    (F, CExpression("fabs(f)", T.FLOAT32)), (U, U),
    (N, CExpression("(int32)abs(i)", T.INT32, True)),
    (B, CExpression("(int32)abs(b)", T.INT32)),
])
def test_abs_depends_on_the_type(value, expected):
    call = site("abs(x)", (value,))
    assert Absolute().lower(call) == expected
    call.expect_arity.assert_called_once_with(1)


def test_the_length_of_an_array_is_its_first_extent():
    array = PointerArray("a", T.ContiguousArrayType(T.FLOAT32, 2), (N, J))
    assert Length().lower(site("len(a)", (array,))) is N


def test_the_length_of_a_tuple_is_constant():
    assert Length().lower(site("len(t)", (ScalarTuple((N, J)),))) == \
        CExpression("2", T.INT64, const=2)


def test_len_expects_an_array():
    with pytest.raises(TranslationError, match=r"len\(\) expects an array"):
        Length().lower(site("len(x)", (N,)))


@pytest.mark.parametrize("value, expected", [
    (B, B), (N, CExpression("(i != 0)", T.BOOL)),
])
def test_a_conversion_to_bool_compares_to_zero(value, expected):
    assert Conversion(lambda ctx: T.BOOL).lower(site("bool(x)", (value,))) == expected


def test_a_conversion_of_a_constant_is_a_constant():
    constant = CExpression("2.7", T.FLOAT64, const=2.7)
    assert Conversion(lambda ctx: T.INT64).lower(site("int(x)", (constant,))) == \
        CExpression("2:int64", T.INT64, const=2)


def test_a_conversion_coerces_its_argument():
    call = site("float(x)", (N,))
    target = Conversion(lambda ctx: ctx.default_float)
    assert target.lower(call) == CExpression("float64(i)", T.FLOAT64)


def test_range_is_only_a_loop_bound():
    with pytest.raises(TranslationError, match=r"range\(\) can only be used in a \"for"):
        RangeOutsideLoop().lower(site("range(n)"))


def printed(call_text, values, keywords=None):
    """Code of the ``print`` call ``call_text``, the value of each argument being ``values``."""
    call = site(call_text)
    call.ctx.dialect.printf.side_effect = lambda fmt, args: f"printf({fmt}; {', '.join(args)})"
    options, arguments = keywords or {}, iter(values)
    call.expressions.value.side_effect = lambda node: options.get(node.id) or next(arguments)
    return Print().lower(call)


@pytest.mark.parametrize("value, fmt, argument", [
    (F, "%f", "f"), (H, "%f", "(float)(h)"), (N, "%d", "(int)(i)"), (B, "%d", "(int)(b)"),
    (U, "%u", "(uint)(u)"), (J, "%ld", "j"), (CExpression("w", T.UINT64), "%lu", "w"),
])
def test_print_formats_each_scalar_by_its_type(value, fmt, argument):
    assert printed("print(x)", [value]) == VoidCall(f'printf("{fmt}\\n"; {argument})')


def test_print_writes_the_strings_in_the_format():
    assert printed("print(x, x)", [text('a "%" \\'), N]) == \
        VoidCall('printf("a \\"%%\\" \\\\ %d\\n"; (int)(i))')


def test_print_accepts_a_separator_and_an_end():
    assert printed("print(x, x, sep=s, end=e)", [N, N], {"s": text(", "), "e": text("")}) == \
        VoidCall('printf("%d, %d"; (int)(i), (int)(i))')


@pytest.mark.parametrize("keywords", [{"s": text("-")}, {"e": N}])
def test_print_accepts_no_other_option(keywords):
    call_text = "print(x, flush=s)" if "s" in keywords else "print(x, end=e)"
    with pytest.raises(TranslationError, match=r"only the sep='\.\.\.' and end='\.\.\.' arguments"):
        printed(call_text, [N], keywords)


def test_print_only_accepts_scalars_and_strings():
    with pytest.raises(TranslationError, match=r"print\(\) only accepts scalars and strings"):
        printed("print(x)", [ScalarTuple((N,))])


def test_print_without_printf_is_explained_by_the_dialect():
    call = site("print(x)")
    call.ctx.dialect.supports_printf = False
    call.ctx.dialect.printf.side_effect = TranslationError("no printf")
    with pytest.raises(TranslationError, match="no printf"):
        Print().lower(call)
    call.ctx.dialect.printf.assert_called_once_with("", ())


def test_the_builtins_are_registered():
    registry = mock_of(IntrinsicRegistry)
    module.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert all(isinstance(i, Intrinsic) for i in registered.values())
    assert isinstance(registered[builtins.min], MinMax)
    assert isinstance(registered[np.float32], Conversion)


@pytest.mark.parametrize("function, ty", [(builtins.int, T.INT64), (builtins.bool, T.BOOL),
                                          (np.uint8, T.UINT8), (builtins.float, T.FLOAT64)])
def test_each_conversion_has_its_target_type(function, ty):
    registry = mock_of(IntrinsicRegistry)
    module.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert registered[function].lower(site("t(x)", (N,), context())).ty == ty
