"""Built-in functions and type conversions (unit: the call site, its context, its dialect, the
values, the types and the text functions are mocked)."""

import builtins

import numpy as np
import pytest

from unigpu.compiler.intrinsics import builtins as module
from unigpu.compiler.intrinsics.builtins import (Absolute, Conversion, Length, MinMax, Print,
                                                 RangeOutsideLoop)
from unigpu.compiler.intrinsics.registry import Intrinsic, IntrinsicRegistry
from unigpu.compiler.values import CExpression, VoidCall
from unigpu.errors import TranslationError

from ...mocks import mock_of, patched
from ..value_doubles import (BOOL, FLOAT16, FLOAT32, FLOAT64, INT32, INT64, UINT8, UINT32,
                             UINT64, array, array_type, built, expression, patched_types,
                             scalars, static)
from .site_doubles import context, site

N = expression("i", INT32, weak=True)
J = expression("j", INT64)
U = expression("u", UINT32)
B = expression("b", BOOL)
F = expression("f", FLOAT32)
H = expression("h", FLOAT16)


@pytest.fixture(autouse=True)
def collaborators(monkeypatch):
    """The values built, the types and the text functions are mocks."""
    built(monkeypatch, module, CExpression, VoidCall)
    patched(monkeypatch, module, "strip_parens",
            side_effect=lambda code: code[1:-1] if code.startswith("(") else code)
    return patched_types(monkeypatch, module)


def text(value):
    return static(value)


@pytest.mark.parametrize("values, common, code, ty", [
    ((N, J), INT64, "min(int64(i), j)", INT64),
    ((N, N, F), FLOAT32, "fmin(fmin(float32(i), float32(i)), f)", FLOAT32),
    ((B, B), BOOL, "min(int32(b), int32(b))", INT32),
])
def test_min_is_computed_in_the_common_type(collaborators, values, common, code, ty):
    collaborators.unify_all.return_value = (common, True)
    call = site("min(" + ", ".join("x" for _ in values) + ")", values)
    assert MinMax("min").lower(call) == expression(code, ty, True)
    typed, default = collaborators.unify_all.call_args.args
    assert list(typed) == [(v.ty, v.weak) for v in values] and default is FLOAT64


@pytest.mark.parametrize("call_text", ["max(x)", "max(x, y, key=k)"])
def test_max_needs_two_arguments(call_text):
    with pytest.raises(TranslationError, match=r"max\(\) expects at least two scalar arguments"):
        MinMax("max").lower(site(call_text, (N, N)))


@pytest.mark.parametrize("value, expected", [
    (F, expression("fabs(f)", FLOAT32)), (U, U),
    (N, expression("(int32)abs(i)", INT32, True)),
    (B, expression("(int32)abs(b)", INT32)),
])
def test_abs_depends_on_the_type(value, expected):
    call = site("abs(x)", (value,))
    assert Absolute().lower(call) == expected
    call.expect_arity.assert_called_once_with(1)


def test_the_length_of_an_array_is_its_first_extent():
    array_value = array("a", array_type(FLOAT32, 2), (N, J))
    assert Length().lower(site("len(a)", (array_value,))) is N


def test_the_length_of_a_tuple_is_constant():
    assert Length().lower(site("len(t)", (scalars((N, J)),))) == \
        expression("2", INT64, const=2)


def test_len_expects_an_array():
    with pytest.raises(TranslationError, match=r"len\(\) expects an array"):
        Length().lower(site("len(x)", (N,)))


@pytest.mark.parametrize("value, expected", [
    (B, B), (N, expression("(i != 0)", BOOL)),
])
def test_a_conversion_to_bool_compares_to_zero(value, expected):
    assert Conversion(lambda ctx: BOOL).lower(site("bool(x)", (value,))) == expected


def test_a_conversion_of_a_constant_is_a_constant():
    constant = expression("2.7", FLOAT64, const=2.7)
    assert Conversion(lambda ctx: INT64).lower(site("int(x)", (constant,))) == \
        expression("2:int64", INT64, const=2)


def test_a_conversion_coerces_its_argument():
    call = site("float(x)", (N,))
    target = Conversion(lambda ctx: ctx.default_float)
    assert target.lower(call) == expression("float64(i)", FLOAT64)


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
    (U, "%u", "(uint)(u)"), (J, "%ld", "j"), (expression("w", UINT64), "%lu", "w"),
    (expression("(a + b)", INT64), "%ld", "a + b"),
])
def test_print_formats_each_scalar_by_its_type(value, fmt, argument):
    assert printed("print(x)", [value]).code == f'printf("{fmt}\\n"; {argument})'


def test_print_writes_the_strings_in_the_format():
    assert printed("print(x, x)", [text('a "%" \\'), N]).code == \
        'printf("a \\"%%\\" \\\\ %d\\n"; (int)(i))'


def test_print_accepts_a_separator_and_an_end():
    assert printed("print(x, x, sep=s, end=e)", [N, N], {"s": text(", "), "e": text("")}).code \
        == 'printf("%d, %d"; (int)(i), (int)(i))'


@pytest.mark.parametrize("keywords", [{"s": text("-")}, {"e": N}])
def test_print_accepts_no_other_option(keywords):
    call_text = "print(x, flush=s)" if "s" in keywords else "print(x, end=e)"
    with pytest.raises(TranslationError, match=r"only the sep='\.\.\.' and end='\.\.\.' arguments"):
        printed(call_text, [N], keywords)


def test_print_only_accepts_scalars_and_strings():
    with pytest.raises(TranslationError, match=r"print\(\) only accepts scalars and strings"):
        printed("print(x)", [scalars((N,))])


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


@pytest.mark.parametrize("function, ty", [(builtins.int, INT64), (builtins.bool, BOOL),
                                          (np.uint8, UINT8), (builtins.float, FLOAT64)])
def test_each_conversion_has_its_target_type(function, ty):
    registry = mock_of(IntrinsicRegistry)
    module.register(registry)
    registered = {c.args[0]: c.args[1] for c in registry.register.call_args_list}
    assert registered[function].lower(site("t(x)", (N,), context())).ty is ty
