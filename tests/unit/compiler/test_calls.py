"""Calls of the primitives and of the device functions (unit: the context, its
registry, its program, its dialect and the expressions are mocked)."""

import ast

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.calls import CallVisitor, is_device_function, is_kernel
from unigpu.compiler.context import FunctionContext, PassState
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.intrinsics.registry import Intrinsic, IntrinsicCall, IntrinsicRegistry
from unigpu.compiler.program import Program, RecursiveCallError
from unigpu.compiler.translated import TranslatedFunction
from unigpu.compiler.translators import ExpressionVisitor, Expressions
from unigpu.compiler.values import (CExpression, CompileTimeObject, PointerArray, ScalarTuple,
                                    VoidCall)
from unigpu.errors import TranslationError

from ..mocks import mock_of

X = CExpression("x", T.INT32, weak=True)
VECTOR = PointerArray("v", T.ContiguousArrayType(T.FLOAT32, 1), (CExpression("n", T.INT32),))


def device():
    """Function decorated with ``@jit(device=True)``."""


device.__unigpu_device__ = True


def kernel():
    """Kernel decorated with ``@jit``."""


kernel.__unigpu_kernel__ = True


@pytest.fixture
def callee():
    return mock_of(TranslatedFunction, cname="f_int32", return_type=T.FLOAT32)


@pytest.fixture
def ctx(callee):
    registry = mock_of(IntrinsicRegistry)
    registry.call.return_value = None
    program = mock_of(Program)
    program.specialize.return_value = callee
    dialect = mock_of(Dialect)
    dialect.device_geometry_arguments.return_value = ["geometry"]
    ctx = mock_of(FunctionContext, registry=registry, program=program, dialect=dialect,
                  state=mock_of(PassState, callees=[]))
    ctx.coerce.side_effect = lambda expr, ty: f"({ty}){expr.code}"
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return ctx


@pytest.fixture
def expressions():
    return mock_of(Expressions)


def call(ctx, expressions, text, values):
    """Value of the call ``text``, its function and its arguments being ``values``."""
    expressions.value.side_effect = lambda node: values[ast.unparse(node)]
    return CallVisitor(ctx).visit(ast.parse(text, mode="eval").body, expressions)


def test_the_calls_are_visited():
    assert issubclass(CallVisitor, ExpressionVisitor)


def test_the_decorated_functions_are_recognized():
    assert is_device_function(device) and not is_device_function(kernel)
    assert is_kernel(kernel) and not is_kernel(device)


def test_only_objects_known_at_compile_time_are_called(ctx, expressions):
    with pytest.raises(TranslationError, match="unsupported function call"):
        call(ctx, expressions, "x()", {"x": X})


def test_a_primitive_is_lowered_by_its_intrinsic(ctx, expressions):
    intrinsic = mock_of(Intrinsic)
    ctx.registry.call.return_value = intrinsic
    assert call(ctx, expressions, "len(x)", {"len": CompileTimeObject(len)}) is \
        intrinsic.lower.return_value
    site = intrinsic.lower.call_args.args[0]
    assert isinstance(site, IntrinsicCall)
    assert (site.name, site.ctx, site.expressions) == ("len", ctx, expressions)


def test_a_device_function_is_called_with_its_arguments_and_the_geometry(ctx, expressions,
                                                                          callee):
    value = call(ctx, expressions, "device(x, v)",
                 {"device": CompileTimeObject(device), "x": X, "v": VECTOR})
    assert value == CExpression("f_int32((int32)x, v, n, geometry)", T.FLOAT32)
    ctx.program.specialize.assert_called_once_with(device, [X, VECTOR])
    assert ctx.state.callees == [callee]


def test_a_device_function_is_a_callee_once(ctx, expressions, callee):
    ctx.state.callees.append(callee)
    call(ctx, expressions, "device()", {"device": CompileTimeObject(device)})
    assert ctx.state.callees == [callee]


def test_a_device_function_without_result_is_a_void_call(ctx, expressions, callee):
    callee.return_type = None
    assert call(ctx, expressions, "device()", {"device": CompileTimeObject(device)}) == \
        VoidCall("f_int32(geometry)")


def test_a_device_function_has_no_keyword_arguments(ctx, expressions):
    with pytest.raises(TranslationError, match="do not accept keyword arguments"):
        call(ctx, expressions, "device(a=x)", {"device": CompileTimeObject(device)})


@pytest.mark.parametrize("argument", [ScalarTuple((X,)), CompileTimeObject(len)])
def test_a_device_function_takes_arrays_and_scalars(ctx, expressions, argument):
    with pytest.raises(TranslationError, match="unsupported argument for a device function"):
        call(ctx, expressions, "device(t)", {"device": CompileTimeObject(device), "t": argument})


def test_a_device_function_is_not_recursive(ctx, expressions):
    ctx.program.specialize.side_effect = RecursiveCallError
    with pytest.raises(TranslationError, match="recursive functions are not supported"):
        call(ctx, expressions, "device()", {"device": CompileTimeObject(device)})


def test_a_kernel_cannot_call_a_kernel(ctx, expressions):
    with pytest.raises(TranslationError, match="kernel is a kernel: a kernel cannot call"):
        call(ctx, expressions, "kernel()", {"kernel": CompileTimeObject(kernel)})


@pytest.mark.parametrize("obj, name", [(print, "print"), (object(), "<object object")])
def test_a_plain_python_function_is_not_supported(ctx, expressions, obj, name):
    with pytest.raises(TranslationError, match=f"function not supported in a kernel: {name}"):
        call(ctx, expressions, "f()", {"f": CompileTimeObject(obj)})
