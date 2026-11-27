"""The values of the translator alone: expressions, arrays, tuples, Python objects."""

from unigpu.compiler import types as T
from unigpu.compiler.values import (ArrayValue, CExpression, CompileTimeObject, Expr,
                                    PointerArray, ScalarTuple, StaticValue, TupleValue)

from ..mocks import realizes

SHARED = T.ContiguousArrayType(T.FLOAT32, 2, T.MemorySpace.SHARED)


def test_each_value_realizes_its_interface():
    assert realizes(CExpression, Expr) and realizes(PointerArray, ArrayValue)
    assert realizes(ScalarTuple, TupleValue) and realizes(CompileTimeObject, StaticValue)


def test_an_expression_without_type_is_void():
    void = CExpression.void("barrier()")
    assert void.is_void and not void.is_const and void.code == "barrier()"


def test_an_expression_with_a_python_value_is_constant():
    one = CExpression("1", T.INT32, const=1)
    assert one.is_const and not one.is_void and not one.weak and not one.lvalue


def test_an_array_reads_its_dimensions_type_and_space_from_its_type():
    array = PointerArray("tile", SHARED)
    assert (array.ndim, array.dtype, array.space) == (2, T.FLOAT32, T.MemorySpace.SHARED)
    assert array.shape == ()
