"""Integers read when they are used (unit: their reader is a mock)."""

import itertools
import math
import numbers
import operator

import numpy as np
import pytest

from unigpu.lang.deferred import DeferredInteger, IntegerReader

from ..mocks import function_of, realizes

ARITHMETIC = [operator.add, operator.sub, operator.mul, operator.floordiv, operator.truediv,
              operator.mod, operator.pow]
BITWISE = [operator.lshift, operator.rshift, operator.and_, operator.or_, operator.xor]
COMPARISONS = [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]
UNARY = [operator.neg, operator.pos, operator.abs, operator.invert, operator.index, int, float,
         bool, math.trunc, math.floor, math.ceil, round, str]
INTEGERS = [2, 5, np.int32(2)]
OPERATIONS = [*itertools.product(ARITHMETIC + COMPARISONS, [*INTEGERS, np.float32(2)]),
              *itertools.product(BITWISE, INTEGERS)]


@pytest.fixture
def read():
    reader = function_of(IntegerReader)
    reader.return_value = 5
    return reader


@pytest.fixture
def deferred(read):
    return DeferredInteger("laneid", read)


def test_is_an_integer_of_the_language():
    assert realizes(DeferredInteger, numbers.Integral)


def test_is_documented_by_its_reader(read, deferred):
    assert deferred.__doc__ is read.__doc__
    read.assert_not_called()


def test_is_read_at_each_use_only(read, deferred):
    read.assert_not_called()
    assert deferred == 5
    read.return_value = 6
    assert deferred == 6


def test_is_shown_without_being_read(read, deferred):
    assert repr(deferred) == "unigpu.laneid"
    read.assert_not_called()


@pytest.mark.parametrize("operation, other", OPERATIONS)
def test_operations_on_both_sides_are_those_of_the_integer(deferred, operation, other):
    for mine, expected in ((operation(deferred, other), operation(5, other)),
                           (operation(other, deferred), operation(other, 5))):
        assert mine == expected and type(mine) is type(expected)


@pytest.mark.parametrize("operation", UNARY)
def test_conversions_are_those_of_the_integer(deferred, operation):
    result, expected = operation(deferred), operation(5)
    assert result == expected and type(result) is type(expected)


def test_operation_between_two_deferred_integers(deferred):
    read_other = function_of(IntegerReader)
    read_other.return_value = 32
    other = DeferredInteger("warpsize", read_other)
    assert deferred + other == 37 and deferred < other


def test_cannot_be_a_key(deferred):
    with pytest.raises(TypeError, match="unhashable"):
        hash(deferred)


def test_rounding_and_formatting(deferred):
    assert round(deferred, -1) == round(5, -1)
    assert f"{deferred:03d}" == "005"


def test_numpy_uses_the_integer(deferred):
    values = np.arange(10, dtype=np.int32)
    assert values[deferred] == 5 and list(range(deferred)) == [0, 1, 2, 3, 4]
    values[0] = deferred
    assert values[0] == 5
    for scalar in (np.int32, np.float32, np.float64):
        assert scalar(deferred) == 5 and type(scalar(deferred)) is scalar
    assert np.sqrt(deferred) == np.sqrt(5)
