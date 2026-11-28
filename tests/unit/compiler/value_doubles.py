"""Test doubles of the values of the translator: scalar types, array types, expressions and
arrays are mocks of their interfaces, whose answers are those of the values they stand for; the
module of the types is a namespace of such mocks."""

from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np

from unigpu.compiler import types as T
from unigpu.compiler.values import (ArrayValue, CExpression, CompileTimeObject, Expr,
                                    PointerArray, ScalarTuple, StaticValue, TupleValue,
                                    VoidCall, VoidValue)

from ..mocks import mock_of

_KINDS = {"bool": T.ScalarKind.BOOL, "int": T.ScalarKind.SIGNED, "uint": T.ScalarKind.UNSIGNED,
          "float": T.ScalarKind.FLOAT}


def scalar_type(name):
    """Mock of the scalar type ``name`` (``int32``, ``float64``, ``bool``...)."""
    prefix = name.rstrip("0123456789")
    kind = _KINDS[prefix]
    ty = mock_of(T.ScalarType, name=name, kind=kind, bits=int(name[len(prefix):] or 8),
                 is_bool=kind is T.ScalarKind.BOOL, is_float=kind is T.ScalarKind.FLOAT,
                 is_signed=kind is T.ScalarKind.SIGNED, is_unsigned=kind is T.ScalarKind.UNSIGNED,
                 is_int=kind in (T.ScalarKind.SIGNED, T.ScalarKind.UNSIGNED),
                 np_dtype=np.dtype(name))
    ty.__str__.return_value = name
    return ty


NAMES = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
         "float16", "float32", "float64")
(BOOL, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, FLOAT16, FLOAT32,
 FLOAT64) = SCALARS = tuple(scalar_type(name) for name in NAMES)
BY_NAME = dict(zip(NAMES, SCALARS))


def array_type(dtype, ndim=1, space=T.MemorySpace.GLOBAL):
    """Mock of the type of an array of ``ndim`` dimensions of ``dtype`` in ``space``."""
    ty = mock_of(T.ArrayType, dtype=dtype, ndim=ndim, space=space,
                 read_only=space is T.MemorySpace.CONSTANT)
    ty.in_space.side_effect = lambda other: array_type(dtype, ndim, other)
    ty.__str__.return_value = f"{dtype}[{', '.join(':' * ndim)}] ({space.value})"
    return ty


def types():
    """Namespace standing for the module of the types: mocked types, mocked functions, real
    interfaces and enumerations."""
    functions = {name: create_autospec(getattr(T, name))
                 for name in ("scalar_from_dtype", "integer_type", "storage_type", "promote",
                              "unify", "unify_all")}
    return SimpleNamespace(**dict(zip(map(str.upper, NAMES), SCALARS)), SCALAR_TYPES=SCALARS,
                           INT32_MIN=T.INT32_MIN, INT32_MAX=T.INT32_MAX,
                           ScalarType=T.ScalarType, ArrayType=T.ArrayType,
                           ScalarKind=T.ScalarKind, MemorySpace=T.MemorySpace,
                           ContiguousArrayType=create_autospec(T.ContiguousArrayType,
                                                               side_effect=array_type),
                           **functions)


def patched_types(monkeypatch, module):
    """Replace the module of the types used by ``module`` by :func:`types`."""
    namespace = types()
    monkeypatch.setattr(module, "T", namespace)
    return namespace


def expression(code, ty=INT32, weak=False, const=None, lvalue=False):
    """Mock of the C expression ``code``: same parameters as ``CExpression``; equal, as a
    value, to the expressions of the same fields."""
    fields = (code, ty, weak, const, lvalue)
    expr = mock_of(Expr, code=code, ty=ty, weak=weak, const=const, lvalue=lvalue,
                   is_const=const is not None)
    expr.__eq__.side_effect = lambda other: isinstance(other, Expr) and \
        (other.code, other.ty, other.weak, other.const, other.lvalue) == fields
    return expr


def array(ptr, aty, shape=()):
    """Mock of the array reached through ``ptr``: same parameters as ``PointerArray``."""
    return mock_of(ArrayValue, ptr=ptr, aty=aty, shape=tuple(shape), ndim=aty.ndim,
                   dtype=aty.dtype, space=aty.space)


def void(code):
    """Mock of the call without value ``code``."""
    return mock_of(VoidValue, code=code)


def scalars(items):
    """Mock of the tuple of the scalar expressions ``items``."""
    return mock_of(TupleValue, items=tuple(items))


def static(obj):
    """Mock of the Python object ``obj`` known at compile time."""
    return mock_of(StaticValue, obj=obj)


_DOUBLES = {CExpression: expression, PointerArray: array, VoidCall: void, ScalarTuple: scalars,
            CompileTimeObject: static}


def built(monkeypatch, module, *classes):
    """The values of ``classes`` that ``module`` builds are mocks (:func:`expression`,
    :func:`array`...); returns the mocked constructors."""
    constructors = []
    for cls in classes:
        constructor = create_autospec(cls, side_effect=_DOUBLES[cls])
        monkeypatch.setattr(module, cls.__name__, constructor)
        constructors.append(constructor)
    return constructors[0] if len(constructors) == 1 else tuple(constructors)
