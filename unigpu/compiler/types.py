"""Type system of the Python → C translator.

Two families of types:

* :class:`ScalarType`: booleans, signed/unsigned integers, floats;
* :class:`ArrayType`: contiguous arrays (C order) of a given memory space.

The promotion rules are deliberately simple and GPU-oriented (a ``float32``
combined with an integer stays ``float32``). Python literals are "weak":
they take the type of the other operand, as in NumPy 2.
"""

from __future__ import annotations

import enum
import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Iterable, Tuple

import numpy as np

from ..errors import TranslationError


class ScalarKind(enum.Enum):
    """Category of a scalar type."""

    BOOL = "b"
    SIGNED = "i"
    UNSIGNED = "u"
    FLOAT = "f"


class ScalarType(ABC):
    """Scalar type (NumPy name, category, number of bits)."""

    name: str
    kind: ScalarKind
    bits: int

    @property
    @abstractmethod
    def is_bool(self) -> bool:
        """Is it the boolean type?"""

    @property
    @abstractmethod
    def is_int(self) -> bool:
        """Is it an integer type, signed or not?"""

    @property
    @abstractmethod
    def is_signed(self) -> bool:
        """Is it a signed integer type?"""

    @property
    @abstractmethod
    def is_unsigned(self) -> bool:
        """Is it an unsigned integer type?"""

    @property
    @abstractmethod
    def is_float(self) -> bool:
        """Is it a floating-point type?"""

    @property
    @abstractmethod
    def np_dtype(self) -> np.dtype:
        """NumPy data type of the same name."""


@dataclass(frozen=True)
class NumpyScalarType(ScalarType):
    """Scalar type named after its NumPy data type."""

    name: str
    kind: ScalarKind
    bits: int

    @property
    def is_bool(self) -> bool:
        return self.kind is ScalarKind.BOOL

    @property
    def is_int(self) -> bool:
        return self.kind in (ScalarKind.SIGNED, ScalarKind.UNSIGNED)

    @property
    def is_signed(self) -> bool:
        return self.kind is ScalarKind.SIGNED

    @property
    def is_unsigned(self) -> bool:
        return self.kind is ScalarKind.UNSIGNED

    @property
    def is_float(self) -> bool:
        return self.kind is ScalarKind.FLOAT

    @property
    def np_dtype(self) -> np.dtype:
        return np.dtype(self.name)

    def __str__(self) -> str:
        return self.name


BOOL = NumpyScalarType("bool", ScalarKind.BOOL, 8)
INT8 = NumpyScalarType("int8", ScalarKind.SIGNED, 8)
INT16 = NumpyScalarType("int16", ScalarKind.SIGNED, 16)
INT32 = NumpyScalarType("int32", ScalarKind.SIGNED, 32)
INT64 = NumpyScalarType("int64", ScalarKind.SIGNED, 64)
UINT8 = NumpyScalarType("uint8", ScalarKind.UNSIGNED, 8)
UINT16 = NumpyScalarType("uint16", ScalarKind.UNSIGNED, 16)
UINT32 = NumpyScalarType("uint32", ScalarKind.UNSIGNED, 32)
UINT64 = NumpyScalarType("uint64", ScalarKind.UNSIGNED, 64)
FLOAT16 = NumpyScalarType("float16", ScalarKind.FLOAT, 16)
FLOAT32 = NumpyScalarType("float32", ScalarKind.FLOAT, 32)
FLOAT64 = NumpyScalarType("float64", ScalarKind.FLOAT, 64)

SCALAR_TYPES: Tuple[ScalarType, ...] = (BOOL, INT8, INT16, INT32, INT64, UINT8, UINT16,
                                        UINT32, UINT64, FLOAT16, FLOAT32, FLOAT64)
_BY_NAME = {t.name: t for t in SCALAR_TYPES}

#: Bounds of the ``int32`` type (thread indices and array dimensions).
INT32_MIN, INT32_MAX = -2 ** 31, 2 ** 31 - 1


def scalar_from_dtype(dtype) -> ScalarType:
    """Scalar type matching a NumPy dtype.

    :raises TranslationError: for unsupported types (complex, objects...).
    """
    dt = np.dtype(dtype)
    try:
        return _BY_NAME[dt.name]
    except KeyError:
        raise TranslationError(f"data type not supported on GPUs: {dt}") from None


def integer_type(signed: bool, bits: int) -> ScalarType:
    """Integer type ``int{bits}`` or ``uint{bits}``."""
    return _BY_NAME[("int" if signed else "uint") + str(bits)]


class MemorySpace(enum.Enum):
    """Memory space of an array."""

    GLOBAL = "global"      # device memory (kernel arguments)
    SHARED = "shared"      # shared memory of the block
    LOCAL = "local"        # private memory of the thread
    CONSTANT = "constant"  # constant memory (read-only)


class ArrayType(ABC):
    """Contiguous array (C order) with ``ndim`` dimensions."""

    dtype: ScalarType
    ndim: int
    space: MemorySpace

    @property
    @abstractmethod
    def read_only(self) -> bool:
        """Can the kernel only read the array?"""

    @abstractmethod
    def in_space(self, space: MemorySpace) -> ArrayType:
        """Same array in another memory space."""


@dataclass(frozen=True)
class ContiguousArrayType(ArrayType):
    """Type of an array whose elements follow each other in C order."""

    dtype: ScalarType
    ndim: int
    space: MemorySpace = MemorySpace.GLOBAL

    @property
    def read_only(self) -> bool:
        return self.space is MemorySpace.CONSTANT

    def in_space(self, space: MemorySpace) -> ArrayType:
        return replace(self, space=space)

    def __str__(self) -> str:
        return f"{self.dtype}[{', '.join(':' * self.ndim)}] ({self.space.value})"


def storage_type(dtype: ScalarType) -> ScalarType:
    """Storage type of the elements of an array: booleans are bytes."""
    return UINT8 if dtype.is_bool else dtype


def promote(a: ScalarType, b: ScalarType) -> ScalarType:
    """Common type of two "strong" types.

    * a float wins over an integer (``float32 + int32 -> float32``);
    * between two floats or two integers of the same signedness, the widest wins;
    * signed + unsigned → signed, wide enough for both (``uint32 + int32 -> int64``);
    * booleans behave like ``int32`` in computations.
    """
    if a == b:
        return a
    a, b = (INT32 if t.is_bool else t for t in (a, b))
    if a == b:
        return a
    if a.is_float or b.is_float:
        return max((t for t in (a, b) if t.is_float), key=lambda t: t.bits)
    if a.kind is b.kind:
        return a if a.bits >= b.bits else b
    return _of_both_signedness(a, b)


def _of_both_signedness(a: ScalarType, b: ScalarType) -> ScalarType:
    """Signed integer type holding the values of ``a`` and ``b``, one signed, one not."""
    signed, unsigned = (a, b) if a.is_signed else (b, a)
    if signed.bits > unsigned.bits:
        return signed
    return integer_type(True, min(64, max(32, unsigned.bits * 2)))


#: A type and its "weakness": a weak value (Python literal) adapts to a strong one.
Typing = Tuple[ScalarType, bool]


def unify(a: Typing, b: Typing, default_float: ScalarType) -> Typing:
    """Type (and "weakness") of the result of an operation between two values.

    A weak value (Python literal) adapts to a strong value; a float literal
    combined with a strong integer gives ``default_float``.
    """
    if a[1] and not b[1]:
        a, b = b, a
    (a_ty, a_weak), (b_ty, b_weak) = a, b
    if b_weak and not a_weak:
        return _adapted(a_ty, b_ty, default_float), False
    return promote(a_ty, b_ty), a_weak and b_weak


def _adapted(strong: ScalarType, weak: ScalarType, default_float: ScalarType) -> ScalarType:
    """Type of the result of an operation between a strong and a weak value."""
    if weak.is_float and not strong.is_float:
        return default_float
    if strong.is_bool and not weak.is_bool:
        return INT32
    return strong


def unify_all(typed: Iterable[Typing], default_float: ScalarType) -> Typing:
    """Unify a sequence of ``(type, weak)`` pairs (at least one element)."""
    return functools.reduce(lambda first, second: unify(first, second, default_float), typed)
