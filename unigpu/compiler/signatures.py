"""numba-style type signatures: ``"void(float32[:], float32[:, ::1], int32)"``."""

from __future__ import annotations

from abc import ABC, abstractmethod
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from ..errors import UnigpuError
from . import types as T

ArgType = Union[T.ScalarType, T.ArrayType]

_ALIASES = {
    "b1": "bool", "boolean": "bool", "bool_": "bool",
    "i1": "int8", "i2": "int16", "i4": "int32", "i8": "int64", "intp": "int64",
    "u1": "uint8", "u2": "uint16", "u4": "uint32", "u8": "uint64", "uintp": "uint64",
    "f2": "float16", "f4": "float32", "f8": "float64", "double": "float64",
}
_SIGNATURE = re.compile(r"^\s*(?P<ret>\w+)?\s*\((?P<args>.*)\)\s*$")
_ARGUMENT = re.compile(r"^\s*(?P<name>\w+)\s*(?:\[(?P<dims>[^\]]*)\])?\s*$")
_DIMENSION = re.compile(r"^\s*:(?::1)?\s*$")


class SignatureError(UnigpuError):
    """Malformed type signature."""


class Signature(ABC):
    """Types of the arguments (and of the result) declared for a function."""

    args: Tuple[ArgType, ...]
    return_type: Optional[T.ScalarType]

    @abstractmethod
    def accepts(self, argtypes: Sequence[ArgType]) -> bool:
        """Tell whether arguments can be passed to the function.

        Arrays must have exactly the declared type and number of dimensions; scalars are
        converted (as in numba).

        :param argtypes: types of the arguments.
        :return: true if there are as many as declared, and if each one is accepted.
        """


@dataclass(frozen=True)
class DeclaredSignature(Signature):
    """Signature declared by the user, as numba reads it."""

    args: Tuple[ArgType, ...]
    return_type: Optional[T.ScalarType] = None

    def accepts(self, argtypes: Sequence[ArgType]) -> bool:
        """Compare the number of arguments, then each type with the declared one."""
        if len(argtypes) != len(self.args):
            return False
        return all(_compatible(declared, actual) for declared, actual in zip(self.args, argtypes))

    def __str__(self) -> str:
        """Write the signature as numba does.

        :return: for example ``void(float32[:], int32)``.
        """
        ret = self.return_type.name if self.return_type else "void"
        return f"{ret}({', '.join(_format(a) for a in self.args)})"


def _compatible(declared: ArgType, actual: ArgType) -> bool:
    """Compare a declared type with that of an argument.

    :param declared: type of the signature.
    :param actual: type of the argument.
    :return: true for equal array types, or for two scalars.
    """
    if isinstance(declared, T.ArrayType) or isinstance(actual, T.ArrayType):
        return declared == actual
    return True


def _format(ty: ArgType) -> str:
    """Write a type as numba does.

    :param ty: type of an argument.
    :return: for example ``float32[:, :]``, without the memory space.
    """
    if isinstance(ty, T.ArrayType):
        return f"{ty.dtype}[{', '.join(':' * ty.ndim)}]"
    return ty.name


def _scalar(name: str) -> T.ScalarType:
    """Find a scalar type by name.

    :param name: name of the type, or one of its aliases (``f4``...).
    :return: the scalar type.
    :raises SignatureError: if there is no such type.
    """
    canonical = _ALIASES.get(name, name)
    try:
        return T.scalar_from_dtype(canonical)
    except Exception:
        raise SignatureError(f"unknown type in the signature: {name!r}") from None


def _split_arguments(text: str) -> List[str]:
    """Split the arguments of a signature at the commas outside the brackets.

    :param text: what is written between the parentheses.
    :return: text of each argument; a comma after the last one is accepted.
    """
    parts, depth, start = [], 0, 0
    for position, char in enumerate(text):
        depth += (char == "[") - (char == "]")
        if char == "," and depth == 0:
            parts.append(text[start:position])
            start = position + 1
    last = text[start:]
    return [*parts, last] if last.strip() else parts


def _argument(text: str) -> ArgType:
    """Parse an argument of a signature.

    :param text: text of the argument (``float32[:, ::1]``).
    :return: its type.
    :raises SignatureError: if it is malformed, or if its type does not exist.
    """
    match = _ARGUMENT.match(text)
    if match is None:
        raise SignatureError(f"malformed argument in the signature: {text.strip()!r}")
    scalar = _scalar(match.group("name"))
    dims = match.group("dims")
    if dims is None:
        return scalar
    return T.ContiguousArrayType(T.storage_type(scalar), _dimensions(dims))


def _dimensions(dims: str) -> int:
    """Count the dimensions of an array.

    :param dims: what is written between the brackets (``:, ::1``...).
    :return: number of dimensions.
    :raises SignatureError: if a dimension is not ``:`` or ``::1``.
    """
    axes = dims.split(",")
    if not all(_DIMENSION.match(axis) for axis in axes):
        raise SignatureError(f"malformed array dimensions: [{dims}] "
                             "(use [:], [:, :] or [:, ::1])")
    return len(axes)


def parse_signature(text: str) -> Signature:
    """Parse a numba signature (``"void(float32[:], int32)"``).

    :param text: the signature, with or without the type of the result.
    :return: types of the arguments and of the result.
    :raises SignatureError: if the signature is malformed.
    """
    if not isinstance(text, str):
        raise SignatureError("signatures must be strings, for instance "
                             "\"void(float32[:], int32)\"")
    match = _SIGNATURE.match(text)
    if match is None:
        raise SignatureError(f"malformed signature: {text!r}")
    ret = match.group("ret")
    return_type = None if ret in (None, "void", "none") else _scalar(ret)
    arguments = tuple(_argument(a) for a in _split_arguments(match.group("args")))
    return DeclaredSignature(arguments, return_type)


def parse_signatures(signatures: Union[str, Iterable[str], None]) -> Tuple[Signature, ...]:
    """Parse a signature or several ones.

    :param signatures: a signature, several ones, or ``None``.
    :return: the parsed signatures, in the same order; none for ``None``.
    :raises SignatureError: if one of them is malformed.
    """
    if signatures is None:
        return ()
    if isinstance(signatures, str):
        signatures = [signatures]
    return tuple(parse_signature(s) for s in signatures)
