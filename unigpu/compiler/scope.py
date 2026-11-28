"""Symbol table of a translated function."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Protocol, Tuple

from ..errors import TranslationError
from .types import ScalarType, unify
from .values import ArrayValue


class Variable(Protocol):
    """C scalar variable.

    :ivar fixed: true for a parameter or an annotated variable: its type no
        longer changes, assigned values are converted.
    """

    ty: ScalarType
    weak: bool
    fixed: bool
    parameter: bool


@dataclass
class TypedVariable(Variable):
    """Variable of the symbol table, whose type the inference widens."""

    ty: ScalarType
    weak: bool = False
    fixed: bool = False
    parameter: bool = False


class Scope(ABC):
    """Scalar variables and named arrays of a function.

    Variables (and their inferred type) persist from one inference pass to
    the next; named arrays are redeclared at each pass (:meth:`start_pass`).
    """

    @abstractmethod
    def declare_scalar_parameter(self, name: str, ty: ScalarType) -> None:
        """Declare a scalar parameter (type fixed by the call)."""

    @abstractmethod
    def declare_array_parameter(self, name: str, value: ArrayValue) -> None:
        """Declare an array parameter."""

    @abstractmethod
    def start_pass(self) -> None:
        """Reset the local arrays at the start of a pass."""

    @abstractmethod
    def variable(self, name: str) -> Optional[Variable]:
        """Variable ``name`` if it is known."""

    @abstractmethod
    def type_of(self, name: str) -> ScalarType:
        """Type of the variable ``name``.

        :raises KeyError: if ``name`` is not a variable.
        """

    @abstractmethod
    def assign(self, name: str, ty: ScalarType, weak: bool) -> bool:
        """Record the assignment of a value of type ``ty`` to ``name``.

        :returns: true if the type of the variable changed (new pass needed).
        :raises TranslationError: if ``name`` designates an array.
        """

    @abstractmethod
    def annotate(self, name: str, ty: ScalarType) -> bool:
        """Fix the type of ``name`` (annotation ``x: float32 = ...``).

        :returns: true if the table changed.
        :raises TranslationError: for contradictory annotations.
        """

    @abstractmethod
    def local_variables(self) -> Iterator[Tuple[str, Variable]]:
        """Local variables (excluding parameters), in order of first assignment."""

    @abstractmethod
    def array(self, name: str) -> Optional[ArrayValue]:
        """Named array ``name`` if it exists."""

    @abstractmethod
    def bind_array(self, name: str, value: ArrayValue) -> None:
        """Bind the name ``name`` to an array (declaration or alias).

        :raises TranslationError: if the name is already a scalar variable or another array.
        """


class SymbolTable(Scope):
    """Scope of a function: its variables and arrays, in dictionaries."""

    def __init__(self, default_float: ScalarType):
        self._default_float = default_float
        self._variables: Dict[str, TypedVariable] = {}
        self._arrays: Dict[str, ArrayValue] = {}
        self._parameter_arrays: Dict[str, ArrayValue] = {}

    # -- parameters ---------------------------------------------------------------
    def declare_scalar_parameter(self, name: str, ty: ScalarType) -> None:
        self._variables[name] = TypedVariable(ty, fixed=True, parameter=True)

    def declare_array_parameter(self, name: str, value: ArrayValue) -> None:
        self._parameter_arrays[name] = value

    def start_pass(self) -> None:
        self._arrays = dict(self._parameter_arrays)

    # -- variables -----------------------------------------------------------
    def variable(self, name: str) -> Optional[Variable]:
        return self._variables.get(name)

    def type_of(self, name: str) -> ScalarType:
        return self._variables[name].ty

    def assign(self, name: str, ty: ScalarType, weak: bool) -> bool:
        if name in self._arrays:
            raise TranslationError(f"'{name}' designates an array: it cannot receive "
                                   "a scalar")
        current = self._variables.get(name)
        if current is None:
            self._variables[name] = TypedVariable(ty, weak)
            return True
        return not current.fixed and self._widened(current, ty, weak)

    def _widened(self, current: TypedVariable, ty: ScalarType, weak: bool) -> bool:
        """Widen ``current`` to also hold a value of ``ty``; true if its type changed."""
        new_ty, new_weak = unify((current.ty, current.weak), (ty, weak), self._default_float)
        if current.ty.is_bool and ty.is_bool:
            new_ty = current.ty
        if (new_ty, new_weak) == (current.ty, current.weak):
            return False
        current.ty, current.weak = new_ty, new_weak
        return True

    def annotate(self, name: str, ty: ScalarType) -> bool:
        current = self._variables.get(name)
        if current is not None and current.fixed:
            if current.ty != ty:
                raise TranslationError(f"'{name}' already has type {current.ty}, "
                                       f"it cannot be annotated {ty}")
            return False
        self._variables[name] = TypedVariable(ty, fixed=True)
        return True

    def local_variables(self) -> Iterator[Tuple[str, Variable]]:
        return ((n, v) for n, v in self._variables.items() if not v.parameter)

    # -- arrays --------------------------------------------------------------
    def array(self, name: str) -> Optional[ArrayValue]:
        return self._arrays.get(name)

    def bind_array(self, name: str, value: ArrayValue) -> None:
        if name in self._variables:
            raise TranslationError(f"'{name}' is already a scalar variable")
        existing = self._arrays.get(name)
        if existing is not None and existing != value:
            raise TranslationError(f"'{name}' already designates another array: an array "
                                   "name can only be bound once")
        self._arrays[name] = value
