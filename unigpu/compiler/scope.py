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
        """Declare a scalar parameter, whose type is fixed by the call.

        :param name: Python name of the parameter.
        :param ty: its type.
        """

    @abstractmethod
    def declare_array_parameter(self, name: str, value: ArrayValue) -> None:
        """Declare an array parameter, from the next pass on.

        :param name: Python name of the parameter.
        :param value: the array.
        """

    @abstractmethod
    def start_pass(self) -> None:
        """Reset the local arrays at the start of a pass."""

    @abstractmethod
    def variable(self, name: str) -> Optional[Variable]:
        """Find a scalar variable.

        :param name: Python name.
        :return: the variable, ``None`` if it is not known.
        """

    @abstractmethod
    def type_of(self, name: str) -> ScalarType:
        """Find the type of a variable.

        :param name: Python name.
        :return: its current type, which the inference can still widen.
        :raises KeyError: if ``name`` is not a variable.
        """

    @abstractmethod
    def assign(self, name: str, ty: ScalarType, weak: bool) -> bool:
        """Record the assignment of a scalar to a variable.

        :param name: Python name of the variable.
        :param ty: type of the value.
        :param weak: does the value come from a Python literal?
        :return: true if the type of the variable changed (new pass needed).
        :raises TranslationError: if ``name`` designates an array.
        """

    @abstractmethod
    def annotate(self, name: str, ty: ScalarType) -> bool:
        """Fix the type of a variable (annotation ``x: float32 = ...``).

        :param name: Python name of the variable.
        :param ty: type of the annotation.
        :return: true if the table changed.
        :raises TranslationError: for contradictory annotations.
        """

    @abstractmethod
    def local_variables(self) -> Iterator[Tuple[str, Variable]]:
        """List the local variables (excluding parameters).

        :return: name and variable, in order of first assignment.
        """

    @abstractmethod
    def array(self, name: str) -> Optional[ArrayValue]:
        """Find a named array.

        :param name: Python name.
        :return: the array, ``None`` if there is none.
        """

    @abstractmethod
    def bind_array(self, name: str, value: ArrayValue) -> None:
        """Give a name to an array (declaration or alias).

        :param name: Python name.
        :param value: the array.
        :raises TranslationError: if the name is already a scalar variable or another array.
        """


class SymbolTable(Scope):
    """Scope of a function: its variables and arrays, in dictionaries.

    :param default_float: type of a Python float.
    """

    def __init__(self, default_float: ScalarType):
        """Start without any variable or array."""
        self._default_float = default_float
        self._variables: Dict[str, TypedVariable] = {}
        self._arrays: Dict[str, ArrayValue] = {}
        self._parameter_arrays: Dict[str, ArrayValue] = {}

    # -- parameters ---------------------------------------------------------------
    def declare_scalar_parameter(self, name: str, ty: ScalarType) -> None:
        """Add a variable whose type is fixed."""
        self._variables[name] = TypedVariable(ty, fixed=True, parameter=True)

    def declare_array_parameter(self, name: str, value: ArrayValue) -> None:
        """Keep the array apart: :meth:`start_pass` makes it known."""
        self._parameter_arrays[name] = value

    def start_pass(self) -> None:
        """Keep only the arrays of the parameters; the variables stay, with their types."""
        self._arrays = dict(self._parameter_arrays)

    # -- variables -----------------------------------------------------------
    def variable(self, name: str) -> Optional[Variable]:
        """Look the name up in the dictionary of the variables."""
        return self._variables.get(name)

    def type_of(self, name: str) -> ScalarType:
        """Look the name up in the dictionary of the variables."""
        return self._variables[name].ty

    def assign(self, name: str, ty: ScalarType, weak: bool) -> bool:
        """Add the variable on its first assignment, then widen its type unless it is fixed."""
        if name in self._arrays:
            raise TranslationError(f"'{name}' designates an array: it cannot receive "
                                   "a scalar")
        current = self._variables.get(name)
        if current is None:
            self._variables[name] = TypedVariable(ty, weak)
            return True
        return not current.fixed and self._widened(current, ty, weak)

    def _widened(self, current: TypedVariable, ty: ScalarType, weak: bool) -> bool:
        """Widen the type of a variable to also hold another value.

        :param current: the variable, modified if needed.
        :param ty: type of the value.
        :param weak: does the value come from a Python literal?
        :return: true if the type or the weakness of the variable changed.
        """
        new_ty, new_weak = unify((current.ty, current.weak), (ty, weak), self._default_float)
        if current.ty.is_bool and ty.is_bool:
            new_ty = current.ty
        if (new_ty, new_weak) == (current.ty, current.weak):
            return False
        current.ty, current.weak = new_ty, new_weak
        return True

    def annotate(self, name: str, ty: ScalarType) -> bool:
        """Replace the type already inferred, but not one that is already fixed."""
        current = self._variables.get(name)
        if current is not None and current.fixed:
            if current.ty != ty:
                raise TranslationError(f"'{name}' already has type {current.ty}, "
                                       f"it cannot be annotated {ty}")
            return False
        self._variables[name] = TypedVariable(ty, fixed=True)
        return True

    def local_variables(self) -> Iterator[Tuple[str, Variable]]:
        """Read the dictionary of the variables, which keeps their order."""
        return ((n, v) for n, v in self._variables.items() if not v.parameter)

    # -- arrays --------------------------------------------------------------
    def array(self, name: str) -> Optional[ArrayValue]:
        """Look the name up in the dictionary of the arrays."""
        return self._arrays.get(name)

    def bind_array(self, name: str, value: ArrayValue) -> None:
        """Accept the same array again, but not another one."""
        if name in self._variables:
            raise TranslationError(f"'{name}' is already a scalar variable")
        existing = self._arrays.get(name)
        if existing is not None and existing != value:
            raise TranslationError(f"'{name}' already designates another array: an array "
                                   "name can only be bound once")
        self._arrays[name] = value
