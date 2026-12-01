"""Context shared by the components that translate a function."""

from __future__ import annotations

import ast
import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, FrozenSet, List, Optional, Set

from ..errors import TranslationError
from .coerce import coerce
from .dialects.base import Dialect
from .naming import NameCounter, UniqueNames
from .scope import Scope
from .source import FunctionSource
from .types import ScalarType, unify
from .values import Expr
from .writer import CodeWriter, IndentedWriter

if TYPE_CHECKING:  # pragma: no cover
    from .translated import TranslatedFunction
    from .intrinsics.registry import IntrinsicRegistry
    from .program import Program


class FunctionRole(enum.Enum):
    """Role of a translated function."""

    KERNEL = "kernel"
    DEVICE = "device function"


class PassState(ABC):
    """State of a translation pass (recreated at each inference pass)."""

    writer: CodeWriter
    declarations: List[str]
    helpers: List[str]
    callees: List[TranslatedFunction]
    names: UniqueNames
    changed: bool
    binding_hint: Optional[str]
    uses_dynamic_shared: bool
    uses_sync_counter: bool
    uses_warps: bool
    #: Variables already assigned (in textual order) and loop depth.
    assigned: Set[str]
    loop_depth: int


def _new_writer() -> CodeWriter:
    """Create the writer of a new pass.

    :return: writer without any line.
    """
    return IndentedWriter()


def _new_names() -> UniqueNames:
    """Create the unique names of a new pass.

    :return: names, all of them free.
    """
    return NameCounter()


@dataclass
class InferencePass(PassState):
    """State of one inference pass over the body of a function."""

    writer: CodeWriter = field(default_factory=_new_writer)
    declarations: List[str] = field(default_factory=list)
    helpers: List[str] = field(default_factory=list)
    callees: List[TranslatedFunction] = field(default_factory=list)
    names: UniqueNames = field(default_factory=_new_names)
    changed: bool = False
    binding_hint: Optional[str] = None
    uses_dynamic_shared: bool = False
    uses_sync_counter: bool = False
    uses_warps: bool = False
    assigned: Set[str] = field(default_factory=set)
    loop_depth: int = 0


class FunctionContext(ABC):
    """Services shared by the translators of a function (kernel or device function).

    Groups the source, the dialect, the symbol table, the program being
    built and the state of the current pass.
    """

    source: FunctionSource
    dialect: Dialect
    program: Program
    registry: IntrinsicRegistry
    scope: Scope
    state: PassState
    #: C names never modified by the function (dimensions, parameters never reassigned).
    invariant_names: FrozenSet[str]
    #: Inferred return type (device functions); persists between passes.
    return_type: Optional[ScalarType]

    @property
    @abstractmethod
    def is_kernel(self) -> bool:
        """Is the function the kernel itself (and not a device function)?"""

    @property
    @abstractmethod
    def default_float(self) -> ScalarType:
        """Type of a Python float in the dialect."""

    @property
    @abstractmethod
    def writer(self) -> CodeWriter:
        """Writer of the code of the current pass."""

    @abstractmethod
    def start_pass(self) -> None:
        """Start a new inference pass."""

    @abstractmethod
    def assign(self, name: str, ty: ScalarType, weak: bool) -> ScalarType:
        """Assign a value to a variable: its type widens (one more pass if it changes), and it is
        defined from now on.

        :param name: Python name of the variable.
        :param ty: type of the value.
        :param weak: does the value come from a Python literal?
        :return: the type of the variable.
        :raises TranslationError: if ``name`` designates an array.
        """

    @abstractmethod
    def check_defined(self, name: str, node: ast.AST) -> None:
        """Check that a variable is assigned before it is read (as in Python).

        In a loop, reading a value assigned further down (at the previous iteration) is allowed.

        :param name: Python name of the variable.
        :param node: where it is read.
        :raises TranslationError: if it is not assigned before.
        """

    @abstractmethod
    def mark_changed(self) -> None:
        """Report that a type has changed: one more pass will be needed."""

    @abstractmethod
    def merge_return(self, expr: Expr) -> ScalarType:
        """Unify the return type of the function with that of a returned value.

        :param expr: the returned value.
        :return: the return type, which the next values can still widen.
        """

    @abstractmethod
    def note_untyped_read(self) -> None:
        """Report that a variable not typed yet has been read: one more pass will be needed."""

    @abstractmethod
    def error(self, message: str, node: Optional[ast.AST] = None) -> TranslationError:
        """Build an error located on a node of the function.

        :param message: text of the error.
        :param node: where the error is, ``None`` if it is not known.
        :return: the error, to be raised by the caller.
        """

    @abstractmethod
    def require_kernel(self, feature: str, node: ast.AST) -> None:
        """Check that a kernel is being translated (and not a device function).

        :param feature: what only a kernel can use, for the message.
        :param node: where it is used.
        :raises TranslationError: in a device function.
        """

    @abstractmethod
    def require_helper(self, name: str, code: str) -> str:
        """Add a helper function to the program (once).

        :param name: C name of the helper function.
        :param code: its code.
        :return: its name.
        """

    @abstractmethod
    def declare(self, line: str) -> None:
        """Add a declaration at the top of the function (shared/local arrays).

        :param line: the C declaration.
        """

    @abstractmethod
    def temporary(self, prefix: str = "_ug_t") -> str:
        """Name a temporary variable.

        :param prefix: start of the name.
        :return: C name, unique within the pass.
        """

    @abstractmethod
    def coerce(self, expr: Expr, ty: ScalarType) -> str:
        """Convert an expression to a type.

        :param expr: expression to convert.
        :param ty: type of the result.
        :return: C code of the converted expression.
        """


class TranslationContext(FunctionContext):
    """Context of a function translated for a program: its dialect and its
    primitives are those of the program.

    :param source: source of the function.
    :param scope: its variables and its arrays.
    :param program: program to which the function belongs.
    """

    def __init__(self, source: FunctionSource, scope: Scope, program: Program):
        """Start with the state of an empty pass, and without any return type."""
        self.source = source
        self.scope = scope
        self.program = program
        self.dialect = program.dialect
        self.registry = program.registry
        self.state = InferencePass()
        self.invariant_names = frozenset()
        self.return_type = None
        self._return_weak = False

    @property
    def default_float(self) -> ScalarType:
        """Read from the dialect."""
        return self.dialect.default_float

    @property
    def writer(self) -> CodeWriter:
        """Read from the state of the pass."""
        return self.state.writer

    def start_pass(self) -> None:
        """Replace the state: only the parameters are assigned at the start."""
        self.state = InferencePass(assigned=set(self.source.param_names))
        self.scope.start_pass()

    def assign(self, name: str, ty: ScalarType, weak: bool) -> ScalarType:
        """Record the assignment in the scope, then in the state of the pass."""
        if self.scope.assign(name, ty, weak):
            self.mark_changed()
        self.state.assigned.add(name)
        return self.scope.type_of(name)

    def check_defined(self, name: str, node: ast.AST) -> None:
        """Accept any variable in a loop, without looking for its assignment."""
        if name not in self.state.assigned and self.state.loop_depth == 0:
            raise self.error(f"variable '{name}' used before being defined", node)

    def mark_changed(self) -> None:
        """Note it in the state of the pass."""
        self.state.changed = True

    def merge_return(self, expr: Expr) -> ScalarType:
        """Ask for one more pass if the type or its weakness changes."""
        if self.return_type is None:
            merged = (expr.ty, expr.weak)
        else:
            merged = unify((self.return_type, self._return_weak), (expr.ty, expr.weak),
                           self.default_float)
        if merged != (self.return_type, self._return_weak):
            self.return_type, self._return_weak = merged
            self.mark_changed()
        return merged[0]

    def note_untyped_read(self) -> None:
        """Do the same as for a changed type."""
        self.mark_changed()

    def error(self, message: str, node: Optional[ast.AST] = None) -> TranslationError:
        """Ask the source, which knows the position of its nodes."""
        return self.source.error(message, node)

    def require_kernel(self, feature: str, node: ast.AST) -> None:
        """Rely on :attr:`is_kernel`."""
        if not self.is_kernel:
            raise self.error(f"{feature} can only be used in the kernel itself, "
                             "not in a device function", node)

    def require_helper(self, name: str, code: str) -> str:
        """Also note that this function needs the helper."""
        self.program.add_helper(name, code)
        if name not in self.state.helpers:
            self.state.helpers.append(name)
        return name

    def declare(self, line: str) -> None:
        """Note the declaration in the state of the pass."""
        self.state.declarations.append(line)

    def temporary(self, prefix: str = "_ug_t") -> str:
        """Use the names of the pass."""
        return self.state.names.unique(prefix)

    def coerce(self, expr: Expr, ty: ScalarType) -> str:
        """Convert with the types of the dialect."""
        return coerce(expr, ty, self.dialect)


class KernelContext(TranslationContext):
    """Context of the kernel itself."""

    @property
    def is_kernel(self) -> bool:
        """Always true."""
        return True


class DeviceFunctionContext(TranslationContext):
    """Context of a device function, called by the kernel or by another device function."""

    @property
    def is_kernel(self) -> bool:
        """Always false."""
        return False
