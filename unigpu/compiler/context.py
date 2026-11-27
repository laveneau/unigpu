"""Context shared by the components that translate a function."""

from __future__ import annotations

import ast
import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, FrozenSet, List, Optional, Set

from ..errors import TranslationError
from .coerce import coerce
from .dialects.base import Dialect
from .naming import UniqueNames
from .scope import Scope
from .source import FunctionSource
from .types import ScalarType, unify
from .values import Expr
from .writer import CodeWriter

if TYPE_CHECKING:  # pragma: no cover
    from .function import TranslatedFunction
    from .intrinsics.registry import IntrinsicRegistry
    from .program import Program


class FunctionRole(enum.Enum):
    """Role of a translated function."""

    KERNEL = "kernel"
    DEVICE = "device function"


@dataclass
class PassState:
    """State of a translation pass (recreated at each inference pass)."""

    writer: CodeWriter = field(default_factory=CodeWriter)
    declarations: List[str] = field(default_factory=list)
    helpers: List[str] = field(default_factory=list)
    callees: List[TranslatedFunction] = field(default_factory=list)
    names: UniqueNames = field(default_factory=UniqueNames)
    changed: bool = False
    binding_hint: Optional[str] = None
    uses_dynamic_shared: bool = False
    uses_sync_counter: bool = False
    #: Variables already assigned (in textual order) and loop depth.
    assigned: Set[str] = field(default_factory=set)
    loop_depth: int = 0


class FunctionContext:
    """Common services for translating a function (kernel or device function).

    Groups the source, the dialect, the symbol table, the program being
    built and the state of the current pass.
    """

    source: FunctionSource
    dialect: Dialect
    program: Program
    registry: IntrinsicRegistry
    role: FunctionRole
    scope: Scope
    state: PassState
    #: C names never modified by the function (dimensions, parameters never reassigned).
    invariant_names: FrozenSet[str]
    #: Inferred return type (device functions); persists between passes.
    return_type: Optional[ScalarType]

    def __init__(self, source: FunctionSource, dialect: Dialect, *, program: Program,
                 registry: IntrinsicRegistry, role: FunctionRole, scope: Scope):
        self.source = source
        self.dialect = dialect
        self.program = program
        self.registry = registry
        self.role = role
        self.scope = scope
        self.state = PassState()
        self.invariant_names = frozenset()
        self.return_type = None
        self._return_weak = False

    # -- passes --------------------------------------------------------------------
    def start_pass(self) -> None:
        """Start a new inference pass."""
        self.state = PassState(assigned=set(self.source.param_names))
        self.scope.start_pass()

    def mark_assigned(self, name: str) -> None:
        """Note that a value has just been assigned to ``name``."""
        self.state.assigned.add(name)

    def check_defined(self, name: str, node: ast.AST) -> None:
        """Check that a variable is assigned before it is read (as in Python).

        In a loop, reading a value assigned further down (at the previous
        iteration) is allowed.

        :raises TranslationError: otherwise.
        """
        if name not in self.state.assigned and self.state.loop_depth == 0:
            raise self.error(f"variable '{name}' used before being defined", node)

    def mark_changed(self) -> None:
        """Report that a type has changed: one more pass will be needed."""
        self.state.changed = True

    def merge_return(self, expr: Expr) -> ScalarType:
        """Unify the return type with that of ``expr`` and return it."""
        if self.return_type is None:
            self.return_type, self._return_weak = expr.ty, expr.weak
            self.mark_changed()
            return self.return_type
        merged = unify(self.return_type, self._return_weak, expr.ty, expr.weak,
                       self.default_float)
        if merged != (self.return_type, self._return_weak):
            self.return_type, self._return_weak = merged
            self.mark_changed()
        return self.return_type

    def note_untyped_read(self) -> None:
        """A variable not typed yet has been read: one more pass will be needed."""
        self.mark_changed()

    # -- shortcuts -----------------------------------------------------------------
    @property
    def is_kernel(self) -> bool:
        return self.role is FunctionRole.KERNEL

    @property
    def default_float(self) -> ScalarType:
        return self.dialect.default_float

    @property
    def writer(self) -> CodeWriter:
        return self.state.writer

    def error(self, message: str, node: Optional[ast.AST] = None) -> TranslationError:
        """Translation error located on a node."""
        return self.source.error(message, node)

    def require_kernel(self, feature: str, node: ast.AST) -> None:
        """Check that a kernel is being translated (and not a device function).

        :raises TranslationError: otherwise.
        """
        if not self.is_kernel:
            raise self.error(f"{feature} can only be used in the kernel itself, "
                             "not in a device function", node)

    def require_helper(self, name: str, code: str) -> str:
        """Add a helper function to the program (once) and return its name."""
        self.program.add_helper(name, code)
        if name not in self.state.helpers:
            self.state.helpers.append(name)
        return name

    def declare(self, line: str) -> None:
        """Add a declaration at the top of the function (shared/local arrays)."""
        self.state.declarations.append(line)

    def temporary(self, prefix: str = "_ug_t") -> str:
        """Temporary variable name, unique within the pass."""
        return self.state.names.unique(prefix)

    def coerce(self, expr: Expr, ty: ScalarType) -> str:
        """C code of ``expr`` converted to the type ``ty``."""
        return coerce(expr, ty, self.dialect)
