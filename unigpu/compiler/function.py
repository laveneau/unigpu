"""Translation of a function (kernel or device function) by inference passes.

The types of local variables are only known after going through the body of
the function (``s = 0`` then ``s += a[i]`` makes ``s`` a float). The
function is therefore translated several times, until no type changes any
more (fixed point); only the last pass produces the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, List, Sequence, Tuple, Union

from ..errors import TranslationError
from . import types as T
from .context import FunctionContext, FunctionRole
from .dialects.base import DYNAMIC_SHARED, DYNAMIC_SHARED_BYTES, Dialect
from .expressions import ExpressionTranslator
from .interface import KernelInterface, KernelParameter, SlotKind
from .naming import c_identifier
from .operators import OperatorLowering
from .scope import Scope
from .source import FunctionSource
from .statements import StatementTranslator
from .values import ArrayValue, Expr

if TYPE_CHECKING:  # pragma: no cover
    from .intrinsics.registry import IntrinsicRegistry
    from .program import ProgramBuilder

ParamType = Union[T.ScalarType, T.ArrayType]

#: Maximum number of inference passes before giving up.
MAX_PASSES = 32


def shape_name(array_cname: str, dim: int) -> str:
    """C name of the parameter holding the dimension ``dim`` of an array."""
    return f"{array_cname}__shape{dim}"


@dataclass
class TranslatedFunction:
    """Translated function, ready to be assembled into a program."""

    role: FunctionRole
    cname: str
    param_names: Tuple[str, ...]
    param_types: Tuple[ParamType, ...]
    return_type: Union[T.ScalarType, None]
    body: List[str]
    declarations: List[str]
    local_variables: List[Tuple[str, T.ScalarType]]
    helpers: List[str]
    callees: List[TranslatedFunction] = field(default_factory=list)
    uses_dynamic_shared: bool = False
    uses_sync_counter: bool = False

    def kernel_parameters(self) -> List[KernelParameter]:
        """C parameters of the kernel, in ABI order."""
        params: List[KernelParameter] = []
        for index, (name, ty) in enumerate(zip(self.param_names, self.param_types)):
            cname = c_identifier(name)
            if isinstance(ty, T.ArrayType):
                params.append(KernelParameter(SlotKind.BUFFER, cname, ty, index))
                params.extend(KernelParameter(SlotKind.SHAPE, shape_name(cname, d), T.INT32,
                                              index, d) for d in range(ty.ndim))
            else:
                params.append(KernelParameter(SlotKind.SCALAR, cname, ty, index))
        if self.uses_dynamic_shared:
            params.append(KernelParameter(SlotKind.DYNAMIC_SHARED, DYNAMIC_SHARED))
            params.append(KernelParameter(SlotKind.DYNAMIC_SHARED_SIZE, DYNAMIC_SHARED_BYTES,
                                          T.INT32))
        return params

    def render(self, dialect: Dialect, interface: Union[KernelInterface, None] = None) -> str:
        """Complete C code of the function (signature, declarations, body)."""
        if self.role is FunctionRole.KERNEL:
            interface = interface or dialect.kernel_interface(self.kernel_parameters())
            signature = dialect.kernel_signature(self.cname, interface.declarations)
            prologue = list(interface.prologue)
            if self.uses_sync_counter:
                prologue.append(dialect.sync_counter_declaration())
        else:
            signature = dialect.device_signature(
                "void" if self.return_type is None else dialect.ctype(self.return_type),
                self.cname, self._device_declarations(dialect))
            prologue = []
        lines = [signature + " {"]
        lines += ["    " + line for line in prologue + self.declarations]
        lines += [f"    {dialect.ctype(ty)} {c_identifier(name)};"
                  for name, ty in self.local_variables]
        lines += self.body
        lines.append("}")
        return "\n".join(lines)

    def _device_declarations(self, dialect: Dialect) -> List[str]:
        declarations: List[str] = []
        for name, ty in zip(self.param_names, self.param_types):
            cname = c_identifier(name)
            if isinstance(ty, T.ArrayType):
                declarations.append(f"{dialect.pointer_type(ty)} {cname}")
                declarations.extend(f"int {shape_name(cname, d)}" for d in range(ty.ndim))
            else:
                declarations.append(f"{dialect.ctype(ty)} {cname}")
        return declarations + dialect.device_geometry_parameters()


class FunctionTranslator:
    """Translate a Python function for given parameter types."""

    def __init__(self, program: ProgramBuilder, py_func: Callable[..., Any], *,
                 param_types: Sequence[ParamType], role: FunctionRole, cname: str,
                 registry: IntrinsicRegistry):
        self.source = FunctionSource(py_func)
        if len(self.source.param_names) != len(param_types):
            raise TranslationError(
                f"{self.source.name}() expects {len(self.source.param_names)} argument(s), "
                f"{len(param_types)} given")
        self.param_types = tuple(param_types)
        self.role = role
        self.cname = cname
        self.dialect = program.dialect
        self._check_parameter_types()
        scope = Scope(self.dialect.default_float)
        self.ctx = FunctionContext(self.source, self.dialect, program=program, registry=registry,
                                   role=role, scope=scope)
        self.ctx.invariant_names = self._declare_parameters(scope)

    def _check_parameter_types(self) -> None:
        for name, ty in zip(self.source.param_names, self.param_types):
            scalar = ty.dtype if isinstance(ty, T.ArrayType) else ty
            if scalar == T.FLOAT64 and not self.dialect.supports_float64:
                raise self.source.error(
                    f"argument '{name}' is float64, which the {self.dialect.name} backend "
                    "does not support: convert it to float32", self.source.tree)

    def _declare_parameters(self, scope: Scope) -> frozenset:
        invariant = {DYNAMIC_SHARED_BYTES}
        for name, ty in zip(self.source.param_names, self.param_types):
            cname = c_identifier(name)
            if isinstance(ty, T.ArrayType):
                extents = tuple(Expr(shape_name(cname, d), T.INT32) for d in range(ty.ndim))
                scope.declare_array_parameter(name, ArrayValue(cname, ty, extents))
                invariant.update(e.code for e in extents)
            else:
                scope.declare_scalar_parameter(name, ty)
                if name not in self.source.assigned_names:
                    invariant.add(cname)
        return frozenset(invariant)

    def translate(self) -> TranslatedFunction:
        """Translate the function (passes until the types reach a fixed point).

        :raises TranslationError: if a variable is read before being defined or if
            the inference does not converge.
        """
        for _ in range(MAX_PASSES):
            self._run_pass()
            state = self.ctx.state
            if not state.changed:
                return self._result()
        # Safeguard: types can only widen, so the loop always converges.
        raise self.ctx.error("type inference does not converge",
                             self.source.tree)  # pragma: no cover

    def _run_pass(self) -> None:
        self.ctx.start_pass()
        operators = OperatorLowering(self.ctx)
        expressions = ExpressionTranslator(self.ctx, operators)
        StatementTranslator(self.ctx, expressions, operators).body(self.source.body)

    def _result(self) -> TranslatedFunction:
        state = self.ctx.state
        return TranslatedFunction(
            role=self.role, cname=self.cname, param_names=self.source.param_names,
            param_types=self.param_types, return_type=self.ctx.return_type,
            body=state.writer.lines, declarations=list(state.declarations),
            local_variables=[(n, v.ty) for n, v in self.ctx.scope.local_variables()],
            helpers=list(state.helpers), callees=list(state.callees),
            uses_dynamic_shared=state.uses_dynamic_shared,
            uses_sync_counter=state.uses_sync_counter)
