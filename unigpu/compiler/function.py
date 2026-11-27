"""Translation of a function (kernel or device function) by inference passes.

The types of local variables are only known after going through the body of
the function (``s = 0`` then ``s += a[i]`` makes ``s`` a float). The
function is therefore translated several times, until no type changes any
more (fixed point); only the last pass produces the code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Tuple, Type, Union

from ..errors import TranslationError
from . import types as T
from .context import (DeviceFunctionContext, FunctionContext, FunctionRole, KernelContext,
                      TranslationContext)
from .dialects.base import DYNAMIC_SHARED, DYNAMIC_SHARED_BYTES, Dialect
from .interface import KernelInterface, KernelParameter, SlotKind
from .naming import c_identifier
from .scope import SymbolTable
from .source import ParsedSource
from .values import CExpression, PointerArray

if TYPE_CHECKING:  # pragma: no cover
    from .program import Program
    from .translators import PassTranslators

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


@dataclass(frozen=True)
class FunctionSpec:
    """Function to translate: a Python function, for parameter types, in a role,
    under a C name."""

    py_func: Callable[..., Any]
    param_types: Tuple[ParamType, ...]
    role: FunctionRole
    cname: str


class FunctionTranslation(ABC):
    """Translation of a function of the program."""

    @abstractmethod
    def translate(self) -> TranslatedFunction:
        """Translate the function.

        :raises TranslationError: if it leaves the supported subset.
        """


class FunctionTranslations(ABC):
    """Creation of the translation of each function of a program."""

    @abstractmethod
    def __call__(self, program: Program, spec: FunctionSpec) -> FunctionTranslation:
        """Translation of the function ``spec`` for ``program``."""


class FunctionTranslatorFactory(FunctionTranslations):
    """Translator of each function, with its source, its scope and the context of its role.

    :param translators: translators of the body of a function, for each pass.
    """

    #: Realization of the context of each role.
    CONTEXTS: ClassVar[Dict[FunctionRole, Type[TranslationContext]]] = {
        FunctionRole.KERNEL: KernelContext, FunctionRole.DEVICE: DeviceFunctionContext}

    def __init__(self, translators: PassTranslators):
        self.translators = translators

    def __call__(self, program: Program, spec: FunctionSpec) -> FunctionTranslation:
        scope = SymbolTable(program.dialect.default_float)
        ctx = self.CONTEXTS[spec.role](ParsedSource(spec.py_func), scope, program)
        return FunctionTranslator(spec, ctx, self.translators)


class FunctionTranslator(FunctionTranslation):
    """Translate a Python function for given parameter types, by inference passes."""

    def __init__(self, spec: FunctionSpec, ctx: FunctionContext, translators: PassTranslators):
        self.spec = spec
        self.ctx = ctx
        self.translators = translators

    def translate(self) -> TranslatedFunction:
        """Translate the function (passes until the types reach a fixed point).

        :raises TranslationError: if the arguments do not match the parameters, if a
            variable is read before being defined or if the inference does not converge.
        """
        self._check_parameter_types()
        self.ctx.invariant_names = self._declare_parameters()
        for _ in range(MAX_PASSES):
            self._run_pass()
            if not self.ctx.state.changed:
                return self._result()
        # Safeguard: types can only widen, so the loop always converges.
        raise self.ctx.error("type inference does not converge",
                             self.ctx.source.tree)  # pragma: no cover

    def _check_parameter_types(self) -> None:
        source, dialect = self.ctx.source, self.ctx.dialect
        if len(source.param_names) != len(self.spec.param_types):
            raise TranslationError(
                f"{source.name}() expects {len(source.param_names)} argument(s), "
                f"{len(self.spec.param_types)} given")
        for name, ty in zip(source.param_names, self.spec.param_types):
            scalar = ty.dtype if isinstance(ty, T.ArrayType) else ty
            if scalar == T.FLOAT64 and not dialect.supports_float64:
                raise source.error(
                    f"argument '{name}' is float64, which the {dialect.name} backend "
                    "does not support: convert it to float32", source.tree)

    def _declare_parameters(self) -> frozenset:
        invariant = {DYNAMIC_SHARED_BYTES}
        source, scope = self.ctx.source, self.ctx.scope
        for name, ty in zip(source.param_names, self.spec.param_types):
            cname = c_identifier(name)
            if isinstance(ty, T.ArrayType):
                extents = tuple(CExpression(shape_name(cname, d), T.INT32) for d in range(ty.ndim))
                scope.declare_array_parameter(name, PointerArray(cname, ty, extents))
                invariant.update(e.code for e in extents)
            else:
                scope.declare_scalar_parameter(name, ty)
                if name not in source.assigned_names:
                    invariant.add(cname)
        return frozenset(invariant)

    def _run_pass(self) -> None:
        self.ctx.start_pass()
        self.translators(self.ctx).body(self.ctx.source.body)

    def _result(self) -> TranslatedFunction:
        state, spec = self.ctx.state, self.spec
        return TranslatedFunction(
            role=spec.role, cname=spec.cname, param_names=self.ctx.source.param_names,
            param_types=spec.param_types, return_type=self.ctx.return_type,
            body=state.writer.lines, declarations=list(state.declarations),
            local_variables=[(n, v.ty) for n, v in self.ctx.scope.local_variables()],
            helpers=list(state.helpers), callees=list(state.callees),
            uses_dynamic_shared=state.uses_dynamic_shared,
            uses_sync_counter=state.uses_sync_counter)
