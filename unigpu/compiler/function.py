"""Translation of a function (kernel or device function) by inference passes.

The types of local variables are only known after going through the body of
the function (``s = 0`` then ``s += a[i]`` makes ``s`` a float). The
function is therefore translated several times, until no type changes any
more (fixed point); only the last pass produces the code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, Tuple, Type

from ..errors import TranslationError
from . import types as T
from .context import (DeviceFunctionContext, FunctionContext, FunctionRole, KernelContext,
                      TranslationContext)
from .dialects.base import DYNAMIC_SHARED_BYTES
from .naming import c_identifier
from .scope import SymbolTable
from .source import ParsedSource
from .translated import (DeviceFunctionCode, FunctionCode, KernelCode, ParamType,
                         TranslatedFunction, shape_name)
from .values import CExpression, PointerArray

if TYPE_CHECKING:  # pragma: no cover
    from .program import Program
    from .translators import PassTranslators

#: Maximum number of inference passes before giving up.
MAX_PASSES = 32


class FunctionSpec(ABC):
    """Function to translate: a Python function, for parameter types, in a role,
    under a C name."""

    py_func: Callable[..., Any]
    param_types: Tuple[ParamType, ...]
    role: FunctionRole
    cname: str


@dataclass(frozen=True)
class FunctionRequest(FunctionSpec):
    """Request for the translation of a function."""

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

    CODES: ClassVar[Dict[FunctionRole, Type[FunctionCode]]] = {
        FunctionRole.KERNEL: KernelCode, FunctionRole.DEVICE: DeviceFunctionCode}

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
        return self.CODES[spec.role](
            cname=spec.cname, param_names=self.ctx.source.param_names,
            param_types=spec.param_types, return_type=self.ctx.return_type,
            body=state.writer.lines, declarations=list(state.declarations),
            local_variables=[(n, v.ty) for n, v in self.ctx.scope.local_variables()],
            helpers=list(state.helpers), callees=list(state.callees),
            uses_dynamic_shared=state.uses_dynamic_shared,
            uses_sync_counter=state.uses_sync_counter)
