"""Translation of a function (kernel or device function) by inference passes.

The types of local variables are only known after going through the body of
the function (``s = 0`` then ``s += a[i]`` makes ``s`` a float). The
function is therefore translated several times, until no type changes any
more (fixed point); only the last pass produces the code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Tuple, Type

from ..errors import TranslationError
from . import types as T
from .context import (DeviceFunctionContext, FunctionContext, FunctionRole, KernelContext,
                      TranslationContext)
from .dialects.names import DYNAMIC_SHARED_BYTES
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

        :return: its code, ready to be assembled.
        :raises TranslationError: if it leaves the supported subset.
        """


class FunctionTranslations(ABC):
    """Creation of the translation of each function of a program."""

    @abstractmethod
    def __call__(self, program: Program, spec: FunctionSpec) -> FunctionTranslation:
        """Create the translation of a function.

        :param program: program to which the function belongs.
        :param spec: function to translate.
        :return: its translation, not done yet.
        :raises TranslationError: if the source of the function cannot be read, or if its
            parameters are not supported.
        """


class FunctionTranslatorFactory(FunctionTranslations):
    """Translator of each function, with its source, its scope and the context of its role.

    :param translators: translators of the body of a function, for each pass.
    """

    #: Realization of the context of each role.
    CONTEXTS: ClassVar[Dict[FunctionRole, Type[TranslationContext]]] = {
        FunctionRole.KERNEL: KernelContext, FunctionRole.DEVICE: DeviceFunctionContext}

    def __init__(self, translators: PassTranslators):
        """Keep the creation of the translators."""
        self.translators = translators

    def __call__(self, program: Program, spec: FunctionSpec) -> FunctionTranslation:
        """Read the source, then create a scope and the context of the role."""
        scope = SymbolTable(program.dialect.default_float)
        ctx = self.CONTEXTS[spec.role](ParsedSource(spec.py_func), scope, program)
        return FunctionTranslator(spec, ctx, self.translators)


class FunctionTranslator(FunctionTranslation):
    """Translate a Python function for given parameter types, by inference passes.

    :param spec: function to translate.
    :param ctx: its context.
    :param translators: translators of its body, for each pass.
    """

    CODES: ClassVar[Dict[FunctionRole, Type[FunctionCode]]] = {
        FunctionRole.KERNEL: KernelCode, FunctionRole.DEVICE: DeviceFunctionCode}

    def __init__(self, spec: FunctionSpec, ctx: FunctionContext, translators: PassTranslators):
        """Keep the collaborators; nothing is translated yet."""
        self.spec = spec
        self.ctx = ctx
        self.translators = translators

    def translate(self) -> TranslatedFunction:
        """Translate the function (passes until the types reach a fixed point).

        :return: code of the last pass.
        :raises TranslationError: if the arguments do not match the parameters, if a variable is
            read before being defined, if the function leaves the supported subset or if the
            inference does not converge.
        """
        self._check_parameter_types()
        self.ctx.invariant_names = self._declare_parameters()
        for _ in range(MAX_PASSES):
            self._run_pass()
            if not self.ctx.state.changed:
                return self._result()
        # Safeguard: types can only widen, so the loop always converges.
        raise self.ctx.error("type inference does not converge",
                             self.ctx.source.tree)

    def _check_parameter_types(self) -> None:
        """Check the types given for the parameters.

        :raises TranslationError: if there are not as many types as parameters, or if the dialect
            does not support one of them.
        """
        source = self.ctx.source
        if len(source.param_names) != len(self.spec.param_types):
            raise TranslationError(
                f"{source.name}() expects {len(source.param_names)} argument(s), "
                f"{len(self.spec.param_types)} given")
        for name, ty in zip(source.param_names, self.spec.param_types):
            self._check_supported(name, ty)

    def _check_supported(self, name: str, ty: ParamType) -> None:
        """Check that the dialect has ``float64`` if a parameter needs it.

        :param name: name of the parameter, for the message.
        :param ty: its type.
        :raises TranslationError: if the parameter is a ``float64`` that the dialect lacks.
        """
        source, dialect = self.ctx.source, self.ctx.dialect
        scalar = ty.dtype if isinstance(ty, T.ArrayType) else ty
        if scalar == T.FLOAT64 and not dialect.supports_float64:
            raise source.error(
                f"argument '{name}' is float64, which the {dialect.name} backend "
                "does not support: convert it to float32", source.tree)

    def _declare_parameters(self) -> frozenset:
        """Declare the parameters in the scope.

        :return: C names that the function never modifies, as
            :attr:`FunctionContext.invariant_names`.
        """
        invariant = {DYNAMIC_SHARED_BYTES}
        for name, ty in zip(self.ctx.source.param_names, self.spec.param_types):
            invariant.update(self._declare_parameter(name, ty))
        return frozenset(invariant)

    def _declare_parameter(self, name: str, ty: ParamType) -> List[str]:
        """Declare a parameter; its dimensions follow an array.

        :param name: name of the parameter.
        :param ty: its type.
        :return: the C names of its values that never change.
        """
        cname, scope = c_identifier(name), self.ctx.scope
        if isinstance(ty, T.ArrayType):
            extents = tuple(CExpression(shape_name(cname, d), T.INT32) for d in range(ty.ndim))
            scope.declare_array_parameter(name, PointerArray(cname, ty, extents))
            return [e.code for e in extents]
        scope.declare_scalar_parameter(name, ty)
        return [] if name in self.ctx.source.assigned_names else [cname]

    def _run_pass(self) -> None:
        """Translate the body once, with the types known so far."""
        self.ctx.start_pass()
        self.translators(self.ctx).body(self.ctx.source.body)

    def _result(self) -> TranslatedFunction:
        """Gather the code of the last pass, for the role of the function.

        :return: the translated function.
        """
        state, spec = self.ctx.state, self.spec
        return self.CODES[spec.role](
            cname=spec.cname, param_names=self.ctx.source.param_names,
            param_types=spec.param_types, return_type=self.ctx.return_type,
            body=state.writer.lines, declarations=list(state.declarations),
            local_variables=[(n, v.ty) for n, v in self.ctx.scope.local_variables()],
            helpers=list(state.helpers), callees=list(state.callees),
            uses_dynamic_shared=state.uses_dynamic_shared,
            uses_sync_counter=state.uses_sync_counter, uses_warps=state.uses_warps)
