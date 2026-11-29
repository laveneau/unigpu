"""Code of a translated function (kernel or device function), ready to be assembled."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

from . import types as T
from .dialects.base import Dialect
from .dialects.names import DYNAMIC_SHARED, DYNAMIC_SHARED_BYTES
from .interface import CParameter, KernelInterface, KernelParameter, SlotKind
from .naming import c_identifier

ParamType = Union[T.ScalarType, T.ArrayType]

#: Parameters of the dynamic shared memory: its view, then its size in bytes.
DYNAMIC_SHARED_PARAMETERS: Tuple[KernelParameter, ...] = (
    CParameter(SlotKind.DYNAMIC_SHARED, DYNAMIC_SHARED),
    CParameter(SlotKind.DYNAMIC_SHARED_SIZE, DYNAMIC_SHARED_BYTES, T.INT32))


def shape_name(array_cname: str, dim: int) -> str:
    """C name of the parameter holding the dimension ``dim`` of an array."""
    return f"{array_cname}__shape{dim}"


class TranslatedFunction(ABC):
    """Translated function, ready to be assembled into a program."""

    cname: str
    param_names: Tuple[str, ...]
    param_types: Tuple[ParamType, ...]
    return_type: Optional[T.ScalarType]
    body: List[str]
    declarations: List[str]
    local_variables: List[Tuple[str, T.ScalarType]]
    helpers: List[str]
    callees: List[TranslatedFunction]
    uses_dynamic_shared: bool
    uses_sync_counter: bool
    #: Does the function use the warps, or call one that does?
    uses_warps: bool

    @abstractmethod
    def kernel_parameters(self) -> List[KernelParameter]:
        """C parameters of the function seen as a kernel, in ABI order."""

    @abstractmethod
    def render(self, dialect: Dialect, interface: Optional[KernelInterface] = None) -> str:
        """Complete C code of the function (signature, declarations, body).

        :param interface: parameters of a kernel as the dialect lays them out
            (laid out again if omitted).
        """


@dataclass
class FunctionCode(TranslatedFunction):
    """Code of a function: what the kernel and the device functions share."""

    cname: str
    param_names: Tuple[str, ...]
    param_types: Tuple[ParamType, ...]
    return_type: Optional[T.ScalarType]
    body: List[str]
    declarations: List[str]
    local_variables: List[Tuple[str, T.ScalarType]]
    helpers: List[str]
    callees: List[TranslatedFunction] = field(default_factory=list)
    uses_dynamic_shared: bool = False
    uses_sync_counter: bool = False
    uses_warps: bool = False

    def kernel_parameters(self) -> List[KernelParameter]:
        params: List[KernelParameter] = []
        for index, (name, ty) in enumerate(zip(self.param_names, self.param_types)):
            params.extend(_parameters_of(index, c_identifier(name), ty))
        return params + list(DYNAMIC_SHARED_PARAMETERS if self.uses_dynamic_shared else ())

    def render(self, dialect: Dialect, interface: Optional[KernelInterface] = None) -> str:
        signature, prologue = self._header(dialect, interface)
        lines = [signature + " {"]
        lines += ["    " + line for line in prologue + self.declarations]
        lines += [f"    {dialect.ctype(ty)} {c_identifier(name)};"
                  for name, ty in self.local_variables]
        return "\n".join(lines + self.body + ["}"])

    @abstractmethod
    def _header(self, dialect: Dialect,
                interface: Optional[KernelInterface]) -> Tuple[str, List[str]]:
        """Signature and first lines of the function."""


def _parameters_of(index: int, cname: str, ty: ParamType) -> List[KernelParameter]:
    if not isinstance(ty, T.ArrayType):
        return [CParameter(SlotKind.SCALAR, cname, ty, index)]
    return [CParameter(SlotKind.BUFFER, cname, ty, index),
            *(CParameter(SlotKind.SHAPE, shape_name(cname, d), T.INT32, index, d)
              for d in range(ty.ndim))]


@dataclass
class KernelCode(FunctionCode):
    """Code of the kernel: its parameters follow the ABI of the dialect."""

    def _header(self, dialect: Dialect,
                interface: Optional[KernelInterface]) -> Tuple[str, List[str]]:
        interface = interface or dialect.kernel_interface(self.kernel_parameters())
        prologue = list(interface.prologue)
        if self.uses_sync_counter:
            prologue.append(dialect.sync_counter_declaration())
        warps = dialect.warps.kernel_parameters() if self.uses_warps else []
        return dialect.kernel_signature(self.cname, [*interface.declarations, *warps]), prologue


@dataclass
class DeviceFunctionCode(FunctionCode):
    """Code of a device function: it receives the dimensions and the geometry."""

    def _header(self, dialect: Dialect,
                interface: Optional[KernelInterface]) -> Tuple[str, List[str]]:
        result = "void" if self.return_type is None else dialect.ctype(self.return_type)
        return dialect.device_signature(result, self.cname, self._declarations(dialect)), []

    def _declarations(self, dialect: Dialect) -> List[str]:
        declarations: List[str] = []
        for name, ty in zip(self.param_names, self.param_types):
            cname = c_identifier(name)
            if isinstance(ty, T.ArrayType):
                declarations.append(f"{dialect.pointer_type(ty)} {cname}")
                declarations.extend(f"int {shape_name(cname, d)}" for d in range(ty.ndim))
            else:
                declarations.append(f"{dialect.ctype(ty)} {cname}")
        warps = dialect.warps.device_parameters() if self.uses_warps else []
        return declarations + dialect.device_geometry_parameters() + warps
