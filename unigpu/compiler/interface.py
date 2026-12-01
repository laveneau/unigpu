"""Binary interface (ABI) between the generated code and the drivers.

The translator describes each C parameter of the kernel with a
:class:`ParamSlot`. The OpenCL and Metal drivers go through this description
to pass the arguments: the calling convention is defined in one place only.
"""

from __future__ import annotations

from abc import ABC
import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from .types import ArrayType, ScalarType

if TYPE_CHECKING:  # pragma: no cover
    from .dialects.base import Dialect


class SlotKind(enum.Enum):
    """Kind of a C parameter of the kernel."""

    BUFFER = "buffer"                            # pointer to a global array
    SHAPE = "shape"                              # one dimension of an array (int32)
    SCALAR = "scalar"                            # scalar argument
    DYNAMIC_SHARED = "dynamic_shared"            # dynamic shared memory
    DYNAMIC_SHARED_SIZE = "dynamic_shared_size"  # its size in bytes (int32)


class KernelParameter(ABC):
    """C parameter of a kernel, as the translator produces it.

    :ivar arg_index: position of the original Python argument (``-1`` if none).
    :ivar dim: dimension number for a :attr:`SlotKind.SHAPE`.
    """

    kind: SlotKind
    cname: str
    ty: Union[ScalarType, ArrayType, None]
    arg_index: int
    dim: int

    @property
    def scalar_type(self) -> ScalarType:
        """Type of a scalar parameter (a scalar, a dimension, a size).

        :raises TypeError: if the parameter is not a scalar.
        """
        if not isinstance(self.ty, ScalarType):
            raise TypeError(f"{self.cname} is not a scalar parameter")
        return self.ty

    @property
    def array_type(self) -> ArrayType:
        """Type of an array parameter.

        :raises TypeError: if the parameter is not an array.
        """
        if not isinstance(self.ty, ArrayType):
            raise TypeError(f"{self.cname} is not an array parameter")
        return self.ty


@dataclass(frozen=True)
class CParameter(KernelParameter):
    """C parameter of the generated kernel."""

    kind: SlotKind
    cname: str
    ty: Union[ScalarType, ArrayType, None] = None
    arg_index: int = -1
    dim: int = 0


class ParamSlot(ABC):
    """What a driver must provide for a parameter of the kernel.

    :ivar binding: argument index (OpenCL) or buffer/threadgroup index (Metal).
    :ivar dtype: NumPy type of the value passed for a scalar.
    """

    kind: SlotKind
    binding: int
    arg_index: int
    dim: int
    dtype: Optional[np.dtype]


@dataclass(frozen=True)
class DriverSlot(ParamSlot):
    """Slot that a driver fills when it launches the kernel."""

    kind: SlotKind
    binding: int
    arg_index: int = -1
    dim: int = 0
    dtype: Optional[np.dtype] = None


class KernelInterface(ABC):
    """C declarations of the parameters, description of the slots and prologue of the kernel."""

    declarations: Tuple[str, ...]
    slots: Tuple[ParamSlot, ...]
    prologue: Tuple[str, ...]


@dataclass(frozen=True)
class ParameterLayout(KernelInterface):
    """Parameters of a kernel laid out for a dialect."""

    declarations: Tuple[str, ...]
    slots: Tuple[ParamSlot, ...]
    prologue: Tuple[str, ...]


class TranslatedProgram(ABC):
    """Result of a translation: complete source, kernel name and ABI.

    :ivar build_options: options that the source adds to those of its compiler.
    """

    source: str
    kernel_name: str
    slots: Tuple[ParamSlot, ...]
    argtypes: Tuple[Union[ScalarType, ArrayType], ...]
    build_options: Tuple[str, ...]


@dataclass(frozen=True)
class ProgramSource(TranslatedProgram):
    """Source of a program, ready to be compiled by a driver."""

    source: str
    kernel_name: str
    slots: Tuple[ParamSlot, ...]
    argtypes: Tuple[Union[ScalarType, ArrayType], ...]
    build_options: Tuple[str, ...] = ()

    def __str__(self) -> str:
        """Show the program.

        :return: its source.
        """
        return self.source


class Translator(Protocol):
    """Translation of a kernel for argument types, in a dialect (:func:`unigpu.compiler.translate`).

    :raises TranslationError: if the kernel leaves the supported subset.
    """

    def __call__(self, py_func: Callable[..., Any],
                 argtypes: Sequence[Union[ScalarType, ArrayType]],
                 dialect: Dialect) -> TranslatedProgram:
        """Translate a kernel.

        :param py_func: Python function of the kernel.
        :param argtypes: type of each argument.
        :param dialect: target language.
        :return: complete program.
        """
