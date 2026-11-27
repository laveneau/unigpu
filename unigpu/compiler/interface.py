"""Binary interface (ABI) between the generated code and the drivers.

The translator describes each C parameter of the kernel with a
:class:`ParamSlot`. The OpenCL and Metal drivers go through this description
to pass the arguments: the calling convention is defined in one place only.
"""

from __future__ import annotations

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


@dataclass(frozen=True)
class KernelParameter:
    """C parameter of a kernel, as the translator produces it.

    :ivar arg_index: position of the original Python argument (``-1`` if none).
    :ivar dim: dimension number for a :attr:`SlotKind.SHAPE`.
    """

    kind: SlotKind
    cname: str
    ty: Union[ScalarType, ArrayType, None] = None
    arg_index: int = -1
    dim: int = 0


@dataclass(frozen=True)
class ParamSlot:
    """What a driver must provide for a parameter of the kernel.

    :ivar binding: argument index (OpenCL) or buffer/threadgroup index (Metal).
    :ivar dtype: NumPy type of the value passed for a scalar.
    """

    kind: SlotKind
    binding: int
    arg_index: int = -1
    dim: int = 0
    dtype: Optional[np.dtype] = None


@dataclass(frozen=True)
class KernelInterface:
    """C declarations of the parameters, description of the slots and prologue of the kernel."""

    declarations: Tuple[str, ...]
    slots: Tuple[ParamSlot, ...]
    prologue: Tuple[str, ...]


@dataclass(frozen=True)
class TranslatedProgram:
    """Result of a translation: complete source, kernel name and ABI."""

    source: str
    kernel_name: str
    slots: Tuple[ParamSlot, ...]
    argtypes: Tuple[Union[ScalarType, ArrayType], ...]

    def __str__(self) -> str:
        return self.source


class Translator(Protocol):
    """Translation of a kernel for argument types, in a dialect (:func:`unigpu.compiler.translate`).

    :raises TranslationError: if the kernel leaves the supported subset.
    """

    def __call__(self, py_func: Callable[..., Any],
                 argtypes: Sequence[Union[ScalarType, ArrayType]],
                 dialect: Dialect) -> TranslatedProgram:
        """Program of ``py_func``."""
