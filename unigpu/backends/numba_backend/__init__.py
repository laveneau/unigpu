"""CUDA (numba-cuda) and ROCm/HIP (numba-hip) backends.

No translator here: the API of unigpu kernels *is* that of ``numba.cuda``.
:class:`KernelRebinder` recreates the Python function of the kernel,
replacing the ``unigpu`` module by ``numba.cuda`` (or ``numba.hip``) in its
global variables, then hands it to numba's compiler. Since numba-hip
reproduces numba-cuda's API, both backends share all the code of this
package; only the numba module differs (dependency injection).
"""

from .discovery import (
    DEFAULT_BLOCK_DIMS, DEFAULT_MAX_THREADS, DEFAULT_SHARED_MEMORY, NumbaDevice, NumbaPlatform,
    NumbaProvider, cuda_provider, device_info, hip_provider,
)
from .driver import NumbaBuffer, NumbaDriver, NumbaEvent, NumbaStream
from .imports import import_numba_cuda, import_numba_hip
from .limitations import (
    CUDA_SIMULATOR_LIMITATIONS, HIP_LIMITATIONS, NO_LIMITATIONS, Limitations,
    uses_dynamic_shared,
)
from .rebinding import NUMBA_MODULE_NAME, KernelRebinder, NamespaceRewriter, rebinder_for
from .simulator import (
    SimulatorPrimitive, SimulatorScalarType, add_missing_types, is_cuda_simulator,
    patch_cuda_simulator,
)

__all__ = [
    "CUDA_SIMULATOR_LIMITATIONS", "DEFAULT_BLOCK_DIMS", "DEFAULT_MAX_THREADS",
    "DEFAULT_SHARED_MEMORY", "HIP_LIMITATIONS",
    "NO_LIMITATIONS", "NUMBA_MODULE_NAME", "KernelRebinder", "Limitations", "NamespaceRewriter",
    "NumbaBuffer", "NumbaDevice", "NumbaDriver", "NumbaEvent", "NumbaPlatform", "NumbaProvider",
    "NumbaStream", "SimulatorPrimitive", "SimulatorScalarType", "add_missing_types",
    "cuda_provider", "device_info", "hip_provider", "import_numba_cuda", "import_numba_hip",
    "is_cuda_simulator", "patch_cuda_simulator", "rebinder_for", "uses_dynamic_shared",
]
