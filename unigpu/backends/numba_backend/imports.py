"""Import of numba's packages (numba-cuda, numba-hip), with the reasons of a failure."""

from __future__ import annotations

from ...core.provider import BackendUnavailableError


def import_numba_cuda():
    """Import ``numba.cuda`` (NVIDIA's numba-cuda package).

    :return: the module.
    :raises BackendUnavailableError: if numba-cuda or the CUDA libraries are missing.
    """
    try:
        from numba import cuda
    except ImportError:
        raise BackendUnavailableError("numba-cuda is not installed "
                                      "(pip install \"numba-cuda[cu12]\")") from None
    except Exception as error:
        raise BackendUnavailableError(f"CUDA unusable: {_explain(error)}") from None
    return cuda


def import_numba_hip():
    """Import ``numba.hip`` (AMD's numba-hip package).

    :return: the module.
    :raises BackendUnavailableError: if numba-hip or ROCm are missing.
    """
    try:
        from numba import hip
    except ImportError:
        raise BackendUnavailableError("numba-hip is not installed (pip install numba-hip, "
                                      "on a machine where ROCm is installed)") from None
    except Exception as error:
        raise BackendUnavailableError(f"ROCm unusable: {_explain(error)}") from None
    return hip


#: Removed NumPy functions that numba-cuda 0.30 still depends on.
_REMOVED_NUMPY_FUNCTIONS = ("row_stack",)


def _explain(error: Exception) -> str:
    """Explain why a package cannot be imported.

    :param error: error of the import.
    :return: its message, with the solution for the known incompatibilities.
    """
    message = str(error)
    if isinstance(error, AttributeError) and any(f in message for f in _REMOVED_NUMPY_FUNCTIONS):
        return (f"{message} — numba-cuda is not compatible with this NumPy version: "
                "install \"numpy<2.5\"")
    return message
