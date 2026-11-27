"""Shortcuts to translate small kernels in the compiler tests."""

from unigpu.compiler import translate
from unigpu.compiler import types as T
from unigpu.compiler.dialects import MetalDialect, OpenCLDialect


def A(dtype=T.FLOAT32, ndim=1, space=T.MemorySpace.GLOBAL):
    """Array type."""
    return T.ContiguousArrayType(dtype, ndim, space)


def opencl(kernel, *argtypes, fp64=True):
    """OpenCL C source of a kernel (Python function or Kernel)."""
    py_func = getattr(kernel, "py_func", kernel)
    dialect = OpenCLDialect(T.FLOAT64 if fp64 else T.FLOAT32, supports_float64=fp64)
    return translate(py_func, argtypes, dialect).source


def metal(kernel, *argtypes):
    """Metal source of a kernel."""
    return translate(getattr(kernel, "py_func", kernel), argtypes, MetalDialect()).source


def program(kernel, *argtypes, dialect=None):
    """Complete translated program (source, slots...)."""
    return translate(getattr(kernel, "py_func", kernel), argtypes,
                     dialect or OpenCLDialect(T.FLOAT64))
