"""Contract of the intrinsics: what the translator may expect of the translation of every
primitive call (Liskov substitution), checked on each registered primitive. A call that the
primitive does not accept, whatever its arguments, is a translation error showing where it is,
never another exception."""

import linecache
from itertools import count

import pytest

from unigpu.compiler import translate
from unigpu.compiler import types as T
from unigpu.compiler.dialects import MetalDialect, OpenCLDialect
from unigpu.compiler.intrinsics import (Intrinsic, IntrinsicRegistry, atomics, builtins,
                                        indexing, mathlib, memory, sync, warps)
from unigpu.errors import TranslationError


class Recording(IntrinsicRegistry):
    """Registry that keeps what each module registers."""

    def __init__(self):
        self.calls = []

    def register(self, obj, intrinsic):
        self.calls.append((obj, intrinsic))

    def register_attribute(self, obj, intrinsic):
        """The attributes are not calls."""

    def register_value(self, obj, intrinsic):
        """The values are not calls."""

    def value(self, obj):
        raise NotImplementedError

    def call(self, obj):
        raise NotImplementedError

    def attribute(self, obj):
        raise NotImplementedError


def registered():
    recording = Recording()
    for module in (indexing, sync, warps, memory, atomics, mathlib, builtins):
        module.register(recording)
    return recording.calls


REGISTERED = registered()
NAMES = [f"{getattr(obj, '__module__', '') or ''}.{getattr(obj, '__name__', repr(obj))}"
         for obj, _ in REGISTERED]

CALLS = ("f()", "f(a)", "f(x)", "f(x, x, x, x, x)", "f(a, x, y=x)", "f(*a)", "f(**a)",
         "y = f(x)", "y = f(a, x)", "y = f(x, x)[0]")
DIALECTS = {"opencl": OpenCLDialect(T.FLOAT64), "metal": MetalDialect()}
_KERNELS = count()


def kernel(call, primitive):
    """Kernel of the array ``a`` and the scalar ``x`` making ``call`` of ``f``."""
    filename = f"<intrinsic contract {next(_KERNELS)}>"
    source = f"def kernel(a, x):\n    {call}\n"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"f": primitive}
    exec(compile(source, filename, "exec"), namespace)
    return namespace["kernel"]


@pytest.mark.parametrize("obj, intrinsic", REGISTERED, ids=NAMES)
def test_every_primitive_is_translated_by_an_intrinsic(obj, intrinsic):
    assert isinstance(intrinsic, Intrinsic)


@pytest.mark.parametrize("dialect", DIALECTS.values(), ids=DIALECTS)
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("obj, intrinsic", REGISTERED, ids=NAMES)
def test_a_call_is_translated_or_is_a_translation_error_showing_where(obj, intrinsic, call,
                                                                     dialect):
    argtypes = (T.ContiguousArrayType(T.FLOAT32, 1, T.MemorySpace.GLOBAL), T.INT32)
    try:
        translate(kernel(call, obj), argtypes, dialect)
    except TranslationError as error:
        assert error.location is not None and error.location.line == 2, error
