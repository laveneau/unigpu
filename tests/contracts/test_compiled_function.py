"""Contract of the compiled functions: what the drivers and the translator may expect of every
function given to ``@jit`` (Liskov substitution), checked on each realization: its Python
function, its options, and the types of the arguments of a call."""

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.core.options import JitSettings
from unigpu.dispatcher import CompiledFunction, JitDeviceFunction, JitKernel

from unit.mocks import realizes

OPTIONS = JitSettings.from_kwargs({"fastmath": True})


def scale(a, x):
    """Function given to ``@jit``."""


class CompiledFunctionContract:
    """What every compiled function guarantees; a realization is built like ``@jit`` does."""

    realization: type

    def compiled(self, signatures=None):
        return self.realization(scale, OPTIONS, signatures)

    def test_it_is_a_compiled_function(self):
        assert realizes(self.realization, CompiledFunction)

    def test_it_keeps_the_python_function_and_the_options(self):
        compiled = self.compiled()
        assert compiled.py_func is scale and compiled.options is OPTIONS
        assert compiled.__name__ == "scale" and compiled.__doc__ == scale.__doc__

    @pytest.mark.parametrize("signatures, raw", [
        (None, ()), ("void(float32[:], float32)", ("void(float32[:], float32)",)),
        (["void(float32[:], float32)", "void(int32[:], int32)"],
         ("void(float32[:], float32)", "void(int32[:], int32)")),
    ])
    def test_it_keeps_its_declared_signatures(self, signatures, raw):
        compiled = self.compiled(signatures)
        assert compiled.raw_signatures == raw and len(compiled.signatures) == len(raw)

    def test_without_signature_the_types_are_those_of_the_arguments(self):
        types = self.compiled().argument_types((np.zeros(4, np.float32), 2.0), T.FLOAT64)
        assert types[0].dtype is T.FLOAT32 and types[1] is T.FLOAT64

    def test_the_types_are_those_of_the_first_signature_accepting_the_arguments(self):
        compiled = self.compiled(["void(int32[:], int32)", "void(float32[:], float32)"])
        types = compiled.argument_types((np.zeros(4, np.float32), 2.0), T.FLOAT64)
        assert types == compiled.signatures[1].args

    def test_arguments_that_no_signature_accepts_are_refused(self):
        compiled = self.compiled("void(int32[:], int32)")
        with pytest.raises(TypeError, match="no declared signature"):
            compiled.argument_types((np.zeros(4, np.float32), 2.0), T.FLOAT64)

    def test_it_names_its_python_function(self):
        assert "scale" in repr(self.compiled())


class TestJitKernel(CompiledFunctionContract):
    realization = JitKernel


class TestJitDeviceFunction(CompiledFunctionContract):
    realization = JitDeviceFunction
