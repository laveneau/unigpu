"""Contract of the translated functions: what the assembling of a program may expect of the
code of every function (Liskov substitution), checked on the kernel and on the device
functions. The dialect and the layout of the parameters are mocked."""

import pytest

from unigpu.compiler import types as T
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.warps import WarpSyntax
from unigpu.compiler.interface import KernelInterface, SlotKind
from unigpu.compiler.translated import (DeviceFunctionCode, KernelCode, TranslatedFunction,
                                        shape_name)

from unit.mocks import mock_of, realizes

MATRIX = T.ContiguousArrayType(T.FLOAT32, 2)


def dialect():
    """Dialect whose signatures and types are written plainly."""
    mocked = mock_of(Dialect, warps=mock_of(WarpSyntax))
    mocked.warps.kernel_parameters.return_value = ["lane"]
    mocked.warps.device_parameters.return_value = ["lane"]
    mocked.kernel_interface.return_value = mock_of(KernelInterface, declarations=("params",),
                                                   prologue=("prologue;",), slots=())
    mocked.kernel_signature.side_effect = lambda name, params: f"kernel {name}({params})"
    mocked.device_signature.side_effect = lambda result, name, params: f"{result} {name}({params})"
    mocked.ctype.side_effect = str
    mocked.pointer_type.side_effect = lambda ty: f"{ty.dtype}*"
    mocked.device_geometry_parameters.return_value = []
    mocked.sync_counter_declaration.return_value = "counter;"
    return mocked


class TranslatedFunctionContract:
    """What the code of every function guarantees; a realization gives its class."""

    realization: type

    def code(self, **uses):
        return self.realization(
            cname="scale", param_names=("m", "x"), param_types=(MATRIX, T.FLOAT32),
            return_type=None, body=["    body1;", "    body2;"], declarations=["decl;"],
            local_variables=[("i", T.INT32)], helpers=[], **uses)

    def test_it_is_a_translated_function(self):
        assert realizes(self.realization, TranslatedFunction)

    def test_an_array_parameter_has_its_buffer_and_one_shape_per_dimension(self):
        parameters = self.code().kernel_parameters()
        assert [(p.kind, p.cname, p.arg_index) for p in parameters] == [
            (SlotKind.BUFFER, "m", 0), (SlotKind.SHAPE, shape_name("m", 0), 0),
            (SlotKind.SHAPE, shape_name("m", 1), 0), (SlotKind.SCALAR, "x", 1)]

    def test_the_dynamic_shared_memory_comes_last(self):
        kinds = [p.kind for p in self.code(uses_dynamic_shared=True).kernel_parameters()]
        assert kinds[-2:] == [SlotKind.DYNAMIC_SHARED, SlotKind.DYNAMIC_SHARED_SIZE]

    @pytest.mark.parametrize("uses_warps", [True, False])
    def test_it_receives_its_position_in_the_warp_only_if_it_uses_it(self, uses_warps):
        signature = self.code(uses_warps=uses_warps).render(dialect()).splitlines()[0]
        assert ("lane" in signature) is uses_warps

    @pytest.mark.parametrize("given", [True, False])
    def test_its_code_is_a_c_function_declaring_its_variables_before_its_body(self, given):
        target = dialect()
        interface = target.kernel_interface.return_value if given else None
        lines = self.code().render(target, interface).splitlines()
        assert lines[0].endswith(" {") and "scale" in lines[0] and lines[-1] == "}"
        assert lines[-3:-1] == ["    body1;", "    body2;"]
        assert lines.index("    decl;") < lines.index("    int32 i;") < lines.index("    body1;")


class TestKernelCode(TranslatedFunctionContract):
    realization = KernelCode


class TestDeviceFunctionCode(TranslatedFunctionContract):
    realization = DeviceFunctionCode
