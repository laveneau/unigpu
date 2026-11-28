"""Contract of the target languages: what the translator may expect of every dialect
(Liskov substitution), checked on each realization. The parameters of the kernels are
mocked."""

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.dialects import Dialect, MetalDialect, OpenCLDialect
from unigpu.compiler.dialects.atomics import AtomicTarget
from unigpu.compiler.dialects.names import SYNC_COUNT_HELPER, SYNC_COUNTER
from unigpu.compiler.interface import KernelParameter, SlotKind
from unigpu.errors import TranslationError
from unigpu.lang import Geometry

from unit.mocks import mock_of, realizes

VECTOR = T.ContiguousArrayType(T.FLOAT32, 1)
COUNTERS = T.ContiguousArrayType(T.INT32, 1)
OPERATIONS = ("add", "sub", "and_", "or_", "xor", "exch", "max", "min", "nanmax", "nanmin")


def parameter(kind, cname, ty, arg_index=-1, dim=0):
    scalar = ty if isinstance(ty, T.ScalarType) else None
    return mock_of(KernelParameter, kind=kind, cname=cname, ty=ty, arg_index=arg_index, dim=dim,
                   scalar_type=scalar, array_type=None if scalar else ty)


PARAMETERS = [parameter(SlotKind.BUFFER, "a", VECTOR, 0),
              parameter(SlotKind.SHAPE, "a__shape0", T.INT32, 0, 0),
              parameter(SlotKind.SCALAR, "flag", T.BOOL, 1),
              parameter(SlotKind.SCALAR, "x", T.FLOAT32, 2)]


class DialectContract:
    """What every dialect guarantees; a realization gives its class in ``realization``."""

    realization: type

    @pytest.fixture
    def dialect(self):
        return self.realization()

    def test_it_is_a_dialect(self):
        assert realizes(self.realization, Dialect)

    def test_a_python_float_is_a_float64_only_on_a_device_that_supports_it(self):
        assert self.realization(T.FLOAT64, supports_float64=False).default_float == T.FLOAT32
        assert self.realization(T.FLOAT64, supports_float64=True).default_float == T.FLOAT64
        assert self.realization().default_float == T.FLOAT32

    def test_float64_is_refused_without_double_precision(self):
        with pytest.raises(TranslationError, match="does not support float64"):
            self.realization(supports_float64=False).ctype(T.FLOAT64)

    def test_every_memory_space_has_a_qualifier(self, dialect):
        assert set(dialect.qualifiers) == set(T.MemorySpace)

    def test_every_scalar_type_has_its_own_c_name(self, dialect):
        types = [T.BOOL, T.INT8, T.INT16, T.INT32, T.INT64, T.UINT8, T.UINT32, T.FLOAT16,
                 T.FLOAT32]
        names = [dialect.ctype(ty) for ty in types]
        assert all(names) and len(set(names)) == len(types)

    def test_the_header_is_c_code(self, dialect):
        assert isinstance(dialect.header(frozenset()), str)
        assert isinstance(dialect.header(frozenset({"float16"})), str)

    def test_the_kernel_signature_declares_its_parameters_in_order(self, dialect):
        signature = dialect.kernel_signature("addition", ["int a", "float b"])
        assert "addition" in signature
        assert signature.index("int a") < signature.index("float b")

    def test_each_parameter_of_a_kernel_has_a_slot_of_its_own(self, dialect):
        interface = dialect.kernel_interface(PARAMETERS)
        assert [(s.kind, s.arg_index) for s in interface.slots] == \
            [(p.kind, p.arg_index) for p in PARAMETERS]
        assert len({s.binding for s in interface.slots}) == len(PARAMETERS)
        assert len(interface.declarations) == len(PARAMETERS) + \
            len(dialect.geometry_parameters())

    def test_the_slots_tell_how_to_transfer_the_values(self, dialect):
        dtypes = [s.dtype for s in dialect.kernel_interface(PARAMETERS).slots]
        assert dtypes == [None, np.dtype(np.int32), np.dtype(np.int32), np.dtype(np.float32)]

    def test_each_component_of_the_geometry_has_its_own_expression(self, dialect):
        expressions = [dialect.geometry(kind, axis) for kind in Geometry for axis in range(3)]
        assert all(expressions) and len(set(expressions)) == 12

    def test_syncthreads_count_has_a_counter_and_a_helper(self, dialect):
        assert dialect.barrier()
        assert SYNC_COUNTER in dialect.sync_counter_declaration()
        assert SYNC_COUNT_HELPER in dialect.syncthreads_count_helper()
        assert dialect.syncthreads_count_call("p").startswith(f"{SYNC_COUNT_HELPER}(")

    def test_printf_prints_its_format_and_its_arguments_if_the_language_has_it(self, dialect):
        if not dialect.supports_printf:
            with pytest.raises(TranslationError, match="print"):
                dialect.printf('"%d"', ["i"])
            return
        call = dialect.printf('"%d %f\\n"', ["i", "x"])
        assert '"%d %f\\n"' in call and call.index("i") < call.rindex("x")

    @pytest.mark.parametrize("operation", OPERATIONS)
    def test_the_32_bit_integer_atomics_are_native(self, dialect, operation):
        target = mock_of(AtomicTarget, address="&c[i]", aty=COUNTERS)
        call = dialect.atomics.native(operation, target, "v")
        assert "&c[i]" in call and "v" in call

    @pytest.mark.parametrize("operation", OPERATIONS)
    def test_the_other_atomics_are_emulated(self, dialect, operation):
        target = mock_of(AtomicTarget, address="&a[i]", aty=VECTOR)
        assert dialect.atomics.native(operation, target, "v") is None

    def test_the_emulated_atomics_have_helpers(self, dialect):
        assert "_ug_add" in dialect.atomics.update_helper("_ug_add", "old + v", VECTOR)
        assert "_ug_cas" in dialect.atomics.cas_helper("_ug_cas", COUNTERS)


class TestOpenCLDialect(DialectContract):
    realization = OpenCLDialect


class TestMetalDialect(DialectContract):
    realization = MetalDialect
