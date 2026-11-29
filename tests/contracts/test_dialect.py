"""Contract of the target languages: what the translator may expect of every dialect
(Liskov substitution), checked on each realization. The parameters of the kernels are
mocked."""

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.compiler.dialects import Dialect, MetalDialect, OpenCLDialect
from unigpu.compiler.dialects.atomics import AtomicTarget
from unigpu.compiler.dialects.names import DYNAMIC_SHARED, SYNC_COUNT_HELPER, SYNC_COUNTER
from unigpu.compiler.dialects.warps import WarpSyntax
from unigpu.compiler.interface import KernelParameter, SlotKind
from unigpu.errors import TranslationError
from unigpu.lang import Geometry

from unit.mocks import mock_of, realizes

VECTOR = T.ContiguousArrayType(T.FLOAT32, 1)
COUNTERS = T.ContiguousArrayType(T.INT32, 1)
#: Position of a thread: the values of x, y and z.
POSITION = {Geometry.THREAD_IDX: (1, 2, 3), Geometry.BLOCK_IDX: (4, 5, 6),
            Geometry.BLOCK_DIM: (7, 8, 9), Geometry.GRID_DIM: (10, 11, 12)}
OPERATIONS = ("add", "sub", "and_", "or_", "xor", "exch", "max", "min", "nanmax", "nanmin")


def parameter(kind, cname, ty, arg_index=-1, dim=0):
    scalar = ty if isinstance(ty, T.ScalarType) else None
    return mock_of(KernelParameter, kind=kind, cname=cname, ty=ty, arg_index=arg_index, dim=dim,
                   scalar_type=scalar, array_type=None if scalar else ty)


PARAMETERS = [parameter(SlotKind.BUFFER, "a", VECTOR, 0),
              parameter(SlotKind.SHAPE, "a__shape0", T.INT32, 0, 0),
              parameter(SlotKind.SCALAR, "flag", T.BOOL, 1),
              parameter(SlotKind.SCALAR, "x", T.FLOAT32, 2)]


def at_position(dialect, code):
    """Value of the C expression ``code`` for the thread at :data:`POSITION`."""
    for kind, values in POSITION.items():
        for axis, value in enumerate(values):
            code = code.replace(dialect.geometry(kind, axis), str(value))
    return eval(code, {"__builtins__": {}})


class DialectContract:
    """What every dialect guarantees; a realization gives its class in ``realization``."""

    realization: type

    @pytest.fixture
    def dialect(self):
        return self.realization()

    def test_it_is_a_dialect(self):
        assert realizes(self.realization, Dialect)
        assert self.realization.name in ("opencl", "metal")

    def test_a_python_float_is_a_float64_only_on_a_device_that_supports_it(self):
        assert self.realization(T.FLOAT64, supports_float64=False).default_float == T.FLOAT32
        assert self.realization(T.FLOAT64, supports_float64=True).default_float == T.FLOAT64
        assert self.realization().default_float == T.FLOAT32

    def test_float64_is_refused_without_double_precision(self):
        message = f"the {self.realization.name} backend does not support float64"
        with pytest.raises(TranslationError, match=message):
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

    def test_the_linear_index_of_a_thread_is_that_of_cuda(self, dialect):
        assert at_position(dialect, dialect.linear_thread_index()) == (3 * 8 + 2) * 7 + 1
        assert at_position(dialect, dialect.block_size()) == 7 * 8 * 9

    def test_each_axis_has_its_own_global_index_and_size(self, dialect):
        expressions = [member(axis) for member in (dialect.global_index, dialect.global_size)
                       for axis in range(3)]
        assert all(expressions) and len(set(expressions)) == 6
        assert [dialect.axis_name(axis) for axis in range(3)] == ["x", "y", "z"]

    def test_the_device_functions_are_passed_the_geometry_they_declare(self, dialect):
        declared = dialect.device_geometry_parameters()
        passed = dialect.device_geometry_arguments()
        assert len(declared) == len(passed) == len(dialect.geometry_parameters())
        assert all(declaration.endswith(f" {name}")
                   for declaration, name in zip(declared, passed))

    def test_a_device_function_declares_its_result_and_its_parameters(self, dialect):
        signature = dialect.device_signature("float", "square", ["float x", "int n"])
        assert signature.startswith("float square(")
        assert signature.index("float x") < signature.index("int n")

    def test_the_pointers_are_qualified_by_the_space_of_their_array(self, dialect):
        for space, qualifier in dialect.qualifiers.items():
            pointer = dialect.pointer_type(T.ContiguousArrayType(T.FLOAT32, 1, space))
            assert pointer == dialect.qualified(space, "float*")
            assert pointer.startswith(qualifier) and pointer.endswith("float*")

    def test_the_arrays_store_the_storage_type_of_their_elements(self, dialect):
        for ty in (T.BOOL, T.INT32, T.FLOAT32):
            assert dialect.storage_ctype(ty) == dialect.ctype(T.storage_type(ty))

    def test_the_declared_arrays_are_in_their_memory_space(self, dialect):
        assert dialect.shared_declaration("float", "s", 4) == \
            dialect.qualified(T.MemorySpace.SHARED, "float s[4];")
        assert dialect.local_declaration("float", "a", 4) == "float a[4];"
        assert dialect.constant_declaration("int", "c", ["1", "2"]) == \
            dialect.qualified(T.MemorySpace.CONSTANT, "int c[2] = {1, 2};")

    def test_a_constant_array_is_never_empty(self, dialect):
        assert "c[1] = {0};" in dialect.constant_declaration("int", "c", [])

    def test_the_dynamic_shared_memory_is_seen_as_shared_elements(self, dialect):
        view = dialect.dynamic_shared_view("float")
        assert DYNAMIC_SHARED in view
        assert dialect.qualified(T.MemorySpace.SHARED, "float") + "*" in view

    def test_the_values_are_written_and_converted_in_their_type(self, dialect):
        assert dialect.literal(3, T.INT32) == "3"
        assert float(dialect.literal(0.5, T.FLOAT32).rstrip("f")) == 0.5
        assert dialect.cast("x", T.FLOAT32) == f"(({dialect.ctype(T.FLOAT32)})(x))"

    @pytest.mark.parametrize("function, args", [
        ("sqrt", ["first"]), ("hypot", ["first", "second"]), ("log1p", ["first"]),
        ("expm1", ["first"]), ("erf", ["first"]), ("erfc", ["first"])])
    def test_a_math_function_uses_its_arguments_or_is_refused(self, dialect, function, args):
        try:
            call = dialect.math_call(function, args)
        except TranslationError as error:
            assert function in str(error)
        else:
            assert all(arg in call for arg in args) and call.count("(") == call.count(")")

    def test_syncthreads_count_has_a_counter_and_a_helper(self, dialect):
        assert dialect.barrier()
        assert SYNC_COUNTER in dialect.sync_counter_declaration()
        assert SYNC_COUNT_HELPER in dialect.syncthreads_count_helper()
        assert dialect.syncthreads_count_call("p").startswith(f"{SYNC_COUNT_HELPER}(")

    def test_a_warp_has_a_barrier_a_size_and_a_lane_index(self, dialect):
        assert realizes(type(dialect.warps), WarpSyntax)
        codes = [dialect.warps.barrier(), dialect.warps.size(), dialect.warps.lane()]
        assert all(codes) and len(set(codes)) == 3
        assert all(code.count("(") == code.count(")") for code in codes)

    def test_the_device_functions_are_passed_the_warp_they_declare(self, dialect):
        declared = dialect.warps.device_parameters()
        passed = dialect.warps.device_arguments()
        assert len(declared) == len(passed) == len(dialect.warps.kernel_parameters())
        assert all(declaration.endswith(f" {name}")
                   for declaration, name in zip(declared, passed))

    def test_the_header_of_a_program_that_uses_warps_is_c_code(self, dialect):
        header = dialect.header(frozenset({"warps"}))
        assert all(line in header for line in dialect.warps.header())
        assert all(isinstance(option, str) for option in dialect.warps.build_options())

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

    def test_its_warps_are_by_default_the_subgroups_of_opencl_3(self, dialect):
        assert dialect.warps.build_options() == ("-cl-std=CL3.0",)
        assert dialect.warps.header() == []


class TestMetalDialect(DialectContract):
    realization = MetalDialect
