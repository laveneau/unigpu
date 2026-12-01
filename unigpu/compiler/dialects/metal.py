"""Metal Shading Language dialect (Apple GPUs, macOS and iPadOS)."""

from __future__ import annotations

from typing import (Callable, ClassVar, Dict, FrozenSet, List, Mapping, Optional, Sequence,
                    Tuple)

from ...errors import TranslationError
from ...lang.runtime import Geometry
from .. import types as T
from ..interface import KernelParameter, SlotKind
from .atomics import AtomicSyntax, AtomicTarget, CasAtomics
from .base import Dialect
from .names import DYNAMIC_SHARED, SYNC_COUNT_HELPER, SYNC_COUNTER, WARP_LANE, WARP_SIZE
from .scalars import c_name
from .warps import WarpSyntax

_GEOMETRY_VARIABLES = {
    Geometry.THREAD_IDX: ("_ug_tid", "thread_position_in_threadgroup"),
    Geometry.BLOCK_IDX: ("_ug_bid", "threadgroup_position_in_grid"),
    Geometry.BLOCK_DIM: ("_ug_bdim", "threads_per_threadgroup"),
    Geometry.GRID_DIM: ("_ug_gdim", "threadgroups_per_grid"),
}

_WARP_VARIABLES = {
    WARP_SIZE: "threads_per_simdgroup",
    WARP_LANE: "thread_index_in_simdgroup",
}

#: Functions missing from the Metal standard library, emulated.
_EMULATED: Mapping[str, Callable[..., str]] = {
    "hypot": lambda a, b: f"sqrt(({a}) * ({a}) + ({b}) * ({b}))",
    "log1p": lambda a: f"log(1.0f + ({a}))",
    "expm1": lambda a: f"(exp({a}) - 1.0f)",
}
#: Functions missing from Metal, without reasonable emulation.
_MISSING = frozenset({"erf", "erfc"})

_RELAXED = "memory_order_relaxed"


_QUALIFIERS: Mapping[T.MemorySpace, str] = {
    T.MemorySpace.GLOBAL: "device",
    T.MemorySpace.SHARED: "threadgroup",
    T.MemorySpace.LOCAL: "thread",
    T.MemorySpace.CONSTANT: "constant",
}

_NATIVE_ATOMICS: Mapping[str, str] = {
    "add": "atomic_fetch_add_explicit", "sub": "atomic_fetch_sub_explicit",
    "and_": "atomic_fetch_and_explicit", "or_": "atomic_fetch_or_explicit",
    "xor": "atomic_fetch_xor_explicit", "exch": "atomic_exchange_explicit",
    "max": "atomic_fetch_max_explicit", "min": "atomic_fetch_min_explicit",
    "nanmax": "atomic_fetch_max_explicit", "nanmin": "atomic_fetch_min_explicit",
}

_CAS_LOOP = """\
{cty} {name}({q} {cty}* p, {cty} v) {{
    // portable emulation with compare-and-swap on the 32 bits of the value
    {q} atomic_uint* a = ({q} atomic_uint*)p;
    uint expected = atomic_load_explicit(a, {relaxed});
    {cty} old;
    uint desired;
    do {{
        old = as_type<{cty}>(expected);
        desired = as_type<uint>({new_value});
    }} while (!atomic_compare_exchange_weak_explicit(a, &expected, desired,
                                                    {relaxed}, {relaxed}));
    return old;
}}"""

_CAS = """\
{cty} {name}({q} {cty}* p, {cty} compare, {cty} value) {{
    {q} atomic_uint* a = ({q} atomic_uint*)p;
    uint expected = as_type<uint>(compare);
    while (!atomic_compare_exchange_weak_explicit(a, &expected, as_type<uint>(value),
                                                 {relaxed}, {relaxed})) {{
        if (expected != as_type<uint>(compare)) break;  // real failure (not a spurious one)
    }}
    return as_type<{cty}>(expected);
}}"""


class MetalAtomics(CasAtomics):
    """Atomics of Metal: ``atomic_fetch_*_explicit`` and ``atomic_compare_exchange``."""

    def _native_call(self, function: str, target: AtomicTarget, value: str) -> str:
        """Convert the address to a pointer to an atomic type, with a relaxed memory order."""
        atomic_type = "atomic_int" if target.aty.dtype == T.INT32 else "atomic_uint"
        pointer = f"{self._qualifier(target.aty)} {atomic_type}*"
        return f"{function}(({pointer}){target.address}, {value}, {_RELAXED})"

    def _cas_loop(self, name: str, aty: T.ArrayType, new_value: str) -> str:
        """Compare the bits of the values, as a ``uint``; the weak exchange is tried again if it
        fails."""
        return _CAS_LOOP.format(name=name, cty=c_name(aty.dtype), q=self._qualifier(aty),
                                new_value=new_value, relaxed=_RELAXED)

    def cas_helper(self, name: str, aty: T.ArrayType) -> str:
        """Try the weak exchange again as long as it fails without a real difference."""
        return _CAS.format(name=name, cty=c_name(aty.dtype), q=self._qualifier(aty),
                           relaxed=_RELAXED)


class MetalWarps(WarpSyntax):
    """Warps of Metal: the SIMD-groups."""

    def barrier(self) -> str:
        """Also order the accesses to the device memory and to the threadgroup memory."""
        return "simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)"

    def size(self) -> str:
        """Read a parameter of the kernel."""
        return f"((int){WARP_SIZE})"

    def lane(self) -> str:
        """Read a parameter of the kernel."""
        return f"((int){WARP_LANE})"

    def kernel_parameters(self) -> List[str]:
        """Ask Metal for the values, with attributes."""
        return [f"uint {var} [[{attribute}]]" for var, attribute in _WARP_VARIABLES.items()]

    def device_parameters(self) -> List[str]:
        """Use the same names as in the kernel, without the attributes."""
        return [f"uint {var}" for var in _WARP_VARIABLES]

    def device_arguments(self) -> List[str]:
        """Pass the parameters of the calling function."""
        return list(_WARP_VARIABLES)


class MetalDialect(Dialect):
    """Metal: ``kernel``, ``device``, ``threadgroup``, ``[[...]]`` attributes."""

    name = "metal"
    supports_float64 = False
    supports_printf = False
    qualifiers: ClassVar[Mapping[T.MemorySpace, str]] = _QUALIFIERS
    atomics: ClassVar[AtomicSyntax] = MetalAtomics(_NATIVE_ATOMICS, _QUALIFIERS)
    warps: WarpSyntax = MetalWarps()

    def header(self, features: FrozenSet[str]) -> str:
        """Write the same header for all the programs."""
        return ("// Metal Shading Language code generated by unigpu\n"
                "#include <metal_stdlib>\nusing namespace metal;\n")

    def kernel_signature(self, name: str, declarations: Sequence[str]) -> str:
        """Write a declaration per line."""
        return f"kernel void {name}(" + ",\n        ".join(declarations) + ")"

    def _next_binding(self, kind: SlotKind, counters: Dict[str, int]) -> int:
        """Number the dynamic threadgroup memory and the buffers apart."""
        table = "threadgroup" if kind is SlotKind.DYNAMIC_SHARED else "buffer"
        index = counters.get(table, 0)
        counters[table] = index + 1
        return index

    def _declare_parameter(self, param: KernelParameter,
                           binding: int) -> Tuple[str, Optional[str]]:
        """Add the binding index as an attribute; a dimension or a size is a constant reference."""
        kind, name = param.kind, param.cname
        if kind is SlotKind.BUFFER:
            return f"{self.pointer_type(param.array_type)} {name} [[buffer({binding})]]", None
        if kind is SlotKind.DYNAMIC_SHARED:
            return f"threadgroup uchar* {DYNAMIC_SHARED} [[threadgroup({binding})]]", None
        if kind is SlotKind.SCALAR:
            return self._scalar_parameter(param, binding)
        return f"constant int& {name} [[buffer({binding})]]", None

    def _scalar_parameter(self, param: KernelParameter,
                          binding: int) -> Tuple[str, Optional[str]]:
        """Declare a scalar, which arrives by constant reference, and copy it: the kernel can modify
        it.

        :param param: the parameter.
        :param binding: its binding index.
        :return: its declaration, and its local copy; a boolean arrives as an ``int``.
        """
        ty, name = param.scalar_type, param.cname
        transfer = "int" if ty.is_bool else self.ctype(ty)
        source = f"_ug_p_{name}"
        value = f"({source} != 0)" if ty.is_bool else source
        return (f"constant {transfer}& {source} [[buffer({binding})]]",
                f"{self.ctype(ty)} {name} = {value};")

    def geometry_parameters(self):
        """Ask Metal for the values, with attributes."""
        return [f"uint3 {var} [[{attribute}]]" for var, attribute in _GEOMETRY_VARIABLES.values()]

    def device_geometry_parameters(self):
        """Use the same names as in the kernel, without the attributes."""
        return [f"uint3 {var}" for var, _ in _GEOMETRY_VARIABLES.values()]

    def device_geometry_arguments(self):
        """Pass the parameters of the calling function."""
        return [var for var, _ in _GEOMETRY_VARIABLES.values()]

    def geometry(self, kind: Geometry, axis: int) -> str:
        """Read a parameter of the kernel, converted from ``uint``."""
        return f"((int){_GEOMETRY_VARIABLES[kind][0]}.{self.axis_name(axis)})"

    def barrier(self) -> str:
        """Also order the accesses to the device memory and to the threadgroup memory."""
        return "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)"

    def sync_counter_declaration(self) -> str:
        """Declare an atomic integer in threadgroup memory."""
        return f"threadgroup atomic_int {SYNC_COUNTER};"

    def syncthreads_count_helper(self) -> str:
        """The first thread of the block resets the counter between two barriers, then each thread
        adds its predicate before a last one."""
        return f"""\
int {SYNC_COUNT_HELPER}(threadgroup atomic_int* counter, int predicate, int lid) {{
    // barrier + count of the threads of the block whose predicate is true
    {self.barrier()};
    if (lid == 0) atomic_store_explicit(counter, 0, {_RELAXED});
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (predicate) atomic_fetch_add_explicit(counter, 1, {_RELAXED});
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return atomic_load_explicit(counter, {_RELAXED});
}}"""

    def printf(self, fmt: str, args: Sequence[str]) -> str:
        """Always raise an error: Metal has no printing function."""
        raise TranslationError("print() does not exist in Metal kernels: use the "
                               "simulator (select_device('sim')) to debug")

    def math_call(self, cname: str, args: Sequence[str]) -> str:
        """Emulate some of the functions that Metal lacks, and refuse the others."""
        if cname in _MISSING:
            raise TranslationError(f"{cname}() does not exist in Metal")
        emulation = _EMULATED.get(cname)
        return emulation(*args) if emulation else super().math_call(cname, args)
