"""Doubles of the unit tests of the dialects: kernel parameters, and the modules used by the
dialects (C names and literals, text functions, types, slots and layouts), all mocked."""

from unigpu.compiler.dialects import base, spelling
from unigpu.compiler.dialects.scalars import C_TYPES
from unigpu.compiler.interface import KernelInterface, KernelParameter, ParamSlot

from ...mocks import mock_of, patched
from ..value_doubles import BOOL, UINT8, patched_types


def parameter(kind, cname, ty=None, arg_index=-1, dim=0):
    """Mock of a kernel parameter of type ``ty`` (scalar or array)."""
    return mock_of(KernelParameter, kind=kind, cname=cname, ty=ty, arg_index=arg_index, dim=dim,
                   scalar_type=ty, array_type=ty)


def slot(kind, binding, arg_index=-1, dim=0, dtype=None):
    return mock_of(ParamSlot, kind=kind, binding=binding, arg_index=arg_index, dim=dim,
                   dtype=dtype)


def layout(declarations, slots, prologue):
    return mock_of(KernelInterface, declarations=declarations, slots=slots, prologue=prologue)


def patch_dialects(monkeypatch):
    """C names are those of C, literals ``value:type``, booleans stored as ``uint8``; the
    slots and the layouts are mocks."""
    patched(monkeypatch, spelling, "c_name", side_effect=lambda ty: C_TYPES[ty.name])
    patched(monkeypatch, spelling, "c_literal", side_effect=lambda value, ty: f"{value}:{ty}")
    patched(monkeypatch, spelling, "strip_parens",
            side_effect=lambda code: code[1:-1] if code.startswith("(") else code)
    patched_types(monkeypatch, spelling).storage_type.side_effect = \
        lambda ty: UINT8 if ty is BOOL else ty
    patched_types(monkeypatch, base)
    patched(monkeypatch, base, "DriverSlot", side_effect=slot)
    patched(monkeypatch, base, "ParameterLayout", side_effect=layout)
