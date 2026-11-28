"""The registry of every primitive (unit: the modules that register them are mocked)."""

from unittest.mock import Mock

from unigpu.compiler import intrinsics
from unigpu.compiler.intrinsics.registry import IntrinsicTable


def test_each_module_registers_its_primitives(monkeypatch):
    modules = tuple(Mock() for _ in intrinsics._MODULES)
    monkeypatch.setattr(intrinsics, "_MODULES", modules)
    intrinsics.default_registry.cache_clear()
    try:
        registry = intrinsics.default_registry()
        assert isinstance(registry, IntrinsicTable)
        assert all(m.register.call_args.args == (registry,) for m in modules)
    finally:
        intrinsics.default_registry.cache_clear()


def test_the_registry_is_built_once():
    assert intrinsics.default_registry() is intrinsics.default_registry()
