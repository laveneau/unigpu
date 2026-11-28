"""The registry of every primitive (unit: the table and the modules that register the
primitives are mocked)."""

from unittest.mock import Mock

import pytest

from unigpu.compiler import intrinsics

from ...mocks import patched


@pytest.fixture
def modules(monkeypatch):
    """The modules of the primitives and the table are mocks; the registry is rebuilt."""
    modules = tuple(Mock() for _ in intrinsics._MODULES)
    monkeypatch.setattr(intrinsics, "_MODULES", modules)
    patched(monkeypatch, intrinsics, "IntrinsicTable")
    intrinsics.default_registry.cache_clear()
    yield modules
    intrinsics.default_registry.cache_clear()


def test_each_module_registers_its_primitives(modules):
    registry = intrinsics.default_registry()
    assert registry is intrinsics.IntrinsicTable.return_value
    assert all(m.register.call_args.args == (registry,) for m in modules)


def test_the_registry_is_built_once(modules):
    assert intrinsics.default_registry() is intrinsics.default_registry()
    intrinsics.IntrinsicTable.assert_called_once_with()
