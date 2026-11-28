"""Import of numba's packages, with the reasons of a failure (unit: numba is mocked)."""

import builtins
from types import SimpleNamespace

import pytest

from unigpu.backends.numba_backend.imports import import_numba_cuda, import_numba_hip
from unigpu.core.provider import BackendUnavailableError

real_import = builtins.__import__


@pytest.fixture
def importing(monkeypatch):
    """Make ``from numba import <name>`` give ``outcome``: a module, or an error raised."""
    def install(name, outcome):
        def fake_import(module, globals=None, locals=None, fromlist=(), level=0):
            if module == "numba" and name in (fromlist or ()):
                if isinstance(outcome, BaseException):
                    raise outcome
                return SimpleNamespace(**{name: outcome})
            return real_import(module, globals, locals, fromlist, level)
        monkeypatch.setattr(builtins, "__import__", fake_import)
    return install


@pytest.mark.parametrize("load, name", [(import_numba_cuda, "cuda"), (import_numba_hip, "hip")])
def test_the_package_is_imported_when_installed(importing, load, name):
    importing(name, "module")
    assert load() == "module"


@pytest.mark.parametrize("load, name, message", [
    (import_numba_cuda, "cuda", r"numba-cuda is not installed \(pip install"),
    (import_numba_hip, "hip", "numba-hip is not installed"),
])
def test_a_missing_package_is_unavailable(importing, load, name, message):
    importing(name, ImportError("No module named 'numba'"))
    with pytest.raises(BackendUnavailableError, match=message):
        load()


@pytest.mark.parametrize("load, name, message", [
    (import_numba_cuda, "cuda", "CUDA unusable: libcudart.so not found"),
    (import_numba_hip, "hip", "ROCm unusable: libcudart.so not found"),
])
def test_an_unusable_driver_is_explained(importing, load, name, message):
    importing(name, OSError("libcudart.so not found"))
    with pytest.raises(BackendUnavailableError, match=message):
        load()


def test_an_incompatible_numpy_is_explained(importing):
    importing("cuda", AttributeError("module 'numpy' has no attribute 'row_stack'"))
    with pytest.raises(BackendUnavailableError, match=r"install \"numpy<2.5\""):
        import_numba_cuda()


def test_another_attribute_error_is_given_as_it_is(importing):
    importing("cuda", AttributeError("no attribute 'x'"))
    with pytest.raises(BackendUnavailableError, match=r"CUDA unusable: no attribute 'x'$"):
        import_numba_cuda()

