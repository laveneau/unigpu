"""Import of rubicon-objc when Python does not see its installation folder (yet)."""

import importlib
import json
import sys

import pytest

from unigpu.backends.metal import imports

#: Name of the fake namespace package (like ``rubicon``) created by these tests.
PACKAGE = "unigpu_test_package"


@pytest.fixture
def installed(tmp_path):
    """Installation folder containing ``PACKAGE/objc`` (without ``PACKAGE/__init__.py``)."""
    objc = tmp_path / "site-packages" / PACKAGE / "objc"
    objc.mkdir(parents=True)
    (objc / "__init__.py").write_text("VALUE = 42\n")
    (objc / "runtime.py").write_text("NAME = 'runtime'\n")
    yield str(tmp_path / "site-packages")
    for name in [n for n in sys.modules if n.partition(".")[0] == PACKAGE]:
        del sys.modules[name]


def test_visible_modules_are_imported_normally():
    assert imports.import_module("json") is json


def test_a_missing_submodule_of_a_visible_package_is_not_hidden():
    with pytest.raises(ModuleNotFoundError) as error:
        imports.import_module("json.missing")
    assert error.value.name == "json.missing"


def test_a_blocked_package_stays_blocked(monkeypatch):
    monkeypatch.setitem(sys.modules, PACKAGE, None)
    with pytest.raises(ModuleNotFoundError):
        imports.import_module(f"{PACKAGE}.objc")
    assert sys.modules[PACKAGE] is None


def test_package_installed_outside_sys_path(monkeypatch, installed):
    # pip created the folder while Python was running: it is not in sys.path
    monkeypatch.setattr(imports, "install_directories", lambda: [installed])
    assert installed not in sys.path
    assert imports.import_module(f"{PACKAGE}.objc").VALUE == 42
    assert imports.import_module(f"{PACKAGE}.objc.runtime").NAME == "runtime"


def test_namespace_package_that_python_cannot_import(monkeypatch, installed):
    # the folder is in sys.path, but this Python cannot import a namespace
    # package: the first import fails
    monkeypatch.syspath_prepend(installed)
    monkeypatch.setattr(imports, "install_directories", lambda: [])
    real_import = importlib.import_module
    calls = []

    def namespace_unsupported(name):
        calls.append(name)
        if len(calls) == 1:
            raise ModuleNotFoundError(f"No module named {PACKAGE!r}", name=PACKAGE)
        return real_import(name)

    monkeypatch.setattr(imports.importlib, "import_module", namespace_unsupported)
    assert imports.import_module(f"{PACKAGE}.objc").VALUE == 42


@pytest.mark.parametrize("extra, searched", [(True, "empty-site"), (False, "no other folder")])
def test_package_installed_nowhere(monkeypatch, tmp_path, extra, searched):
    empty = tmp_path / "empty-site"
    empty.mkdir()
    monkeypatch.setattr(imports, "install_directories", lambda: [str(empty)] if extra else [])
    with pytest.raises(ModuleNotFoundError, match=f"also searched in: .*{searched}") as error:
        imports.import_module(f"{PACKAGE}.objc")
    assert error.value.name == PACKAGE and PACKAGE not in sys.modules


def test_find_package(tmp_path):
    (tmp_path / "b" / "rubicon").mkdir(parents=True)
    directories = [str(tmp_path / "a"), str(tmp_path / "b")]
    assert imports.find_package("rubicon", directories) == str(tmp_path / "b")
    assert imports.find_package("missing", directories) is None


def test_install_directories(monkeypatch):
    monkeypatch.setattr(imports.sysconfig, "get_scheme_names",
                        lambda: ("posix_user", "posix_user", "missing"))
    directories = imports.install_directories()
    assert directories[0] == imports.site.getusersitepackages()
    assert len(directories) == len(set(directories)) <= 2


@pytest.mark.parametrize("home, path, expected", [
    ("/home/student", "/home/student/Library/site-packages", "~/Library/site-packages"),
    ("/home/student", "/home/student2/site-packages", "/home/student2/site-packages"),
    ("~", "/var/site-packages", "/var/site-packages"),  # home folder unknown
])
def test_abbreviate(monkeypatch, home, path, expected):
    monkeypatch.setattr(imports.os.path, "expanduser", lambda _: home)
    assert imports._abbreviate(path) == expected
