"""Import of rubicon-objc when Python does not see its installation folder (yet) (unit: the
import system, the folders, the installation schemes and the interpreter's state are
mocked)."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from unigpu.backends.metal import imports

HOME = "/home/student"


@pytest.fixture
def folders(monkeypatch):
    """The folders that exist."""
    existing = set()
    monkeypatch.setattr(imports, "os", SimpleNamespace(sep=os.sep, path=SimpleNamespace(
        join=os.path.join, isdir=existing.__contains__, expanduser=lambda path: HOME)))
    return existing


@pytest.fixture
def interpreter(monkeypatch):
    """The search path and the imported modules of the interpreter."""
    state = SimpleNamespace(path=["/usr/lib/python"], modules={})
    monkeypatch.setattr(imports, "sys", state)
    return state


@pytest.fixture
def importlib(monkeypatch):
    """The import system: its first import fails, as if ``rubicon`` were not found."""
    system = SimpleNamespace(
        import_module=Mock(side_effect=[ModuleNotFoundError("No module named 'rubicon'",
                                                            name="rubicon"), "module"]),
        invalidate_caches=Mock(), machinery=SimpleNamespace(ModuleSpec=Mock()),
        util=SimpleNamespace(module_from_spec=Mock(return_value="package")))
    monkeypatch.setattr(imports, "importlib", system)
    return system


def installed_in(monkeypatch, *directories):
    monkeypatch.setattr(imports, "install_directories", lambda: list(directories))


def test_the_installation_folders_are_those_of_every_scheme(monkeypatch):
    paths = {"posix_user": "/user/site", "posix_prefix": "/usr/site", "nt": KeyError,
             "osx": AttributeError, "venv": "/user/site"}

    def get_path(name, scheme):
        assert name == "purelib"
        if isinstance(paths[scheme], type):
            raise paths[scheme](scheme)
        return paths[scheme]

    monkeypatch.setattr(imports, "site", SimpleNamespace(getusersitepackages=lambda: "/home/s"))
    monkeypatch.setattr(imports, "sysconfig", SimpleNamespace(get_scheme_names=lambda: paths,
                                                              get_path=get_path))
    assert imports.install_directories() == ["/home/s", "/user/site", "/usr/site"]


def test_a_package_is_found_in_the_first_folder_that_holds_it(folders):
    folders.update({"/b/rubicon", "/c/rubicon"})
    assert imports.find_package("rubicon", ["/a", "/b", "/c"]) == "/b"
    assert imports.find_package("missing", ["/a", "/b"]) is None


def test_a_visible_module_is_imported_normally(importlib):
    importlib.import_module.side_effect = None
    importlib.import_module.return_value = "json"
    assert imports.import_module("json") == "json"


@pytest.mark.parametrize("name, imported", [("rubicon.objc", {"rubicon": None}),
                                            ("json.missing", {})])
def test_another_missing_module_or_a_blocked_package_is_not_hidden(interpreter, importlib, name,
                                                                   imported):
    interpreter.modules.update(imported)
    importlib.import_module.side_effect = ModuleNotFoundError("missing", name=name)
    with pytest.raises(ModuleNotFoundError, match="missing"):
        imports.import_module(name)


def test_a_package_installed_outside_the_path_is_registered_then_imported(
        monkeypatch, folders, interpreter, importlib):
    folders.update({"/user/site", "/user/site/rubicon"})
    installed_in(monkeypatch, "/usr/lib/python", "/user/site", "/missing")
    assert imports.import_module("rubicon.objc") == "module"
    importlib.invalidate_caches.assert_called_once_with()
    importlib.machinery.ModuleSpec.assert_called_once_with("rubicon", None, is_package=True)
    spec = importlib.machinery.ModuleSpec.return_value
    assert spec.submodule_search_locations == ["/user/site/rubicon"]
    importlib.util.module_from_spec.assert_called_once_with(spec)
    assert interpreter.modules == {"rubicon": "package"}
    assert importlib.import_module.call_args.args == ("rubicon.objc",)


def test_a_namespace_package_on_the_path_is_registered_too(monkeypatch, folders, interpreter,
                                                         importlib):
    folders.add("/usr/lib/python/rubicon")
    installed_in(monkeypatch)
    assert imports.import_module("rubicon.objc") == "module"
    assert importlib.machinery.ModuleSpec.return_value.submodule_search_locations == \
        ["/usr/lib/python/rubicon"]


@pytest.mark.parametrize("directories, searched", [
    ((f"{HOME}/Library/site", "/var/site", f"{HOME}2/site", HOME),
     f"~/Library/site, /var/site, {HOME}2/site, ~"),
    ((), "no other folder"),
])
def test_a_package_installed_nowhere_lists_the_folders_examined(monkeypatch, folders, interpreter,
                                                                importlib, directories, searched):
    folders.update(directories)
    installed_in(monkeypatch, *directories)
    with pytest.raises(ModuleNotFoundError) as error:
        imports.import_module("rubicon.objc")
    assert str(error.value) == f"No module named 'rubicon' (also searched in: {searched})"
    assert error.value.name == "rubicon" and interpreter.modules == {}


@pytest.mark.parametrize("home", ["", "~"])
def test_the_folders_are_not_abbreviated_without_a_home_folder(monkeypatch, folders, interpreter,
                                                              importlib, home):
    imports.os.path.expanduser = lambda path: home
    folders.add("/var/site")
    installed_in(monkeypatch, "/var/site")
    with pytest.raises(ModuleNotFoundError, match=r"also searched in: /var/site\)"):
        imports.import_module("rubicon.objc")
