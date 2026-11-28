"""Import a package installed by pip that Python does not see (yet).

On an iPad, ``import rubicon.objc`` can fail right after
``pip install rubicon-objc``, for two reasons:

* pip created the user's package folder while Python was already running:
  this folder only enters the import path (``sys.path``) at the next start
  of Python (notebook kernel, app);
* ``rubicon`` is a namespace package (a folder without ``__init__.py``),
  which some Python versions for iOS cannot import.

:func:`import_module` then looks for the package in ``sys.path`` and in pip's
installation folders, and imports it from the folder it found.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
import site
import sys
import sysconfig
from types import ModuleType
from typing import Iterable, List, Optional


def install_directories() -> List[str]:
    """Folders where pip installs pure-Python packages (every installation scheme)."""
    directories = [site.getusersitepackages()]
    for scheme in sysconfig.get_scheme_names():
        try:
            directories.append(sysconfig.get_path("purelib", scheme))
        except (KeyError, AttributeError):  # scheme not applicable to this platform
            continue
    return list(dict.fromkeys(directories))


def find_package(name: str, directories: Iterable[str]) -> Optional[str]:
    """First folder of ``directories`` that contains the package ``name``."""
    for directory in directories:
        if os.path.isdir(os.path.join(directory, name)):
            return directory
    return None


def import_module(name: str) -> ModuleType:
    """Like :func:`importlib.import_module`, but finds a package installed outside ``sys.path``.

    Only the package itself is found: its dependencies must be importable.

    :raises ModuleNotFoundError: if the package is installed nowhere; the
        message then lists the installation folders examined.
    """
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        package = name.partition(".")[0]
        if error.name != package or package in sys.modules:  # another module, or a blocked import
            raise
        directory = _installed_outside_the_path(package, error)
    _register_package(package, os.path.join(directory, package))
    return importlib.import_module(name)


def _installed_outside_the_path(package: str, error: ModuleNotFoundError) -> str:
    """Folder where ``package`` is installed, though it is not found from ``sys.path``.

    :raises ModuleNotFoundError: ``error``, completed with the folders examined.
    """
    importlib.invalidate_caches()
    others = [d for d in install_directories() if d not in sys.path and os.path.isdir(d)]
    directory = find_package(package, [*sys.path, *others])
    if directory is None:
        searched = ", ".join(_abbreviate(d) for d in others) or "no other folder"
        raise ModuleNotFoundError(f"{error} (also searched in: {searched})",
                                  name=package) from None
    return directory


def _register_package(name: str, path: str) -> None:
    """Declare that the package ``name`` is in the folder ``path``."""
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = [path]
    sys.modules[name] = importlib.util.module_from_spec(spec)


def _abbreviate(path: str) -> str:
    """``path`` with ``~`` instead of the home folder (very long paths on iPad)."""
    home = os.path.expanduser("~")
    inside = home not in ("", "~") and (path == home or path.startswith(home + os.sep))
    return "~" + path[len(home):] if inside else path
