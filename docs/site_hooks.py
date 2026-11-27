"""Hooks of the documentation site (``hooks`` of mkdocs.yml).

The examples import each other (``common.py``, ``benchmarks.py``): next to
their files, the site offers each of these folders as a ZIP archive.
"""

import zipfile
from pathlib import Path

#: Folders of the repository offered as an archive (``examples.zip``...).
ARCHIVED_FOLDERS = ("examples",)
#: Folders left out of the archives.
CACHES = frozenset({"__pycache__", ".ipynb_checkpoints"})


def archive(folder: Path, destination: Path) -> None:
    """ZIP archive of the files of ``folder``, in a folder of the same name, without the caches."""
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for path in sorted(folder.rglob("*")):
            relative = path.relative_to(folder)
            if path.is_file() and not CACHES & set(relative.parts):
                zip_file.write(path, (Path(folder.name) / relative).as_posix())


def on_post_build(config) -> None:
    """Add the archives of the folders to the built site."""
    for name in ARCHIVED_FOLDERS:
        archive(Path(config["docs_dir"]) / name, Path(config["site_dir"]) / f"{name}.zip")
