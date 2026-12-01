"""The documents lead somewhere: links to files and sections, installation options.

The installation pages point to each other and to sections of the guides: a
renamed heading or a moved file must break a test, not an installation. The
README is also the page of the project on PyPI, where a relative link leads
nowhere: the README links to the
pages and files of the documentation site (mkdocs.yml) by their address.
"""

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import unigpu
from docs.generate_api import document, fields, summary
from docs.site_hooks import archive
from unigpu import lang

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = sorted([ROOT / "README.md", ROOT / "INSTALL.md", *(ROOT / "docs").rglob("*.md")])
LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
CODE_BLOCK = re.compile(r"^[ \t]*```.*?^[ \t]*```", re.MULTILINE | re.DOTALL)
# kernel[blocks, threads](args) is not a link, in inline code or in an indented block
INLINE_CODE = re.compile(r"`[^`\n]*`")
INDENTED_CODE = re.compile(r"^(?: {4}|\t).*$", re.MULTILINE)
SCHEME = re.compile(r"[a-z]+:")  # https:, mailto:...
SITE = "https://laveneau.github.io/unigpu/"
#: Address of a page (``.html``) or of a file of the site, and its anchor.
SITE_FILE = re.compile(re.escape(SITE) + r"([^#]*)(#.*)?$")


def source_of(address):
    """File of the repository that the site serves at ``address`` (and its anchor)."""
    path, anchor = SITE_FILE.match(address).groups()
    if path in ("", "index.html"):
        path = "README.md"
    elif path.endswith(".html"):
        path = path[:-len(".html")] + ".md"
    elif path.endswith(".zip"):  # archive of a folder (docs/site_hooks.py)
        path = path[:-len(".zip")]
    return path + (anchor or "")


def served_file(address):
    """File of the built site at ``address``."""
    return SITE_FILE.match(address).group(1) or "index.html"


def github_anchor(heading):
    """Anchor that GitHub gives to a heading: lower case, punctuation removed, spaces → -."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def text_of(document):
    """Text of a document, without its code blocks (their # are not headings)."""
    return CODE_BLOCK.sub("", document.read_text(encoding="utf-8"))


def links(document):
    prose = INLINE_CODE.sub("", INDENTED_CODE.sub("", text_of(document)))
    return LINK.findall(prose)


def local_links(document):
    return [target for target in links(document) if not SCHEME.match(target)]


def repository_targets(document):
    """(folder, target) of each link to a file of the repository, relative or by address."""
    targets = [(document.parent, target) for target in local_links(document)]
    targets += [(ROOT, source_of(target)) for target in links(document) if SITE_FILE.match(target)]
    return targets


def site_addresses():
    """Addresses of the site in the documents."""
    return [target for document in DOCUMENTS for target in links(document)
            if SITE_FILE.match(target)]


def test_anchors_are_those_of_github():
    assert github_anchor("6. Google Colab: NVIDIA GPU (also works from Safari on an iPad)") \
        == "6-google-colab-nvidia-gpu-also-works-from-safari-on-an-ipad"
    assert github_anchor("The `hip` option, **AMD**") == "the-hip-option-amd"


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda d: str(d.relative_to(ROOT)))
def test_links_lead_to_existing_files_and_sections(document):
    for folder, target in repository_targets(document):
        path, _, anchor = target.partition("#")
        destination = (folder / path).resolve() if path else document
        assert destination.exists(), f"{target}: no such file"
        if anchor and destination.suffix == ".md":
            anchors = {github_anchor(h) for h in HEADING.findall(text_of(destination))}
            assert anchor in anchors, f"{target}: no such section in {destination.name}"


@pytest.mark.parametrize("name", lang.PRIMITIVE_NAMES)
def test_every_primitive_is_exported_and_documented(name):
    assert name in unigpu.__all__ and getattr(unigpu, name) is getattr(lang, name)
    reference = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    assert re.search(rf"^### `{name}\b", reference, re.MULTILINE)


@pytest.mark.parametrize("name, text", [
    ("warpsize", "depends on the device"), ("laneid", "Index of the thread in its warp")])
def test_the_integers_are_described_by_what_they_read(name, text):
    (title, description) = document(name, getattr(lang, name))
    assert title == f"### `{name}`\n" and text in description


def documented(a, *others):
    """Do something

    on two paragraphs.

    :param a: first value,
        on two lines.
    :param others: all the others (``0``: none).
    :return: the result.
    :raises ValueError: if it fails.
    """


class Documented:
    """Class.

    :ivar size: its size.
    """

    def run(self, a):
        """Run.

        :param a: first value.
        """

    @property
    def size(self):
        """Size."""


def test_the_summary_stops_before_the_fields():
    assert summary(documented) == "Do something\n\non two paragraphs."


def test_the_fields_describe_the_parameters_the_value_and_the_errors():
    assert fields(documented) == [
        "* `a`: first value, on two lines.",
        "* `others`: all the others (``0``: none).",
        "* Returns: the result.",
        "* Raises `ValueError`: if it fails."]
    assert fields(Documented) == ["* `size`: its size."]
    assert fields(Documented.size.fget) == []


def test_the_reference_shows_the_fields_of_the_functions():
    assert document("documented", documented) == [
        "### `documented(a, *others)`\n", "Do something\n\non two paragraphs.\n",
        *fields(documented), ""]


def test_the_reference_shows_the_fields_of_the_classes_and_of_their_methods():
    assert document("Documented", Documented) == [
        "### `Documented()`\n", "Class.\n", "* `size`: its size.", "",
        "* `run(a)` — Run.", "    * `a`: first value.", "* `size` — Size.", ""]


def test_the_links_by_address_are_checked_too():
    assert source_of(SITE) == "README.md"
    assert source_of(SITE + "index.html#examples") == "README.md#examples"
    assert source_of(SITE + "docs/api.html#units") == "docs/api.md#units"
    assert source_of(SITE + "examples/benchmarks.py") == "examples/benchmarks.py"
    assert source_of(SITE + "examples.zip") == "examples"
    assert not SITE_FILE.match("https://github.com/laveneau/unigpu")


def test_the_readme_leads_to_the_repository_from_pypi():
    readme = ROOT / "README.md"
    assert local_links(readme) == []
    assert any(SITE_FILE.match(target) for target in links(readme))


def test_the_project_links_to_its_site():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    urls = project["urls"]
    assert urls["Homepage"] == SITE
    assert (ROOT / source_of(urls["Documentation"])).exists()


def test_the_site_is_served_at_its_address():
    assert re.search(rf"^site_url: {re.escape(SITE)}$",
                     (ROOT / "mkdocs.yml").read_text(encoding="utf-8"), re.MULTILINE)


def test_every_document_is_a_page_of_the_site():
    navigation = re.findall(r"^\s*- [^:]+: (\S+\.md)$",
                            (ROOT / "mkdocs.yml").read_text(encoding="utf-8"), re.MULTILINE)
    assert sorted(navigation) == sorted(str(d.relative_to(ROOT)) for d in DOCUMENTS)


def test_the_site_builds_without_warnings(tmp_path):
    pytest.importorskip("material")  # pip install -e ".[docs]"
    build = subprocess.run([sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir",
                            str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "NO_MKDOCS_2_WARNING": "1"})
    assert build.returncode == 0, build.stderr
    assert (tmp_path / "index.html").exists()
    assert list((tmp_path / "assets" / "stylesheets").glob("main.*.css"))  # the theme
    assert list((tmp_path / "assets" / "javascripts").glob("bundle.*.js"))
    assert (tmp_path / "examples" / "benchmarks.py").exists()
    assert (tmp_path / "notebooks" / "colab_gpu.ipynb").exists()
    with zipfile.ZipFile(tmp_path / "examples.zip") as examples:
        assert "examples/common.py" in examples.namelist()
    for address in site_addresses():
        assert (tmp_path / served_file(address)).is_file(), f"{address}: not served"
    for page in tmp_path.rglob("*.html"):
        assert not unrendered_lists(page.read_text(encoding="utf-8")), page.name


#: Paragraph or item of a list, up to its nested lists.
BLOCK = re.compile(r"<(p|li)>(.*?)(?:<[uo]l>|</\1>)", re.DOTALL)
LIST_MARKER = re.compile(r"\n\s*(?:[-*]|\d+\.) \S")


def unrendered_lists(page):
    """Lists or code blocks left as text: MkDocs needs a blank line before a list,
    and the content of an item indented by 4 spaces."""
    page = re.sub(r"<pre.*?</pre>", "", page, flags=re.DOTALL)
    return [block for _, block in BLOCK.findall(page)
            if LIST_MARKER.search(block) or "```" in block]


def test_unrendered_lists_are_detected():
    assert unrendered_lists("<p>Results:\n* first\n* second</p>")
    assert unrendered_lists("<li>Install:\n<code>```bash</code></li>")
    assert not unrendered_lists("<ul><li>first</li><li>second<ol><li>a</li></ol></li></ul>")
    assert not unrendered_lists("<p>a - b</p><pre><code>* not a list\n</code></pre>")


def test_an_archive_holds_the_files_of_its_folder_without_the_caches(tmp_path):
    folder = tmp_path / "examples"
    for name in ("common.py", "sub/data.txt", "__pycache__/common.pyc"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(name)
    archive(folder, tmp_path / "examples.zip")
    with zipfile.ZipFile(tmp_path / "examples.zip") as examples:
        assert examples.namelist() == ["examples/common.py", "examples/sub/data.txt"]
        assert examples.read("examples/sub/data.txt") == b"sub/data.txt"


def test_every_installation_page_is_listed_in_install_md():
    listed = set(local_links(ROOT / "INSTALL.md"))
    pages = sorted((ROOT / "docs" / "install").glob("*.md"))
    assert pages
    for page in pages:
        assert f"docs/install/{page.name}" in listed, page.name


def test_install_md_describes_every_installation_option():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    text = (ROOT / "INSTALL.md").read_text(encoding="utf-8")
    for option in project["optional-dependencies"]:
        assert f"`{option}`" in text, option


def test_the_ipad_apps_install_unigpu_with_pip():
    """The iPad needs no copy of the repository."""
    text = (ROOT / "docs" / "testing-ipad-colab.md").read_text(encoding="utf-8")
    assert "Download source code" not in text and "autotest.py" not in text
    assert 'pip install "unigpu[metal-rubicon]"' in text  # a-Shell, Pyto, Code App
    assert '%pip install "unigpu[metal-rubicon]"' in text  # Carnets, Juno
    assert "StaSh" in text and "pip install unigpu" in text  # Pythonista
