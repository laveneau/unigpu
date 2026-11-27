"""The documents lead somewhere: links to files and sections, installation options.

The installation pages point to each other and to sections of the guides: a
renamed heading or a moved file must break a test, not an installation. The
README is also the page of the project on PyPI, where a relative link leads
nowhere: it links to the files of the repository by their address.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = sorted([ROOT / "README.md", ROOT / "INSTALL.md", *(ROOT / "docs").rglob("*.md")])
LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
CODE_BLOCK = re.compile(r"^[ \t]*```.*?^[ \t]*```", re.MULTILINE | re.DOTALL)
# kernel[blocks, threads](args) is not a link, in inline code or in an indented block
INLINE_CODE = re.compile(r"`[^`\n]*`")
INDENTED_CODE = re.compile(r"^(?: {4}|\t).*$", re.MULTILINE)
SCHEME = re.compile(r"[a-z]+:")  # https:, mailto:...
REPOSITORY = "https://gitlab.xlim.fr/unigpu/unigpu"
#: Address of a file or a folder of the repository, on its default branch.
REPOSITORY_FILE = re.compile(re.escape(REPOSITORY) + r"/-/(?:blob|tree)/main/([^#]+(?:#.*)?)$")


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
    for target in links(document):
        in_repository = REPOSITORY_FILE.match(target)
        if in_repository:
            targets.append((ROOT, in_repository.group(1)))
    return targets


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


def test_the_links_by_address_are_checked_too():
    assert REPOSITORY_FILE.match(REPOSITORY + "/-/blob/main/docs/api.md#units").group(1) \
        == "docs/api.md#units"
    assert REPOSITORY_FILE.match(REPOSITORY + "/-/tree/main/examples").group(1) == "examples"
    assert not REPOSITORY_FILE.match(REPOSITORY + "/-/blob/v0.3.0/LICENSE")


def test_the_readme_leads_to_the_repository_from_pypi():
    readme = ROOT / "README.md"
    assert local_links(readme) == []
    assert any(REPOSITORY_FILE.match(target) for target in links(readme))


def test_the_project_links_to_its_repository():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    urls = project["urls"]
    assert urls["Source"] == REPOSITORY
    assert REPOSITORY_FILE.match(urls["Documentation"])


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
