"""The documents lead somewhere: links to files and sections, installation options.

The installation pages point to each other and to sections of the guides: a
renamed heading or a moved file must break a test, not an installation.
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


def github_anchor(heading):
    """Anchor that GitHub gives to a heading: lower case, punctuation removed, spaces → -."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def text_of(document):
    """Text of a document, without its code blocks (their # are not headings)."""
    return CODE_BLOCK.sub("", document.read_text(encoding="utf-8"))


def local_links(document):
    prose = INLINE_CODE.sub("", INDENTED_CODE.sub("", text_of(document)))
    return [target for target in LINK.findall(prose) if not SCHEME.match(target)]


def test_anchors_are_those_of_github():
    assert github_anchor("6. Google Colab: NVIDIA GPU (also works from Safari on an iPad)") \
        == "6-google-colab-nvidia-gpu-also-works-from-safari-on-an-ipad"
    assert github_anchor("The `hip` option, **AMD**") == "the-hip-option-amd"


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda d: str(d.relative_to(ROOT)))
def test_links_lead_to_existing_files_and_sections(document):
    for target in local_links(document):
        path, _, anchor = target.partition("#")
        destination = (document.parent / path).resolve() if path else document
        assert destination.exists(), f"{target}: no such file"
        if anchor and destination.suffix == ".md":
            anchors = {github_anchor(h) for h in HEADING.findall(text_of(destination))}
            assert anchor in anchors, f"{target}: no such section in {destination.name}"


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
