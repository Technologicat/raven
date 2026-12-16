"""Unit tests for raven.common.docwrite: a document written in each format, read back with `docextract`."""

import pytest

from raven.common import docextract, docwrite

BLOCKS = [docwrite.heading(1, "Clusters"),
          docwrite.heading(2, "Cluster 7"),
          docwrite.paragraph(docwrite.bold("Themes:"), " chatbots, LLMs"),
          docwrite.bullets(["A first title", [docwrite.bold("2023"), " a second title"]])]


@pytest.mark.parametrize("fmt", docwrite.FORMATS)
def test_every_format_reads_back_with_its_text(fmt, tmp_path):
    path = tmp_path / f"report.{fmt}"
    docwrite.write_document(path, BLOCKS)
    text = docextract.extract_text(path)
    for piece in ("Clusters", "Cluster 7", "Themes:", "chatbots, LLMs", "A first title", "2023", "a second title"):
        assert piece in text, (fmt, piece, text)


def test_markdown_marks_headings_bold_and_bullets(tmp_path):
    path = tmp_path / "report.md"
    docwrite.write_document(str(path), BLOCKS)  # a string path works as well as a `Path`
    text = path.read_text(encoding="utf-8")
    assert "# Clusters" in text and "## Cluster 7" in text
    assert "**Themes:** chatbots, LLMs" in text
    assert "- **2023** a second title" in text


def test_docx_has_real_headings_and_bold(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "report.docx"
    docwrite.write_document(path, BLOCKS)
    paragraphs = docx.Document(str(path)).paragraphs
    assert paragraphs[0].style.name == "Heading 1" and paragraphs[1].style.name == "Heading 2"
    themes = paragraphs[2]
    assert themes.runs[0].bold and not themes.runs[1].bold, "control: the plain run is not bold"


LINKED = [docwrite.paragraph("See ", docwrite.link("https://doi.org/10.1000/xyz"), " and ",
                             docwrite.link("https://example.org", text="the [site]"))]


def test_markdown_links_are_autolinks_or_inline_links(tmp_path):
    path = tmp_path / "links.md"
    docwrite.write_document(path, LINKED)
    text = path.read_text(encoding="utf-8")
    assert "See <https://doi.org/10.1000/xyz> and [the \\[site\\]](https://example.org)" in text


def test_docx_links_are_hyperlinks(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "links.docx"
    docwrite.write_document(path, LINKED)
    paragraph = docx.Document(str(path)).paragraphs[0]
    assert [(h.address, h.text) for h in paragraph.hyperlinks] == [("https://doi.org/10.1000/xyz",
                                                                    "https://doi.org/10.1000/xyz"),
                                                                   ("https://example.org", "the [site]")]
    assert paragraph.text == "See https://doi.org/10.1000/xyz and the [site]", "the text around them stays in place"


def test_odt_links_are_hyperlinks(tmp_path):
    pytest.importorskip("odf")
    from odf.opendocument import load
    from odf.text import A
    path = tmp_path / "links.odt"
    docwrite.write_document(path, LINKED)
    anchors = load(str(path)).text.getElementsByType(A)
    assert [(a.getAttribute("href"), str(a)) for a in anchors] == [("https://doi.org/10.1000/xyz",
                                                                    "https://doi.org/10.1000/xyz"),
                                                                   ("https://example.org", "the [site]")]


def test_an_unknown_extension_is_refused(tmp_path):
    with pytest.raises(ValueError):
        docwrite.write_document(tmp_path / "report.pdf", BLOCKS)
