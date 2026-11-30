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


def test_an_unknown_extension_is_refused(tmp_path):
    with pytest.raises(ValueError):
        docwrite.write_document(tmp_path / "report.pdf", BLOCKS)
