"""Write a simple document — headings, paragraphs, bullet lists — as Markdown, Word or OpenDocument text.

The document is a list of blocks, and the format is the file's extension, as `raven.common.tabular` takes a table:

    blocks = [heading(1, "Clusters"),
              paragraph(bold("Themes:"), " chatbots, LLMs"),
              bullets(["A title", "Another title"])]
    write_document("report.docx", blocks)

`.md` is written by hand; `.docx` by `python-docx` and `.odt` by `odfpy`, the libraries `raven.common.docextract`
reads them with. That covers what a report needs and nothing more: no tables, images or links.

This module is licensed under the 2-clause BSD license, to facilitate integration anywhere.
"""

__all__ = ["FORMATS", "format_of",
           "heading", "bold", "paragraph", "bullets",
           "write_document"]

import pathlib
from typing import Iterable

FORMATS = ("md", "docx", "odt")


def format_of(path: str | pathlib.Path) -> str:
    """The format of `path`, from its extension: one of `FORMATS`. Raises `ValueError` for anything else."""
    fmt = pathlib.Path(path).suffix.lower().lstrip(".")
    if fmt not in FORMATS:
        raise ValueError(f"format_of: cannot write {pathlib.Path(path).suffix!r}; supported: {FORMATS}")
    return fmt


# A block is a tuple whose first item says what it is; a run, a piece of a paragraph, is `(text, is_bold)`.

def heading(level: int, text: str) -> tuple:
    """A heading, `level` 1 for the top."""
    return ("heading", level, text)


def bold(text: str) -> tuple[str, bool]:
    """A bold run, for `paragraph`."""
    return (text, True)


def _runs(parts) -> list[tuple[str, bool]]:
    return [(part, False) if isinstance(part, str) else part for part in parts]


def paragraph(*parts) -> tuple:
    """A paragraph of `parts`, each a string or a `bold` run."""
    return ("paragraph", _runs(parts))


def bullets(items: Iterable) -> tuple:
    """A bullet list, each item a string or a sequence of parts as `paragraph` takes them."""
    return ("bullets", [_runs([item]) if isinstance(item, str) else _runs(item) for item in items])


def write_document(path: str | pathlib.Path, blocks: Iterable[tuple]) -> None:
    """Write `blocks` to `path`, in the format its extension names (`FORMATS`)."""
    fmt = format_of(path)
    blocks = list(blocks)
    {"md": _write_md, "docx": _write_docx, "odt": _write_odt}[fmt](pathlib.Path(path), blocks)


def _md_runs(runs) -> str:
    return "".join(f"**{text}**" if is_bold else text for text, is_bold in runs)


def _write_md(path: pathlib.Path, blocks) -> None:
    out = []
    for block in blocks:
        if block[0] == "heading":
            out.append(f"{'#' * block[1]} {block[2]}\n")
        elif block[0] == "paragraph":
            out.append(f"{_md_runs(block[1])}\n")
        else:
            out.append("\n".join(f"- {_md_runs(item)}" for item in block[1]) + "\n")
    path.write_text("\n".join(out), encoding="utf-8")


def _write_docx(path: pathlib.Path, blocks) -> None:
    import docx  # here rather than at the top: only this format needs it

    document = docx.Document()
    for block in blocks:
        if block[0] == "heading":
            document.add_heading(block[2], level=min(block[1], 9))
            continue
        for runs, style in ([(block[1], None)] if block[0] == "paragraph" else
                            [(item, "List Bullet") for item in block[1]]):
            para = document.add_paragraph(style=style)
            for text, is_bold in runs:
                para.add_run(text).bold = is_bold
    document.save(str(path))


def _write_odt(path: pathlib.Path, blocks) -> None:
    from odf.opendocument import OpenDocumentText  # here rather than at the top: only this format needs it
    from odf.style import ListLevelProperties, ParagraphProperties, Style, TextProperties
    from odf.text import H, List, ListItem, ListLevelStyleBullet, ListStyle, P, Span

    document = OpenDocumentText()
    bold_style = Style(name="Bold", family="text")
    bold_style.addElement(TextProperties(fontweight="bold"))
    document.automaticstyles.addElement(bold_style)
    heading_styles = {}
    for level, size in ((1, "18pt"), (2, "15pt"), (3, "13pt")):
        style = Style(name=f"Heading_{level}", family="paragraph")
        style.addElement(TextProperties(fontweight="bold", fontsize=size))
        style.addElement(ParagraphProperties(margintop="0.25cm", marginbottom="0.1cm"))
        document.styles.addElement(style)
        heading_styles[level] = style
    bullet_style = ListStyle(name="Bullets")
    level_style = ListLevelStyleBullet(level=1, bulletchar="•")
    level_style.addElement(ListLevelProperties(spacebefore="0.4cm", minlabelwidth="0.4cm"))
    bullet_style.addElement(level_style)
    document.automaticstyles.addElement(bullet_style)

    def fill(element, runs):
        for text, is_bold in runs:
            if is_bold:
                element.addElement(Span(stylename=bold_style, text=text))
            else:
                element.addText(text)
        return element

    for block in blocks:
        if block[0] == "heading":
            level = min(block[1], 3)
            document.text.addElement(H(outlinelevel=level, stylename=heading_styles[level], text=block[2]))
        elif block[0] == "paragraph":
            document.text.addElement(fill(P(), block[1]))
        else:
            the_list = List(stylename=bullet_style)
            for item in block[1]:
                list_item = ListItem()
                list_item.addElement(fill(P(), item))
                the_list.addElement(list_item)
            document.text.addElement(the_list)
    document.save(str(path))
