"""Write a simple document — headings, paragraphs, bullet lists, links — as Markdown, Word or OpenDocument text.

The document is a list of blocks, and the format is the file's extension, as `raven.common.tabular` takes a table:

    blocks = [heading(1, "Clusters"),
              paragraph(bold("Themes:"), " chatbots, LLMs"),
              bullets(["A title", ["Another title ", link("https://doi.org/10.1000/xyz")]])]
    write_document("report.docx", blocks)

`.md` is written by hand; `.docx` by `python-docx` and `.odt` by `odfpy`, the libraries `raven.common.docextract`
reads them with. That covers what a report needs and nothing more: no tables or images.

This module is licensed under the 2-clause BSD license, to facilitate integration anywhere.
"""

__all__ = ["FORMATS", "format_of",
           "heading", "bold", "link", "paragraph", "bullets",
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


# A block is a tuple whose first item says what it is; a run, a piece of a paragraph, is `(text, is_bold, maybe_url)`.

def heading(level: int, text: str) -> tuple:
    """A heading, `level` 1 for the top."""
    return ("heading", level, text)


def bold(text: str) -> tuple[str, bool, None]:
    """A bold run, for `paragraph`."""
    return (text, True, None)


def link(url: str, *, text: str | None = None) -> tuple[str, bool, str]:
    """A run that links to `url`, for `paragraph`: a reader clicks it to open `url`. Shown as `text`, or as `url`
    itself when `text` is `None`, which keeps the address readable on paper."""
    return (url if text is None else text, False, url)


def _runs(parts) -> list[tuple[str, bool, str | None]]:
    return [(part, False, None) if isinstance(part, str) else part for part in parts]


def paragraph(*parts) -> tuple:
    """A paragraph of `parts`, each a string, a `bold` run or a `link`."""
    return ("paragraph", _runs(parts))


def bullets(items: Iterable) -> tuple:
    """A bullet list, each item a string or a sequence of parts as `paragraph` takes them."""
    return ("bullets", [_runs([item]) if isinstance(item, str) else _runs(item) for item in items])


def write_document(path: str | pathlib.Path, blocks: Iterable[tuple]) -> None:
    """Write `blocks` to `path`, in the format its extension names (`FORMATS`)."""
    fmt = format_of(path)
    blocks = list(blocks)
    {"md": _write_md, "docx": _write_docx, "odt": _write_odt}[fmt](pathlib.Path(path), blocks)


def _md_run(text: str, is_bold: bool, maybe_url: str | None) -> str:
    if maybe_url is not None:
        # An autolink where the text is the address; otherwise an inline link, its text escaped where it would end early.
        if text == maybe_url:
            return f"<{maybe_url}>"
        escaped = text.replace("[", "\\[").replace("]", "\\]")
        return f"[{escaped}]({maybe_url})"
    return f"**{text}**" if is_bold else text


def _md_runs(runs) -> str:
    return "".join(_md_run(*run) for run in runs)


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
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph

    document = docx.Document()
    # python-docx's own way to relate a part to a URL (`relate_to`) scans every relationship the part already has
    # for a duplicate, and picks the next free rId by another scan, which makes a document of many links quadratic
    # in them. So the rIds are ours, one per distinct URL, in a namespace of their own (`rLink`) that the
    # template's `rId` ones cannot collide with, and added with `add_relationship`, which does no scan.
    rels = document.part.rels
    rel_ids: dict[str, str] = {}

    def relate(url: str) -> str:
        if url not in rel_ids:
            rel_id = f"rLink{len(rel_ids) + 1}"
            rels.add_relationship(RELATIONSHIP_TYPE.HYPERLINK, url, rel_id, is_external=True)
            rel_ids[url] = rel_id
        return rel_ids[url]

    def add_link(para, text: str, url: str) -> None:
        # python-docx has no call for writing a hyperlink, so build the element: a `w:hyperlink` pointing at an
        # external relationship, around a run drawn as a link conventionally is. Drawn directly rather than through
        # the "Hyperlink" character style, which python-docx's default template does not define.
        rel_id = relate(url)
        hyperlink = OxmlElement("w:hyperlink")
        hyperlink.set(qn("r:id"), rel_id)
        run = OxmlElement("w:r")
        props = OxmlElement("w:rPr")
        color = OxmlElement("w:color")
        color.set(qn("w:val"), "0563C1")
        underline = OxmlElement("w:u")
        underline.set(qn("w:val"), "single")
        props.append(color)
        props.append(underline)
        run.append(props)
        run_text = OxmlElement("w:t")
        run_text.text = text
        run_text.set(qn("xml:space"), "preserve")
        run.append(run_text)
        hyperlink.append(run)
        para._p.append(hyperlink)

    # A style set as its id on the element, each looked up once. Through `add_paragraph(style=...)`, every paragraph
    # looks up the styles part by scanning the relationships, which hold every link, and checks the style against
    # the default one: quadratic in the links again, and most of what is left of the time.
    bullet_style_id = document.styles["List Bullet"].style_id
    heading_style_ids = {level: document.styles[f"Heading {level}"].style_id for level in range(1, 10)}
    # A paragraph goes before the body's closing section properties, found once: `add_paragraph` searches the body
    # for them each time, which grows with the body.
    section_properties = document.element.body.sectPr

    def add_paragraph(maybe_style_id: str | None) -> Paragraph:
        p = OxmlElement("w:p")
        section_properties.addprevious(p)
        if maybe_style_id is not None:
            p.style = maybe_style_id
        return Paragraph(p, document._body)

    for block in blocks:
        if block[0] == "heading":
            add_paragraph(heading_style_ids[min(block[1], 9)]).add_run(block[2])
            continue
        for runs, maybe_style_id in ([(block[1], None)] if block[0] == "paragraph" else
                                     [(item, bullet_style_id) for item in block[1]]):
            para = add_paragraph(maybe_style_id)
            for text, is_bold, maybe_url in runs:
                if maybe_url is not None:
                    add_link(para, text, maybe_url)
                else:
                    para.add_run(text).bold = is_bold
    document.save(str(path))


def _write_odt(path: pathlib.Path, blocks) -> None:
    from odf.opendocument import OpenDocumentText  # here rather than at the top: only this format needs it
    from odf.style import ListLevelProperties, ParagraphProperties, Style, TextProperties
    from odf.text import A, H, List, ListItem, ListLevelStyleBullet, ListStyle, P, Span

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
        for text, is_bold, maybe_url in runs:
            if maybe_url is not None:
                element.addElement(A(type="simple", href=maybe_url, text=text))
            elif is_bold:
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
