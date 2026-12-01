"""Markdown emphasis, and nothing else: `*italic*`, `**bold**`, `***bold italic***`, and `\\*` for a literal asterisk.

For text that carries emphasis as Markdown but is otherwise plain, as the Visualizer's titles and abstracts do
(`raven.common.utils.unicodize_basic_markup` writes HTML and LaTeX emphasis that way). A view drawing such text in
fonts of its own takes the styled runs from `parse`; anything wanting the plain text, such as a search or an export,
takes `strip`.

A delimiter must hug its text, so "a * b * c" is not emphasis, and a lone asterisk, as in a footnote mark, stays
literal. Text written before literal asterisks were escaped can still pair two of them by accident, as Markdown
would.
"""

__all__ = ["STYLES", "escape", "parse", "strip"]

import re

STYLES = (None, "italic", "bold", "bold_italic")  # `None` is the regular face

_ESCAPED = ""  # a private-use character standing in for an escaped asterisk while the delimiters are read

# The three runs, longest delimiter first, each hugging its text.
_EMPHASIS = re.compile(r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*"
                       r"|\*\*(?=\S)(.+?)(?<=\S)\*\*"
                       r"|\*(?=\S)(.+?)(?<=\S)\*")

_COMBINED = {(None, "italic"): "italic", (None, "bold"): "bold", (None, "bold_italic"): "bold_italic",
             ("bold", "italic"): "bold_italic", ("italic", "bold"): "bold_italic"}


def escape(text: str) -> str:
    """`text` with each asterisk escaped, so that none of them reads as emphasis."""
    return text.replace("*", "\\*")


def parse(text: str) -> list[tuple[str, str | None]]:
    """`text` as runs of `(text, style)`, its emphasis delimiters and escapes removed; `style` is one of `STYLES`.

    Emphasis may nest one level: in `**bold with *italic* inside**`, the inner run is bold italic.
    """
    return [(run.replace(_ESCAPED, "*"), style) for run, style in _parse(text.replace("\\*", _ESCAPED), None)]


def _parse(text: str, outer: str | None) -> list[tuple[str, str | None]]:
    runs = []
    position = 0
    for match in _EMPHASIS.finditer(text):
        if match.start() > position:
            runs.append((text[position:match.start()], outer))
        bold_italic, bold, italic = match.groups()
        inner, style = ((bold_italic, "bold_italic") if bold_italic is not None
                        else (bold, "bold") if bold is not None
                        else (italic, "italic"))
        style = _COMBINED.get((outer, style), outer or style)
        if outer is None and style != "bold_italic":  # one level of nesting: italic inside bold, or bold inside italic
            runs.extend(_parse(inner, style))
        else:
            runs.append((inner, style))
        position = match.end()
    if position < len(text):
        runs.append((text[position:], outer))
    return [(run, style) for run, style in runs if run]


def strip(text: str) -> str:
    """`text` without its emphasis delimiters and escapes: the plain text a reader sees."""
    return "".join(run for run, _style in parse(text))
