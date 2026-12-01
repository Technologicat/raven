"""Plain text, wrapped to a width, with what some regexes match drawn in another colour. For search highlighting.

Cheaper than the Markdown renderer, which lays out a long text slowly. The text is taken as it is, except that it may
carry Markdown emphasis (`raven.common.text.emphasis`), drawn in italic, bold or bold italic. The words are wrapped
here, each word's width measured once and kept, and each line is drawn as a row of text segments, the matches in the
highlight colour.

This module is licensed under the 2-clause BSD license, to facilitate integration anywhere.
"""

__all__ = ["wrap_lines", "add_highlighted_text"]

import threading

import dearpygui.dearpygui as dpg

from .. import utils as common_utils
from ..text import emphasis as emphasis_markup

_word_widths: dict[tuple, float] = {}  # a word's width, by (font, word), measured once and kept
_no_spacing_theme = None  # DPG ID of the theme laying the rows out with no spacing, made on first use
_theme_lock = threading.Lock()


def _word_width(word: str, font=None) -> float:
    try:
        return _word_widths[(font, word)]
    except KeyError:
        maybe_size = dpg.get_text_size(word, font=font) if font is not None else dpg.get_text_size(word)
        w = _word_widths[(font, word)] = maybe_size[0] if maybe_size else 10.0 * len(word)  # a guess, if DPG cannot say yet
        return w


def _line_spans(text: str, width: float, measure, space_width: float) -> list[tuple[int, int]]:
    """Where `text` breaks into lines no wider than `width`: `(start, end)` of each line, as offsets into `text`.

    `measure`: `(start, end) -> pixels`, the width of the word at those offsets.
    """
    spans = []
    offset = 0  # where the current paragraph starts
    for paragraph in text.split("\n"):
        maybe_line_start, line_end, line_width = None, offset, 0.0
        position = offset
        for word in paragraph.split(" "):
            start, end = position, position + len(word)
            word_width = measure(start, end) if word else 0.0
            if maybe_line_start is not None and line_width + space_width + word_width > width:
                spans.append((maybe_line_start, line_end))
                maybe_line_start = None
            if maybe_line_start is None:
                maybe_line_start, line_width = start, word_width
            else:
                line_width += space_width + word_width
            line_end = end
            position = end + 1  # past the space
        spans.append((maybe_line_start if maybe_line_start is not None else offset, line_end))
        offset += len(paragraph) + 1  # past the line break
    return spans


def wrap_lines(text: str, width: float, *, word_width=None) -> list[str]:
    """`text` broken into lines no wider than `width` pixels in the default font, at its spaces, its own line breaks
    kept. A word wider than `width` gets a line of its own.

    `word_width`: how to measure a word, `word -> pixels`; the default font's width if not given.
    """
    word_width = word_width or _word_width
    return [text[start:end] for start, end in _line_spans(text, width, lambda start, end: word_width(text[start:end]),
                                                          word_width(" "))]


def _get_no_spacing_theme():
    global _no_spacing_theme
    with _theme_lock:
        if _no_spacing_theme is None:  # explicit parents: callers build in background threads
            theme = dpg.add_theme()
            component = dpg.add_theme_component(dpg.mvAll, parent=theme)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, 0, category=dpg.mvThemeCat_Core, parent=component)
            _no_spacing_theme = theme
        return _no_spacing_theme


def _combined(style: str | None, bold: bool) -> str | None:
    """`style` (one of `raven.common.text.emphasis.STYLES`) made bold too, if `bold`."""
    if not bold:
        return style
    return "bold_italic" if style in ("italic", "bold_italic") else "bold"


def add_highlighted_text(text: str, *, regexes, width: float, color, highlight_color, parent,
                         emphasis: bool = False, fonts: dict | None = None, highlight_bold: bool = False,
                         tag: int | str = 0) -> int | str:
    """Add `text` to `parent`, wrapped to `width` pixels, with what `regexes` match drawn in `highlight_color`.

    `regexes`: compiled patterns, or `None`s, as `raven.common.utils.compile_search_highlight_regexes` gives them.
               They are matched against the text as a reader sees it, without its emphasis delimiters.
    `color`, `highlight_color`: RGB or RGBA, 0-255.
    `emphasis`: whether `text` carries Markdown emphasis to draw (`raven.common.text.emphasis`).
    `fonts`: DPG fonts by style, `{"italic": ..., "bold": ..., "bold_italic": ...}`, for the emphasis and for bold
             matches. A style missing from it is drawn in the default font.
    `highlight_bold`: whether the matches are bold too; a match inside italic is then bold italic.

    Each word is measured in the font it is drawn in, so a wider face cannot push a line past `width`. The rows have
    no spacing between them, so the text takes the height a single wrapped text item would. Returns the group holding
    it, which takes `tag` if one is given.
    """
    fonts = fonts or {}
    if emphasis:
        runs = emphasis_markup.parse(text)
        plain = "".join(run for run, _style in runs)
        styles = [style for run, style in runs for _ in run]
    else:
        plain, styles = text, [None] * len(text)
    matched = [False] * len(plain)
    for start, end in common_utils.search_highlight_spans(plain, regexes):
        matched[start:end] = [True] * (end - start)

    def style_at(k: int) -> str | None:
        return _combined(styles[k], highlight_bold and matched[k])

    def measure(start: int, end: int) -> float:
        # A word mixing faces is measured in the widest it uses: bold italic, bold, italic, regular.
        word_styles = {style_at(k) for k in range(start, end)}
        for style in ("bold_italic", "bold", "italic"):
            if style in word_styles:
                return _word_width(plain[start:end], fonts.get(style))
        return _word_width(plain[start:end])

    group = dpg.add_group(tag=tag, parent=parent)
    for line_start, line_end in _line_spans(plain, width, measure, _word_width(" ")):
        row = dpg.add_group(horizontal=True, horizontal_spacing=0, parent=group)
        if line_start == line_end:  # an empty line keeps its height
            dpg.add_text("", color=color, parent=row)
            continue
        run_start = line_start
        for k in range(line_start + 1, line_end + 1):
            if k < line_end and (style_at(k), matched[k]) == (style_at(run_start), matched[run_start]):
                continue
            segment = dpg.add_text(plain[run_start:k], color=highlight_color if matched[run_start] else color, parent=row)
            maybe_font = fonts.get(style_at(run_start))
            if maybe_font is not None:
                dpg.bind_item_font(segment, maybe_font)
            run_start = k
    dpg.bind_item_theme(group, _get_no_spacing_theme())
    return group
