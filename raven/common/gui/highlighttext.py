"""Plain text, wrapped to a width, with what some regexes match drawn in another colour. For search highlighting.

Cheaper than the Markdown renderer, which lays out a long text slowly, and with nothing to escape: the text is taken
as it is. The words are wrapped here, each word's width measured once and kept, and each line is drawn as a row of
text segments, the matches in the highlight colour.

This module is licensed under the 2-clause BSD license, to facilitate integration anywhere.
"""

__all__ = ["wrap_lines", "add_highlighted_text"]

import threading

import dearpygui.dearpygui as dpg

from .. import utils as common_utils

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


def wrap_lines(text: str, width: float, *, word_width=None) -> list[str]:
    """`text` broken into lines no wider than `width` pixels in the default font, at its spaces, its own line breaks
    kept. A word wider than `width` gets a line of its own.

    `word_width`: how to measure a word, `word -> pixels`; the default font's width if not given.
    """
    word_width = word_width or _word_width
    space = word_width(" ")
    lines = []
    for paragraph in text.split("\n"):
        line, line_w = [], 0.0
        for word in paragraph.split(" "):
            w = word_width(word) if word else 0.0
            if line and line_w + space + w > width:
                lines.append(" ".join(line))
                line, line_w = [], 0.0
            line_w += (space if line else 0.0) + w
            line.append(word)
        lines.append(" ".join(line))
    return lines


def _get_no_spacing_theme():
    global _no_spacing_theme
    with _theme_lock:
        if _no_spacing_theme is None:  # explicit parents: callers build in background threads
            theme = dpg.add_theme()
            component = dpg.add_theme_component(dpg.mvAll, parent=theme)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, 0, category=dpg.mvThemeCat_Core, parent=component)
            _no_spacing_theme = theme
        return _no_spacing_theme


def add_highlighted_text(text: str, *, regexes, width: float, color, highlight_color, parent,
                         highlight_font=None, tag: int | str = 0) -> int | str:
    """Add `text` to `parent`, wrapped to `width` pixels, with what `regexes` match drawn in `highlight_color`.

    `regexes`: compiled patterns, or `None`s, as `raven.common.utils.compile_search_highlight_regexes` gives them.
    `color`, `highlight_color`: RGB or RGBA, 0-255.
    `highlight_font`: a DPG font for the matches too, such as a bold one; the default font if not given. A word holding
                      a match is then measured in it for the wrapping, so a wider face cannot push a line past `width`.

    The rows have no spacing between them, so the text takes the height a single wrapped text item would. Returns the
    group holding it, which takes `tag` if one is given.
    """
    group = dpg.add_group(tag=tag, parent=parent)

    def word_width(word: str) -> float:
        if highlight_font is not None and common_utils.search_highlight_spans(word, regexes):
            return _word_width(word, highlight_font)
        return _word_width(word)
    for line in wrap_lines(text, width, word_width=word_width):
        row = dpg.add_group(horizontal=True, horizontal_spacing=0, parent=group)
        position = 0
        for start, end in common_utils.search_highlight_spans(line, regexes):
            if start > position:
                dpg.add_text(line[position:start], color=color, parent=row)
            match = dpg.add_text(line[start:end], color=highlight_color, parent=row)
            if highlight_font is not None:
                dpg.bind_item_font(match, highlight_font)
            position = end
        if position < len(line) or not line:
            dpg.add_text(line[position:], color=color, parent=row)
    dpg.bind_item_theme(group, _get_no_spacing_theme())
    return group
