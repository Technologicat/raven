"""Unit tests for raven.common.gui.highlighttext: its word wrapping, and the widget it builds, emphasis included."""

import re

import pytest

dpg = pytest.importorskip("dearpygui.dearpygui", reason="dearpygui not installed (GUI toolkit absent in CI)")

from raven.common.gui import highlighttext  # noqa: E402 -- after importorskip by design


@pytest.fixture(scope="module")
def dpg_context():
    """A DPG context with an unmapped viewport, torn down after the module."""
    dpg.create_context()
    dpg.create_viewport(width=400, height=300)  # never shown: these tests must not steal focus
    dpg.setup_dearpygui()
    yield
    dpg.destroy_context()


@pytest.fixture
def monospace(monkeypatch):
    """Every character 10 px wide, so a test can say where the lines break."""
    monkeypatch.setattr(highlighttext, "_word_width", lambda word, font=None: 10.0 * len(word))


class TestWrapping:
    def test_lines_break_at_spaces_within_the_width(self, monospace):
        assert highlighttext.wrap_lines("aaa bbb ccc", width=75.0) == ["aaa bbb", "ccc"]  # 30 + 10 + 30 = 70 fits

    def test_a_word_wider_than_the_width_gets_a_line_of_its_own(self, monospace):
        assert highlighttext.wrap_lines("a bbbbbbbbbb c", width=50.0) == ["a", "bbbbbbbbbb", "c"]

    def test_the_text_s_own_line_breaks_are_kept(self, monospace):
        assert highlighttext.wrap_lines("one\ntwo", width=500.0) == ["one", "two"]


class TestWidget:
    def test_the_matches_are_segments_of_their_own_in_the_highlight_colour(self, dpg_context, monospace):
        window = dpg.add_window()
        try:
            group = highlighttext.add_highlighted_text("split water here", regexes=(re.compile("(water)"),),
                                                       width=500.0, color=(100, 100, 100),
                                                       highlight_color=(255, 0, 0), parent=window)
            (row,) = dpg.get_item_children(group, slot=1)
            segments = [(dpg.get_value(item), [round(255 * c) for c in dpg.get_item_configuration(item)["color"][:3]])
                        for item in dpg.get_item_children(row, slot=1)]
            assert segments == [("split ", [100, 100, 100]), ("water", [255, 0, 0]), (" here", [100, 100, 100])]
        finally:
            dpg.delete_item(window)

    def test_a_line_per_row(self, dpg_context, monospace):
        window = dpg.add_window()
        try:
            group = highlighttext.add_highlighted_text("aaa bbb ccc", regexes=(None,), width=75.0, color=(1, 2, 3),
                                                       highlight_color=(255, 0, 0), parent=window)
            assert len(dpg.get_item_children(group, slot=1)) == 2
        finally:
            dpg.delete_item(window)


class TestEmphasis:
    FONTS = {"italic": "I", "bold": "B", "bold_italic": "BI"}  # stand-ins, recorded rather than bound

    @pytest.fixture
    def bound_fonts(self, monkeypatch):
        bound = {}
        monkeypatch.setattr(highlighttext.dpg, "bind_item_font", lambda item, font: bound.__setitem__(item, font))
        return bound

    def segments(self, text, bound, *, regexes=(None,), highlight_bold=False, emphasis=True):
        window = dpg.add_window()
        try:
            group = highlighttext.add_highlighted_text(text, regexes=regexes, width=500.0, color=(100, 100, 100),
                                                       highlight_color=(255, 0, 0), parent=window,
                                                       emphasis=emphasis, fonts=self.FONTS,
                                                       highlight_bold=highlight_bold)
            (row,) = dpg.get_item_children(group, slot=1)
            return [(dpg.get_value(item), bound.get(item)) for item in dpg.get_item_children(row, slot=1)]
        finally:
            dpg.delete_item(window)

    def test_each_style_is_drawn_in_its_font_without_its_delimiters(self, dpg_context, monospace, bound_fonts):
        assert self.segments("a *b* **c** ***d***", bound_fonts) == [("a ", None), ("b", "I"), (" ", None), ("c", "B"),
                                                                     (" ", None), ("d", "BI")]

    def test_without_emphasis_the_delimiters_are_text(self, dpg_context, monospace, bound_fonts):
        """Control for the test above."""
        assert self.segments("a *b*", bound_fonts, emphasis=False) == [("a *b*", None)]

    def test_a_match_in_italic_is_bold_italic_and_matches_are_found_without_the_delimiters(self, dpg_context, monospace,
                                                                                           bound_fonts):
        regexes = (re.compile("(vitro c)"),)  # spans the end of the italic run, so it must see the plain text
        assert self.segments("*in vitro* case", bound_fonts, regexes=regexes, highlight_bold=True) == [
            ("in ", "I"), ("vitro", "BI"), (" c", "B"), ("ase", None)]
