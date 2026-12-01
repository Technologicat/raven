"""Unit tests for raven.common.gui.highlighttext: its word wrapping, and the widget it builds."""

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
