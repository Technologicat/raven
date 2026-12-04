"""Unit tests for raven.common.gui.folderbutton: a button that opens a folder in the file manager.

Run against a DPG context with an unmapped viewport, so no focus is taken; the file manager is stood in for, so nothing
is opened.
"""

import pytest

dpg = pytest.importorskip("dearpygui.dearpygui", reason="dearpygui not installed (GUI toolkit absent in CI)")

from raven.common.gui import animation, folderbutton  # noqa: E402 -- after importorskip by design
from raven.common.gui import tooltip as tooltip_module  # noqa: E402


@pytest.fixture(scope="module")
def dpg_context():
    """A DPG context with an unmapped viewport, torn down after the module."""
    dpg.create_context()
    dpg.create_viewport(width=400, height=300)  # never shown: these tests must not steal focus
    dpg.setup_dearpygui()
    with dpg.theme(tag="disablable_widget_theme"):  # what `guiutils.setup_themes` would have made
        pass
    yield
    dpg.destroy_context()


@pytest.fixture
def window(dpg_context):
    """Clears what a flash and a tooltip leave behind, after each test."""
    yield
    animation.animator.clear()
    tooltip_module._visible.clear()
    tooltip_module._pending.clear()


@pytest.fixture
def opened(monkeypatch):
    """The folders handed to the file manager, in order."""
    folders = []
    monkeypatch.setattr(folderbutton.common_utils, "open_in_file_manager", folders.append)
    return folders


def build(**kwargs):
    with dpg.window() as window:
        button = folderbutton.FolderButton(tag=f"fb_{id(window)}", caption="Open the folder", icon_font=0, **kwargs)
    return button


class TestBesideASave:
    def test_disabled_until_something_is_saved(self, window, opened):
        button = build()
        assert not dpg.is_item_enabled(button.tag)
        assert button.folder() is None

    def test_a_saved_file_enables_it_and_names_its_folder(self, window, opened, tmp_path):
        button = build()
        button.set_file(str(tmp_path / "figure.png"))  # a str as well as a Path
        assert dpg.is_item_enabled(button.tag)
        button.open()
        assert opened == [tmp_path.resolve()]

    def test_a_click_with_nothing_saved_opens_nothing(self, window, opened):
        build().open()
        assert opened == [], "no folder to open, so the file manager is not asked"


class TestAGivenFolder:
    def test_enabled_from_the_start_and_read_at_click_time(self, window, opened, tmp_path):
        where = {"folder": tmp_path / "a"}
        button = build(get_folder=lambda: where["folder"], ensure_exists=True)
        assert dpg.is_item_enabled(button.tag)
        where["folder"] = tmp_path / "b"
        button.open()
        assert opened == [tmp_path / "b"], "the folder is read when clicked, not when built"
        assert (tmp_path / "b").is_dir(), "`ensure_exists` made it"

    def test_a_failure_to_open_is_caught(self, window, monkeypatch, tmp_path):
        def refuse(folder):
            raise OSError("no file manager here")
        monkeypatch.setattr(folderbutton.common_utils, "open_in_file_manager", refuse)
        build(get_folder=lambda: tmp_path).open()  # reported in the log and by a red flash; no exception escapes


class TestThePlainTooltip:
    def test_it_is_an_imgui_tooltip_with_its_caption(self, window, opened, tmp_path):
        button = build(plain_tooltip=True, get_folder=lambda: tmp_path)
        assert dpg.get_item_type(button.tooltip) == "mvAppItemType::mvTooltip"
        assert dpg.get_value(button._tooltip_text) == "Open the folder"
        button.open()  # flashes the plain tooltip, its text naming what happened
        assert opened == [tmp_path]
