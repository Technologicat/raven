"""A button that opens a folder in the operating system's file manager: where something was just saved, or a folder an
app keeps its data in.

`FolderButton` flashes green once the file manager has been asked to open the folder, and red, with the reason in the
log, if it could not be. Beside a save button it opens the folder of the file last saved from there, and stays disabled
until something has been saved (`set_file`); given a `get_folder` instead, it opens whatever that names at the time of
the click.

This module is licensed under the 2-clause BSD license, to facilitate integration anywhere.
"""

__all__ = ["FolderButton"]

import logging
logger = logging.getLogger(__name__)

import pathlib
from typing import Callable

import dearpygui.dearpygui as dpg

from .. import utils as common_utils
from ...vendor.IconsFontAwesome6 import IconsFontAwesome6 as fa  # https://github.com/juliettef/IconFontCppHeaders
from . import animation as gui_animation
from . import tooltip as gui_tooltip


class FolderButton:
    """A button opening a folder in the file manager, with a tooltip, in the current DPG container.

    `tag`: the button's DPG tag.
    `caption`: its tooltip, such as "Open the folder of the last saved histogram".
    `icon_font`: the font the icon is drawn in, such as `themes_and_fonts.icon_font_solid`.
    `get_folder`: called at click time for the folder to open, for a fixed folder or one read fresh. Without it the
                  folder is the last one `set_file` or `set_folder` gave, and the button is disabled until then.
    `ensure_exists`: create the folder before opening it, for one that may not exist yet on a fresh install.
    `ok_message`: what the tooltip says during the success flash.
    `duration`: the flash's length, in seconds.
    `width`, `indent`: as for `dpg.add_button`.
    `plain_tooltip`: an ImGui tooltip in place of the self-sizing `tooltip.Tooltip`, for a button inside a non-modal
                     window: `Tooltip` is a window of its own, and ImGui keeps windows in focus order, so once the
                     enclosing window has been clicked the tooltip would sit beneath it.
    """
    def __init__(self, *, tag: str, caption: str, icon_font, get_folder: Callable[[], str | pathlib.Path] | None = None,
                 ensure_exists: bool = False, ok_message: str = "Opened folder", duration: float = 1.0,
                 width: int = 0, indent: int = -1, icon: str = fa.ICON_FOLDER_OPEN, plain_tooltip: bool = False):
        self.tag = tag
        self._get_folder = get_folder
        self._folder = None
        self._ensure_exists = ensure_exists
        self._ok_message = ok_message
        self._duration = duration
        dpg.add_button(label=icon, tag=tag, width=width, indent=indent, enabled=get_folder is not None)
        dpg.bind_item_font(tag, icon_font)
        dpg.bind_item_theme(tag, "disablable_widget_theme")  # tag
        # The callback is bound after the tooltip exists, since a click flashes it.
        if plain_tooltip:
            self.tooltip = dpg.add_tooltip(tag)
            self._tooltip_text = dpg.add_text(caption, parent=self.tooltip)
        else:
            self.tooltip = gui_tooltip.Tooltip(tag, caption)
            self._tooltip_text = None
        dpg.set_item_callback(tag, lambda: self.open())

    def set_file(self, path: str | pathlib.Path) -> None:
        """Remember the folder of `path`, a file just saved, as the one to open, and enable the button. Safe to call from
        a background thread, as DPG allows."""
        self.set_folder(pathlib.Path(path).expanduser().resolve().parent)

    def set_folder(self, folder: str | pathlib.Path) -> None:
        """Remember `folder` as the one to open, and enable the button."""
        self._folder = pathlib.Path(folder)
        if dpg.does_item_exist(self.tag):
            dpg.enable_item(self.tag)

    def folder(self) -> pathlib.Path | None:
        """The folder a click opens now, or `None` if there is none yet."""
        if self._get_folder is not None:
            return pathlib.Path(self._get_folder())
        return self._folder

    def open(self) -> None:
        """Open the folder in the file manager, flashing the button green, or red if it could not be."""
        # The `try` covers opening the folder and nothing else, so that a fault in the acknowledgment is not reported as
        # the folder having failed to open; and one flash, outside it.
        try:
            folder = self.folder()
            if folder is None:
                raise OSError("no folder to open yet")
            if self._ensure_exists:
                common_utils.create_directory(folder)
            common_utils.open_in_file_manager(folder)
            ok, message = True, self._ok_message
        except Exception as exc:  # noqa: BLE001 -- opening a folder must never crash the GUI
            logger.error(f"FolderButton.open: instance '{self.tag}': {type(exc)}: {exc}")
            ok, message = False, "Couldn't open folder"
        gui_animation.flash_button(button=self.tag, tooltip=self.tooltip, text=self._tooltip_text, ok=ok,
                                   message=message, duration=self._duration)
