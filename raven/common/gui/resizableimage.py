"""An image in a window the user can resize, its texture following the size: for a figure drawn to fit its window.

A DPG texture's size is fixed when it is made, so an image of a new size gets a new texture, made from the image
itself so that nothing is shown before it has its content, and the old one is deleted a frame later. The window
sizes itself to the first image; from then on the user sizes it, and `ResizableImage.available_size` says how much
room it leaves for the image, measured once as what the window takes around it (title bar, padding, anything
below).

This module is licensed under the 2-clause BSD license, to facilitate integration anywhere.
"""

__all__ = ["ResizableImage"]

import array

import numpy as np

import dearpygui.dearpygui as dpg

from . import utils as guiutils


class ResizableImage:
    """The texture behind an image widget in a resizable window, replaced when the image's size changes.

    `window`, `image`: DPG tags or IDs of the window, and of the image widget in it. The window should be created with
        `autosize=True`; `measure_margins` turns that off once it has measured.
    `texture`: the image widget's texture when the window is built, a raw float RGBA texture of `default_size`.
    `texture_registry`: where to make the textures replacing it.
    `default_size`: `(w, h)` in pixels, the image's size until the window's margins are known.
    `min_size`: `(w, h)` in pixels, the least `available_size` reports.

    The methods that make or delete textures, or wait for a frame, are for a background thread: the render loop's
    own thread cannot wait for a frame to finish.
    """

    def __init__(self, *, window, image, texture, texture_registry, default_size: tuple[int, int],
                 min_size: tuple[int, int] = (64, 64)):
        self.window = window
        self.image = image
        self.texture_registry = texture_registry
        self.default_size = tuple(default_size)
        self.min_size = tuple(min_size)
        self._texture = texture
        self._buffer = None  # what `_texture` was made or last set from: a raw texture reads its caller's buffer
        self._texture_size = tuple(default_size)
        self._display_size = tuple(default_size)
        self._display_requests = 0  # how many times `set_display_size` has been called, to tell whether one came meanwhile
        self._margins = None  # (w, h) the window takes around the image, once measured

    def _get_margins_known(self) -> bool:
        return self._margins is not None
    margins_known = property(fget=_get_margins_known,
                             doc="Whether the window's margins have been measured, so that the user sizes the window.")

    def _get_margins(self) -> tuple[int, int] | None:
        return self._margins
    margins = property(fget=_get_margins,
                       doc="`(w, h)` the window takes around the image, in pixels, once measured; `None` before.")

    def _get_display_size(self) -> tuple[int, int]:
        return self._display_size
    display_size = property(fget=_get_display_size, doc="`(w, h)`, the size the image is shown at, in pixels.")

    def available_size(self) -> tuple[int, int]:
        """`(w, h)`, what the window leaves for the image now, in pixels; `default_size` until the margins are known."""
        if self._margins is None or not dpg.does_item_exist(self.window):
            return self.default_size
        window_w, window_h = guiutils.get_widget_size(self.window)
        return (max(self.min_size[0], int(window_w - self._margins[0])),
                max(self.min_size[1], int(window_h - self._margins[1])))

    def show(self, image: np.ndarray, *, display_size: tuple[int, int] | None = None) -> None:
        """Show `image`, an `[h, w, 4]` float RGBA array in [0, 1], at `display_size` (by default its own size).

        In the texture shown if its size is the same; else in a new texture made from the image, which replaces that
        one. Background thread only: an old texture is deleted after a frame, once nothing draws it.
        """
        image = np.ascontiguousarray(image, dtype=np.float32)
        h, w = image.shape[:2]
        display_size = tuple(display_size) if display_size is not None else (w, h)
        requests_before = self._display_requests
        if (w, h) == self._texture_size:
            self._buffer = array.array("f", image.ravel())
            dpg.set_value(self._texture, self._buffer)
            if display_size != self._display_size:
                dpg.configure_item(self.image, width=display_size[0], height=display_size[1])
                self._display_size = display_size
            return
        old, old_buffer = self._texture, self._buffer
        # Made from the image itself, so it never holds anything else. A buffer of exactly the texture's size: a short
        # one is read past its end. Kept for the texture's lifetime, a raw texture reading the caller's buffer.
        buffer = image
        texture = dpg.add_raw_texture(width=w, height=h, default_value=buffer, format=dpg.mvFormat_Float_rgba,
                                      parent=self.texture_registry)
        # The image switches to the new texture only once it has been uploaded, which takes a frame or two; until then
        # the old one stays on screen, stretched to the new size, and nothing blank is ever shown.
        for _ in range(2):
            guiutils.split_frame(operation="ResizableImage.show", required=False)
        self._texture, self._buffer, self._texture_size = texture, buffer, (w, h)
        # A window resized while the texture uploaded has stretched the image to a newer size than this one was drawn
        # for; showing it at its own would shrink the image back for a frame, until the next resize stretched it again.
        if self._display_requests != requests_before:
            display_size = self._display_size
        dpg.configure_item(self.image, texture_tag=texture, width=display_size[0], height=display_size[1])
        self._display_size = display_size
        guiutils.split_frame(operation="ResizableImage.show", required=False)
        with guiutils.nonexistent_ok():
            dpg.delete_item(old)
        del old_buffer  # only now, nothing drawing the old texture

    def set_display_size(self, display_size: tuple[int, int]) -> None:
        """Show the current texture at `display_size`, scaling it, without redrawing it."""
        display_size = tuple(display_size)
        self._display_requests += 1
        if display_size != self._display_size:
            dpg.configure_item(self.image, width=display_size[0], height=display_size[1])
            self._display_size = display_size

    def keep_window_in_viewport(self) -> None:
        """Move the window inside the viewport, and shrink it where it is larger, so that its edges stay within reach.
        A window resized past the viewport's edge has its grip outside, where it cannot be taken again. Call when a
        resize ends."""
        if not dpg.does_item_exist(self.window):
            return
        viewport_w, viewport_h = dpg.get_viewport_client_width(), dpg.get_viewport_client_height()
        window_w, window_h = guiutils.get_widget_size(self.window)
        x, y = dpg.get_item_pos(self.window)
        w, h = min(window_w, viewport_w), min(window_h, viewport_h)
        x, y = max(0, min(x, viewport_w - w)), max(0, min(y, viewport_h - h))
        if (w, h) != (window_w, window_h):
            dpg.configure_item(self.window, width=int(w), height=int(h))
        if [x, y] != list(dpg.get_item_pos(self.window)):
            dpg.set_item_pos(self.window, [int(x), int(y)])

    def measure_margins(self) -> None:
        """Measure what the window takes around the image, and from then on let the user size the window. Call after
        showing the window, the first time; later calls do nothing. Background thread only."""
        if self._margins is not None:
            return
        for _ in range(2):  # a self-sizing window's size follows its content a frame late
            guiutils.split_frame(operation="ResizableImage.measure_margins", required=False)
        window_w, window_h = guiutils.get_widget_size(self.window)
        image_w, image_h = guiutils.get_widget_size(self.image)
        if not (window_w and image_w):  # not laid out yet; the next call tries again
            return
        self._margins = (window_w - image_w, window_h - image_h)
        dpg.configure_item(self.window, autosize=False, width=window_w, height=window_h)
