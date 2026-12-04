"""Drag to select in the plotter: by rectangle, by lasso, or by painting with the brush.

A drag starts when the left mouse button goes down in the plot (`begin`), follows the mouse (`move`), and ends when
the button comes up (`end`). The selection follows it live, and goes into the undo history once, when it ends.

**Every mode turns its stroke into a set of records, which is then combined with the selection as it was when the
drag started**, by the modifier keys held at that moment: bare replaces it, Shift adds to it, Ctrl subtracts from it,
and Ctrl+Shift intersects with it. So a painted stroke accumulates the area it covers before it is combined, and
Ctrl+Shift keeps the selected records found anywhere along it.

A press that never moves past `gui_config.drag_select_click_threshold_pixels` is a click, and picks the records under
the brush at the cursor, in every mode. `on_frame` must be called every frame from the render loop: it samples the
mouse for the drag, and learns where the plot is on screen, so that a drag can carry on past the plot's edge.

The mode buttons live in the plotter panel; `build_mode_buttons` creates them there.
"""

__all__ = ["MODES",
           "get_mode", "set_mode", "cycle_mode",
           "build_mode_buttons",
           "combine",
           "points_in_rectangle", "points_in_polygon",
           "segment_samples",
           "is_dragging", "on_frame", "begin", "move", "end"]

import math
import threading
import logging
logger = logging.getLogger(__name__)

import numpy as np
import matplotlib.path

import dearpygui.dearpygui as dpg

from unpythonic import unbox
from unpythonic.env import env

from ..common.gui import utils as guiutils
from ..vendor.IconsFontAwesome6 import IconsFontAwesome6 as fa  # https://github.com/juliettef/IconFontCppHeaders

from . import config as visualizer_config
from . import displaystate
from . import plotter
from . import selection
from .app_state import app_state

gui_config = visualizer_config.gui_config

#: The selection modes, in the order their buttons appear.
MODES = ("rectangle", "lasso", "paint")

_MODE_BUTTONS = {"rectangle": "drag_select_rectangle_button",  # tag
                 "lasso": "drag_select_lasso_button",  # tag
                 "paint": "drag_select_paint_button"}  # tag
_MODE_ICONS = {"rectangle": fa.ICON_VECTOR_SQUARE,
               "lasso": fa.ICON_DRAW_POLYGON,
               "paint": fa.ICON_PAINTBRUSH}
_MODE_TOOLTIPS = {"rectangle": "Select by rectangle: drag a box around the records [Ctrl+R: next mode]",
                  "lasso": "Select by lasso: draw a loop around the records [Ctrl+R: next mode]",
                  "paint": "Select by painting: brush over the records [Ctrl+R: next mode]"}

_mode = "rectangle"

# The drag in progress, or `None`. The DPG callback thread starts, follows and ends it; the render loop appends to its
# `samples` (`on_frame`), under `_lock`, which also keeps the outline's ID and its drawing in step.
_lock = threading.RLock()
_drag = None
_screen_map = None  # `guiutils.PlotScreenMap` for the plot, made on the first `on_frame`
_outline_item = None  # DPG ID of the rectangle or lasso outline on the plot, or `None`


# --------------------------------------------------------------------------------
# Mode

def get_mode() -> str:
    """The current selection mode, one of `MODES`."""
    return _mode


def set_mode(mode: str) -> None:
    """Set the selection mode to `mode`, one of `MODES`, and show it on the mode buttons if they exist."""
    global _mode
    if mode not in MODES:
        raise ValueError(f"set_mode: unknown mode '{mode}'; expected one of {MODES}")
    _mode = mode
    for m, button in _MODE_BUTTONS.items():
        if dpg.does_item_exist(button):
            guiutils.set_toggled(button, m == mode)


def cycle_mode(direction: int = 1) -> None:
    """Set the next selection mode (`direction` 1), or the previous one (-1), in `MODES` order. Hotkey handler."""
    set_mode(MODES[(MODES.index(_mode) + direction) % len(MODES)])


def build_mode_buttons(themes_and_fonts: env) -> None:
    """Create the mode buttons, side by side, in the current DPG container stack."""
    with dpg.group(horizontal=True):
        for mode in MODES:
            button = _MODE_BUTTONS[mode]
            dpg.add_button(label=_MODE_ICONS[mode], tag=button, width=gui_config.toolbutton_w,
                           callback=lambda sender, app_data, user_data: set_mode(user_data), user_data=mode)
            dpg.bind_item_font(button, themes_and_fonts.icon_font_solid)
            with dpg.tooltip(button):
                dpg.add_text(_MODE_TOOLTIPS[mode])
    set_mode(_mode)


# --------------------------------------------------------------------------------
# Geometry (pure; testable without DPG)

def combine(base, stroke, mode: str) -> np.ndarray:
    """Combine the selection `base` with the records `stroke` by `mode`, and return the result, sorted.

    `base`, `stroke`: iterables of record indices (into `sorted_xxx`).
    `mode`: "replace", "add", "subtract" or "intersect", as `selection.keyboard_state_to_mode` gives.
    """
    base = set(int(i) for i in base)
    stroke = set(int(i) for i in stroke)
    if mode == "replace":
        result = stroke
    elif mode == "add":
        result = base | stroke
    elif mode == "subtract":
        result = base - stroke
    elif mode == "intersect":
        result = base & stroke
    else:
        raise ValueError(f"combine: unknown mode '{mode}'")
    return np.array(sorted(result), dtype=np.int64)


def points_in_rectangle(points: np.ndarray, corner0, corner1) -> np.ndarray:
    """Indices of the rows of `points` (shape `[n, 2]`) inside the axis-aligned rectangle between two opposite corners.

    The corners may be given in either order; points on the edges are inside.
    """
    (x0, y0), (x1, y1) = corner0, corner1
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    filt = ((points[:, 0] >= xmin) & (points[:, 0] <= xmax) &
            (points[:, 1] >= ymin) & (points[:, 1] <= ymax))
    return np.where(filt)[0]


def points_in_polygon(points: np.ndarray, vertices) -> np.ndarray:
    """Indices of the rows of `points` (shape `[n, 2]`) inside the polygon `vertices` (a sequence of `[x, y]`).

    The polygon closes itself, from the last vertex back to the first. Fewer than three vertices enclose nothing.
    """
    if len(vertices) < 3 or not len(points):
        return np.zeros((0,), dtype=np.int64)
    return np.where(matplotlib.path.Path(np.asarray(vertices, dtype=float)).contains_points(points))[0]


def segment_samples(p0, p1, *, step_pixels: float, pixels_per_data_unit_x: float, pixels_per_data_unit_y: float) -> list:
    """Points along the segment from `p0` to `p1` (in data space), at most `step_pixels` apart on screen.

    `p0` is not included and `p1` is, so consecutive segments of a stroke join without repeating a point. A brush
    stamped at each of them covers the whole segment when `step_pixels` is at most its radius, so a fast stroke
    leaves no gaps.
    """
    dx = (p1[0] - p0[0]) * pixels_per_data_unit_x
    dy = (p1[1] - p0[1]) * pixels_per_data_unit_y
    n = max(1, math.ceil(math.hypot(dx, dy) / step_pixels))
    return [(p0[0] + (p1[0] - p0[0]) * k / n, p0[1] + (p1[1] - p0[1]) * k / n) for k in range(1, n + 1)]


# --------------------------------------------------------------------------------
# The drag
#
# The mouse is sampled once per frame, in the render loop, and the callback thread works through the samples queued
# since it last ran. Reading the mouse in the callbacks instead goes wrong whenever they fall behind, which a
# selection update over thousands of records makes them do: a late callback reads where the mouse is *now*, so a
# fast curve comes out as a straight line, and one that runs after the release sees the button up and skips the
# move, so a quick drag reads as a click.

def is_dragging() -> bool:
    """Whether a drag-select is in progress."""
    return _drag is not None


def _pixel_distance(p0, p1, ppu_x: float, ppu_y: float) -> float:
    return math.hypot((p1[0] - p0[0]) * ppu_x, (p1[1] - p0[1]) * ppu_y)


def _mouse_data_pos():
    """The mouse position in plot data coordinates, clamped to the axis limits, or `None` if not known.

    Over the plot, DPG's own reading. Outside it, where DPG's reading stops updating, the screen map's, so that a drag
    can carry on to the edge of the plot and past it.
    """
    if dpg.is_item_hovered("plot") or _screen_map is None:  # tag
        p = dpg.get_plot_mouse_pos()
    else:
        p = _screen_map.to_data()
        if p is None:  # the screen map has not seen the mouse over the plot enough yet
            p = dpg.get_plot_mouse_pos()
    xmin, xmax = dpg.get_axis_limits("axis0")  # tag
    ymin, ymax = dpg.get_axis_limits("axis1")  # tag
    return (min(max(p[0], xmin), xmax), min(max(p[1], ymin), ymax))


def on_frame() -> None:
    """Learn where the plot is on screen, and record the mouse if a drag is in progress. Call every frame from the
    render loop."""
    global _screen_map
    if not dpg.does_item_exist("plot"):  # tag
        return
    if _screen_map is None:
        _screen_map = guiutils.PlotScreenMap("plot", "axis0", "axis1")  # tag
    _screen_map.observe()
    drag = _drag
    if drag is None or not dpg.is_mouse_button_down(dpg.mvMouseButton_Left):
        return
    p = _mouse_data_pos()
    with _lock:
        if not drag.samples or drag.samples[-1] != p:
            drag.samples.append(p)


def _clear_outline() -> None:
    global _outline_item
    with _lock:
        if _outline_item is not None:
            with guiutils.nonexistent_ok():  # a dataset load clears the plot, outline and all
                dpg.delete_item(_outline_item)
        _outline_item = None


def _draw_outline(vertices) -> None:
    """Replace the outline on the plot with the closed polygon `vertices` (data space)."""
    global _outline_item
    with _lock:
        old = _outline_item
        # The new one is drawn before the old one goes, so no frame shows neither.
        _outline_item = dpg.draw_polygon([list(v) for v in vertices] + [list(vertices[0])],
                                         color=(255, 255, 255, 255),
                                         fill=(255, 255, 255, 24),
                                         parent="plot")  # tag
        if old is not None:
            with guiutils.nonexistent_ok():
                dpg.delete_item(old)


def _apply(drag: env, *, wait: bool) -> None:
    """Set the selection from `drag`'s stroke, combined with its base by the modifier keys held now.

    `wait`: passed to `selection.update`: whether to wait for more input before the slow GUI updates.
    """
    selection.update(combine(drag.base, drag.stroke, selection.keyboard_state_to_mode()), "replace",
                     wait=wait, update_selection_undo_history=False,  # `end` commits
                     info_panel_wait_duration=gui_config.drag_select_info_panel_wait_duration)


def begin() -> None:
    """Start a drag at the mouse position. Call when the left button goes down in the plot."""
    global _drag
    dataset = app_state.dataset
    if dataset is None:
        return
    p = _mouse_data_pos()
    _drag = env(dataset=dataset,
                base=unbox(app_state.selection_data_idxs_box),
                start=p, last=p,
                samples=[],  # mouse positions the render loop has recorded and `_follow` has not yet worked through
                path=[p],  # the lasso's vertices
                painted=set(),
                moved=False,  # whether the mouse has gone far enough for this to be a drag rather than a click
                stroke=())
    if _mode == "paint":  # the brush paints from the first frame; the other modes wait to see whether this is a click
        _drag.painted.update(int(i) for i in plotter.get_data_idxs_near(p, dataset=dataset))
        _drag.stroke = _drag.painted
        plotter.draw_select_radius_indicator()
        _apply(_drag, wait=True)


def _follow() -> bool:
    """Work through the samples recorded since the last call. Return whether there were any."""
    ds = _drag.dataset
    with _lock:
        samples, _drag.samples = _drag.samples, []
    if not samples:
        return False
    ppu_x, ppu_y = guiutils.get_pixels_per_plotter_data_unit("plot", "axis0", "axis1")  # tag
    if ppu_x == 0.0 or ppu_y == 0.0:
        return False
    for p in samples:
        if not _drag.moved and _pixel_distance(_drag.start, p, ppu_x, ppu_y) > gui_config.drag_select_click_threshold_pixels:
            _drag.moved = True
        if _mode == "paint":
            for q in segment_samples(_drag.last, p, step_pixels=gui_config.selection_brush_radius_pixels,
                                     pixels_per_data_unit_x=ppu_x, pixels_per_data_unit_y=ppu_y):
                _drag.painted.update(int(i) for i in plotter.get_data_idxs_near(q, dataset=ds))
        elif _mode == "lasso" and _drag.moved:
            # A vertex per couple of pixels is enough for the outline and keeps the polygon small.
            if _pixel_distance(_drag.path[-1], p, ppu_x, ppu_y) >= 2.0:
                _drag.path.append(p)
        _drag.last = p

    if _mode == "paint":
        _drag.stroke = _drag.painted
    elif _drag.moved:
        if _mode == "rectangle":
            (x0, y0), (x1, y1) = _drag.start, _drag.last
            inside = points_in_rectangle(ds.sorted_lowdim_data, _drag.start, _drag.last)
            _draw_outline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        else:  # "lasso"
            inside = points_in_polygon(ds.sorted_lowdim_data, _drag.path)
            if len(_drag.path) >= 2:
                _draw_outline(_drag.path)
        _drag.stroke = displaystate.interactable(ds.sorted_entries, inside,
                                                 grayed_selectable=app_state.grayed_selectable)
    else:  # not moved far enough yet: still a click, which shows only on release
        return False
    return True


def move() -> None:
    """Follow the mouse. Call on mouse moves while `is_dragging`."""
    if _drag is None:
        return
    if _drag.dataset is not app_state.dataset:  # a new dataset was loaded mid-drag; its indices mean something else
        end(commit=False)
        return
    if _mode == "paint":
        plotter.draw_select_radius_indicator()
    if _follow():
        _apply(_drag, wait=True)


def end(*, commit: bool = True) -> None:
    """Finish the drag: take in the last of its samples, set the selection, and commit it to the undo history unless
    `commit` is false. Call when the left button comes up."""
    global _drag
    if _drag is None:
        return
    commit = commit and _drag.dataset is app_state.dataset
    if commit:
        _follow()
        if not _drag.moved and _mode != "paint":  # a click: the brush at the cursor, in every mode
            _drag.stroke = plotter.get_data_idxs_near(_drag.start, dataset=_drag.dataset)
    drag, _drag = _drag, None  # over before the last update, so that the tooltip it asks for is shown
    _clear_outline()
    plotter.clear_select_radius_indicator()
    if commit:
        _apply(drag, wait=False)
        selection.commit_change_to_undo_history()
    # The tooltip was held back during the drag. `selection.update` asks for it only when the selection changed.
    if app_state.mouse_inside_plot_widget():
        app_state.update_mouse_hover(force=True, wait=False)
