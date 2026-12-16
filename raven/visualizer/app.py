#!/usr/bin/env python
"""Visualize BibTeX data. This can put an entire field of science into one picture."""

# As any GUI app, this visualizer has lots of state. The clearest presentation here is as a script interleaving function definitions
# and GUI creation, with the state stored in module-level globals.
#
# Hence, we are extra careful: all module-level globals are actually needed somewhere. To avoid polluting the module-level namespace
# with temporaries, we use unpythonic's `@call` to limit the scope of any temporary variables into a temporary function (which is
# really just a code block that gets run immediately).
#
# Any line with at least one string-literal reference to any DPG GUI widget tag is commented with "tag" (no quotes), to facilitate searching.
# To find all, search for both "# tag" (the comment) and "tag=" (widget definitions).

import argparse

from .. import __version__
from ..common import replserver

parser = argparse.ArgumentParser(description="""Visualize BibTeX data.""",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('-v', '--version', action='version', version=('%(prog)s ' + __version__))
parser.add_argument(dest='filename', nargs='?', default=None, type=str, metavar='file',
                    help='dataset to open at startup (optional)')
parser.add_argument('--log', metavar='PATH', default=None,
                    help='mirror stderr log to this file (overwritten each run)')
parser.add_argument('--log-level', default='INFO',
                    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                    help='root logger level (default: INFO)')
parser.add_argument('--server-url', metavar='URL', default=None,
                    help='Raven server to talk to, overriding the configured one; e.g. http://localhost:5100. '
                         'Optional here — the importer loads NLP and embedding models locally when no server '
                         'answers — so pointing this at nothing is how to exercise that fallback.')
parser.add_argument('--backend-url', metavar='URL', default=None,
                    help='LLM backend the importer should use, overriding the configured one; e.g. '
                         'http://localhost:1234. Consulted only when the import settings ask for an LLM '
                         '(cluster keywords, or summaries), so pointing this at nothing is how to exercise '
                         'the fallback to phrase keywords.')
parser.add_argument('--panel-side', choices=['left', 'right'], default=None,
                    help='which side of the window the info panel is on, with the plot on the other and the toolbar '
                         'between them; Ctrl+Shift+P swaps them while the app runs (default: as when the app last '
                         'closed, and left the first time)')
parser.add_argument('--qr', action='store_true',
                    help='show a "Raven on GitHub" QR code in a corner of the window, for demoing at an exhibit')
replserver.add_argument(parser)
opts = parser.parse_args()

import logging
from ..common import logsetup
# TODO: apply this list's *shape* to the other Raven apps. It is hand-curated — everything the Visualizer
# emits, plus the shared-layer modules whose output is worth reading here, and nothing third-party — and it
# is the standard the constellation is aiming at rather than a local quirk. Every other app currently
# passes no `allow` at all, so each one emits its dependencies' logging too; normalizing them means either
# curating a list per app or settling for a blanket `"raven"`, which is a decision nobody has made yet.
#
# Recorded because the asymmetry looks like a defect from either end: the next reader may well "fix" this
# one to match the others, which would be the wrong direction.
logsetup.configure(level=getattr(logging, opts.log_level),
                   logfile=opts.log,
                   allow=[__name__,  # this module, whatever it is called (`__main__` under `python -m`)...
                          __package__,  # ...and every other Visualizer module, including ones not written yet
                          "raven.client.mayberemote",
                          "raven.client.api",
                          "raven.client.util",
                          "raven.common.bgtask",
                          "raven.common.deviceinfo",
                          "raven.common.gui.animation",
                          "raven.common.gui.filedrop",
                          "raven.common.gui.fontsetup",
                          "raven.common.gui.utils",
                          "raven.common.gui.widgetfinder",
                          "raven.common.quitsignal",
                          "raven.common.utils",
                          "raven.librarian.llmclient",
                          "raven.vendor.file_dialog.fdialog"])
logger = logging.getLogger(__name__)

logger.info(f"Raven-visualizer version {__version__} starting.")

logger.info("Loading libraries...")
from unpythonic import timer
with timer() as tim:
    import concurrent.futures
    import math
    import os
    import pathlib
    import platform
    import textwrap
    import time
    from typing import Union

    import numpy as np

    from unpythonic.env import env
    envcls = env  # for functions that need an `env` parameter due to `@dlet`, so that they can also instantiate env objects (oops)
    from unpythonic import call, unbox

    import dearpygui.dearpygui as dpg

    # Vendored libraries
    from ..vendor.IconsFontAwesome6 import IconsFontAwesome6 as fa  # https://github.com/juliettef/IconFontCppHeaders
    from ..vendor import DearPyGui_Markdown as dpg_markdown  # https://github.com/IvanNazaruk/DearPyGui-Markdown
    from ..vendor.file_dialog.fdialog import FileDialog  # https://github.com/totallynotdrait/file_dialog, but with custom modifications

    from .. import config as global_config

    from ..client import api
    from ..client import config as client_config

    from ..common import bgtask
    from ..common import quitsignal
    from ..common import utils as common_utils

    from ..common.gui import animation as gui_animation
    from ..common.gui import folderbutton
    from ..common.gui import helpcard
    from ..common.gui import keyboardmark
    from ..common.gui import messagebox
    from ..common.gui import pill
    from ..common.gui import filedrop
    from ..common.gui import qroverlay
    from ..common.gui import tooltip as gui_tooltip
    from ..common.gui import utils as guiutils

    from .app_state import app_state  # Visualizer-wide shared state namespace (see `app_state.py`)
    from . import annotation
    from . import authors
    from . import colorscale
    from . import config as visualizer_config
    from . import displaystate
    from . import dragselect
    from . import entry_renderer
    from . import histogram
    from . import importer  # BibTeX importer
    from . import importer_gui  # ...and its GUI
    from . import info_panel
    from . import plotter
    from . import savedstate
    from . import search
    from . import selection
    from . import tables
    from . import word_cloud

    gui_config = visualizer_config.gui_config  # shorthand, this is used a lot
logger.info(f"Libraries loaded in {tim.dt:0.6g}s.")

# --------------------------------------------------------------------------------
# Idle framerate throttle
#
# The plotter's selection and search-result glows pulsate for as long as anything is selected or matched,
# which is most of a working session — so "is an animation running" is the wrong question to gate the frame
# rate on, and asking it is why this app had no throttle at all and sat at 60 fps burning a core whenever it
# was open (measured 41.6% of one on an idle instance with no dataset loaded, 2026-09-10).
#
# `Animator.transient_count` is the right question, and the glow already answers it correctly:
# `PlotterPulsatingGlow` declares `ambient=True`, meaning it belongs to the resting state rather than
# reporting that something is happening. So the throttle engages while the glow is pulsing, and the glow
# runs at the idle rate — which is the trade this exists to make.
#
# **And the trade was looked at with a real dataset loaded, not argued from the number** (Juha,
# 2026-09-10): the glow is visibly not-perfectly-smooth at twelve frames a second, and that is accepted,
# against a quiet fan and the electricity. Written down because the choppiness is the visible half and the
# saving is not, so a later reader meeting the first without the second has every reason to "fix" it.
#
# **What that did not cover is a large selection**, say *select all* over ten thousand points, where the
# glow is redrawn for every one of them. `sleep_until_next_frame` subtracts the frame's own cost from the
# budget rather than napping on top of it, so a 60 ms frame still comes out at the rate asked for instead
# of at seven. Past the budget — a frame costing more than the whole 83 ms — the rate does fall, and there
# is nothing a throttle can do about that except get out of the way, which it does.

_last_input_ns: int = 0  # monotonic_ns timestamp of the last user input

def _on_any_input() -> None:
    """Note that the user just did something, so the next half-second renders at full rate.

    Called from each registered input callback rather than from handlers of its own. The app owns those
    callbacks, and noticing the input is as much its business as acting on it, so there is nothing to
    separate. A component that needed this bookkeeping *without* owning the callback would have to add a
    handler beside the app's — which works for keys, `FileDialog` having its own global registry and
    key-press handler that fires alongside this module's, and is unmeasured for mouse handlers.

    A missed call site shows up as an app that feels sluggish to one kind of input and normal to every
    other, which is a bad thing to hunt. `test_app_throttle.py` asserts that every registered callback
    makes this call, reading the source rather than importing it.
    """
    global _last_input_ns
    _last_input_ns = time.monotonic_ns()

def _is_busy() -> bool:
    """True when the render loop should run at full frame rate."""
    if (time.monotonic_ns() - _last_input_ns) < global_config.GUI_INPUT_ACTIVE_S * 1e9:
        return True
    # A flash, a smooth scroll — something is *happening*, as opposed to the plotter's endless glow.
    #
    # Deliberately the whole of the test. A background task that paints into the GUI — the importer's
    # progress bar, the word cloud's finished image landing — does not need full frame rate: twelve is
    # plenty for a progress bar, and choosing twelve rather than one is what makes that true. Librarian's
    # equivalent lists its own long tasks because one of them is *video*, and the Visualizer has none.
    return gui_animation.animator.transient_count > 0


# --------------------------------------------------------------------------------
# Selection management subsystem wire-up
selection.reset_undo_history(_update_gui=False)  # GUI not initialized yet. This is the only time the flag should be set to `False`!


# --------------------------------------------------------------------------------
# Modal window related utilities

def enter_modal_mode():
    """Prepare the GUI for showing a modal window: hide annotation, take the current item's keyboard mark off, ...

    Call this AFTER showing your modal so that the window detects as being shown in any functionality that checks that.
    This automatically waits for one frame for the window to actually render.
    """
    logger.debug("enter_modal_mode: App entering modal mode.")
    dpg.split_frame()
    app_state.update_mouse_hover(force=True, wait=False)  # hide annotation (just in case it's there)
    info_panel.scroll_position_changed(reset=True)  # force update of current item in `update_current_search_result_status`, so the keyboard mark comes off

def exit_modal_mode():
    """Restore the GUI to main window mode (when a modal is closed): show annotation if relevant, put the current item's keyboard mark back, ...

    Call this AFTER hiding your modal so that the window detects as being hidden in any functionality that checks that.
    This automatically waits for one frame for the window to actually render.
    """
    logger.debug("exit_modal_mode: App returning to main window mode.")
    dpg.split_frame()
    info_panel.scroll_position_changed(reset=True)  # force update of current item in `update_current_search_result_status`, so the keyboard mark goes back on
    app_state.update_mouse_hover(force=True, wait=False)  # show annotation if relevant

# Register the modal-mode helpers on `app_state` so submodules can reach them.
app_state.enter_modal_mode = enter_modal_mode
app_state.exit_modal_mode = exit_modal_mode

def is_any_file_dialog_visible():
    """Return whether one of the app's file dialogs is open: opening a dataset, saving the word cloud or the histogram,
    exporting a table, or one of the BibTeX importer's. Each handles its own hotkeys while open."""
    return (is_open_file_dialog_visible() or word_cloud.is_save_dialog_visible() or histogram.is_save_dialog_visible() or
            is_export_table_dialog_visible() or importer_gui.is_any_dialog_visible())


def is_any_modal_window_visible():
    """Return whether *some* modal window is open: a file dialog (`is_any_file_dialog_visible`), the help card, or the
    messagebox.

    The messagebox term is here ahead of any caller: this app shows no messagebox today, and the `messagebox`
    import exists for this check alone. It is deliberate rather than speculative — the failure it forecloses
    is the one *Raven-librarian* actually hit, where the guard was written before the app had modals and
    nobody revisited it when the first one arrived. A modal blocks the mouse but not the keyboard, so an
    unguarded hotkey keeps firing behind whatever is on top, and the symptom (Enter both dismissing a dialog
    and doing something else) does not look like a missing line in this function.
    """
    return is_any_file_dialog_visible() or help_window.is_visible() or messagebox.is_visible()

# Register on `app_state` so submodules (e.g. `annotation`) can call it.
app_state.is_any_modal_window_visible = is_any_modal_window_visible

# --------------------------------------------------------------------------------
# Set up DPG - basic startup, load fonts, set up global theme

# We do this as early as possible, because before the startup is complete, trying to `dpg.add_xxx` or `with dpg.xxx:` anything will segfault the app.

logger.info("DPG bootup...")
with timer() as tim:
    dpg.create_context()

    app_state.themes_and_fonts = guiutils.bootup(font_size=gui_config.font_size)
    # The faces of the keyword captions ("Themes:", "Quoted:"), of the emphasis in titles and abstracts, and of search
    # matches, loaded here so that the render workers building the tooltip and the info panel only ever find them in
    # the cache.
    entry_renderer.text_fonts()

    # https://dearpygui.readthedocs.io/en/latest/documentation/themes.html#plot-colors
    with dpg.theme(tag="my_plotter_theme"):
        with dpg.theme_component(dpg.mvPlot):
            dpg.add_theme_color(dpg.mvPlotCol_AxisGrid, gui_config.plotter_grid_color, category=dpg.mvThemeCat_Plots)
            dpg.add_theme_color(dpg.mvPlotCol_PlotBg, gui_config.plotter_background_color, category=dpg.mvThemeCat_Plots)
            # Disable the axis mouseover highlight, matching the axis colors to the plotter frame color in the default theme (measured using GIMP).
            dpg.add_theme_color(dpg.mvPlotCol_AxisBg, (51, 51, 51), category=dpg.mvThemeCat_Plots)
            dpg.add_theme_color(dpg.mvPlotCol_AxisBgActive, (51, 51, 51), category=dpg.mvThemeCat_Plots)  # TODO: what is this?
            dpg.add_theme_color(dpg.mvPlotCol_AxisBgHovered, (51, 51, 51), category=dpg.mvThemeCat_Plots)
            # A margin around the data when fitting the view (a fraction of the data's extent on each axis). Fitted
            # exactly, the outermost points sit on the plot's edge and their markers are cut in half.
            dpg.add_theme_style(dpg.mvPlotStyleVar_FitPadding, 0.05, 0.05, category=dpg.mvThemeCat_Plots)

    # Initialize textures.
    with dpg.texture_registry(tag="app_textures"):
        # The word cloud's and the histogram's first textures; each window replaces its own when its size changes.
        word_cloud_w, word_cloud_h = word_cloud.DEFAULT_SIZE
        dpg.add_raw_texture(width=word_cloud_w, height=word_cloud_h,
                            default_value=np.ones([word_cloud_h, word_cloud_w, 4], dtype=np.float32),
                            format=dpg.mvFormat_Float_rgba,
                            tag="word_cloud_texture")
        histogram_w, histogram_h = histogram.texture_size()
        dpg.add_raw_texture(width=histogram_w, height=histogram_h,
                            default_value=np.ones([histogram_h, histogram_w, 4], dtype=np.float32),
                            format=dpg.mvFormat_Float_rgba,
                            tag="histogram_texture")

    if platform.system().upper() == "WINDOWS":
        icon_ext = "ico"
    else:
        icon_ext = "png"

    dpg.create_viewport(title=f"Raven-visualizer {__version__}",
                        small_icon=str(pathlib.Path(os.path.join(os.path.dirname(__file__), "..", "icons", f"app_128_notext.{icon_ext}")).expanduser().resolve()),
                        large_icon=str(pathlib.Path(os.path.join(os.path.dirname(__file__), "..", "icons", f"app_256.{icon_ext}")).expanduser().resolve()),
                        width=gui_config.main_window_w,
                        height=gui_config.main_window_h)  # OS window (DPG "viewport")
    dpg.setup_dearpygui()
logger.info(f"    Done in {tim.dt:0.6g}s.")

# --------------------------------------------------------------------------------
# Dataset loading

app_state.dataset = None  # currently loaded dataset (as an `unpythonic.env.env`)


def clear_background_tasks(wait: bool):
    """Stop (cancel) and delete all background tasks."""
    info_panel.clear_tasks(wait=wait)
    annotation.clear_tasks(wait=wait)
    word_cloud.clear_tasks(wait=wait)
    histogram.clear_tasks(wait=wait)

def reset_app_state(_update_gui=True):
    """Reset everything, to prepare for loading new data to the GUI.

    `_update_gui`: internal, used during app exit.
                   Everywhere else, should be the default `True`.
    """
    reason = "for loading new data to the GUI" if _update_gui else "(app exiting)"
    logger.info(f"Resetting app state {reason}.")

    # Stop old background tasks (and wait until they actually exit)
    clear_background_tasks(wait=True)

    # Stop GUI animations. Loading new data spares the ambient ones: those belong to the app rather than to
    # the dataset being replaced, and are installed once, before the render loop, so there is nowhere to put
    # them back. Exiting takes everything, so that nothing is still calling DPG as the GUI goes away.
    gui_animation.animator.clear(include_ambient=not _update_gui)

    # Only update the GUI elements if not exiting, because when exiting, the GUI is already being deleted.
    if _update_gui:
        # Clear undo history and selection
        selection.reset_undo_history()
        selection.update(common_utils.make_blank_index_array(), mode="replace", force=True, wait=False, update_selection_undo_history=False)

        # Clear the search
        dpg.set_value("search_field", "")  # tag
        search.update(wait=False)

        # Remove old data series, if any
        dpg.delete_item("axis1", children_only=True)  # tag

        # But restore the highlights for the next dataset
        plotter.create_highlight_series()

        # Nothing is on screen now, so there is no dataset. Until the next one is parsed, a mouse move would
        # otherwise highlight the old dataset's points in the fresh hover series, and the new plot's zoom would
        # fit itself to them.
        app_state.dataset = None

        # Delete old cluster-color-coding scatterplot themes
        plotter.clear_cluster_color_themes()

        dpg.set_item_label("plot", "Semantic map [no dataset loaded]")  # tag  # TODO: DRY duplicate definitions for labels
        dpg.hide_item("display_filters_group")  # tag


app_state.grayed_selectable = False
app_state.grouping = displaystate.CLUSTER  # what the map is coloured by; `set_grouping`


def set_grayed_selectable(selectable: bool) -> None:
    """Let grayed records be hovered and selected, or not. Callback of the checkbox in the display-filter row."""
    if app_state.dataset is None:
        return
    app_state.grayed_selectable = selectable
    selection.refilter()
    annotation.update(force=True)


def apply_display_filters():
    """Apply the display filters as their controls now stand, and redraw whatever shows the records.

    The purity and size cutoffs first, which decide what is labelled Misc, then how Misc and the years are shown. See
    `raven.visualizer.displaystate`.
    """
    ds = app_state.dataset
    if ds is None:
        return
    relabelled = displaystate.relabel_by_cutoffs(ds.sorted_entries,
                                                 getattr(ds.file_content, "cluster_purities", None),
                                                 min_purity=dpg.get_value("purity_cutoff_slider") / 100,  # tag
                                                 min_size=dpg.get_value("size_cutoff_slider"))  # tag
    restyled = displaystate.apply_filters(ds.sorted_entries,
                                          misc_mode=dpg.get_value("misc_mode_combo"),  # tag
                                          maybe_year_range=_chosen_year_range(),
                                          year_mode=dpg.get_value("year_mode_combo"))  # tag
    # Each reset is available exactly while its filter is not at rest. Set before the early return below: a range
    # can narrow without changing what is shown, and its reset must still come on.
    (dpg.enable_item if _chosen_year_range() is not None else dpg.disable_item)("reset_years_button")  # tag
    cutoffs_at_rest = dpg.get_value("purity_cutoff_slider") == 0 and dpg.get_value("size_cutoff_slider") <= 1  # tag
    (dpg.disable_item if cutoffs_at_rest else dpg.enable_item)("reset_misc_cutoff_button")  # tag
    if not (relabelled or restyled):
        return
    plotter.refresh_series(ds)
    maybe_summary = displaystate.summary(ds.sorted_entries)
    if maybe_summary is not None:
        if displaystate.visibility_counts(ds.sorted_entries)[displaystate.HIDDEN]:
            caption = "Some records are not shown at all. Click to show all of them."
        else:
            caption = "Not every record is shown in full colour. Click to show all of them."
        filters_pill.set(label=f"{maybe_summary} · Show all", icon=fa.ICON_FILTER, tooltip=caption, kind=pill.NOTICE)
        filters_pill.shown = True
    else:
        filters_pill.shown = False
    # Whether grayed records can be selected is a question only while some are grayed. Disabled rather than hidden
    # otherwise, so that the row does not shift under the combo beside it.
    any_grayed = displaystate.visibility_counts(ds.sorted_entries)[displaystate.GRAYED] > 0
    (dpg.enable_item if any_grayed else dpg.disable_item)("grayed_selectable_checkbox")  # tag
    selection.refilter()
    app_state.update_search()  # redraws the matches on screen and recounts the hidden ones; updates the info panel and tooltip


def _chosen_year_range() -> tuple[int, int] | None:
    """The year range the controls ask for, or `None` while it covers the dataset's whole span, which is the filter
    switched off."""
    maybe_bounds = getattr(app_state.dataset, "year_bounds", None)
    if maybe_bounds is None:
        return None
    first, last = dpg.get_value("year_from_input"), dpg.get_value("year_to_input")  # tag
    if first <= maybe_bounds[0] and last >= maybe_bounds[1]:
        return None
    return first, last

app_state.chosen_year_range = _chosen_year_range  # for the histogram, which follows the year filter


def set_year_range(*, moved_first: bool) -> None:
    """Callback of the two year fields, `moved_first` saying whether it was the first that changed. Keeps the range
    non-empty, moving the other end along when one is set past it, then applies the filters."""
    first, last = dpg.get_value("year_from_input"), dpg.get_value("year_to_input")  # tag
    if first > last:
        if moved_first:
            dpg.set_value("year_to_input", first)  # tag
        else:
            dpg.set_value("year_from_input", last)  # tag
    apply_display_filters()


def cycle_misc_mode(direction: int = 1) -> None:
    """Show Misc the next way along `displaystate.MISC_MODES` (`direction` 1), or the previous one (-1). Hotkey handler."""
    if app_state.dataset is None:
        return
    modes = displaystate.MISC_MODES
    current = dpg.get_value("misc_mode_combo")  # tag
    dpg.set_value("misc_mode_combo", modes[(modes.index(current) + direction) % len(modes)])  # tag
    apply_display_filters()


def step_year_range(delta: int, *, ends: str = "both") -> None:
    """Move the year range by `delta` years: slide it whole, or move one end (`displaystate.step_year_range`).
    Hotkey handler."""
    maybe_bounds = getattr(app_state.dataset, "year_bounds", None)
    if maybe_bounds is None:
        return
    first, last = displaystate.step_year_range((dpg.get_value("year_from_input"), dpg.get_value("year_to_input")),  # tag
                                               delta=delta, bounds=maybe_bounds, ends=ends)
    dpg.set_value("year_from_input", first)  # tag
    dpg.set_value("year_to_input", last)  # tag
    apply_display_filters()


def cycle_year_mode(direction: int = 1) -> None:
    """Show the records outside the years the next way along `displaystate.YEAR_MODES` (`direction` 1), or the previous
    one (-1). Hotkey handler."""
    if app_state.dataset is None:
        return
    modes = displaystate.YEAR_MODES
    current = dpg.get_value("year_mode_combo")  # tag
    dpg.set_value("year_mode_combo", modes[(modes.index(current) + direction) % len(modes)])  # tag
    apply_display_filters()


def set_grouping(grouping: str) -> None:
    """Colour the map by `grouping`, one of `displaystate.GROUPINGS`, and redraw what shows the records."""
    ds = app_state.dataset
    if ds is None or grouping == app_state.grouping:
        return
    app_state.grouping = grouping
    dpg.set_value("color_by_combo", grouping)  # tag
    plotter.refresh_series(ds)  # redraws the colour bar too
    app_state.update_mouse_hover(force=True, wait=False)  # the tooltip and the info panel group as the map is coloured
    app_state.update_info_panel(wait=False)


def select_group(grouping: str, group: int) -> None:
    """Select the records of cluster or year `group` (`displaystate.group_of` under `grouping`) that can be interacted
    with, in the combine mode the keyboard says (`selection.keyboard_state_to_mode`)."""
    select_groups(grouping, [group])


def select_records(data_idxs) -> None:
    """Select those of `data_idxs` that can be interacted with, in the combine mode the keyboard says."""
    ds = app_state.dataset
    if ds is None:
        return
    selection.update(displaystate.interactable(ds.sorted_entries, data_idxs, grayed_selectable=app_state.grayed_selectable),
                     selection.keyboard_state_to_mode(), wait=False)


def select_groups(grouping: str, groups) -> None:
    """Like `select_group`, for the records of any of `groups` at once."""
    ds = app_state.dataset
    if ds is None:
        return
    groups = set(groups)
    data_idxs = [data_idx for data_idx, entry in enumerate(ds.sorted_entries)
                 if displaystate.group_of(entry, grouping) in groups]
    selection.update(displaystate.interactable(ds.sorted_entries, data_idxs, grayed_selectable=app_state.grayed_selectable),
                     selection.keyboard_state_to_mode(), wait=False)


def cycle_grouping(direction: int = 1) -> None:
    """Colour the map by the next grouping the dataset supports (`direction` 1), or the previous one (-1), in
    `displaystate.GROUPINGS` order. Hotkey handler."""
    if app_state.dataset is None:
        return
    groupings = app_state.dataset.available_groupings
    set_grouping(groupings[(groupings.index(app_state.grouping) + direction) % len(groupings)])


#: The display filters' selectors, which browse with the keyboard alike and show the keyboard mark.
_FILTER_COMBOS = ("year_mode_combo", "misc_mode_combo", "color_by_combo")  # tag


def reset_years() -> None:
    """Show every year again, keeping the filter mode. Callback of the year filter's reset."""
    maybe_bounds = getattr(app_state.dataset, "year_bounds", None)
    if maybe_bounds is None:
        return
    dpg.set_value("year_from_input", maybe_bounds[0])  # tag
    dpg.set_value("year_to_input", maybe_bounds[1])  # tag
    apply_display_filters()


def reset_misc_cutoff() -> None:
    """Set the cutoffs back to 0, keeping the filter mode. Callback of the Misc filter's reset."""
    dpg.set_value("purity_cutoff_slider", 0)  # tag
    dpg.set_value("size_cutoff_slider", 0)  # tag
    apply_display_filters()


def show_all():
    """Undo every display filter at once: the way back to seeing all the data."""
    dpg.set_value("purity_cutoff_slider", 0)  # tag
    dpg.set_value("size_cutoff_slider", 0)  # tag
    dpg.set_value("misc_mode_combo", displaystate.SHOWN)  # tag
    maybe_bounds = getattr(app_state.dataset, "year_bounds", None)
    if maybe_bounds is not None:
        dpg.set_value("year_from_input", maybe_bounds[0])  # tag
        dpg.set_value("year_to_input", maybe_bounds[1])  # tag
    apply_display_filters()


def open_file(filename):
    """Load new data into the GUI. Public API.

    A dataset that cannot be read — missing, unreadable, or not a dataset — is reported in a dialog, and the app
    is left with no dataset open. The dialog waits for a frame, so call this once the render loop is running, and
    not on the render thread.
    """
    logger.info(f"open_file: Opening file '{filename}'.")
    reset_app_state()
    try:
        app_state.dataset = plotter.parse_dataset_file(filename)
        plotter.load_dataset(app_state.dataset)
    except Exception as exc:
        logger.error(f"open_file: could not open '{filename}': {type(exc)}: {exc}")
        reset_app_state()
        if isinstance(exc, FileNotFoundError):
            message = f"File not found: '{filename}'"
        else:
            message = f"Could not read '{filename}': {type(exc).__name__}: {exc}"
        messagebox.modal_dialog(window_title="Could not open the dataset",
                                message=message,
                                buttons=["Close"],
                                ok_button="Close",
                                cancel_button="Close",
                                centering_reference_window=main_window)

# --------------------------------------------------------------------------------
# File dialog init

filedialog_open = None
app_state.filedialog_save = None
app_state.filedialog_save_histogram = None
app_state.filedialog_export_table = None

# The export's formats, once with a sample of each group's papers and once with all of them: the type selector is
# where that choice is looked for.
_TABLE_FORMATS = (".xlsx", ".ods", ".tsv", ".docx", ".odt", ".md")


def _table_filters(*, selected: bool) -> list[tuple[str, list[str]]]:
    """The export dialog's file types: each format with a sample of each group's papers, then each with all of them,
    worded for whether the export covers a selection or the whole dataset."""
    sample, every = (("Representative sample of selection", "All papers in selection") if selected
                     else ("Representative sample", "All papers"))
    return [*((f"{sample}, {ext}", [ext]) for ext in _TABLE_FORMATS),
            *((f"{every}, {ext}", [ext]) for ext in _TABLE_FORMATS)]


def _table_filter_index(label: str) -> int:
    """Where `label` sits in the export dialog's current file types; the same place in either wording."""
    return [entry_label for entry_label, _extensions in app_state.filedialog_export_table.filter_list].index(label)


def initialize_filedialogs(default_path):  # called at app startup, once we parse the default path from cmdline args (or set a default if not specified).
    """Create the file dialogs."""
    global filedialog_open
    filedialog_open = FileDialog(title="Open dataset",
                                 themes_and_fonts=app_state.themes_and_fonts,
                                 tag="open_file_dialog",
                                 callback=_open_file_callback,
                                 filter_list=[".pickle"],
                                 default_path=default_path)
    app_state.filedialog_save = FileDialog(title="Save word cloud as PNG",
                                           themes_and_fonts=app_state.themes_and_fonts,
                                           tag="save_word_cloud_dialog",
                                           callback=word_cloud.save_callback,
                                           filter_list=[".png"],
                                           save_mode=True,
                                           default_path=default_path)
    app_state.filedialog_save_histogram = FileDialog(title="Save histogram as PNG, PDF or SVG",
                                                     themes_and_fonts=app_state.themes_and_fonts,
                                                     tag="save_histogram_dialog",
                                                     callback=histogram.save_callback,
                                                     filter_list=[".png", ".pdf", ".svg"],
                                                     save_mode=True,
                                                     default_path=default_path)
    app_state.filedialog_export_table = FileDialog(title="Export a table of the clusters, years or authors",
                                                   themes_and_fonts=app_state.themes_and_fonts,
                                                   tag="export_table_dialog",
                                                   callback=_export_table_callback,
                                                   filter_list=_table_filters(selected=False),
                                                   file_filter="Representative sample, .docx",  # a document reads more easily than a spreadsheet
                                                   save_mode=True,
                                                   default_path=default_path)
    importer_gui.initialize_filedialogs(default_path)


def show_export_table_dialog():
    """Button callback. Ask for a file to export the table of the clusters or the years to."""
    if app_state.dataset is None:
        return
    dialog = app_state.filedialog_export_table
    # Reword the types for what this export will cover. The new list's first type would replace the one chosen last
    # time, so carry that over by its place, which both wordings share.
    filters = _table_filters(selected=bool(len(unbox(app_state.selection_data_idxs_box))))
    dialog.set_filter_list(filters, file_filter=filters[_table_filter_index(dialog.file_filter)][0])
    dialog.show_file_dialog()
    app_state.enter_modal_mode()


def is_export_table_dialog_visible() -> bool:
    """Whether the export dialog is open."""
    return app_state.filedialog_export_table is not None and app_state.filedialog_export_table.is_visible()


def _export_table_callback(selected_files):
    """When the export dialog closes: write the table of what the map is coloured by, in its order, to the file
    chosen, if any (`tables.save`), in the background. Of the selection, when there is one; else of what the display
    filters leave selectable (`tables.export_scope`)."""
    app_state.exit_modal_mode()
    if not selected_files or app_state.dataset is None:
        return
    filename, ds, grouping = selected_files[0], app_state.dataset, app_state.grouping
    every_title = _table_filter_index(app_state.filedialog_export_table.file_filter) >= len(_TABLE_FORMATS)
    # Taken here rather than in the task, so that the export is of the map as it stood when the dialog closed.
    filters = tables.Filters(min_purity=dpg.get_value("purity_cutoff_slider") / 100,  # tag
                             min_size=dpg.get_value("size_cutoff_slider"),  # tag
                             misc_mode=dpg.get_value("misc_mode_combo"),  # tag
                             maybe_year_range=_chosen_year_range(),
                             year_mode=dpg.get_value("year_mode_combo"),  # tag
                             grayed_selectable=app_state.grayed_selectable)
    scope = tables.export_scope(ds, filters, selection_data_idxs=unbox(app_state.selection_data_idxs_box),
                                search_string=unbox(app_state.search_string_box),
                                search_data_idxs=unbox(app_state.search_result_data_idxs_box))

    def write_task():
        try:
            tables.save(ds, grouping, filename, every_title=every_title, scope=scope)
        except Exception as exc:
            logger.error(f"_export_table_callback.write_task: could not write '{filename}': {type(exc)}: {exc}")
            gui_animation.flash_button(button="export_table_button", message=f"Could not write '{filename}'",  # tag
                                       duration=gui_config.acknowledgment_duration,
                                       tooltip=app_state.export_table_tooltip, ok=False)
            return
        logger.info(f"_export_table_callback.write_task: table saved to '{filename}'.")
        app_state.export_table_folder_button.set_file(filename)  # the folder button below opens this one's folder
        gui_animation.flash_button(button="export_table_button", message=f"Saved to '{filename}'!",  # tag
                                   duration=gui_config.acknowledgment_duration, tooltip=app_state.export_table_tooltip)
    app_state.bg.submit(write_task)

# --------------------------------------------------------------------------------
# "Open file" dialog

def show_open_file_dialog():
    """Button callback. Show the open file dialog, for the user to pick a dataset to open.

    (And prepare the GUI for it: hide annotation, take the current item's keyboard mark off, ...)
    If you need to close it programmatically, call `filedialog_open.cancel()` so it'll trigger the callback (necessary to restore the GUI back into main window mode).
    """
    logger.debug("show_open_file_dialog: Showing open file dialog.")
    filedialog_open.show_file_dialog()
    app_state.enter_modal_mode()
    logger.debug("show_open_file_dialog: Done.")

def _open_file_callback(selected_files):
    """Callback that fires when the open file dialog closes."""
    logger.debug("_open_file_callback: Open file dialog callback triggered.")
    app_state.exit_modal_mode()
    if len(selected_files) > 1:  # Should not happen, since we set `multi_selection=False`.
        raise ValueError(f"Expected at most one selected file, got {len(selected_files)}.")
    if selected_files:
        selected_file = selected_files[0]
        logger.debug(f"_open_file_callback: User selected the file '{selected_file}'.")
        open_file(selected_file)
    else:  # empty selection -> cancelled
        logger.debug("_open_file_callback: Cancelled.")

def is_open_file_dialog_visible():
    """Return whether the open file dialog is open.

    We have this abstraction (not just `dpg.is_item_visible`) because the window might not exist yet.
    """
    if filedialog_open is None:
        return False
    return filedialog_open.is_visible()

# --------------------------------------------------------------------------------
# Animations, live updates

class PlotterPulsatingGlow(gui_animation.Animation):  # this animation is installed once, at app startup
    def __init__(self, cycle_duration):
        """Cyclic animation to pulsate the glow highlight for search result datapoints and selected datapoints."""
        # Ambient: it pulsates for as long as the plotter exists, so an idle-framerate throttle that read it
        # as activity would never let the app idle. It holds nothing belonging to the dataset either — the
        # highlight themes and the index boxes it drives are app-lifetime — which is what lets it sit
        # through a reset for new data instead of being torn down and rebuilt per dataset.
        super().__init__(ambient=True)
        self.cycle_duration = cycle_duration

    def render_frame(self, t):
        dt = (t - self.t0) / 10**9  # seconds since t0
        cycle_pos = dt / self.cycle_duration  # number of cycles since t0
        if cycle_pos > 1.0:  # prevent loss of accuracy in long sessions
            self.reset()
        cycle_pos = cycle_pos - float(int(cycle_pos))  # fractional part; raw position in animation cycle

        # We pulsate the search results and selected items at opposite phases to make both easy
        # to see when they overlap. We use colors that make the highlights stand out from the
        # default Viridis colormap used for plotting the data.
        #
        # For how to do this in DPG, see e.g. https://github.com/hoffstadt/DearPyGui/issues/1512
        # Basically, bind a custom theme to the GUI widgets that need to have their color animated,
        # and then edit the theme's colors per-frame (just before render).
        #
        # Convert animation cycle position to animation control channel value.
        # Same approach as in the AI avatar code, see `raven.server.modules.avatar.Animator.animate_breathing`.
        animation_pos = math.sin(cycle_pos * math.pi)**2  # 0 ... 1 ... 0, smoothly, with slow start and end, fast middle
        alpha_search = plotter.compute_highlight_alpha(animation_pos,
                                                       len(unbox(search.search_result_data_idxs_box)),
                                                       gui_config.n_many_searchresults)
        alpha_selection = plotter.compute_highlight_alpha(1.0 - animation_pos,
                                                          len(unbox(app_state.selection_data_idxs_box)),
                                                          gui_config.n_many_selection)
        dpg.set_value(search_results_highlight_color, (*gui_config.plotter_search_results_highlight_color, alpha_search))
        dpg.set_value(selection_highlight_color, (*gui_config.plotter_selection_highlight_color, alpha_selection))
        colorscale.pulse(animation_pos)

        return gui_animation.action_continue


def update_animations():
    # # Resize the search field dynamically. We don't need this with the current layout; keeping for documentation only.
    # # Note that in DPG, text widgets have no `width` (always zero), but they have a rect_size.
    # w_header, h_header = dpg.get_item_rect_size(search_header_text)
    # w_plotarea = dpg.get_item_width(theplot)
    # # x0, y0 = dpg.get_item_rect_min(search_header_text)
    # # print(w_header, w_plotarea, x0)
    # dpg.set_item_width("search_field", w_plotarea - w_header)

    # HACK: force correct info panel height.
    # At app startup, the main window thinks it has height=100, which is wrong.
    # The scroll end flasher needs the correct height for "item_information_panel"  # tag
    # to know the viewport coordinates for its bottom overlay.
    info_panel.update_height()
    update_plot_width()  # same startup problem, when the plot is not the last column

    # ----------------------------------------
    # Show loading spinner when info panel is refreshing

    info_panel_render_status_box = bgtask.ManagedTask.get_status_box("raven_visualizer_info_panel_render")
    if unbox(info_panel_render_status_box) is bgtask.status_pending:
        dpg.hide_item("info_panel_rendering_spinner")  # tag
        dpg.show_item("info_panel_pending_spinner")  # tag
    elif unbox(info_panel_render_status_box) is bgtask.status_running:
        dpg.hide_item("info_panel_pending_spinner")  # tag
        dpg.show_item("info_panel_rendering_spinner")  # tag
    else:  # bgtask.status_stopped
        dpg.hide_item("info_panel_pending_spinner")  # tag
        dpg.hide_item("info_panel_rendering_spinner")  # tag

    # ----------------------------------------
    # Update search-related GUI elements

    search.update_field_color()
    info_panel.update_current_search_result_status()  # The "[x/x]" topmost currently visible search result indicator (also moves the keyboard mark onto the current item)

    # ----------------------------------------
    # Update various other things that need per-frame updates

    info_panel.update_navigation_controls()  # Info panel top/bottom/pageup/pagedown buttons
    dragselect.on_frame()  # samples the mouse for a drag-select in progress

    if importer.has_task():
        importer_gui.update_status()

    # ----------------------------------------
    # Render all currently running animations

    gui_animation.animator.render_frame()


def reset_zoom():
    """Show the whole map, flashing the reset zoom button to say so, whether clicked or pressed as Ctrl+Home."""
    plotter.reset_zoom()
    gui_animation.flash_button(button="zoom_reset_button", tooltip="zoom_reset_tooltip",  # tag
                               duration=gui_config.acknowledgment_duration)

def zoom_in():
    """Zoom the map in about the centre of the view, flashing the zoom in button, whether clicked or pressed."""
    gui_animation.flash_button(button="zoom_in_button", tooltip="zoom_in_tooltip",  # tag
                               duration=gui_config.acknowledgment_duration)
    plotter.zoom(gui_config.zoom_factor)

def zoom_out():
    """Zoom the map out about the centre of the view, flashing the zoom out button, whether clicked or pressed."""
    gui_animation.flash_button(button="zoom_out_button", tooltip="zoom_out_tooltip",  # tag
                               duration=gui_config.acknowledgment_duration)
    plotter.zoom(1.0 / gui_config.zoom_factor)


# --------------------------------------------------------------------------------
# Set up the main window

logger.info("Initial GUI setup...")
with timer() as tim:
    with dpg.window(tag="main_window", label="Raven-visualizer main window") as main_window:  # DPG "window" inside the app OS window ("viewport"), container for the whole GUI
        with dpg.group(tag="main_container",
                       horizontal=True):  # Container to make a horizontal top-level layout

            # Info panel
            with dpg.group(tag="info_and_help"):
                # Title
                info_panel.build_header()

                # FIX: Trigger Markdown renderer to load all font families at startup, so it won't bite us with a race condition later when we populate the info panel.
                #
                # The render seems to be asynchronous, so if you populate other stuff into the same child window while `dpg_markdown` is loading its fonts,
                # some place in the rendering engine may forget where it was going. Some of your content will be omitted, and the rest abruptly injected
                # into the middle of the Markdown render that was in progress. Triggering the font loading now (while we're NOT populating the info panel
                # in a tight loop) seems to avoid this issue.
                #
                # This could also have something to do with the DPG container stack, which seems to be global. Just to be safe, we have already changed
                # both background renderers (the info panel and the annotation) not to use the container stack, but to parent each GUI widget explicitly.
                #
                # Note this dummy is deliberately *unwrapped*. Wrapped Markdown cannot be built before the first frame renders: wrapping measures the text,
                # measuring needs the face in DPG's atlas, a face reaches the atlas only between frames, and the thread that would render that frame is
                # this one. `get_text_size` raises there rather than waiting forever. Unwrapped text measures nothing, which is what lets this run here.
                #
                # It goes inside the info panel header, which has no scrollbar, so the "hello" it renders is clipped away rather than shown. That is the
                # header's only involvement: this is a DPG startup concern, not part of what the header displays.
                with dpg.group(tag="markdown_font_loader_trigger_dummy", parent="item_information_header"):  # tag
                    dpg_markdown.add_text("hello, *hello*, **hello**, ***hello***")  # regular, bold, italic, bold italic

                info_panel.build_navigation_controls()

                # Item information content.
                # The content group itself (alias "info_panel_content_group") is created by `info_panel.build_window()`;
                # it must be the *first* child, before the end spacer — the info panel worker inserts new builds using
                # `before="info_panel_content_end_spacer"`.
                with dpg.child_window(tag="item_information_panel",
                                      width=gui_config.info_panel_w,
                                      height=gui_config.main_window_h - gui_config.info_panel_reserved_h):
                    dpg.add_spacer(width=gui_config.info_panel_w - 20, height=0, tag="info_panel_content_end_spacer")

                # Plotter help
                with dpg.child_window(tag="plotter_help_panel",
                                      width=gui_config.info_panel_w,
                                      autosize_y=True,
                                      no_scrollbar=True,
                                      no_scroll_with_mouse=True):
                    @call  # avoid polluting top-level namespace
                    def _():
                        help_heading_color = (255, 255, 255, 255)
                        help_text_color = (180, 180, 180, 255)
                        # The title, and on the same line the plotter's buttons: the selection modes, and reset zoom.
                        with dpg.table(header_row=False, borders_innerV=False, borders_outerV=False):
                            dpg.add_table_column(width_stretch=True)
                            dpg.add_table_column(width_fixed=True)
                            with dpg.table_row():
                                dpg.add_text("Plotter controls", color=help_heading_color, tag="plotter_help_header_text")
                                with dpg.group(horizontal=True):
                                    dragselect.build_mode_buttons(app_state.themes_and_fonts)
                                    dpg.add_spacer(width=8)
                                    for tag, icon, callback, caption in (("zoom_in_button", fa.ICON_MAGNIFYING_GLASS_PLUS, zoom_in, "Zoom in [Numpad +]"),  # tag
                                                                         ("zoom_out_button", fa.ICON_MAGNIFYING_GLASS_MINUS, zoom_out, "Zoom out [Numpad -]")):  # tag
                                        dpg.add_button(label=icon, tag=tag, callback=callback, width=gui_config.toolbutton_w)
                                        dpg.bind_item_font(tag, app_state.themes_and_fonts.icon_font_solid)
                                        with dpg.tooltip(tag, tag=f"{tag[:-len('_button')]}_tooltip"):  # tag
                                            dpg.add_text(caption)
                                    dpg.add_button(label=fa.ICON_HOUSE,
                                                   tag="zoom_reset_button",
                                                   callback=reset_zoom,
                                                   width=gui_config.toolbutton_w)
                                    dpg.bind_item_font("zoom_reset_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                                    with dpg.tooltip("zoom_reset_button", tag="zoom_reset_tooltip"):  # tag
                                        dpg.add_text("Reset zoom [Ctrl+Home]", tag="zoom_reset_tooltip_text")
                        with dpg.drawlist(width=gui_config.info_panel_w - 20, height=1):
                            dpg.draw_line((0, 0), (gui_config.info_panel_w - 21, 0), color=(140, 140, 140, 255), thickness=1)
                        with dpg.table(header_row=False):
                            dpg.add_table_column()
                            dpg.add_table_column()
                            dpg.add_table_column()
                            dpg.add_table_column()
                            dpg.add_table_column()
                            dpg.add_table_column()
                            with dpg.table_row():
                                # dpg.add_text("Zoom", color=help_heading_color)
                                # dpg.add_text("Wheel", color=help_dim_color)
                                dpg.add_text("Pan", color=help_heading_color)
                                dpg.add_text("Middle-drag", color=help_text_color)
                                dpg.add_text("Zoom region", color=help_heading_color)
                                dpg.add_text("Right-drag", color=help_text_color)
                                dpg.add_text("Reset zoom", color=help_heading_color)
                                dpg.add_text("Double-click", color=help_text_color)
                            with dpg.table_row():
                                dpg.add_text("Select", color=help_heading_color)
                                dpg.add_text("Left-drag", color=help_text_color)
                                dpg.add_text("Select more", color=help_heading_color)
                                dpg.add_text("with Shift", color=help_text_color)
                                dpg.add_text("Select less", color=help_heading_color)
                                dpg.add_text("with Ctrl", color=help_text_color)

            # Toolbar
            with dpg.group(horizontal=False, tag="toolbar_group"):
                def add_separator(*, height=None, line=True, line_offset=None):
                    if height is None:
                        height = gui_config.toolbar_separator_h
                    guiutils.add_toolbar_separator(horizontal=False,
                                                   toolbar_extent=gui_config.toolbar_inner_w,
                                                   size=height, line=line,
                                                   line_offset=line_offset)
                if gui_config.toolbutton_indent is None:
                    gui_config.toolbutton_indent = (gui_config.toolbar_inner_w - gui_config.toolbutton_w) // 2  # pixels, to center the buttons

                dpg.add_text("Tools", tag="toolbar_header_text")
                add_separator(height=gui_config.toolbar_separator_h // 2, line_offset=0)

                # File controls

                dpg.add_button(label=fa.ICON_FOLDER,
                               tag="open_file_button",
                               callback=show_open_file_dialog,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("open_file_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                with dpg.tooltip("open_file_button", tag="open_file_tooltip"):  # tag
                    dpg.add_text("Open dataset [Ctrl+O]", tag="open_file_tooltip_text")

                dpg.add_button(label=fa.ICON_DOWNLOAD,
                               tag="open_importer_window_button",
                               callback=importer_gui.toggle_window,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("open_importer_window_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                with dpg.tooltip("open_importer_window_button", tag="open_importer_window_tooltip"):  # tag
                    dpg.add_text("Import BibTeX files [Ctrl+I]", tag="open_importer_window_tooltip_text")

                # Zoom to selection. (Reset zoom is with the plotter's controls, in the panel under the info panel.)

                # # TODO: Does not work currently (tested: DPG 1.11, 2.0.0), sets constraints too so zoom/pan no longer works. Wait for new DPG version?
                # def zoom_to_selection():
                #     selection_data_idxs = unbox(selection_data_idxs_box)  # item indices into `sorted_xxx`
                #     if not len(selection_data_idxs):
                #         return
                #     xmin = np.min(dataset.sorted_lowdim_data[selection_data_idxs][:, 0])
                #     xmax = np.max(dataset.sorted_lowdim_data[selection_data_idxs][:, 0])
                #     ymin = np.min(dataset.sorted_lowdim_data[selection_data_idxs][:, 1])
                #     ymax = np.max(dataset.sorted_lowdim_data[selection_data_idxs][:, 1])
                #     dpg.set_axis_limits("axis0", xmin, xmax)
                #     dpg.set_axis_limits("axis1", ymin, ymax)
                # dpg.add_button(label="Zoom selection", tag="zoom_to_selection_button",
                #                callback=zoom_to_selection)
                # with dpg.tooltip("zoom_to_selection_button"):  # tag
                #     dpg.add_text("Zoom to currently selected items")

                add_separator()

                # Selection controls

                dpg.add_button(label=fa.ICON_ARROW_ROTATE_LEFT,
                               tag="selection_undo_button",
                               callback=selection.undo,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w,
                               enabled=False)
                dpg.bind_item_font("selection_undo_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                dpg.bind_item_theme("selection_undo_button", "disablable_widget_theme")  # tag
                with dpg.tooltip("selection_undo_button", tag="selection_undo_tooltip"):  # tag
                    dpg.add_text("Undo selection change [Ctrl+Shift+Z]",
                                 tag="selection_undo_tooltip_text")

                dpg.add_button(label=fa.ICON_ARROW_ROTATE_RIGHT,
                               tag="selection_redo_button",
                               callback=selection.redo,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w,
                               enabled=False)
                dpg.bind_item_font("selection_redo_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                dpg.bind_item_theme("selection_redo_button", "disablable_widget_theme")  # tag
                with dpg.tooltip("selection_redo_button", tag="selection_redo_tooltip"):  # tag
                    dpg.add_text("Redo selection change [Ctrl+Shift+Y]",
                                 tag="selection_redo_tooltip_text")

                def select_search_results():
                    """Select all datapoints matching the current search, of those that can be interacted with."""
                    selection.update(search.interactable_matches(),
                                     selection.keyboard_state_to_mode())
                dpg.add_button(label=fa.ICON_MAGNIFYING_GLASS,
                               tag="select_search_results_button",
                               callback=select_search_results,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("select_search_results_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                with dpg.tooltip("select_search_results_button", tag="select_search_results_tooltip"):  # tag
                    dpg.add_text("Select items matched by current search [Enter, while the search field has focus]\n    with Shift: add\n    with Ctrl: subtract\n    with Ctrl+Shift: intersect",
                                 tag="select_search_results_tooltip_text")

                def select_visible_all():
                    """Select those datapoints that are currently visible in the plotter view."""
                    selection.update(plotter.get_visible_datapoints(),
                                     selection.keyboard_state_to_mode())
                dpg.add_button(label=fa.ICON_SQUARE,
                               tag="select_visible_all_button",
                               callback=select_visible_all,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("select_visible_all_button", app_state.themes_and_fonts.icon_font_regular)  # tag
                with dpg.tooltip("select_visible_all_button", tag="select_visible_all_tooltip"):  # tag
                    dpg.add_text("Select items currently on-screen in the plotter [F9]\n    with Shift: add\n    with Ctrl: subtract\n    with Ctrl+Shift: intersect",
                                 tag="select_visible_all_tooltip_text")

                add_separator(height=gui_config.toolbar_separator_h // 2, line=False)  # selecting, then showing what is selected
                dpg.add_button(label=fa.ICON_CLOUD,
                               tag="word_cloud_button",
                               callback=word_cloud.toggle_window,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("word_cloud_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                # Self-sizing: `word_cloud` swaps in a "please wait" caption while a cloud is rendering.
                app_state.word_cloud_tooltip = gui_tooltip.Tooltip("word_cloud_button",  # tag
                                                                    "Toggle word cloud window [F10]")

                dpg.add_button(label=fa.ICON_CHART_COLUMN,
                               tag="histogram_button",
                               callback=histogram.toggle_window,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("histogram_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                dpg.add_tooltip("histogram_button", tag="histogram_tooltip")  # tag
                dpg.add_text("Toggle histogram window: records per cluster or per year, for print [F12]",
                             parent="histogram_tooltip")  # tag

                add_separator(height=gui_config.toolbar_separator_h // 2, line=False)  # showing, then exporting
                dpg.add_button(label=fa.ICON_TABLE,
                               tag="export_table_button",
                               callback=lambda: show_export_table_dialog(),
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("export_table_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                # Self-sizing: the save flashes its acknowledgment into it.
                app_state.export_table_tooltip = gui_tooltip.Tooltip("export_table_button",  # tag
                                                                     "Export a table of the clusters, or of the years, "
                                                                     "as the map is coloured [Ctrl+T]\n\nEach with its size, "
                                                                     "keywords and example titles, as a spreadsheet\n"
                                                                     "(.xlsx, .ods, .tsv) or a document (.docx, .odt, .md).\n\n"
                                                                     "Of the selection, when there is one; else of the\n"
                                                                     "whole dataset.")
                app_state.export_table_folder_button = folderbutton.FolderButton(
                    tag="export_table_folder_button", caption="Open the folder of the last exported table [Ctrl+Shift+O]",
                    icon_font=app_state.themes_and_fonts.icon_font_solid, duration=gui_config.acknowledgment_duration,
                    indent=gui_config.toolbutton_indent, width=gui_config.toolbutton_w)

                # Miscellaneous controls

                add_separator()
                dpg.add_button(label=fa.ICON_LEFT_RIGHT,
                               tag="panel_side_button",
                               callback=lambda: toggle_panel_side(),  # defined below, looked up when clicked
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("panel_side_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                dpg.add_tooltip("panel_side_button", tag="panel_side_tooltip")  # tag
                dpg.add_text("Move the info panel to the other side [Ctrl+Shift+P]", parent="panel_side_tooltip")  # tag

                def toggle_fullscreen():
                    dpg.toggle_viewport_fullscreen()
                    resize_gui()  # see below
                dpg.add_button(label=fa.ICON_EXPAND,
                               tag="fullscreen_button",
                               callback=toggle_fullscreen,
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("fullscreen_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                with dpg.tooltip("fullscreen_button", tag="fullscreen_tooltip"):  # tag
                    dpg.add_text("Toggle fullscreen [F11]",
                                 tag="fullscreen_tooltip_text")

                add_separator()

                # We'll define and bind the callback later, when we set up the help window.
                dpg.add_button(label=fa.ICON_CIRCLE_QUESTION,
                               tag="help_button",
                               indent=gui_config.toolbutton_indent,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("help_button", app_state.themes_and_fonts.icon_font_regular)  # tag
                with dpg.tooltip("help_button", tag="help_tooltip"):  # tag
                    dpg.add_text("Open the help card [F1]",
                                 tag="help_tooltip_text")

            # Search and plotter
            # Sized by `update_plot_width` from the first frame on, whichever side it is on; this is an estimate.
            with dpg.child_window(tag="search_and_plotter_panel",
                                  width=(gui_config.main_window_w - gui_config.info_panel_w
                                         - gui_config.toolbar_inner_w - 4 * guiutils.DPG_WINDOW_PADDING),
                                  autosize_y=True):
                # Search bar
                #
                # The plotter can't take height=-1 if it's the first item, so for now, put the search at the top.
                with dpg.group(tag="search_group",
                               horizontal=True):
                    dpg.add_text("Search", color=guiutils.DIM_TEXT_COLOR, tag="search_header_text")  # tag  # TODO: DRY duplicate definitions for labels

                    def clear_search():
                        """Empty the search field and the search it committed. The button and Ctrl+Shift+F.

                        Safe to call whether or not the field holds the caret, which is the difference
                        between the two callers: a click has already moved focus off the field, and the
                        hotkey can arrive mid-word with the caret still in it.
                        """
                        guiutils.set_input_text("search_field", "", park_focus_on="clear_search_button")  # tag
                        search.update()  # we should wait, because this button may get hammered.
                        gui_animation.give_caret("search_field")  # tag
                    dpg.add_button(label=fa.ICON_X, callback=clear_search, tag="clear_search_button")
                    dpg.bind_item_font("clear_search_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                    with dpg.tooltip("clear_search_button", tag="clear_search_tooltip"):  # tag
                        dpg.add_text("Clear the search [Ctrl+Shift+F]",
                                     tag="clear_search_tooltip_text")
                    with dpg.theme(tag="clear_search_theme"):  # tag
                        with dpg.theme_component(dpg.mvAll):
                            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 96, 96))  # make the icon on the "clear search" button red
                    dpg.bind_item_theme("clear_search_button", "clear_search_theme")  # tag

                    dpg.add_input_text(tag="search_field",
                                       default_value="",
                                       hint="[Ctrl+F] [incremental fragment search; 'cat photo' finds 'photocatalytic'; lowercase = any case; \"cat photo\" = phrase; @smith = author; #7 = cluster; ~2022 = year]",
                                       width=-1,
                                       callback=search.search_field_callback)

                    with dpg.theme(tag="search_field_theme"):
                        with dpg.theme_component(dpg.mvInputText):
                            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255), tag="search_field_text_color")
                            dpg.add_theme_color(dpg.mvThemeCol_TextDisabled, (140, 140, 140))
                    dpg.bind_item_theme("search_field", "search_field_theme")  # tag

                # Readouts about the dataset shown, and the controls that act on them. Above the plot, which fills
                # the rest of the column. Hidden while no dataset is loaded; `plotter.load_dataset` fills it.
                # Two tables, so that the controls sit flush right: in each, the first column stretches and the
                # second fits its content. One table per row, as a second row in the first table would sit under
                # the first row's widest content, left-aligned.
                # A reset per filter, at the left end of its controls and styled like the search field's clear
                # button: undoing one filter keeps the other, where *Show all* discards the whole view.
                with dpg.theme(tag="filter_reset_theme"):  # tag
                    with dpg.theme_component(dpg.mvButton):
                        dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 96, 96))
                    with dpg.theme_component(dpg.mvButton, enabled_state=False):
                        dpg.add_theme_color(dpg.mvThemeCol_Text, guiutils.DISABLED_TEXT_COLOR)

                def _add_filter_reset_button(tag: str, *, callback) -> None:
                    dpg.add_button(label=fa.ICON_X, callback=callback, tag=tag, enabled=False)
                    dpg.bind_item_font(tag, app_state.themes_and_fonts.icon_font_solid)
                    dpg.bind_item_theme(tag, "filter_reset_theme")  # tag

                table_options = dict(header_row=False, policy=dpg.mvTable_SizingFixedFit, borders_innerV=False,
                                     borders_outerV=False, borders_innerH=False, borders_outerH=False)
                with dpg.group(tag="display_filters_group", show=False):
                    with dpg.table(**table_options):
                        dpg.add_table_column(width_stretch=True)
                        dpg.add_table_column(width_fixed=True)
                        with dpg.table_row():
                            with dpg.group(horizontal=True):
                                # One readout in two texts, each with its own tooltip; spaced as a space is.
                                with dpg.group(horizontal=True, horizontal_spacing=4):
                                    dpg.add_text("", tag="dataset_purity_text", color=guiutils.DIM_TEXT_COLOR)
                                    dpg.add_text("", tag="author_concentration_text", color=guiutils.DIM_TEXT_COLOR)
                                # Says that not every record is in full colour, and is the way back: present exactly
                                # while a display filter grays or hides something.
                                filters_pill = pill.Pill(tag="filters",
                                                         icon_font=app_state.themes_and_fonts.icon_font_solid,
                                                         callback=lambda: show_all())
                            with dpg.group(horizontal=True):
                                _add_filter_reset_button("reset_misc_cutoff_button", callback=lambda: reset_misc_cutoff())
                                dpg.add_text("Misc", color=guiutils.DIM_TEXT_COLOR, tag="misc_mode_label_text")
                                dpg.add_combo(items=list(displaystate.MISC_MODES),
                                              default_value=displaystate.GRAYED,
                                              tag="misc_mode_combo",
                                              width=80,
                                              callback=lambda: apply_display_filters())
                                dpg.add_spacer(width=8)
                                dpg.add_text("Cutoff", color=guiutils.DIM_TEXT_COLOR, tag="purity_cutoff_label_text")
                                # Each slider names its quantity in its own text, so the row needs no more labels.
                                with dpg.group(tag="purity_cutoff_controls", horizontal=True):
                                    dpg.add_slider_int(tag="purity_cutoff_slider",
                                                       min_value=0,
                                                       max_value=100,
                                                       default_value=0,
                                                       format="purity %d%%",
                                                       width=120,
                                                       callback=lambda: apply_display_filters())
                                # The maximum is the largest cluster's size, set when a dataset is loaded.
                                dpg.add_slider_int(tag="size_cutoff_slider",
                                                   min_value=0,
                                                   max_value=100,
                                                   default_value=0,
                                                   format="size %d",
                                                   width=100,
                                                   callback=lambda: apply_display_filters())
                    with dpg.table(**table_options):
                        dpg.add_table_column(width_stretch=True)
                        dpg.add_table_column(width_fixed=True)
                        with dpg.table_row():
                            # Under the readouts rather than beside one filter, as it applies to the records every
                            # filter grays.
                            dpg.add_checkbox(label="Grayed points selectable",
                                             tag="grayed_selectable_checkbox",
                                             default_value=False,
                                             enabled=False,
                                             callback=lambda sender, app_data: set_grayed_selectable(app_data))
                            dpg.bind_item_theme("grayed_selectable_checkbox", "disablable_widget_theme")  # tag
                            # The year filter: a range, and how the records outside it are shown. `plotter.load_dataset`
                            # sets the range to the dataset's span, and hides these where no record has a year.
                            with dpg.group(tag="year_filter_controls", horizontal=True):
                                _add_filter_reset_button("reset_years_button", callback=lambda: reset_years())
                                dpg.add_text("Years", color=guiutils.DIM_TEXT_COLOR, tag="year_filter_label_text")
                                dpg.add_input_int(tag="year_from_input", width=100, step=1,
                                                  callback=lambda: set_year_range(moved_first=True))
                                dpg.add_text("to", color=guiutils.DIM_TEXT_COLOR, tag="year_filter_to_text")
                                dpg.add_input_int(tag="year_to_input", width=100, step=1,
                                                  callback=lambda: set_year_range(moved_first=False))
                                dpg.add_combo(items=list(displaystate.YEAR_MODES),
                                              default_value=displaystate.GRAYED,
                                              tag="year_mode_combo",
                                              width=80,
                                              callback=lambda: apply_display_filters())
                                dpg.add_spacer(width=8)
                                dpg.add_text("Colour by", color=guiutils.DIM_TEXT_COLOR, tag="color_by_label_text")
                                dpg.add_combo(items=list(displaystate.GROUPINGS),
                                              default_value=displaystate.CLUSTER,
                                              tag="color_by_combo",
                                              width=140,  # "author (papers)"
                                              callback=lambda: set_grouping(dpg.get_value("color_by_combo")))  # tag
                                # The spacer keeps the drawlist from directly following the combo: there, DPG reports the
                                # combo's focus as the bar's rectangles', and the combo never answers as focused.
                                dpg.add_spacer(width=1)
                                colorscale.add_bar()
                for year_input in ("year_from_input", "year_to_input"):  # tag
                    with dpg.tooltip(year_input, tag=f"{year_input}_tooltip"):
                        dpg.add_text("The years to show in full colour, inclusive. A record with no year counts as "
                                     "outside them.\nThe whole span shows everything.",
                                     tag=f"{year_input}_tooltip_text")
                with dpg.tooltip("reset_years_button", tag="reset_years_tooltip"):  # tag
                    dpg.add_text("Show every year again. Keeps the filter mode.",
                                 tag="reset_years_tooltip_text")
                with dpg.tooltip("reset_misc_cutoff_button", tag="reset_misc_cutoff_tooltip"):  # tag
                    dpg.add_text("Set the cutoffs back to 0, showing every cluster as itself. Keeps the filter mode.",
                                 tag="reset_misc_cutoff_tooltip_text")
                with dpg.tooltip("year_mode_combo", tag="year_mode_tooltip"):  # tag
                    dpg.add_text("How the records outside the years are shown: grayed out beneath the rest, or hidden.\n\n"
                                 "[F5] next, [Shift+F5] previous\n"
                                 "[Ctrl+E] to focus; then Up, Down, Home, End to choose, Esc to leave\n"
                                 "While focused: Left, Right to move the years; with Shift the first year only, with Ctrl the last",
                                 tag="year_mode_tooltip_text")
                with dpg.tooltip("color_by_combo", tag="color_by_tooltip"):  # tag
                    dpg.add_text("What the map is coloured by, and the info panel and the tooltip grouped by:\n"
                                 "the cluster; the clusters ranked by size or by purity, the largest or purest brightest;\n"
                                 "the year, a record with no year taking the Misc colour; or the most prolific authors,\n"
                                 "by name, by paper count, or by how focused their papers are, the rest in Others.\n\n"
                                 "[F2] next, [Shift+F2] previous\n"
                                 "[Ctrl+B] to focus; then Up, Down, Home, End to choose, Esc to leave",
                                 tag="color_by_tooltip_text")
                with dpg.tooltip("grayed_selectable_checkbox", tag="grayed_selectable_tooltip"):  # tag
                    dpg.add_text("Let the grayed records be hovered and selected, like those in colour.\n"
                                 "Available while some records are grayed out.",
                                 tag="grayed_selectable_tooltip_text")
                with dpg.tooltip("misc_mode_combo", tag="misc_mode_tooltip"):  # tag
                    dpg.add_text("How the records in Misc are shown: in colour, grayed out beneath the rest, or hidden.\n\n"
                                 "[F4] next, [Shift+F4] previous\n"
                                 "[Ctrl+M] to focus; then Up, Down, Home, End to choose, Esc to leave",
                                 tag="misc_mode_tooltip_text")
                # The explanation of both the readout and the cutoff, on the slider: a reader hovers a control, not a label.
                with dpg.tooltip("purity_cutoff_slider", tag="purity_cutoff_tooltip"):  # tag
                    dpg.add_text(entry_renderer.PURITY_EXPLANATION, tag="purity_cutoff_tooltip_text")
                with dpg.tooltip("author_concentration_text", tag="author_concentration_tooltip"):  # tag
                    dpg.add_text(authors.CONCENTRATION_EXPLANATION, tag="author_concentration_tooltip_text")
                with dpg.tooltip("size_cutoff_slider", tag="size_cutoff_tooltip"):  # tag
                    dpg.add_text("The clusters with at least this many records keep their colours; the rest are shown as Misc,\n"
                                 "on the map and in the info panel. With the purity cutoff, this narrows the map to the clusters\n"
                                 "worth reading: a cluster below either cutoff goes to Misc.\n\n"
                                 "Ctrl+click to type a value.",
                                 tag="size_cutoff_tooltip_text")

                # Plotter.
                # Configure explicitly so we are future-proof against possible defaults changes in DPG.
                with dpg.plot(tag="plot",
                              label="Semantic map [no dataset loaded]",  # TODO: DRY duplicate definitions for labels
                              width=-1,
                              height=-1,
                              no_menus=True,
                              delay_search=True,  # possible optimization, we don't need to access the actual scatter series often.
                              fit_button=dpg.mvMouseButton_Left,
                              pan_button=dpg.mvMouseButton_Middle,
                              box_select_button=dpg.mvMouseButton_Right,
                              box_select_cancel_button=dpg.mvMouseButton_Left) as theplot:  # The plot itself, with title. -1 = use whole parent container area (for widgets that support that feature).
                    # A DPG plot must have exactly one x axis, and one to three y axes. An y axis owns the data widget ("series").
                    dpg.add_plot_axis(dpg.mvXAxis, label="x", tag="axis0")
                    dpg.add_plot_axis(dpg.mvYAxis, label="y", tag="axis1")

                    # Create themes for highlighting datapoints.
                    search_results_highlight_color = None
                    selection_highlight_color = None
                    @call
                    def _():
                        # Data items hovered over by the mouse cursor.
                        color = (255, 255, 255, 40)  # actual color (this one does not need to be dynamic)
                        with dpg.theme(tag="my_selection_theme"):
                            with dpg.theme_component(dpg.mvScatterSeries):
                                dpg.add_theme_color(dpg.mvPlotCol_Line, color, category=dpg.mvThemeCat_Plots)
                                dpg.add_theme_style(dpg.mvPlotStyleVar_MarkerSize, 6, category=dpg.mvThemeCat_Plots)

                        # Data items currently selected. Data points to be filled in by selection handler.
                        color = (180, 255, 255, 40)  # dummy color; animated by `update_animations`
                        with dpg.theme(tag="my_selection_datapoints_theme"):
                            with dpg.theme_component(dpg.mvScatterSeries):
                                global selection_highlight_color
                                selection_highlight_color = dpg.add_theme_color(dpg.mvPlotCol_Line, color, category=dpg.mvThemeCat_Plots)
                                dpg.add_theme_style(dpg.mvPlotStyleVar_MarkerSize, 6, category=dpg.mvThemeCat_Plots)

                        # Data items matching the current search. Data points to be filled in by search handler.
                        color = (255, 255, 255, 32)  # dummy color; animated by `update_animations`
                        with dpg.theme(tag="my_search_results_theme"):
                            with dpg.theme_component(dpg.mvScatterSeries):
                                global search_results_highlight_color
                                search_results_highlight_color = dpg.add_theme_color(dpg.mvPlotCol_Line, color, category=dpg.mvThemeCat_Plots)
                                dpg.add_theme_style(dpg.mvPlotStyleVar_MarkerSize, 6, category=dpg.mvThemeCat_Plots)

                        plotter.create_highlight_series()  # some utilities may access the highlight series before the app has completely booted up
                dpg.bind_item_theme("plot", "my_plotter_theme")

    # The columns of the main window, left to right, for each side the info panel can be on. The toolbar
    # stays between the other two.
    _COLUMNS = {"left": ("info_and_help", "toolbar_group", "search_and_plotter_panel"),  # tag
                "right": ("search_and_plotter_panel", "toolbar_group", "info_and_help")}  # tag

    def arrange_columns(side: str) -> None:
        """Put the main window's columns in the order for the info panel being on `side`, `"left"` or `"right"`."""
        for column in _COLUMNS[side]:  # each to the end in turn, which leaves them in this order
            dpg.move_item(column, parent="main_container")  # tag

    # Which side the info panel is on: the command line if it says, else as when the app last closed.
    saved_state = savedstate.load(visualizer_config.state_file)
    panel_side = opts.panel_side if opts.panel_side is not None else saved_state["panel_side"]
    word_cloud.set_mode(saved_state["word_cloud_mode"])
    word_cloud.set_themes_keep_corpus_wide(saved_state["word_cloud_shared_themes"])
    word_cloud.set_export_size(saved_state["word_cloud_export_size"])
    histogram.set_scale(saved_state["histogram_scale"])
    histogram.set_save_size(saved_state["histogram_save_size"])
    colorscale.set_figure_background(saved_state["figure_background"])
    histogram.set_labels(tallest=saved_state["histogram_tallest"], unreadable=saved_state["histogram_unreadable"],
                         themes=saved_state["histogram_themes"], scatter=saved_state["histogram_scatter"],
                         trend=saved_state["histogram_trend"], coauthors=saved_state["histogram_coauthors"])
    # The plot column is drawn first in the first frame whatever the side, and a left panel is moved into
    # place a few frames later (below). DPG refuses `focus_item` into a child window moved in front of a
    # sibling that the first frame drew before it: with the plot column drawn second, every swap that brought
    # it to the front left Ctrl+F unable to reach the search field, and nothing done afterwards undoes that.
    # Until the left panel is in place the window is drawn at zero alpha, which counts as drawing but shows
    # nothing, so a start does not show the panel jumping across; a hidden window would not count.
    # `investigations/dpg-focus/focus_after_move_item_probe.py` measures all of it.
    arrange_columns("right")
    if panel_side == "left":
        with dpg.theme(tag="startup_invisible_theme"):
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_Alpha, 0.0, category=dpg.mvThemeCat_Core)
        dpg.bind_item_theme("main_window", "startup_invisible_theme")  # tag

    # Word cloud display. It sizes itself to the default image when first shown; after that, the user sizes it.
    with dpg.window(show=False, modal=False, no_title_bar=False, tag="word_cloud_window",
                    label="Word cloud",
                    no_scrollbar=True, autosize=True):
        dpg.add_image("word_cloud_texture", tag="word_cloud_image")
        with dpg.group(horizontal=True, tag="word_cloud_toolbar"):
            colorscale.add_figure_background_button("word_cloud_background_button",  # tag
                                                    icon_font=app_state.themes_and_fonts.icon_font_solid,
                                                    indent=gui_config.toolbutton_indent, width=gui_config.toolbutton_w)
            dpg.add_button(label=fa.ICON_HARD_DRIVE,
                           tag="word_cloud_save_button",
                           callback=word_cloud.show_save_dialog,
                           width=gui_config.toolbutton_w)
            dpg.bind_item_font("word_cloud_save_button", app_state.themes_and_fonts.icon_font_solid)  # tag
            # ImGui's own tooltips in this window: a self-sizing `Tooltip` is a window, and would sit beneath this
            # non-modal one once it has been clicked, ImGui keeping windows in focus order.
            dpg.add_tooltip("word_cloud_save_button", tag="word_cloud_save_tooltip")  # tag
            dpg.add_text("Save word cloud as PNG [Ctrl+S]", tag="word_cloud_save_tooltip_text", parent="word_cloud_save_tooltip")  # tag
            app_state.word_cloud_folder_button = folderbutton.FolderButton(
                tag="word_cloud_folder_button", caption="Open the folder of the last saved word cloud [Ctrl+Shift+O]",
                icon_font=app_state.themes_and_fonts.icon_font_solid, duration=gui_config.acknowledgment_duration,
                width=gui_config.toolbutton_w, plain_tooltip=True)
            # The save controls first, as in the histogram's toolbar, and a line between them and the rest.
            word_cloud.add_export_size_control()
            guiutils.add_toolbar_separator(horizontal=True, toolbar_extent=gui_config.window_toolbar_row_h,
                                           size=gui_config.window_toolbar_separator_w)
            word_cloud.add_mode_control()

    # Histogram display: the colour bar's counts, large enough to print.
    # It sizes itself to the default image when first shown; after that, the user sizes it, and the figure follows.
    with dpg.window(show=False, modal=False, no_title_bar=False, tag="histogram_window",
                    label="Histogram",
                    no_scrollbar=True, autosize=True):
        dpg.add_image("histogram_texture", tag="histogram_image")
        histogram.add_tooltip()
        with dpg.group(horizontal=False, tag="histogram_toolbar"):
            with dpg.group(horizontal=True):  # saving, and the scale
                colorscale.add_figure_background_button("histogram_background_button",  # tag
                                                        icon_font=app_state.themes_and_fonts.icon_font_solid,
                                                        indent=gui_config.toolbutton_indent, width=gui_config.toolbutton_w)
                dpg.add_button(label=fa.ICON_HARD_DRIVE,
                               tag="histogram_save_button",
                               callback=histogram.show_save_dialog,
                               width=gui_config.toolbutton_w)
                dpg.bind_item_font("histogram_save_button", app_state.themes_and_fonts.icon_font_solid)  # tag
                # ImGui's own tooltips in this window, as in the word cloud's.
                dpg.add_tooltip("histogram_save_button", tag="histogram_save_tooltip")  # tag
                dpg.add_text("Save histogram as PNG, PDF or SVG [Ctrl+S]", tag="histogram_save_tooltip_text",
                             parent="histogram_save_tooltip")  # tag
                app_state.histogram_folder_button = folderbutton.FolderButton(
                    tag="histogram_folder_button", caption="Open the folder of the last saved histogram [Ctrl+Shift+O]",
                    icon_font=app_state.themes_and_fonts.icon_font_solid, duration=gui_config.acknowledgment_duration,
                    width=gui_config.toolbutton_w, plain_tooltip=True)
                histogram.add_save_size_control()
                guiutils.add_toolbar_separator(horizontal=True, toolbar_extent=gui_config.window_toolbar_row_h,
                                               size=gui_config.window_toolbar_separator_w)
                histogram.add_scale_control()
            with dpg.group(horizontal=True):  # what is labelled and drawn
                histogram.add_label_controls()

    # BibTeX importer integration. This allows invoking the BibTeX importer from the Raven-visualizer GUI.
    importer_gui.setup_themes()  # its ambient glow registers with the animator, so once per app, not per window
    importer_gui.build_window()

logger.info(f"    Done in {tim.dt:0.6g}s.")

# --------------------------------------------------------------------------------
# Annotation tooltip subsystem wire-up
annotation.build_window()
colorscale.build_tooltip()
app_state.update_mouse_hover = annotation.update  # Published here (not inside the module) so cross-module callers can reach it via `app_state`.

# --------------------------------------------------------------------------------
# Item information panel subsystem wire-up
info_panel.build_window()
app_state.update_info_panel = info_panel.update  # Published here so cross-module callers (selection, update_search) can reach it via `app_state`.


# --------------------------------------------------------------------------------
# Built-in help window

# Nothing in a hotkey table may wrap: the two column-groups share table rows, so one wrapped cell makes
# that row taller and pushes *both* groups down from there on, destroying the blank-row grouping this
# layout spends its space to achieve. An action or note that does not fit gets shortened, not wrapped.
# See `raven-style-guide.md`, "User-facing text".
#
# The debug keys (Ctrl+Shift+M/R/T/L) are deliberately absent: they are developer tools, `README.md`
# documents them, and the card is what a visitor reads.
#: Each auxiliary window's keys that work from the main window: the one that opens it, first, and any that switch what
#: it shows. The opening key is on both the keyboard page and the Windows page, from this one definition, because a
#: key described twice on one card must read the same both times.
_WINDOW_LEADERS = {
    "word_cloud": (env(key_indent=0, key="F10", action_indent=0, action="Toggle the word cloud window", notes="From the selection"),
                   env(key_indent=1, key="Shift+F10", action_indent=0, action="Next mode: phrases, words, themes", notes="Kept between sessions"),
                   env(key_indent=1, key="Ctrl+F10", action_indent=0, action="Shared themes on or off", notes="In themes mode")),
    "histogram": (env(key_indent=0, key="F12", action_indent=0, action="Toggle the histogram window", notes="Records per cluster or year"),
                  env(key_indent=1, key="Shift+F12", action_indent=0, action="Next scale: adaptive, log, linear", notes="Kept between sessions")),
    "importer": (env(key_indent=0, key="Ctrl+I", action_indent=0, action="Toggle the importer window", notes="This is how a dataset is made"),),
}

#: The Windows page's table: each auxiliary window led by its keys from the main window, and under them the keys that
#: work while the window is open, which is what their notes say. In two columns laid out as the prose below them is,
#: the word cloud and the importer on the left and the histogram on the right.
window_hotkey_info = (*_WINDOW_LEADERS["word_cloud"],
                      env(key_indent=1, key="Ctrl+S", action_indent=0, action="Save the word cloud as a PNG", notes="Word cloud window"),
                      env(key_indent=1, key="Ctrl+Shift+S", action_indent=0, action="Next size to save at", notes="Word cloud window"),
                      env(key_indent=1, key="Ctrl+Shift+O", action_indent=0, action="Open the last save's folder", notes="Word cloud window"),
                      helpcard.hotkey_blank_entry,
                      *_WINDOW_LEADERS["importer"],
                      env(key_indent=1, key="Ctrl+O", action_indent=0, action="Choose the BibTeX files to read", notes="Importer window"),
                      env(key_indent=1, key="Ctrl+S", action_indent=0, action="Choose where to save the dataset", notes="Importer window"),
                      env(key_indent=1, key="Ctrl+Enter", action_indent=0, action="Start the import, or stop it", notes="Importer window"),
                      helpcard.hotkey_new_column,
                      *_WINDOW_LEADERS["histogram"],
                      env(key_indent=1, key="Ctrl+S", action_indent=0, action="Save the histogram as PNG, PDF or SVG", notes="Histogram window"),
                      env(key_indent=1, key="Ctrl+Shift+S", action_indent=0, action="Next size to save at", notes="Histogram window"),
                      env(key_indent=1, key="Ctrl+Shift+O", action_indent=0, action="Open the last save's folder", notes="Histogram window"),
                      env(key_indent=1, key="Ctrl+1–6", action_indent=0, action="Toggle the checkboxes, left to right", notes="Histogram window"),)

hotkey_info = (env(key_indent=0, key="Ctrl+O", action_indent=0, action="Open a dataset", notes=""),
               # Alone: loading a dataset is the one thing here that is not about a dataset already loaded.
               helpcard.hotkey_blank_entry,
               env(key_indent=0, key="Ctrl+F", action_indent=0, action="Focus the search field", notes=""),
               env(key_indent=1, key="Tab", action_indent=0, action="Search field or info panel", notes="Keeps what is typed"),
               env(key_indent=1, key="Enter", action_indent=0, action="Select the matches, and unfocus", notes="While typing in the search field"),
               env(key_indent=2, key="Shift+Enter", action_indent=1, action="Same, but add to the selection", notes="While typing in the search field"),
               env(key_indent=2, key="Ctrl+Enter", action_indent=1, action="Same, but subtract from it", notes="While typing in the search field"),
               env(key_indent=2, key="Ctrl+Shift+Enter", action_indent=1, action="Same, but intersect with it", notes="While typing in the search field"),
               env(key_indent=1, key="Esc", action_indent=0, action="Cancel the edit, and unfocus", notes="While typing in the search field"),
               env(key_indent=0, key="Ctrl+Shift+F", action_indent=0, action="Clear the search", notes=""),
               env(key_indent=0, key="F3", action_indent=0, action="Scroll to the next search match", notes="When matches shown in info panel"),
               env(key_indent=1, key="Shift+F3", action_indent=1, action="Same, but the previous one", notes="When matches shown in info panel"),
               helpcard.hotkey_blank_entry,
               env(key_indent=0, key="Ctrl+U", action_indent=0, action="Scroll to the cluster's or year's start", notes='"up"'),
               env(key_indent=1, key="Ctrl+N", action_indent=0, action="Scroll to the next cluster or year", notes=""),
               env(key_indent=1, key="Ctrl+P", action_indent=0, action="Scroll to the previous cluster or year", notes=""),
               env(key_indent=0, key="Home", action_indent=0, action="Scroll to the top", notes="Not while typing"),
               env(key_indent=1, key="End", action_indent=0, action="Scroll to the bottom", notes="Not while typing"),
               env(key_indent=1, key="Page Up", action_indent=0, action="Scroll up", notes="Also while typing"),
               env(key_indent=1, key="Page Down", action_indent=0, action="Scroll down", notes="Also while typing"),
               env(key_indent=1, key="Up arrow", action_indent=0, action="Scroll up slightly", notes="Also while typing"),
               env(key_indent=1, key="Down arrow", action_indent=0, action="Scroll down slightly", notes="Also while typing"),
               # The auxiliary windows, by the key that opens each. The keys that change what a window shows are
               # on the Windows page, under it, with the window's prose: a window's keys are its own, wherever
               # they are pressed from.
               helpcard.hotkey_blank_entry,
               _WINDOW_LEADERS["word_cloud"][0],
               _WINDOW_LEADERS["histogram"][0],
               _WINDOW_LEADERS["importer"][0],
               # The window's layout, and the meta keys: about the app rather than about anything in it. One group, as
               # the card has no row to spare for a second; at the foot of the first column, where there is room for it.
               helpcard.hotkey_blank_entry,
               env(key_indent=0, key="Ctrl+Shift+P", action_indent=0, action="Move the info panel to the other side", notes='"panel"'),
               env(key_indent=0, key="F11", action_indent=0, action="Toggle fullscreen mode", notes=""),
               env(key_indent=0, key="F1", action_indent=0, action="Open this help card", notes=""),

               helpcard.hotkey_new_column,
               env(key_indent=0, key="F6", action_indent=0, action="Search/unsearch the current item", notes="Searching highlights it in the plotter"),
               env(key_indent=1, key="Shift+F6", action_indent=0, action="Set the selection to this item only", notes=""),
               env(key_indent=1, key="Ctrl+F6", action_indent=0, action="Remove this item from the selection", notes=""),
               env(key_indent=0, key="F7", action_indent=0, action="Select the current cluster or year", notes=""),
               env(key_indent=1, key="Shift+F7", action_indent=1, action="Same, but add to the selection", notes=""),
               env(key_indent=1, key="Ctrl+F7", action_indent=1, action="Same, but subtract from it", notes=""),
               env(key_indent=1, key="Ctrl+Shift+F7", action_indent=1, action="Same, but intersect with it", notes=""),
               env(key_indent=0, key="F9", action_indent=0, action="Select everything visible in the plotter", notes=""),
               env(key_indent=1, key="Shift+F9", action_indent=1, action="Same, but add to the selection", notes=""),
               env(key_indent=1, key="Ctrl+F9", action_indent=1, action="Same, but subtract from it", notes=""),
               env(key_indent=1, key="Ctrl+Shift+F9", action_indent=1, action="Same, but intersect with it", notes=""),
               helpcard.hotkey_blank_entry,
               env(key_indent=0, key="F8", action_indent=0, action="Copy the report to the clipboard", notes="As plain text, .txt"),
               env(key_indent=1, key="Shift+F8", action_indent=1, action="Same, but as Markdown", notes=".md"),
               env(key_indent=0, key="Ctrl+Shift+C", action_indent=0, action="Copy the current item to the clipboard", notes="As plain text, for a web search"),
               env(key_indent=0, key="Ctrl+T", action_indent=0, action="Export a table of the clusters or years", notes="A document or a spreadsheet"),
               env(key_indent=1, key="Ctrl+Shift+O", action_indent=0, action="Open the last export's folder", notes="In the file manager"),
               # The plotter itself: what it shows, and stepping back through what was selected in it.
               helpcard.hotkey_blank_entry,
               env(key_indent=0, key="Ctrl+Home", action_indent=0, action="Reset the plotter's zoom", notes=""),
               env(key_indent=1, key="Numpad + / Numpad -", action_indent=0, action="Zoom the plotter in or out", notes="About the centre"),
               env(key_indent=0, key="Ctrl+R", action_indent=0, action="Next selection mode in the plotter", notes="Rectangle, lasso, paint"),
               env(key_indent=0, key="F2 / Shift+F2", action_indent=0, action="Colour the map the next way", notes="The info panel groups the same way"),
               env(key_indent=1, key="Ctrl+B", action_indent=0, action="Focus the colour selector", notes='"by"; then Up, Down, Home, End'),
               env(key_indent=0, key="F4 / Shift+F4", action_indent=0, action="Show Misc the next or previous way", notes="Shown, grayed, hidden"),
               env(key_indent=1, key="Ctrl+M", action_indent=0, action="Focus the Misc selector", notes="Then Up, Down, Home, End"),
               env(key_indent=0, key="F5", action_indent=0, action="Show the other years the next way", notes="Grayed, hidden"),
               env(key_indent=1, key="Ctrl+E", action_indent=0, action="Focus the year mode selector", notes='"era"; then Up, Down, Home, End'),
               env(key_indent=2, key="Left / Right", action_indent=0, action="Move the years back or forward", notes="While the year mode selector has focus"),
               env(key_indent=2, key="Shift+Left / Right", action_indent=1, action="Same, but the first year only", notes=""),
               env(key_indent=2, key="Ctrl+Left / Right", action_indent=1, action="Same, but the last year only", notes=""),
               env(key_indent=0, key="Ctrl+Shift+Z / Y", action_indent=0, action="Undo or redo the last selection change", notes=""),
               )
#: What the search field does with a key while it holds the caret, named on the card so the reader does not
#: have to discover them. All but the first two come from DPG's own text field rather than from anything
#: Raven binds, which is why they are absent from `hotkey_info` — that is the keys *we* bind.
#:
#: `Enter` and `Esc` are on the keyboard page too, and their wording here is that page's, verbatim: a key
#: described twice on one card must read the same both times, or the two spellings read as two features.
#: `Home` and `End` are the opposite case and are spelled out for it — the keyboard page has them scrolling
#: the info panel, which is what they do when the field does *not* hold the caret.
_SEARCH_FIELD_EDIT_KEYS = (("Enter", "select the matches, and unfocus"),
                           ("Esc", "cancel the edit, and unfocus"),
                           ("Home", "to the beginning of the text"),
                           ("End", "to the end of the text"),
                           ("Ctrl+Left", "one word left"),
                           ("Ctrl+Right", "one word right"),
                           ("Shift", "held with a movement key, selects as you move"),
                           ("Ctrl+A", "select all the text"),
                           ("Ctrl+C", "copy the selected text"),
                           ("Ctrl+X", "cut the selected text"),
                           ("Ctrl+V", "paste from the clipboard"),
                           ("Ctrl+Z", "undo the last edit"),
                           ("Ctrl+Y", "redo what you undid"))

def render_help_extras(self: helpcard.HelpWindow,
                       gui_parent: Union[str, int]) -> None:
    """Render app-specific extra information into the help card.

    Called by `HelpWindow` when the help card is first rendered.
    """
    c_search = f'<font color="{gui_config.plotter_search_results_highlight_color}">'
    c_selection = f'<font color="{gui_config.plotter_selection_highlight_color}">'

    # Two newspaper columns: a card this wide gives a single column lines too long to track back to the
    # start of, and a section split into a pair either side would be read out of order, the eye running a
    # column to its end before it crosses. So a section belongs wholly to one column, and the split is by
    # eye — nothing can measure a column before it is drawn.
    #
    # The colour comes from `prose_columns`' `color=` rather than from a `c_txt` span opened at the head of
    # each paragraph: an open `<font>` tag on a paragraph's first line makes the whole string one CommonMark
    # paragraph, so the bullet lists below would arrive as literal text.
    self.prose_columns(
        gui_parent,
        [helpcard.section(
            "**Terminology**",
            textwrap.dedent(f"""
                - **Current item**: the topmost item **fully** visible in the info panel. A pulsating blue dot marks it.
                - **Current cluster**: the cluster the current item belongs to, or its year while the map is coloured by year. Clusters are detected automatically, from the text itself rather than from any label in the data.
                - **Selection set**: the selected items, {c_selection}**glowing**{self.c_end} in the plotter. As many are loaded into the info panel as reasonably fit.
                - **Search result set**: the items matching the current search, {c_search}**glowing**{self.c_end} in the plotter.
                - **Author group**: coloured by author, the papers whose most prolific author someone is. Selecting it (**F7**) leaves out their papers in a more prolific co-author's group; *'@"Y. Wang"'* finds them all.
            """).strip()),
         helpcard.section(
            "**The semantic map**",
            # Deliberately says what the pipeline *does* rather than which algorithms do it: no embedding
            # model, no clusterer, no dimension reduction named, and no count of the passes. A reader at
            # an exhibit is not choosing between algorithms, and this text then survives the engine
            # underneath it changing.
            "Each study's title and abstract is turned into a high-dimensional vector by an embedding model, so that texts about the same thing point in similar directions. Clusters are found among those vectors, and the whole set is flattened to the two dimensions you see — and that picture is the map.",
            f"So **the axes mean nothing on their own**, and neither does a long distance across the map. What the picture does say is what lies {self.c_hig}**near**{self.c_end} what: a point's neighbours are the studies most like it."),
         helpcard.section(
            "**Editing the search term**",
            "While the search field has the caret, the usual text editing keys are available.",
            # Bold and in the text colour, as a key named in prose is everywhere. The bold alone is what
            # makes the column scan as a list of keys rather than one long string; the highlight was doing
            # that job in a colour that means something else.
            "\n".join(f"- **{key}**: {what}" for key, what in _SEARCH_FIELD_EDIT_KEYS))],
        [helpcard.section(
            "**How search works**",
            f"A search looks in the papers' **titles, abstracts and authors**, and by **year** and **cluster**. Each space-separated search term is a **fragment**. For a data point to match, **all** fragments must match, and their ordering does **not** matter. A term in **double quotes** is a phrase, its words in order; hyphens and spaces count alike, a plural is left off, and *'\"long form (ABBR)\"'* finds either half. The {c_search}search result{self.c_end} and {c_selection}selection{self.c_end} sets are **independent**, and {c_search}search results{self.c_end} live-update as you type.",
            textwrap.dedent(f"""
                - A **lowercase** fragment matches **{self.c_hig}case-insensitively{self.c_end}**. E.g. *"hydrogen"* matches also *"Hydrogen"*.
                - A fragment with **at least one uppercase** letter matches **{self.c_hig}case-sensitively{self.c_end}**. E.g. *"TiO"* matches only titanium oxide, not *"bastion"*.
                - You can use regular numbers in place of subscript/superscript ones. E.g. *"h2so4"* matches also *"H₂SO₄"*, and *"x2"* matches also *"x²"*.
                - **@** or **author:**, **^** or **title:**, **abstract:** keeps a term to that field, and parentheses give it several terms in any order. E.g. *"@smith"*, *"^hydrogen"*, *'^"steam reforming"'*, *"^(Fe Mo Cu)"*.
                - An author group is one person, and initials match given names: *"@(X.-M. Li)"* finds Xiao-Ming Li, not a Li beside an X.-M. Ma.
                - Initials match from the first: *"@(Y. Wang)"* finds also Y.-T. Wang. In quotes they must be all of them: *'@"Y. Wang"'* leaves Y.-T. Wang out.
                - **#** and a cluster's number finds that cluster's papers; so does **cluster:** and a number. E.g. *"#7"*, *"#7-9"*, *"#7-"* (7 and up), *"#-7"* (up to and including 7), *"#misc"*.
                - **~** and a year finds that year's papers; so does **year:** and a year. E.g. *"~2022"*, *"~2019-2022"*, *"~2019-"* (2019 on), *"~-2015"* (up to and including 2015), *"~none"*.
                - Terms of every kind combine. E.g. *"#1 ~2023 @smith hydrogen"*.
            """).strip()),
         helpcard.section(
            "**Colouring the map**",
            "The **Colour by** selector colours the map, and groups the info panel and the tooltip the same way, by:",
            textwrap.dedent(f"""
                - **cluster**: the clusters found in the data; Misc is the darkest colour.
                - **size**, **purity**: the clusters ranked, the largest or the purest first and brightest.
                - **year**: earliest to latest.
                - **author (A–Z)**, **author (papers)**, **author (focus)**: the {self.c_hig}same{self.c_end} prolific authors each way, up to 100 with two or more papers each, ordered by name, by paper count, or by how close their papers are in meaning. A paper goes to its most prolific author; the rest are in Others.
            """).strip(),
            "The bar beside the selector is the scale, each column as tall as its records shown. Hovering a column names it, and clicking selects it.")])


def render_windows_help(self: helpcard.HelpWindow,
                        gui_parent: Union[str, int]) -> None:
    """Render the Windows page's prose into the help card: what each auxiliary window is for."""
    c_hig, c_end = self.c_hig, self.c_end
    self.prose_columns(
        gui_parent,
        [helpcard.section(
            "**The word cloud**",
            "Built from whatever is selected: from its noun phrases, each sized by how many of the studies use it; from its single words, each sized by how often it occurs; or from the themes of the clusters it falls in, each sized by how many of the selected studies are in those clusters. It redraws itself when the selection changes, and the colours and placement are picked at random, so the same selection gives a different-looking picture each time.",
            # A key mentioned in prose is bold and in the text colour, across the constellation. The
            # highlight is for emphasis, and for a label to find on screen.
            "**F10** opens and closes it, **Shift+F10** steps through phrases, words and themes, and **Ctrl+S** saves it as a PNG. The window is not modal, so you can keep working with the app while it is open — and Esc does not close it."),
         helpcard.section(
            "**The importer**",
            "Turns BibTeX files into a dataset, combining several at once into one. It is where a dataset comes from in the first place.",
            "**Ctrl+I** opens and closes it. Not modal either, and likewise not closed by Esc.",
            "The window shows a progress bar and the stage it has reached. The terminal you started Raven-visualizer from gets the detail — every step, with its timings and counts — which is the place to look when an import of a large database is taking its time.")],
        [helpcard.section(
            "**The histogram**",
            "The selected records per cluster or per year, in the colour bar's colours, drawn large enough to print. It redraws itself when the selection changes, and when what is shown does; colouring by year, it spans the years the year filter shows.",
            "**F12** opens and closes it, **Shift+F12** steps through its height scales, and **Ctrl+S** saves it as a PNG, a PDF or an SVG. Not modal, and not closed by Esc.",
            textwrap.dedent(f"""
                - {c_hig}Adaptive{c_end} gives the small bars room without flattening the large ones: a bar's height is where its count falls among the others, after the histogram adjustment of Ward Larson, Rushmeier and Piatko (1997).
                - {c_hig}Log{c_end}: the height is linear in the logarithm of the count.
                - {c_hig}Linear{c_end}: the height is proportional to the count.
            """).strip(),
            f"{c_hig}Tallest{c_end} writes the counts of the tallest bars on the axis, {c_hig}Between ticks{c_end} those that cannot be read off it, as many as fit, and {c_hig}Themes{c_end} writes each cluster's leading theme under its bar. A count that would crowd another moves aside, with a line back to its tick.",
            f"{c_hig}Trend{c_end} fits a trend through the bars and writes its statistics: a straight line on the linear scale, and on the log scale an exponential by year or a power law by rank. {c_hig}Each coauthor{c_end}, when colouring by author, counts a paper for every prolific author on it, so the bars add up to more than the selection. {c_hig}Dataset analysis{c_end} plots, below the bars, each cluster's purity against its size, or each author's focus against their papers.")])


# Pages split by scope rather than to find room — though it does find some, and the keys needed it.
# Page one is the app's keyboard and nothing else, so it is a reference a reader can screenshot and keep
# open beside the app, which is what the card's header has been inviting all along and what prose sharing
# the page took away. The Windows page is the auxiliary windows, each with the keys that work inside it, and
# the last page is what the app *does*, read once. If a prose page outgrows one screen, the
# answer is another page rather than shorter prose: the card has no scrollbar by design.
help_window = helpcard.HelpWindow(width=gui_config.help_window_w,
                                  height=gui_config.help_window_h,
                                  reference_window=main_window,
                                  themes_and_fonts=app_state.themes_and_fonts,
                                  pages=[helpcard.page("Keyboard", hotkey_info=hotkey_info),
                                         helpcard.page("Windows", hotkey_info=window_hotkey_info,
                                                       on_render_extras=render_windows_help),
                                         helpcard.page("Concepts", on_render_extras=render_help_extras)],
                                  on_show=app_state.enter_modal_mode,
                                  on_hide=app_state.exit_modal_mode)
dpg.set_item_callback("help_button", help_window.show)  # tag

# --------------------------------------------------------------------------------
# GUI resizing handler

def resize_gui():
    """Wait for the viewport size to actually change, then resize dynamically sized GUI elements.

    This is handy for toggling fullscreen, because the size changes at the next frame at the earliest.
    For the viewport resize callback, that one fires (*almost* always?) after the size has already changed.
    """
    logger.debug("resize_gui: Entered. Waiting for viewport size change.")
    if guiutils.wait_for_resize(main_window):
        _resize_gui()
    logger.debug("resize_gui: Done.")

def update_plot_width():
    """Size the plot column RIGHT NOW to the width the other two columns leave, whichever side it is on."""
    # Explicit on both sides: a column can fill the rest of the window by itself only when it is the last one.
    window_w, _ = guiutils.get_widget_size("main_window")  # tag
    info_w, _ = guiutils.get_widget_size("info_and_help")  # tag
    toolbar_w, _ = guiutils.get_widget_size("toolbar_group")  # tag
    plot_w = (window_w - 2 * guiutils.DPG_WINDOW_PADDING
              - info_w - toolbar_w - 2 * guiutils.DPG_ITEM_SPACING_X)  # two gaps between three columns
    if plot_w > 0 and dpg.get_item_width("search_and_plotter_panel") != plot_w:  # tag
        dpg.set_item_width("search_and_plotter_panel", plot_w)  # tag

def _resize_gui():
    """Resize dynamically sized GUI elements, RIGHT NOW."""
    logger.debug("_resize_gui: Entered.")
    logger.debug("_resize_gui: Updating info panel height.")
    info_panel.update_height()
    logger.debug("_resize_gui: Updating plot width.")
    update_plot_width()
    logger.debug("_resize_gui: Updating info panel current item on-screen coordinates.")
    info_panel.update_current_item_info()
    logger.debug("_resize_gui: Recentering help window.")
    help_window.reposition()
    logger.debug("_resize_gui: Updating annotation tooltip.")
    app_state.update_mouse_hover(force=True, wait=False)
    logger.debug("_resize_gui: Rebuilding dimmer overlay.")
    info_panel.rebuild_dimmer_overlay()
    logger.debug("_resize_gui: Done.")

def toggle_panel_side():
    """Move the info panel to the other side of the window, and the plot to the side it left."""
    global panel_side
    panel_side = "right" if panel_side == "left" else "left"
    logger.info(f"toggle_panel_side: info panel now on the {panel_side}.")
    arrange_columns(panel_side)
    # What is placed by screen position (the dimmer over the info panel, the current item's marker) can be
    # placed again only once a frame has laid out the new order.
    if guiutils.split_frame(operation="toggle_panel_side: lay out the swapped columns", required=False):
        _resize_gui()


# Old versions of DPG have a bug where they don't always call the viewport resize callback, but it seems to work in 1.11 and later.
# https://github.com/hoffstadt/DearPyGui/issues/1896
dpg.set_viewport_resize_callback(_resize_gui)

# --------------------------------------------------------------------------------
# Mouse events

def mouse_inside_plot_widget():
    """Return whether the mouse cursor is inside the plot widget."""
    return guiutils.is_mouse_on_widget("plot")  # tag
app_state.mouse_inside_plot_widget = mouse_inside_plot_widget  # so submodules (e.g. `annotation`) can reach it

def mouse_inside_info_panel():
    """Return whether the mouse cursor is inside the info panel."""
    return guiutils.is_mouse_on_widget("item_information_panel")  # tag

def mouse_wheel_callback(sender, app_data):
    """Update the plotter data tooltip when the user zooms with the mouse wheel.

    Also, if scrolling the info panel, flash the end when reached.
    """
    # If we reach the end of the info panel, flash it.
    _on_any_input()
    if mouse_inside_info_panel():
        # direction = app_data  # -1 = down, +1 = up  # for documentation only
        info_panel.note_wheel_scroll()

    # Zooming in the plotter may change which data points are under the cursor within the tooltip-trigger pixel distance.
    if mouse_inside_plot_widget():
        app_state.update_mouse_hover(force=True, wait=True)

lmb_pressed_inside_plot = False  # for tracking whether a drag started inside the plot (to prevent losing selection while scrolling info panel using the scrollbar, with the mouse then entering the plot area while LMB is down)
def mouse_click_callback(sender, app_data):
    """Handle the case where the user selects items by clicking, without moving the mouse."""
    _on_any_input()
    # print(dpg.get_item_type(sender), sender, app_data)  # dpg.get_item_alias(sender), but just printing `sender` shows the alias if it has one, and otherwise the raw numeric ID.

    global lmb_pressed_inside_plot

    if not mouse_inside_plot_widget():  # should not happen; we're an item handler for the plot widget
        lmb_pressed_inside_plot = False
        return

    # `sender` is always the handler registry; `app_data` contains the tag/ID of the actual GUI widget that triggered the event.
    mouse_button, real_sender_ = app_data  # for documentation of `app_data` only

    # Left-click or left-drag to select; `mouse_release_callback` ends it, click or drag.
    if mouse_button == dpg.mvMouseButton_Left:
        lmb_pressed_inside_plot = True
        dragselect.begin()

    # Right-click to scroll to item at mouse cursor (if it is shown in the info panel)
    elif mouse_button == dpg.mvMouseButton_Right:
        data_idxs_at_mouse = plotter.get_data_idxs_at_mouse()  # item indices into `sorted_xxx`
        if not len(data_idxs_at_mouse):
            return

        # Find items under the mouse cursor that is included in the info panel.
        #   - Consider only items listed in the mouse-hover annotation tooltip. These are stored in `annotation.data_idxs`.
        #   - If a search is active, the item should also match the current search.
        with annotation.content_lock:
            annotation_data_idxs_set = set(annotation.data_idxs)  # performance - better to amortize this here, or O(n) lookup for each `in` test?
            search_string = unbox(search.search_string_box)
            with info_panel.content_lock:  # we need to access `info_panel.entry_title_widgets`
                if not search_string:  # no search active
                    jumpable_data_idxs = {data_idx for data_idx in data_idxs_at_mouse
                                          if (data_idx in annotation_data_idxs_set) and (data_idx in info_panel.entry_title_widgets)}
                else:
                    search_result_data_idxs_set = set(unbox(search.search_result_data_idxs_box))
                    jumpable_data_idxs = {data_idx for data_idx in data_idxs_at_mouse
                                          if (data_idx in annotation_data_idxs_set) and (data_idx in search_result_data_idxs_set) and (data_idx in info_panel.entry_title_widgets)}
                if not jumpable_data_idxs:
                    return

                # Then find the item that is listed first in the annotation tooltip, to keep the behavior easily predictable for the user.
                # We can use `annotation.data_idxs`, which has them in that order.
                jump_target_data_idx = next(filter(lambda data_idx: data_idx in jumpable_data_idxs,
                                                   annotation.data_idxs),
                                            None)
                if jump_target_data_idx is None:
                    return

                info_panel.scroll_to_item(info_panel.entry_title_widgets[jump_target_data_idx])

def keydown_callback(sender, app_data):
    """Enable selection brush indicator when the mouse is in the plot area and Shift/Ctrl is held down.

    This gives immediate visual feedback that the "select more" or "select less" mode is active.
    """
    _on_any_input()
    key, time_since_press_ = app_data  # for documentation only

    if not mouse_inside_plot_widget():
        return
    if key in (dpg.mvKey_LControl, dpg.mvKey_RControl, dpg.mvKey_LShift, dpg.mvKey_RShift):
        plotter.draw_select_radius_indicator()

def keyup_callback(sender, app_data):
    """Disable selection brush indicator when Shift/Ctrl is released (and the mouse button is not down)."""
    _on_any_input()
    key = app_data  # for documentation only

    if key in (dpg.mvKey_LControl, dpg.mvKey_RControl, dpg.mvKey_LShift, dpg.mvKey_RShift):
        if not dpg.is_mouse_button_down(dpg.mvMouseButton_Left):
            plotter.clear_select_radius_indicator()

def mouse_move_callback():
    """Update the relevant GUI elements when the mouse moves.

    Currently these are:
        - Plotter data tooltip.
        - Select radius indicator for mouse-draw select.
    """
    _on_any_input()
    plotter.clear_select_radius_indicator()
    if not colorscale.update_hover():  # one tooltip window serves both
        histogram.update_hover()
    if histogram.is_dragging():
        histogram.update_drag()
        return

    # A drag-select begun inside the plot goes on following the mouse outside it, so a rectangle can reach the edge.
    if lmb_pressed_inside_plot and dragselect.is_dragging():
        dragselect.move()

    if not mouse_inside_plot_widget():
        annotation.clear_mouse_hover()
        return
    # We are inside the plot widget.

    # plotter data tooltip
    app_state.update_mouse_hover(force=False, wait=True)

def mouse_release_callback(sender, app_data):
    """Finalize a mouse-click select or mouse-draw select."""
    _on_any_input()
    global lmb_pressed_inside_plot
    drag_was_in_plot = lmb_pressed_inside_plot
    lmb_pressed_inside_plot = False  # finalize the drag
    if app_data == dpg.mvMouseButton_Left:
        dragselect.end()  # commits the selection to the undo history, wherever the mouse is now
    word_cloud.on_mouse_released()  # a resize of its window, ending here, makes the window square around the cloud
    histogram.on_mouse_released()  # ...and keeps the histogram's window inside the viewport

    # A drag across the histogram's bars selects what they count: their clusters, years or authors' groups, or with
    # each coauthor counted, every record of those authors.
    if histogram.is_dragging():
        maybe_dragged = histogram.end_drag()
        if app_data == dpg.mvMouseButton_Left and maybe_dragged is not None:
            maybe_records = histogram.bar_records(*maybe_dragged)
            if maybe_records is not None:
                select_records(maybe_records)
            else:
                select_groups(*maybe_dragged)
            return

    # A click on a point of the histogram's lower plot selects its records: a cluster's, or every record an author is
    # on, which is more than their author group holds.
    maybe_records = histogram.records_at_mouse()
    if app_data == dpg.mvMouseButton_Left and maybe_records is not None and not drag_was_in_plot:
        select_records(maybe_records)
        return

    # A click on the colour bar, or on a bar of the histogram, selects the cluster or the year under it, unless it ends
    # a drag begun in the plot; a histogram bar counting each coauthor selects the records it counts.
    maybe_hovered = colorscale.hovered()
    maybe_bar = histogram.bar_at_mouse() if maybe_hovered is None else None
    if app_data == dpg.mvMouseButton_Left and not drag_was_in_plot:
        maybe_records = histogram.bar_records(*maybe_bar) if maybe_bar is not None else None
        if maybe_records is not None:
            select_records(maybe_records)
            return
        if (maybe_hovered or maybe_bar) is not None:
            select_group(*(maybe_hovered or maybe_bar))
            return

    if not mouse_inside_plot_widget():
        return

    mouse_button = app_data  # for documentation of `app_data` only

    if mouse_button == dpg.mvMouseButton_Left:
        plotter.clear_select_radius_indicator()  # the Shift/Ctrl preview, if the key is still held

# The app's non-modal subwindows that bind keys of their own, as `(window tag, handler)`. Each handler
# takes the key and reports whether it acted on it; the bindings live in the window's own module, beside
# what they do.
_SUBWINDOWS_WITH_HOTKEYS = (("word_cloud_window", word_cloud.handle_key),  # tag
                            ("histogram_window", histogram.handle_key),  # tag
                            ("importer_window", importer_gui.handle_key))  # tag


def _handled_by_a_subwindow(key, ctrl_pressed: bool, shift_pressed: bool) -> bool:
    """Offer `key` to each open non-modal subwindow, focused one first. Returns whether one took it."""
    # **Every open one gets a chance, rather than only the first that happens to be open.** These windows
    # are non-modal and can be on screen together, and this used to be a chain of `elif`s testing
    # visibility -- so whenever the word cloud was open, the importer's Ctrl+O, Ctrl+S and Ctrl+Enter were
    # dead, and pressing them silently did the main window's thing instead.
    #
    # **Focused first**, so that a key both of them bind reaches the window the reader is looking at.
    # `Ctrl+S` is that key, and legitimately so: it means "save what is in front of me" in each, which is
    # the one kind of collision worth allowing. Measured 2026-09-08: `is_item_focused` answers for a
    # top-level window, and clicking one is what sets it.
    #
    # Visible-but-unfocused ones are still asked, after: a window that has just been opened may not have
    # taken focus yet, and its keys should work from the moment it is on screen.
    open_subwindows = [(tag, handler) for tag, handler in _SUBWINDOWS_WITH_HOTKEYS
                       if dpg.is_item_visible(tag)]
    open_subwindows.sort(key=lambda entry: not dpg.is_item_focused(entry[0]))  # a stable sort, so ties keep declaration order
    for _tag, handler in open_subwindows:  # noqa: SIM110 -- `any` would work only by short-circuiting, and that a handler runs *because no earlier one took the key* is the whole rule; a loop says it
        if handler(key, ctrl_pressed, shift_pressed):
            return True
    return False


def hotkeys_callback(sender, app_data):
    """Handle hotkeys."""
    _on_any_input()
    key = app_data  # for documentation only
    ctrl_pressed = dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl)
    shift_pressed = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)

    # No shared keymap — bindings live here, and the surfaces that make them
    # discoverable mirror them by hand (KISS; hotkeys change rarely). If you add,
    # remove, or rebind a key, update those surfaces too:
    #   - the help card (search "HelpWindow")
    #   - any tooltip naming the key (search its bracketed hint, e.g. "[Ctrl+O]")

    # Hotkeys that are always available, regardless of any dialogs (even if modal)
    if key == dpg.mvKey_F11:  # de facto standard hotkey for toggle fullscreen
        toggle_fullscreen()

    # Hotkeys while the Help card is shown - helpcard handles its own hotkeys
    elif help_window.is_visible():
        return

    # Hotkeys while a file dialog is shown - fdialog handles its own hotkeys. One list of the dialogs, shared with
    # `is_any_modal_window_visible`, so that a new dialog cannot be added to one and missed by the other.
    elif is_any_file_dialog_visible():
        return

    # Hotkeys belonging to a non-modal subwindow that is open
    elif _handled_by_a_subwindow(key, ctrl_pressed, shift_pressed):
        return

    # Hotkeys for main window, while no modal window is shown
    #
    # The two branches below deliberately ask *different* questions of the same field, because Enter and the
    # navigation keys arrive in different states.
    #
    # **Enter must ask `is_item_focused`.** A *single-line* `InputText` deactivates itself on Enter — the key
    # commits the edit — so by the time this handler runs, `is_item_active` is already `False` and a gate on
    # it can never fire. (Measured: focused stays `True`, active goes `False`. A *multiline* field differs,
    # since there Enter inserts a newline and the field stays active — which is why Librarian's composer,
    # which is multiline, gates its own Enter on `is_item_active`. The predicate follows the field's kind.)
    #
    # **The bare-key branch further down must ask `is_item_active`.** ImGui gives nav focus to the first
    # navigable item of a newly focused window by itself, so this field can report focused with nobody having
    # typed in it, and a bare-key branch gated on `is_item_focused` goes dead from app start for no visible
    # reason.
    #
    # See `dpg-notes.md`, "Keyboard input".
    if dpg.is_item_focused("search_field") and key == dpg.mvKey_Return:  # tag  # regardless of modifier state, to allow Shift+Enter and Ctrl+Enter.
        select_search_results()
        # Take the caret out of the search field, so the navigation keys below reach the info panel — having
        # accepted a search, the reader is done typing and about to read.
        #
        # The button, rather than `item_information_panel` as this did before: `dpg.focus_item` cannot focus a
        # child window, and asked to, it puts focus on the enclosing window's first navigable item and
        # *activates* it — so aiming at the panel was liable to hand the caret straight back to a text field.
        # A focused button is inert here (DPG leaves ImGui's keyboard-nav activation off, so it ignores Space
        # and Enter), which is what makes it a safe place to park.
        guiutils.focus_item("clear_search_button")  # tag
    # Tab moves the keyboard between the search field and the info panel, keeping what is typed, and Shift+Tab
    # does the same: with two places to be, both directions are the other one. Leaving parks focus where Enter
    # does, for the reason given there.
    # While a display-filter selector has the focus, the four keys that browse a combo are its, ahead of the info
    # panel that uses the same keys, and Escape hands the keyboard back to where Enter and Tab park it.
    # While the year selector has the focus, Left and Right move the years: the whole range, or with Shift its first
    # year and with Ctrl its last. The combo has no use for them, and nothing else in the app binds them.
    elif guiutils.has_focus("year_mode_combo") and key in (dpg.mvKey_Left, dpg.mvKey_Right):  # tag
        step_year_range(-1 if key == dpg.mvKey_Left else 1,
                        ends="first" if shift_pressed else "last" if ctrl_pressed else "both")
    elif ((focused_combo := next((combo for combo in _FILTER_COMBOS if guiutils.has_focus(combo)), None)) is not None and
          not (ctrl_pressed or shift_pressed) and key in (*guiutils.COMBO_BROWSE_KEYS, dpg.mvKey_Escape)):
        if key == dpg.mvKey_Escape:
            guiutils.focus_item("clear_search_button")  # tag
        else:
            guiutils.browse_combo(focused_combo, key)  # runs the combo's callback, as a click would
    elif key == dpg.mvKey_Tab and not ctrl_pressed:
        if dpg.is_item_active("search_field"):  # tag
            guiutils.focus_item("clear_search_button")  # tag
        else:
            gui_animation.give_caret("search_field")  # tag
    # Escape needs no branch of its own: ImGui's `InputText` cancels the edit *and* deactivates itself, and
    # deactivated is exactly what the bare-key branch below tests for. The handler that used to be here
    # existed only to repair the keyboard focus afterwards, which was both unnecessary and — aimed at a child
    # window — the one call able to put the caret back where it had just left.
    #
    # **And it does not gain one for clearing the search**, which is the obvious place to put that and would
    # have been free — a second Escape arrives on an already-deactivated field, where a write sticks with no
    # focus dance at all. Librarian is the reason: its composer clears on the first Escape and leaves the
    # field on the second, so Escape there does the same two things in the opposite order. One key meaning
    # two sequences across the constellation is worse than a key that costs a few lines, so clearing is
    # Ctrl+Shift+F. (Librarian's order is not a preference either: its composer is multiline, where ImGui's
    # Escape does not commit, so `escape_clears_all` is what makes the key mean anything at all there.)
    elif key == dpg.mvKey_F1:  # de facto standard hotkey for help
        help_window.show()
    elif key == dpg.mvKey_F2:  # the colouring, beside the filters' F4 and F5
        cycle_grouping(-1 if shift_pressed else 1)
    elif key == dpg.mvKey_F3:  # some old MS-DOS software in the 1990s used F3 for next/prev search match, I think?
        if (dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)):
            if dpg.is_item_enabled("prev_search_match_button"):  # tag
                info_panel.scroll_to_prev_search_match()
        else:
            if dpg.is_item_enabled("next_search_match_button"):  # tag
                info_panel.scroll_to_next_search_match()
    elif key == dpg.mvKey_F4:  # Shift goes backwards, as Shift+F3 does for search matches.
        cycle_misc_mode(-1 if shift_pressed else 1)
    elif key == dpg.mvKey_F5:  # the year mode, as F4 is Misc's
        cycle_year_mode(-1 if shift_pressed else 1)
    elif key == dpg.mvKey_F6:  # Use an F-key, because this too has Shift/Ctrl modes.
        info_panel.search_or_select_current_entry()
    elif key == dpg.mvKey_F7:  # Use an F-key, because this too needs selection mode modifiers.
        info_panel.select_current_cluster()
    elif key == dpg.mvKey_F8 and dpg.is_item_enabled("copy_report_to_clipboard_button"):  # tag  # NOTE: Shift is a modifier here too
        info_panel.copy_report_to_clipboard()
    elif key == dpg.mvKey_F9:  # Use an F-key, because this too needs selection mode modifiers.
        select_visible_all()
    elif key == dpg.mvKey_F10:
        if ctrl_pressed:
            word_cloud.toggle_shared_themes()
        elif shift_pressed:
            word_cloud.cycle_mode()
        else:
            word_cloud.toggle_window()
    elif key == dpg.mvKey_F12:
        if shift_pressed:
            histogram.cycle_scale()
        else:
            histogram.toggle_window()
    # Ctrl+Shift+...
    elif ctrl_pressed and shift_pressed:
        if key == dpg.mvKey_F:
            clear_search()
        elif key == dpg.mvKey_Z and dpg.is_item_enabled("selection_undo_button"):  # tag
            selection.undo()
        elif key == dpg.mvKey_Y and dpg.is_item_enabled("selection_redo_button"):  # tag
            selection.redo()
        elif key == dpg.mvKey_C:
            info_panel.copy_current_entry_to_clipboard()
        elif key == dpg.mvKey_P:
            toggle_panel_side()
        elif key == dpg.mvKey_O and dpg.is_item_enabled("export_table_folder_button"):  # tag
            app_state.export_table_folder_button.open()
        # Some hidden debug features. Mnemonic: "Mr. T Lite" (Ctrl + Shift + M, R, T, L)
        elif key == dpg.mvKey_M:
            dpg.show_metrics()
        elif key == dpg.mvKey_R:
            dpg.show_item_registry()
        elif key == dpg.mvKey_T:
            dpg.show_font_manager()
        elif key == dpg.mvKey_L:
            dpg.show_style_editor()
    # Ctrl+...
    elif ctrl_pressed:
        if key == dpg.mvKey_F:
            gui_animation.give_caret("search_field")  # tag
        elif key == dpg.mvKey_O:
            show_open_file_dialog()
        elif key == dpg.mvKey_I:
            importer_gui.toggle_window()
        elif key == dpg.mvKey_M:
            gui_animation.give_focus("misc_mode_combo")  # tag
        elif key == dpg.mvKey_E and dpg.is_item_shown("year_filter_controls"):  # tag  # E for era; hidden where no record has a year
            gui_animation.give_focus("year_mode_combo")  # tag
        elif key == dpg.mvKey_B and dpg.is_item_shown("year_filter_controls"):  # tag  # B for by, as in colour by
            gui_animation.give_focus("color_by_combo")  # tag
        elif key == dpg.mvKey_Home:
            reset_zoom()
        elif key == dpg.mvKey_R:
            dragselect.cycle_mode()
        elif key == dpg.mvKey_T:
            show_export_table_dialog()
        elif key == dpg.mvKey_N:
            info_panel.scroll_to_next_cluster()
        elif key == dpg.mvKey_P:
            info_panel.scroll_to_prev_cluster()
        elif key == dpg.mvKey_U:
            info_panel.scroll_to_top_of_current_cluster()
    # Page Up / Page Down and the vertical arrows scroll the info panel even while the search field has the caret:
    # a one-line field has no use for them, and reading down the results of what is being typed is exactly when
    # they are wanted. Home and End stay with the field, which moves its caret with them.
    elif key == dpg.mvKey_Next or key == 518:  # page down — DPG 2.0+ delivers 518; mvKey_Next (267) is a stale 1.x value that no longer arrives. See dpg-notes.md "Keyboard input".
        info_panel.page_down()
    elif key == dpg.mvKey_Prior or key == 517:  # page up — DPG 2.0+ delivers 517; mvKey_Prior (266) is a stale 1.x value that no longer arrives. See dpg-notes.md "Keyboard input".
        info_panel.page_up()
    elif key == dpg.mvKey_Down:  # arrow down
        @call
        def _():
            current_y_scroll = dpg.get_y_scroll("item_information_panel")  # tag
            w_info, h_info = dpg.get_item_rect_size("item_information_panel")  # tag
            new_y_scroll = current_y_scroll + 0.1 * h_info
            info_panel.scroll_to_position(new_y_scroll)
    elif key == dpg.mvKey_Up:  # arrow up
        @call
        def _():
            current_y_scroll = dpg.get_y_scroll("item_information_panel")  # tag
            w_info, h_info = dpg.get_item_rect_size("item_information_panel")  # tag
            new_y_scroll = current_y_scroll - 0.1 * h_info
            info_panel.scroll_to_position(new_y_scroll)
    # Bare key
    #
    # NOTE: These are global across the whole app (when no modal window is open) - be very careful here!
    elif not dpg.is_item_active("search_field"):  # tag  # *active*, not *focused* — see the note above the Enter branch
        if key == dpg.mvKey_Home:
            info_panel.go_to_top()
        elif key == dpg.mvKey_End:
            info_panel.go_to_bottom()
        # Numpad only, as in Raven-xdot-viewer: on some layouts the main row's + and - both arrive as `mvKey_Minus`.
        elif key == dpg.mvKey_Add:
            zoom_in()
        elif key == dpg.mvKey_Subtract:
            zoom_out()

# Set up global mouse and keyboard handlers
with dpg.handler_registry(tag="global_handler_registry"):  # global (whole viewport)
    dpg.add_mouse_move_handler(tag="mouse_move_handler", callback=mouse_move_callback)
    dpg.add_mouse_release_handler(tag="mouse_release_handler", callback=mouse_release_callback)
    dpg.add_mouse_wheel_handler(tag="mouse_wheel_handler", callback=mouse_wheel_callback)
    # dpg.add_mouse_click_handler(tag="mouse_click_handler", callback=mouse_click_callback)
    dpg.add_key_press_handler(tag="hotkeys_handler", callback=hotkeys_callback)
    dpg.add_key_down_handler(tag="keydown_handler", callback=keydown_callback)
    dpg.add_key_release_handler(tag="keyup_handler", callback=keyup_callback)

# Inside the plot widget only (but also incorrectly, outside the actual plot area, which doesn't seem to have its on-screen coordinates stored anywhere accessible).
# But see also `dpg.get_item_rect_min`, `dpg.get_mouse_pos(local=False)` https://github.com/hoffstadt/DearPyGui/issues/2311
with dpg.item_handler_registry(tag="plot_handler_registry") as registry:
    # dpg.add_item_hover_handler(callback=mouse_move_callback)
    dpg.add_item_clicked_handler(tag="plot_mouse_click_handler", callback=mouse_click_callback)  # button=dpg.mvMouseButton_Left
dpg.bind_item_handler_registry("plot", registry)  # tag
with dpg.item_handler_registry(tag="histogram_handler_registry") as registry:
    dpg.add_item_clicked_handler(button=dpg.mvMouseButton_Left, callback=lambda sender, app_data: histogram.begin_drag())
dpg.bind_item_handler_registry("histogram_image", registry)  # tag
with dpg.item_handler_registry(tag="word_cloud_window_handler_registry") as registry:
    dpg.add_item_resize_handler(callback=lambda sender, app_data: word_cloud.on_window_resized())
dpg.bind_item_handler_registry("word_cloud_window", registry)  # tag
with dpg.item_handler_registry(tag="histogram_window_handler_registry") as registry:
    dpg.add_item_resize_handler(callback=lambda sender, app_data: histogram.on_window_resized())
dpg.bind_item_handler_registry("histogram_window", registry)  # tag

# --------------------------------------------------------------------------------
# App exit, in two phases, both called from the render loop's `finally`

def _gui_cancel_tasks() -> None:
    """App exit, first phase: signal background work to stop, WITHOUT waiting."""
    clear_background_tasks(wait=False)

def _gui_release() -> None:
    """App exit, second phase: wait for background work to finish, and release what touches DPG.

    Call after `_gui_cancel_tasks`, and before `dpg.destroy_context()`.
    """
    logger.info("_gui_release: entered")
    # Join each file dialog's tick thread before the context goes. A dialog that has been opened runs one,
    # and it calls DPG — after `destroy_context` that is a call into freed memory, so the failure is a
    # segfault rather than an exception. Before `reset_app_state`, which clears the animator the dialog
    # stops its cursor pulsation through.
    for filedialog in (filedialog_open, app_state.filedialog_save):
        if filedialog is not None:
            filedialog.destroy()
    importer_gui.destroy_filedialogs()
    reset_app_state(_update_gui=False)  # waits for the background tasks, and clears the animator
    logger.info("_gui_release: done")

# --------------------------------------------------------------------------------
# Start the app

logger.info("App bootup...")

# `raven.client.api` must be initialized before any mayberemote call. The BibTeX importer uses
# mayberemote for NLP during the import pipeline, so it needs this. No server connection is
# made here — that happens lazily on the first HTTP call.
raven_server_url = opts.server_url if opts.server_url is not None else client_config.raven_server_url
if opts.server_url is not None:
    logger.info(f"Using Raven server '{raven_server_url}' from --server-url, overriding the configured '{client_config.raven_server_url}'.")
api.initialize(raven_server_url=raven_server_url,
               maybe_network_retry=client_config.network_retry_interactive,
               raven_api_key_file=client_config.raven_api_key_file)

# Probe the server once at startup, so its presence or absence is explicit in the log rather than
# only surfacing later when the importer first reaches for it. For the Visualizer the server is
# optional — the importer falls back to loading NLP/embedding models locally — so both outcomes are
# informational, not errors.
if api.raven_server_available():
    logger.info(f"Raven-server is available at '{raven_server_url}'; server-side acceleration will be used where applicable.")
else:
    logger.info(f"Raven-server is not available at '{raven_server_url}'; running standalone, models will be loaded locally as needed.")

# Where the importer's LLM-backed stages should look, when the settings ask for any. Not probed here:
# the check belongs at the start of an import, which is the one time it matters, and most sessions never
# run one. `raven-importer` takes the same flag with the same spelling.
importer_gui.set_llm_backend_url(opts.backend_url)
if opts.backend_url is not None:
    # Which configured value it replaces is named by `importer._setup_llm_backend` when a run actually
    # connects — that has the librarian config in hand, where importing it here would cost every startup.
    logger.info(f"Using LLM backend '{opts.backend_url}' from --backend-url, overriding the configured one.")

app_state.bg = concurrent.futures.ThreadPoolExecutor()  # for info panel and tooltip annotation updates
# Subsystem task managers (annotation, info panel, word cloud) are created lazily inside their own modules on first use.
importer.init(executor=app_state.bg)  # BibTeX importer

# import sys
# print(dir(sys.modules["__main__"]))  # DEBUG: Check this occasionally to make sure we don't accidentally store any temporary variables in the module-level namespace.

dpg.set_primary_window(main_window, True)  # Make this DPG "window" occupy the whole OS window (DPG "viewport").
dpg.set_viewport_vsync(True)
dpg.show_viewport()

# The glow that pulsates the search-result and selection highlights. It monitors the app state and updates
# at every frame, for the whole life of the app, so it goes in once here rather than per dataset.
gui_animation.animator.add(PlotterPulsatingGlow(cycle_duration=gui_config.glow_cycle_duration))

if opts.qr:
    qroverlay.install()

# Accept datasets and BibTeX files dragged in from the file manager. Installed right after `show_viewport`
# because that call is what makes DPG's window reachable through GLFW on this thread.
#
# The two kinds land in different places by their nature: a dataset is something to *open*, and only one can
# be open, so several at once is an error rather than a choice. BibTeX is input to the importer, which takes
# any number, so a dropped set opens the importer window with them already filled in.
filedrop.install(filedrop.make_router([filedrop.DropRule(matches=filedrop.by_extension(".pickle"),
                                                         handler=lambda paths: open_file(paths[0]),
                                                         label="a dataset (.pickle)",
                                                         multiple=False),
                                       filedrop.DropRule(matches=filedrop.by_extension(".bib"),
                                                         handler=importer_gui.import_bibtex_files,
                                                         label="BibTeX files to import (.bib)")],
                                      reference_window=main_window,
                                      what="Raven-visualizer",
                                      blocked=is_any_modal_window_visible))

# The blue frame that says the search field has the keyboard. A *caret* follower, not a focus one: ImGui gives
# nav focus to the first navigable item of a window by itself, so the field reports focused from the first
# frame, and a focus-driven mark would be lit before anyone had touched it.
keyboardmark.install_caret_follower(["search_field"])  # tag
keyboardmark.install_focus_follower(list(_FILTER_COMBOS), release_to="clear_search_button")  # where Esc parks too

# Load the file optionally provided on the command line. In a frame callback, once the render loop is running,
# because a file that cannot be opened is reported in a modal dialog, which waits for a frame; before the loop
# runs, that wait never ends. Frame 10 is the dimmer's, and a frame number holds one callback.
#
# The path is resolved now, against the directory the app was started in, which is what a relative path on the
# command line means.
reset_app_state()  # effectively, open a blank dataset
if opts.filename:
    _cli_filename = common_utils.absolutize_filename(opts.filename)
    _default_path = os.path.dirname(_cli_filename)
    dpg.set_frame_callback(11, lambda: open_file(_cli_filename))
else:
    _default_path = os.getcwd()
initialize_filedialogs(_default_path)

# HACK: Create the dimmer as soon as possible (some time after the first frame so that other GUI elements initialize their sizes).
# The window for the "scroll ends here" animation is also created at frame 10, but via another mechanism (trying to create it each frame, but the implementation blocks it until frame 10).
dpg.set_frame_callback(10, info_panel.create_dimmer_overlay)

# A left panel goes into place once the first frames have dated the plot column as the older, and the
# window becomes visible (see where the columns are first arranged).
if panel_side == "left":
    def _place_left_panel() -> None:
        arrange_columns("left")
        dpg.bind_item_theme("main_window", 0)  # tag
    dpg.set_frame_callback(3, _place_left_panel)

# A `SIGTERM` (a plain `kill`, a logout) leaves the render loop the way the close button does, so the
# teardown runs.
quitsignal.install(dpg.stop_dearpygui)

# Last, so a session opens onto a fully built app; this module's globals are what it gets.
replserver.maybe_start(opts.repl, globals(), f"Raven-visualizer {__version__}")

gui_animation.animator.add(gui_animation.GlyphAtlasRefresh())  # repairs glyphs the font atlas sometimes leaves blank at startup

logger.info("App render loop starting.")

exitcode = 0
try:
    # We control the render loop manually to have a convenient place to update our GUI animations just before rendering each frame.
    while dpg.is_dearpygui_running():
        t0 = time.perf_counter()
        update_animations()
        dpg.render_dearpygui_frame()

        # Idle throttle: sleep out the rest of the frame's budget when nothing is happening. The plotter's
        # glow keeps pulsing, at the idle rate.
        if not _is_busy():
            guiutils.sleep_until_next_frame(t0, global_config.GUI_IDLE_FRAMERATE)
    guiutils.log_render_loop_stopped(logger)
    # dpg.start_dearpygui()  # automatic render loop
except Exception:
    exitcode = 1
    logger.exception("Unhandled exception in render loop")
except KeyboardInterrupt:
    pass
finally:
    logger.info("App render loop exited.")

    try:
        savedstate.save(visualizer_config.state_file, {"panel_side": panel_side,
                                                       "word_cloud_mode": word_cloud.get_mode(),
                                                       "word_cloud_shared_themes": word_cloud.themes_keep_corpus_wide,
                                                       "word_cloud_export_size": word_cloud.get_export_size(),
                                                       "histogram_scale": histogram.get_scale(),
                                                       "histogram_save_size": histogram.get_save_size(),
                                                       "figure_background": colorscale.get_figure_background(),
                                                       **{f"histogram_{key}": value
                                                          for key, value in histogram.get_labels().items()}})
    except Exception as exc:
        logger.warning(f"Could not save the app state to '{visualizer_config.state_file}': {type(exc)}: {exc}")

    guiutils.shutdown(cancel_tasks=_gui_cancel_tasks, release=_gui_release)

    try:
        dpg.destroy_context()
    except BaseException:
        logger.exception("dpg.destroy_context() failed")
    common_utils.bail(exitcode)

def main():  # TODO: we don't really need this; it's just for console_scripts.
    pass
