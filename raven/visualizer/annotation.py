"""Mouse-hover annotation tooltip for the plotter.

Owns the plotter tooltip: the window, the background task that rebuilds its
content on mouse movement, the double-buffered content swap, and the mouse-hover
scatter-series highlight on the plot.

The tooltip lists the items currently under the mouse cursor, grouped by
cluster, with per-item icons showing selection/search status, plus a small help
legend at the bottom explaining the icon glyphs. Content is rebuilt in a
background thread and swapped in atomically to avoid flicker.

Public API: `build_window` (called once at GUI setup), `update` (task submitter,
registered on `app_state` as `update_mouse_hover`), `clear_mouse_hover` (hide
tooltip + clear plot highlight), `clear_tasks` (cancel pending render tasks).
Public state: `content_lock` (guards `data_idxs`), `data_idxs` (list of data
indices currently shown in the tooltip — read by the right-click handler in
`app.py` to decide whether the click can scroll the info panel).

Cross-module state this module reads via `app_state`:
`{dataset, selection_data_idxs_box, themes_and_fonts, bg}` from the
shared-namespace fields; `{is_any_modal_window_visible, mouse_inside_plot_widget,
search_string_box, search_result_data_idxs_box}` registered by `app.py` during
startup. Data gathering goes through `entry_renderer.get_entries_for_selection`.
The info panel's content lock and entry-title widget map are accessed directly
via `from . import info_panel`.
"""

__all__ = ["content_lock",
           "data_idxs",

           "ITEM_IN_INFO_PANEL", "ITEM_SELECTED", "ITEM_NOT_SELECTED",
           "ITEM_SEARCH_MATCH", "ITEM_SEARCH_NOMATCH", "ITEM_SEARCH_OFF",
           "decorate_item",
           "is_jumpable",

           "build_window",
           "update",
           "clear_mouse_hover",
           "clear_tasks"]

import gc
import logging
import threading
logger = logging.getLogger(__name__)

import dearpygui.dearpygui as dpg

from unpythonic import dlet, sym, unbox
from unpythonic.env import env as envcls

from ..common import bgtask
from ..common.gui import highlighttext
from ..common.gui import utils as guiutils

from ..vendor.IconsFontAwesome6 import IconsFontAwesome6 as fa

from . import colorscale
from . import config as visualizer_config
from . import displaystate
from . import dragselect
from . import entry_renderer
from . import info_panel
from . import plotter
from . import search
from .app_state import app_state

gui_config = visualizer_config.gui_config

# --------------------------------------------------------------------------------
# Public state (read by `app.py`'s right-click handler)

content_lock = threading.RLock()  # Content double buffering (swap). Reentrant so nested acquisitions in the same thread stay simple.
data_idxs = []  # Item indices (into `sorted_xxx`) currently listed in the tooltip while it is open.


# --------------------------------------------------------------------------------
# Module-local state

_build_number = 0  # Sequence number of the last completed tooltip build.

_current_group = None  # DPG widget ID of the group currently holding the tooltip content (set by `build_window`, reassigned on each successful swap in `_render_worker`).

_task_manager = None  # bgtask.TaskManager, lazily created on first `update` call (needs `app_state.bg`).


# --------------------------------------------------------------------------------
# How one item is decorated in the tooltip
#
# Interned, so these compare identical to a `sym` of the same name made anywhere else.

ITEM_IN_INFO_PANEL = sym("ininfo")
ITEM_SELECTED = sym("selected")
ITEM_NOT_SELECTED = sym("notselected")
ITEM_SEARCH_MATCH = sym("match")
ITEM_SEARCH_NOMATCH = sym("nomatch")
ITEM_SEARCH_OFF = sym("searchoff")

_ICON_COLOR_ACTIVE = (120, 180, 255)  # blue: this item is in the selection
_ICON_COLOR_INACTIVE = (80, 80, 80)  # very dark gray: it is not
_ICON_COLOR_SEARCH_MATCH = (180, 255, 180)  # "search green"
_TITLE_COLOR_NORMAL = (255, 255, 255, 255)
_TITLE_COLOR_DIMMED = (140, 140, 140, 255)  # a search is running and this item is not one of its results


def decorate_item(*, in_info_panel, in_selection, search_active, is_search_match):
    """Decide how one item in the tooltip is decorated, from what is true about it.

    `in_info_panel`: whether the item is currently listed in the info panel.
    `in_selection`: whether it is in the current selection.
    `search_active`: whether a search is running at all.
    `is_search_match`: whether it is one of that search's results. Ignored when no search is running.

    Returns an `env` with:
        `title_color`: RGBA for the item's title.
        `selection_mark_glyph`, `selection_mark_color`: the clipboard icon and its colour.
        `selection_mark_is_solid`: whether the glyph wants the solid icon font rather than the regular
                                   one. A filled clipboard and the solid font go together — the glyph is
                                   only half the difference between "in the panel" and "not".
        `selection_status`, `search_status`: which of the `ITEM_*` symbols apply. The legend at the
                                   bottom of the tooltip explains whichever ones turned up.
        `search_mark_color`: colour for the magnifying glass, or `None` when no search is running, in
                             which case no search mark is drawn at all.

    Pure: this decides, and the caller draws.
    """
    title_color = _TITLE_COLOR_NORMAL if (not search_active or is_search_match) else _TITLE_COLOR_DIMMED

    if in_info_panel:
        # An item in the info panel is normally also in the selection. It can fail to be, briefly, while
        # the panel is updating: the old content stays on screen until the new content is ready, so it
        # can still list items the new selection has dropped. The icon says "in the panel" either way,
        # and the colour is what reports the disagreement.
        selection_status = ITEM_IN_INFO_PANEL
        selection_mark_glyph = fa.ICON_CLIPBOARD_CHECK
        selection_mark_is_solid = True
    else:
        selection_status = ITEM_SELECTED if in_selection else ITEM_NOT_SELECTED
        selection_mark_glyph = fa.ICON_CLIPBOARD
        selection_mark_is_solid = False
    selection_mark_color = _ICON_COLOR_ACTIVE if in_selection else _ICON_COLOR_INACTIVE

    if not search_active:
        search_status = ITEM_SEARCH_OFF
        search_mark_color = None
    elif is_search_match:
        search_status = ITEM_SEARCH_MATCH
        search_mark_color = _ICON_COLOR_SEARCH_MATCH
    else:
        search_status = ITEM_SEARCH_NOMATCH
        search_mark_color = _ICON_COLOR_INACTIVE

    return envcls(title_color=title_color,
                  selection_status=selection_status,
                  selection_mark_glyph=selection_mark_glyph,
                  selection_mark_color=selection_mark_color,
                  selection_mark_is_solid=selection_mark_is_solid,
                  search_status=search_status,
                  search_mark_color=search_mark_color)


def is_jumpable(marks):
    """Whether the info panel can be scrolled to this item, given its `decorate_item` result.

    True when the item is listed in the panel at all, and — if a search is running — is one of its
    results, since a non-matching item is dimmed rather than offered as a destination. This is what
    decides whether the tooltip shows the help line about right-clicking to jump.
    """
    return (marks.selection_status is ITEM_IN_INFO_PANEL and
            marks.search_status in (ITEM_SEARCH_OFF, ITEM_SEARCH_MATCH))


def _get_task_manager():
    """Lazy-create the annotation render task manager. Requires `app_state.bg` to be set."""
    global _task_manager
    if _task_manager is None:
        _task_manager = bgtask.TaskManager(name="annotation_update",
                                           mode="sequential",
                                           executor=app_state.bg)
    return _task_manager


# --------------------------------------------------------------------------------
# Window creation (called once during GUI setup)

def build_window():
    """Create the tooltip window and its initial (empty) content group.

    A tooltip is really just a window with no title bar.
      - `autosize` is important so the window updates its height when the content is rebuilt.
      - A DPG window (as of 1.x) doesn't have an option to autosize height only, but we can
        set the width by using a drawlist or spacer, and wrapping text to less than that width.
    """
    global _current_group
    with dpg.window(show=False, modal=False, no_title_bar=True, tag="annotation_tooltip_window",
                    no_collapse=True,
                    no_scrollbar=True,
                    no_focus_on_appearing=True,
                    autosize=True,
                    # Without this the tooltip is at least 100x100 whatever it holds — `min_size` defaults to
                    # about that and autosize will not shrink past it. A short annotation therefore carried a
                    # skirt of empty window, and a DPG window swallows the mouse across its whole rect, so
                    # that skirt was a dead zone over the plot. Same fix as the XDot viewer's tooltip, which
                    # met this first.
                    min_size=[1, 1]):
        with dpg.group() as _current_group:
            dpg.add_text("[no data]", wrap=0, color=(180, 180, 180))
        dpg.set_item_alias(_current_group, "annotation_group")  # tag  # Debug-registry name only — the hot path uses `_current_group` (the widget ID) directly.


# --------------------------------------------------------------------------------
# Task submitter, and plot highlighter.

@dlet(m_prev=None)
def update(*, force=False, wait=True, wait_duration=0.05, env=None):
    """Update the plotter tooltip annotation and the datapoint highlight under the mouse cursor. Public API.

    `force`: By default, we only update the annotation if the mouse has moved since the annotation was last rendered.
             To force an update (e.g. when the mouse wheel has been rotated), use `force=True`.
    `wait`: bool, whether to wait for a short cancellation period before actually starting the annotation update.
            This can be useful if the GUI feature you are triggering this from expects more input in a typical case
            (e.g. more mouse movement).
    `wait_duration`: float, seconds.

    `env`: Internal, handled by `@dlet`. Stores local state (last seen mouse position) between calls.

    For more notes, see `update_info_panel`, which works the same way.
    """
    # No tooltip during a drag-select, which draws its own outline. A tooltip render started by a pause mid-drag would
    # also compete with the drag for the CPU; `dragselect.end` asks for one once the drag is over.
    if dragselect.is_dragging():
        clear_mouse_hover()
        return

    # For a more responsive GUI, always update the plotter highlight right now.
    ds = app_state.dataset  # capture once; a concurrent `open_file` may atomically swap `app_state.dataset` — keep one consistent view for the two reads below
    m = dpg.get_mouse_pos(local=False)
    if force or m != env.m_prev:
        # Highlight the mouse hover items (by plotting them as another series on top).
        at_mouse = plotter.get_data_idxs_at_mouse(dataset=ds) if ds is not None else []  # item indices into `sorted_xxx`.
        if len(at_mouse):
            dpg.set_value("my_mouse_hover_scatter_series", [list(ds.sorted_lowdim_data[at_mouse, 0]),  # tag
                                                            list(ds.sorted_lowdim_data[at_mouse, 1])])
        else:
            dpg.set_value("my_mouse_hover_scatter_series", [[], []])  # tag
    if m != env.m_prev:  # Hide the annotation tooltip as soon as the mouse moves. This allows the user to move the mouse where the tooltip was, and get correct plot coordinates.
        dpg.hide_item("annotation_tooltip_window")  # tag
    env.m_prev = m

    render_task = bgtask.ManagedTask(category="raven_visualizer_annotation_render",
                                     entrypoint=_render_worker,
                                     running_poll_interval=0.01,
                                     pending_wait_duration=wait_duration)
    _get_task_manager().submit(render_task, envcls(wait=wait))


# --------------------------------------------------------------------------------
# Worker.

def _max_titles(dataset, data_idxs, grouping: str, search_string: str) -> int:
    """How many items the tooltip can list and still fit in the window: an estimate, counted in lines of text,
    since the tooltip's height is known only once it has been laid out. At most `max_titles_in_tooltip`."""
    line_h = 1.3 * gui_config.font_size  # a line of wrapped text, measured on screen at the default font
    n_groups = len({displaystate.group_of(dataset.sorted_entries[data_idx], grouping) for data_idx in data_idxs})
    lines = dpg.get_viewport_client_height() / line_h
    lines -= 5  # the help footer and its separator, and a margin
    lines -= 5 * n_groups  # each group's header (themes and quoted phrases), and its "N more" line
    # An item: its title, wrapping now and then, and the byline; and a line from the abstract, where the search can
    # show one.
    shows_abstracts = search.highlight_regexes(search_string, "abstract") != (None, None)
    per_item = 2.5 + (1.0 if shows_abstracts else 0.0)
    return max(1, min(gui_config.max_titles_in_tooltip, int(lines / per_item)))


@dlet(internal_build_number=0)  # For making unique DPG tags. Incremented each time, regardless of whether completed or cancelled.
def _render_worker(*, task_env, env=None):
    """Update the plotter annotation tooltip for the items under the mouse cursor.

    `task_env`: Handled by `update`. Importantly, contains the `cancelled` flag for the task.
    """
    # TODO: This function is too spammy even for debug logging, needs a "detailed debug" log level.
    # logger.debug(f"_render_worker: {task_env.task_name}: Annotation update task running.")

    # For "double-buffering"
    global _build_number
    global _current_group
    annotation_target_group = None  # DPG widget for building new content, will be initialized later
    new_content_swapped_in = False

    # Under some conditions no annotation should be shown
    #  - Modal window open (so the rest of the GUI should be inactive)
    #  - The mouse moved outside the plot area while the update was waiting in the queue
    #  - A drag-select began while it was waiting: an update asked for by the last move before the press
    if app_state.is_any_modal_window_visible() or not app_state.mouse_inside_plot_widget() or dragselect.is_dragging():
        dpg.hide_item("annotation_tooltip_window")  # tag
        with content_lock:
            data_idxs.clear()  # nothing is listed once the tooltip is down, and `app.py`'s right-click handler reads this
        # logger.debug(f"_render_worker: {task_env.task_name}: Annotation update task completed. No items under mouse, so nothing to do.")
        return

    ds = app_state.dataset  # capture once; a concurrent `open_file` may atomically swap `app_state.dataset` mid-run — keep one consistent view for this whole build
    mouse_pos = dpg.get_mouse_pos(local=False)
    at_mouse = plotter.get_data_idxs_at_mouse(dataset=ds) if ds is not None else []  # item indices into `sorted_xxx`.

    with content_lock:
        old_mouse_hover_data_idxs_set = set(data_idxs)  # For checking if we need to resize/reposition (reduces flickering). Ordering doesn't matter, because the tooltip is always populated in the same order.
        data_idxs.clear()
        if not len(at_mouse):  # No data point(s) under mouse cursor -> hide the annotation if any, and we're done.
            dpg.hide_item("annotation_tooltip_window")  # tag
            return

        # logger.debug(f"_render_worker: {task_env.task_name}: Annotation build {env.internal_build_number} starting.")
        # annotation_t0 = time.monotonic()

        # Start rebuilding the tooltip content.
        # `with dpg.group(...):` would look clearer, but it's better to not touch the DPG container stack from a background thread.
        gc.collect()
        dpg.split_frame()
        annotation_target_group = dpg.add_group(show=False, parent="annotation_tooltip_window")  # tag

        # After this point (content target group GUI widget created), if something goes wrong, we must clean up the partially built content.
        try:
            # for highlighting
            search_string = unbox(app_state.search_string_box)
            search_result_data_idxs = unbox(app_state.search_result_data_idxs_box)
            selection_data_idxs = unbox(app_state.selection_data_idxs_box)
            # What the search highlights in each field: its terms with no prefix, and those with that field's.
            title_regexes = search.highlight_regexes(search_string, "title")
            abstract_regexes = search.highlight_regexes(search_string, "abstract")

            # Actual content
            grouping = app_state.grouping
            # When there are more items under the mouse than the tooltip lists, the ones listed are the search
            # matches first, then the selected items, then the rest; each in reference-list order.
            search_result_set = set(search_result_data_idxs.tolist())
            selection_set = set(selection_data_idxs.tolist())

            def tooltip_order(entry):
                return (entry.data_idx not in search_result_set, entry.data_idx not in selection_set,
                        entry_renderer.reference_order(entry))
            entries_by_cluster, formatter = entry_renderer.get_entries_for_selection(at_mouse, sort_key=tooltip_order,
                                                                                     max_n=_max_titles(ds, at_mouse, grouping, search_string),
                                                                                     dataset=ds, grouping=grouping)
            clusters_at_mouse = entry_renderer.order_cluster_ids(entries_by_cluster.keys(),
                                                                  maybe_ranking=colorscale.maybe_ranking(ds, grouping, shown_counts={group: len(group_entries) for group, group_entries in entries_by_cluster.items()}))
            # Two keyword lines per cluster push the titles off a tooltip holding many clusters, so past a couple
            # only the themes are shown; the info panel has the terms.
            keyword_themes_only = len([cluster_id for cluster_id in clusters_at_mouse if cluster_id != -1]) > 2
            bold_font = guiutils.load_extra_font(app_state.themes_and_fonts, gui_config.font_size, "OpenSans", "Bold")[1]
            text_fonts = entry_renderer.text_fonts()

            have_jumpable_item = False  # for whether we should show the help for that

            with info_panel.content_lock:
                for cluster_id in clusters_at_mouse:
                    if task_env is not None and task_env.cancelled:
                        break

                    cluster_title, cluster_keywords, cluster_content, more = formatter(cluster_id, themes_only=keyword_themes_only)
                    cluster_title_group = dpg.add_group(horizontal=True, tag=f"cluster_{cluster_id}_annotation_title_group_build{env.internal_build_number}", parent=annotation_target_group)
                    dpg.add_text(cluster_title, color=(180, 180, 180), tag=f"cluster_{cluster_id}_annotation_title_text_build{env.internal_build_number}", parent=cluster_title_group)  # "#42"
                    maybe_purity_text = (entry_renderer.format_cluster_purity(ds.file_content, cluster_id)  # a year has no purity
                                         if displaystate.groups_are_clusters(grouping) else None)
                    if maybe_purity_text is not None:
                        dpg.add_text(f"[{maybe_purity_text}]", color=guiutils.DIM_TEXT_COLOR, tag=f"cluster_{cluster_id}_annotation_purity_text_build{env.internal_build_number}", parent=cluster_title_group)  # "[purity 62%]"
                    keywords_group = dpg.add_group(tag=f"cluster_{cluster_id}_annotation_keywords_group_build{env.internal_build_number}", parent=cluster_title_group)
                    for k, (caption, text) in enumerate(cluster_keywords):  # "Themes: ...", "Quoted: ...", or "[keyword0, ...]"
                        line_group = dpg.add_group(horizontal=True, tag=f"cluster_{cluster_id}_annotation_keywords_line{k}_build{env.internal_build_number}", parent=keywords_group)
                        if caption is not None:
                            caption_widget = dpg.add_text(f"{caption}:", color=(180, 180, 180), tag=f"cluster_{cluster_id}_annotation_keywords_caption{k}_build{env.internal_build_number}", parent=line_group)
                            dpg.bind_item_font(caption_widget, bold_font)
                        dpg.add_text(text, wrap=0, color=guiutils.DIM_TEXT_COLOR, tag=f"cluster_{cluster_id}_annotation_keywords_text{k}_build{env.internal_build_number}", parent=line_group)
                    for data_idx, entry in cluster_content:  # `data_idx`: item index into `sorted_xxx`
                        if task_env is not None and task_env.cancelled:
                            break

                        marks = decorate_item(in_info_panel=(data_idx in info_panel.entry_title_widgets),
                                              in_selection=(data_idx in selection_data_idxs),
                                              search_active=bool(search_string),
                                              is_search_match=(data_idx in search_result_data_idxs))
                        title_color = marks.title_color

                        selection_mark_font = (app_state.themes_and_fonts.icon_font_solid if marks.selection_mark_is_solid
                                               else app_state.themes_and_fonts.icon_font_regular)
                        item_group = dpg.add_group(horizontal=True, tag=f"cluster_{cluster_id}_item_{data_idx}_annotation_group_build{env.internal_build_number}", parent=annotation_target_group)
                        mark_widget = dpg.add_text(marks.selection_mark_glyph, color=marks.selection_mark_color, tag=f"cluster_{cluster_id}_item_{data_idx}_annotation_selection_mark_build{env.internal_build_number}", parent=item_group)
                        dpg.bind_item_font(mark_widget, selection_mark_font)

                        if marks.search_mark_color is not None:  # `None` means no search is running, so no search mark
                            mark_widget = dpg.add_text(fa.ICON_MAGNIFYING_GLASS, color=marks.search_mark_color, tag=f"cluster_{cluster_id}_item_{data_idx}_annotation_search_mark_build{env.internal_build_number}", parent=item_group)
                            dpg.bind_item_font(mark_widget, app_state.themes_and_fonts.icon_font_solid)

                        maybe_year_text = entry_renderer.format_year_prefix(entry)
                        if maybe_year_text is not None:
                            dpg.add_text(maybe_year_text, color=guiutils.DIM_TEXT_COLOR, tag=f"cluster_{cluster_id}_item_{data_idx}_annotation_year_build{env.internal_build_number}", parent=item_group)  # "(2022)"

                        # The title, and under it the line saying why the item matched, together in a column after
                        # the marks and the year, so the line starts where the title does. Its width is what the
                        # tooltip leaves after them.
                        # Nothing here has been laid out yet, so it is measured: an icon mark about a font size wide,
                        # the year by its text, and the spacing after each.
                        n_marks = len(dpg.get_item_children(item_group, slot=1)) - (maybe_year_text is not None)
                        prefix_w = n_marks * (gui_config.font_size + guiutils.DPG_ITEM_SPACING_X)
                        if maybe_year_text is not None:
                            prefix_w += dpg.get_text_size(maybe_year_text)[0] + guiutils.DPG_ITEM_SPACING_X
                        column_w = max(gui_config.annotation_tooltip_w - prefix_w, 200)
                        text_column = dpg.add_group(parent=item_group)
                        highlighttext.add_highlighted_text(entry.title, regexes=title_regexes, width=column_w,
                                                           color=title_color,
                                                           highlight_color=guiutils.SEARCH_HIGHLIGHT_COLOR,
                                                           emphasis=True, fonts=text_fonts, highlight_bold=True,
                                                           parent=text_column,
                                                           tag=f"cluster_{cluster_id}_item_{data_idx}_annotation_title_build{env.internal_build_number}")
                        # Under the title, the byline, its matched authors highlighted; then, where the abstract
                        # matched, the stretch around the match.
                        byline_text, matched_names = search.format_byline(entry, search.matched_authors(entry, search_string),
                                                                             maybe_group_author=search.group_author(entry, grouping),
                                                                             year=False)
                        if byline_text.strip():
                            # Plain, not bold, as in the info panel's byline; with no author matched, nothing.
                            highlighttext.add_highlighted_text(byline_text,
                                                               regexes=(search.byline_highlight_regex(matched_names),),
                                                               width=column_w, color=guiutils.DIM_TEXT_COLOR,
                                                               highlight_color=guiutils.SEARCH_HIGHLIGHT_COLOR,
                                                               parent=text_column,
                                                               tag=f"cluster_{cluster_id}_item_{data_idx}_annotation_byline_build{env.internal_build_number}")
                        maybe_snippet = search.abstract_snippet(entry, abstract_regexes)
                        if maybe_snippet is not None:
                            highlighttext.add_highlighted_text(maybe_snippet, regexes=abstract_regexes,
                                                               width=column_w, color=guiutils.DIM_TEXT_COLOR,
                                                               highlight_color=guiutils.SEARCH_HIGHLIGHT_COLOR,
                                                               parent=text_column,
                                                               tag=f"cluster_{cluster_id}_item_{data_idx}_annotation_snippet_build{env.internal_build_number}")

                        if is_jumpable(marks):
                            have_jumpable_item = True

                        data_idxs.append(data_idx)

                    if task_env is None or not task_env.cancelled:
                        if more:
                            dpg.add_text(more, wrap=0, color=(100, 100, 100), tag=f"cluster_{cluster_id}_annotation_more_build{env.internal_build_number}", parent=annotation_target_group)  # "[...N more entries...]"

            # Finalize (if not cancelled)
            if task_env is None or not task_env.cancelled:
                # ----------------------------------------
                # Help
                # TODO: performance: we could render the help statically just once (with elements that can be optionally shown/hidden)
                hint_color = guiutils.DIM_TEXT_COLOR

                help_separator = dpg.add_drawlist(width=gui_config.annotation_tooltip_w, height=1, tag=f"annotation_help_separator_build{env.internal_build_number}", parent=annotation_target_group)
                dpg.draw_line((0, 0), (gui_config.annotation_tooltip_w - 1, 0), color=(140, 140, 140, 255), thickness=1, parent=help_separator)

                annotation_help_selection_legend_group = dpg.add_group(horizontal=True, tag=f"annotation_help_selection_legend_group_build{env.internal_build_number}", parent=annotation_target_group)

                selection_mark_widget = dpg.add_text(fa.ICON_CLIPBOARD_CHECK, color=(120, 180, 255), tag=f"annotation_help_legend_ininfo_icon_build{env.internal_build_number}", parent=annotation_help_selection_legend_group)  # blue
                dpg.bind_item_font(selection_mark_widget, app_state.themes_and_fonts.icon_font_solid)
                dpg.add_text(": selected, in info panel;", color=hint_color, tag=f"annotation_help_legend_ininfo_explanation_build{env.internal_build_number}", parent=annotation_help_selection_legend_group)

                selection_mark_widget = dpg.add_text(fa.ICON_CLIPBOARD, color=(120, 180, 255), tag=f"annotation_help_legend_selected_icon_build{env.internal_build_number}", parent=annotation_help_selection_legend_group)  # blue
                dpg.bind_item_font(selection_mark_widget, app_state.themes_and_fonts.icon_font_regular)
                dpg.add_text(": selected, not in info panel;", color=hint_color, tag=f"annotation_help_legend_selected_explanation_build{env.internal_build_number}", parent=annotation_help_selection_legend_group)

                selection_mark_widget = dpg.add_text(fa.ICON_CLIPBOARD, color=(80, 80, 80), tag=f"annotation_help_legend_notselected_icon_build{env.internal_build_number}", parent=annotation_help_selection_legend_group)  # very dark gray
                dpg.bind_item_font(selection_mark_widget, app_state.themes_and_fonts.icon_font_regular)
                dpg.add_text(": not selected", color=hint_color, tag=f"annotation_help_legend_notselected_explanation_build{env.internal_build_number}", parent=annotation_help_selection_legend_group)

                if search_string:
                    annotation_help_search_legend_group = dpg.add_group(horizontal=True, tag=f"annotation_help_search_legend_group_build{env.internal_build_number}", parent=annotation_target_group)

                    search_mark_widget = dpg.add_text(fa.ICON_MAGNIFYING_GLASS, color=(180, 255, 180), tag=f"annotation_help_legend_match_icon_build{env.internal_build_number}", parent=annotation_help_search_legend_group)
                    dpg.bind_item_font(search_mark_widget, app_state.themes_and_fonts.icon_font_solid)
                    dpg.add_text(": match;", color=hint_color, tag=f"annotation_help_legend_match_explanation_build{env.internal_build_number}", parent=annotation_help_search_legend_group)

                    search_mark_widget = dpg.add_text(fa.ICON_MAGNIFYING_GLASS, color=(80, 80, 80), tag=f"annotation_help_legend_nomatch_icon_build{env.internal_build_number}", parent=annotation_help_search_legend_group)
                    dpg.bind_item_font(search_mark_widget, app_state.themes_and_fonts.icon_font_solid)
                    dpg.add_text(": no match", color=hint_color, tag=f"annotation_help_legend_nomatch_explanation_build{env.internal_build_number}", parent=annotation_help_search_legend_group)

                if have_jumpable_item:
                    annotation_help_jumpable_group = dpg.add_group(horizontal=True, tag=f"annotation_help_jumpable_group_build{env.internal_build_number}", parent=annotation_target_group)

                    dpg.add_text("[Right-click to scroll info panel to topmost", color=hint_color, tag=f"annotation_help_jumpable_explanation_left_build{env.internal_build_number}", parent=annotation_help_jumpable_group)
                    selection_mark_widget = dpg.add_text(fa.ICON_CLIPBOARD_CHECK, color=(120, 180, 255), tag=f"annotation_help_jumpable_selection_icon_build{env.internal_build_number}", parent=annotation_help_jumpable_group)
                    dpg.bind_item_font(selection_mark_widget, app_state.themes_and_fonts.icon_font_solid)
                    if search_string:
                        search_mark_widget = dpg.add_text(fa.ICON_MAGNIFYING_GLASS, color=(180, 255, 180), tag=f"annotation_help_jumpable_search_icon_build{env.internal_build_number}", parent=annotation_help_jumpable_group)
                        dpg.bind_item_font(search_mark_widget, app_state.themes_and_fonts.icon_font_solid)
                    dpg.add_text("item]", color=hint_color, tag=f"annotation_help_jumpable_explanation_right_build{env.internal_build_number}", parent=annotation_help_jumpable_group)
                else:
                    annotation_help_notjumpable_group = dpg.add_group(horizontal=True, tag=f"annotation_help_notjumpable_group_build{env.internal_build_number}", parent=annotation_target_group)

                    dpg.add_text("[Right-click disabled, no", color=hint_color, tag=f"annotation_help_notjumpable_explanation_left_build{env.internal_build_number}", parent=annotation_help_notjumpable_group)
                    selection_mark_widget = dpg.add_text(fa.ICON_CLIPBOARD_CHECK, color=(120, 180, 255), tag=f"annotation_help_notjumpable_selection_icon_build{env.internal_build_number}", parent=annotation_help_notjumpable_group)
                    dpg.bind_item_font(selection_mark_widget, app_state.themes_and_fonts.icon_font_solid)
                    if search_string:
                        search_mark_widget = dpg.add_text(fa.ICON_MAGNIFYING_GLASS, color=(180, 255, 180), tag=f"annotation_help_notjumpable_search_icon_build{env.internal_build_number}", parent=annotation_help_notjumpable_group)
                        dpg.bind_item_font(search_mark_widget, app_state.themes_and_fonts.icon_font_solid)
                    dpg.add_text("item listed]", color=hint_color, tag=f"annotation_help_notjumpable_explanation_right_build{env.internal_build_number}", parent=annotation_help_notjumpable_group)

                # Swap the new content in ("double-buffering")
                # logger.debug(f"_render_worker: {task_env.task_name}: Swapping in new content (old GUI widget ID {_current_group}; new GUI widget ID {annotation_target_group}).")
                mouse_hover_set_changed = (set(data_idxs) != old_mouse_hover_data_idxs_set)
                if mouse_hover_set_changed:  # temporarily hide the window when the content changes (so that it doesn't flicker while being content-swapped and repositioned)
                    dpg.hide_item("annotation_tooltip_window")  # tag
                dpg.hide_item(_current_group)
                dpg.show_item(annotation_target_group)
                dpg.split_frame()  # wait for render
                dpg.delete_item(_current_group)
                _current_group = None
                dpg.set_item_alias(annotation_target_group, "annotation_group")  # tag  # Debug-registry name only.
                _current_group = annotation_target_group
                new_content_swapped_in = True

                # Resize/reposition the tooltip only when the set of shown items has actually changed.
                # This reduces flickering e.g. when clicking on a datapoint, only changing its selection status.
                if mouse_hover_set_changed:
                    w, h = dpg.get_item_rect_size("main_window")  # tag
                    guiutils.park_offscreen("annotation_tooltip_window")  # tag  # offscreen, but not hidden -> will be rendered -> triggers the DPG autosize mechanism
                    dpg.show_item("annotation_tooltip_window")  # tag

                    # Tooltip window dimensions after autosizing not available yet, so we need to wait until we can compute the final position the tooltip.
                    # `park_each_frame`, because a park holds for one frame and this waits for up to ten:
                    # without it every frame after the first is drawn back inside the viewport, as a corner
                    # of the tooltip.
                    guiutils.wait_for_resize("annotation_tooltip_window", park_each_frame=True)  # tag
                    tooltip_size = dpg.get_item_rect_size("annotation_tooltip_window")  # tag

                    # Position the tooltip elegantly, trying to keep the whole tooltip within the viewport area.
                    #
                    # IMPORTANT: This automatically positions the tooltip a bit off from the mouse cursor position so that the cursor won't hover over it.
                    # This keeps `get_plot_mouse_pos` working, as well as improves tooltip readability since the mouse cursor doesn't cover part of it.
                    xpos = guiutils.compute_tooltip_position_scalar(algorithm="snap",
                                                                    cursor_pos=mouse_pos[0],
                                                                    tooltip_size=tooltip_size[0],
                                                                    viewport_size=w)
                    ypos = guiutils.compute_tooltip_position_scalar(algorithm="smooth",
                                                                    cursor_pos=mouse_pos[1],
                                                                    tooltip_size=tooltip_size[1],
                                                                    viewport_size=h)

                    dpg.set_item_pos("annotation_tooltip_window", [xpos, ypos])  # tag
                dpg.show_item("annotation_tooltip_window")  # tag  # just in case it's hidden

                # # Try to bring the tooltip to the front so it isn't covered by the dimmer.
                # # This steals keyboard focus from the search field, because DPG thinks the focused item is actually "main_container" (the top-level layout). Doesn't help to record the focused item earlier, same result.
                # originally_focused_item = dpg.get_focused_item()
                # logger.debug(f"Originally focused: item {originally_focused_item} (tag '{dpg.get_item_alias(originally_focused_item)}', type {dpg.get_item_type(originally_focused_item)})")
                # dpg.focus_item("annotation_tooltip_window")  # tag
                # dpg.split_frame()
                # dpg.focus_item(originally_focused_item)

        except Exception:
            logger.debug(f"_render_worker: {task_env.task_name}: Annotation update task raised an exception; cancelling task.")
            task_env.cancelled = True
            if not new_content_swapped_in:  # clean up: swap back the old content (if it still exists) in case the exception occurred during finalizing
                if annotation_target_group is not None:
                    dpg.hide_item(annotation_target_group)
                if _current_group is not None:
                    dpg.show_item(_current_group)
            raise

        finally:
            if task_env is not None and task_env.cancelled:
                # logger.debug(f"_render_worker: {task_env.task_name}: Annotation update task cancelled.")

                # If the new content was built (partially or completely) but not swapped in, it's unused, so delete it.
                if (annotation_target_group is not None) and (not new_content_swapped_in):
                    # logger.debug(f"_render_worker: {task_env.task_name}: Deleting partially built content.")
                    dpg.delete_item(annotation_target_group)
            else:
                # logger.debug(f"_render_worker: {task_env.task_name}: Annotation update task completed.")

                # Publish the build ID we used while building
                _build_number = env.internal_build_number

            # dt = time.monotonic() - annotation_t0
            # logger.debug(f"_render_worker: {task_env.task_name}: Annotation build {env.internal_build_number} exiting. Rendered in {dt:0.2f}s.")
            env.internal_build_number += 1  # always increase internal build, even when cancelled, for unique IDs.


def clear_mouse_hover():
    """Hide the annotation tooltip, and clear the mouse highlight in the plotter."""
    dpg.hide_item("annotation_tooltip_window")  # tag
    dpg.set_value("my_mouse_hover_scatter_series", [[], []])  # tag


def clear_tasks(wait=False):
    """Cancel any pending annotation render tasks. Called at app shutdown and on dataset reload."""
    if _task_manager is not None:
        _task_manager.clear(wait=wait)
