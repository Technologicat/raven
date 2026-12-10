"""The Visualizer's colour scale: where a cluster or a year takes its colour on the plot's colormap, and the bar that
shows the scale beside the *Colour by* selector, a sparkline of the records shown at each value.

The bar names the value under the mouse in a tooltip and outlines its column (`update_hover`); what a click on it does
is the app's (`hovered`).
"""

__all__ = ["series_color", "background_is_dark", "foreground_for", "colormap_range_for",
           "FIGURE_BACKGROUNDS", "get_figure_background", "figure_background_color", "set_figure_background",
           "toggle_figure_background", "on_figure_background_change", "add_figure_background_button",
           "year_color_position", "rank_color_position",
           "ranked_groups", "group_color", "maybe_ranking", "colormap_position",
           "COLOR_BAR", "COLOR_BAR_SIZE", "add_bar", "build_tooltip", "bar_values", "draw", "update_glow", "pulse",
           "hovered", "update_hover", "describe_group"]

import collections

import dearpygui.dearpygui as dpg

import matplotlib.colors
import numpy as np

from unpythonic import unbox
from unpythonic.env import env

from ..common import color
from ..common import numutils
from ..common.gui import tooltip as gui_tooltip
from ..common.gui import utils as guiutils
from ..vendor.IconsFontAwesome6 import IconsFontAwesome6 as fa

from . import config as visualizer_config
from . import displaystate
from . import entry_renderer
from .app_state import app_state

gui_config = visualizer_config.gui_config


def series_color(position: float, *, colormap_range: tuple[float, float] | None = None) -> list[int]:
    """The colour of a scatter series at `position` in [0, 1] on the configured colormap, as translucent RGBA.

    The position is taken within `colormap_range`, the part of the colormap in use: by default the part for the plot's
    background (`colormap_range_for`).
    """
    first, last = colormap_range if colormap_range is not None else colormap_range_for(gui_config.plotter_background_color)
    color = [int(255 * component)
             for component in dpg.sample_colormap(gui_config.plotter_colormap, t=first + (last - first) * position)]
    color[-1] = int(0.5 * color[-1])
    return color


def background_is_dark(background) -> bool:
    """Whether white stands out more against `background` than black does.

    `background`: a colour as Matplotlib takes one, a name or a hex string, or a sequence of 0–255 integers as the GUI
    config writes them.
    """
    if not isinstance(background, str) and max(background[:3]) > 1:  # 0–255, where Matplotlib wants 0–1
        background = [component / 255 for component in background[:3]]
    rgb = matplotlib.colors.to_rgb(background)
    return color.contrast_ratio(rgb, (1, 1, 1)) > color.contrast_ratio(rgb, (0, 0, 0))


def foreground_for(background) -> str:
    """The colour for text and axes on `background`, as `background_is_dark` judges it: black on a light one, and
    `gui_config.figure_text_color_on_dark` on a dark one, the app's own text gray."""
    return gui_config.figure_text_color_on_dark if background_is_dark(background) else "black"


def colormap_range_for(background) -> tuple[float, float]:
    """The part of the colormap colours drawn on `background` are taken from, from `gui_config.colormap_ranges`: its
    range for a dark background or for a light one. `background` as `background_is_dark` takes it."""
    return tuple(gui_config.colormap_ranges["dark" if background_is_dark(background) else "light"])


# The figures' background, shared by the word cloud and the histogram: dark, the app's own, for the screen; light,
# for a figure to print. Here because both windows draw their colours from this module, and cannot import each other.
FIGURE_BACKGROUNDS = {"dark": "#252526", "light": "white"}
_figure_background = "dark"
_figure_background_listeners: list = []  # each window's redraw, called when the background changes


def get_figure_background() -> str:
    """The figures' background, one of `FIGURE_BACKGROUNDS`' keys."""
    return _figure_background


def figure_background_color() -> str:
    """The figures' background as a Matplotlib colour."""
    return FIGURE_BACKGROUNDS[_figure_background]


def set_figure_background(name: str) -> None:
    """Choose the figures' background, `"dark"` or `"light"`, and have every figure window redraw itself."""
    global _figure_background
    if name not in FIGURE_BACKGROUNDS:
        raise ValueError(f"set_figure_background: unknown background {name!r}; expected one of {tuple(FIGURE_BACKGROUNDS)}")
    _figure_background = name
    for listener in _figure_background_listeners:
        listener()


def toggle_figure_background() -> None:
    """Switch the figures' background between dark and light. Button handler."""
    set_figure_background("light" if _figure_background == "dark" else "dark")


def on_figure_background_change(listener) -> None:
    """Call `listener()` whenever the figures' background changes. For a figure window to redraw itself."""
    _figure_background_listeners.append(listener)


def add_figure_background_button(tag: str, *, icon_font, indent: int, width: int) -> None:
    """Add a button that switches the figures' background, with its tooltip, to the current DPG container.

    `tag`: the button's DPG tag; each figure window has its own button, and all of them show the same state.
    """
    dpg.add_button(label=_background_icon(), tag=tag, callback=toggle_figure_background, indent=indent, width=width)
    dpg.bind_item_font(tag, icon_font)
    dpg.add_text(_background_tooltip(), tag=f"{tag}_tooltip_text", parent=dpg.add_tooltip(tag))
    _background_buttons.append(tag)


_background_buttons: list[str] = []  # the tags of the buttons `add_figure_background_button` made


def _background_icon() -> str:
    """The icon of the background a click switches to: the moon on a light background, the sun on a dark one."""
    return fa.ICON_MOON if _figure_background == "light" else fa.ICON_SUN


def _background_tooltip() -> str:
    target = "dark" if _figure_background == "light" else "light"
    return (f"Switch the word cloud and the histogram to a {target} background, on screen and as saved\n"
            f"\n"
            f"Dark matches the app; light is for a figure to print.")


def _sync_background_buttons() -> None:
    for tag in _background_buttons:
        if dpg.does_item_exist(tag):
            dpg.set_item_label(tag, _background_icon())
            dpg.set_value(f"{tag}_tooltip_text", _background_tooltip())


on_figure_background_change(_sync_background_buttons)


def year_color_position(year: int, bounds: tuple[int, int]) -> float:
    """Where on the colormap `year` takes its colour when colouring by year, in (0, 1], given the dataset's year
    `bounds`. The years are spread as the clusters are (`colormap_position`), above Misc, which keeps 0."""
    first, last = bounds
    return colormap_position(year - first, last - first)


def rank_color_position(rank: int, n_ranked: int) -> float:
    """Where on the colormap the group at `rank` takes its colour in a ranked grouping (size, purity, the authors), in
    (0, 1], given how many are ranked: the first, the largest, purest, most prolific or first by name, the brightest.
    Misc, or Others, keeps 0, below them all."""
    return colormap_position(n_ranked - 1 - rank, n_ranked - 1)


def ranked_groups(ds, grouping: str) -> list[int]:
    """The groups of `ds` in the order `grouping` ranks them: the clusters, largest or purest first, for
    `displaystate.SIZE` or `PURITY` (`displaystate.rank_clusters`); the prolific authors, most prolific first or by
    name, for `AUTHORS_BY_PAPERS` or `AUTHORS_BY_NAME` (`ds.prolific_authors`). Worked out once per dataset and kept
    on it."""
    if displaystate.groups_are_authors(grouping):
        prolific = ds.prolific_authors
        if grouping == displaystate.AUTHORS_BY_FOCUS:  # the most focused first; one with no focus last
            focus = ds.author_focus
            return sorted(range(len(prolific.names)), key=lambda group: (focus[group] is None, -(focus[group] or 0.0)))
        return list(range(len(prolific.names))) if grouping == displaystate.AUTHORS_BY_PAPERS else prolific.by_name
    cache = getattr(ds, "cluster_ranks", None)
    if cache is None:
        cache = ds.cluster_ranks = {}
    if grouping not in cache:
        cache[grouping] = displaystate.rank_clusters(ds.sorted_entries,
                                                     getattr(ds.file_content, "cluster_purities", None), grouping)
    return cache[grouping]


def group_color(ds, grouping: str, group: int) -> list[int] | None:
    """The colour `group` has on the map under the ranked `grouping` (size, purity, or an author grouping), as RGBA
    in [0, 255]; `None` for a grouping that is not ranked, or a group that is not in its ranking (Misc, Others)."""
    if not (grouping in (displaystate.SIZE, displaystate.PURITY) or displaystate.groups_are_authors(grouping)):
        return None
    ranked = ranked_groups(ds, grouping)
    if group not in ranked:
        return None
    return series_color(rank_color_position(ranked.index(group), len(ranked)))


def maybe_ranking(ds, grouping: str, *, shown_counts: dict[int, int] | None = None) -> list[int] | None:
    """The groups of `ds` in their ranked order when `grouping` ranks them (size, purity, the authors), for the info
    panel and the tooltip to list them in; `None` when it does not, or when `ds` is `None`, the groups then going in
    number order.

    `shown_counts`: how many of the records shown each group has. Given, the authors by paper count go by these, the
    global count breaking ties, so that the author of most of what is shown comes first; their colours stay global.
    """
    ranked = displaystate.groups_are_authors(grouping) or grouping in (displaystate.SIZE, displaystate.PURITY)
    if not ranked or ds is None:  # no dataset, as while one is being opened: nothing to rank
        return None
    order = ranked_groups(ds, grouping)
    if grouping == displaystate.AUTHORS_BY_PAPERS and shown_counts is not None:
        global_rank = {group: rank for rank, group in enumerate(order)}
        order = sorted(order, key=lambda group: (-shown_counts.get(group, 0), global_rank[group]))
    return order


def colormap_position(label: int, max_label: int) -> float:
    """Where on the colormap cluster `label` takes its colour, in [0, 1], given the largest label `max_label`.

    The outliers (label -1) sit at 0, and the clusters are spread evenly above them. A dataset of outliers
    alone (`max_label` -1) puts everything at 0.
    """
    # Without the guard that last case is 0 / 0, which numpy integers answer with NaN rather than an error,
    # and ImPlot then indexes its colour table with the NaN and crashes the process.
    n_slots = max_label + 1
    return float((label + 1) / n_slots) if n_slots > 0 else 0.0


#: The colour bar beside the *Colour by* selector: "2012 ▬▬▬ 2026", or the first and last cluster, drawn into a drawlist
#: as tall as the combo beside it, so that its contents centre on the row. Each value's column grows with the number of
#: records shown in its colour, so the bar is a sparkline of where the data is: linearly where the counts fit the
#: column's pixels, and compressed data-adaptively where they span more (`numutils.histogram_adjusted_heights`).
COLOR_BAR = "color_bar_drawlist"  # tag
COLOR_BAR_SIZE = (200, 26)
# A drawlist answers no hover test, so the bar sits in a group, which does.
_COLOR_BAR_GROUP = "color_bar_group"  # tag
_tooltip = None  # the `Tooltip` naming the column under the mouse, made by `build_tooltip`

_layout = None  # what the last `draw` drew, for finding the column under the mouse; `None` while no bar is drawn
_hovered = None  # the index of the column under the mouse, or `None`
_highlight = None  # DPG ID of the outline around that column, or `None`
# The glow over the columns holding selected records, and over those holding search results: per kind, a list of
# `(DPG ID of the overlay, its strength in [0, 1])`, recoloured each frame by `pulse`.
_glow = {"selection": [], "search": []}
_GLOW_ALPHA = 220  # the glow's opacity at the top of its pulse, at full strength, out of 255
_GLOW_FLOOR = 0.3  # the strength of a column with one selected record among very many: visible, if faint


def add_bar() -> None:
    """Add the bar, empty, at the current place in the GUI being built; `draw` fills it."""
    with dpg.group(tag=_COLOR_BAR_GROUP):
        dpg.add_drawlist(*COLOR_BAR_SIZE, tag=COLOR_BAR)


def build_tooltip() -> None:
    """Create the tooltip that names the column under the mouse. After `add_bar`."""
    global _tooltip
    # A `Tooltip` rather than a DPG tooltip, so that it can sit clear of the bar: a DPG tooltip sits close below and
    # right of the mouse, and on a bar this short it would cover the columns the mouse is moving onto. The price is a
    # window's z-order: the histogram's window, once clicked, draws over it, which is acceptable here.
    _tooltip = gui_tooltip.Tooltip(_COLOR_BAR_GROUP, note=_CLICK_HELP, offset=(25, COLOR_BAR_SIZE[1] + 6))
# The advance of each character an end label can hold, in OpenSans Regular, the UI font: every digit, and the percent
# sign of a purity. Read from the font's `hmtx` table.
_ADVANCE_EM = {**{digit: 1171 / 2048 for digit in "0123456789"}, "%": 1693 / 2048}


def _end_label(ds, grouping: str, value: int) -> str:
    """What the bar's end says for `value`: the year or the cluster's number, or what the ranking measures, the
    cluster's size or its purity, the author's paper count or their surname's initial. Empty for a cluster with no
    purity, rather than a placeholder."""
    if grouping == displaystate.AUTHORS_BY_PAPERS:
        return str(ds.prolific_authors.counts[value])
    if grouping == displaystate.AUTHORS_BY_NAME:
        return ds.prolific_authors.surnames[value][:1].upper()
    if grouping == displaystate.AUTHORS_BY_FOCUS:
        maybe_focus = ds.author_focus[value]
        return f"{maybe_focus:.2f}" if maybe_focus is not None else ""
    if grouping == displaystate.SIZE:
        return str(_cluster_sizes(ds)[value])
    if grouping == displaystate.PURITY:
        purities = getattr(ds.file_content, "cluster_purities", None)
        purity = purities[value] if purities is not None and value < len(purities) else None
        return f"{round(100 * purity)}%" if purity is not None else ""
    return str(value)


def _year_counts(ds) -> dict[int, int]:
    """How many records of `ds` there are in each year, whatever the filters show."""
    if getattr(ds, "year_counts", None) is None:
        ds.year_counts = collections.Counter(year for entry in ds.sorted_entries
                                             if (year := displaystate.year_of(entry)) is not None)
    return ds.year_counts


def _cluster_sizes(ds) -> dict[int, int]:
    """How many records the import put in each cluster of `ds`, the size `displaystate.rank_clusters` ranks by."""
    if getattr(ds, "cluster_sizes", None) is None:
        ds.cluster_sizes = displaystate.cluster_sizes(ds.sorted_entries)
    return ds.cluster_sizes


def bar_values(ds, grouping: str, *, data_idxs=None, year_range: tuple[int, int] | None = None) -> env | None:
    """What the colour bar of `ds` shows for `grouping`: the records shown in full colour per year, from the first to
    the last; per cluster, by number; or per cluster or prolific author, in their ranked order (`ranked_groups`). Misc,
    or Others, is not among them: in no grouping does it sit on the scale.

    `data_idxs`: count these records instead, such as the selection, whatever they are shown as.
    `year_range`: grouping by year, the years to give values for, within the dataset's; all of them if not given.

    Returns `env(groups, positions, counts)`: the years or the clusters in the order shown, and for each its place on
    the colormap (`year_color_position`, `colormap_position`, `rank_color_position`) and its count. A year keeps its
    colour when a range leaves out others. `None` where there is nothing to show: no dataset, no years in a dataset
    grouped by year, or Misc alone.
    """
    if ds is None:
        return None
    if grouping == displaystate.YEAR:
        if ds.year_bounds is None:
            return None
        first, last = ds.year_bounds
        if year_range is not None:
            first, last = max(first, year_range[0]), min(last, year_range[1])
            if last < first:
                return None
        values = list(range(first, last + 1))
        positions = [year_color_position(year, ds.year_bounds) for year in values]
    elif grouping == displaystate.CLUSTER:
        last = int(ds.sorted_labels[-1])
        if last < 0:  # Misc alone
            return None
        values = list(range(0, last + 1))
        positions = [colormap_position(label, last) for label in values]
    else:
        values = ranked_groups(ds, grouping)
        if not values:  # Misc alone
            return None
        positions = [rank_color_position(rank, len(values)) for rank in range(len(values))]
    index_of = {value: k for k, value in enumerate(values)}
    counts = [0] * len(values)
    if data_idxs is None:
        for value, idxs in displaystate.points_by_label(ds.sorted_entries, grouping=grouping).items():
            if value in index_of:
                counts[index_of[value]] = len(idxs)
    else:
        for data_idx in data_idxs:
            k = index_of.get(displaystate.group_of(ds.sorted_entries[data_idx], grouping))
            if k is not None:  # Misc, or a year outside the range, has no value to count toward
                counts[k] += 1
    return env(groups=values, positions=positions, counts=counts)


def draw(ds) -> None:
    """Draw the colour bar of `ds` for `app_state.grouping`: a column per year, or per cluster, in the order
    `bar_values` gives, as tall as the number of records shown in full colour there. Misc is not on it: in no grouping does it
    sit on the scale."""
    global _layout, _hovered, _highlight
    dpg.delete_item(COLOR_BAR, children_only=True)
    _layout, _hovered, _highlight = None, None, None
    if _tooltip is not None:
        _tooltip.text = ""
    grouping = app_state.grouping
    maybe_values = bar_values(ds, grouping)
    if maybe_values is None:
        return
    values, positions, counts = maybe_values.groups, maybe_values.positions, maybe_values.counts
    w, h = COLOR_BAR_SIZE
    text_size = 16
    label_w = 40  # a four-digit year, at that size
    text_color = guiutils.DIM_TEXT_COLOR
    text_y = (h - text_size) / 2
    # A drawlist has no text alignment, so the first label is right-aligned against the bar by computing its width.
    # Not by `dpg.get_text_size`: this also runs at startup, before the first frame, and there the call hung the app.
    # The labels are digits, all 1171/2048 em wide in OpenSans, the UI font, an advance that includes some blank
    # space after the glyph, which is why the gap to the bar is smaller than the last label's.
    # The ends are the first and the last value in the bar's order, labelled with what the ranking measures, if any:
    # the largest and the smallest cluster's sizes, or the purest and the least pure cluster's purity.
    first, last = _end_label(ds, grouping, values[0]), _end_label(ds, grouping, values[-1])
    first_w = sum(_ADVANCE_EM.get(ch, _ADVANCE_EM["0"]) for ch in first) * text_size
    dpg.draw_text((label_w - 1 - first_w, text_y), first, size=text_size, color=text_color, parent=COLOR_BAR)
    dpg.draw_text((w - label_w + 4, text_y), last, size=text_size, color=text_color, parent=COLOR_BAR)
    x0, x1 = label_w, w - label_w
    bottom, top = h - 2, 2  # the columns' baseline, and how high the tallest reaches
    # Each column on a 1 px base strip, a pixel taller for one record; a value with no record shown has neither, its
    # width left empty, so that it does not read as one record.
    if grouping == displaystate.PURITY:
        # Each cluster at its purity, on a linear scale to 100 %, as the histogram plots it in this mode: the bar is in
        # purity order, and record counts as heights would hide that order.
        purities = getattr(ds.file_content, "cluster_purities", None) or []
        heights = np.array([(bottom - 1 - top) * purities[value]
                            if count and value < len(purities) and purities[value] is not None else 0.0
                            for value, count in zip(values, counts)])
        compressed = False
    else:
        heights = numutils.histogram_adjusted_heights(counts, low=1, high=bottom - 1 - top)
        compressed = numutils.needs_histogram_adjustment(counts, low=1, high=bottom - 1 - top)
    for k, (position, height, count) in enumerate(zip(positions, heights, counts)):  # the series' colours, opaque
        if not count:
            continue
        color = series_color(position)[:3] + [255]
        left, right = x0 + (x1 - x0) * k / len(positions), x0 + (x1 - x0) * (k + 1) / len(positions)
        column_top = bottom - 1 - height
        dpg.draw_rectangle((left, column_top), (right, bottom), color=color, fill=color, parent=COLOR_BAR)
    _layout = env(grouping=grouping, groups=values, counts=counts, file_content=ds.file_content, heights=heights, x0=x0, x1=x1, top=top,
                  bottom=bottom, compressed=compressed, ds=ds)
    if _tooltip is not None:
        _tooltip.note = _CLICK_HELP + ("\nHeights are compressed, so that the small ones show." if compressed else "")
    update_glow()


def update_glow() -> None:
    """Redraw the glow over the bar's columns: over each column holding selected records, in the selection's colour, and
    over each holding search results, in theirs, the stronger the larger a share of the column they are. Call when the
    selection or the search results change; `draw` calls it too."""
    for kind in _glow:
        for overlay, _strength in _glow[kind]:
            with guiutils.nonexistent_ok():
                dpg.delete_item(overlay)
        _glow[kind] = []
    if _layout is None:
        return
    boxes = {"selection": getattr(app_state, "selection_data_idxs_box", None),
             "search": getattr(app_state, "search_result_data_idxs_box", None)}
    n = len(_layout.counts)
    for kind, maybe_box in boxes.items():
        data_idxs = unbox(maybe_box) if maybe_box is not None else ()
        if not len(data_idxs):
            continue
        maybe_values = bar_values(_layout.ds, _layout.grouping, data_idxs=data_idxs)
        if maybe_values is None:
            continue
        for k, (marked, shown) in enumerate(zip(maybe_values.counts, _layout.counts)):
            if not marked:
                continue
            share = marked / max(shown, marked)  # a selected record may be grayed, and so not among those shown
            left = _layout.x0 + (_layout.x1 - _layout.x0) * k / n
            right = _layout.x0 + (_layout.x1 - _layout.x0) * (k + 1) / n
            column_top = _layout.bottom - 1 - _layout.heights[k]
            overlay = dpg.draw_rectangle((left, column_top), (right, _layout.bottom), color=(0, 0, 0, 0),
                                         fill=(0, 0, 0, 0), parent=COLOR_BAR)
            _glow[kind].append((overlay, _GLOW_FLOOR + (1.0 - _GLOW_FLOOR) * share))


def pulse(phase: float) -> None:
    """Recolour the glow for animation `phase` in [0, 1]: the search results brightest at 1 and the selection at 0, as
    the plot's own highlights pulse, so that the two read apart where they overlap. Per frame, from the app's pulse."""
    for kind, rgb, x in (("selection", gui_config.plotter_selection_highlight_color, 1.0 - phase),
                         ("search", gui_config.plotter_search_results_highlight_color, phase)):
        for overlay, strength in _glow[kind]:
            alpha = int(_GLOW_ALPHA * strength * (0.25 + 0.75 * x))
            with guiutils.nonexistent_ok():  # the bar may be redrawing on another thread
                dpg.configure_item(overlay, fill=(*rgb[:3], alpha))


def _column_at_mouse() -> int | None:
    """The index of the bar's column under the mouse, or `None`."""
    if _layout is None or not guiutils.is_mouse_on_widget(_COLOR_BAR_GROUP):
        return None
    mouse_x, _mouse_y = dpg.get_mouse_pos(local=False)
    bar_x, _bar_y = guiutils.get_widget_pos(COLOR_BAR)
    x = mouse_x - bar_x
    if not _layout.x0 <= x < _layout.x1:
        return None
    return int((x - _layout.x0) / (_layout.x1 - _layout.x0) * len(_layout.counts))


def hovered() -> tuple[str, int] | None:
    """The column under the mouse as `(grouping, value)`, the value a cluster's number or a year, or `None`."""
    if _hovered is None:
        return None
    return _layout.grouping, _layout.groups[_hovered]


def update_hover() -> bool:
    """Outline the column under the mouse and name it in a tooltip, or clear both. Mouse-move handler.

    Returns whether the mouse is on a column.
    """
    global _hovered, _highlight
    column = _column_at_mouse()
    if column == _hovered:
        return column is not None
    _hovered = column
    if _highlight is not None:
        dpg.delete_item(_highlight)
        _highlight = None
    if column is None:  # off the columns, the tooltip says only how to select
        if _tooltip is not None:
            _tooltip.text = ""
        return False

    n = len(_layout.counts)
    left = _layout.x0 + (_layout.x1 - _layout.x0) * column / n
    right = _layout.x0 + (_layout.x1 - _layout.x0) * (column + 1) / n
    # As tall as the column, from the top of its 1 px base strip up, so that a spike reads apart from its neighbour.
    column_top = _layout.bottom - 1 - _layout.heights[column]
    _highlight = dpg.draw_rectangle((left - 1, column_top - 1), (right + 1, _layout.bottom + 1),
                                    color=(255, 255, 255), thickness=1, parent=COLOR_BAR)

    if _tooltip is not None:
        _tooltip.text = describe_group(_layout.ds, _layout.grouping, _layout.groups[column],
                                       _layout.counts[column], "shown in colour")
    return True


_CLICK_HELP = "Click to select; Shift adds, Ctrl subtracts, Ctrl+Shift intersects."


def describe_group(ds, grouping: str, group: int, count: int, what: str) -> str:
    """One line naming cluster, year or author `group` of `ds`, under `grouping`, with `count` of its records and what
    they are (`what`, such as "shown in colour"), out of the group's whole size, and a cluster's purity or an author's
    paper count: "#10: 16 of 40 records shown in colour, purity 75%", "Joan Q. Bloggs: 12 records shown in colour, of
    14 papers"."""
    if displaystate.groups_are_authors(grouping):
        prolific = ds.prolific_authors
        maybe_focus = ds.author_focus[group] if getattr(ds, "author_focus", None) is not None else None
        return (f"{prolific.names[group]}: {count} record{'s' if count != 1 else ''} {what}, "
                f"of {prolific.counts[group]} paper{'s' if prolific.counts[group] != 1 else ''}"
                + (f", focus {maybe_focus:.2f}" if maybe_focus is not None else ""))
    file_content = ds.file_content
    clusters = displaystate.groups_are_clusters(grouping)
    name = f"#{group}" if clusters else str(group)
    # Out of the group's whole size, so that a reader can see why bars counted under a filter differ from the sizes.
    total = _cluster_sizes(ds).get(group, 0) if clusters else _year_counts(ds).get(group, 0)
    maybe_purity = entry_renderer.format_cluster_purity(file_content, group) if clusters else None
    return (f"{name}: {count} of {total} record{'s' if total != 1 else ''} {what}"
            + (f", {maybe_purity}" if maybe_purity is not None else ""))
