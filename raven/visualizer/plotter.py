"""Plotter: the semantic map / scatterplot at the core of the Visualizer.

Owns dataset loading (from a Raven-visualizer dataset), dataset parsing
and preprocessing (cluster sort, kd-tree, keyword normalization), rendering data
into the DPG scatter plot (one series per cluster, colored via the configured
colormap), plotter-space queries (visible datapoints, datapoints near the mouse
cursor), zoom reset, and lifecycle cleanup of the cluster-colour themes.

The three "highlight" scatter series (`my_mouse_hover_scatter_series`,
`my_selection_scatter_series`, `my_search_results_scatter_series`) are also
created here — they overlay the cluster series, and are consumed by other
subsystems (`annotation`/tooltip, `selection`, search). Only *creation* lives
here; the value updates stay with each consumer.

Module-local state (the list of dynamically-created cluster-colour themes) stays
encapsulated here; external cleanup goes through `clear_cluster_color_themes`.
"""

__all__ = ["GRAYED_SERIES", "GRAYED_COLOR",
           "get_visible_datapoints",
           "get_data_idxs_at_mouse", "get_data_idxs_near",
           "compute_highlight_alpha",
           "brush_outline_points",
           "clear_select_radius_indicator",
           "draw_select_radius_indicator",
           "reset_zoom", "zoom",
           "parse_dataset_file",
           "load_dataset",
           "refresh_series",
           "create_highlight_series",
           "clear_cluster_color_themes"]

import collections
import itertools
import logging
import os
import pickle
import threading
logger = logging.getLogger(__name__)

import numpy as np
import scipy.spatial

import dearpygui.dearpygui as dpg

from unpythonic import call, timer, window
from unpythonic.env import env

from ..common import numutils
from ..common import utils as common_utils
from ..common.text import emphasis
from ..common.gui import utils as guiutils

from . import authors
from . import colorscale
from . import config as visualizer_config
from . import displaystate
from . import entry_renderer
from . import histogram
from . import search
from .app_state import app_state

gui_config = visualizer_config.gui_config

# --------------------------------------------------------------------------------
# Module-local state

#: The tag of the series that draws grayed-out records, and its colour: neutral, and translucent like the others.
GRAYED_SERIES = "my_scatter_series_grayed"  # tag
GRAYED_COLOR = (128, 128, 128, 70)

_cluster_color_themes = []  # DPG theme IDs of the per-cluster scatter-series colour themes; populated by `load_dataset`, consumed by `clear_cluster_color_themes`

# The select-radius brush indicator: the outline drawn around the cursor while selecting, showing how far
# the brush reaches. Redrawing it every frame flickers, so the last position and scale it was drawn at are
# kept, and a frame that would draw the same shape again does nothing.
_select_radius_lock = threading.RLock()
_select_radius_draw_item = None  # DPG ID of the polygon currently on the plot, or `None`
_select_radius_last_pos = None  # plot-space mouse position it was drawn at
_select_radius_last_scale_x = None  # pixels per data unit it was drawn at, x...
_select_radius_last_scale_y = None  # ...and y


# --------------------------------------------------------------------------------
# Plotter-space queries

def get_visible_datapoints(dataset: env | None = None) -> np.ndarray:
    """Return a list of all data points (indices to `sorted_xxx`) currently visible in the plotter, of those that
    can be interacted with (`displaystate.interactable`).

    `dataset`: the dataset to query. Defaults to the live `app_state.dataset`. Pass an explicitly captured
               snapshot to keep the result consistent with other dataset reads in the same operation, so a
               concurrent `open_file` swap can't split them. (This function's own reads are already mutually
               consistent regardless: it dereferences the global exactly once per call.)
    """
    dataset = dataset if dataset is not None else app_state.dataset
    if dataset is None:  # nothing plotted when no dataset loaded
        return common_utils.make_blank_index_array()

    xmin, xmax = dpg.get_axis_limits("axis0")  # in data space  # tag
    ymin, ymax = dpg.get_axis_limits("axis1")  # in data space  # tag

    # fix: accept also data points at the edges of the plotter bounding box
    x_range = xmax - xmin
    y_range = ymax - ymin
    eps = 1e-5

    filtxmin = dataset.sorted_lowdim_data[:, 0] >= xmin - eps * x_range
    filtxmax = dataset.sorted_lowdim_data[:, 0] <= xmax + eps * x_range
    filtx = filtxmin * filtxmax
    filtymin = dataset.sorted_lowdim_data[:, 1] >= ymin - eps * y_range
    filtymax = dataset.sorted_lowdim_data[:, 1] <= ymax + eps * y_range
    filty = filtymin * filtymax
    filt = filtx * filty
    return displaystate.interactable(dataset.sorted_entries, np.where(filt)[0],
                                     grayed_selectable=app_state.grayed_selectable)


def get_data_idxs_at_mouse(dataset: env | None = None) -> np.ndarray:
    """Return a list of data points (indices to `sorted_xxx`) that are currently under the mouse cursor, of those
    that can be interacted with (`displaystate.interactable`), nearest first.

    `dataset`: the dataset to query. Defaults to the live `app_state.dataset`. Background workers pass an
               explicitly captured snapshot, so that a concurrent `open_file` swap can't make this read and
               a later read (of `sorted_lowdim_data`, `sorted_entries`, ...) straddle two different datasets.
    """
    dataset = dataset if dataset is not None else app_state.dataset
    if dataset is None:  # nothing plotted when no dataset loaded
        return common_utils.make_blank_index_array()

    # FIXME: DPG BUG WORKAROUND: when not initialized yet, `get_plot_mouse_pos` returns `[0, 0]`.
    # This happens especially if the mouse cursor starts outside the plot area when the app starts.
    # For many t-SNE plots, there are likely some data points near the origin.
    p = np.array(dpg.get_plot_mouse_pos())
    first_time = (p == np.array([0.0, 0.0])).all()  # exactly zero - unlikely to happen otherwise (since we likely get asymmetric axis limits from t-SNE)
    if first_time:
        return common_utils.make_blank_index_array()
    return get_data_idxs_near(p, dataset=dataset)


def get_data_idxs_near(p, dataset: env | None = None) -> np.ndarray:
    """Like `get_data_idxs_at_mouse`, but for the plot-space point `p` instead of the mouse position.

    The brush reaches `gui_config.selection_brush_radius_pixels` from `p` on screen, at the current zoom.
    """
    dataset = dataset if dataset is not None else app_state.dataset
    if dataset is None:  # nothing plotted when no dataset loaded
        return common_utils.make_blank_index_array()
    pixels_per_data_unit_x, pixels_per_data_unit_y = guiutils.get_pixels_per_plotter_data_unit("plot", "axis0", "axis1")  # tag
    if pixels_per_data_unit_x == 0.0 or pixels_per_data_unit_y == 0.0:
        return common_utils.make_blank_index_array()
    p = np.asarray(p, dtype=float)

    # Find `k` data points nearest to `p`.
    # Since the plot aspect ratio is not necessarily square, we need x/y distances separately to judge the pixel distance.
    # Hence the data space distances the `kdtree` gives us are not meaningful for our purposes.
    data_space_distances, data_idxs = dataset.kdtree.query(p, k=gui_config.datapoints_at_mouse_max_neighbors)  # `data_idxs`: item indices into `sorted_xxx`

    # A dataset with fewer points than the neighbor budget cannot fill the answer, and `query` pads it to
    # length `k` anyway - with the out-of-range index `n`, and an infinite distance to say so. Slicing
    # with those raises, so drop them before we do. Bibliographies of a few dozen entries are ordinary.
    data_idxs = data_idxs[np.isfinite(data_space_distances)]

    # Compute pixel distance, from `p`, of each matched data point.
    deltas = dataset.sorted_lowdim_data[data_idxs, :] - p  # Distances from `p` in data space, tensor of shape [k, 2].
    deltas[:, 0] *= pixels_per_data_unit_x  # pixel distance, x
    deltas[:, 1] *= pixels_per_data_unit_y  # pixel distance, y
    pixel_distance = (deltas[:, 0]**2 + deltas[:, 1]**2)**0.5

    # Filter for data points within the maximum allowed pixel distance (selection brush size).
    filt = (pixel_distance <= gui_config.selection_brush_radius_pixels)

    return displaystate.interactable(dataset.sorted_entries, data_idxs[filt],
                                     grayed_selectable=app_state.grayed_selectable)


def compute_highlight_alpha(x, n_data, n_many):
    """Compute translucency for a plotter highlight, accounting for how data mass changes perceived brightness.

    High alpha per datapoint when there are very few of them; low alpha per datapoint when there are many.
    The point is that a highlighted *set* looks equally bright whether it holds five points or five
    thousand, since a crowd of translucent dots accumulates into an opaque blob without this.

    `x`: float, [0, 1]. The animation control channel. More means brighter.
    `n_data`: int, how many datapoints there are in the set being highlighted.
    `n_many`: int, how many datapoints are so many that the minimum per-datapoint alpha should be used.

    Returns the `alpha` value (int, [0, 255]).

    Drives the pulsating glow on the search-result and selection highlight series; the animation lives
    in `app.py`, and this is the curve it reads.
    """
    # Coefficients for `alpha = a0 + a1 * x`, in the maximally bright and maximally dim cases.
    # These have been manually calibrated (via a coarse eyeball estimate) to give the same
    # perceived brightness for the highlighted set of datapoints regardless of the amount of data.
    a0_bright = 64
    a1_bright = 255 - a0_bright
    a0_dim = 32
    a1_dim = 64
    # Interpolate the coefficients from bright to dim, smoothly, depending on relative data mass.
    relative_data_mass = numutils.clamp(n_data / n_many)  # 0 ... 1, linear clamp
    r = numutils.nonanalytic_smooth_transition(relative_data_mass, m=2.0)  # 0 ... 1, smoothed
    a0 = a0_bright * (1.0 - r) + a0_dim * r
    a1 = a1_bright * (1.0 - r) + a1_dim * r
    # Compute the final alpha using the interpolated coefficients.
    alpha = a0 + int(a1 * x)
    return alpha


# --------------------------------------------------------------------------------
# The select-radius brush indicator

# The 65th point is the 1st again, and that is load-bearing rather than a fencepost slip: `draw_polygon`
# strokes an *open* path, leaving the edge from the last vertex back to the first undrawn, so a list that
# does not close itself comes out with a gap in it. `endpoint=False` would be the tidy-looking change that
# opens one. (Measured 2026-09-08; `investigations/dpg-polygon-closing/`.)
_UNIT_CIRCLE = np.array([(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 65)])  # discrete approximation of the unit apeirogon :P


def brush_outline_points(center, radius_pixels, pixels_per_data_unit_x, pixels_per_data_unit_y):
    """Return the outline of the selection brush, in data space, as a list of `[x, y]`.

    `center`: the brush centre, in data space — the mouse position on the plot.
    `radius_pixels`: the brush radius, on screen.
    `pixels_per_data_unit_x`, `pixels_per_data_unit_y`: the plot's current scale, per axis.

    The brush is a circle *on screen*, which is what a user aims with, so in data space it is an ellipse
    whenever the two axis scales differ — which they generally do, the plot not being square and the two
    axes of a t-SNE map having no reason to share a range. Drawing a data-space circle instead would put
    the outline somewhere other than where the brush actually reaches.

    Both scales must be nonzero; `draw_select_radius_indicator` checks that before calling.
    """
    deltas = np.copy(_UNIT_CIRCLE)
    deltas[:, 0] *= radius_pixels / pixels_per_data_unit_x
    deltas[:, 1] *= radius_pixels / pixels_per_data_unit_y
    return (np.array(center) + deltas).tolist()


def clear_select_radius_indicator():
    """Remove the brush outline from the plot, if one is drawn."""
    global _select_radius_draw_item
    global _select_radius_last_pos
    global _select_radius_last_scale_x
    global _select_radius_last_scale_y
    with _select_radius_lock:
        if _select_radius_draw_item is not None:
            dpg.delete_item(_select_radius_draw_item)
        _select_radius_draw_item = None
        _select_radius_last_pos = None
        _select_radius_last_scale_x = None
        _select_radius_last_scale_y = None


def draw_select_radius_indicator():
    """Draw the brush outline at the current mouse position, unless it is already there."""
    global _select_radius_draw_item
    global _select_radius_last_pos
    global _select_radius_last_scale_x
    global _select_radius_last_scale_y

    # Avoid unnecessary clear/redraw to prevent flickering
    p = dpg.get_plot_mouse_pos()
    pixels_per_data_unit_x, pixels_per_data_unit_y = guiutils.get_pixels_per_plotter_data_unit("plot", "axis0", "axis1")  # tag
    if pixels_per_data_unit_x == 0.0 or pixels_per_data_unit_y == 0.0:  # no dataset open?
        clear_select_radius_indicator()
        return
    same_pos = (_select_radius_last_pos is not None and _select_radius_last_pos == p)
    same_scale_x = (_select_radius_last_scale_x is not None and _select_radius_last_scale_x == pixels_per_data_unit_x)
    same_scale_y = (_select_radius_last_scale_y is not None and _select_radius_last_scale_y == pixels_per_data_unit_y)
    same_zoom = (same_scale_x and same_scale_y)

    with _select_radius_lock:
        _select_radius_last_pos = p
        _select_radius_last_scale_x = pixels_per_data_unit_x
        _select_radius_last_scale_y = pixels_per_data_unit_y

        if not (same_pos and same_zoom):
            clear_select_radius_indicator()  # remove old indicator if any

        # NOTE: To avoid race conditions, we can touch `_select_radius_draw_item` only inside the critical section.
        if (_select_radius_draw_item is not None) and (same_pos and same_zoom):
            return
        points = brush_outline_points(p, gui_config.selection_brush_radius_pixels,
                                      pixels_per_data_unit_x, pixels_per_data_unit_y)
        _select_radius_draw_item = dpg.draw_polygon(points,  # in data space
                                                    color=(255, 255, 255, 255),
                                                    fill=(0, 0, 0, 0),
                                                    parent="plot")  # tag


# --------------------------------------------------------------------------------
# Zoom

def reset_zoom():
    """Reset the plotter's zoom level to show all data."""
    dpg.fit_axis_data("axis0")  # tag
    dpg.fit_axis_data("axis1")  # tag


def zoom(factor: float) -> None:
    """Zoom the plotter by `factor` about the centre of the view: in when above 1, out when below.

    Waits for two frames, so call it from an event callback or a background thread, never from the render loop.
    """
    for axis in ("axis0", "axis1"):  # tag
        lo, hi = dpg.get_axis_limits(axis)
        centre = (lo + hi) / 2
        half = (hi - lo) / 2 / factor
        dpg.set_axis_limits(axis, centre - half, centre + half)
    # `set_axis_limits` also locks the axis there, so the mouse could no longer pan or zoom it. Once the plot has drawn
    # at the new limits it keeps them as its view, and releasing the lock leaves them in place. Two frames is what
    # was measured to hold (2026-12-03).
    for _ in range(2):
        guiutils.split_frame(operation="plotter.zoom: the new axis limits", required=True)
    dpg.set_axis_limits_auto("axis0")  # tag
    dpg.set_axis_limits_auto("axis1")  # tag


# --------------------------------------------------------------------------------
# Dataset loading and rendering

def _read_dataset_file(filename):
    """Load a dataset file. Low-level helper."""
    with open(filename, "rb") as visdata_file:
        data = pickle.load(visdata_file)
    if data["version"] != 1:
        raise NotImplementedError(f"Dataset {filename} has version '{data['version']}', expected '1'. Don't know how to visualize this dataset.")
    return env(**data)


def parse_dataset_file(filename):
    """Parse a dataset file and process it for visualization. Public API.

    Returns a dataset: `unpythonic.env` with the datafile contents, and some preprocessed fields to facilitate visualization.

    The dataset is built into a fresh local `env` and only returned once complete;
    it is never written into `app_state.dataset` here. The caller publishes it with a
    single atomic assignment. This matters because background tasks (e.g. the annotation
    tooltip render worker) read `app_state.dataset` concurrently — exposing a half-built
    env would let them read fields that don't exist yet (`kdtree` is populated last).
    """
    ds = env()
    absolute_filename = common_utils.absolutize_filename(filename)
    ds.filename = filename
    ds.absolute_filename = absolute_filename

    logger.info(f"Reading Raven-visualizer dataset '{filename}' (resolved to '{absolute_filename}')...")
    with timer() as tim:
        ds.file_content = _read_dataset_file(absolute_filename)
    logger.info(f"    Done in {tim.dt:0.6g}s.")

    # In DPG (as of this writing, DPG v2.0), one scatter series has only a single global color.
    #
    # To color the data by cluster ID, we create a separate scatter plot for each cluster.
    # Fortunately, DPG is fast enough that it can render hundreds of scatter plots in realtime.
    #
    # For this we need to sort the data by label (cluster ID).
    #
    # An easy way is to argsort the labels and make a copy of the data, so we get logically contiguous blocks
    # of data for each label. The O(n log(n)) sorting cost upon dataset loading is cheap enough.
    #
    logger.info("Sorting data by cluster...")
    with timer() as tim:  # set up `sorted_xxx`
        ds.sorted_orig_data_idxs = np.argsort(ds.file_content.labels)  # sort by label (cluster ID)
        ds.sorted_labels = ds.file_content.labels[ds.sorted_orig_data_idxs]
        ds.sorted_lowdim_data = ds.file_content.lowdim_data[ds.sorted_orig_data_idxs, :]  # [data_idx, axis], where axis is 0 (x) or 1 (y).
        ds.sorted_entries = [ds.file_content.vis_data[orig_data_idx] for orig_data_idx in ds.sorted_orig_data_idxs]  # the actual data records, extracted from BibTeX (Python list)
        @call
        def _():
            # Compute normalized titles for searching, and insert a reverse lookup for the item's index in `sorted_xxx`.
            displaystate.init(ds.sorted_entries)
            for data_idx, entry in enumerate(ds.sorted_entries):
                entry.data_idx = data_idx  # index to `sorted_xxx`
                entry.normalized_title = common_utils.normalize_search_string(emphasis.strip(entry.title).strip())  # for searching
                entry.normalized_abstract = common_utils.normalize_search_string(emphasis.strip(getattr(entry, "abstract", "") or "").strip())
                search.prepare_authors(entry)
        ds.prolific_authors = authors.find_prolific(ds.sorted_entries, max_authors=visualizer_config.prolific_authors_max,
                                                    min_papers=visualizer_config.prolific_authors_min_papers)
        ds.author_concentration = authors.concentration(ds.sorted_entries)
        maybe_vectors = getattr(ds.file_content, "vectors", None)  # kept by datasets imported since 2026-11-30
        ds.author_focus = (authors.focus(ds.prolific_authors, maybe_vectors[ds.sorted_orig_data_idxs])
                           if maybe_vectors is not None else None)

        # Find contiguous blocks with the same label (cluster ID).
        ds.cluster_id_jump_data_idxs = np.where(np.diff(ds.sorted_labels, prepend=np.nan))[0]  # https://stackoverflow.com/a/65657397
        ds.cluster_id_jump_data_idxs = list(itertools.chain(list(ds.cluster_id_jump_data_idxs), (None,)))  # -> [i0, i1, ..., iN, None] -> used for slices, `None` = end
    logger.info(f"    Done in {tim.dt:0.6g}s.")

    # For mouseover support. We need to manually detect the data points closest to the mouse cursor.
    logger.info("Indexing dataset for nearest-neighbors search...")
    with timer() as tim:
        ds.kdtree = scipy.spatial.cKDTree(data=ds.sorted_lowdim_data)
    logger.info(f"    Done in {tim.dt:0.6g}s.")
    return ds


def _add_series(series_tag: str, theme_tag: str, color, xs=(), ys=()) -> None:
    """A scatter series under the plot's axis, beneath the highlights, with a theme of its own in `color`."""
    # Placed before the first highlight series so that all highlights render on top. See:
    #     https://dearpygui.readthedocs.io/en/latest/reference/dearpygui.html#dearpygui.dearpygui.sample_colormap
    #     https://dearpygui.readthedocs.io/en/latest/documentation/themes.html
    dpg.add_scatter_series(list(xs), list(ys), tag=series_tag, parent="axis1", before="my_mouse_hover_scatter_series")
    with dpg.theme(tag=theme_tag) as theme:
        with dpg.theme_component(dpg.mvScatterSeries):
            dpg.add_theme_color(dpg.mvPlotCol_Line, color, category=dpg.mvThemeCat_Plots)
    dpg.bind_item_theme(series_tag, theme_tag)
    _cluster_color_themes.append(theme)


def load_dataset(ds):
    """Render `ds` (see `parse_dataset_file`) into the plotter's DPG scatter plot.

    Creates one scatter series per cluster, each with its own colour theme sampled from the
    configured colormap. The cluster-colour themes are tracked in a module-local list so that
    `clear_cluster_color_themes` can delete them when a new dataset is loaded.

    IMPORTANT: call `reset_app_state()` in `app.py` just before calling this (to clear old
    data, tasks, and animations, and to reset the selection).
    """
    logger.info(f"Plotting Raven-visualizer dataset '{ds.absolute_filename}'...")
    with timer() as tim:
        # Group data points by label
        datas = []
        for start, end in window(2, ds.cluster_id_jump_data_idxs):  # indices to `sorted_xxx`
            xs = list(ds.sorted_lowdim_data[start:end, 0])
            ys = list(ds.sorted_lowdim_data[start:end, 1])
            label = ds.sorted_labels[start]  # all `ds.sorted_labels[start:end]` are the same
            datas.append((label, xs, ys))

        # A Misc series even for a dataset with no outliers, for the display filters to move records into.
        if not any(label == -1 for label, _, _ in datas):
            datas.insert(0, (-1, [], []))
        ds.series_labels = [label for label, _, _ in datas]  # for `refresh_series`

        # The grayed-out records, in one gray series, created first: series are drawn in the order they sit under
        # the axis, so this one goes beneath everything in colour. Empty until a display filter grays something.
        dpg.add_scatter_series([], [], tag=GRAYED_SERIES, parent="axis1", before="my_mouse_hover_scatter_series")
        with dpg.theme(tag="my_plot_theme_grayed") as grayed_theme:
            with dpg.theme_component(dpg.mvScatterSeries):
                dpg.add_theme_color(dpg.mvPlotCol_Line, GRAYED_COLOR, category=dpg.mvThemeCat_Plots)
        dpg.bind_item_theme(GRAYED_SERIES, grayed_theme)
        _cluster_color_themes.append(grayed_theme)

        max_label = ds.sorted_labels[-1]  # The labels have been sorted in ascending order so the largest one is last.
        for label, xs, ys in datas:
            _add_series(f"my_scatter_series_{label}", f"my_plot_theme_{label}",  # tag
                        colorscale.series_color(colorscale.colormap_position(label, max_label)), xs, ys)

        # For colouring by year, a series per year that has records, empty until the grouping asks for them. A record
        # with no year goes to the Misc series above.
        ds.year_bounds = displaystate.year_bounds(ds.sorted_entries)
        ds.series_years = sorted({year for entry in ds.sorted_entries
                                  if (year := displaystate.year_of(entry)) is not None})
        for year in ds.series_years:
            _add_series(f"my_year_series_{year}", f"my_year_theme_{year}",  # tag
                        colorscale.series_color(colorscale.year_color_position(year, ds.year_bounds)))

        # For each ranked grouping, a series per group, coloured by its rank and empty until the grouping asks for it:
        # per cluster for size and purity, whose groups are the clusters, only the colour differing; per prolific author
        # for the author groupings, by paper count or by name.
        ds.available_groupings = displaystate.available_groupings(ds.sorted_entries,
                                                                  getattr(ds.file_content, "cluster_purities", None),
                                                                  author_focus=ds.author_focus is not None)
        for grouping in _RANKED_GROUPINGS:
            if grouping not in ds.available_groupings:
                continue
            for label in colorscale.ranked_groups(ds, grouping):
                _add_series(_ranked_tag("series", grouping, label), _ranked_tag("theme", grouping, label),
                            colorscale.group_color(ds, grouping, label))

        # `"llm"` clustering's map is constructed rather than computed: one circle per theme, its records around the
        # perimeter (`llmclustering.layout`). So nearness on it means a shared theme, not similar meaning, and it is
        # titled accordingly. Older datasets do not record the method, and were never clustered this way.
        is_theme_map = (getattr(ds.file_content, "clustering_method", None) == "llm")
        map_kind = "Theme map" if is_theme_map else "Semantic map"
        ds.plot_label = f"{map_kind} [{os.path.basename(ds.absolute_filename)}]"
        dpg.set_item_label("plot", ds.plot_label)  # tag

        # Equal aspect for the theme map: drawn at the plot area's own aspect, its circles come out as ellipses, which
        # distract from what the map shows. Every other map keeps filling the plot area.
        dpg.configure_item("plot", equal_aspects=is_theme_map)  # tag

        # The display filters start from showing everything, as `displaystate.init` left the records. The purity
        # readout and its slider need the purity the importer stores, so a dataset without it shows only the rest.
        dpg.set_value("purity_cutoff_slider", 0)  # tag
        cluster_sizes = collections.Counter(entry.cluster_id for entry in ds.sorted_entries if entry.cluster_id >= 0)
        dpg.configure_item("size_cutoff_slider", max_value=max(cluster_sizes.values(), default=1))  # tag
        dpg.set_value("size_cutoff_slider", 0)  # tag
        dpg.set_value("misc_mode_combo", displaystate.GRAYED)  # tag  # the default: Misc beneath the clusters
        # The year filter starts at the dataset's whole span, which is what switching it off means. A dataset with no
        # years at all has nothing to filter by, so its controls are not shown.
        if ds.year_bounds is not None:
            first, last = ds.year_bounds
            for item, value in (("year_from_input", first), ("year_to_input", last)):  # tag
                dpg.configure_item(item, min_value=first, max_value=last, min_clamped=True, max_clamped=True)
                dpg.set_value(item, value)
        dpg.set_value("year_mode_combo", displaystate.GRAYED)  # tag
        app_state.grouping = displaystate.CLUSTER
        dpg.configure_item("color_by_combo", items=list(ds.available_groupings))  # tag
        dpg.set_value("color_by_combo", displaystate.CLUSTER)  # tag
        colorscale.draw(ds)
        histogram.update(only_if_visible=True)  # a dataset opened while it is open
        (dpg.show_item if ds.year_bounds is not None else dpg.hide_item)("year_filter_controls")  # tag
        dpg.disable_item("reset_years_button")  # tag
        dpg.disable_item("reset_misc_cutoff_button")  # tag
        dpg.set_value("grayed_selectable_checkbox", False)  # tag
        app_state.grayed_selectable = False
        dpg.disable_item("grayed_selectable_checkbox")  # tag
        dpg.hide_item("filters_pill")  # tag
        maybe_purity_text = entry_renderer.format_dataset_purity(ds.file_content)
        for item in ("dataset_purity_text", "purity_cutoff_controls"):  # tag
            (dpg.show_item if maybe_purity_text is not None else dpg.hide_item)(item)
        if maybe_purity_text is not None:
            dpg.set_value("dataset_purity_text", maybe_purity_text)  # tag
        maybe_concentration_text = authors.format_concentration(ds.author_concentration, short=True)
        (dpg.show_item if maybe_concentration_text is not None else dpg.hide_item)("author_concentration_text")  # tag
        separator = "· " if maybe_purity_text is not None else ""  # one readout: "Purity 56% · 3,767 authors, ..."
        dpg.set_value("author_concentration_text", f"{separator}{maybe_concentration_text or ''}")  # tag
        dpg.show_item("display_filters_group")  # tag
        # The fit covers every series, the hover highlight's too, which a mouse move during the load may have
        # filled from the previous dataset; empty it so that the zoom fits this dataset alone.
        dpg.set_value("my_mouse_hover_scatter_series", [[], []])  # tag
        reset_zoom()
    logger.info(f"    Done in {tim.dt:0.6g}s.")


# The groupings that rank their groups, each with a series per group (`_ranked_tag`).
_RANKED_GROUPINGS = (displaystate.SIZE, displaystate.PURITY, displaystate.AUTHORS_BY_NAME, displaystate.AUTHORS_BY_PAPERS,
                     displaystate.AUTHORS_BY_FOCUS)
_TAG_SLUGS = {displaystate.AUTHORS_BY_PAPERS: "author_papers", displaystate.AUTHORS_BY_NAME: "author_name",
              displaystate.AUTHORS_BY_FOCUS: "author_focus"}


def _ranked_tag(kind: str, grouping: str, label: int) -> str:
    """The DPG tag of a ranked grouping's series or theme (`kind`) for group `label`: "my_size_series_7". The author
    groupings' names hold spaces and an en dash, so they go by a slug."""
    return f"my_{_TAG_SLUGS.get(grouping, grouping)}_{kind}_{label}"  # tag


def refresh_series(ds) -> None:
    """Refill the scatter series of `ds` from each record's `current_label_id` and `visibility` (see
    `raven.visualizer.displaystate`), and put what is not in full colour into the plot's title.

    The series are the ones `load_dataset` made: one per label the importer found, plus Misc, one per year, one per
    group for each ranking (per cluster for size and purity, per prolific author for the author
    groupings), plus one gray series for the grayed records. Which of them are filled is
    decided by `app_state.grouping` (`displaystate.group_of`); Misc serves every grouping. A series whose group no shown record currently has is
    emptied, and hidden records are in none. The records' order, and so every `data_idx`, is untouched.
    """
    def points(idxs):
        if not idxs:
            return [[], []]
        return [list(ds.sorted_lowdim_data[idxs, 0]), list(ds.sorted_lowdim_data[idxs, 1])]

    grouping = app_state.grouping
    groups = displaystate.points_by_label(ds.sorted_entries, grouping=grouping)
    for label in ds.series_labels:
        in_use = grouping == displaystate.CLUSTER or label == -1
        dpg.set_value(f"my_scatter_series_{label}", points(groups.get(label, []) if in_use else []))  # tag
    for year in ds.series_years:
        in_use = grouping == displaystate.YEAR
        dpg.set_value(f"my_year_series_{year}", points(groups.get(year, []) if in_use else []))  # tag
    for ranking in _RANKED_GROUPINGS:
        if ranking not in ds.available_groupings:
            continue
        for label in colorscale.ranked_groups(ds, ranking):
            in_use = grouping == ranking
            dpg.set_value(_ranked_tag("series", ranking, label), points(groups.get(label, []) if in_use else []))
    dpg.set_value(GRAYED_SERIES, points(displaystate.points_with_visibility(ds.sorted_entries, displaystate.GRAYED)))
    maybe_summary = displaystate.summary(ds.sorted_entries)
    dpg.set_item_label("plot", ds.plot_label + (f" [{maybe_summary}]" if maybe_summary else ""))  # tag
    colorscale.draw(ds)  # its columns count what is shown
    histogram.update(only_if_visible=True)  # and so do its bars


# --------------------------------------------------------------------------------
# Highlight scatter series (overlay layers, consumed by selection / annotation / search)

def create_highlight_series():
    """Create the special scatterplot data series used for highlighting datapoints in the plotter.

    Called at initial GUI setup and after clearing old data (in `reset_app_state`).
    """
    # Data items hovered over. Data points to be filled in by mouse move handler.
    series_tag = "my_mouse_hover_scatter_series"
    dpg.add_scatter_series([], [], tag=series_tag, parent="axis1")
    dpg.bind_item_theme(series_tag, "my_selection_theme")  # tag

    # Data items currently selected. Data points to be filled in by selection handler.
    series_tag = "my_selection_scatter_series"
    dpg.add_scatter_series([], [], tag=series_tag, parent="axis1")
    dpg.bind_item_theme(series_tag, "my_selection_datapoints_theme")  # tag

    # Data items matching the current search. Data points to be filled in by search handler.
    series_tag = "my_search_results_scatter_series"
    dpg.add_scatter_series([], [], tag=series_tag, parent="axis1")
    dpg.bind_item_theme(series_tag, "my_search_results_theme")  # tag


# --------------------------------------------------------------------------------
# Lifecycle helpers

def clear_cluster_color_themes():
    """Delete all DPG themes we created for per-cluster scatter-series colouring.

    Called by `app.reset_app_state` when loading a new dataset.
    """
    for theme in _cluster_color_themes:
        dpg.delete_item(theme)
    _cluster_color_themes.clear()
