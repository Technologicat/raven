"""The histogram window: records per cluster or per year, as the colour bar shows them, drawn large enough to print.

The same counts and colours as the colour bar beside the *Colour by* selector (`colorscale.bar_values`), on one of
three height scales: linear, logarithmic, or adaptive, the histogram adjustment of Ward Larson, Rushmeier and Piatko
(1997), which gives the small bars room without flattening the large ones. Drawn with matplotlib, so a figure saves to
PNG, PDF or SVG.

The figure itself is built by `build_figure`, which needs no GUI; the rest is the window, its controls, its
background render, and saving.
"""

__all__ = ["SCALES", "build_figure", "fit_trend",
           "get_scale", "set_scale", "cycle_scale", "set_labels", "get_labels", "add_scale_control", "add_label_controls",
           "paper_count_categories", "bar_records",
           "update", "on_mouse_released", "on_window_resized", "in_lower_plot", "points_at", "records_at", "bar_at", "update_hover", "add_tooltip", "points_at_mouse", "records_at_mouse", "bar_at_mouse", "bars_between", "begin_drag", "is_dragging", "update_drag", "end_drag",
           "texture_size", "toggle_window",
           "handle_key",
           "SAVE_SIZES", "get_save_size", "set_save_size", "cycle_save_size", "add_save_size_control",
           "show_save_dialog", "save_callback", "save_to_file", "is_save_dialog_visible",
           "clear_tasks"]

import logging
logger = logging.getLogger(__name__)

import collections
import math
import pathlib

import numpy as np

import dearpygui.dearpygui as dpg

import matplotlib.colors
import matplotlib.ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.scale import FuncScale
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter

from unpythonic import sym, unbox
from unpythonic.env import env as envcls

from ..common import bgtask
from ..common import numutils
from ..common.gui import animation as gui_animation
from ..common.gui import resizableimage
from ..common.gui import utils as guiutils

from . import colorscale
from . import config as visualizer_config
from . import displaystate
from . import entry_renderer
from .app_state import app_state

gui_config = visualizer_config.gui_config

#: The height scales, in the order Shift+F12 cycles them.
SCALES = ("adaptive", "log", "linear")

_TICK_FONT_SIZE = 8.0  # points
_AXIS_TITLES = {displaystate.YEAR: "Year", displaystate.CLUSTER: "Cluster",
                displaystate.SIZE: "Cluster, by size", displaystate.PURITY: "Cluster, by purity",
                displaystate.AUTHORS_BY_PAPERS: "Author, by papers", displaystate.AUTHORS_BY_NAME: "Author, by name",
                displaystate.AUTHORS_BY_FOCUS: "Author, by focus"}
_LABEL_GAP = 4.0  # points, between the axis and a label sitting at its tick
_LEADER_GAP = 14.0  # points, between the axis and a label moved off its tick, leaving room for the leader
_LINE = 1.25  # a label's height, in font sizes, the least distance between two labels
_MIN_CAPTION_FONT_SIZE = 4.0  # points; still legible in a printed vector figure
_SHORTEST_BAR = 8.0  # points: the height of the smallest positive count, on the adaptive and log scales
_GRID_ALPHA = 0.18  # the gridlines' opacity, in the text colour: there to read by, not to be seen first
_SCATTER_HEIGHT_RATIOS = (1, 1)  # the bars' plot against the one below them, when there is one
_SCATTER_POINT_SIZE = 12.0  # points squared, as matplotlib's `scatter` takes it
_SCATTER_RING_SIZE = 40.0  # points squared: the ring around a cluster the selection reaches
_BOX_JITTER = 0.4  # how far a point may sit from its box's centre line, sideways, as a share of the space between boxes
_POINT_HOVER_RADIUS = 6.0  # pixels: how near the mouse a point of the plot below the bars must be to be named
_POINT_HOVER_MAX = 5  # how many points under the mouse the tooltip names
_GRAYED_POINT_COLOR = (0.5, 0.5, 0.5, 70 / 255)  # a grayed-out cluster's point, as the map grays out a record


# --------------------------------------------------------------------------------
# The figure

def build_figure(counts, colors, *, values, grouping: str, scale: str = "adaptive",
                 tallest: int = 0, unreadable: bool = False, captions: list[str] | None = None,
                 title: str = "", background="white", empty_message: str = "Nothing to show",
                 quantity: str = "Records", unit: str = "", ymax: float | None = None,
                 scatter: envcls | None = None, xlabel: str | None = None, trend: str | None = None,
                 figsize: tuple[float, float] = (8.0, 3.5), dpi: float = 100.0) -> Figure:
    """A bar chart of `counts`, one bar per year or cluster in `values`, for display or for saving.

    `counts`: each bar's height, records unless `quantity` says otherwise. Where none is positive, the axes are drawn
        without bars, with `empty_message` on them.
    `colors`: each bar's colour, as matplotlib takes one (RGB in [0, 1], say).
    `values`: the year or the cluster of each bar, in order. Consecutive numbers, as years and clusters by number
        are, make a numeric axis; any other order, a ranking, gets each bar labelled with its value.
    `grouping`: one of `displaystate.GROUPINGS`, which names the horizontal axis unless `xlabel` does.
    `scale`: one of `SCALES`.
    `tallest`: label this many of the tallest bars with their counts.
    `unreadable`: label the bars whose counts cannot be read off the axis, as many as fit (`numutils.data_labels`).
    `captions`: per bar, a caption to write under it in place of its number, such as a cluster's leading theme.
        The figure grows taller by the longest caption, so that they fit under the axes.
    `title`: written above the axes.
    `xlabel`: the horizontal axis's title, in place of the one `grouping` gives.
    `trend`: "time" or "rank" to draw a fitted trend through the bars (`fit_trend`), as a dashed curve with its
        statistics: a straight line on the linear scale, and on the others the fit of the logarithm, an exponential
        by time or a power law by rank, drawn through whatever the scale is. `None` for none.
    `background`: the figure's background, as matplotlib takes a colour. The text, the axes and the ticks take the
        colour `colorscale.foreground_for` gives for it.
    `quantity`, `unit`: what the heights are, naming the vertical axis, and a suffix for the numbers on it ("%").
    `ymax`: the top of the vertical axis, such as 100 for a percentage; the tallest bar if not given.
    `scatter`: if given, a second plot below the bars, such as the clusters' purity against their size:
        `env(xs, ys, colors, selected, title, xlabel, ylabel, ylim, percent, hlines, vlines)`. The first four are per point,
        `selected` saying whether the selection reaches it; `percent` writes the vertical axis in percent; `hlines` and
        `vlines` are dashed lines across, at those values, such as cutoffs. With `kind="boxes"` it is a box plot over
        categories instead, with the points over the boxes (`_draw_boxes`).
    `figsize`, `dpi`: the figure's size in inches, and its pixels per inch on screen or in a PNG.

    Labels that crowd each other move off their ticks, with a leader line back (`numutils.spread_labels`).
    """
    if scale not in SCALES:
        raise ValueError(f"build_figure: `scale` must be one of {SCALES}, got {scale!r}.")
    counts = np.asarray(counts, dtype=float)
    values = list(values)
    consecutive = values == list(range(values[0], values[0] + len(values))) if values else True
    xs = np.asarray(values, dtype=float) if consecutive else np.arange(len(values), dtype=float)
    if captions is None and not consecutive:  # a ranking: each bar names its cluster
        captions = [str(value) for value in values]
    vmax = float(counts.max())
    top = float(ymax) if ymax is not None else vmax
    # The values labels may name, at the labels' resolution: two bars printing as the same number share one label.
    # Counts are whole already; a percentage is not.
    data_values = sorted({float(round(v)) for v in counts if round(v) > 0})
    labelled_vmax = float(round(vmax))
    tallest_values = data_values[-tallest:] if tallest > 0 else []

    foreground = colorscale.foreground_for(background)
    fig = Figure(figsize=figsize, dpi=dpi, facecolor=background)
    FigureCanvasAgg(fig)
    if scatter is not None:
        grid = fig.add_gridspec(2, 1, height_ratios=_SCATTER_HEIGHT_RATIOS)
        ax = fig.add_subplot(grid[0], facecolor=background)  # first, so that `fig.axes[0]` is the bars'
        _draw_scatter(fig.add_subplot(grid[1], facecolor=background), scatter, foreground)
    else:
        ax = fig.add_subplot(1, 1, 1, facecolor=background)
    ax.bar(xs, counts, width=0.8, color=colors)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    if captions is not None:
        # Small enough that neighbouring captions do not overlap: a line of text per bar, the axes taking roughly
        # the width of the figure. Down to a floor, past which they overlap rather than vanish.
        bar_pitch_pt = 0.85 * figsize[0] * 72.0 / len(counts)
        caption_size = max(_MIN_CAPTION_FONT_SIZE, min(_TICK_FONT_SIZE, bar_pitch_pt / _LINE))
        ax.set_xticks(xs, captions, rotation=90, fontsize=caption_size)
        fig.canvas.draw()
        caption_height = max(label.get_window_extent().height for label in ax.get_xticklabels()) / dpi
        figsize = (figsize[0], figsize[1] + caption_height)
        fig.set_size_inches(*figsize)
    else:
        # As many ticks as their labels have room for: a year is four digits, and wants about twice that in width.
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=max(2, int(0.85 * figsize[0] * 72.0 / (8 * _TICK_FONT_SIZE)))))
        ax.tick_params(axis="x", labelsize=_TICK_FONT_SIZE)
    ax.set_xlabel(xlabel if xlabel is not None else _AXIS_TITLES.get(grouping, "Cluster"), fontsize=_TICK_FONT_SIZE + 1)
    if title:
        ax.set_title(title, fontsize=_TICK_FONT_SIZE + 1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(foreground)
    ax.tick_params(colors=foreground, which="both")
    for text in (ax.xaxis.label, ax.title):
        text.set_color(foreground)
    # Faint lines across at the vertical axis's ticks, behind the bars, to read a height off. None down: each bar
    # stands on its own value already.
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=foreground, alpha=_GRID_ALPHA, linewidth=0.5)

    def label_axis(axes_height_pt: float) -> None:
        """The height scale, its ticks and their labels, for axes `axes_height_pt` points tall."""
        for text in list(ax.texts):  # the previous pass's labels
            text.remove()
        # The scale's heights are in points, from the shortest bar, the smallest count's, to the axes' height.
        low, high = _SHORTEST_BAR, axes_height_pt
        if scale == "linear":
            forward, inverse = numutils.linear_scale([*counts, top], high=high)
        elif scale == "log":
            forward, inverse = numutils.log_scale(counts, low=low, high=high)
        else:
            forward, inverse = numutils.histogram_adjustment(counts, low=low, high=high)
        ax.set_yscale(FuncScale(ax, (forward, inverse)))
        ax.set_ylim(0, top)

        # The ticks: round numbers on a scale of its own, decades and their fractions on the others.
        spacing = _LINE * _TICK_FONT_SIZE / axes_height_pt

        def position(value):
            return float(forward(value)) / high
        if scale == "linear":
            ticks = [float(t) for t in MaxNLocator(nbins=6, integer=True).tick_values(0, top) if 0 <= t <= top]
            ticks = sorted(set(ticks) | {labelled_vmax} | set(tallest_values))
        else:
            ticks = numutils.decade_ticks(position, data_values[0], vmax, spacing=spacing,
                                          include=(0.0, labelled_vmax, *tallest_values), resolution=1.0)
        unreadable_values = (numutils.data_labels(position, data_values, ticks, spacing=spacing,
                                                  low=-spacing / 2, high=1 + spacing / 2) if unreadable else [])
        ticks = sorted(set(ticks) | set(unreadable_values))
        any_moved = _draw_tick_labels(ax, ticks, position, spacing, axes_height_pt, unit=unit,
                                      marked={labelled_vmax, *tallest_values, *unreadable_values})
        for text in ax.texts:
            text.set_color(foreground)
        widest = max(len(f"{t:.0f}{unit}") for t in ticks)
        ax.set_ylabel(quantity, color=foreground, fontsize=_TICK_FONT_SIZE + 1,
                      labelpad=(_LEADER_GAP if any_moved else _LABEL_GAP) + 0.6 * _TICK_FONT_SIZE * widest)

    if not data_values:  # no scale to build: empty axes, saying why
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(quantity, color=foreground, fontsize=_TICK_FONT_SIZE + 1)
        ax.text(0.5, 0.5, empty_message, transform=ax.transAxes, ha="center", va="center", color=foreground,
                fontsize=_TICK_FONT_SIZE + 2)
        fig.tight_layout()
        return fig

    # The labels' spacing, as a fraction of the axis, depends on the axes' height, which `tight_layout` sets only once
    # it has seen the labels. So: label at the height the figure starts with, lay out, and label again at the height
    # the layout chose; the second layout then changes the height by a fraction of a point.
    for _pass in range(2):
        label_axis(ax.get_position().height * figsize[1] * 72.0)
        fig.tight_layout()
    if trend is not None:
        _draw_trend(ax, xs, counts, kind=trend, log=scale != "linear", foreground=foreground)
    return fig


def fit_trend(xs, counts, *, kind: str, log: bool) -> envcls | None:
    """A least-squares trend through the bars `counts` at `xs`, for `build_figure`'s `trend`; or `None` if fewer than
    two bars can take part.

    `kind`: "time", the bars being years at `xs`; or "rank", the bars being a ranking, first at `xs[0]`.
    `log`: fit the logarithm of the counts, leaving out the zeros: by time an exponential, growth at a constant rate;
    by rank a power law, the count against the rank on log-log axes, which Zipf's law is. Otherwise a straight line.

    Returns `env(model, label, span)`: `model` maps an array of `xs` to the fitted counts, `span` is the first and the
    last `xs` that took part in the fit, and `label` gives the trend, for
    time the years fitted, and on a second line its R² in the space it was fitted in (the log counts, for a log fit), and its RMS error in
    records over every bar, which is what compares a straight line with a log fit.
    """
    xs = np.asarray(xs, dtype=float)
    counts = np.asarray(counts, dtype=float)
    ranks = xs - xs[0] + 1.0  # the first bar is rank 1
    keep = counts > 0 if log else np.ones_like(counts, dtype=bool)
    if keep.sum() < 2:
        return None
    t = (np.log(ranks) if kind == "rank" else xs)[keep] if log else xs[keep]
    y = np.log(counts[keep]) if log else counts[keep]
    slope, intercept = np.polyfit(t, y, 1)

    # R² only where the fit is linear least squares, which is in the space it was fitted in: there it is the share of
    # the variance explained. A log fit judged on the counts has no such reading, so fits are compared by RMS error.
    spread = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum((y - (slope * t + intercept)) ** 2) / spread if spread > 0 else 1.0
    fitted = (float(xs[keep][0]), float(xs[keep][-1]))
    span = f", {int(fitted[0])}–{int(fitted[1])}" if kind == "time" else ""

    def rms_error(model) -> str:
        rms = float(np.sqrt(np.mean((counts - model(xs)) ** 2)))
        return f"RMS error {rms:.0f} {'record' if round(rms) == 1 else 'records'}"  # plural
    if not log:
        unit = "per year" if kind == "time" else "per rank"

        def line(x):
            return slope * np.asarray(x, dtype=float) + intercept
        return envcls(model=line, span=fitted,
                      label=f"Linear trend: {slope:+.3g} records {unit}{span}\nR² = {r2:.2f}, {rms_error(line)}")
    if kind == "rank":
        def model(x):
            return np.exp(intercept) * (np.asarray(x, dtype=float) - xs[0] + 1.0) ** slope
        trend = f"Power law: count ∝ rank^{slope:.2f}"
    else:
        def model(x):
            return np.exp(slope * np.asarray(x, dtype=float) + intercept)
        doubling = (f"doubling in {np.log(2) / slope:.1f} years" if slope > 0 else
                    f"halving in {np.log(2) / -slope:.1f} years" if slope < 0 else "constant")
        trend = f"Exponential trend: {np.expm1(slope):+.1%} per year ({doubling}){span}"
    return envcls(model=model, span=fitted, label=f"{trend}\nR² = {r2:.2f} on log counts, {rms_error(model)}")


def _draw_trend(ax, xs, counts, *, kind: str, log: bool, foreground) -> None:
    """A fitted trend through the bars on `ax` (`fit_trend`), dashed, with its statistics in a corner the bars leave
    free: upper left for time, where growth puts the tall bars at the right, and upper right for a ranking."""
    maybe_fit = fit_trend(xs, counts, kind=kind, log=log)
    if maybe_fit is None:
        return
    curve_xs = np.linspace(*maybe_fit.span, 200)  # over the bars the fit was made from, without extrapolating
    curve_ys = maybe_fit.model(curve_xs)
    if log:
        # The log and adaptive scales are logarithmic only from the smallest bar up; below it they run linearly to zero
        # in a stub a few points tall, where the curve would flatten into a shape that is the scale's, not the fit's.
        positive = np.asarray(counts, dtype=float)
        curve_ys = np.where(curve_ys >= positive[positive > 0].min(), curve_ys, np.nan)
    ax.plot(curve_xs, curve_ys, color=foreground, alpha=0.75, linewidth=1.0, linestyle="--", zorder=3)
    left = kind == "time"
    ax.text(0.01 if left else 0.99, 0.97, maybe_fit.label, transform=ax.transAxes, ha="left" if left else "right",
            va="top", color=foreground, fontsize=_TICK_FONT_SIZE)


def _plotted_points(scatter: envcls) -> list[tuple[float, float, int]]:
    """The points the plot below the bars draws, as `(x, y, index)` in its data coordinates, `index` into the
    scatter's per-point lists: on a box plot each nudged sideways by its jitter. A point whose value is `None` is not
    drawn, nor, on the logarithmic axis, one at a count of zero."""
    if getattr(scatter, "kind", "scatter") == "boxes":
        return [(x + _BOX_JITTER * jitter, y, k) for k, (x, y, jitter) in enumerate(zip(scatter.xs, scatter.ys, scatter.jitter))
                if y is not None]
    return [(x, y, k) for k, (x, y) in enumerate(zip(scatter.xs, scatter.ys)) if y is not None and x > 0]


def _draw_points(ax, scatter: envcls, foreground) -> list[float]:
    """Draw the points of the plot below the bars on `ax`, ringing the selected ones. Returns their horizontal
    coordinates."""
    points = _plotted_points(scatter)
    if not points:
        return []
    xs = [x for x, _y, _k in points]
    ys = [y for _x, y, _k in points]
    ax.scatter(xs, ys, s=_SCATTER_POINT_SIZE, c=[scatter.colors[k] for _x, _y, k in points], edgecolors="none", zorder=3)
    ringed = [(x, y) for x, y, k in points if scatter.selected[k]]
    if ringed:
        ax.scatter(*zip(*ringed), s=_SCATTER_RING_SIZE, facecolors="none", edgecolors=[foreground],
                   linewidths=0.75, zorder=3)
    return xs


def _draw_scatter(ax, scatter: envcls, foreground) -> None:
    """The scatter below the bars, on `ax`: a point per group, ringed where the selection reaches it, with any cutoffs
    as dashed lines. See `build_figure`.

    A group whose value is `None` (a cluster of one has no purity) has no point. The horizontal axis is logarithmic,
    counts running from a few to thousands.
    """
    if getattr(scatter, "kind", "scatter") == "boxes":
        _draw_boxes(ax, scatter, foreground)
        return
    xs = _draw_points(ax, scatter, foreground)
    if xs:
        ax.set_xscale("log")
        _label_log_axis(ax.xaxis, min(xs), max(xs))
    ax.set_ylim(*scatter.ylim)
    for y in scatter.hlines:
        ax.axhline(y, color=foreground, alpha=0.6, linewidth=0.75, linestyle="--")
    for x in scatter.vlines:
        ax.axvline(x, color=foreground, alpha=0.6, linewidth=0.75, linestyle="--")
    _label_scatter(ax, scatter, foreground)
    if scatter.percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.tick_params(colors=foreground, which="both", labelsize=_TICK_FONT_SIZE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(foreground)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color=foreground, alpha=_GRID_ALPHA, linewidth=0.5)


def _draw_boxes(ax, scatter: envcls, foreground) -> None:
    """A box per category on `ax`, of the values in it, with each point drawn over its box, jittered sideways. See
    `build_figure`, whose `scatter` this draws when its `kind` is "boxes": then its `xs` are category indices into its
    `categories`, the labels, and its `jitter` each point's sideways offset in [-0.5, 0.5).
    """
    by_category = [[] for _ in scatter.categories]
    for x, y in zip(scatter.xs, scatter.ys):
        if y is not None:
            by_category[x].append(y)
    positions = [k for k, values in enumerate(by_category) if values]
    if positions:
        line = dict(color=foreground, linewidth=0.75)
        ax.boxplot([by_category[k] for k in positions], positions=positions, widths=0.6, showfliers=False,
                   boxprops=line, whiskerprops=line, capprops=line, medianprops=dict(color=foreground, linewidth=1.25))
    _draw_points(ax, scatter, foreground)
    ax.set_xticks(range(len(scatter.categories)), scatter.categories)
    ax.set_xlim(-0.6, len(scatter.categories) - 0.4)
    ax.set_ylim(*scatter.ylim)
    _label_scatter(ax, scatter, foreground)
    ax.tick_params(colors=foreground, which="both", labelsize=_TICK_FONT_SIZE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(foreground)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=foreground, alpha=_GRID_ALPHA, linewidth=0.5)


def _label_scatter(ax, scatter: envcls, foreground) -> None:
    """The plot below the bars' title, which says what it covers, and its axis labels."""
    if getattr(scatter, "title", ""):
        ax.set_title(scatter.title, color=foreground, fontsize=_TICK_FONT_SIZE + 1)
    ax.set_xlabel(scatter.xlabel, color=foreground, fontsize=_TICK_FONT_SIZE + 1)
    ax.set_ylabel(scatter.ylabel, color=foreground, fontsize=_TICK_FONT_SIZE + 1)


def _label_log_axis(axis, lo: float, hi: float) -> None:
    """Label the logarithmic `axis`, whose data run from `lo` to `hi`: in powers of ten where they span two decades or
    more, matplotlib's default; in plain numbers otherwise, where powers of ten would read as 3×10⁰.

    Under one decade every tick is labelled; under two, those at 1, 2 and 5 times a power of ten, so that they do not
    crowd.
    """
    if hi / lo >= 100:
        return
    keep = None if hi / lo < 10 else {1, 2, 5}

    def label(value, _position):
        if value <= 0:
            return ""
        mantissa = round(value / 10 ** math.floor(math.log10(value)))
        return f"{value:g}" if keep is None or mantissa in keep else ""
    formatter = matplotlib.ticker.FuncFormatter(label)
    axis.set_major_formatter(formatter)
    axis.set_minor_formatter(formatter)


def _draw_tick_labels(ax, ticks, position, spacing, axes_height_pt, *, marked, unit: str = "") -> bool:
    """Tick marks at `ticks`, and their labels spread so that none crowds another, with a leader to a moved one.

    `marked`: tick values that are bars' heights rather than round numbers, written in bold.
    `unit`: a suffix for each label, such as "%".

    Returns whether any label was moved onto a leader.
    """
    any_moved = False
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(NullFormatter())
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.tick_params(axis="y", length=3)
    wanted = np.array([position(t) for t in ticks])
    placed = numutils.spread_labels(wanted, spacing=spacing, low=-spacing / 2, high=1 + spacing / 2)
    for value, y, label_y in zip(ticks, wanted, placed):
        moved = abs(label_y - y) > 0.3 * spacing  # a nudge of a few points reads as the tick's own label
        any_moved = any_moved or moved
        gap = _LEADER_GAP if moved else _LABEL_GAP
        ax.annotate(f"{value:.0f}{unit}", xy=(0, y), xycoords="axes fraction",
                    xytext=(-gap, (label_y - y) * axes_height_pt), textcoords="offset points",
                    ha="right", va="center", fontsize=_TICK_FONT_SIZE, annotation_clip=False,
                    fontweight="bold" if value in marked else "normal",
                    arrowprops=(dict(arrowstyle="-", color="0.45", lw=0.6, shrinkA=1, shrinkB=0) if moved else None))
    return any_moved


def _render_rgba(fig: Figure) -> np.ndarray:
    """`fig` as an RGBA array, `[h, w, 4]`, in [0, 1]."""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba(), dtype=np.float32) / 255.0


# --------------------------------------------------------------------------------
# Settings

_scale = "adaptive"
_tallest = True  # label the tallest bars, `gui_config.histogram_tallest_labelled` of them
_unreadable = True  # label the bars that cannot be read off the axis
_themes = False  # write each cluster's leading theme under its bar
_scatter = True  # plot the clusters' purity against their size, below the bars
_trend = False  # fit a trend through the bars, where their order means something (`_TREND_KINDS`)
_coauthors = False  # by author, count a selected paper for each prolific author on it, not only for its author group

#: The groupings whose bars a trend can be fitted through, and what their order is: the years in time, or a ranking.
_TREND_KINDS = {displaystate.YEAR: "time", displaystate.SIZE: "rank", displaystate.AUTHORS_BY_PAPERS: "rank"}


def get_scale() -> str:
    """The height scale, one of `SCALES`."""
    return _scale


def set_scale(scale: str) -> None:
    """Set the height scale, one of `SCALES`, and redraw if the window is open."""
    global _scale
    if scale not in SCALES:
        raise ValueError(f"set_scale: `scale` must be one of {SCALES}, got {scale!r}.")
    _scale = scale
    if dpg.does_item_exist("histogram_scale_radio"):  # tag  # not built yet, or in a test without the window
        dpg.set_value("histogram_scale_radio", scale.capitalize())  # tag
    update(only_if_visible=True)


colorscale.on_figure_background_change(lambda: update(only_if_visible=True))  # redraw on the new background


def cycle_scale() -> None:
    """Switch to the next height scale."""
    set_scale(SCALES[(SCALES.index(_scale) + 1) % len(SCALES)])


def set_labels(*, tallest: bool | None = None, unreadable: bool | None = None, themes: bool | None = None,
               scatter: bool | None = None, trend: bool | None = None, coauthors: bool | None = None) -> None:
    """Choose what gets labelled, and what is drawn besides the bars, and redraw if the window is open. An argument
    left out keeps its setting.

    `tallest`: the tallest bars' counts. `unreadable`: the counts that cannot be read off the axis. `themes`: each
    cluster's leading theme under its bar, beside its number, when grouping by cluster. `scatter`: the clusters' purity
    against their size, below the bars, when the groups are the clusters. `trend`: a fitted trend through the bars,
    when colouring by year, size or author (papers). `coauthors`: colouring by author, each bar counts every selected
    paper the author is on, rather than the papers of their author group.
    """
    global _tallest, _unreadable, _themes, _scatter, _trend, _coauthors
    if tallest is not None:
        _tallest = tallest
    if unreadable is not None:
        _unreadable = unreadable
    if themes is not None:
        _themes = themes
    if scatter is not None:
        _scatter = scatter
    if trend is not None:
        _trend = trend
    if coauthors is not None:
        _coauthors = coauthors
    for tag, value in (("histogram_tallest_checkbox", _tallest), ("histogram_unreadable_checkbox", _unreadable),  # tag
                       ("histogram_themes_checkbox", _themes), ("histogram_scatter_checkbox", _scatter),  # tag
                       ("histogram_trend_checkbox", _trend), ("histogram_coauthors_checkbox", _coauthors)):  # tag
        if dpg.does_item_exist(tag):  # not built yet, or in a test without the window
            dpg.set_value(tag, value)
    update(only_if_visible=True)


def get_labels() -> dict[str, bool]:
    """What gets labelled, as `set_labels` takes it."""
    return {"tallest": _tallest, "unreadable": _unreadable, "themes": _themes, "scatter": _scatter, "trend": _trend,
            "coauthors": _coauthors}


def add_scale_control() -> None:
    """The window's height scale control, with its tooltip. Call inside the window's toolbar."""
    dpg.add_radio_button(items=[s.capitalize() for s in SCALES], default_value=_scale.capitalize(), horizontal=True,
                         tag="histogram_scale_radio", callback=lambda sender, app_data: set_scale(app_data.lower()))
    dpg.add_text("The height scale [Shift+F12: next mode]\n"
                 "\n"
                 "Adaptive gives the small bars room without flattening the large ones. Log puts the height linear in the\n"
                 "logarithm of the count, and linear makes it proportional to the count.",
                 parent=dpg.add_tooltip("histogram_scale_radio"))  # tag


def add_label_controls() -> None:
    """The window's controls for what gets labelled and drawn besides the bars, with their tooltips. Call inside the
    window's toolbar."""
    dpg.add_checkbox(label="Tallest", default_value=_tallest, tag="histogram_tallest_checkbox",
                     callback=lambda sender, app_data: set_labels(tallest=app_data))
    dpg.add_checkbox(label="Between ticks", default_value=_unreadable, tag="histogram_unreadable_checkbox",
                     callback=lambda sender, app_data: set_labels(unreadable=app_data))
    dpg.add_checkbox(label="Themes", default_value=_themes, tag="histogram_themes_checkbox",
                     callback=lambda sender, app_data: set_labels(themes=app_data))
    dpg.add_checkbox(label="Trend", default_value=_trend, tag="histogram_trend_checkbox",
                     callback=lambda sender, app_data: set_labels(trend=app_data))
    dpg.bind_item_theme("histogram_trend_checkbox", "disablable_widget_theme")  # tag
    dpg.add_checkbox(label="Each coauthor", default_value=_coauthors, tag="histogram_coauthors_checkbox",
                     callback=lambda sender, app_data: set_labels(coauthors=app_data))
    dpg.bind_item_theme("histogram_coauthors_checkbox", "disablable_widget_theme")  # tag
    dpg.add_checkbox(label="Dataset analysis", default_value=_scatter, tag="histogram_scatter_checkbox",
                     callback=lambda sender, app_data: set_labels(scatter=app_data))
    for widget, caption in (
            ("histogram_tallest_checkbox",  # tag
             f"Write the counts of the {gui_config.histogram_tallest_labelled} tallest bars on the axis [Ctrl+1]"),
            ("histogram_unreadable_checkbox",  # tag
             "Write the counts that cannot be read off the axis, as many as fit [Ctrl+2]"),
            ("histogram_themes_checkbox",  # tag
             "Write each cluster's leading theme under its bar, when colouring by cluster [Ctrl+3]"),
            ("histogram_trend_checkbox",  # tag
             "Fit a trend through the bars, with its statistics [Ctrl+4]\n"
             "\n"
             "A straight line on the linear scale; on the log scale an exponential by year, or a power law by rank\n"
             "(Zipf's law is one). On the adaptive scale, the log scale's fit, drawn through it. When colouring by\n"
             "year, size or author (papers).\n"
             "\n"
             "By year, the fit covers the years shown: narrow the year filter to leave out an incomplete last year."),
            ("histogram_coauthors_checkbox",  # tag
             "Count each selected paper for every prolific author on it [Ctrl+5]\n"
             "\n"
             "When colouring by author, as publication metrics often do. The bars then add up to more than the\n"
             "selection, and clicking a bar selects every paper of that author.\n"
             "\n"
             "Off, each paper counts once, for its author group: the most prolific author among its authors. The\n"
             "bars then add up to the selection, and clicking a bar selects that author's group."),
            ("histogram_scatter_checkbox",  # tag
             "Plot a dataset analysis below the bars [Ctrl+6]\n"
             "\n"
             "Each cluster's purity against its size, with the cutoffs, when colouring by cluster, size or purity;\n"
             "or each author's focus against their papers, when colouring by author.")):
        dpg.add_text(caption, parent=dpg.add_tooltip(widget))


# --------------------------------------------------------------------------------
# Rendering

_task_manager = None  # bgtask.TaskManager, created on the first `update` (needs `app_state.bg`)
# Where the shown figure's bars are, for finding the one under the mouse: `env(grouping, groups, counts, file_content,
# lefts, rights, top, bottom)`, the counts being the selected records', in the image's pixels, each bar widened to the middle of the gap beside it; `None` while no bars are shown.
_bars = None


def _get_task_manager():
    global _task_manager
    if _task_manager is None:
        _task_manager = bgtask.TaskManager(name="histogram_update", mode="sequential", executor=app_state.bg)
    return _task_manager


def _cluster_caption(file_content, cluster_id: int) -> str:
    """Cluster `cluster_id`'s leading theme, or its leading quoted phrase where it has no theme."""
    lines = entry_renderer.format_cluster_keywords(file_content, cluster_id, n=1, themes_only=True)
    if lines and lines[0][0] is not None:
        return lines[0][1]
    keywords = file_content.vis_keywords_by_cluster[cluster_id] if cluster_id < len(file_content.vis_keywords_by_cluster) else []
    return keywords[0] if len(keywords) else ""


def _figure_for(ds, *, dpi: float, figsize: tuple[float, float]):
    """The figure for `ds` as the app shows it now, `figsize` inches, as `env(fig, grouping, groups)`, the groups being
    the bars' cluster numbers or years; or `None` where there is nothing to draw."""
    grouping = app_state.grouping
    maybe_year_range = app_state.chosen_year_range() if grouping == displaystate.YEAR else None
    maybe_values = colorscale.bar_values(ds, grouping, data_idxs=unbox(app_state.selection_data_idxs_box),
                                         year_range=maybe_year_range)
    if maybe_values is None:
        return None
    maybe_xlabel = None
    if grouping == displaystate.SIZE and app_state.chosen_year_range() is not None:
        # With some years filtered out, the clusters' sizes are not what the reader sees: the bars go by their own
        # counts, the records in the years shown, largest first, ties in the global order. Each keeps its colour.
        order = sorted(range(len(maybe_values.groups)), key=lambda k: -maybe_values.counts[k])  # stable: ties keep their rank
        maybe_values = envcls(groups=[maybe_values.groups[k] for k in order],
                              positions=[maybe_values.positions[k] for k in order],
                              counts=[maybe_values.counts[k] for k in order])
        maybe_xlabel = "Cluster, by records in the years shown"
    # The figure's own part of the colormap, for its background, which for a figure to print is likely light.
    colormap_range = colorscale.colormap_range_for(colorscale.figure_background_color())
    colors = [[c / 255 for c in colorscale.series_color(p, colormap_range=colormap_range)[:3]]
              for p in maybe_values.positions]
    captions = None
    if _themes and displaystate.groups_are_clusters(grouping):
        captions = [f"{value} {_cluster_caption(ds.file_content, value)}".strip() for value in maybe_values.groups]
    elif displaystate.groups_are_authors(grouping):  # an author's group number means nothing to a reader; the name does
        captions = [ds.prolific_authors.names[value] for value in maybe_values.groups]
    title = pathlib.Path(ds.filename).stem if getattr(ds, "filename", None) else ""
    # Each plot says what it covers: the bars count the selection, and the plot below them shows the whole dataset.
    heights, scale, quantity, unit, ymax = maybe_values.counts, _scale, "Selected records", "", None
    if _coauthors and displaystate.groups_are_authors(grouping):
        heights = [len(records) for records in _coauthor_records(ds, maybe_values.groups)]
        quantity = "Selected, per coauthor"
    if grouping == displaystate.PURITY:
        # Each cluster the selection reaches, at its purity, in percent, on a linear axis: the other scales compress a
        # wide range of counts, which a percentage does not have.
        purities = ds.file_content.cluster_purities
        heights = [100 * purities[cluster_id] if count and cluster_id < len(purities) and purities[cluster_id] is not None
                   else 0.0
                   for cluster_id, count in zip(maybe_values.groups, maybe_values.counts)]
        scale, quantity, unit, ymax = "linear", "Purity", "%", 100.0
    maybe_scatter = _scatter_for(ds, grouping, colormap_range)
    fig = build_figure(heights, colors, values=maybe_values.groups, grouping=grouping, scale=scale,
                       scatter=maybe_scatter, xlabel=maybe_xlabel,
                       trend=_TREND_KINDS.get(grouping) if _trend else None,
                       tallest=gui_config.histogram_tallest_labelled if _tallest else 0, unreadable=_unreadable,
                       captions=captions, title=title, background=colorscale.figure_background_color(),
                       empty_message="No records selected", quantity=quantity, unit=unit, ymax=ymax,
                       figsize=figsize, dpi=dpi)
    # What a bar's tooltip says is selected: the coauthor counts when they are what the bars show.
    shown_counts = heights if _coauthors and displaystate.groups_are_authors(grouping) else maybe_values.counts
    return envcls(fig=fig, grouping=grouping, groups=list(maybe_values.groups), counts=list(shown_counts),
                  file_content=ds.file_content, ds=ds, scatter=maybe_scatter)


def _scatter_for(ds, grouping: str, colormap_range) -> envcls | None:
    """The scatter below the bars for `ds` under `grouping`, for `build_figure`: the clusters' purity against their
    size, or the prolific authors' focus against their papers; or `None` where there is none to draw (by year, or a
    dataset that records no purities, or no focus)."""
    if not _scatter:
        return None
    if displaystate.groups_are_clusters(grouping):
        return _cluster_scatter(ds, grouping, colormap_range)
    if displaystate.groups_are_authors(grouping):
        return _author_scatter(ds, grouping, colormap_range)
    return None


def _color_of(position: float, colormap_range) -> list[float]:
    return [c / 255 for c in colorscale.series_color(position, colormap_range=colormap_range)[:3]]


def _shown_positions(ds, grouping: str) -> dict[int, float]:
    """Each group shown in colour under `grouping`, and its place on the colormap."""
    maybe_shown = colorscale.bar_values(ds, grouping)
    if maybe_shown is None:
        return {}
    return {group: position for group, position, count in zip(maybe_shown.groups, maybe_shown.positions, maybe_shown.counts)
            if count}


def _describe_cluster(ds, cluster_id: int, size: int, selected_count: int) -> str:
    """One line naming cluster `cluster_id` of `ds`, for the plot below the bars: its leading theme, its size and purity,
    and how many of its records are selected."""
    name = f"#{cluster_id} {_cluster_caption(ds.file_content, cluster_id)}".strip()
    maybe_purity = entry_renderer.format_cluster_purity(ds.file_content, cluster_id)
    return (f"{name}: {size} record{'s' if size != 1 else ''}" + (f", {maybe_purity}" if maybe_purity else "")
            + f"; {selected_count} selected")


def _cluster_scatter(ds, grouping: str, colormap_range) -> envcls | None:
    maybe_purities = getattr(ds.file_content, "cluster_purities", None)
    if not maybe_purities:
        return None
    sizes = displaystate.cluster_sizes(ds.sorted_entries)
    # Each cluster in the colour it has on the map. One the cutoffs have moved to Misc goes as the Misc filter shows
    # Misc: in Misc's colour, grayed out, or not at all.
    shown = _shown_positions(ds, grouping)
    misc_mode = dpg.get_value("misc_mode_combo") if dpg.does_item_exist("misc_mode_combo") else displaystate.SHOWN  # tag
    if misc_mode == displaystate.SHOWN:
        misc_color = _color_of(colorscale.colormap_position(-1, int(ds.sorted_labels[-1])), colormap_range)
    else:
        misc_color = _GRAYED_POINT_COLOR
    cluster_ids = [cid for cid in sorted(sizes) if cid in shown or misc_mode != displaystate.HIDDEN]
    # The ring goes by the importer's cluster, as the size does: a selected record in a cluster moved to Misc is still in it.
    selected_counts = collections.Counter(ds.sorted_entries[i].cluster_id for i in unbox(app_state.selection_data_idxs_box))
    selected = set(selected_counts)
    purities = [maybe_purities[cid] if cid < len(maybe_purities) else None for cid in cluster_ids]
    members = collections.defaultdict(list)  # each cluster's records, the importer's cluster, as a click on its point selects
    for data_idx, entry in enumerate(ds.sorted_entries):
        members[entry.cluster_id].append(data_idx)
    min_purity = _slider_value("purity_cutoff_slider") / 100  # tag
    min_size = _slider_value("size_cutoff_slider")  # tag
    return envcls(xs=[sizes[cid] for cid in cluster_ids],
                  ys=[100 * purity if purity is not None else None for purity in purities],
                  colors=[_color_of(shown[cid], colormap_range) if cid in shown else misc_color for cid in cluster_ids],
                  selected=[cid in selected for cid in cluster_ids],
                  descriptions=[_describe_cluster(ds, cid, sizes[cid], selected_counts[cid]) for cid in cluster_ids],
                  records=[members[cid] for cid in cluster_ids],
                  title="All clusters", xlabel="Cluster size (records)", ylabel="Purity", ylim=(0.0, 100.0), percent=True,
                  hlines=[100 * min_purity] if min_purity > 0 else [], vlines=[min_size] if min_size > 1 else [])


def _author_scatter(ds, grouping: str, colormap_range) -> envcls | None:
    maybe_focus = getattr(ds, "author_focus", None)
    prolific = getattr(ds, "prolific_authors", None)
    if maybe_focus is None or prolific is None:
        return None
    shown = _shown_positions(ds, grouping)  # each author in the colour they have on the map
    groups = sorted(shown)
    selected_counts = collections.Counter(displaystate.group_of(ds.sorted_entries[i], grouping)
                                          for i in unbox(app_state.selection_data_idxs_box))
    selected = set(selected_counts)
    ys = [maybe_focus[g] for g in groups]
    lowest = min((y for y in ys if y is not None), default=0.0)
    papers = [prolific.counts[g] for g in groups]
    categories, category_of = paper_count_categories(papers)
    return envcls(kind="boxes", categories=categories, xs=[category_of(n) for n in papers], ys=ys,
                  colors=[_color_of(shown[g], colormap_range) for g in groups],
                  selected=[g in selected for g in groups],
                  jitter=[_jitter(g) for g in groups],
                  descriptions=[colorscale.describe_group(ds, grouping, g, selected_counts[g], "selected") for g in groups],
                  records=[list(prolific.papers[g]) for g in groups],  # every record they are on, as a click selects
                  title="All prolific authors", xlabel="Author's papers", ylabel="Focus", ylim=(min(0.0, lowest), 1.0), percent=False,
                  hlines=[], vlines=[])


def paper_count_categories(counts, *, max_categories: int = 10):
    """The categories a box plot over paper `counts` goes by, as `(labels, category_of)`, `category_of` taking a count
    to its category's index.

    A category per distinct count where there are at most `max_categories` of them. Otherwise bins between 1, 2 and 5
    times the powers of ten, each labelled with the counts it holds, "5–9", where one per count would leave most of
    the categories with a single author in them.
    """
    distinct = sorted(set(counts))
    if len(distinct) <= max_categories:
        index = {n: k for k, n in enumerate(distinct)}
        return [str(n) for n in distinct], index.__getitem__
    lo, hi = distinct[0], distinct[-1]
    edges = []  # each bin's first count; the bin runs to just below the next edge
    magnitude = 1
    while magnitude <= hi:
        for mantissa in (1, 2, 5):
            edge = mantissa * magnitude
            if edge <= hi:
                edges.append(edge)
        magnitude *= 10
    edges = [lo] + [edge for edge in edges if edge > lo]  # the first bin starts at the smallest count
    occupied = sorted({max(k for k, edge in enumerate(edges) if edge <= n) for n in counts})
    labels = []
    for k in occupied:
        first = edges[k]
        last = min(edges[k + 1] - 1, hi) if k + 1 < len(edges) else hi
        labels.append(f"{first}–{last}" if last > first else str(first))
    index = {k: j for j, k in enumerate(occupied)}
    return labels, lambda n: index[max(k for k, edge in enumerate(edges) if edge <= n)]


def _jitter(group: int) -> float:
    """A point's sideways offset in its box, in [-0.5, 0.5): fixed per author, so it stays put across redraws."""
    return ((group * 2654435761) % 1000) / 1000 - 0.5


def _slider_value(slider: str) -> int:
    """The value of the app's cutoff `slider` (a DPG tag), or 0 where it does not exist, as in a test."""
    return dpg.get_value(slider) if dpg.does_item_exist(slider) else 0


def _coauthor_records(ds, groups) -> list[list[int]]:
    """For each prolific author in `groups`, the selected records they are on, as indices into `sorted_xxx`."""
    selected = set(int(i) for i in unbox(app_state.selection_data_idxs_box))
    return [sorted(selected.intersection(ds.prolific_authors.papers[g])) for g in groups]


def bar_records(grouping: str, groups) -> list[int] | None:
    """The records the bars of `groups` count, when they count other than their groups' members: by author, with each
    coauthor counted, every record those authors are on. `None` otherwise, a bar then standing for its group, which is
    what a click on it selects."""
    ds = app_state.dataset
    if ds is None or not (_coauthors and displaystate.groups_are_authors(grouping)):
        return None
    return sorted({idx for g in groups for idx in ds.prolific_authors.papers[g]})


def update(*, only_if_visible: bool = False) -> None:
    """Draw the histogram for what the app shows now, and show the window. Task submitter.

    `only_if_visible`: redraw only if the window is open; for following changes to the display.
    """
    if only_if_visible and not (dpg.does_item_exist("histogram_window") and dpg.is_item_visible("histogram_window")):  # tag
        return
    if dpg.does_item_exist("histogram_trend_checkbox"):  # tag  # a trend is offered where the bars' order means something
        (dpg.enable_item if app_state.grouping in _TREND_KINDS else dpg.disable_item)("histogram_trend_checkbox")  # tag
    if dpg.does_item_exist("histogram_coauthors_checkbox"):  # tag
        (dpg.enable_item if displaystate.groups_are_authors(app_state.grouping)
         else dpg.disable_item)("histogram_coauthors_checkbox")  # tag
    task = bgtask.ManagedTask(category="raven_visualizer_histogram_render", entrypoint=_render_worker,
                              running_poll_interval=0.1, pending_wait_duration=0.1)
    _get_task_manager().submit(task, envcls(wait=False))


_MIN_IMAGE_SIZE = (320, 160)  # pixels; a smaller figure has no room for its axes
_image = None  # the window's `ResizableImage`, made on first use, as the window is built after this module loads


def _get_image() -> resizableimage.ResizableImage:
    global _image
    if _image is None:
        _image = resizableimage.ResizableImage(window="histogram_window", image="histogram_image",  # tag
                                               texture="histogram_texture", texture_registry="app_textures",  # tag
                                               default_size=texture_size(), min_size=_MIN_IMAGE_SIZE)
    return _image


def _shown_figsize() -> tuple[float, float]:
    """The figure's size in inches as the window shows it: its image at the display resolution."""
    w, h = _get_image().available_size()
    return w / gui_config.histogram_display_dpi, h / gui_config.histogram_display_dpi


_resized = False  # the window has been resized since the mouse was last released


def on_mouse_released() -> None:
    """When a mouse button is released: if that ended a resize of the window, keep the window inside the viewport.
    Callback of the app's mouse release handler."""
    global _resized
    if _resized:
        _resized = False
        _get_image().keep_window_in_viewport()


def on_window_resized() -> None:
    """When the window is resized: stretch the figure shown to the new size at once, then draw it again at that size,
    if it changed. Callback of its resize handler."""
    global _resized
    image = _get_image()
    _resized = True
    if image.margins_known and image.available_size() != image.display_size:
        image.set_display_size(image.available_size())  # stretched at once, then drawn again at that size
        update(only_if_visible=True)


def _render_worker(*, task_env) -> None:
    if task_env.cancelled:
        return
    ds = app_state.dataset  # captured once: a dataset opened meanwhile swaps it
    w, h = _get_image().available_size()
    # The figure's own background where the figure does not reach: a figure grown taller for its captions is drawn
    # smaller, leaving a margin, and a dataset with nothing to draw leaves the whole image.
    image = np.empty([h, w, 4], dtype=np.float32)
    image[:, :] = (*matplotlib.colors.to_rgb(colorscale.figure_background_color()), 1.0)
    maybe_figure = (_figure_for(ds, dpi=gui_config.histogram_display_dpi,
                                figsize=(w / gui_config.histogram_display_dpi, h / gui_config.histogram_display_dpi))
                    if ds is not None else None)
    if task_env.cancelled:
        return
    bars = points = None
    if maybe_figure is not None:
        fig = maybe_figure.fig
        # A figure grown taller for its captions is drawn smaller, to fit the window's image, whose size is fixed.
        fig_w, fig_h = fig.get_size_inches()
        fig.set_dpi(min(gui_config.histogram_display_dpi, w / fig_w, h / fig_h))
        rgba = _render_rgba(fig)
        rh, rw = min(h, rgba.shape[0]), min(w, rgba.shape[1])
        image[:rh, :rw] = rgba[:rh, :rw]
        bars = _bar_extents(fig, rgba.shape[0], maybe_figure.grouping, maybe_figure.groups)
        if bars is not None:
            bars.counts, bars.file_content, bars.ds = maybe_figure.counts, maybe_figure.file_content, maybe_figure.ds
        points = _point_extents(fig, rgba.shape[0], maybe_figure.scatter)
    global _bars, _points, _hovered
    _get_image().show(image)
    _bars = bars
    _points = points
    # The counts under the mouse may have changed, the selection being what is counted: name the bar afresh.
    _hovered = _NOT_SET_UP
    update_hover()
    dpg.show_item("histogram_window")  # tag
    _get_image().measure_margins()
    logger.debug(f"_render_worker: {task_env.task_name}: histogram drawn ({_scale}, {w} × {h}).")


def _bar_extents(fig: Figure, image_height: int, grouping: str, groups: list[int]):
    """Where `fig`'s bars are in its rendered image, for `bar_at`; or `None` if it has no bars. `fig` must have been
    drawn, at the resolution of the image."""
    if not fig.axes or not fig.axes[0].patches:
        return None
    ax = fig.axes[0]
    extents = [patch.get_window_extent() for patch in ax.patches]  # in display pixels, from the bottom
    xs = [(e.x0, e.x1) for e in extents]
    # A bar's clickable column reaches halfway across the gap to each neighbour, so a thin bar is no harder to hit
    # than a wide one; the outermost reach as far out as they do in.
    mids = [(x1 + x0n) / 2 for (_x0, x1), (x0n, _x1n) in zip(xs, xs[1:])]
    lefts = [xs[0][0] - (mids[0] - xs[0][1] if mids else 0.0), *mids]
    rights = [*mids, xs[-1][1] + (xs[-1][0] - mids[-1] if mids else 0.0)]
    axes_box = ax.get_window_extent()
    return envcls(grouping=grouping, groups=groups, lefts=lefts, rights=rights,
                  top=image_height - axes_box.y1, bottom=image_height - axes_box.y0)


def _point_extents(fig: Figure, image_height: int, maybe_scatter: envcls | None):
    """Where the plot below `fig`'s bars, and its points, are in its rendered image, for `points_at`, `records_at` and
    `in_lower_plot`: `env(xy, descriptions, records, box)`, `xy` an array of `[x, y]` and `box` the plot's `(left,
    top, right, bottom)`, in pixels from the image's top left; or `None` if it has no such plot. `fig` must have been drawn, at the
    resolution of the image."""
    if maybe_scatter is None or len(fig.axes) < 2:
        return None
    ax = fig.axes[1]
    points = _plotted_points(maybe_scatter)
    display = ax.transData.transform([(x, y) for x, y, _k in points]) if points else np.zeros((0, 2))  # from the bottom
    display[:, 1] = image_height - display[:, 1]
    extent = ax.get_window_extent()
    return envcls(xy=display, descriptions=[maybe_scatter.descriptions[k] for _x, _y, k in points],
                  records=[maybe_scatter.records[k] for _x, _y, k in points],
                  box=(extent.x0, image_height - extent.y1, extent.x1, image_height - extent.y0))


def in_lower_plot(x: float, y: float) -> bool:
    """Whether `(x, y)` of the histogram's image, in pixels from its top left, is on the plot below the bars."""
    points = _points
    if points is None:
        return False
    left, top, right, bottom = points.box
    return left <= x <= right and top <= y <= bottom


def points_at(x: float, y: float) -> list[str]:
    """The descriptions of the points of the plot below the bars within reach of `(x, y)` in the histogram's image, in
    pixels from its top left, nearest first; empty if there are none, or no such plot."""
    points = _points  # captured once: a redraw replaces it
    if points is None:
        return []
    if not len(points.xy):
        return []
    distances = np.hypot(points.xy[:, 0] - x, points.xy[:, 1] - y)
    near = np.flatnonzero(distances <= _POINT_HOVER_RADIUS)
    return [points.descriptions[k] for k in near[np.argsort(distances[near])]]


def records_at(x: float, y: float) -> list[int] | None:
    """The records of the points of the plot below the bars within reach of `(x, y)` in the histogram's image, in
    pixels from its top left, the points `points_at` names: each a cluster's records, or every record an author is
    on, together, as sorted indices into `sorted_xxx`; or `None` if no point is within reach."""
    points = _points
    if points is None or not len(points.xy):
        return None
    distances = np.hypot(points.xy[:, 0] - x, points.xy[:, 1] - y)
    near = np.flatnonzero(distances <= _POINT_HOVER_RADIUS)
    if not len(near):
        return None
    return sorted(set().union(*(points.records[k] for k in near)))


def bar_at(x: float, y: float) -> tuple[str, int] | None:
    """The bar whose column holds the point `(x, y)` of the histogram's image, in pixels from its top left, as
    `(grouping, value)`, the value a cluster's number or a year; or `None`."""
    bars = _bars  # captured once: a redraw replaces it
    if bars is None or not bars.top <= y <= bars.bottom:
        return None
    for group, left, right in zip(bars.groups, bars.lefts, bars.rights):
        if left <= x < right:
            return bars.grouping, group
    return None


# What the tooltip was last set up for: the bar under the mouse, as `(grouping, value)`; the points under it, as
# `("points", (description, ...))`; `_BELOW_BARS` for below the bars with no point under the mouse; `None` for anywhere
# else. `_NOT_SET_UP`, at startup and after a redraw, makes the next mouse move set the tooltip up whatever is
# under the mouse: being none of the others, it cannot be mistaken for no change.
_BELOW_BARS = sym("below_bars")
_NOT_SET_UP = sym("not_set_up")
_hovered = _NOT_SET_UP
_points = None  # where the shown figure's lower plot has its points, as `_point_extents` gives it, or `None`


def update_hover() -> bool:
    """Name the bar under the mouse in a tooltip, as the colour bar does its columns, or the points of the plot below
    the bars, or hide it. Mouse-move handler.

    Returns whether the mouse is on a bar or a point.
    """
    global _hovered
    maybe_bar = bar_at_mouse() if not is_dragging() else None
    maybe_points = points_at_mouse() if maybe_bar is None and not is_dragging() else []
    if maybe_bar is not None:
        hovered = maybe_bar
    elif maybe_points:
        hovered = ("points", tuple(maybe_points))
    elif _mouse_below_bars():
        hovered = _BELOW_BARS
    else:
        hovered = None
    if hovered == _hovered:
        return hovered is not None and hovered is not _BELOW_BARS
    _hovered = hovered
    bars = _bars
    if maybe_points:
        dpg.show_item("histogram_bar_tooltip")  # tag
        shown = maybe_points[:_POINT_HOVER_MAX]
        more = len(maybe_points) - len(shown)
        text = "\n".join(shown) + (f"\n+{more} more {'point' if more == 1 else 'points'}" if more else "")  # plural
        dpg.set_value("histogram_tooltip_text", text)  # tag
        dpg.show_item("histogram_tooltip_text")  # tag
        dpg.set_value("histogram_tooltip_hint", _HINT_CLICK)  # tag  # as under a bar, how to select, but not by dragging
        dpg.show_item("histogram_tooltip_hint")  # tag
        return True
    if hovered is _BELOW_BARS:
        # Below the bars, how to select the points, if there is a plot of them; dragging across bars is no business of
        # this part. With no plot there, there is nothing to click.
        if _points is None:
            dpg.hide_item("histogram_bar_tooltip")  # tag
            return False
        dpg.set_value("histogram_tooltip_hint", _HINT_CLICK)  # tag
        dpg.show_item("histogram_bar_tooltip")  # tag
        dpg.show_item("histogram_tooltip_hint")  # tag
        dpg.hide_item("histogram_tooltip_text")  # tag
        return False
    dpg.set_value("histogram_tooltip_hint", _HINT_BARS)  # tag
    dpg.show_item("histogram_bar_tooltip")  # tag
    dpg.show_item("histogram_tooltip_hint")  # tag
    if maybe_bar is None or bars is None:
        dpg.hide_item("histogram_tooltip_text")  # tag  # off the bars, the tooltip says only how to select
        return False
    grouping, group = maybe_bar
    count = bars.counts[bars.groups.index(group)]
    dpg.set_value("histogram_tooltip_text",  # tag
                  colorscale.describe_group(bars.ds, grouping, group, count, "selected"))
    dpg.show_item("histogram_tooltip_text")  # tag
    return True


_HINT_CLICK = "Click to select; Shift adds, Ctrl subtracts, Ctrl+Shift intersects."
_HINT_BARS = _HINT_CLICK + "\nDrag across bars to select them all."


def add_tooltip() -> None:
    """The tooltip naming the bar under the mouse, on the window's image. An ImGui tooltip rather than a window, as the
    colour bar's is: a window falls behind the histogram's window when that is clicked, where a tooltip draws above
    every window, and takes no input, so a click still reaches the bar."""
    # Explicit parents rather than `with`: DPG's container stack is one process-wide global.
    tooltip = dpg.add_tooltip("histogram_image", tag="histogram_bar_tooltip")  # tag
    dpg.add_text("", tag="histogram_tooltip_text", parent=tooltip, show=False)  # shown once there is a bar to name
    dpg.add_text(_HINT_BARS, color=guiutils.DIM_TEXT_COLOR, parent=tooltip,
                 tag="histogram_tooltip_hint")
    # Even margins. `WindowPadding` is the same above and below, while the font's ascender adds space above the first
    # line and nothing below the last: 11 px above the capitals against 7 below the baseline, measured. An empty item at
    # the end adds the 4 of `ItemSpacing` below, which evens them. (A theme on the tooltip cutting its `WindowPadding`
    # was tried, and measured to change nothing.)
    dpg.add_spacer(height=0, parent=tooltip)


def _mouse_in_lower_plot() -> bool:
    if not (dpg.does_item_exist("histogram_image") and guiutils.is_mouse_on_widget("histogram_image")):  # tag
        return False
    mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
    image_x, image_y = guiutils.get_widget_pos("histogram_image")  # tag
    return in_lower_plot(mouse_x - image_x, mouse_y - image_y)


def points_at_mouse() -> list[str]:
    """The points under the mouse, as `points_at` gives them; empty also while the window is closed."""
    if not (dpg.does_item_exist("histogram_image") and dpg.is_item_visible("histogram_image")  # tag
            and guiutils.is_mouse_on_widget("histogram_image")):  # tag
        return []
    mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
    image_x, image_y = guiutils.get_widget_pos("histogram_image")  # tag
    return points_at(mouse_x - image_x, mouse_y - image_y)


def records_at_mouse() -> list[int] | None:
    """The records of the point under the mouse, as `records_at` gives them; `None` also while the window is closed."""
    if not (dpg.does_item_exist("histogram_image") and dpg.is_item_visible("histogram_image")  # tag
            and guiutils.is_mouse_on_widget("histogram_image")):  # tag
        return None
    mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
    image_x, image_y = guiutils.get_widget_pos("histogram_image")  # tag
    return records_at(mouse_x - image_x, mouse_y - image_y)


def bar_at_mouse() -> tuple[str, int] | None:
    """The bar under the mouse, as `bar_at` gives it, or `None`; also `None` while the window is closed."""
    if not (dpg.does_item_exist("histogram_image") and dpg.is_item_visible("histogram_image")  # tag
            and guiutils.is_mouse_on_widget("histogram_image")):  # tag
        return None
    mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
    image_x, image_y = guiutils.get_widget_pos("histogram_image")  # tag
    return bar_at(mouse_x - image_x, mouse_y - image_y)


def bars_between(x0: float, x1: float) -> tuple[str, list[int]] | None:
    """The bars whose columns meet the span from `x0` to `x1` of the histogram's image, in pixels from its left, in
    either order, as `(grouping, [value, ...])`; or `None` if no bar does, or none are shown."""
    bars = _bars
    if bars is None:
        return None
    lo, hi = min(x0, x1), max(x0, x1)
    groups = [group for group, left, right in zip(bars.groups, bars.lefts, bars.rights) if left < hi and lo < right]
    return (bars.grouping, groups) if groups else None


# A drag across the bars, from a press on the image to the release: `env(start_x, x, drawlist)`, `x` in the image's
# pixels; `None` while no drag is under way. The preview is drawn on a viewport drawlist, above the image, which covers
# any drawlist inside its window; it exists only for the drag, as a viewport drawlist draws over everything.
_drag = None
_DRAG_THRESHOLD = 4  # pixels; a press moving less than this is a click


def _mouse_below_bars() -> bool:
    """Whether the mouse is on the window's image, below the bars' axes."""
    bars = _bars  # captured once: a redraw replaces it
    if bars is None or not (dpg.does_item_exist("histogram_image") and guiutils.is_mouse_on_widget("histogram_image")):  # tag
        return False
    _mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
    _image_x, image_y = guiutils.get_widget_pos("histogram_image")  # tag
    return mouse_y - image_y > bars.bottom


def _mouse_image_x() -> float:
    mouse_x, _mouse_y = dpg.get_mouse_pos(local=False)
    image_x, _image_y = guiutils.get_widget_pos("histogram_image")  # tag
    return mouse_x - image_x


def begin_drag() -> None:
    """Start a drag across the bars, at the mouse. Click handler of the window's image."""
    global _drag
    end_drag()
    if _bars is None or _mouse_in_lower_plot():  # a drag across the bars starts on them, not on the plot below
        return
    x = _mouse_image_x()
    _drag = envcls(start_x=x, x=x, drawlist=None)


def is_dragging() -> bool:
    """Whether a drag across the bars is under way."""
    return _drag is not None


def update_drag() -> None:
    """Follow the mouse with the drag's preview: a translucent band over the bars it covers. Mouse-move handler."""
    drag, bars = _drag, _bars
    if drag is None or bars is None:
        return
    drag.x = _mouse_image_x()
    if abs(drag.x - drag.start_x) < _DRAG_THRESHOLD:
        return
    if drag.drawlist is None:
        drag.drawlist = dpg.add_viewport_drawlist(front=True)
    dpg.delete_item(drag.drawlist, children_only=True)
    image_x, image_y = guiutils.get_widget_pos("histogram_image")  # tag
    lo, hi = sorted((drag.start_x, drag.x))
    lo, hi = max(lo, bars.lefts[0]), min(hi, bars.rights[-1])  # the band stays over the bars
    rgb = gui_config.plotter_selection_highlight_color[:3]
    dpg.draw_rectangle((image_x + lo, image_y + bars.top), (image_x + hi, image_y + bars.bottom),
                       color=(*rgb, 160), fill=(*rgb, 48), parent=drag.drawlist)


def end_drag():
    """End a drag across the bars, removing its preview. Returns the bars it covered, as `bars_between` gives them, or
    `None` where nothing was dragged across, the press having been a click."""
    global _drag
    drag, _drag = _drag, None
    if drag is None:
        return None
    if drag.drawlist is not None:
        with guiutils.nonexistent_ok():
            dpg.delete_item(drag.drawlist)
    if abs(drag.x - drag.start_x) < _DRAG_THRESHOLD:
        return None
    return bars_between(drag.start_x, drag.x)


def texture_size() -> tuple[int, int]:
    """The window's image when it first opens, in pixels: the configured figure size at the display resolution."""
    fw, fh = gui_config.histogram_figure_size
    return round(fw * gui_config.histogram_display_dpi), round(fh * gui_config.histogram_display_dpi)


def toggle_window() -> None:
    """Show or hide the histogram window, drawing it first when showing."""
    if dpg.is_item_visible("histogram_window"):  # tag
        dpg.hide_item("histogram_window")  # tag
    else:
        update()


# --------------------------------------------------------------------------------
# Keys and saving

#: The checkboxes Ctrl+1 to Ctrl+6 toggle, in the order they stand in the window.
_NUMBERED_CHECKBOXES = ("histogram_tallest_checkbox", "histogram_unreadable_checkbox", "histogram_themes_checkbox",  # tag
                        "histogram_trend_checkbox", "histogram_coauthors_checkbox", "histogram_scatter_checkbox")  # tag
_DIGIT_KEYS = (dpg.mvKey_1, dpg.mvKey_2, dpg.mvKey_3, dpg.mvKey_4, dpg.mvKey_5, dpg.mvKey_6)


def handle_key(key, ctrl_pressed: bool, shift_pressed: bool) -> bool:
    """Act on `key` if this window binds it: Ctrl+S to save, Ctrl+Shift+S for the next save size, Ctrl+Shift+O to
    open the last save's folder, Ctrl+1 to Ctrl+6 for the checkboxes in order. Returns whether it did."""
    if not ctrl_pressed:
        return False
    if shift_pressed:
        if key == dpg.mvKey_S:
            cycle_save_size()
            return True
        if key == dpg.mvKey_O:
            app_state.histogram_folder_button.open()
            return True
        return False
    if key == dpg.mvKey_S:
        show_save_dialog()
        return True
    if key in _DIGIT_KEYS:
        checkbox = _NUMBERED_CHECKBOXES[_DIGIT_KEYS.index(key)]
        if dpg.does_item_exist(checkbox) and dpg.is_item_enabled(checkbox):  # tag  # a greyed-out one stays as it is
            guiutils.toggle_checkbox(checkbox)
        return True
    return False


#: A saved figure's size: as the window shows it, or a height in pixels at `gui_config.histogram_save_dpi` and an aspect
#: ratio, its text staying in points, so that the height decides how large the text is against the figure.
SAVE_SIZES = ("As shown", "768 px, 2.3:1", "1024 px, 2.3:1", "1024 px, 16:9")
_ASPECTS = {"16:9": 16 / 9, "2.3:1": 8.0 / 3.5}  # the second is the window's shape before the plot below the bars
_save_size = "As shown"


def get_save_size() -> str:
    """The size a saved figure takes, one of `SAVE_SIZES`."""
    return _save_size


def set_save_size(size: str) -> None:
    """Choose the size a saved figure takes, one of `SAVE_SIZES`, and show it in the control if it exists."""
    global _save_size
    if size not in SAVE_SIZES:
        raise ValueError(f"set_save_size: unknown size {size!r}; expected one of {SAVE_SIZES}")
    _save_size = size
    if dpg.does_item_exist("histogram_save_size_combo"):  # tag
        dpg.set_value("histogram_save_size_combo", size)  # tag


def cycle_save_size(direction: int = 1) -> None:
    """Choose the next save size (`direction` 1), or the previous one (-1), in `SAVE_SIZES` order. Hotkey handler."""
    set_save_size(SAVE_SIZES[(SAVE_SIZES.index(_save_size) + direction) % len(SAVE_SIZES)])


def _save_figsize(size: str) -> tuple[float, float] | None:
    """The figure size in inches that `size`, one of `SAVE_SIZES`, asks for; `None` for "As shown"."""
    if size == "As shown":
        return None
    height, aspect = size.split(" px, ")
    height_inches = int(height) / gui_config.histogram_save_dpi
    return height_inches * _ASPECTS[aspect], height_inches


def add_save_size_control() -> None:
    """Add the save size control to the current DPG container, with its tooltip. Call once, when building the
    window."""
    dpg.add_text("Save at", color=guiutils.DIM_TEXT_COLOR)
    dpg.add_combo(items=list(SAVE_SIZES), default_value=_save_size, tag="histogram_save_size_combo", width=120,
                  callback=lambda sender, app_data: set_save_size(app_data))
    dpg.add_text("The size of a saved figure [Ctrl+Shift+S: next size]\n"
                 "\n"
                 f"The window's, or a height in pixels at {gui_config.histogram_save_dpi} dpi, as a PNG is written, and an "
                 "aspect ratio. The text is set\n"
                 "in points, so a smaller figure has larger text against it, and more room per bar in a larger one.\n"
                 "Captions under the bars add to the height.",
                 parent=dpg.add_tooltip("histogram_save_size_combo"))  # tag


def show_save_dialog() -> None:
    """Ask for a file to save the histogram to."""
    app_state.filedialog_save_histogram.show_file_dialog()
    app_state.enter_modal_mode()


def save_callback(selected_files) -> None:
    """When the save dialog closes: save to the file chosen, if any."""
    app_state.exit_modal_mode()
    if selected_files:
        save_to_file(selected_files[0])  # the dialog has already asked about overwriting


def save_to_file(filename) -> None:
    """Save the histogram as the app shows it now to `filename`, in the background: PNG, PDF or SVG, by the suffix.

    The figure has the size `get_save_size` names, or as the window shows it, in inches at the display resolution. A
    PNG is written at
    `gui_config.histogram_save_dpi`; PDF and SVG are vector. The save button flashes green once the file is written,
    red if it could not be.
    """
    ds = app_state.dataset
    figsize = _save_figsize(_save_size) or _shown_figsize()

    def acknowledge(message: str, *, ok: bool) -> None:
        gui_animation.flash_button(button="histogram_save_button", message=message,  # tag
                                   duration=gui_config.acknowledgment_duration,
                                   tooltip="histogram_save_tooltip", text="histogram_save_tooltip_text", ok=ok)  # tag

    def write_task():
        maybe_figure = _figure_for(ds, dpi=gui_config.histogram_save_dpi, figsize=figsize) if ds is not None else None
        if maybe_figure is None:
            logger.warning(f"save_to_file.write_task: nothing to draw, so nothing saved to '{filename}'.")
            acknowledge("Nothing to save", ok=False)
            return
        try:  # the executor keeps a task's exception to itself, so a failed save would go unreported
            maybe_figure.fig.savefig(filename, dpi=gui_config.histogram_save_dpi)
        except Exception as exc:
            logger.error(f"save_to_file.write_task: could not save to '{filename}': {type(exc)}: {exc}")
            acknowledge(f"Could not write '{filename}'", ok=False)
            return
        logger.info(f"save_to_file.write_task: histogram saved to '{filename}'.")
        app_state.histogram_folder_button.set_file(filename)  # the folder button beside the save opens this one's folder
        acknowledge(f"Saved to '{filename}'!", ok=True)
    app_state.bg.submit(write_task)


def is_save_dialog_visible() -> bool:
    """Whether the save dialog is open."""
    maybe_dialog = getattr(app_state, "filedialog_save_histogram", None)
    return maybe_dialog is not None and maybe_dialog.is_visible()


def clear_tasks(wait: bool = False) -> None:
    """Cancel a pending redraw. At app shutdown and when a dataset is opened."""
    if _task_manager is not None:
        _task_manager.clear(wait=wait)
