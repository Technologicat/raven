"""Unit tests for raven.visualizer.histogram: the figure, built without a GUI, and the cluster captions."""

import numpy as np
import pytest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from unpythonic.env import env

from raven.visualizer import displaystate, histogram, savedstate


def labels_of(fig):
    """The axis labels written, as `{text: bold}`."""
    ax = fig.axes[0]
    return {t.get_text(): t.get_fontweight() == "bold" for t in ax.texts}


def figure(counts, **kwargs):
    kwargs.setdefault("grouping", displaystate.CLUSTER)
    kwargs.setdefault("values", range(len(counts)))
    return histogram.build_figure(counts, ["C0"] * len(counts), **kwargs)


# Wide-ranging counts, crowded at the low end, as a clustered corpus tends to give.
COUNTS = [1932, 1878, 300, 320, 140, 230, 66, 1050, 650, 20, 8, 400, 7, 90, 25, 14, 9, 30, 12, 5]


class TestTheFigure:
    @pytest.mark.parametrize("scale", histogram.SCALES)
    def test_every_scale_labels_zero_and_the_largest(self, scale):
        labels = labels_of(figure(COUNTS, scale=scale))
        assert "0" in labels and "1932" in labels
        assert labels["1932"] and not labels["0"], "a bar's count is bold, a round number is not"

    def test_the_tallest_bars_get_their_counts(self):
        labels = labels_of(figure(COUNTS, tallest=2))
        assert labels.get("1878") is True

    def test_without_tallest_the_second_tallest_is_unlabelled(self):
        """Control for the test above: 1878 is no round number, so only `tallest` puts it there."""
        assert "1878" not in labels_of(figure(COUNTS, tallest=0))

    def test_unreadable_counts_go_in_a_wide_gap(self):
        # On a linear axis from 0 to 1000 with ticks every 200, 500 and 700 sit midway between ticks.
        counts = [1000, 500, 700, 1]
        assert "500" not in labels_of(figure(counts, scale="linear", unreadable=False))
        assert labels_of(figure(counts, scale="linear", unreadable=True)).get("500") is True

    def test_captions_replace_the_numbers_along_the_bottom(self):
        fig = figure([3, 5], captions=["0 learning analytics", "1 chatbots"])
        assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["0 learning analytics", "1 chatbots"]

    def test_the_horizontal_axis_names_the_grouping(self):
        assert figure([3, 5], grouping=displaystate.YEAR).axes[0].get_xlabel() == "Year"
        assert figure([3, 5]).axes[0].get_xlabel() == "Cluster"
        assert figure([3, 5], xlabel="Cluster, by records in the years shown").axes[0].get_xlabel() == \
            "Cluster, by records in the years shown"

    def test_nothing_to_count_gives_empty_axes_saying_so(self):
        fig = figure([0, 0, 0], empty_message="Nothing selected")
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.texts] == ["Nothing selected"]
        assert all(bar.get_height() == 0 for bar in ax.patches), "no bar has a height"

    def test_a_ranking_labels_each_bar_with_its_cluster(self):
        fig = figure([30, 20, 10], values=[7, 2, 5], grouping=displaystate.SIZE)
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.get_xticklabels()] == ["7", "2", "5"]
        assert ax.get_xlabel() == "Cluster, by size"

    def test_consecutive_values_keep_a_numeric_axis(self):
        """Control for the test above: clusters by number are not labelled bar by bar."""
        fig = figure([3] * 20, values=range(20))
        assert len(fig.axes[0].get_xticklabels()) < 20

    def test_a_percentage_is_labelled_as_one_on_an_axis_to_100(self):
        fig = figure([92.0, 50.0, 31.0], values=[2, 7, 1], grouping=displaystate.PURITY, scale="linear",
                     quantity="Purity", unit="%", ymax=100.0, tallest=1)
        ax = fig.axes[0]
        labels = labels_of(fig)
        assert "100%" in labels and labels.get("92%") is True, labels
        assert ax.get_ylim()[1] == pytest.approx(100.0)
        assert ax.get_ylabel() == "Purity"

    def test_two_bars_printing_as_the_same_percentage_share_one_label(self):
        purities = [83.3, 70.4, 69.6, 52.0, 30.2, 29.8, 22.0]
        fig = figure(purities, values=[2, 7, 1, 4, 9, 3, 5], grouping=displaystate.PURITY, scale="linear",
                     quantity="Purity", unit="%", ymax=100.0, tallest=1, unreadable=True)
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert "30%" in texts and "70%" in texts, texts  # the control: the close pairs are labelled at all
        assert len(texts) == len(set(texts)), f"a label written twice: {texts}"

    def test_gridlines_run_across_at_the_ticks_and_not_down(self):
        ax = figure(COUNTS, tallest=2).axes[0]
        assert any(line.get_visible() for line in ax.yaxis.get_gridlines())
        assert not any(line.get_visible() for line in ax.xaxis.get_gridlines())

    def test_an_unknown_scale_is_an_error(self):
        with pytest.raises(ValueError):
            figure([1, 2], scale="cubic")

    def test_the_layout_has_settled(self):
        """The labels are placed for the height the layout chose, so laying out once more moves almost nothing."""
        fig = figure(COUNTS, tallest=2, unreadable=True, figsize=(8.0, 3.5), dpi=72)
        before = fig.axes[0].get_position().height * 3.5 * 72
        fig.tight_layout()
        after = fig.axes[0].get_position().height * 3.5 * 72
        assert abs(after - before) < 1.0, f"the axes moved {after - before:.2f} pt on another layout"

    def test_every_label_lands_inside_the_figure(self):
        captions = [f"{k} a long caption that says what cluster {k} is about" for k in range(len(COUNTS))]
        plain = Figure(figsize=(8.0, 3.5), dpi=72)
        FigureCanvasAgg(plain)
        plain_ax = plain.add_subplot(1, 1, 1)
        plain_ax.set_xticks(range(len(COUNTS)), captions, rotation=90)
        plain.canvas.draw()
        assert min(t.get_window_extent().y0 for t in plain_ax.get_xticklabels()) < 0, \
            "these captions fit a figure with no layout, so this fixture cannot tell a fitted layout from none"

        fig = figure(COUNTS, tallest=2, unreadable=True, captions=captions, figsize=(8.0, 3.5), dpi=72)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax = fig.axes[0]
        width, height = fig.bbox.width, fig.bbox.height
        for text in [*ax.texts, *ax.get_xticklabels(), ax.xaxis.label, ax.yaxis.label, ax.title]:
            box = text.get_window_extent(renderer)
            assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= width + 1 and box.y1 <= height + 1, \
                f"{text.get_text()!r} sticks out of the figure: {box}"

    @pytest.mark.parametrize("background, foreground", [("black", "#b4b4b4"), ("#1e1e1e", "#b4b4b4"),
                                                         ("white", "black"), ("#f0e8d8", "black")])
    def test_the_text_stands_out_against_the_background(self, background, foreground):
        import matplotlib.colors
        fig = figure(COUNTS, tallest=2, background=background)
        ax = fig.axes[0]
        assert matplotlib.colors.to_hex(fig.get_facecolor()) == matplotlib.colors.to_hex(background)
        expected = matplotlib.colors.to_rgba(foreground)
        for text in [*ax.texts, ax.xaxis.label, ax.yaxis.label]:
            assert matplotlib.colors.to_rgba(text.get_color()) == expected, f"{text.get_text()!r} on {background}"
        assert matplotlib.colors.to_rgba(ax.spines["left"].get_edgecolor()) == expected

    def test_it_renders_and_saves(self, tmp_path):
        fig = figure(COUNTS, tallest=2, unreadable=True, figsize=(4.0, 2.0), dpi=50)
        rgba = histogram._render_rgba(fig)
        assert rgba.shape == (100, 200, 4)
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(tmp_path / f"h.{suffix}")
            assert (tmp_path / f"h.{suffix}").stat().st_size > 0


def scatter(xs, ys, **kwargs):
    """A scatter for `build_figure`, every point in one colour, none selected, in percent with no lines unless told."""
    fields = dict(xs=xs, ys=ys, colors=["C0"] * len(xs), selected=[False] * len(xs), xlabel="x", ylabel="y",
                  ylim=(0.0, 100.0), percent=True, hlines=[], vlines=[])
    fields.update(kwargs)
    return env(**fields)


def scatter_tick_labels(xs):
    """The labels drawn along the scatter's horizontal axis, inside its limits."""
    fig = figure([3, 5], scatter=scatter(xs, [50.0] * len(xs)))
    fig.canvas.draw()
    ax = fig.axes[1]
    lo, hi = ax.get_xlim()
    return [t.get_text() for t in ax.get_xticklabels(minor=False) + ax.get_xticklabels(minor=True)
            if t.get_text() and lo <= t.get_position()[0] <= hi]


class TestTheScatter:
    def test_it_is_a_second_axes_below_the_bars(self):
        fig = figure([3, 5], scatter=scatter([5, 50, 500], [20.0, 50.0, 90.0], hlines=[50.0], vlines=[20]))
        bars, points = fig.axes
        assert bars.patches, "the bars stay on the first axes, where the hover code looks for them"
        assert points.get_position().y1 < bars.get_position().y0
        assert len(points.lines) == 2, "one dashed line per cutoff"

    def test_its_title_says_what_it_covers(self):
        fig = figure([3, 5], scatter=scatter([5, 50], [20.0, 90.0], title="All clusters"))
        assert fig.axes[1].get_title() == "All clusters"

    def test_the_mouse_over_a_drawn_point_names_it(self, monkeypatch):
        points = scatter([5, 500], [20.0, 90.0], descriptions=["#0 small", "#1 large"], records=[[0, 1], [2, 3, 4]])
        fig = figure([3, 5], scatter=points)
        rgba = histogram._render_rgba(fig)
        extents = histogram._point_extents(fig, rgba.shape[0], points)
        monkeypatch.setattr(histogram, "_points", extents)
        (x0, y0), (x1, y1) = extents.xy
        assert histogram.points_at(x1 + 2, y1 - 2) == ["#1 large"]
        assert histogram.records_at(x1 + 2, y1 - 2) == [2, 3, 4], "a click there selects that point's records"
        assert histogram.records_at((x0 + x1) / 2, (y0 + y1) / 2) is None
        assert histogram.points_at((x0 + x1) / 2, (y0 + y1) / 2) == [], "midway between the two is near neither"
        left, top, right, bottom = extents.box
        assert histogram.in_lower_plot((left + right) / 2, (top + bottom) / 2)
        assert not histogram.in_lower_plot((left + right) / 2, top / 2), "above it is the bars' plot"

    def test_a_click_on_overlapping_points_selects_them_all(self, monkeypatch):
        # Two points at the same place: the tooltip names both, so a click there selects both.
        points = scatter([50, 50, 500], [40.0, 40.0, 90.0], descriptions=["a", "b", "c"], records=[[0], [1, 2], [3]])
        fig = figure([3, 5], scatter=points)
        rgba = histogram._render_rgba(fig)
        extents = histogram._point_extents(fig, rgba.shape[0], points)
        monkeypatch.setattr(histogram, "_points", extents)
        x, y = extents.xy[0]
        assert sorted(histogram.points_at(x, y)) == ["a", "b"]
        assert histogram.records_at(x, y) == [0, 1, 2], "the far point's record 3 is not among them"

    def test_without_one_the_figure_has_the_bars_alone(self):
        assert len(figure([3, 5]).axes) == 1

    def test_counts_within_a_decade_are_labelled_in_plain_numbers(self):
        labels = scatter_tick_labels([3, 4, 5, 6, 7, 8])
        assert "3" in labels and "8" in labels
        assert not any("10^" in label for label in labels), labels

    def test_counts_within_two_decades_are_labelled_at_one_two_and_five(self):
        labels = scatter_tick_labels([5, 90])
        assert {"10", "20", "50"} <= set(labels) and "30" not in labels, labels

    def test_counts_spanning_two_decades_are_labelled_in_powers_of_ten(self):
        labels = scatter_tick_labels([2, 2000])
        assert labels and all("10^" in label for label in labels), labels


class TestTheBoxes:
    def test_a_box_per_count_when_there_are_few(self):
        labels, category_of = histogram.paper_count_categories([3, 3, 4, 8])
        assert labels == ["3", "4", "8"]
        assert [category_of(n) for n in (3, 4, 8)] == [0, 1, 2]

    def test_bins_at_one_two_and_five_when_there_are_many(self):
        counts = [3, 4, 5, 6, 7, 8, 9, 12, 15, 30, 60, 228]
        labels, category_of = histogram.paper_count_categories(counts)
        assert labels == ["3–4", "5–9", "10–19", "20–49", "50–99", "200–228"], "an empty bin, 100–199, is left out"
        assert category_of(4) == 0 and category_of(5) == 1 and category_of(228) == 5

    def test_the_bins_start_at_the_threshold_count(self):
        # Negative control for the test above: the same spread of counts, under the threshold, gets no bins.
        labels, _ = histogram.paper_count_categories([3, 4, 5, 6, 7, 8, 9, 12, 15, 30, 60, 228], max_categories=12)
        assert len(labels) == 12

    def test_the_points_go_over_their_boxes(self):
        boxes = scatter([0, 0, 1], [0.5, 0.7, 0.6], kind="boxes", categories=["3", "4"], jitter=[-0.5, 0.25, 0.0],
                        ylim=(0.0, 1.0), percent=False)
        fig = figure([3, 5], scatter=boxes)
        ax = fig.axes[1]
        assert [t.get_text() for t in ax.get_xticklabels()] == ["3", "4"]
        offsets = ax.collections[0].get_offsets()
        assert all(abs(x - round(x)) <= histogram._BOX_JITTER / 2 for x, _y in offsets), "each point stays inside its box's column"


class TestTheTrend:
    """`fit_trend` recovers the law exact data was made from, in the form each scale draws as a straight line."""

    YEARS = np.arange(2000, 2011)

    def test_by_time_on_a_log_scale_an_exponential(self):
        fit = histogram.fit_trend(self.YEARS, 10 * 1.2 ** (self.YEARS - 2000), kind="time", log=True)
        assert "+20.0% per year" in fit.label and "2000–2010" in fit.label
        assert "R² = 1.00 on log counts, RMS error 0 records" in fit.label
        assert fit.model([2012])[0] == pytest.approx(10 * 1.2 ** 12)

    def test_by_rank_on_a_log_scale_a_power_law(self):
        ranks = np.arange(1, 21)
        fit = histogram.fit_trend(np.arange(20), 1000 / ranks, kind="rank", log=True)
        assert "rank^-1.00" in fit.label
        assert fit.model([9])[0] == pytest.approx(100.0), "the tenth bar, rank 10"

    def test_on_the_linear_scale_a_straight_line(self):
        fit = histogram.fit_trend(self.YEARS, 3 * (self.YEARS - 2000) + 5, kind="time", log=False)
        assert "+3 records per year" in fit.label and "R² = 1.00, RMS error 0 records" in fit.label

    def test_the_rms_error_compares_a_log_fit_with_a_straight_line(self):
        # Linear data: the straight line follows it exactly, and an exponential, however good its R² on the log counts,
        # misses on the counts, which the RMS errors say in records.
        counts = 50.0 + 40.0 * (self.YEARS - 2000)

        def rms(fit):
            return float(fit.label.split("RMS error ")[1].split()[0])
        line = histogram.fit_trend(self.YEARS, counts, kind="time", log=False)
        curve = histogram.fit_trend(self.YEARS, counts, kind="time", log=True)
        assert rms(line) == 0.0
        assert rms(curve) > rms(line), "the exponential cannot follow a straight line exactly"

    def test_zeros_are_left_out_of_a_log_fit(self):
        counts = 10 * 1.2 ** (self.YEARS - 2000)
        counts[3] = 0
        fit = histogram.fit_trend(self.YEARS, counts, kind="time", log=True)
        assert "+20.0% per year" in fit.label, "the empty year has no logarithm, so it takes no part"

    def test_fewer_than_two_bars_give_no_trend(self):
        assert histogram.fit_trend(self.YEARS[:3], [0, 7, 0], kind="time", log=True) is None

    def test_on_a_log_scale_the_curve_stops_at_the_smallest_bar(self):
        # Below the smallest bar the scale runs linearly to zero, so the curve is not drawn there.
        counts = [1, 3, 9, 27, 81, 243]  # an exact exponential, fitted through all six, starting at the smallest bar
        fig = figure(counts, values=range(2000, 2006), grouping=displaystate.YEAR, scale="log", trend="time")
        ys = fig.axes[0].lines[-1].get_ydata()
        assert np.nanmin(ys) >= 1.0 - 1e-9 and np.isnan(ys).sum() < len(ys) // 4, "the curve runs from the smallest bar up"
        lifted = [2, 3, 9, 27, 81, 243]  # the first bar raised: the fit now starts below the smallest bar
        ys = figure(lifted, values=range(2000, 2006), grouping=displaystate.YEAR, scale="log",
                    trend="time").axes[0].lines[-1].get_ydata()
        assert np.isnan(ys[0]) and np.nanmin(ys) >= 2.0, "the part below the smallest bar is left out"

    def test_the_curve_spans_only_the_bars_fitted(self):
        # Empty years before the selection's first: a log fit leaves them out, and the curve is not drawn over them.
        counts = [0, 0, 0, 10, 12, 14, 17, 20]
        fit = histogram.fit_trend(range(2000, 2008), counts, kind="time", log=True)
        assert fit.span == (2003.0, 2007.0) and "2003–2007" in fit.label
        fig = figure(counts, values=range(2000, 2008), grouping=displaystate.YEAR, scale="log", trend="time")
        xs = fig.axes[0].lines[-1].get_xdata()
        assert (xs.min(), xs.max()) == (2003.0, 2007.0)

    def test_the_figure_draws_it(self):
        fig = figure([10, 12, 14, 17, 20], values=range(2000, 2005), grouping=displaystate.YEAR, scale="linear",
                     trend="time")
        assert any(t.get_text().startswith("Linear trend") for t in fig.axes[0].texts)
        assert not any(t.get_text().startswith("Linear trend")
                       for t in figure([10, 12, 14], values=range(2000, 2003), grouping=displaystate.YEAR,
                                       scale="linear").axes[0].texts), "only when asked for"


class TestBarRecords:
    """With each coauthor counted, an author's bar stands for every record they are on, which a click selects."""

    @pytest.fixture
    def authors(self, monkeypatch):
        from raven.visualizer.app_state import app_state
        prolific = env(papers=[[0, 1, 2], [2, 3]])  # record 2 has both authors
        monkeypatch.setattr(app_state, "dataset", env(prolific_authors=prolific), raising=False)
        monkeypatch.setattr(histogram, "_coauthors", True)

    def test_an_author_bar_stands_for_every_record_of_theirs(self, authors):
        assert histogram.bar_records(displaystate.AUTHORS_BY_PAPERS, [1]) == [2, 3]
        assert histogram.bar_records(displaystate.AUTHORS_BY_PAPERS, [0, 1]) == [0, 1, 2, 3], "a shared paper once"

    def test_without_coauthors_a_bar_stands_for_its_group(self, authors, monkeypatch):
        monkeypatch.setattr(histogram, "_coauthors", False)
        assert histogram.bar_records(displaystate.AUTHORS_BY_PAPERS, [1]) is None

    def test_other_groupings_are_their_groups_either_way(self, authors):
        assert histogram.bar_records(displaystate.YEAR, [2020]) is None


class TestClusterCaptions:
    def test_the_leading_theme_or_else_the_leading_quote(self):
        file_content = env(cluster_llm_keywords=[["chatbots", "tutoring"], []],
                           cluster_keyword_lists=[[("chatbot", 1.0)], [("peer review", 0.8), ("feedback", 0.5)]],
                           keyphrase_display={}, vis_keywords_by_cluster=[["chatbot"], ["peer review"]])
        assert histogram._cluster_caption(file_content, 0) == "chatbots"
        assert histogram._cluster_caption(file_content, 1) == "peer review"

    def test_a_dataset_with_one_list_gives_its_first_keyword(self):
        file_content = env(vis_keywords_by_cluster=[["hydrogen", "electrolysis"]])
        assert histogram._cluster_caption(file_content, 0) == "hydrogen"


def test_every_scale_can_be_saved_between_sessions():
    # `savedstate` cannot import this module, so it lists the scales itself; a scale missing there is reset on load.
    assert savedstate.ALLOWED["histogram_scale"] == histogram.SCALES


def test_the_saved_defaults_are_the_module_defaults():
    assert savedstate.DEFAULTS["histogram_scale"] == histogram.get_scale()
    labels = histogram.get_labels()
    assert (savedstate.DEFAULTS["histogram_tallest"], savedstate.DEFAULTS["histogram_unreadable"],
            savedstate.DEFAULTS["histogram_themes"]) == (labels["tallest"], labels["unreadable"], labels["themes"])


def test_no_count_survives_as_a_float():
    labels = labels_of(figure([1.0, 2.5e3, 40.0]))
    assert all("." not in text for text in labels), labels
    assert np.isfinite([float(t) for t in labels]).all()


class TestBarAt:
    def _bars(self, counts, values):
        fig = figure(counts, values=values, scale="linear")
        rgba = histogram._render_rgba(fig)
        return fig, histogram._bar_extents(fig, rgba.shape[0], displaystate.CLUSTER, list(values))

    def test_a_point_on_each_bar_finds_that_bar(self, monkeypatch):
        values = [3, 0, 7, 1]
        fig, bars = self._bars([10, 40, 5, 20], values)
        monkeypatch.setattr(histogram, "_bars", bars)
        h = histogram._render_rgba(fig).shape[0]
        for patch, value in zip(fig.axes[0].patches, values):
            e = patch.get_window_extent()
            x, y = (e.x0 + e.x1) / 2, h - (e.y0 + e.y1) / 2
            assert histogram.bar_at(x, y) == (displaystate.CLUSTER, value)

    def test_the_gap_beside_a_short_bar_belongs_to_it(self, monkeypatch):
        """A thin or short bar is hit anywhere in its column, as high as the axes go."""
        fig, bars = self._bars([10, 40], [0, 1])
        monkeypatch.setattr(histogram, "_bars", bars)
        e = fig.axes[0].patches[0].get_window_extent()
        assert histogram.bar_at(e.x1 + 1.0, bars.top + 2.0) == (displaystate.CLUSTER, 0)

    def test_outside_the_axes_finds_nothing(self, monkeypatch):
        fig, bars = self._bars([10, 40], [0, 1])
        monkeypatch.setattr(histogram, "_bars", bars)
        e = fig.axes[0].patches[0].get_window_extent()
        assert histogram.bar_at((e.x0 + e.x1) / 2, bars.top - 5.0) is None  # above the axes, in the title
        assert histogram.bar_at((e.x0 + e.x1) / 2, bars.bottom + 5.0) is None  # below, among the tick labels

    def test_with_nothing_drawn_nothing_is_found(self, monkeypatch):
        monkeypatch.setattr(histogram, "_bars", None)
        assert histogram.bar_at(10.0, 10.0) is None


class TestBarsBetween:
    def _install(self, monkeypatch, values):
        fig = figure([10] * len(values), values=values, scale="linear")
        rgba = histogram._render_rgba(fig)
        bars = histogram._bar_extents(fig, rgba.shape[0], displaystate.CLUSTER, list(values))
        monkeypatch.setattr(histogram, "_bars", bars)
        return fig

    def test_a_span_takes_every_bar_it_meets_in_either_direction(self, monkeypatch):
        fig = self._install(monkeypatch, [5, 6, 7, 8])
        patches = fig.axes[0].patches
        a = (patches[1].get_window_extent().x0 + patches[1].get_window_extent().x1) / 2
        b = (patches[2].get_window_extent().x0 + patches[2].get_window_extent().x1) / 2
        assert histogram.bars_between(a, b) == (displaystate.CLUSTER, [6, 7])
        assert histogram.bars_between(b, a) == (displaystate.CLUSTER, [6, 7])

    def test_a_span_beside_the_bars_takes_none(self, monkeypatch):
        self._install(monkeypatch, [5, 6])
        left = histogram._bars.lefts[0]
        assert histogram.bars_between(left - 30.0, left - 10.0) is None
        # control: reaching into the first column takes that bar
        assert histogram.bars_between(left - 30.0, left + 1.0) == (displaystate.CLUSTER, [5])


class TestSaveSizes:
    def test_a_preset_is_its_height_at_the_save_resolution_and_its_aspect(self, monkeypatch):
        monkeypatch.setattr(histogram.gui_config, "histogram_save_dpi", 300)
        assert histogram._save_figsize("1024 px, 16:9") == pytest.approx((1024 / 300 * 16 / 9, 1024 / 300))
        assert histogram._save_figsize("768 px, 2.3:1") == pytest.approx((768 / 300 * 8 / 3.5, 768 / 300))

    def test_the_savedstate_list_matches(self):
        from raven.visualizer import savedstate
        assert savedstate.ALLOWED["histogram_save_size"] == histogram.SAVE_SIZES, "the two lists are kept by hand"

    def test_as_shown_takes_the_window_size(self):
        assert histogram._save_figsize("As shown") is None

    def test_an_unknown_size_is_refused(self):
        with pytest.raises(ValueError):
            histogram.set_save_size("2048 px, 1:1")


class TestHandleKey:
    """The histogram window's keys, and that it declines what it does not bind, so the next window can take it."""

    @pytest.fixture
    def calls(self, monkeypatch):
        from raven.visualizer.app_state import app_state
        recorded = []
        monkeypatch.setattr(histogram, "show_save_dialog", lambda: recorded.append("save"))
        monkeypatch.setattr(app_state, "histogram_folder_button", env(open=lambda: recorded.append("folder")), raising=False)
        monkeypatch.setattr(histogram, "_save_size", histogram.SAVE_SIZES[0])
        monkeypatch.setattr(histogram.dpg, "does_item_exist", lambda tag: True)
        monkeypatch.setattr(histogram.dpg, "is_item_enabled", lambda tag: tag != "histogram_trend_checkbox")
        monkeypatch.setattr(histogram.dpg, "set_value", lambda tag, value: None)
        monkeypatch.setattr(histogram.guiutils, "toggle_checkbox", lambda tag: recorded.append(tag))
        return recorded

    def test_ctrl_s_saves(self, calls):
        assert histogram.handle_key(histogram.dpg.mvKey_S, ctrl_pressed=True, shift_pressed=False) is True
        assert calls == ["save"]

    def test_ctrl_shift_s_steps_the_save_size_and_does_not_save(self, calls):
        assert histogram.handle_key(histogram.dpg.mvKey_S, ctrl_pressed=True, shift_pressed=True) is True
        assert histogram.get_save_size() == histogram.SAVE_SIZES[1]
        assert calls == []

    def test_ctrl_shift_o_opens_the_save_folder(self, calls):
        assert histogram.handle_key(histogram.dpg.mvKey_O, ctrl_pressed=True, shift_pressed=True) is True
        assert calls == ["folder"]

    def test_ctrl_digits_toggle_the_checkboxes_in_order(self, calls):
        assert histogram.handle_key(histogram.dpg.mvKey_1, ctrl_pressed=True, shift_pressed=False) is True
        assert histogram.handle_key(histogram.dpg.mvKey_6, ctrl_pressed=True, shift_pressed=False) is True
        assert calls == ["histogram_tallest_checkbox", "histogram_scatter_checkbox"]

    def test_a_greyed_out_checkbox_is_left_alone(self, calls):
        assert histogram.handle_key(histogram.dpg.mvKey_4, ctrl_pressed=True, shift_pressed=False) is True
        assert calls == [], "Trend is greyed out in this fixture, so its key changes nothing"

    def test_keys_it_does_not_bind_are_declined_untouched(self, calls):
        assert histogram.handle_key(histogram.dpg.mvKey_O, ctrl_pressed=True, shift_pressed=False) is False
        assert histogram.handle_key(histogram.dpg.mvKey_1, ctrl_pressed=False, shift_pressed=False) is False
        assert histogram.handle_key(histogram.dpg.mvKey_7, ctrl_pressed=True, shift_pressed=False) is False
        assert calls == []


class TestHoverTooltip:
    """What the figure's tooltip shows as the mouse moves, which depends on where it has been as well as where it is:
    `update_hover` sets the tooltip up only when what is under the mouse changes."""

    @pytest.fixture
    def mouse(self, monkeypatch):
        """Where the mouse is, set by the test, and what the tooltip's three items were last told: shown or not."""
        where = env(bar=None, points=[], lower=False)
        shown, values = {}, {}
        monkeypatch.setattr(histogram, "bar_at_mouse", lambda: where.bar)
        monkeypatch.setattr(histogram, "points_at_mouse", lambda: where.points)
        monkeypatch.setattr(histogram, "_mouse_below_bars", lambda: where.lower)
        monkeypatch.setattr(histogram, "_points", env())  # a plot of points below the bars
        monkeypatch.setattr(histogram, "is_dragging", lambda: False)
        monkeypatch.setattr(histogram, "_bars", None)
        monkeypatch.setattr(histogram, "_hovered", histogram._NOT_SET_UP)
        monkeypatch.setattr(histogram.dpg, "show_item", lambda tag: shown.__setitem__(tag, True))
        monkeypatch.setattr(histogram.dpg, "hide_item", lambda tag: shown.__setitem__(tag, False))
        monkeypatch.setattr(histogram.dpg, "set_value", lambda tag, value: values.__setitem__(tag, value))
        return where, shown, values

    def test_the_first_move_sets_the_tooltip_up_even_with_nothing_under_the_mouse(self, mouse):
        where, shown, values = mouse
        histogram.update_hover()
        assert shown == {"histogram_bar_tooltip": True, "histogram_tooltip_hint": True,
                         "histogram_tooltip_text": False}, "the empty line above the hint would show"

    def test_below_the_bars_the_hint_leaves_out_the_bars(self, mouse):
        where, shown, values = mouse
        histogram.update_hover()  # an empty spot above the bars: the whole hint
        assert values["histogram_tooltip_hint"] == histogram._HINT_BARS
        where.lower = True
        histogram.update_hover()
        assert shown["histogram_bar_tooltip"] and shown["histogram_tooltip_hint"]
        assert values["histogram_tooltip_hint"] == histogram._HINT_CLICK, "the bars' hint stayed up below them"

    def test_a_point_is_named_above_the_click_hint(self, mouse):
        where, shown, values = mouse
        where.lower, where.points = True, ["#3: 40 records, purity 75%"]
        histogram.update_hover()
        assert shown["histogram_tooltip_text"] and shown["histogram_tooltip_hint"], "the hint went missing under a point"
        assert values["histogram_tooltip_hint"] == histogram._HINT_CLICK

    def test_moving_back_up_brings_the_whole_hint_back(self, mouse):
        where, shown, values = mouse
        where.lower = True
        histogram.update_hover()
        where.lower = False
        histogram.update_hover()
        assert values["histogram_tooltip_hint"] == histogram._HINT_BARS

    def test_below_the_bars_with_no_plot_there_is_nothing_to_say(self, mouse, monkeypatch):
        where, shown, values = mouse
        monkeypatch.setattr(histogram, "_points", None)
        histogram.update_hover()
        assert shown["histogram_bar_tooltip"], "nothing was shown, so this fixture cannot tell a hide from no change"
        where.lower = True
        histogram.update_hover()
        assert shown["histogram_bar_tooltip"] is False
