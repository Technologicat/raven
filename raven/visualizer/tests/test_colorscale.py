"""Unit tests for raven.visualizer.colorscale: where a cluster and a year take their colours."""

import numpy as np
import pytest

from raven.visualizer import colorscale


class TestTheClusterColourPosition:
    def test_outliers_sit_at_zero_and_the_clusters_spread_up_to_one(self):
        assert [colorscale.colormap_position(label, 3) for label in (-1, 0, 1, 2, 3)] == [0.0, 0.25, 0.5, 0.75, 1.0]

    def test_a_dataset_of_outliers_alone_puts_everything_at_zero(self):
        # The case that crashed the process: every label -1, so the position was 0 / 0, NaN in numpy integers.
        assert colorscale.colormap_position(np.int64(-1), np.int64(-1)) == 0.0

    def test_numpy_labels_give_a_finite_float(self):
        position = colorscale.colormap_position(np.int64(2), np.int64(4))
        assert isinstance(position, float) and position == 0.6


class TestTheYearColourPosition:
    def test_the_years_spread_above_misc_as_the_clusters_do(self):
        assert [colorscale.year_color_position(year, (2020, 2023)) for year in (2020, 2021, 2023)] == [0.25, 0.5, 1.0]


class TestFigureColours:
    @pytest.mark.parametrize("background, dark", [("black", True), ("#252526", True), ((37, 37, 38), True),
                                                   ("white", False), ("#e8e0d0", False)])
    def test_a_background_is_dark_where_white_stands_out_more_than_black(self, background, dark):
        assert colorscale.background_is_dark(background) is dark

    def test_the_foreground_is_black_on_light_and_the_app_s_gray_on_dark(self, monkeypatch):
        monkeypatch.setattr(colorscale.gui_config, "figure_text_color_on_dark", "#b4b4b4")
        assert colorscale.foreground_for("white") == "black"
        assert colorscale.foreground_for("#252526") == "#b4b4b4"

    def test_colours_take_the_range_for_their_background(self, monkeypatch):
        monkeypatch.setattr(colorscale.gui_config, "colormap_ranges", {"dark": (0.2, 1.0), "light": (0.0, 0.85)})
        assert colorscale.colormap_range_for("black") == (0.2, 1.0)
        assert colorscale.colormap_range_for("white") == (0.0, 0.85)
        assert colorscale.colormap_range_for((37, 37, 38)) == (0.2, 1.0), "the GUI config writes 0-255 integers"
        assert colorscale.colormap_range_for((255, 255, 255)) == (0.0, 0.85)

    def test_the_plot_takes_the_range_for_its_own_background(self):
        # With the shipped config: the plot is dark, so its colours come from the dark range.
        assert colorscale.colormap_range_for(colorscale.gui_config.plotter_background_color) == \
            tuple(colorscale.gui_config.colormap_ranges["dark"])


class TestBarValues:
    @staticmethod
    def dataset():
        from unpythonic.env import env
        years = [2020, 2021, 2021, 2022, 2023, 2023, 2023]
        labels = [0, 0, 1, 1, 2, 2, -1]
        entries = [env(year=str(y), current_label_id=c, cluster_id=c, visibility="shown") for y, c in zip(years, labels)]
        return env(sorted_entries=entries, sorted_labels=sorted(labels), year_bounds=(2020, 2023),
                   file_content=env(cluster_purities=[0.4, 0.9, 0.7]))

    def test_by_default_every_record_shown_counts(self):
        values = colorscale.bar_values(self.dataset(), "cluster")
        assert (values.groups, values.counts) == ([0, 1, 2], [2, 2, 2]), "Misc is not on the scale"

    def test_given_records_count_instead(self):
        values = colorscale.bar_values(self.dataset(), "cluster", data_idxs=[0, 4, 5, 6])
        assert values.counts == [1, 0, 2]

    def test_a_year_range_narrows_the_years_and_keeps_their_colours(self):
        ds = self.dataset()
        whole = colorscale.bar_values(ds, "year")
        narrowed = colorscale.bar_values(ds, "year", data_idxs=range(7), year_range=(2021, 2022))
        assert (narrowed.groups, narrowed.counts) == ([2021, 2022], [2, 1])
        assert narrowed.positions == whole.positions[1:3], "a year's colour does not depend on the range"

    def test_a_ranking_orders_the_clusters_and_colours_the_first_brightest(self):
        ds = self.dataset()
        by_purity = colorscale.bar_values(ds, "purity")
        assert by_purity.groups == [1, 2, 0], "purest first"
        assert by_purity.positions == sorted(by_purity.positions, reverse=True), "the first the brightest"
        assert by_purity.counts == [2, 2, 2]


class TestDescribeGroup:
    """A group's line says how many of its records are counted out of all of them, so that bars counted under a filter
    can be told from the groups' sizes."""

    def test_a_cluster_is_counted_out_of_its_size(self):
        line = colorscale.describe_group(TestBarValues.dataset(), "cluster", 2, 1, "selected")
        assert line.startswith("#2: 1 of 2 records selected"), line

    def test_a_year_is_counted_out_of_its_records(self):
        line = colorscale.describe_group(TestBarValues.dataset(), "year", 2023, 2, "shown in colour")
        assert line == "2023: 2 of 3 records shown in colour", "the Misc record of 2023 counts toward the year's total"

    def test_a_single_record_takes_the_singular(self):
        line = colorscale.describe_group(TestBarValues.dataset(), "year", 2020, 1, "selected")
        assert line == "2020: 1 of 1 record selected"
