"""Unit tests for raven.visualizer.dragselect: the geometry and the combining, which need no plot.

The drag itself reads the mouse from a rendered plot, so it is checked in the running app; what is pinned here is
what a stroke selects, and how that combines with the selection the drag started from.
"""

import numpy as np

import pytest

dragselect = pytest.importorskip("raven.visualizer.dragselect")


class TestCombine:
    BASE = [1, 2, 3, 4]
    STROKE = [3, 4, 5]

    @pytest.mark.parametrize("mode, expected", [("replace", [3, 4, 5]),
                                                ("add", [1, 2, 3, 4, 5]),
                                                ("subtract", [1, 2]),
                                                ("intersect", [3, 4])])
    def test_each_mode_combines_the_stroke_with_the_base(self, mode, expected):
        assert dragselect.combine(self.BASE, self.STROKE, mode).tolist() == expected

    def test_intersect_keeps_what_the_whole_stroke_covered(self):
        # A stroke combined once, as a whole: the selected records found anywhere along it stay. Combining it
        # piecewise, each piece against the result of the last, keeps only those under the final piece.
        pieces = [[1], [2], [3]]
        stroke = sorted(set().union(*pieces))
        assert dragselect.combine(self.BASE, stroke, "intersect").tolist() == [1, 2, 3]
        piecewise = self.BASE
        for piece in pieces:
            piecewise = dragselect.combine(piecewise, piece, "intersect")
        assert piecewise.tolist() == [], "the piecewise reading should differ, or this test tells the two apart by nothing"

    def test_result_is_an_index_array_even_when_empty(self):
        result = dragselect.combine([1], [1], "subtract")
        assert result.dtype.kind == "i" and len(result) == 0

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            dragselect.combine([], [], "xor")


class TestPointsInRectangle:
    POINTS = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [1.0, 3.0]])

    def test_corners_in_either_order_and_edges_inside(self):
        forward = dragselect.points_in_rectangle(self.POINTS, (0.5, 0.5), (2.0, 2.0))
        backward = dragselect.points_in_rectangle(self.POINTS, (2.0, 2.0), (0.5, 0.5))
        assert forward.tolist() == backward.tolist() == [1, 2]


class TestPointsInPolygon:
    POINTS = np.array([[0.5, 0.5], [2.0, 0.5], [0.5, 2.0], [1.5, 1.5]])

    def test_a_triangle_closes_itself(self):
        triangle = [(0.0, 0.0), (2.5, 0.0), (0.0, 2.5)]  # the hypotenuse x + y = 2.5 is the closing edge
        assert dragselect.points_in_polygon(self.POINTS, triangle).tolist() == [0, 1, 2]

    def test_fewer_than_three_vertices_enclose_nothing(self):
        assert dragselect.points_in_polygon(self.POINTS, [(0.0, 0.0), (5.0, 5.0)]).tolist() == []


class TestSegmentSamples:
    def test_spacing_and_ends(self):
        samples = dragselect.segment_samples((0.0, 0.0), (10.0, 0.0), step_pixels=10.0,
                                             pixels_per_data_unit_x=5.0, pixels_per_data_unit_y=5.0)
        assert samples[-1] == (10.0, 0.0), "the end point is included"
        assert (0.0, 0.0) not in samples, "the start point is the previous segment's end"
        assert len(samples) == 5, "50 pixels at most 10 apart"

    def test_spacing_is_on_screen_not_in_data_space(self):
        # The same data-space segment, ten times as many pixels per unit along y: ten times the samples.
        wide = dragselect.segment_samples((0.0, 0.0), (0.0, 1.0), step_pixels=10.0,
                                          pixels_per_data_unit_x=10.0, pixels_per_data_unit_y=10.0)
        tall = dragselect.segment_samples((0.0, 0.0), (0.0, 1.0), step_pixels=10.0,
                                          pixels_per_data_unit_x=10.0, pixels_per_data_unit_y=100.0)
        assert (len(wide), len(tall)) == (1, 10)

    def test_a_standing_mouse_still_gives_its_point(self):
        assert dragselect.segment_samples((1.0, 1.0), (1.0, 1.0), step_pixels=10.0,
                                          pixels_per_data_unit_x=1.0, pixels_per_data_unit_y=1.0) == [(1.0, 1.0)]
