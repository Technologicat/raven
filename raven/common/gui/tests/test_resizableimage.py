"""Tests for `raven.common.gui.resizableimage`: what it reports before a window exists, which needs no GUI."""

from raven.common.gui import resizableimage


class TestAvailableSize:
    def test_until_the_margins_are_measured_the_default_size_is_available(self):
        image = resizableimage.ResizableImage(window="w", image="i", texture="t", texture_registry="r",
                                              default_size=(768, 768))
        assert not image.margins_known
        assert image.available_size() == (768, 768)
        assert image.display_size == (768, 768)
