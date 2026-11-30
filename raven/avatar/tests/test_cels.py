"""Tests for raven.avatar.cels — finding a character's add-on cels on disk."""

from raven.avatar import cels


def _touch(directory, *names):
    for name in names:
        (directory / name).write_bytes(b"")


class TestScanAddonCels:
    def test_finds_the_character_specific_cels_in_render_order(self, tmp_path):
        _touch(tmp_path, "aria.png", "aria_data1.png", "aria_tears1.png", "bob_blush1.png")
        found = cels.scan_addon_cels(str(tmp_path / "aria.png"))
        assert sorted(found) != ["tears1", "data1"], \
            "the fixture's cels sort alphabetically in render order, so it cannot tell the two orders apart"
        assert list(found) == ["tears1", "data1"]  # `supported_cels` order, not the alphabetical one
        assert found["tears1"] == str(tmp_path / "aria_tears1.png")

    def test_a_character_specific_animefx_cel_beats_the_generic_one(self, tmp_path):
        _touch(tmp_path, "aria.png", "aria_fx_exclaim1.png", "fx_exclaim1.png", "fx_notice1.png")
        found = cels.scan_addon_cels(str(tmp_path / "aria.png"))
        assert found["fx_exclaim1"] == str(tmp_path / "aria_fx_exclaim1.png")
        assert found["fx_notice1"] == str(tmp_path / "fx_notice1.png")  # no character-specific one, so the generic

    def test_unknown_cels_and_the_chat_icon_are_left_out(self, tmp_path):
        _touch(tmp_path, "aria.png", "aria_hat1.png", "aria_icon.png", "aria_blush1.png")
        assert list(cels.scan_addon_cels(str(tmp_path / "aria.png"))) == ["blush1"]

    def test_only_the_base_images_own_extension_counts(self, tmp_path):
        _touch(tmp_path, "aria.png", "aria_blush1.jpg")
        assert cels.scan_addon_cels(str(tmp_path / "aria.png")) == {}
