"""Tests for `raven.common.gui.tooltip`.

What these can reach is the tooltip's *bookkeeping*: that it builds a hidden window and binds a hover
handler, that "on screen" and enrolment in the updater's set cannot disagree, that a target deleted under a
showing tooltip takes it down, and that `destroy` releases what it took.

What they cannot reach is the resize itself, and the reason is worth stating so nobody adds a test that
hangs. Settling a new size means waiting for the window to be laid out, and a wait needs frames; frames need
a mapped viewport, which these tests deliberately do not have (see `test_animation.py`). What
*is* reachable is the two-frame state machine that applies a change, because it advances on animator ticks
rather than by waiting: `animator.render_frame()` drives it here exactly as the render loop would.
"""

import pytest

dpg = pytest.importorskip("dearpygui.dearpygui", reason="dearpygui not installed (GUI toolkit absent in CI)")

from raven.common.gui import animation, tooltip as tooltip_module  # noqa: E402 -- after importorskip by design
from raven.common.gui import utils as guiutils  # noqa: E402
from raven.common.gui.tooltip import Tooltip  # noqa: E402


@pytest.fixture(scope="module")
def dpg_context():
    """A DPG context with an unmapped viewport, torn down after the module."""
    dpg.create_context()
    dpg.create_viewport(width=400, height=300)  # never shown: these tests must not steal focus
    dpg.setup_dearpygui()
    yield
    dpg.destroy_context()


@pytest.fixture
def target(dpg_context):
    """A button to hang a tooltip on, in its own window."""
    with dpg.window() as window:
        button = dpg.add_button(label="b")
    yield button
    animation.animator.clear()
    tooltip_module._visible.clear()
    tooltip_module._pending.clear()
    dpg.delete_item(window)


class TestConstruction:
    def test_builds_a_hidden_window_holding_the_text(self, target):
        tip = Tooltip(target, "hello")
        assert dpg.does_item_exist(tip.window)
        assert not dpg.is_item_shown(tip.window)
        assert tip.text == "hello"

    def test_binds_a_hover_handler_to_the_target(self, target):
        """Appearing is event-driven; without this the tooltip could never come up."""
        tip = Tooltip(target)
        assert dpg.get_item_info(target)["handlers"] == tip.handler_registry

    def test_the_default_is_no_wrapping_in_dpgs_spelling(self, target):
        """`wrap` counts pixels, so the no-wrap sentinel is -1 and 0 wraps at zero — one character per line.

        The window fits itself to its text, so a tooltip that wraps at zero collapses to a one-glyph column
        the height of the whole caption. Nothing here renders, so only the value can be checked; the shape
        it produces on screen is unmistakable and was how this was found.
        """
        tip = Tooltip(target, "a caption long enough to wrap if it were going to")
        assert dpg.get_item_configuration(tip.caption)["wrap"] == -1

    def test_a_missing_target_is_not_fatal(self, dpg_context):
        """A chat view rebuild can delete the widget between deciding to build a tooltip and building it."""
        with dpg.window() as window:
            doomed = dpg.add_button(label="b")
        dpg.delete_item(doomed)
        tip = Tooltip(doomed, "orphan")  # must not raise
        assert not tip.should_be_visible
        dpg.delete_item(window)


class TestText:
    def test_setting_the_same_text_does_not_move_the_window(self, target):
        """Nothing changes size, so there is nothing to settle and no reason to park anything offscreen."""
        tip = Tooltip(target, "same")
        tip.text = "same"
        animation.animator.render_frame()
        assert tip.text == "same"
        assert not dpg.is_item_shown(tip.window), "never shown, not even offscreen"

    def test_setting_text_from_the_render_thread_neither_waits_nor_raises(self, target):
        """A flash restores its message from `finish`, which the animator calls on the render thread.

        Anything the animator ticks runs *inside* the render loop, so it must never wait for a frame — the
        thread that would have to draw it is the one waiting. Assignment therefore queues rather than
        blocks, and must not raise either: this is an ordinary caller, not a misuse. pytest runs on the main
        thread, which is the render thread by Raven's convention, so getting here at all exercises it.
        """
        tip = Tooltip(target, "before")
        tip.text = "after"  # returns immediately; the updater carries it

    def test_a_queued_change_to_a_shown_tooltip_lands_over_the_next_three_frames(self, target, monkeypatch):
        """One tick to apply it offscreen, `_SETTLE_FRAMES` more there, and it is placed on the last of them.

        The offscreen step is the whole trick, so it is what the first tick has to do: parking the window
        where the mis-sized frames cannot be seen, rather than skipping frames that have to happen
        somewhere. Two of them are needed and not one — see `_SETTLE_FRAMES`.
        """
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        tip = Tooltip(target, "before")
        tip._on_hover(None, None, None)
        tip.text = "after,\nover two lines"  # a change of line count: one that keeps it lands in place, below
        assert tip.text == "before", "queued, not yet applied"
        assert tip in tooltip_module._pending

        animation.animator.render_frame()
        assert tip.text == "after,\nover two lines", "applied, and the window is resizing offscreen"
        assert dpg.get_item_pos(tip.window)[1] >= dpg.get_viewport_client_height(), "parked while it resizes"

        for _ in range(tooltip_module._SETTLE_FRAMES - 1):
            animation.animator.render_frame()
            assert tip in tooltip_module._pending, "still in flight until the reported size has caught up"

        animation.animator.render_frame()
        assert tip not in tooltip_module._pending, "settled"
        assert dpg.is_item_shown(tip.window), "and on screen, since the target is still hovered"
        assert dpg.get_item_pos(tip.window)[1] < dpg.get_viewport_client_height(), "placed at the cursor"

    def test_it_is_not_placed_while_the_reported_size_is_still_the_old_one(self, target, monkeypatch):
        """`get_item_rect_size` catches up a frame later than the window itself does.

        Placing as soon as the window has been laid out therefore computes the position from the size the
        tooltip *used* to be. It looks harmless in the middle of the viewport, where the answer is
        cursor-plus-offset either way — and near an edge it decides above-the-cursor versus below, so a
        caption that has just grown is put where the short one fitted and moved on the frame after. That is
        one visibly misplaced frame, reported from Librarian's copy-conversation button.

        The lag is faked here, since nothing in this context renders.
        """
        near_the_bottom = (100.0, dpg.get_viewport_client_height() - 60)
        monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=True: near_the_bottom)
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        reported = [(200, 30)]  # one line; the whole point is that this changes late
        monkeypatch.setattr(dpg, "get_item_rect_size", lambda item: reported[0])

        tip = Tooltip(target, "one line")
        tip._on_hover(None, None, None)

        tip.text = "three\nlines\nof it"
        animation.animator.render_frame()  # applied, parked offscreen
        animation.animator.render_frame()  # the window has resized by now, but the report has not
        assert dpg.get_item_pos(tip.window)[1] >= dpg.get_viewport_client_height(), "still parked, not placed by a stale size"

        reported[0] = (200, 90)  # ...and only now does the report catch up
        animation.animator.render_frame()

        flipped_above_the_cursor = near_the_bottom[1] - tip.offset[1] - reported[0][1]
        assert dpg.get_item_pos(tip.window)[1] == pytest.approx(flipped_above_the_cursor)

    def test_a_change_to_an_unhovered_tooltip_never_shows_its_window(self, target, monkeypatch):
        """A tooltip nobody is looking at must not put a window on the screen, even an offscreen one.

        Showing a window takes the keyboard focus for the frames it is up, whatever its
        `no_focus_on_appearing` says — so a flashed message landing in an unhovered tooltip took the caret
        away from a text field that had just been asked for it, and closed a modal dialog opening in the
        same frame. The text is applied at once instead, and the resize waits for the next hover.
        """
        shown = []
        real_show_item = dpg.show_item
        monkeypatch.setattr(dpg, "show_item", lambda item: (shown.append(item), real_show_item(item)))

        tip = Tooltip(target, "before")
        tip.text = "after"
        for _ in range(tooltip_module._SETTLE_FRAMES + 2):
            animation.animator.render_frame()

        assert tip.text == "after", "applied"
        assert tip.window not in shown, "the window was shown although nothing hovers the target"
        assert tip not in tooltip_module._pending, "nothing left in flight"

    def test_a_change_made_while_unhovered_is_settled_when_the_tooltip_next_appears(self, target, monkeypatch):
        """Otherwise the next hover draws one frame at the old size, which is the glitch this class exists for."""
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        tip = Tooltip(target, "one line")
        tip.text = "three\nlines\nof it"
        animation.animator.render_frame()  # applied while nothing is hovering

        tip._on_hover(None, None, None)
        assert dpg.is_item_shown(tip.window)
        assert dpg.get_item_pos(tip.window)[1] >= dpg.get_viewport_client_height(), "appears offscreen first"
        assert tip in tooltip_module._pending, "and settles there"

        for _ in range(tooltip_module._SETTLE_FRAMES):
            animation.animator.render_frame()
        assert tip not in tooltip_module._pending
        assert dpg.get_item_pos(tip.window)[1] < dpg.get_viewport_client_height(), "then placed at the cursor"

    def test_a_hover_with_no_change_since_the_last_one_is_placed_at_once(self, target, monkeypatch):
        """The settling costs two frames of latency, so a tooltip whose text has not changed does not pay it."""
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        tip = Tooltip(target, "static")
        tip._on_hover(None, None, None)
        assert dpg.get_item_pos(tip.window)[1] < dpg.get_viewport_client_height()
        assert tip not in tooltip_module._pending


class TestVisibility:
    def test_showing_enrols_and_hiding_removes(self, target):
        """The updater's set means exactly "currently on screen"; the two must not be able to disagree."""
        tip = Tooltip(target, "hi")
        tip._on_hover(None, None, None)
        assert tip._shown and tip in tooltip_module._visible

        tip._hide()
        assert not tip._shown and tip not in tooltip_module._visible
        assert not dpg.is_item_shown(tip.window)

    def test_a_tooltip_with_nothing_to_say_stays_down(self, target):
        # The control is the test above: the same hover, with a caption, shows the tooltip.
        tip = Tooltip(target, "")
        tip._on_hover(None, None, None)
        assert not tip._shown and not dpg.is_item_shown(tip.window)

    def test_text_on_its_way_counts_as_something_to_say(self, target):
        tip = Tooltip(target, "")
        tip.text = "arriving"
        tip._on_hover(None, None, None)
        assert tip._shown

    def test_the_updater_takes_down_a_tooltip_whose_target_vanished(self, target):
        """The case with no un-hover event to rely on: nothing will ever report the mouse leaving.

        A deleted target reports as not hovered, so the same pass that handles an ordinary mouse-out
        handles this too — which is the reason the update is driven by state rather than by event.
        """
        tip = Tooltip(target, "hi")
        tip._on_hover(None, None, None)
        assert tip in tooltip_module._visible

        dpg.delete_item(target)
        animation.animator.render_frame()

        assert not tip._shown
        assert tip not in tooltip_module._visible

    def test_a_shown_tooltip_follows_the_cursor(self, target, monkeypatch):
        """DPG's own tooltips hold a constant offset from the cursor; one that stays where it popped up
        reads as stuck to the screen rather than attached to the mouse.

        Hover and cursor position are both faked, because this context renders no frames: nothing is really
        hovered, and the mouse never moves.
        """
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=True: (100.0, 100.0))
        tip = Tooltip(target, "hi")
        tip._on_hover(None, None, None)
        where_it_popped_up = list(dpg.get_item_pos(tip.window))

        monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=True: (250.0, 180.0))
        animation.animator.render_frame()

        assert list(dpg.get_item_pos(tip.window)) != where_it_popped_up

    def test_a_tooltip_mid_resize_is_not_dragged_to_the_cursor(self, target, monkeypatch):
        """It is parked offscreen on purpose until the frame that resizes it has been drawn.

        Following the cursor before then would put it on screen at the size of what it said before, which
        is the one frame this whole class exists to prevent.
        """
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=True: (100.0, 100.0))
        tip = Tooltip(target, "hi")
        tip._on_hover(None, None, None)

        tip.text = "a considerably longer caption,\nover two lines"
        animation.animator.render_frame()  # applies the text and parks the window offscreen

        parked = list(dpg.get_item_pos(tip.window))
        assert parked[0] >= dpg.get_viewport_client_width(), "parked, not placed"

    def test_placement_does_not_depend_on_the_tooltips_size(self, target, monkeypatch):
        """A three-line caption replaced by a one-line one must not slide as it shrinks.

        The resize is invisible by construction; a placement rule that reads the size would then move the
        tooltip on the frame after, which puts a visible jump back in a different place. Both axes default
        to "snap" — cursor plus offset — for this, and it is what DPG's own tooltips do.
        """
        # The cursor sits at the middle of the viewport, where "smooth" weights its two candidate positions
        # equally and so disagrees with "snap" by the most. Near an edge that weight goes to zero and the
        # two rules agree whatever the size — a test placed there passes against either of them.
        #
        # Asked for, rather than assumed from the fixture's `create_viewport`: an unshown viewport reports
        # its *client* size as DPG's built-in default, so the middle is not where the fixture's numbers say.
        middle = (dpg.get_viewport_client_width() / 2, dpg.get_viewport_client_height() / 2)
        monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=True: middle)
        tip = Tooltip(target, "hi")

        monkeypatch.setattr(dpg, "get_item_rect_size", lambda item: (150, 90))  # three lines
        tip._place()
        where_the_long_caption_sat = list(dpg.get_item_pos(tip.window))

        monkeypatch.setattr(dpg, "get_item_rect_size", lambda item: (150, 30))  # one line
        tip._place()

        assert list(dpg.get_item_pos(tip.window)) == where_the_long_caption_sat

    def test_a_second_hover_while_already_up_does_not_re_enrol(self, target):
        """The hover handler fires every frame the mouse stays put, so it has to be idempotent."""
        tip = Tooltip(target, "hi")
        tip._on_hover(None, None, None)
        tip._on_hover(None, None, None)
        assert len([t for t in tooltip_module._visible if t is tip]) == 1


class TestTeardown:
    def test_destroy_releases_the_window_and_the_registry(self, target):
        tip = Tooltip(target, "bye")
        window, registry = tip.window, tip.handler_registry
        tip.destroy()
        assert not dpg.does_item_exist(window)
        assert not dpg.does_item_exist(registry)

    def test_destroy_while_showing_leaves_nothing_enrolled(self, target):
        """Otherwise the updater would keep a dead tooltip alive by holding the only reference to it."""
        tip = Tooltip(target, "bye")
        tip._on_hover(None, None, None)
        tip.destroy()
        assert tip not in tooltip_module._visible


class TestUpdaterLifetime:
    """The updater runs exactly while `_visible` or `_pending` has something in it.

    These pin the two halves of the hand-off separately, which is what a test can reach: that a updater
    starts when work appears and stops when it runs out, and that a stopped one cannot evict its
    replacement. The *interleaving* of those halves is argued from the single critical section in
    `tooltip.py` rather than measured here — a scheduler cannot be asked to reproduce a chosen ordering,
    so a test that appeared to check it would only be reporting which one it happened to get.
    """

    @pytest.fixture(autouse=True)
    def clean_slate(self):
        """No updater before or after, so a test neither inherits one nor leaves one for the next."""
        animation.animator.clear()
        assert tooltip_module._updater is None, "clearing the animator left a updater in the slot"
        yield
        animation.animator.clear()

    def test_work_appearing_starts_a_updater(self, target):
        tip = Tooltip(target, "hello")
        assert tooltip_module._updater is None, "building a tooltip is not itself work to do"
        tip._on_hover(None, None, None)
        assert tooltip_module._updater is not None
        assert animation.animator.active_count == 1

    def test_a_second_enrolment_does_not_start_a_second_updater(self, target):
        """Two updaters would call `_advance` twice per frame, draining `_settle_countdown` in one frame
        and reinstating the mis-sized frame the module exists to prevent."""
        tip = Tooltip(target, "hello")
        tip._on_hover(None, None, None)
        first = tooltip_module._updater
        tip.text = "a change, which enrols it in the other queue as well"
        assert tooltip_module._updater is first
        assert animation.animator.active_count == 1

    def test_the_updater_stops_once_both_queues_are_empty(self, target):
        tip = Tooltip(target, "hello")
        tip._on_hover(None, None, None)
        updater = tooltip_module._updater

        # The control. Without it the assertions below would hold just as well for a updater that stops
        # unconditionally, and this fixture could not tell that from one that stops when out of work.
        assert updater.render_frame(t=0) is animation.action_continue, \
            "a updater with a tooltip on screen stopped anyway, so the emptiness test is not what decided"
        assert tooltip_module._updater is updater

        tip._hide()
        assert not tooltip_module._visible and not tooltip_module._pending
        assert updater.render_frame(t=0) is animation.action_finish
        assert tooltip_module._updater is None, "the slot must be free for the next tooltip to fill"

    def test_work_after_a_stop_starts_a_fresh_updater(self, target):
        tip = Tooltip(target, "hello")
        tip._on_hover(None, None, None)
        first = tooltip_module._updater
        tip._hide()
        first.render_frame(t=0)  # out of work: stops, vacating the slot

        tip._on_hover(None, None, None)
        assert tooltip_module._updater is not None, "work appeared and nothing was started to carry it out"
        assert tooltip_module._updater is not first

    def test_a_superseded_updater_does_not_evict_its_replacement(self, target):
        """`Animator.clear` finalizes everything it holds, so a stale `finish` can land after a successor
        has taken the slot. Unguarded, it would leave work in the queues and nobody to carry it out."""
        tip = Tooltip(target, "hello")
        tip._on_hover(None, None, None)
        first = tooltip_module._updater
        tip._hide()
        first.render_frame(t=0)  # stops
        tip._on_hover(None, None, None)
        second = tooltip_module._updater
        assert second is not first, "the fixture never produced a successor, so there is nothing to evict"

        first.finish()  # arriving late, after the replacement is already in the slot
        assert tooltip_module._updater is second, "a stopped updater evicted the one running now"


class TestNote:
    def test_a_note_is_a_dimmed_second_caption(self, target):
        tip = Tooltip(target, "value", note="how to use it")
        assert tip.note == "how to use it"
        assert dpg.is_item_shown(tip.note_caption) and dpg.is_item_shown(tip.caption)
        color = dpg.get_item_configuration(tip.note_caption)["color"][:3]  # DPG reports it in [0, 1], as a float32
        assert color == pytest.approx([c / 255 for c in guiutils.DIM_TEXT_COLOR], abs=1e-6)

    def test_an_empty_caption_is_left_out(self, target):
        tip = Tooltip(target, "", note="help only")
        assert not dpg.is_item_shown(tip.caption), "no blank line where the empty text would be"
        assert dpg.is_item_shown(tip.note_caption)

    def test_a_note_alone_is_something_to_say(self, target):
        # The control is `test_a_tooltip_with_nothing_to_say_stays_down`: no text and no note stays down.
        tip = Tooltip(target, "", note="help only")
        tip._on_hover(None, None, None)
        assert tip._shown

    def test_a_note_change_to_a_shown_tooltip_settles_offscreen_like_a_text_change(self, target, monkeypatch):
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        tip = Tooltip(target, "value")
        tip._on_hover(None, None, None)
        tip.note = "a second line"
        assert tip.note == "", "queued, not yet applied"
        animation.animator.render_frame()
        assert tip.note == "a second line" and dpg.is_item_shown(tip.note_caption)
        assert dpg.get_item_pos(tip.window)[1] >= dpg.get_viewport_client_height(), "parked while it resizes"
        for _ in range(tooltip_module._SETTLE_FRAMES):
            animation.animator.render_frame()
        assert tip not in tooltip_module._pending, "settled"

    def test_emptying_the_text_hides_its_caption(self, target):
        tip = Tooltip(target, "value", note="help")
        tip.text = ""
        animation.animator.render_frame()
        assert not dpg.is_item_shown(tip.caption)


class TestInPlaceChange:
    def test_a_change_keeping_the_line_count_lands_in_place_without_hiding(self, target, monkeypatch):
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        tip = Tooltip(target, "#5: 12 records")
        tip._on_hover(None, None, None)
        tip.text = "#6: 1 record"
        animation.animator.render_frame()
        assert tip.text == "#6: 1 record"
        assert dpg.get_item_pos(tip.window)[1] < dpg.get_viewport_client_height(), "not parked: no blink"
        assert tip not in tooltip_module._pending or not tip._settle_countdown, "nothing to settle"

    def test_a_change_of_line_count_still_settles_offscreen(self, target, monkeypatch):
        """Control for the test above: the same tooltip, the same change of words, with a line more."""
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        tip = Tooltip(target, "#5: 12 records")
        tip._on_hover(None, None, None)
        tip.text = "#6: 1 record\nand a second line"
        animation.animator.render_frame()
        assert dpg.get_item_pos(tip.window)[1] >= dpg.get_viewport_client_height(), "parked while it resizes"

    def test_wrapped_text_always_settles(self, target, monkeypatch):
        """Its line count can change without a newline, so the strings cannot say it kept its shape."""
        monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
        tip = Tooltip(target, "short", wrap=100)
        tip._on_hover(None, None, None)
        tip.text = "a caption long enough to wrap at a hundred pixels, which it will"
        animation.animator.render_frame()
        assert dpg.get_item_pos(tip.window)[1] >= dpg.get_viewport_client_height(), "parked while it resizes"
