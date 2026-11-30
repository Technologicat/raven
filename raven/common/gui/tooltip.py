"""A tooltip that resizes without ever rendering a frame at the wrong size.

**Reach for this when the text changes after the tooltip is built** — especially when the number of
lines changes, since that is what moves the window's edges. `dpg.add_tooltip` shows one frame at the
old size when its content changes, and on a tooltip that is already on screen the reader sees it: the
new text clipped by the old window. Raven's self-sizing captions are the case — a button whose tooltip
says what a click does *now*, or one carrying a flashed acknowledgment.

**For a caption that is written once and never touched again, `dpg.add_tooltip` is the right call.**
The glitch cannot reach it: a window ImGui has not laid out before is withheld for a frame and appears
already fitted, so a static tooltip has never been seen to flash on first hover. Using this class for
one costs a registration and a updater visit and buys nothing.

**Inside a modal, `dpg.add_tooltip` is the only option regardless.** A modal cannot spawn a window,
and being a window is exactly what makes this class work — so a modal's tooltips keep the glitch, and
there is currently nothing to be done about it.

The reasoning, and the measurements behind it, are in `dpg-notes.md` under *Window sizing*.

This module is licensed under the 2-clause BSD license, to facilitate integration anywhere.
"""

__all__ = ["Tooltip"]

import logging
logger = logging.getLogger(__name__)

import threading
from typing import Optional, Union

import dearpygui.dearpygui as dpg

from unpythonic import sym

from . import animation as gui_animation
from . import utils as guiutils

# Every tooltip that is currently on screen — membership means exactly `tooltip._shown`. The updater walks
# this rather than every tooltip in the app, because DPG has a hover handler but no un-hover handler:
# something has to notice that the mouse left, and the only tooltips that can need hiding are the ones
# already up. So a busy app pays for the one tooltip under the cursor, not for the two hundred it defines.
#
# `_on_hover` enrols and `_hide` removes, and `_hide` is the only way out: the updater calls it when the
# mouse leaves — which covers a *deleted* target too, since a missing item reports as not hovered — and
# `destroy` calls it for a tooltip being dismantled while the app keeps running.
_visible = set()

# Tooltips with a text change in flight. Separate from `_visible` because a change can be made to a tooltip
# that is *not* on screen, and it must still be settled — otherwise the next hover shows the stale size,
# which is the same glitch by a slower route.
_pending = set()

# Guards `_visible`, `_pending` and `_updater` — all three, and always together. The updater's lifetime is
# a property of the two queues (it exists exactly while there is something in them), so a decision about it
# read from one lock and the queues from another could never be made atomically.
#
# **The rule this module runs on: never call into the animator while holding this lock.** The render thread
# already takes them the other way round — `Animator.render_frame` holds the animator's lock across the
# whole pass, including its calls to our `render_frame` and `finish`, both of which take this one. So the
# order is `animator._lock` -> `_update_lock`, in that direction only. A site that took this lock and then
# asked the animator for anything would complete the cycle, and the thread it deadlocks is the one drawing
# the frames: the app comes up blank and never finishes starting.
#
# It is why `_note_work` builds the updater inside the lock but registers it outside.
_update_lock = threading.Lock()

# How many frames a text change is carried offscreen before the window is placed. Two, and both are needed
# for different reasons: the first is where autosize fits the window to its new content, out of sight, and
# the second is where `get_item_rect_size` catches up and starts reporting that new size.
#
# Placing on the first frame is what a reading of the autosize lag alone suggests, and it is wrong in a way
# that only shows near a viewport edge: the placement is computed from the size the tooltip *used* to be, so
# a caption that has just grown is put where the short one fitted, drawn once overflowing, and moved on the
# frame after. Measured 2026-08-20 on DPG 2.3.1 — `investigations/dpg-autosize/probe_settle_size.py` prints
# the reported size frame by frame.
_SETTLE_FRAMES = 2

# Deliberately not an `unpythonic.Singleton`, though the shape invites it. That class guarantees at most
# one instance *by reachability* — its registry holds weak references, so a replacement becomes
# constructible only once the old instance is actually collected. What this module needs is at most one
# *registered with the animator*, and the two come apart during exactly the hand-off the code below is
# built around: `Animator.render_frame` iterates `for animation in self._animations:` and calls `finish`
# inside that loop, so its loop variable still holds a strong reference to the stopped updater for the rest
# of the pass. `Singleton` would therefore refuse to construct the replacement, and refuse by raising
# `TypeError` on the hover thread, turning a benign race into a crash. Fail-fast is right for a programming
# error; this is not one.
#
# It would not have saved any of the locking either. `Singleton` guards *construction*, where the argument
# below turns on the enqueue and the liveness test being one critical section.
class _Updater(gui_animation.Animation):
    def __init__(self):
        """Carries each tooltip's pending text change forward, keeps the shown ones under the cursor, and
        hides the ones the mouse has left.

        One of these serves every tooltip in the app, and it runs only while there is something for it to
        do: `_note_work` starts one when a queue goes from empty to occupied, and it stops itself on the
        first frame it finds both queues empty. It is ambient, so a tooltip appearing is not the GUI *doing*
        something and an idle-framerate throttle is not held open by it.

        All three jobs live here because each needs a frame to have passed, and because the render loop
        already ticks the animator in every Raven app — so a tooltip needs nothing wired into the app that
        hosts it. It animates nothing: this is the module's per-frame tick, borrowed from the one place
        every Raven app already ticks something.

        A fresh instance per registration, rather than one built at import and re-registered, and that is
        load-bearing: identity is what lets a stopping updater tell itself apart from the successor that
        may already have replaced it. One reused instance would make the two indistinguishable and cost a
        generation counter to get back.
        """
        super().__init__(ambient=True)

    def render_frame(self, t: int) -> sym:
        global _updater
        with _update_lock:
            # Nothing to update, so stop rather than visit two empty sets forever. Vacating the slot here,
            # in the same critical section that observed the queues empty, is what makes the hand-off
            # safe: a thread that enqueues work takes this lock too, and so either it goes first — and we
            # then see its entry and keep running — or we go first, and its `_updater is None` test sees
            # the slot we just vacated and it starts a replacement. There is no third ordering, which is
            # why the enqueue and that test have to be one critical section rather than two.
            #
            # `is self` because the replacement may already be in the slot by the time the animator gets
            # around to calling our `finish`, and evicting it would leave the queues with no updater at all.
            if not _pending and not _visible:
                if _updater is self:
                    _updater = None
                return gui_animation.action_finish
            advancing = list(_pending)
            visible = list(_visible)
        for tooltip in advancing:
            tooltip._advance()
        for tooltip in visible:
            if tooltip.should_be_visible:
                tooltip._follow()
            else:
                tooltip._hide()
        return gui_animation.action_continue

    def finish(self) -> None:
        # Vacate the slot, so the next tooltip that appears starts a fresh updater instead of waiting
        # forever for one that is no longer running. Reached two ways: after our own `action_finish`
        # above, where the slot is already clear and this does nothing, and from `Animator.clear`, which
        # finalizes everything it holds at app teardown and in the tests that call it.
        #
        # `is self` for the same reason as above, and it is the whole of what makes the stale call safe:
        # an unguarded assignment here would let a updater that stopped seconds ago evict the one running
        # now, leaving work in the queues and nobody to do it.
        global _updater
        with _update_lock:
            if _updater is self:
                _updater = None

_updater = None  # the running instance, or `None` if there is nothing to update just now

def _note_work(queue: set, tooltip: "Tooltip") -> None:
    """Enrol `tooltip` in `queue` (`_visible` or `_pending`), starting the updater if none is running.

    The two steps are one critical section on purpose. Split, they leave a window in which the updater
    observes both queues empty and stops while this thread, seeing the slot still occupied, declines to
    start one — and the work sits in the queue with nothing to carry it out. Under one lock that ordering
    cannot arise: see the note on `_Updater.render_frame`.

    At most one updater is ever registered. The slot goes `None` -> instance only here, only when it was
    `None`, and only under the lock; it goes back to `None` only behind an `is self` check. The one
    interleaving that looks dangerous is closed by the animator rather than by us: when a updater decides
    to stop it is still inside `Animator.render_frame`, which holds the animator's lock for the rest of
    the pass — so the `add` below blocks until that pass has finished rebuilding its list without the
    stopping updater in it, and the replacement is appended after. Never two at once, which matters
    because two would call `_advance` twice per frame and drain `_settle_countdown` in a single frame,
    reinstating the mis-sized frame this whole module exists to prevent.
    """
    global _updater
    with _update_lock:
        queue.add(tooltip)
        if _updater is not None:  # one is already running, or is a moment away from being registered
            return
        _updater = _Updater()
        updater = _updater
    gui_animation.animator.add(updater)  # outside the lock, per the lock-order rule where it is declared

def _line_counts(*captions: str) -> tuple[int, ...]:
    """How many lines each of `captions` takes, an empty one none: what moves a tooltip's edges when it changes."""
    return tuple(caption.count("\n") + 1 if caption else 0 for caption in captions)


class Tooltip:
    def __init__(self,
                 target: Union[str, int],
                 text: str = "",
                 *,
                 note: str = "",
                 tag: Optional[str] = None,
                 wrap: int = -1,
                 offset: int | tuple[int, int] = (25, 10),
                 x_algorithm: str = "snap",
                 y_algorithm: str = "snap"):
        """A tooltip for `target`, whose text can change without a mis-sized frame.

        Use this instead of `dpg.tooltip` wherever the text changes while the tooltip may be on screen — a
        button whose tooltip caption is replaced by an acknowledgment, a status readout, anything that
        reports. A `dpg.tooltip` renders one frame at its previous size when its content changes, which
        reads as a glitch; this does not, and cannot, because it never lets that frame be seen.

        For a caption that is written once and never changes, `dpg.tooltip` is simpler and equivalent.

        **Not usable from inside a modal**, which cannot spawn a window — and this is a window, which is
        the whole reason it can be placed. A modal dialog's tooltips stay `dpg.tooltip` and keep the
        resize glitch; there is currently nothing to be done about that.

        `target`: DPG tag or ID. The widget this tooltip belongs to: it appears while the mouse is over
                  that widget, and goes away when the mouse leaves.

        `text`: the initial text. Change it later by assigning to `text`.

        `note`: secondary text beneath it, in `guiutils.DIM_TEXT_COLOR`, such as how to use the target; changed by
                assigning to `note`, as `text` is. Each of the two is left out while empty, so a tooltip can say
                only its note.

        `tag`: DPG tag for the tooltip window, if you want one. IDs are used internally either way.

        `wrap`: wrap width in pixels for the text, in `dpg.add_text`'s spelling: pixels from the start of
                the text until wrapping starts, or `-1` for no wrapping (the default). Note the window
                fits itself to the text, so an unwrapped tooltip is as wide as its longest line.

                `0` is not "no wrapping" — it wraps at zero pixels, which is one character per line.

        `offset`: how far from the mouse cursor to place the tooltip, in pixels: `(x, y)`, or one number
                  for both axes.

                  The default is where DPG puts its own tooltips, measured off the screen because DPG
                  reports a tooltip window's position through no API at all. Matching it is what lets a
                  tooltip migrated to this class sit exactly where the plain `dpg.tooltip` beside it does.
                  It is deliberately not square: DPG offsets further horizontally than vertically.

                  **Not decorative.** A tooltip is a separate window, so one placed under the cursor takes
                  the hover away from the widget beneath it — which is the very hover keeping the tooltip
                  open. Passing 0 makes a tooltip that flickers.

        `x_algorithm`, `y_algorithm`: how the tooltip is placed along each axis when the cursor is near an
                                      edge of the viewport. See `guiutils.compute_tooltip_position_scalar`
                                      for what each one does.

                                      Both default to `"snap"`, which places the tooltip at `offset` from
                                      the cursor whenever it fits there — the same rule on both axes, and
                                      the one DPG's own tooltips follow. What that buys beyond matching
                                      them is that the position does not depend on the tooltip's *size*,
                                      so a caption replaced by a shorter one stays where it was instead of
                                      sliding as it shrinks. `"smooth"` is the better choice where the
                                      caption is fixed and the cursor roams a large area — the plotter
                                      annotation in Raven-visualizer is the case it was written for.

        Two DPG widgets are public, for a caller that needs to paint the tooltip itself: `window` is the
        tooltip's window, and `caption` the text item inside it. `animation.flash_button` accepts a
        `Tooltip` in its `tooltip=` parameter and finds them itself, so reach for them directly only when
        building a `WidgetFlash` by hand.
        """
        self.target = target
        self.offset = (offset, offset) if isinstance(offset, int) else tuple(offset)
        self.x_algorithm = x_algorithm
        self.y_algorithm = y_algorithm
        self._shown = False
        self._pending_text = None  # queued by `text`, applied by `_advance` on the render thread
        self._pending_note = None  # ...and likewise by `note`
        self._settle_countdown = 0  # ...and placed once this many further frames have gone by offscreen
        self._resize_on_show = False  # the text changed while hidden, so the next hover settles it offscreen first
        self._text_lock = threading.Lock()

        # Explicit parents, no `with`: Raven-librarian builds a tooltip per chat message, from background
        # threads, and DPG's container stack is one process-wide global. See `dpg-notes.md`, "DPG parent
        # management".
        self.window = dpg.add_window(show=False,
                                     modal=False,
                                     no_title_bar=True,
                                     no_collapse=True,
                                     no_scrollbar=True,
                                     no_resize=True,
                                     no_move=True,
                                     no_focus_on_appearing=True,
                                     autosize=True,
                                     # Without this the window is at least ~100x100 whatever it holds, and
                                     # autosize will not shrink past it. A short tooltip then carries a
                                     # skirt of empty window — which is worse than it looks, because a DPG
                                     # window takes the mouse across its whole rect, so the skirt becomes a
                                     # dead zone over whatever is beneath.
                                     min_size=[1, 1],
                                     **({"tag": tag} if tag is not None else {}))
        self.wrap = wrap
        self.caption = dpg.add_text(text, wrap=wrap, show=bool(text), parent=self.window)
        self.note_caption = dpg.add_text(note, wrap=wrap, color=guiutils.DIM_TEXT_COLOR, show=bool(note),
                                         parent=self.window)

        # DPG has `add_item_hover_handler` and no un-hover counterpart, so appearing is event-driven and
        # disappearing is swept. Both halves are needed: a handler alone never learns that the mouse left.
        self.handler_registry = dpg.add_item_handler_registry()
        dpg.add_item_hover_handler(callback=self._on_hover, parent=self.handler_registry)
        with guiutils.nonexistent_ok():
            dpg.bind_item_handler_registry(target, self.handler_registry)

    def _get_should_be_visible(self) -> bool:
        """Whether the mouse is over `target` right now, and there is therefore a tooltip to show."""
        with guiutils.nonexistent_ok():
            return dpg.is_item_hovered(self.target)
        return False  # the target is gone, e.g. a chat view rebuilt under a hovered button

    should_be_visible = property(fget=_get_should_be_visible,
                                 doc="Whether the mouse is over `target` right now. Read-only.")

    def _get_text(self) -> str:
        """The text currently in the tooltip."""
        with guiutils.nonexistent_ok():
            return dpg.get_value(self.caption)
        return ""

    def _set_text(self, text: str) -> None:
        """Set the text, keeping the window's size correct on every frame that reaches the screen.

        Callable from any thread, including the render loop. The change is queued and applied by the updater,
        so this returns before the new text is on screen. A tooltip on screen takes it on the next frame where
        the number of lines stays the same, and over the next three where it changes; a hidden one takes the
        text on the next frame and resizes when it next appears.
        """
        with self._text_lock:
            self._pending_text = text
        _note_work(_pending, self)

    text = property(fget=_get_text, fset=_set_text,
                    doc="""The tooltip's text. Assigning to it resizes the window without a visible glitch.

                        Assignable from any thread. The assignment returns before the new text is on
                        screen. On a tooltip that is showing, a change keeping the number of lines lands on
                        the next frame, in place; one changing it takes the next three, since making the
                        window the right size for it, and being able to read that size back, takes a frame
                        each. A hidden tooltip puts no window on the screen for it: the text lands
                        on the next frame, and the resize happens offscreen when the tooltip next appears,
                        which delays that appearance by two frames.""")

    def _get_note(self) -> str:
        """The note currently in the tooltip."""
        with guiutils.nonexistent_ok():
            return dpg.get_value(self.note_caption)
        return ""

    def _set_note(self, note: str) -> None:
        """Set the note, as `_set_text` sets the text, which see."""
        with self._text_lock:
            self._pending_note = note
        _note_work(_pending, self)

    note = property(fget=_get_note, fset=_set_note,
                    doc="""Secondary text beneath the tooltip's text, in a dimmed colour; assigned as `text` is.""")

    def _advance(self) -> None:
        """Carry a queued text change one frame further. Called by the updater, on the render thread.

        Autosize fits a window to the content it measured on the *previous* frame, so a window whose text
        just changed is drawn once at the old size — clipped when the text grew, skirted when it shrank.
        The way around it is to let those frames happen where nobody is looking: park the window offscreen
        and show it *there* (a hidden item is not laid out at all, so hiding it merely postpones the bad
        frame), let `_SETTLE_FRAMES` pass, and only then bring it to the cursor. A tooltip that is not on
        screen only takes the text here; `_on_hover` does the parking when it next appears.

        Hence a small state machine rather than a wait. Waiting is the natural way to write this —
        `guiutils.wait_for_resize` exists for it — but the wait cannot be performed by the thread that
        renders the frames, and handing it to a worker leaves that worker inside DPG when the app tears
        down. See `investigations/dpg-autosize/`.
        """
        with self._text_lock:
            pending, self._pending_text = self._pending_text, None
            pending_note, self._pending_note = self._pending_note, None

        if pending is not None or pending_note is not None:
            applied = False
            with guiutils.nonexistent_ok():
                changes = [(item, value) for item, value in ((self.caption, pending), (self.note_caption, pending_note))
                           if value is not None and dpg.get_value(item) != value]
                if changes:
                    # Not shown: apply the text and leave the resize to the next hover. Showing the window
                    # here, even offscreen, gives it the keyboard focus for the frames it is up, whatever
                    # `no_focus_on_appearing` says (measured on DPG 2.3.1, see `dpg-notes.md`) — which took
                    # the caret from a field just asked for it, and closed a modal opening that same frame.
                    #
                    # Decided under the lock, so a hover landing meanwhile either sees the flag or has
                    # already set `_shown` and gets the offscreen settle below.
                    #
                    # A change keeping the number of lines is applied in place, with no settling: the one frame
                    # at the old size is a few characters wide of the new, which does not show, where hiding the
                    # tooltip to settle it does, as a blink on every change of a tooltip that reports as the mouse
                    # moves (seen on Raven-visualizer's colour bar, 2026-11-30).
                    before = _line_counts(dpg.get_value(self.caption), dpg.get_value(self.note_caption))
                    after = dict(((self.caption, dpg.get_value(self.caption)), (self.note_caption, dpg.get_value(self.note_caption))))
                    after.update(changes)
                    # Wrapped text can change its number of lines without a newline, so only unwrapped text has
                    # a shape that can be read off the strings.
                    same_shape = (self.wrap == -1 and
                                  before == _line_counts(after[self.caption], after[self.note_caption]))
                    with self._text_lock:
                        shown = self._shown
                        if not shown and not same_shape:
                            self._resize_on_show = True
                    if shown and same_shape:
                        for item, value in changes:
                            dpg.set_value(item, value)
                        return
                    if shown:
                        guiutils.park_offscreen(self.window)  # offscreen, but drawn
                    for item, value in changes:
                        dpg.set_value(item, value)
                        dpg.configure_item(item, show=bool(value))  # an empty caption would leave a blank line
                    if shown:
                        dpg.show_item(self.window)
                        applied = True
            if applied:
                with self._text_lock:
                    self._settle_countdown = _SETTLE_FRAMES
                return
            # Identical text, or a window that has gone away: nothing moves, so nothing needs to settle.
            # Any countdown already running is left to finish — it belongs to an earlier change that does.

        with self._text_lock:
            remaining, self._settle_countdown = self._settle_countdown, max(0, self._settle_countdown - 1)

        if remaining > 1:  # more settling to come, so renew the park: it lasts exactly one frame
            # Without this, every settling frame but the first is drawn back inside the viewport — ImGui
            # clamps a window whose position did not come through the API that frame, so the tooltip
            # appears as a 19 px corner of itself in the bottom right. See `guiutils.park_offscreen`.
            with guiutils.nonexistent_ok():
                guiutils.park_offscreen(self.window)

        if remaining == 1:  # the settle frames have been drawn; the reported size is now the new one
            with guiutils.nonexistent_ok():
                if self._shown and self.should_be_visible:
                    self._place()
                else:
                    dpg.hide_item(self.window)

        with self._text_lock:
            at_rest = self._pending_text is None and self._pending_note is None and not self._settle_countdown
        if at_rest:
            with _update_lock:
                _pending.discard(self)

    def _follow(self) -> None:
        """Keep the tooltip at its offset from the cursor as the mouse moves, the way DPG's own do.

        Called by the updater on every frame a tooltip is on screen.

        A tooltip with a text change in flight is left alone: it is parked offscreen on purpose until the
        frames that resize it have been drawn, and bringing it to the cursor before then is exactly the
        mis-sized frame this class exists to avoid.
        """
        with self._text_lock:
            mid_change = self._pending_text is not None or self._pending_note is not None or self._settle_countdown
        if mid_change:
            return
        with guiutils.nonexistent_ok():
            self._place()

    def _place(self) -> None:
        """Position the tooltip near the cursor. The window must already be correctly sized."""
        mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
        tooltip_w, tooltip_h = dpg.get_item_rect_size(self.window)
        dpg.set_item_pos(self.window,
                         [guiutils.compute_tooltip_position_scalar(algorithm=self.x_algorithm,
                                                                   cursor_pos=mouse_x,
                                                                   tooltip_size=tooltip_w,
                                                                   viewport_size=dpg.get_viewport_client_width(),
                                                                   offset=self.offset[0]),
                          guiutils.compute_tooltip_position_scalar(algorithm=self.y_algorithm,
                                                                   cursor_pos=mouse_y,
                                                                   tooltip_size=tooltip_h,
                                                                   viewport_size=dpg.get_viewport_client_height(),
                                                                   offset=self.offset[1])])

    def _on_hover(self, sender, app_data, user_data) -> None:
        """DPG GUI event handler: the mouse is over `target`. Fires every frame it stays there."""
        if self._shown:
            return
        with self._text_lock:
            upcoming, upcoming_note = self._pending_text, self._pending_note
        if not ((self.text if upcoming is None else upcoming) or (self.note if upcoming_note is None else upcoming_note)):
            return  # nothing to say: an empty caption would come up as an empty box
        with self._text_lock:
            in_flight = self._pending_text is not None or self._pending_note is not None or self._settle_countdown
            settle = self._resize_on_show and not in_flight
            self._resize_on_show = False
            self._shown = True
        placed = False
        with guiutils.nonexistent_ok():
            if in_flight or settle:  # the text changed since the window was last laid out, so resize it first
                guiutils.park_offscreen(self.window)
            else:
                self._place()
            dpg.show_item(self.window)
            placed = True
        if not placed:  # the target went away between the handler firing and the placement
            self._shown = False
            return
        if settle:
            with self._text_lock:
                self._settle_countdown = _SETTLE_FRAMES
            _note_work(_pending, self)
        _note_work(_visible, self)

    def _hide(self) -> None:
        """Take the tooltip off screen. Called by the updater once the mouse has left `target`."""
        with guiutils.nonexistent_ok():
            dpg.hide_item(self.window)
        self._shown = False
        with _update_lock:
            _visible.discard(self)

    def destroy(self) -> None:
        """Release the tooltip's window and handler registry.

        Not needed when the whole GUI is going away; this is for a tooltip that outlives its usefulness
        while the app keeps running.
        """
        self._hide()
        with self._text_lock:  # a change still in flight has nowhere to land now
            self._pending_text = None
            self._pending_note = None
            self._settle_countdown = 0
            self._resize_on_show = False
        with _update_lock:
            _pending.discard(self)
        with guiutils.nonexistent_ok():
            dpg.bind_item_handler_registry(self.target, 0)
        guiutils.maybe_delete_item(self.handler_registry)
        guiutils.maybe_delete_item(self.window)
