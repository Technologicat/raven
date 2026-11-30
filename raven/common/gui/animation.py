"""General framework for DPG GUI animations.

Anything that changes over frames — a flash, a glide, a pulsating glow, a request repeated until it lands —
is an `Animation` registered with the global `animator`. Each Raven app's render loop calls
`animator.render_frame()` once per frame, just before `dpg.render_dearpygui_frame()`, and the animator calls
`render_frame(t)` on every registered animation in turn, on the render thread.

To write one, subclass `Animation`:

- `__init__`: call `super().__init__(ambient=...)` first. `ambient=True` marks an animation that belongs to the
  GUI's resting state (an indicator that pulsates for as long as it exists); the default, transient, says
  something is happening, and holds the app at full frame rate while it runs (`Animator.transient_count`).
- `render_frame(self, t)`: draw one frame. `t` is `time.monotonic_ns()` at the start of the frame, and
  `self.t0` is when the animation was added. Return `action_continue` to be called again next frame,
  `action_finish` to end and have `finish` called, or `action_cancel` to end without it.
- `finish(self)`: put back whatever the animation borrowed or built. Called on `action_finish` and by
  `animator.cancel`.

Then `animator.add(MyAnimation(...))`, from any thread. `FocusRequest` is the smallest complete example;
`WidgetFlash` shows borrowing a widget's state and giving it back.
"""

__all__ = ["action_continue", "action_finish", "action_cancel",  # return values for `render_frame`
           "Animator", "animator",  # controller and its global instance (need only one per app)
           "Animation", "Overlay",  # base classes
           "Dimmer",  # overlays
           "WidgetFlash", "flash_button", "flash_delete_confirmation", "highlight_widget", "set_text_under_flash",  # the flash animation, its three conveniences, and writing to a widget one has borrowed
           "FocusRequest", "give_focus", "give_caret",  # putting the focus on a widget, or the caret in a text field, against whatever else claims focus
           "GlyphAtlasRefresh",  # a one-off repair of the font atlas, which every app adds before its render loop
           "SmoothScrolling", "WidgetSwap",  # animations: a glide, and a swap that holds the view still
           "pulsating_alpha", "pulsation_envelope",  # utilities: the alpha a pulsating animation yields, and the curve it follows
           "PulsatingColor",  # ...which this one uses
           "WHEEL_SETTLE_FRAMES", "ScrollEndFlasher"]  # the wheel-settle delay, and the animated overlay that uses it

import logging
logger = logging.getLogger(__name__)

import math
import threading
import time
from typing import Callable, Optional, Sequence, Tuple, Union

from unpythonic import box, sym
from unpythonic.env import env  # the class; `from unpythonic import env` gets the submodule of that name

from ..smoothvalue import SmoothInt, CALIBRATION_FPS

import dearpygui.dearpygui as dpg

from .. import color as common_color  # aliased: `color` is a parameter name here
from .. import numutils

from ...vendor.DearPyGui_Markdown import font_attributes as markdown_fonts

from . import utils as guiutils

# --------------------------------------------------------------------------------
# Animation mechanism

action_continue = sym("continue")  # keep rendering
action_finish = sym("finish")  # end animation, call the `finish` method
action_cancel = sym("cancel")  # end animation without calling the `finish` method

class Animator:
    def __init__(self):
        """A simple animation manager.

        Raven's customized render loop calls our `render_frame` once per frame,
        to update any animations that are running.

        Use the global `animator` instance from this module; don't create your own.
        """
        self._animations = []
        self._lock = threading.RLock()

    def add(self, animation: "Animation") -> "Animation":
        """Register a new `Animation` instance, so that our `render_frame` will call its `render_frame` method.

        Its start time `animation.t0` is set automatically to the current time as returned by `time.monotonic_ns()`.

        For convenience, returns `animation`.
        """
        with self._lock:
            animation.reset()  # set the animation start time
            self._animations.append(animation)
        return animation

    def cancel(self, animation: "Animation", finalize: bool = True) -> "Animation":
        """Terminate a running `Animation` instance.

        `animation`: One of the animations registered using `add`.

        `finalize`: If `True` (default), call the `finish` method of the animation before removing it.

                    In some special cases, it can be useful to set this to `False` to reduce flicker,
                    if the old animation is immediately replaced by a new one of the same type,
                    targeting the same GUI element (so no need to hide/re-show).

        Note that when an animation finishes normally, it is automatically removed. This is meant for
        immediately stopping and removing an animation that has not finished yet.

        For convenience, returns `animation`.
        """
        with self._lock:
            if finalize:
                animation.finish()
            try:
                self._animations.remove(animation)  # uses default comparison by `id()` since `Animation` has no `__eq__` operator
            except ValueError:  # not in list
                logger.debug(f"Animator.cancel: specified {animation} is not in the animation registry (maybe already finished?), skipping removal.")
        return animation

    def render_frame(self) -> None:
        """Render one frame of each registered animation, in the order they were registered.

        Each animation whose `render_frame` returns `action_finish` is considered finished.
        Each finished animation gets its `finish` method called automatically.

        After all registered animations have had a frame rendered, the animation registry is updated
        to remove any animations that are no longer running.

        This should be called in your DPG render loop::

            while dpg.is_dearpygui_running():
                animator.render_frame()
                dpg.render_dearpygui_frame()
        """
        with self._lock:
            time_now = time.monotonic_ns()
            running_animations = []
            # Over a *snapshot*, because an animation's `render_frame` is allowed to register or cancel
            # animations, and our lock is reentrant, so those land in this very list while it is being
            # walked. Iterating the live list then loses whichever animation happened to sit after a
            # removal: the index-based iterator skips it, so it never reaches `running_animations` and the
            # rebuild below drops it — with no `finish`, no exception and nothing logged.
            #
            # `ScrollEndFlasher.show` does exactly that from inside `SmoothScrolling.render_frame`, so
            # every scroll that reached an end silently killed the animation next to it in the list. The
            # reentrant lock is what let it happen quietly: a plain `Lock` would have deadlocked at the
            # `cancel`, loudly, the first time a view scrolled to its end.
            snapshot = list(self._animations)
            for animation in snapshot:
                # An animation whose widgets have been deleted draws into nothing, every frame, for as
                # long as it stays registered. Unguarded, that is fatal — the error leaves this loop, the app's
                # render loop catches it, and the app exits — and it names the animation that happened to
                # be next in the list rather than the one at fault, since the list outlives any one of the
                # widgets in it.
                #
                # So: drop it, and say which one. Dropping without `finish` is `action_cancel`'s meaning
                # and is the only safe choice here, `finish` being the method most likely to touch the
                # very widgets that just turned out to be gone.
                #
                # This catches *unguarded* escapes only. An animation that expects its widget to come and
                # go — a view rebuilt mid-draw — guards its own drawing and never reaches here, which is
                # what keeps this an error rather than a routine event.
                #
                # Which is why it is not the only guard. This one can only fire on a leak that *faults*,
                # and a leaked animation faults only if it happens to touch a deleted widget — so one
                # that merely accumulates is invisible here, and stays invisible until the day something
                # it draws into goes away. The test suite carries the other half, in the root
                # `conftest.py`: no test module may finish with animations still registered.
                # Any other error in an animation is dropped the same way, logged with its traceback: one
                # faulty animation must not end the render loop and take the app down with it, which is
                # what an escaping exception here does.
                try:
                    with guiutils.nonexistent_ok() as nok:
                        action = animation.render_frame(t=time_now)
                except Exception as exc:
                    logger.error(f"Animator.render_frame: {type(animation).__name__}@0x{id(animation):x} "
                                 f"raised {type(exc)}: {exc}; dropping it.", exc_info=True)
                    continue
                if nok.errored:
                    # `nok.detail` names the widget and the line that asked for it. Carried here rather
                    # than left to the DEBUG line `nonexistent_ok` also writes, because debug logging is
                    # normally off — and the identity is the whole value of the message.
                    logger.error(f"Animator.render_frame: {type(animation).__name__}@0x{id(animation):x} "
                                 f"drew into a widget that no longer exists; dropping it. Something built "
                                 f"it and deleted its widgets without cancelling it. {nok.detail}")
                    continue
                if action is action_continue:
                    running_animations.append(animation)
                elif action is action_finish:
                    try:
                        animation.finish()
                    except Exception as exc:
                        logger.error(f"Animator.render_frame: {type(animation).__name__}@0x{id(animation):x} "
                                     f"raised {type(exc)}: {exc} while finishing; it is dropped either way.", exc_info=True)
                elif action is action_cancel:
                    pass  # when cancelled, do nothing, just remove the animation
                else:  # a programming error, but not one worth the app: drop it, as for any other fault
                    logger.error(f"Animator.render_frame: {type(animation).__name__}@0x{id(animation):x} returned unknown action {action}, expected `action_continue`, `action_finish` or `action_cancel`; dropping it.")
            # The rebuild has to honour whatever the loop itself did to the registry, which is why it is
            # not simply `running_animations`. A snapshot alone would resurrect an animation cancelled
            # mid-loop — it is still in the snapshot, so it renders after its cancellation and comes back
            # as a survivor — and would forget one added mid-loop, which is not in the snapshot at all.
            #
            # Identity, not equality: `Animation` defines no `__eq__`, and two of them comparing equal by
            # accident would silently drop one.
            registered_now = {id(animation) for animation in self._animations}
            survivors = [animation for animation in running_animations if id(animation) in registered_now]
            seen = {id(animation) for animation in snapshot}
            added_during_frame = [animation for animation in self._animations if id(animation) not in seen]
            self._animations[:] = survivors + added_during_frame

    @property
    def active_count(self) -> int:
        """Number of currently registered (running) animations."""
        with self._lock:
            return len(self._animations)

    @property
    def transient_count(self) -> int:
        """Number of running animations that report the GUI is *doing* something. See `Animation.ambient`.

        This is what an app's idle-framerate throttle should ask. `active_count` counts a pulsating
        indicator too, so an app that watched it would run at full frame rate for as long as one was on
        screen — which, for an indicator that pulsates whenever its widget exists, is for ever.

        Throttling does not stop an ambient animation, it coarsens it: the render loop keeps drawing at its
        idle rate, so a cycle measured in seconds still reads as a pulsation at a dozen frames a second.
        """
        with self._lock:
            return sum(1 for animation in self._animations if not animation.ambient)

    def clear(self, include_ambient: bool = True) -> None:
        """Terminate all registered animations and clear the list of registered animations.

        `include_ambient`: Whether to terminate the ambient animations too. See `Animation.ambient`.

                           `True` (default) leaves the animator empty, which is what app teardown wants.

                           `False` keeps the ambient ones running. This is what an app wants when it is
                           resetting itself to load new data: an ambient animation belongs to the GUI's
                           resting state rather than to the data being replaced.

        To terminate a specific animation (by object instance), see `cancel`.
        """
        # An app installs its ambient animations once, before the render loop, and has no other place to
        # put them back. So a blunt `clear` between datasets removes a QR overlay or a focus follower for
        # the rest of the session, with nothing to say it happened — the drawlist keeps whatever was last
        # drawn into it, or stays empty if the first frame had not yet arrived.
        with self._lock:
            surviving_animations = []
            for animation in self._animations:
                if animation.ambient and not include_ambient:
                    surviving_animations.append(animation)
                else:
                    animation.finish()
            self._animations.clear()
            self._animations.extend(surviving_animations)
animator = Animator()

class Animation:
    def __init__(self, ambient: bool = False):
        """Base class for Raven's GUI animations.

        An `Animation` can be added to an `Animator`.

        `ambient`: Whether this animation belongs to the GUI's resting state instead of reporting that
                   something is happening. Read by `Animator.transient_count`, which is what an app's
                   idle-framerate throttle should ask.

                   Ambience is a property of the use, not of the class: the same pulsation is ambient as an
                   indicator that cycles for as long as its widget exists, and transient when it is used to
                   say "look here, this just changed".
        """
        super().__init__()
        # Keep this simple to avoid ravioli code.
        # `t0` and `ambient` should be pretty much the only attributes defined in the base class.
        self.ambient = ambient
        self.reset()

    def reset(self) -> None:
        """Semantically: (re-)start the animation from the beginning.

        Technically, in this base class: Set the animation start time `self.t0` to the current time,
        as given by `time.monotonic_ns()`.
        """
        self.t0 = time.monotonic_ns()

    def render_frame(self, t: int) -> sym:
        """Override this in a derived class to render one frame of your animation.

        `t`: time at start of current frame as returned by `time.monotonic_ns()`.

        The animation start time is available in `self.t0`.

        It is also allowed to write to `self.t0`, e.g. for a cyclic animation
        so as not to lose float accuracy in long sessions.

        Return value must be one of:
            `action_continue` if the animation should continue,
            `action_finish` if the animation should end, automatically calling its `finish` method.
            `action_cancel` if the animation should end, *without* calling its `finish` method
                                      (useful if the animation determined it didn't need to start,
                                       e.g. if another copy was already running on the same GUI element).

        The animator automatically removes (from its animation registry) any animations that return
        anything other than `action_continue`.
        """
        return action_finish

    def finish(self) -> None:
        """Override this in a derived class, if you need to clean up any state for your animation when it finishes normally."""

def _read_text(target: Union[str, int, object]) -> str:
    """Read the text of `target`, which may be a DPG widget or a widget-like object with a `text` property."""
    if hasattr(target, "text"):
        return target.text
    return dpg.get_value(target)

def _write_text(target: Union[str, int, object], text: str) -> None:
    """Write `text` into `target`, which may be a DPG widget or a widget-like object with a `text` property.

    The pair exists so that a flash's message can land in something that knows how to *stage* the change —
    the sibling module's `tooltip.Tooltip` resizes itself over two frames to avoid being drawn at the wrong
    size, which a raw `dpg.set_value` would defeat. A DPG tag is a `str` or an `int` and has no `text`
    attribute, so the two cases cannot be confused.
    """
    if hasattr(target, "text"):
        target.text = text
        return
    dpg.set_value(target, text)

# --------------------------------------------------------------------------------
# Overlay window support

class Overlay:
    def __init__(self, target: Union[str, int], tag: str):
        """Base class for Raven's overlay windows (currently the dimmer, and the scroll end animation).

        `target`: DPG ID or tag. The child window for which to build the overlay.
        `tag`: DPG tag, for naming the overlay.
        """
        super().__init__()
        # Keep this simple to avoid ravioli code.
        # `target`, `tag` and `overlay_update_lock` should be pretty much the only attributes defined in the base class.
        self.target = target
        self.tag = tag
        self.overlay_update_lock = threading.Lock()

# --------------------------------------------------------------------------------
# Overlays

class Dimmer(Overlay):
    def __init__(self, target: Union[str, int], tag: str, color: Tuple = (0, 0, 0, 128), rounding: int = 8):
        """Dimmer for a child window. Can be used e.g. to indicate that the window is updating.

        `target`: DPG ID or tag. The child window for which to build the overlay.
        `tag`: DPG tag, for naming the overlay.
        `color`: tuple, RGB or RGBA, in any format accepted by DPG.
        `rounding`: window rounding radius, in pixels (match this to your theme).
        """
        super().__init__(target, tag)
        self.window = None
        self.drawlist = None
        self.color = color
        self.rounding = rounding

    def build(self, rebuild: bool = False) -> None:
        # Ensure stuff we depend on is initialized before we try to create this
        if dpg.get_frame_count() < 10:
            return

        with self.overlay_update_lock:  # This prevents a crash upon hammering F11 (toggle fullscreen) while the info panel is updating (causing lots of rebuilds)
            if not rebuild and (self.window is not None):  # Avoid unnecessary rebuilding
                return

            # We want rounding on each side (like window rounding),
            # so we must make the overlay window `2 * rounding` pixels larger in each direction.
            config = dpg.get_item_configuration(self.target)
            w = config["width"]
            h = config["height"]
            w += 2 * self.rounding
            h += 2 * self.rounding

            # Child windows don't have a `rect_min`; instead, they have `pos`.
            pos = dpg.get_item_pos(self.target)
            # Center the overlay on the target. Now this window covers the target child window.
            pos = [pos[0] - self.rounding, pos[1] - self.rounding]

            if self.window is None:  # create only once ("rebuild" here actually means "reconfigure")
                logger.debug(f"Dimmer.build: frame {dpg.get_frame_count()}: instance '{self.tag}' creating overlay")
                self.window = dpg.add_window(show=False, modal=False, no_title_bar=True, tag=self.tag,
                                             pos=pos,
                                             width=w, height=h,
                                             min_size=[1, 1],  # DPG's ~[100, 100] floor clamps explicit sizes too, and would overflow a small target
                                             no_collapse=True,
                                             no_focus_on_appearing=True,
                                             # no_bring_to_front_on_focus=True,  # for some reason, prevents displaying the window at all
                                             no_resize=True,
                                             no_move=True,
                                             no_background=True,
                                             no_scrollbar=True,
                                             no_scroll_with_mouse=True)
                self.drawlist = dpg.add_drawlist(width=w, height=h, parent=self.window)
                rebuild = True

            if rebuild:
                logger.debug(f"Dimmer.build: frame {dpg.get_frame_count()}: instance '{self.tag}' updating drawlist")
                dpg.delete_item(self.drawlist, children_only=True)
                dpg.configure_item(self.window, width=w, height=h)
                dpg.configure_item(self.drawlist, width=w, height=h)
                dpg.draw_rectangle((0, 0), (w - 2 * self.rounding, h - 2 * self.rounding),
                                   color=self.color,
                                   fill=self.color,
                                   rounding=self.rounding,
                                   parent=self.drawlist)

    def show(self) -> None:
        """Dim the target window (e.g. to show that it is updating)."""
        self.build()
        with guiutils.nonexistent_ok():
            dpg.show_item(self.window)

    def hide(self) -> None:
        """Un-dim the target window."""
        with guiutils.nonexistent_ok():
            dpg.hide_item(self.window)

# --------------------------------------------------------------------------------
# Animations

class WidgetFlash(Animation):
    # For some animation types, such as this one, for any given GUI element, at most one instance
    # of the animation should be active at a time.
    #
    # Thus we need some instance management. We handle this as follows.
    #
    # An instance of a given animation type only becomes *reified* if it's the only one on that
    # GUI element (at the point in time when the new instance is being created).
    #
    # Only a reified instance actually starts animating.
    #
    # If the instance cannot be reified (i.e. there is already a previous instance on the same GUI element),
    # it enters *ghost mode*, where it only updates the existing instance (in some way appropriate for the
    # specific animation type), and then exits at the next frame.
    class_lock = threading.RLock()
    id_counter = 0  # for generating unique DPG IDs
    instances = {}  # DPG tag or ID (of `target`) -> animation instance

    # TODO: We could also customize `__new__` to return the existing instance, see `unpythpnic.symbol.sym`.
    def __init__(self,
                 target: str | int,
                 duration: float,
                 also_flash: Sequence[str | int] = (),
                 message: str | None = None,
                 message_target: str | int | None = None,
                 message_duration: float | None = None,
                 flash_color: Tuple = (96, 128, 96),
                 text_color: Tuple = (180, 255, 180)):
        """Animation to flash one or more GUI widgets to draw the user's attention.

        Two uses, sharing one transient fade-out shape. As an *acknowledgment*, it tells the user that
        pressing a button actually took, when the action has no other immediately visible effect. As a
        *highlight*, it draws the eye to the widget a navigation jump just landed on.

        A flash does two independent things, and they are separate arguments because they are separate
        ideas: it **paints** widgets, and it **says** something in one place.

        Painting follows the widget, not the argument it arrived in — *the background carries the flash
        wherever there is one, and the foreground carries it only where there is none*:

          - A **text item** has no background, so its own color is faded from `text_color` back to the
            color it rests in. Applied per-item (`configure_item`), which is the only thing that overrides
            an `add_text(color=...)`.
          - A **selectable** has none either, at rest, and its text color can only come from a theme. So it
            gets a theme of its own for the flash, its text faded from `text_color` back to the text color of
            the theme it had bound (a link's, say), or to the default text color where it had none.
          - **Everything else** has a background, faded from `flash_color` by an animated theme. Such a
            widget usually also has a label, and that is held at `text_color` for the duration rather than
            faded with the background, so it stays readable while the thing behind it flashes.

        Each GUI element (determined by `target`) can only have one `WidgetFlash` animation running at a
        time. If an instance already exists, trying to create the animation will restart the existing
        instance instead (and update its message to `message`).

        `target`: DPG tag or ID, the widget to flash. Also the animation's identity: it is what "one flash
                  per widget" is counted by, and what a later flash on the same widget restarts.

        `duration`: float, how long the flash itself takes, in seconds — the fade from `flash_color` or
                    `text_color` back to what the widget rests in.

        `also_flash`: further widgets to flash along with `target`, each painted by the rule above. A
                      button's tooltip and the caption inside it are the usual pair. They are flashed but
                      not counted: de-duplication looks only at `target`.

        `message`: str, text to show in `message_target` while the animation is running. The original
                   content is restored when the animation finishes normally. `None` (the default) is
                   "don't change", which is what a pure highlight wants.

        `message_target`: where the message is shown. A DPG tag or ID, or a widget-like object exposing a
                          `text` property — `tooltip.Tooltip` is the one that matters, since it stages the
                          change across two frames so the tooltip is never drawn at the wrong size for what
                          it says.

                          Defaults to `target` where `target` is a text item, which is how a status line
                          says something in the color that says it — the line's own color fades while the
                          message stands in it.

                          Name it explicitly when the thing being flashed cannot show text: a button's
                          message belongs in its tooltip's caption, not on the button.

        `message_duration`: float, how long `message` stays, in seconds. `None` (the default) is "as long
                            as the flash", which is what an acknowledgement wants: the fade and the word
                            are one gesture.

                            A *report* wants them apart. The fade is what catches the eye, so it has to be
                            quick; the message has to be readable, so it has to stay. Give the fade its
                            second and the message its three, and the flash holds the faded color until
                            the message has had its dwell.

        `flash_color`: tuple `(R, G, B)`, each component in [0, 255]. The background color a flashed widget
                       starts from; unused for a text item, which has no background. Defaults to a deep
                       green, dark enough to read `text_color` against.

        `text_color`: tuple `(R, G, B)`, each component in [0, 255]. Defaults to a pale green — the
                      foreground of the same pair, and chosen to stand out against `flash_color`.

                      The color text starts from, whether it is a flashed text item fading back to its own
                      color or the label of a widget whose background is flashing, fading to the resting
                      text color.

                      A text item needs no color of its own: one that declared none fades back to
                      `guiutils.DEFAULT_TEXT_COLOR`, and is handed back with none declared.
        """
        super().__init__()
        self.instance_lock = threading.Lock()

        self.target = target
        self.duration = duration
        self.also_flash = tuple(also_flash)
        self.message = message
        # A message needs somewhere to appear, and a widget that has a background usually cannot show one —
        # so the default is `target` only where `target` can. Naming no target for a message that exists is
        # a call-site mistake rather than a way of suppressing it, and silently dropping it is how the file
        # dialog carried two flashes with an inert `message=""` for months.
        if message_target is None and self._is_text_item(target):
            message_target = target
        if message is not None and message_target is None:
            logger.warning(f"WidgetFlash.__init__: message '{message}' has no `message_target` to appear in, and `target` cannot show text; the message will not be shown.")
        self.message_target = message_target
        self.message_duration = message_duration
        self.flash_color = flash_color
        self.text_color = text_color

        # These are used during animation
        self.theme = None
        self.animated_theme_colors = ()  # the theme's background entries, all faded together
        self.animated_theme_text_color = None  # ...and its label entry, faded to a different destination
        self.original_message = None
        # One record per widget taken over, in the order they were taken, holding what `finish` needs to
        # hand that widget back. Per widget rather than per role, because these are independent widgets that
        # each may or may not have had a theme or a color of its own: restoring one shared snapshot to all
        # of them hands most of them something belonging to another.
        self.painted = []
        self.reified = False  # `True`: running; `False`: ghost mode, update other instance and exit.

        self.start()

    @staticmethod
    def _is_selectable(widget: str | int) -> bool:
        """Whether `widget` is a DPG selectable: no background at rest, its text colored by a theme."""
        with guiutils.nonexistent_ok():
            return dpg.get_item_type(widget).endswith("mvSelectable")
        return False

    @staticmethod
    def _themed_text_color(theme) -> list[float] | None:
        """The text color `theme` (a DPG theme ID, or `None`) sets, as `[r, g, b, a]` in 0-255, or `None`."""
        if theme is None:
            return None
        with guiutils.nonexistent_ok():
            for component in dpg.get_item_children(theme, slot=1):
                for color in dpg.get_item_children(component, slot=1):
                    if dpg.get_item_configuration(color).get("target") == dpg.mvThemeCol_Text:
                        return list(dpg.get_value(color))
        return None

    @staticmethod
    def _is_text_item(widget: str | int) -> bool:
        """Whether `widget` is a DPG text item, which is what decides how it flashes.

        Read from DPG rather than declared by the caller: which channel a widget has is a property of the
        widget, and asking is both shorter and harder to get wrong than an argument saying so.
        """
        with guiutils.nonexistent_ok():
            return dpg.get_item_type(widget).endswith("mvText")
        return False  # a widget that is gone flashes nothing, whichever kind it was

    def _total_duration(self) -> float:
        """How long this flash runs: the fade, or the message's dwell where that is asked to be longer."""
        if self.message_duration is None:
            return self.duration
        return max(self.duration, self.message_duration)

    def render_frame(self, t: int) -> sym:
        if not self.reified:  # ghost mode
            return action_cancel

        dt = (t - self.t0) / 10**9  # seconds since t0

        # The flash ends when the fade does, unless a message is asked to outstay it — then the fade
        # completes and holds while the message finishes its dwell. Clamped rather than run past 1, so the
        # color sits at the widget's own for the remainder instead of overshooting it.
        if dt >= self._total_duration():
            return action_finish

        r = numutils.clamp(dt / self.duration)
        r = numutils.nonanalytic_smooth_transition(r)

        # The target may be deleted mid-flash (a chat view rebuild does exactly this), and then there is
        # nothing left to fade. Ending here rather than pressing on lets `finish` release the resources.
        if not dpg.does_item_exist(self.target):
            return action_finish

        # Each text item fades its own color toward the color it rests in, keeping the alpha it had; a
        # selectable does the same through the theme it was given for the flash.
        for record in self.painted:
            if record.own_text_color is not None:
                with guiutils.nonexistent_ok():
                    faded = common_color.mix(self.text_color[:3], record.resting_color[:3], r)
                    dpg.set_value(record.own_text_color, faded + (record.resting_color[3],))
                continue
            if not record.is_text:
                continue
            with guiutils.nonexistent_ok():
                faded = common_color.mix(self.text_color[:3], record.resting_color[:3], r)
                dpg.configure_item(record.widget, color=faded + (record.resting_color[3],))

        # ...and one animated theme fades the background of everything else, all of them at once, with
        # their labels running the same curve toward the resting *text* color. The two destinations are
        # what keeps the label legible: it brightens as the background behind it darkens.
        if self.theme is not None:
            background = common_color.mix(self.flash_color, guiutils.DEFAULT_BUTTON_BG_COLOR, r)
            for color_item in self.animated_theme_colors:
                dpg.set_value(color_item, background)
            dpg.set_value(self.animated_theme_text_color,
                          common_color.mix(self.text_color, guiutils.DEFAULT_TEXT_COLOR, r))

        return action_continue

    def start(self) -> None:
        """Internal method, called automatically by constructor.

        Manages de-duplication (when added to the same GUI element as an existing animation of this type)
        as well as resource allocation. The resources are released by `finish` (called by `Animator`
        when the animation ends).
        """
        with self.instance_lock:
            if self.reified:  # already running (avoid double resource allocation and registration)
                self.reset()
                return

            with type(self).class_lock:
                # If an instance is already running on this GUI element, just restart it (and update its message).
                if self.target in type(self).instances:
                    other = type(self).instances[self.target]
                    # `message=None` is "don't change", so a flash joining one already running leaves the
                    # words where they are and takes only the restart.
                    if self.message is not None:
                        other.message = self.message
                        if other.message_target is not None:
                            with guiutils.nonexistent_ok():
                                # The instance being joined may have started with no message of its own, in
                                # which case it captured nothing and restores nothing — and ours would stand
                                # on that line for good.
                                if other.original_message is None:
                                    other.original_message = _read_text(other.message_target)
                                _write_text(other.message_target, other.message)
                    # Logged because this branch's failure mode is *silence*: a flash that runs announces
                    # itself by flashing, while one that declines leaves no trace. If `other` is ever
                    # abandoned without finishing, its registry entry outlives it and turns every later
                    # flash on this widget into one of these — so a run of these lines with no matching
                    # "released" is the signature of that, and is readable from an ordinary DEBUG log.
                    logger.debug(f"WidgetFlash.start: '{self.target}' is already flashing; restarting the running instance WidgetFlash@0x{id(other):x} instead of starting WidgetFlash@0x{id(self):x}.")
                    other.reset()
                    return

                widgets = (self.target, *self.also_flash)

                # One theme serves every widget that has a background, so it is built once and only if some
                # widget needs it — a flash on text alone allocates nothing to release.
                if any(not self._is_text_item(widget) for widget in widgets):
                    self._make_theme()

                for widget in widgets:
                    record = self._take_over(widget)
                    if record is not None:
                        self.painted.append(record)

                if not self.painted:  # everything we were given is already gone; nothing to animate
                    logger.debug(f"WidgetFlash.start: nothing left to flash for '{self.target}'; every widget it was given is gone. Doing nothing.")
                    self._destroy_theme()
                    return

                # Last, and independent of all of the above: the flash paints widgets and says something,
                # and where it says it has nothing to do with what it paints.
                if self.message_target is not None and self.message is not None:
                    with guiutils.nonexistent_ok():
                        self.original_message = _read_text(self.message_target)
                        _write_text(self.message_target, self.message)

                type(self).instances[self.target] = self
                self.reified = True  # This is the instance that animates `self.target`.

    def _make_theme(self) -> None:
        """Build the animated theme shared by every flashed widget that has a background."""
        # Explicit parents, no `with`: a flash theme is built whenever a widget is flashed, which happens
        # mid-session and off the main thread. DPG's container stack is one process-wide global, shared by
        # themes and widgets alike. See `dpg-notes.md`, "DPG parent management".
        self.theme = dpg.add_theme(tag=f"acknowledgement_highlight_theme_{type(self).id_counter}")  # create unique DPG ID each time
        component = dpg.add_theme_component(dpg.mvAll, parent=self.theme)
        # The label of a widget whose background is flashing. It fades to the resting text color while the
        # background fades to the resting background — so the two move *apart* over the flash, and the
        # label is at its most readable exactly where the background is dimmest. Fading it toward the
        # *background's* destination is what would hide it mid-flash.
        text_color = dpg.add_theme_color(dpg.mvThemeCol_Text, self.text_color, parent=component)
        # button
        button_color = dpg.add_theme_color(dpg.mvThemeCol_Button, self.flash_color, parent=component)
        hovered_color = dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, self.flash_color, parent=component)
        active_color = dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, self.flash_color, parent=component)
        # tooltip — either kind: a `dpg.tooltip` is a popup, and a `tooltip.Tooltip` is a window
        popupbg_color = dpg.add_theme_color(dpg.mvThemeCol_PopupBg, self.flash_color, parent=component)
        windowbg_color = dpg.add_theme_color(dpg.mvThemeCol_WindowBg, self.flash_color, parent=component)

        # Button in disabled state (see also "disablable_widget_theme" in `raven.common.gui.utils`)
        disabled_component = dpg.add_theme_component(dpg.mvButton, enabled_state=False, parent=self.theme)
        dpg.add_theme_color(dpg.mvThemeCol_Text, guiutils.DISABLED_TEXT_COLOR, category=dpg.mvThemeCat_Core, parent=disabled_component)
        disabled_button_color = dpg.add_theme_color(dpg.mvThemeCol_Button, self.flash_color, category=dpg.mvThemeCat_Core, parent=disabled_component)
        disabled_hovered_color = dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, self.flash_color, category=dpg.mvThemeCat_Core, parent=disabled_component)
        disabled_active_color = dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, self.flash_color, category=dpg.mvThemeCat_Core, parent=disabled_component)
        type(self).id_counter += 1

        # Every background in the theme fades together, so `render_frame` walks this rather than naming
        # each one. Which entry a given widget picks up is DPG's business: a button takes the button
        # colors, a `dpg.tooltip` takes `PopupBg`, a self-sizing `tooltip.Tooltip` takes `WindowBg` because
        # it is a window, and none of them needs to be told which it is.
        self.animated_theme_colors = (button_color, hovered_color, active_color, popupbg_color, windowbg_color,
                                      disabled_button_color, disabled_hovered_color, disabled_active_color)
        # The label is separate because it fades somewhere else — toward the resting *text* color.
        self.animated_theme_text_color = text_color

    def _destroy_theme(self) -> None:
        """Release the animated theme, if one was built."""
        if self.theme is not None:
            with guiutils.nonexistent_ok():
                dpg.delete_item(self.theme)
            self.theme = None
            self.animated_theme_colors = ()
            self.animated_theme_text_color = None

    def _take_over(self, widget: str | int) -> env | None:
        """Start flashing `widget`; return what `finish` needs to hand it back, or `None` if it is gone."""
        if self._is_text_item(widget):
            # `get_item_configuration` reports color as normalized floats while `configure_item` takes
            # 0-255, so scale on the way in; the round trip is then exact, including the sentinel DPG uses
            # for "no explicit color" (which restores to unset, as it should).
            original_color = None
            with guiutils.nonexistent_ok():
                original_color = [255.0 * c for c in dpg.get_item_configuration(widget)["color"]]
            if original_color is None:  # vanished between construction and here
                return None
            # Where the fade lands. Usually the widget's own color, but DPG reports "no explicit color" as
            # the sentinel `(-1, 0, 0, 1)` rather than as the color in effect — and that is the common
            # case, since Raven declares a text color only where the text departs from normal. Fading
            # toward the sentinel runs to black. Restoring it, on the other hand, is exactly right: a
            # widget that declared no color must be handed back declaring none.
            resting_color = list(original_color)
            if resting_color[0] < 0.0:
                resting_color[:3] = guiutils.DEFAULT_TEXT_COLOR
            return env(widget=widget, is_text=True, original_theme=None,
                       original_color=original_color, resting_color=resting_color, own_theme=None, own_text_color=None)

        if self._is_selectable(widget):
            original_theme = None
            with guiutils.nonexistent_ok():
                original_theme = dpg.get_item_theme(widget)
            resting_color = self._themed_text_color(original_theme) or [*guiutils.DEFAULT_TEXT_COLOR, 255.0]
            # Explicit parents: a flash is built mid-session, off the main thread.
            own_theme = dpg.add_theme()
            component = dpg.add_theme_component(dpg.mvAll, parent=own_theme)
            own_text_color = dpg.add_theme_color(dpg.mvThemeCol_Text, self.text_color, parent=component)
            bound = False
            with guiutils.nonexistent_ok():
                dpg.bind_item_theme(widget, own_theme)
                bound = True
            if not bound:
                with guiutils.nonexistent_ok():
                    dpg.delete_item(own_theme)
                return None
            return env(widget=widget, is_text=False, original_theme=original_theme, original_color=None,
                       resting_color=resting_color, own_theme=own_theme, own_text_color=own_text_color)

        # Capture what was bound before we take the widget over, so `finish` puts back exactly that.
        # `get_item_theme` returns `None` for an unbound widget and `bind_item_theme` accepts `None` to
        # unbind, so the round trip is symmetric and needs no special case for "had no theme" — which is
        # also why the success flag is separate rather than read off `original_theme`.
        original_theme = None
        bound = False
        with guiutils.nonexistent_ok():
            original_theme = dpg.get_item_theme(widget)
            dpg.bind_item_theme(widget, self.theme)
            bound = True
        if not bound:
            return None
        return env(widget=widget, is_text=False, original_theme=original_theme,
                   original_color=None, resting_color=None, own_theme=None, own_text_color=None)

    def finish(self) -> None:
        """Clean up resources upon the end of the animation."""
        with self.instance_lock:
            # A ghost instance allocated nothing and registered nothing, so it has nothing to release — and
            # must not act as though it had. The normal route never brings one here (`render_frame` returns
            # `action_cancel`, which the animator handles without calling `finish`), but `Animator.clear` and
            # `Animator.cancel(finalize=True)` finalize every registered animation indiscriminately. Without
            # this guard a ghost would rebind the theme of a widget its reified twin is still animating, and
            # pop that twin out of `instances` — after which the next flash on the same widget would reify a
            # second instance and bind over the first.
            if not self.reified:
                return

            # Hand each widget back what it had, rather than assuming it was the standard theme or a
            # declared color. Binding a fixed theme here would silently *give* one to a widget that had
            # none, so a flash would leave a visible mark on the thing it was only supposed to point at.
            # Reversed, so widgets are released in the opposite order to the one they were taken in.
            for record in reversed(self.painted):
                with guiutils.nonexistent_ok():
                    if record.is_text:
                        dpg.configure_item(record.widget, color=record.original_color)
                    else:
                        dpg.bind_item_theme(record.widget, record.original_theme)
                if record.own_theme is not None:
                    with guiutils.nonexistent_ok():
                        dpg.delete_item(record.own_theme)
            self.painted = []

            if self.original_message is not None:  # `None`: there was no message to put back
                with guiutils.nonexistent_ok():
                    _write_text(self.message_target, self.original_message)
                self.original_message = None

            self._destroy_theme()
            self.reified = False

            with type(self).class_lock:
                type(self).instances.pop(self.target, None)

def flash_button(*,
                 button: str | int,
                 duration: float,
                 tooltip: str | int | object | None = None,
                 text: str | int | None = None,
                 message: str | None = None,
                 ok: bool = True) -> None:
    """Flash a button as a non-intrusive acknowledgment of an action — green for success, red for failure.

    Convenience wrapper over `WidgetFlash` and the shared `animator`: it picks the success/failure colors from
    `ok`, so call sites don't repeat that. This is the standard way to confirm a button press whose effect
    isn't otherwise immediately visible (a copy, a folder opened elsewhere), and to report that such an action
    failed without a modal dialog.

    `button`: the button to flash (DPG tag or ID).
    `duration`: flash duration in seconds.
    `tooltip`: the button's tooltip to flash along with it, if any (`None` to flash the button alone).
               Either kind of tooltip:

                 - A DPG tag or ID flashes that widget, and `text` separately names the caption inside it.
                 - A `tooltip.Tooltip` supplies both: its window and its caption flash, and `message` goes
                   through it, so the tooltip resizes to the message without a mis-sized frame in between.
                   Passing `text` as well raises `ValueError` — the tooltip already knows its caption, so a
                   second one named beside it can only be a mistake about which tooltip this is.

    `text`: the text widget whose content becomes `message` during the flash, and which flashes along with
            the button — typically the caption inside `tooltip`, but independent of it.
    `message`: text shown in `text` for the flash duration, then restored. `None` (the default) leaves the
               text unchanged, which is what an acknowledgment with nowhere to put words wants — a button
               with no tooltip caption still flashes to say the click took.
    `ok`: `True` (default) flashes green (success); `False` flashes red (failure). The green matches
          `WidgetFlash`'s own default colors, so a plain success acknowledgment need not think about color.
    """
    # A `Tooltip` is adapted here rather than at each call site, so that no call site has to know how one is
    # put together. A DPG tag is a `str` or an `int`, so the two cases cannot be confused.
    if tooltip is None or isinstance(tooltip, (str, int)):
        also_flash = [widget for widget in (tooltip, text) if widget is not None]
        message_target = text
    else:
        if text is not None:
            raise ValueError(f"flash_button: button '{button}': `text` was given alongside a `Tooltip`, which supplies its own caption; pass one or the other.")
        also_flash = [tooltip.window, tooltip.caption]
        message_target = tooltip
    animator.add(WidgetFlash(target=button,
                             duration=duration,
                             also_flash=also_flash,
                             message=message,
                             message_target=message_target,
                             flash_color=((96, 128, 96) if ok else (150, 96, 96)),
                             text_color=((180, 255, 180) if ok else (255, 180, 180))))

def flash_delete_confirmation(*,
                              button: str | int,
                              duration: float,
                              tooltip: object,
                              message: str = "Press again to confirm.\nDeletion CANNOT BE UNDONE.") -> None:
    """Flash a delete button bright red, asking for the second press that confirms it.

    The warning half of a two-press delete; the button's own callback decides what counts as the second
    press. Louder than `flash_button`'s failure red, because what it warns of destroys data.

    `button`: the delete button (DPG tag or ID).
    `duration`: how long the flash lasts, in seconds — best the same window the second press is accepted in,
                so the warning is up exactly while it applies.
    `tooltip`: the button's `tooltip.Tooltip`, which shows `message` for the duration and flashes along.
    `message`: what the tooltip says meanwhile.
    """
    animator.add(WidgetFlash(target=button,
                             duration=duration,
                             also_flash=(tooltip.window, tooltip.caption),
                             message=message,
                             message_target=tooltip,
                             flash_color=(255, 32, 32),
                             text_color=(255, 255, 255)))

def highlight_widget(*,
                     widget: str | int,
                     duration: float,
                     color: Tuple = (255, 255, 255)) -> None:
    """Flash `widget` to show the user where a navigation jump landed.

    The sibling of `flash_button`: same transient fade, different job. `flash_button` answers "your click
    took"; this answers "here is the thing you asked to see", for a widget the user did not press and which
    would otherwise be indistinguishable from its neighbours after the view scrolls to it.

    `widget`: the widget to flash (DPG tag or ID). A text widget flashes its text color back to its own;
              anything else flashes its background.
    `duration`: flash duration in seconds.
    `color`: the color to flash from, fading back to the widget's own. White by default — a navigation
             landing is not a success or failure report, so it deliberately avoids the green/red that
             `flash_button` uses to mean exactly that.
    """
    animator.add(WidgetFlash(target=widget,
                             duration=duration,
                             flash_color=color,
                             text_color=color))

def _find_flash_holding(widget: Union[str, int, object]) -> Optional["WidgetFlash"]:
    """The running flash whose message is standing in `widget`, or `None` if its text is nobody else's.

    Found by *message target*, which is deliberately not what `WidgetFlash.instances` is keyed by: that key
    is the widget being **painted**, and the two differ for every flash that says something somewhere else —
    a button flashes while its tooltip carries the words. Looking up by the key alone therefore misses
    exactly the case this is for, and misses it silently, since the fallback is an ordinary write that the
    flash then undoes.

    A scan rather than a second index. The registry holds only the flashes *currently running*, which is a
    handful at the very most and usually none — and an index would have to be kept in step on both the
    reify and the finish path, where letting the two diverge fails quietly in the same way.
    """
    # Snapshot under the class lock and match outside it. `finish` takes `instance_lock` and *then*
    # `class_lock`; a caller of this takes `instance_lock` on what it finds, so holding `class_lock` across
    # that would be the opposite order and could deadlock against a flash ending on the render thread.
    with WidgetFlash.class_lock:
        running = list(WidgetFlash.instances.values())
    for flash in running:
        if flash.message_target is not None and flash.message_target == widget:
            return flash
    return None

def set_text_under_flash(widget: Union[str, int, object], text: str) -> None:
    """Set `widget`'s text, whoever currently owns it.

    Where a `WidgetFlash` is showing a message in `widget`, `text` becomes what it restores when it ends,
    and the message on screen is left to finish saying what it says. Otherwise this is an ordinary write.

    `widget` is where the text *goes*, which need not be the widget that flashes: a button's message lives
    in its tooltip, and this takes the tooltip. Anything a flash accepts as a `message_target` works here,
    including a `tooltip.Tooltip`.

    For a status line whose text is *derived* from app state and rewritten whenever that state moves. A
    plain write during a flash would wipe the message in the moment it is meant to be read, and be undone
    anyway a second later — the flash putting back the value it captured, which by then names something
    that has since moved on.
    """
    # Ghosts need no handling: only a reified instance is ever registered, so this can only return the
    # animation actually on the widget. One arriving *later* is harmless too — it restarts the running
    # instance and rewrites its message, leaving `original_message` alone, which is the value written here.
    flash = _find_flash_holding(widget)
    if flash is not None:
        with flash.instance_lock:
            # `reified` is a *timing* guard, and a live one: `finish` runs on the render thread while this
            # runs on whichever thread the GUI event came in on, so the flash can end — and unregister
            # itself — between the lookup above and the lock here. It has then already restored, and
            # writing through would drop the value on the floor.
            #
            # `original_message is None` means this flash is not holding the widget's text at all — it may
            # be flashing only a color — so there is nothing to write through to, and the widget is ours.
            if flash.reified and flash.original_message is not None:
                flash.original_message = text
                return
    _write_text(widget, text)

# --------------------------------------------------------------------------------

# How many frames `give_caret` keeps asking before it gives up. Measured: a request lost to a tooltip took
# three frames to land when re-issued, so this leaves plenty of room without asking forever.
_CARET_REQUEST_MAX_FRAMES = 10

# How many consecutive frames the field must hold the caret before the request counts as landed. One is not
# enough: at a fresh Raven-librarian launch, New chat's caret arrived and was taken away on the very next
# frame (traced 2026-09-24), and a request that had already finished did not ask again. A hidden window being
# shown holds focus for two frames (measured on a tooltip's), so three outlasts it.
_CARET_REQUEST_STABLE_FRAMES = 3

class FocusRequest(Animation):
    """Give a widget the focus, and keep asking each frame until it has held it for a few frames.

    See `give_caret` and `give_focus`, which are how to make one.

    `widget`: DPG tag or ID of the widget.
    `max_frames`: how many frames of asking before giving up.
    `holds`: `f(widget) -> bool`, whether the widget has what was asked for. `None` (default) means
             `dpg.is_item_active`, for a text field, which has the caret only while active; `give_focus` passes
             `dpg.is_item_focused`, for anything else.
    `what`: what is being given, for the log.
    """

    def __init__(self, widget: str | int, max_frames: int = _CARET_REQUEST_MAX_FRAMES,
                 holds: Callable[[str | int], bool] | None = None, what: str = "the caret"):
        super().__init__()
        self.widget = widget
        self.max_frames = max_frames
        self.holds = holds if holds is not None else (lambda widget: dpg.is_item_active(widget))  # looked up per call
        self.what = what
        self.frames_left = max_frames
        self.frames_held = 0

    def render_frame(self, t: int) -> sym:
        with guiutils.nonexistent_ok():
            if self.holds(self.widget):
                self.frames_held += 1
                if self.frames_held >= _CARET_REQUEST_STABLE_FRAMES:
                    logger.debug(f"FocusRequest.render_frame: '{self.widget}' has held {self.what} for {self.frames_held} frames, after {self.max_frames - self.frames_left} repeated requests; done.")
                    return action_finish
                return action_continue  # has it; asking again would only disturb it, so watch
            if self.frames_held:
                logger.debug(f"FocusRequest.render_frame: '{self.widget}' had {self.what} for {self.frames_held} frames and lost it; asking again.")
            self.frames_held = 0
            if self.frames_left <= 0:
                logger.debug(f"FocusRequest.render_frame: gave up giving '{self.widget}' {self.what}: still without it after the last of its frames.")
                return action_cancel
            # Hidden since the request was made: asking again would only pull focus toward a window nobody
            # can see.
            if not guiutils.is_shown_all_the_way_up(self.widget):
                logger.debug(f"FocusRequest.render_frame: gave up giving '{self.widget}' {self.what}: it is no longer shown.")
                return action_cancel
            self.frames_left -= 1
            guiutils.focus_item(self.widget)  # which also renews the expectation that keeps the marks dark in transit
            return action_continue
        return action_cancel  # reached only when the widget has gone away

def give_focus(widget: str | int, max_frames: int = _CARET_REQUEST_MAX_FRAMES) -> FocusRequest | None:
    """Give `widget` (DPG tag or ID) DPG's focus, even if something else claims it meanwhile.

    `give_caret`'s sibling, for a widget that is not a text field — a list row, a button — where the focus is
    what says the keys go there. Same repetition and limits; callable from any thread.

    Returns the `FocusRequest` the global `animator` runs, or `None` if the widget is not shown.
    """
    with guiutils.nonexistent_ok():
        guiutils.focus_item(widget)
        if guiutils.is_shown_all_the_way_up(widget):
            return animator.add(FocusRequest(widget, max_frames=max_frames, holds=lambda w: dpg.is_item_focused(w), what="the focus"))
    return None

def give_caret(field: str | int, max_frames: int = _CARET_REQUEST_MAX_FRAMES) -> FocusRequest | None:
    """Put the caret in the text field `field` (DPG tag or ID), even if something else claims focus meanwhile.

    Use in place of `dpg.focus_item` or `guiutils.focus_item` wherever the point is to let the user type. Asks at once, and then, while
    the field is shown, once per frame until it has stayed active for a few frames in a row, for at most
    `max_frames` frames of asking. A field that is not shown gets the single request and no more. Callable
    from any thread.

    Returns the `FocusRequest` the global `animator` runs, or `None` if the field is not shown.
    """
    # A single `focus_item` is a request ImGui applies on a later frame, and a hidden window shown in between
    # takes the focus instead, for a frame or two, whatever its `no_focus_on_appearing` says. So the request is
    # repeated until it has visibly landed. `tooltip.Tooltip` shows no window for a text change nobody is
    # looking at, so this is the defence against everything else that does. See
    # `investigations/dpg-focus/focus_request_vs_tooltip_probe.py`.
    with guiutils.nonexistent_ok():
        guiutils.focus_item(field)
        if guiutils.is_shown_all_the_way_up(field):
            return animator.add(FocusRequest(field, max_frames=max_frames))
    return None

# --------------------------------------------------------------------------------

# Printable ASCII, Latin-1, Latin Extended-A, Greek and Cyrillic: several hundred glyphs per face, most of which
# an app will not have drawn in its first seconds.
_ATLAS_REFRESH_GLYPHS = "".join(chr(c) for c in (*range(0x20, 0x7F), *range(0xA0, 0x100), *range(0x100, 0x180),
                                                 *range(0x391, 0x3CA), *range(0x410, 0x450)))
_ATLAS_REFRESH_LINE_LENGTH = 48  # characters; ~500 px at 20 px, so one face's batch fits the smallest app window

class GlyphAtlasRefresh(Animation):
    """Once, a few seconds into the app's life, make DPG upload its font atlas whole.

    Draws a batch of glyphs the app is unlikely to have needed yet in each of the Markdown faces, one face per
    frame, nearly transparent, then removes them. Add one to `animator` just before the app's render loop
    starts: `animator.add(GlyphAtlasRefresh())`. Every Raven app does.

    `delay`: seconds after the first rendered frame before drawing anything.
    `frames_per_face`: how many frames each face's batch stays up.
    """

    # What this repairs: DPG 2.3 is built on ImGui 1.92, whose atlas loads glyphs as text first needs them,
    # and every so often one comes out blank — advance width kept, pixels missing — in a single face, for the
    # rest of the run. Drawing that glyph again does not repair it. Drawing a large batch of glyphs the atlas
    # has never held repairs it only when the batch makes the atlas grow: a grown atlas is a new texture,
    # uploaded whole from the CPU-side pixels, which hold the glyph that never reached the GPU. A batch that
    # fits in the atlas as it is uploads only its own glyphs and repairs nothing. It runs after the startup
    # content has been built, because that is when the damage has been seen to happen, and it cannot help
    # with a glyph that goes blank later.
    #
    # Nearly transparent rather than transparent, because ImGui skips drawing text whose alpha is zero, and
    # text it does not draw loads no glyphs. Likewise the batch must be inside the viewport, since clipped
    # text is not drawn either.

    def __init__(self, delay: float = 3.0, frames_per_face: int = 2):
        super().__init__(ambient=True)  # waits for seconds with nothing to show, so it must not hold the app at full frame rate
        self.delay_ns = int(delay * 10**9)
        self.frames_per_face = frames_per_face
        self.first_frame_t = None
        self.frame_index = 0  # frames since drawing began
        self.window = None
        self.theme = None

    def _faces(self) -> list[int]:
        # Filled in when `guiutils.setup_markdown` configures the renderer.
        maybe_fonts = [markdown_fonts.Default.font, markdown_fonts.Bold.font,
                       markdown_fonts.Italic.font, markdown_fonts.BoldItalic.font]
        return [font for font in maybe_fonts if font]

    def render_frame(self, t: int) -> sym:
        if self.first_frame_t is None:
            self.first_frame_t = t
        if t - self.first_frame_t < self.delay_ns:
            return action_continue

        faces = self._faces()
        face_index, frame_in_face = divmod(self.frame_index, self.frames_per_face)
        self.frame_index += 1
        if face_index >= len(faces):
            return action_finish

        if self.window is None:
            with dpg.theme() as self.theme:
                with dpg.theme_component(dpg.mvAll):
                    dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255, 1))
            self.window = dpg.add_window(pos=(0, 0), autosize=True,
                                         no_title_bar=True, no_background=True, no_move=True, no_resize=True,
                                         no_scrollbar=True, no_collapse=True, no_saved_settings=True,
                                         no_focus_on_appearing=True, no_bring_to_front_on_focus=True)
            dpg.bind_item_theme(self.window, self.theme)
        if frame_in_face == 0:
            dpg.delete_item(self.window, children_only=True)
            for start in range(0, len(_ATLAS_REFRESH_GLYPHS), _ATLAS_REFRESH_LINE_LENGTH):
                line = dpg.add_text(_ATLAS_REFRESH_GLYPHS[start:start + _ATLAS_REFRESH_LINE_LENGTH], parent=self.window)
                dpg.bind_item_font(line, faces[face_index])
        return action_continue

    def finish(self) -> None:
        with guiutils.nonexistent_ok():
            if self.window is not None:
                dpg.delete_item(self.window)
            if self.theme is not None:
                dpg.delete_item(self.theme)
        self.window = None
        self.theme = None
        logger.info("GlyphAtlasRefresh.finish: font atlas refresh done.")

# --------------------------------------------------------------------------------

class SmoothScrolling(Animation):
    class_lock = threading.RLock()
    instances = {}  # DPG tag or ID (of `target_child_window`) -> animation instance

    def __init__(self,
                 target_child_window: Union[str, int],
                 target_y_scroll: int,
                 smooth: bool = True,
                 smooth_step: float = 0.8,
                 flasher: Optional["ScrollEndFlasher"] = None,
                 finish_callback: Optional[Callable] = None,
                 commanded_y_scroll: Optional[box] = None):
        """Scroll a child window, optionally smoothly.

        **Prefer the `scroll` classmethod**, which is the supported way to start one of these. Constructing
        an instance is inert - it packages a request and does nothing with it. `scroll` then takes the class
        lock once, hands the request to whichever instance will run it, and registers that one with the
        animator.

        Each GUI element (determined by `target_child_window`) can only have one `SmoothScrolling`
        animation running at a time. If one is already running on it, `start` **retargets** that instance
        rather than starting a second animation, and this instance becomes an inert ghost.
        Retargeting adopts the new request *whole* - see `start` for exactly what that means and why.

        `target_child_window`: DPG tag or ID, the child window to scroll.
        `target_y_scroll`: int, target scroll position in scrollbar coordinates.
        `smooth`: bool.
                  If `True`, will animate a smooth scroll.
                  If `False`, will jump to target position instantly (the point is to offer the same API).
        `smooth_step`: float, a nondimensional rate in the half-open interval (0, 1].
                       Independent of the render FPS.
        `flasher`: `ScrollEndFlasher` instance, optional.
                   Automatically activated when the top/bottom is reached.

                   Pass `None` for scrolls the *program* initiates, such as following a streaming reply's
                   tail. The flasher asserts "you tried to go further and could not", which is a statement
                   about a user's thwarted intent; automatic tail-following has no thwarted intent, since
                   reaching the end is the whole point. Passing one anyway strobes the overlay once per
                   arriving chunk.
        `finish_callback`: 0-argument callable. Run some custom code when the animation finishes normally.
                           Keep it minimal; trying to instantiate a new scroll animation will block while
                           the callback is running (because a new instance might target the same GUI element,
                           and we guarantee the teardown to be atomic).

                           It says "the animation object has ended", not "my scroll request completed" -
                           those differ, because a retarget re-aims the running instance rather than
                           replacing it. So a caller holding a reference to the instance still holds a live
                           one after someone else retargets it, and this fires only when the object really
                           goes away. Retargeting *chains* callbacks rather than replacing them; see `start`.

                           A callback that raises is logged and skipped, and does not stop the others or
                           the deregistration.
        `commanded_y_scroll`: `unpythonic.box`, optional. Receives every scroll position this animation
                              writes, in the same breath as the `dpg.set_y_scroll` that writes it.

                              For callers that need to distinguish "the view moved because we moved it"
                              from "the user scrolled". That test compares the panel's reported position
                              against the last value *written*, and an animation writes a new one every
                              frame - so a caller holding only its own pre-animation value would read the
                              entire scroll as a user scroll.

                              The caller owns the box because the animation does not outlive its own scroll:
                              `finish` pops the instance, and the check is needed precisely in the gaps when
                              no animation exists. There is still exactly one writer at a time, so the value
                              cannot drift.

                              Compare against the last written value, **not** the target: those come apart
                              exactly while an animation runs, which is the case in question.

        Note that mouse wheel and scrollbar dragging do not invoke the scroll animation; for those,
        the scroll position is handled internally by DPG. Hence those don't cause a flash here.
        If you want, you can handle the mouse wheel case separately in a global mouse wheel callback.

        This is pretty sophisticated, to make the movement smooth, but also keep things working as expected
        when the target position changes on the fly.

        The interpolation is delegated to `SmoothInt` from `raven.common.smoothvalue`,
        which handles FPS-corrected exponential decay with subpixel tracking.
        """
        super().__init__()
        self.instance_lock = threading.Lock()

        self.target_child_window = target_child_window
        self.target_y_scroll = target_y_scroll
        self.smooth = smooth
        self.smooth_step = smooth_step
        self.flasher = flasher
        self.commanded_y_scroll = commanded_y_scroll

        # A list rather than one callable, because retargeting an existing animation chains the new
        # request's callback onto the surviving instance instead of replacing it - see `start`.
        self.finish_callbacks = [finish_callback] if finish_callback is not None else []

        # How far the most recent frame moved the view, in pixels. Published because a caller comparing the
        # panel's reported position against what it commanded needs to know how much of any difference this
        # animation could have caused: the report lags the last written value by one frame, so a legitimate
        # gap of exactly one step appears while a scroll is in flight. Early in an exponential decay one step
        # is large - hundreds of pixels - so a fixed tolerance sized for a human's small scroll will read a
        # fast animation as user input.
        self.last_step = 0.0

        self.prev_frame_new_y_scroll = None  # target position of last frame, for monitoring of stuck animation
        self.update_pending_frames = 0
        self._sv = SmoothInt(value=0, rate=smooth_step)
        self.reified = False  # `True`: running; `False`: ghost mode, update other instance and exit.

    @classmethod
    def scroll(cls,
               target_child_window: Union[str, int],
               target_y_scroll: int,
               smooth: bool = True,
               smooth_step: float = 0.8,
               flasher: Optional["ScrollEndFlasher"] = None,
               finish_callback: Optional[Callable] = None,
               commanded_y_scroll: Optional[box] = None) -> "SmoothScrolling":
        """Scroll `target_child_window` to `target_y_scroll`. Returns the animation that will do it.

        This is how a scroll is started. Arguments are the constructor's, which see.

        Safe to call while a scroll is already running on the same window: the running animation adopts the
        new request whole and keeps its subpixel position, so the movement bends toward the new target
        instead of jumping.

        The returned instance is always the one actually animating, so a caller may keep it in order to
        stop that scroll later. It may be an instance an *earlier* caller created, because a retarget
        re-aims the running animation rather than replacing it - which is why `finish_callback`, and not
        the return value, is what tells a holder its reference has died.
        """
        with cls.class_lock:
            request = cls(target_child_window=target_child_window,
                          target_y_scroll=target_y_scroll,
                          smooth=smooth,
                          smooth_step=smooth_step,
                          flasher=flasher,
                          finish_callback=finish_callback,
                          commanded_y_scroll=commanded_y_scroll)
            request.start()
            if request.reified:
                return animator.add(request)
            # A ghost: `start` gave the request to the instance already running on this window, and that one
            # is registered with the animator already. The lookup cannot miss - `finish` takes `class_lock`
            # to deregister, and we are holding it.
            return cls.instances[target_child_window]

    @classmethod
    def stop(cls, target_child_window: Union[str, int]) -> None:
        """Abandon the scroll running on `target_child_window`, if any. Idempotent.

        **The view stays where the glide had got to**; the remaining distance is not travelled. To instead
        complete the movement at once, retarget with `smooth=False` - a retarget adopts the new request
        wholesale, so it jumps to the target and ends. Keeping those separate is the point: "jump there
        now" is expressible either way, and "give up here" would not be.

        Finish callbacks run, so a caller holding a reference is told the object died.
        `commanded_y_scroll` needs no fixing up - it carries every position written, so it already names
        where the view was left.

        Use this rather than calling `finish` on an instance. `finish` performs *this class's* teardown -
        it deregisters from `instances` and runs the finish callbacks - but leaves the animation registered
        with the animator, which goes on calling its `render_frame`, which goes on scrolling. Only
        `Animator.cancel` removes it from that list. Measured 2026-08-14; both spellings look like "stop"
        and only one is.

        A caller holding the instance may equivalently call `animator.cancel(instance)` itself; this exists
        for callers that have only the window.
        """
        with cls.class_lock:
            instance = cls.instances.get(target_child_window)
            if instance is not None:
                animator.cancel(instance)

    @classmethod
    def shift(cls, target_child_window: Union[str, int], delta: int) -> int | None:
        """Move a scroll running on `target_child_window`, if any, by `delta` pixels — its target and where it is.

        For content changing height above the viewport while a glide is in flight: the glide carries on toward
        where its target has moved to, keeping its subpixel position, instead of undoing the move. The same
        operation as `SmoothInt.shift`, one level up.

        Returns the position the view should now be written to, or `None` if no scroll is running there, in
        which case moving the view is entirely the caller's. **This does not write the position itself**: the
        caller does, so that the write can be timed against whatever it is compensating for.

        A scroll that has not rendered its first frame yet reads the position from DPG when it does, so what it
        gets depends on whether the caller's write has been applied by then. Its target is shifted either way.
        """
        with cls.class_lock:
            instance = cls.instances.get(target_child_window)
            if instance is None:
                return None
            with instance.instance_lock:
                instance.target_y_scroll += delta
                instance._sv.shift(delta)
                if instance.prev_frame_new_y_scroll is None:
                    return int(dpg.get_y_scroll(target_child_window)) + delta
                # Shifted too, or the "has DPG applied my last write?" check would never pass again.
                instance.prev_frame_new_y_scroll += delta
                return instance.prev_frame_new_y_scroll

    def _set_y_scroll(self, new_y_scroll: int) -> None:
        """Move the scrollbar, and record where we put it.

        The pair belongs in one place. `commanded_y_scroll` exists so a caller can tell our writes from the
        user's, and a bare `dpg.set_y_scroll` anywhere else in this class would be invisible to that caller
        and therefore read as a user scroll.

        The box is written *before* DPG, deliberately. Either order leaves a brief window for a reader on
        another thread, but they are not equally bad: box-first means the caller may see a position DPG has
        not applied yet, which is the ordinary lagging-by-a-frame state the comparison already tolerates,
        whereas DPG-first means it may see a movement it has no record of commanding - which is exactly the
        signature of a user scroll, and the one reading we must never produce by accident.
        """
        if self.commanded_y_scroll is not None:
            self.commanded_y_scroll << new_y_scroll
        dpg.set_y_scroll(self.target_child_window, new_y_scroll)

    def render_frame(self, t: int) -> sym:
        if not self.reified:  # ghost mode
            return action_cancel

        update_pending_threshold = 4  # Frames. Smaller threshold looks better, but may fire prematurely if a GUI update takes too many frames.
        action = action_continue

        with self.instance_lock:
            current_y_scroll = dpg.get_y_scroll(self.target_child_window)
            if not self.smooth:
                if current_y_scroll == self.target_y_scroll:
                    action = action_finish
                    # If we reach the start or the end of the scrollable, flash it.
                    if self.flasher is not None:
                        self.flasher.show_by_position(self.target_y_scroll)
                # First frame in this scroll? -> do it
                elif self.prev_frame_new_y_scroll is None:
                    new_y_scroll = self.target_y_scroll
                    self.prev_frame_new_y_scroll = new_y_scroll  # No longer first frame (in non-smooth mode, doesn't matter what value we store here as long as it's not `None`).
                    self._set_y_scroll(new_y_scroll)
                # Waited for a short timeout? -> time to check for end of scrollbar (but this shouldn't happen now that `scroll_info_panel_to_position` clamps the value to the max allowed by the scrollbar)
                elif self.update_pending_frames >= update_pending_threshold:
                    action = action_finish
                    if current_y_scroll != self.target_y_scroll:
                        logger.debug(f"SmoothScrolling.render_frame: frame {dpg.get_frame_count()}: instance for '{self.target_child_window}': did not reach target position (target position past end of scrollbar?)")
                        if self.flasher is not None:
                            self.flasher.show(where="bottom")
                # Waiting for the timeout?
                else:
                    self.update_pending_frames = self.update_pending_frames + 1
            else:
                # Only proceed if DPG has actually applied our previous update, or if this is the first update since this scroll animation was started.
                # This prevents stuttering, as well as keeps our subpixel calculations correct.
                if self.prev_frame_new_y_scroll is None or current_y_scroll == self.prev_frame_new_y_scroll:
                    self.update_pending_frames = 0

                    # First frame: sync SmoothInt from DPG's current scroll position.
                    if self.prev_frame_new_y_scroll is None:
                        self._sv.set_immediate(current_y_scroll)
                        self._sv.target = self.target_y_scroll

                    # Advance the interpolation by one frame.
                    # Use DPG's averaged frame rate for dt (more stable than wall-clock delta).
                    fps = dpg.get_frame_rate()
                    dt = 1.0 / fps if fps > 0 else 1.0 / CALIBRATION_FPS  # `get_frame_rate` reads 0 until its average has samples, i.e. at startup
                    still_animating = self._sv.update(dt=dt)
                    new_y_scroll = self._sv.current
                    self.last_step = abs(new_y_scroll - current_y_scroll)  # how far this frame moved the view; see the attribute's note in `__init__`

                    logger.debug(f"SmoothScrolling.render_frame: frame {dpg.get_frame_count()}: instance for '{self.target_child_window}': old raw = {current_y_scroll}, subpixel = {self._sv.current_exact}, new int = {new_y_scroll}, target = {self.target_y_scroll}")

                    if not still_animating:
                        new_y_scroll = self._sv.target
                        action = action_finish
                        logger.debug(f"SmoothScrolling.render_frame: frame {dpg.get_frame_count()}: instance for '{self.target_child_window}': scrolling completed")

                        # If we reach the start or the end of the scrollable, flash it.
                        if self.flasher is not None:
                            self.flasher.show_by_position(self.target_y_scroll)

                    if action is action_continue:
                        self.prev_frame_new_y_scroll = new_y_scroll

                    self._set_y_scroll(new_y_scroll)

                # Timeout waiting for DPG to update the position? -> probably end of scrollbar (but shouldn't happen now that `scroll_info_panel_to_position` clamps the value to the max allowed by the scrollbar)
                elif self.update_pending_frames >= update_pending_threshold:
                    action = action_finish
                    logger.info(f"SmoothScrolling.render_frame: frame {dpg.get_frame_count()}: instance for '{self.target_child_window}': timeout waiting for the scrollbar to reach the position we wrote ({self.prev_frame_new_y_scroll}); it is at {current_y_scroll}, target was {self.target_y_scroll}. DPG clamps a write to the scrollable range as it stands, so this is what a request past the end looks like. Giving up and recording where it actually is.")
                    # Record where the panel *is*, not where we asked it to go. Leaving the record on an
                    # unreachable value is not cosmetic: a caller comparing the two - `should_follow_tail`
                    # does - reads the difference as the user having scrolled, and there is nothing left
                    # running to correct it afterwards, because this branch is the animation giving up.
                    # Observed rather than predicted, deliberately: `get_y_scroll_max` cannot be trusted at
                    # the moment of a write (it reads 0 before layout), so the position DPG reports here is
                    # the only reliable statement of what the write achieved.
                    # See `investigations/follow-tail-drift/`.
                    if self.commanded_y_scroll is not None:
                        self.commanded_y_scroll << current_y_scroll
                    if self.flasher is not None:
                        self.flasher.show(where="bottom")

                # Waiting for DPG to update the position?
                else:
                    self.update_pending_frames = self.update_pending_frames + 1

        return action

    def start(self) -> None:
        """Hand this instance's request to whichever animation will run it. Called by `scroll`.

        Manages de-duplication (when added to the same GUI element as an existing animation of this type).

        When an animation is already running on this GUI element, the running instance **adopts this
        request whole** and this instance becomes an inert ghost. Adopting the destination alone is not
        enough: the surviving instance is only a vehicle, whereas `smooth`, `smooth_step`, `flasher` and
        `commanded_y_scroll` are properties of *this* scroll request and describe how it should look and
        who asked for it.

        Getting that wrong is not subtle in practice. One user-initiated scroll creates an instance
        carrying a flasher; if every subsequent tail-follow merely retargets it, the flasher stays attached
        and the overlay strobes once per streamed chunk for the length of the reply. The mirror case loses
        a wanted flash instead: a follow instance in flight when the user clicks jump-to-latest would
        swallow the confirmation. "Latest wins, wholesale" is also simply an easier rule to hold than one
        with a carve-out in it.

        `finish_callback` is the exception: it **chains** rather than being replaced. The reason is that it
        does not describe a request at all - it means "this animation object has ended", and a retarget
        ends nothing. The running instance persists and is merely re-aimed, so a caller holding a reference
        to it still holds a live one. Visualizer depends on exactly that: it keeps `_scroll_animation`
        pointing at the reified instance in order to stop *that* animation before swapping the info panel's
        content, and its callback exists to null the reference once the object dies. Firing it at handover
        would null a reference that is still live, and the stop would then silently stop nothing.

        Replacing it is equally wrong in the mirror direction: the outgoing caller would never be told, and
        Visualizer's reference would dangle at a finished instance - whose `finish` pops from `instances`
        without a default, so the next stop attempt raises `KeyError`.

        So every caller that asked to be notified is notified, once, when the instance actually finishes.
        Callbacks are deduplicated by identity, which bounds the chain by the number of *distinct* callers
        rather than by the number of retargets - the difference matters because a streaming reply retargets
        once per arriving chunk. That dedup is not merely a guard: a callback meaning "it ended" should fire
        once even if its caller retargeted ten times.
        """
        with self.instance_lock:
            if self.reified:  # already running (avoid double resource allocation and registration)
                return

            with type(self).class_lock:
                # If an instance is already running on this GUI element, retarget it rather than starting a
                # second animation. The seamless transition is the point: the surviving instance keeps its
                # subpixel position, so the movement bends toward the new target instead of jumping.
                if self.target_child_window in type(self).instances:
                    other = type(self).instances[self.target_child_window]
                    with other.instance_lock:
                        other.target_y_scroll = self.target_y_scroll
                        other._sv.target = self.target_y_scroll

                        other.smooth = self.smooth
                        other.smooth_step = self.smooth_step
                        other._sv.rate = self.smooth_step  # the field and the interpolator's copy move together
                        other.flasher = self.flasher
                        other.commanded_y_scroll = self.commanded_y_scroll

                        for callback in self.finish_callbacks:
                            if callback not in other.finish_callbacks:
                                other.finish_callbacks.append(callback)
                    return

                type(self).instances[self.target_child_window] = self
                self.reified = True  # This is the instance that animates `self.target_child_window`.

    def finish(self) -> None:
        """Call any registered finish callbacks, and clean up resources upon the end of the animation.

        There may be several: retargeting chains each new request's callback onto the surviving instance
        rather than replacing it, so everyone who asked to be told is told here, in registration order.

        **A ghost finishing is a no-op.** A ghost owns nothing - its request was handed to the running
        instance and its own callbacks were chained there - so acting as though it owned something would
        evict the instance that is actually animating, and run those callbacks a second time. This is
        reachable: `Animator.clear` finalizes every registered animation, and a caller that writes
        `animator.add(SmoothScrolling(...))` registers whichever of the two it got.

        **Deregistration happens before the callbacks, not after.** A callback is explicitly allowed to
        start a new scroll animation; if this instance were still registered at that moment, the new request
        would retarget a corpse and then be discarded by the very `pop` that follows. Popping first means it
        reifies properly instead. The atomicity the class promises is unaffected - `class_lock` is held
        throughout, so another thread still blocks until teardown completes.

        A callback that raises does not take the others with it. Teardown has already completed by then,
        which is the ordering that makes this safe rather than merely tidy.
        """
        with type(self).class_lock:
            if type(self).instances.get(self.target_child_window) is not self:  # ghost, or already finished
                return
            type(self).instances.pop(self.target_child_window)

            for callback in self.finish_callbacks:
                try:
                    callback()
                except Exception as exc:
                    logger.warning(f"SmoothScrolling.finish: instance for '{self.target_child_window}': finish callback {callback} raised, continuing teardown: {type(exc)}: {exc}")

class WidgetSwap(Animation):
    class_lock = threading.RLock()
    instances = {}  # DPG tag or ID (of `child_window`) -> animation instance

    def __init__(self,
                 child_window: Union[str, int],
                 commanded_y_scroll: Optional[box] = None):
        """Replace widgets in a scrollable child window with already-built replacements, without the view moving.

        **Use the `swap` classmethod**, which is the supported way to start one of these.

        A replacement is built hidden, just before the widget it replaces, and handed over here. Showing it and
        deleting the old one changes the content's height by however much the two differ — which is invisible
        below the top of the viewport, where content simply reflows, and a jump above it, where everything on
        screen is pushed along. So for a widget above the top, the scroll is moved by the height change first,
        **one frame before** the swap: a scroll written in some frame is applied a frame later than a change to
        the widget tree made at the same moment (measured, `investigations/chat-search-highlight/`), so writing
        it early is what lands the two together.

        The height change has to be known before the replacement is laid out, which is the caller's business —
        a hidden widget measures nothing. For Markdown, `dpg_markdown.MarkdownText.rows` predicts it.

        Requests for the same child window made before its next frame are batched into one correction and
        swapped together; later ones wait for the next cycle.

        `child_window`: DPG tag or ID of the scrolling child window.
        `commanded_y_scroll`: `unpythonic.box`, optional. Receives every scroll position this writes, like
                              `SmoothScrolling`'s parameter of the same name — pass the same box, so that a
                              correction does not read as the user scrolling.

        If a `SmoothScrolling` is running on the same window, it is shifted by the correction, so the glide
        carries on toward where its target has moved to rather than undoing the correction.
        """
        super().__init__()
        self.child_window = child_window
        self.commanded_y_scroll = commanded_y_scroll
        self.pending = []  # [(old, new, height_change), ...], appended by `swap`, taken by `render_frame`
        self.in_flight = []  # the batch whose correction has been written, to be swapped on the next frame
        self.corrected_y_scroll = None  # the position that correction wrote, re-asserted as the batch is swapped

    @classmethod
    def swap(cls,
             child_window: Union[str, int],
             old: Union[str, int],
             new: Union[str, int],
             height_change: int,
             commanded_y_scroll: Optional[box] = None) -> "WidgetSwap":
        """Show `new` and delete `old` on a coming frame, holding the view still. Callable from any thread.

        `new`: the replacement, built with `show=False` and placed where `old` is (`before=old`).
        `height_change`: laid-out height of `new` minus that of `old`, in pixels.

        Returns the animation that will do it, which serves every request for `child_window` until it has none.
        """
        with cls.class_lock:
            instance = cls.instances.get(child_window)
            if instance is None:
                instance = cls.instances[child_window] = cls(child_window, commanded_y_scroll=commanded_y_scroll)
                instance.pending.append((old, new, height_change))
                return animator.add(instance)
            if commanded_y_scroll is not None:
                instance.commanded_y_scroll = commanded_y_scroll
            instance.pending.append((old, new, height_change))
            return instance

    def render_frame(self, t: int) -> sym:
        with type(self).class_lock:
            if self.in_flight:  # the correction went in on the previous frame
                self._swap_batch(self.in_flight)
                if self.corrected_y_scroll is not None:
                    # Re-asserted, because DPG clamps a write to the scroll range as it stood: a correction for
                    # content growing above the viewport, written near the end, is cut short until the new
                    # content has raised the range.
                    with guiutils.nonexistent_ok():
                        self._set_y_scroll(self.corrected_y_scroll)
                self.in_flight = []
                self.corrected_y_scroll = None
                return self._continue_or_finish()

            batch, self.pending = self.pending, []
            correction = self._correction_for(batch)
            if correction == 0:
                self._swap_batch(batch)
                return self._continue_or_finish()
            self._shift_scroll(correction)
            self.in_flight = batch
            return action_continue

    def _continue_or_finish(self) -> sym:
        """Keep going if more requests arrived, else deregister now. Called holding `class_lock`.

        Deregistering here rather than in `finish` is what keeps a request from being lost: `finish` runs after
        the animator has seen this frame's answer, and a `swap` arriving in between would join an instance that
        has already decided to stop.
        """
        if self.pending:
            return action_continue
        if type(self).instances.get(self.child_window) is self:
            type(self).instances.pop(self.child_window)
        return action_finish

    def _correction_for(self, batch) -> int:
        """How far to move the scroll so that nothing on screen moves: the height changes above the viewport's top.

        "Above" means the widget's top is: a widget straddling the top has its visible lower part held in place,
        and reflows within it. A widget inside a hidden container occupies no height either way, and counts
        nothing.
        """
        with guiutils.nonexistent_ok():
            viewport_top = guiutils.get_widget_pos(self.child_window)[1]
            total = 0
            for old, new, height_change in batch:
                if not dpg.does_item_exist(old) or not guiutils.is_shown_all_the_way_up(old):
                    continue
                if guiutils.get_widget_pos(old)[1] < viewport_top:
                    total += height_change
            return total
        return 0  # the child window itself is gone

    def _swap_batch(self, batch) -> None:
        for old, new, height_change in batch:
            # Whichever of the two is gone, the other goes too. A missing original was rebuilt away, so the
            # replacement has nothing left to replace; a missing replacement was superseded by its owner — a
            # streaming message re-rendering its last paragraph, say — which has already drawn a fresh one,
            # and the original, handed over here, has no owner left to delete it.
            with guiutils.nonexistent_ok():
                if dpg.does_item_exist(old) and dpg.does_item_exist(new):
                    dpg.show_item(new)
                    dpg.delete_item(old)
                    continue
            for item in (old, new):
                with guiutils.nonexistent_ok():
                    dpg.delete_item(item)

    def _shift_scroll(self, delta: int) -> None:
        with guiutils.nonexistent_ok():
            maybe_position = SmoothScrolling.shift(self.child_window, delta)
            if maybe_position is None:  # no glide running
                maybe_position = int(dpg.get_y_scroll(self.child_window)) + delta
            self.corrected_y_scroll = maybe_position
            self._set_y_scroll(maybe_position)

    def _set_y_scroll(self, y_scroll: int) -> None:
        """Move the scrollbar, and record where we put it. Box first, for the reason `SmoothScrolling._set_y_scroll` gives."""
        if self.commanded_y_scroll is not None:
            self.commanded_y_scroll << y_scroll
        dpg.set_y_scroll(self.child_window, y_scroll)

# The FPS-corrected exponential decay math lives in `raven.common.smoothvalue`, and the full derivation —
# Newton's law of cooling, solved for the per-frame step — is in the comments of its `fps_corrected_step`.
# The avatar's pose interpolator, `raven.server.modules.avatar.Animator.interpolate`, is the other caller.

# --------------------------------------------------------------------------------
# Pulsation envelope

def pulsating_alpha(t0: int, now: int, cycle_duration: float) -> int:
    """The alpha a pulsation is at right now. For pulsating something that has no theme color.

    `t0`, `now`: as `time.monotonic_ns()`. `t0` is when the cycle last started.
    `cycle_duration`: seconds for one complete cycle, which starts and ends fully opaque.

    Returns the alpha, an int in [64, 255].
    """
    # Shared with `PulsatingColor` so that two marks meaning the same thing breathe together. A drawn shape
    # is out of that animation's reach — DPG draw items take a colour, not a theme — so the alternative is
    # a second copy of this arithmetic, drifting a shade off it.
    cycle_pos = ((now - t0) / 10**9) / cycle_duration
    cycle_pos = cycle_pos - float(int(cycle_pos))  # fractional part; raw position in the cycle
    a_base = 64
    return a_base + int((255 - a_base) * pulsation_envelope(cycle_pos))


def pulsation_envelope(t: float) -> float:
    """Cosine-squared envelope: 1 at *t*=0, 0 at *t*=0.5, 1 at *t*=1.

    Used by `PulsatingColor` and available for manual alpha calculations
    (e.g. compare mode tile fade). *t* is the normalized cycle position
    [0, 1], where 0 and 1 are cycle boundaries.

    The curve provides smooth acceleration and deceleration (slow at
    the extremes, fast in the middle).
    """
    return math.cos(t * math.pi) ** 2

# --------------------------------------------------------------------------------

class PulsatingColor(Animation):
    def __init__(self,
                 cycle_duration: float,
                 theme_color_widget: Union[str, int],
                 ambient: bool = True):
        """A simple cyclic animation to pulsate a color by varying its alpha.

        `cycle_duration`: seconds, for one complete cycle.
                          A cycle starts and ends with full alpha (fully opaque).

        `ambient`: See `Animation`. Defaults to `True` here, unlike the base class: this animation never
                   ends on its own, and every use of it in Raven is an indicator that cycles for as long as
                   its widget is on screen. Pass `False` for a use that is not one — the frame rate is then
                   held up while it plays. The transient "look here, this just changed" role belongs to
                   `WidgetFlash`.

        `theme_color_widget`: DPG tag or ID of the theme color to pulsate.
                              This is parameterized so you can create your own and
                              attach it to any theme component you want.

                              May also be a list or tuple of them, which then pulsate as one — same color,
                              same phase, one animation. That is what a mark drawn by more than one theme
                              needs: a table cursor whose cells wear different alignments needs a theme
                              variant per alignment, and they are one cursor.

                              The set is not fixed at creation — see `attach` and `detach`, which is how a
                              mark appearing while this one is already breathing joins its phase instead of
                              starting a beat of its own.

                              The color is shared, not per widget: `self.rgb` holds it, and assigning to
                              that attribute recolors every widget this animation drives (which is how
                              `raven-conference-timer` changes its pause glow while it runs).

        Example::

            with dpg.theme(tag="my_pulsating_red_text_theme"):
                with dpg.theme_component(dpg.mvAll):
                    pulsating_red_color = dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 96, 96))

            pulsating_red_animation = PulsatingColor(cycle_duration=2.0,
                                                     theme_color_widget=pulsating_red_color)
            animator.add(pulsating_red_animation)

        Then bind the theme "my_pulsating_red_text_theme" to the GUI widget(s) that you want
        to have the pulsating red text color.

        This animation, once created, runs continuously in the background.

        To reset the pulsation sequence, call the `reset` method. This is useful e.g. when an
        indicator icon bound to the theme appears, so that the pulsation animation always starts
        at the same animation frame.
        """
        super().__init__(ambient=ambient)
        self.cycle_duration = cycle_duration
        self._widgets_lock = threading.Lock()
        # A DPG widget is a tag or an ID, so anything that is neither a `str` nor an `int` is a collection
        # of them. Normalized here so that the render loop has one shape to write to.
        self.theme_color_widgets = ([theme_color_widget] if isinstance(theme_color_widget, (str, int))
                                    else list(theme_color_widget))
        self.rgb = dpg.get_value(self.theme_color_widgets[0])[:3]  # get the initial RGB color

    def attach(self, theme_color_widget: Union[str, int]) -> None:
        """Add `theme_color_widget` to those this animation drives, at the phase it is already at.

        Nothing happens if it is attached already.
        """
        # The alternative — one animation per widget — would put them in step only if they all started at
        # the same moment, and the whole point of a shared rhythm is that a mark appearing later joins the
        # one already breathing rather than starting its own beat half a cycle out.
        with self._widgets_lock:
            if theme_color_widget not in self.theme_color_widgets:
                self.theme_color_widgets.append(theme_color_widget)

    def detach(self, theme_color_widget: Union[str, int]) -> None:
        """Stop driving `theme_color_widget`, leaving it at whatever color it was last written.

        Nothing happens if it is not attached.
        """
        with self._widgets_lock:
            try:
                self.theme_color_widgets.remove(theme_color_widget)
            except ValueError:  # not attached
                pass

    def render_frame(self, t: int) -> sym:
        if (t - self.t0) / 10**9 > self.cycle_duration:  # prevent loss of accuracy in long sessions
            self.reset()

        alpha = pulsating_alpha(self.t0, t, self.cycle_duration)
        color = (*self.rgb, alpha)
        with self._widgets_lock:  # `attach` and `detach` can arrive from any thread, and this iterates
            theme_color_widgets = list(self.theme_color_widgets)
        for theme_color_widget in theme_color_widgets:
            dpg.set_value(theme_color_widget, color)

        return action_continue

# --------------------------------------------------------------------------------
# Animated overlay

# Frames to wait after a mouse-wheel event before asking where the scroll ended up. DPG applies the wheel
# scroll internally, during the frame, so a wheel handler runs too early to see the result.
WHEEL_SETTLE_FRAMES = 1


class _WheelSettleCheck(Animation):
    """One-shot: a frame after the wheel moved a scrollable, ask its flasher where the scroll landed.

    Registered with the animator rather than driven by a per-app tick, so a view gets this from the
    animator its app already runs, with nothing added to any render loop. See
    `ScrollEndFlasher.note_wheel_scroll`.
    """

    def __init__(self, flasher: "ScrollEndFlasher"):
        super().__init__()
        self.flasher = flasher
        self.remaining = WHEEL_SETTLE_FRAMES

    def render_frame(self, t: int) -> sym:
        self.remaining -= 1
        if self.remaining > 0:
            return action_continue
        self.flasher.show_by_position(dpg.get_y_scroll(self.flasher.target))  # tag
        return action_finish


# Inherit from `Overlay` first, so that `super().__init__(...)` passes its arguments where we want it to.
# Then the `super().__init__()` call inside `Overlay.__init__` will initialize the `Animation` part.
class ScrollEndFlasher(Overlay, Animation):
    def __init__(self, *,
                 target: Union[str, int],
                 tag: str,
                 duration: float,
                 font: Union[str, int],
                 text_top: str,
                 text_bottom: str,
                 custom_finish_pred: Optional[Callable] = None):
        """Flasher to indicate when the end of a scrollable area has been reached.

        **It has two jobs, and both are deliberate.** It announces *arrival* at an end, and it marks a
        *refused* request to go further. Firing on arrival is not noise to be trimmed: half the point is to
        show the wall as you reach it, so nobody has to walk into it once to discover it is there. A design
        that flashed only on refusal was tried in the thumbnail grid on 2026-08-14 and rejected on sight -
        it also made that widget inconsistent with the other two.

        **Budget one trigger per way the user can move the view, and check that list rather than assuming
        the scroll animation covers it.** `SmoothScrolling` only knows about movements it performs, so it
        covers exactly the paths that go through it:

        - *Keys and programmatic scrolls* go through it, so pass it a `flasher` and both jobs are done: it
          flashes when a scroll lands on an end, and a refused scroll is a scroll landing on the end it is
          already at.
        - *The mouse wheel does not.* DPG scrolls a child window internally, so no animation exists and
          nothing fires. **This is the one that gets missed**, because the view visibly scrolls and looks
          handled. Hook the wheel and call `show_by_position` with the window's current scroll position -
          Visualizer's info panel and `raven.common.gui.thumbnailgrid` both do. Note the position reads
          *before* DPG applies the event, so this catches a wheel turned while already at an end.
        - *A cursor whose scrolling merely follows it* does not either, on the refusal side: a cursor
          clamped at the last row requests no scroll for the animation to see. Arrival still comes from the
          scroll. `thumbnailgrid` is the worked example.

        Librarian's chat log has only the first of the three, which is why it needs only the `flasher`.

        `target`: DPG ID or tag. The child window for which to build the overlay.
        `tag`: DPG tag, for naming the overlay.
        `duration`: float, fadeout animation duration in seconds.
        `font`: DPG id or tag. A font to use to render `text_top` and `text_bottom`.
        `text_top`: Text (or symbol) shown when cannot scroll further up.
        `text_bottom`: Text (or symbol) shown when cannot scroll further down.
        `custom_finish_pred`: optional 1-arg callable, must return `bool`.
                              The argument is the `ScrollEndFlasher` instance.
                              Called just before rendering a frame.
                              If the function returns `True`, the animation finishes
                              (and triggers cleanup), without rendering the current frame.
        """
        super().__init__(target, tag)

        self.duration = duration
        self.font = font
        self.text_top = text_top
        self.text_bottom = text_bottom
        self.custom_finish_pred = custom_finish_pred

        self.window_top = None
        self.drawlist_top = None
        self.window_bottom = None
        self.drawlist_bottom = None

        self.animation_running = False
        self.where = None  # the kind of the currently running animation: "top", "bottom", or "both"

    def show_by_position(self, target_y_scroll: int) -> Optional[str]:
        """Like `show`, but determine position automatically.

        `target_y_scroll`: int, target scroll position, in scrollbar coordinates of `self.target`.
                           Special value -1 means the end position.

        The scroll position is parameterized to allow animated scrolling to work;
        if you get it from the scrollbar (`dpg.get_y_scroll(some_child_window)`),
        the value may be out of date if it is being updated during the current frame.

        This allows dispatching the flashing animation immediately, without waiting
        for one frame (or sometimes several frames; see source code of `SmoothScrolling`)
        for the scrollbar position to update.

        Returns which end was flashed (one of "top", "bottom", "both"),
        or `None` if `target_y_scroll` was not at either end.

        **With less than a screenful the answer is "both", and that is a decision, not a shortcut.** It has
        now been arrived at twice, so here is the argument. A directional answer is not available in this
        case: by the time a flash is dispatched, all that is left of the request is a position. A page-down
        that clamped to 0 and a page-up that clamped to 0 are the same call, and a scroll that was already
        where it was asked to go has no direction at all. Supplying one would mean threading the original
        request's direction through `SmoothScrolling` to here, and still answering "both" wherever there
        was no direction to thread.

        It is also the better answer. Both arrows say *"nothing above, nothing below - you are seeing all
        of it"*, which is a different fact from "you have reached the bottom" and the one worth having in
        the case where a view has no hidden content. Callers that flash from something other than a
        position - a refused cursor move, say - should match this rule rather than report their own
        direction, or one widget's keyboard ends up disagreeing with its own mouse wheel.
        """
        max_y_scroll = dpg.get_y_scroll_max(self.target)  # tag

        if target_y_scroll == -1:  # end?
            target_y_scroll = max_y_scroll

        where = None
        if max_y_scroll > 0:
            if target_y_scroll == 0:
                where = "top"
            elif target_y_scroll == max_y_scroll:
                where = "bottom"
        else:  # less than a screenful of data -> reached both ends.
            if target_y_scroll == 0:
                where = "both"

        logger.debug(f"ScrollEndFlasher.show_by_position: target_y_scroll = {target_y_scroll}, max_y_scroll = {max_y_scroll}, where = {where}")

        if where is not None:
            self.show(where)

        return where

    def show(self, where: str) -> None:
        """Dispatch the animation.

        This indicates in the GUI that the target child window cannot scroll any further
        in the specified direction.

        `where`: str, the extremity that has been reached. One of "top", "bottom", "both".
                 Here "both" is useful if there is less than one screenful of data

                 Sometimes using "both" is also easier, when there is no meaningful delta
                 from which to compute the direction the user is scrolling to, such as
                 with an instant programmatic jump to the scroll target position.
        """
        if self.animation_running:  # only one simultaneous animation per instance; replace old animation if it exists (effectively restarting the animation).
            animator.cancel(self, finalize=False)  # no need to call `finish` since we'll start a new animation of the same type on the same GUI element right away.
        self.animation_running = True
        self.where = where
        animator.add(self)

    def hide(self) -> None:
        """Hide the overlay immediately. Called automatically by `finish` when the animation ends."""
        if self.window_top is not None:
            dpg.hide_item(self.window_top)
        if self.window_bottom is not None:
            dpg.hide_item(self.window_bottom)

    def render_frame(self, t: int) -> sym:
        """Called automatically by `Animator`."""
        if dpg.get_frame_count() < 10:
            return action_continue

        dt = (t - self.t0) / 10**9  # seconds since t0
        animation_pos = dt / self.duration

        if animation_pos >= 1.0:
            return action_finish
        if self.custom_finish_pred is not None and self.custom_finish_pred(self):
            return action_finish

        scroll_ends_here_color = [196, 196, 255, 64]

        r = numutils.clamp(animation_pos)
        r = numutils.nonanalytic_smooth_transition(r)
        alpha = (1.0 - r) * scroll_ends_here_color[3]
        scroll_ends_here_color[3] = alpha

        with self.overlay_update_lock:
            # We want 8 pixels of rounding on each side (like window rounding),
            # so we must make the overlay window 16 pixels larger in each direction.
            config = dpg.get_item_configuration(self.target)
            w = config["width"]
            h = config["height"]
            w += 16
            h += 16

            # Child windows don't have a `rect_min`; instead, they have `pos`.
            pos = dpg.get_item_pos(self.target)
            # Center the overlay on the target. Now this window covers the target child window.
            pos = [pos[0] - 8, pos[1] - 8]

            # Use two windows, one for each end, to avoid the overlay capturing mouse input (especially the wheel) while it is shown.
            # We create these just once.
            if self.window_top is None:
                logger.debug(f"ScrollEndFlasher.build: frame {dpg.get_frame_count()}: instance '{self.tag}' creating overlay (top)")
                self.window_top = dpg.add_window(show=False, modal=False, no_title_bar=True, tag=f"{self.tag}_window_top",
                                                 pos=pos,
                                                 width=w, height=48,
                                                 min_size=[1, 1],  # or DPG silently makes this 100 tall; see note below
                                                 no_collapse=True,
                                                 no_focus_on_appearing=True,
                                                 no_resize=True,
                                                 no_move=True,
                                                 no_background=True,
                                                 no_scrollbar=True,
                                                 no_scroll_with_mouse=True)
                self.drawlist_top = dpg.add_drawlist(width=w, height=48, parent=self.window_top)
            if self.window_bottom is None:
                logger.debug(f"ScrollEndFlasher.build: frame {dpg.get_frame_count()}: instance '{self.tag}' creating overlay (bottom)")
                # `min_size` matters more here than it looks. It defaults to about [100, 100] and clamps an
                # *explicit* size, not only an autosize one — so these 48 px bands were really 100 px, and a
                # DPG window swallows the mouse across its whole rect whether or not it draws a background.
                # The surplus was therefore an invisible dead zone for the wheel: 52 px over the panel from
                # the top band, and 52 px past its bottom edge from this one, for as long as a flash lasted.
                # Which is the very thing splitting this overlay into two windows was meant to avoid.
                # Measured 2026-08-03; see `investigations/dpg-overlays/`.
                self.window_bottom = dpg.add_window(show=False, modal=False, no_title_bar=True, tag=f"{self.tag}_window_bottom",
                                                    pos=[pos[0], pos[1] + h - 48],
                                                    width=w, height=48,
                                                    min_size=[1, 1],
                                                    no_collapse=True,
                                                    no_focus_on_appearing=True,
                                                    no_resize=True,
                                                    no_move=True,
                                                    no_background=True,
                                                    no_scrollbar=True,
                                                    no_scroll_with_mouse=True)
                self.drawlist_bottom = dpg.add_drawlist(width=w, height=48, parent=self.window_bottom)

            # logger.debug(f"Dimmer.build: frame {dpg.get_frame_count()}: instance '{self.tag}' updating geometry and drawing")  # too spammy

            dpg.delete_item(self.drawlist_top, children_only=True)
            dpg.configure_item(self.window_top, width=w, height=48)
            dpg.configure_item(self.drawlist_top, width=w, height=48)

            dpg.delete_item(self.drawlist_bottom, children_only=True)
            dpg.configure_item(self.window_bottom, width=w, height=48)
            dpg.configure_item(self.drawlist_bottom, width=w, height=48)
            dpg.set_item_pos(self.window_bottom, [pos[0], pos[1] + h - 48])

            icon_size = 24
            def draw_on(parent, icon_text):
                # TODO: Improve the visual look (a cap of a circle would look better than a rounded rectangle)
                dpg.draw_rectangle((0, 0), (w - 16, 32), color=(0, 0, 0, 0), fill=scroll_ends_here_color, rounding=8, parent=parent)
                # TODO: Get rid of the kluge offsets.
                icon_upper_left = ((w - icon_size) // 2 - 12 + 3, 3)  # make the icon exactly centered on the rounded rectangle (this was measured in GIMP)  # 3 px: inner padding?
                t = dpg.draw_text(icon_upper_left, icon_text, size=icon_size, color=scroll_ends_here_color, parent=parent)
                dpg.bind_item_font(t, self.font)
            if self.where in ("top", "both"):
                draw_on(self.drawlist_top, icon_text=self.text_top)
            if self.where in ("bottom", "both"):
                draw_on(self.drawlist_bottom, icon_text=self.text_bottom)

            # # Draw a "no" symbol (crossed-out circle). (See also `fa.ICON_BAN`.)
            # circle_center = (w / 2 - 8, 14)
            # circle_radius = 12
            # line_thickness = 4
            # offs_45deg = circle_radius * 0.5**0.5
            # dpg.draw_circle(circle_center, circle_radius,
            #                 thickness=line_thickness, color=(120, 180, 255, alpha),  # blue, with alpha
            #                 parent=self.drawlist_top)
            # dpg.draw_line((circle_center[0] - offs_45deg, circle_center[1] - offs_45deg),
            #               (circle_center[0] + offs_45deg, circle_center[1] + offs_45deg),
            #               thickness=line_thickness, color=(120, 180, 255, alpha),  # blue, with alpha
            #               parent=self.drawlist_top)

            dpg.show_item(self.window_top)
            dpg.show_item(self.window_bottom)

        return action_continue

    def finish(self) -> None:
        """Clean up upon the end of the animation."""
        self.animation_running = False
        self.where = None
        self.hide()

    def note_wheel_scroll(self) -> None:
        """Call this from a mouse-wheel handler over the scrollable this flasher watches.

        The wheel is the movement path nothing else here can see: DPG scrolls a child window internally,
        so no `SmoothScrolling` exists to carry the flasher. Every view with a scrollbar needs this, and it
        is easy to miss precisely because the view visibly scrolls and so looks handled.

        **Checks twice**, because a wheel handler runs before DPG has applied the event. The immediate
        check catches a wheel turned while already at an end; a one-shot animation re-checks once the
        scroll has landed, catching the turn that *arrives* at one. Without the second, a lone tick onto
        the end is silent — a burst hides that, since the next tick reports it, but a single tick does not.

        During a burst each event schedules its own re-check, which is what keeps the overlay lit for as
        long as the wheel keeps turning.
        """
        self.show_by_position(dpg.get_y_scroll(self.target))  # tag
        animator.add(_WheelSettleCheck(self))

    def destroy(self) -> None:
        """Stop this flasher and delete its overlay windows. For a flasher that outlives its usefulness.

        `finish` only *hides* the overlay, which is right for an animation that has ended and may run
        again. An app-lifetime flasher never needs more than that, which is why the two other users do not
        call this; a flasher belonging to a widget that gets rebuilt does, or its windows accumulate.
        """
        animator.cancel(self, finalize=True)
        for window in (self.window_top, self.window_bottom):
            if window is not None and dpg.does_item_exist(window):  # tag
                dpg.delete_item(window)
        self.window_top = None
        self.window_bottom = None
        self.drawlist_top = None
        self.drawlist_bottom = None
