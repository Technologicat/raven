"""DPG GUI utilities.

This module is licensed under the 2-clause BSD license, to facilitate integration anywhere.
"""

# In the order the definitions appear below, so a reader can predict where to look for one — including
# the constants, which are not all in one place: the colours sit at the top and the default-theme metrics
# in the middle, next to the geometry helpers that need them.
__all__ = ["screen_to_content", "content_to_screen", "zoom_keep_point",  # re-exported from `layout_math`
           "compute_zoom_to_fit", "compute_tooltip_position_scalar",  # ...ditto

           "DISABLED_TEXT_COLOR", "DEFAULT_TEXT_COLOR", "DEFAULT_BUTTON_BG_COLOR",  # what the default theme draws
           "TOGGLED_BUTTON_COLOR", "TOGGLED_BUTTON_HOVER_COLOR",  # a button that stays down
           "DIM_TEXT_COLOR",  # secondary text: a hint, the help beneath a value
           "CAUTION_COLOR",  # "read this, but nothing has gone wrong"
           "SEARCH_HIGHLIGHT_COLOR",  # a search match, inside otherwise normally coloured text
           "LINK_COLOR",  # text that does something when clicked
           "SECTION_SEPARATOR_SPACING",  # the constellation's vertical rhythm
           "DEBUG_OVERLAY_COLOR", "DEBUG_OVERLAY_FONT_SIZE", "DEBUG_OVERLAY_INSET",  # how a numbers overlay looks

           "bootup", "teardown",  # the shared GUI machinery: start it at app start, stop it before `destroy_context`
           "is_shutting_down", "shutdown",  # app exit, driven from the render loop's `finally`, and the flag that says it has begun
           "load_extra_font",  # another font, once `bootup` has run
           "get_font_path",  # mostly internal, but available for exotic use cases
           "setup_default_font", "setup_icon_fonts", "setup_markdown", "setup_themes",  # granular low-level app bootup API
           "set_toggled",  # a button held down by `setup_themes`' toggled theme

           "nonexistent_ok",
           "maybe_delete_item", "has_child_items", "find_hidden_ancestor", "is_shown_all_the_way_up", "item_identifiers", "describe_item",

           "DPG_WINDOW_PADDING", "DPG_FRAME_PADDING_Y", "DPG_SCROLLBAR_SIZE", "DPG_BORDER_COLOR",  # default-theme metrics Raven has to know

           "get_widget_pos", "get_widget_size", "get_widget_relative_pos",
           "get_mouse_relative_pos", "is_mouse_on_widget",

           "sleep_until_next_frame",  # pacing the render loop
           "log_render_loop_stopped",

           "is_render_thread", "split_frame",  # frame waiting, guarded against deadlock
           "wait_for_resize",
           "park_offscreen", "recenter_window",

           "snap_slider", "toggle_checkbox",
           "COMBO_BROWSE_KEYS", "step_choice", "has_focus", "browse_combo",  # a combo driven from the keyboard
           "focus_item", "focus_arrived",  # a focus change, and where the keyboard is while one is in flight
           "release_caret", "set_input_text",
           "add_section_separator", "add_toolbar_separator",

           "MinimumShowTime",  # a status light that stays up long enough to be seen

           "get_pixels_per_plotter_data_unit",
           "PlotScreenMap"]  # viewport to plot coordinates, outside the plotting area too

import logging
logger = logging.getLogger(__name__)

import inspect
import os
import pathlib
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from unpythonic.env import env

import dearpygui.dearpygui as dpg

from ...vendor import DearPyGui_Markdown as dpg_markdown  # https://github.com/IvanNazaruk/DearPyGui-Markdown
from ...vendor.IconsFontAwesome6 import IconsFontAwesome6 as fa  # https://github.com/juliettef/IconFontCppHeaders

from .. import color

from . import fontsetup
from .layout_math import (screen_to_content, content_to_screen,  # noqa: F401 -- re-export
                          zoom_keep_point, compute_zoom_to_fit,
                          compute_tooltip_position_scalar)

# The grey Raven's disabled widgets render their text in. Exported because "disabled" is a *widget state*,
# and some things that should look unavailable cannot be in it — `fdialog`'s `..` entry has to stay
# clickable, since it is the way out of the directory, while reading like the entries the dialog will not
# return. Those reach for the colour directly rather than each inventing a grey.
DISABLED_TEXT_COLOR = (0.50 * 255, 0.50 * 255, 0.50 * 255, 1.00 * 255)

# The colour text renders in when it declares none of its own, which is the usual case: Raven's convention
# is to give text a colour only where it departs from normal, so plain labels and tooltip captions are bare.
#
# Measured rather than looked up, because DPG offers no way to ask — it exposes only `get_item_theme`, which
# hands back the bound theme item. Screenshot of uncoloured text rendered at 96 px, then the channel-wise
# maximum: pure white, over a plateau of five thousand pixels. The size is what makes that trustworthy;
# glyphs are antialiased, so at ordinary sizes a stem may have no fully covered pixel and every sample is a
# coverage-weighted blend of the colour rather than the colour.
#
# `setup_themes` binds it into the global theme, so this is what the text *is* rather than a transcription
# that can drift. Anything that has to fade *back* to normal text needs it, since DPG reports an undeclared
# colour as the sentinel `(-1, 0, 0, 1)` — a widget that never declared one has no destination of its own.
DEFAULT_TEXT_COLOR = (255, 255, 255)

# The background a button rests at, for animations that have to fade one back to normal. Measured the same
# way as `DEFAULT_TEXT_COLOR`, and opaque: a button renders identically over black and over white, so this
# is the colour rather than a composite of it against what happens to be behind.
#
# Declared in the global theme for a reason the text colour only has in principle. The value this replaced
# was `(45, 45, 48)`, correct when someone measured it and silently wrong by the time anyone looked again —
# so the fade ran to a colour a shade too dark and snapped at the end. Declaring it is what stops a
# transcription of a default from drifting away from the default.
DEFAULT_BUTTON_BG_COLOR = (51, 51, 55)

# A button that stays down (`toggled_button_theme`, `set_toggled`): a muted blue, opaque, and a lighter one under
# the mouse.
TOGGLED_BUTTON_COLOR = (36, 84, 122)
TOGGLED_BUTTON_HOVER_COLOR = (46, 108, 158)

# Secondary text, read after the text beside it: a hint, a count in brackets, the help beneath a tooltip's value.
# Unlike `DISABLED_TEXT_COLOR` it says nothing about whether anything can be used.
DIM_TEXT_COLOR = (140, 140, 140)

# The constellation's "read this, but nothing has gone wrong" orange.
#
# Owners so far: Raven-librarian's AI-disclosure label under the avatar and its LLM backend status row,
# and the Visualizer importer's notice that a run is going ahead without the LLM stages. None of those is
# an error — each wants reading before the user does anything else — and they are meant to be recognizably
# the same voice across the apps, which a value copied per app stays only until one of them is adjusted.
CAUTION_COLOR = (255, 180, 120)

# What a search match is drawn in, inside otherwise normally coloured text, in every app that highlights one.
SEARCH_HIGHLIGHT_COLOR = (255, 0, 0)

# Text that does something when clicked: the Markdown renderer's link colour (`DearPyGui_Markdown`'s
# `text_attributes`), so a clickable word outside Markdown reads as the links inside it do.
LINK_COLOR = (85, 135, 205)

# Blank space above and below a horizontal rule that divides one block of GUI from the next.
#
# Matched to Raven-librarian's chat log, where the rule ending a message has exactly this much room on
# each side — that is the constellation's rhythm for this shape, and a panel using a different number
# reads as a different app. Named rather than left as a default so the two can be compared.
SECTION_SEPARATOR_SPACING = 4

# How a debug numbers overlay is drawn, and how far its top left corner sits inside whatever it reports on.
#
# Shared because several of these exist across the constellation — the avatar's video counter, the chat
# graph's — and `Ctrl+Shift+M` is one state, "show me the numbers", showing whichever belong to the view
# that is up. Two overlays reached by the same key that do not look alike read as two features, and values
# copied per app agree only until one of them is adjusted.
#
DEBUG_OVERLAY_COLOR = (0, 255, 0)
DEBUG_OVERLAY_FONT_SIZE = 20
DEBUG_OVERLAY_INSET = (8, 0)  # (x, y) from the top left corner of the region reported on

# ---------------------------------------------------------------------------
# Fonts & themes
# ---------------------------------------------------------------------------

def bootup(font_size: int,
           font_basename: str = "OpenSans") -> env:
    """Perform GUI initialization common to the Raven constellation of apps.

    Must be called *after* `dpg.create_context()`, but *before* `dpg.create_viewport(...)`.

    This is the high-level orchestrator that calls `setup_default_font`,
    `setup_icon_fonts`, `setup_markdown`, and `setup_themes`. Apps with non-standard
    font needs (e.g. the conference timer, which skips the default font to keep
    the atlas lean) can call those lower-level functions directly instead.

    `font_size`: in pixels, as in DPG functions that handle fonts.

                 This is used for initializing the default GUI font, the icon fonts (for toolbars etc.),
                 and the font for the Markdown renderer.

    `font_basename`: Fonts are looked up as:

            raven/fonts/<basename>-Regular.ttf
            raven/fonts/<basename>-Bold.ttf
            raven/fonts/<basename>-Italic.ttf
            raven/fonts/<basename>-BoldItalic.ttf

        Look in `raven/fonts/` for valid values. If you need to install more fonts, place them there.

        By default, Raven has the following fonts installed:

            `font_basename="OpenSans"`: https://fonts.google.com/specimen/Open+Sans
            `font_basename="InterTight"`: https://fonts.google.com/specimen/Inter+Tight

        **OpenSans is the default because InterTight draws subscripts at superscript height** - its
        subscript and superscript glyphs are the same outlines in the same positions, so H2O and x1 come out
        as H²O and x¹. That is disqualifying for scientific text.

        Coverage runs the other way and is the trap here: InterTight has *more* of the subscript block than
        OpenSans, which lacks subscript "x" (U+2093) among others. So comparing which codepoints each font
        has recommends InterTight, and looking at what it draws rules it out.

        InterTight does carry symbols OpenSans has none of - arrows, triangles, check marks - which is worth
        knowing when a label wants one. `briefs/reference/font-glyph-coverage.md` has the measurements, the
        coverage table, and what to use instead. No better options have been found so far.

    Returns an `unpythonic.env` with the following attributes:
        - `icon_font_regular` (DPG font ID)
        - `icon_font_solid` (DPG font ID)
        - `global_theme` (DPG theme ID), in case you need to refer to the customized default theme explicitly.
        - `my_no_spacing_theme` (DPG theme ID), also registered under the DPG tag "my_no_spacing_theme".
        - `disablable_widget_theme` (DPG theme ID), also registered under the DPG tag "disablable_widget_theme".


    **About the Markdown renderer**

    We use the `DearPyGui_Markdown` package:
        https://github.com/IvanNazaruk/DearPyGui-Markdown

    USAGE::
        dpg_markdown.add_text(some_markdown_string)

    For font color/size, use these HTML syntaxes::
        <font color="(255, 0, 0)">Test</font>
        <font color="#ff0000">Test</font>
        <font size="50">Test</font>
        <font size=50>Test</font>

    Color and size can be used in the same font tag.

    The first use (during an app session) of a particular font size/family loads the font into the renderer.

    **Before the first frame, do not build *wrapped* Markdown.** Wrapping means measuring, measuring needs
    the face in DPG's font atlas, and a face reaches the atlas only between frames — so during GUI building
    the thread that would render that frame is the one waiting for it. `get_text_size` raises there rather
    than waiting for a frame that cannot come.

    An **unwrapped** `dpg_markdown.add_text` measures nothing, so it is safe before the first frame, and is
    how an app preloads the faces it will need: see `raven.visualizer.app`'s
    `markdown_font_loader_trigger_dummy`. Once the render loop is up, wrap freely.
    """
    _shutting_down.clear()  # a new GUI is starting; matters only where one process builds several (tests)
    font_registry = setup_default_font(font_size, font_basename)
    icons = setup_icon_fonts(font_registry, font_size)
    setup_markdown(font_registry, font_size, font_basename)
    themes = setup_themes()

    return env(font_size=font_size,  # for introspection
               font_basename=font_basename,  # for introspection
               font_registry=font_registry,  # for the app to be able to add more fonts while running (`load_extra_font`)
               icon_font_regular=icons.icon_font_regular,
               icon_font_solid=icons.icon_font_solid,
               global_theme=themes.global_theme,
               my_no_spacing_theme=themes.my_no_spacing_theme,
               disablable_widget_theme=themes.disablable_widget_theme,
               disablable_red_widget_theme=themes.disablable_red_widget_theme,
               disablable_blue_widget_theme=themes.disablable_blue_widget_theme)

def teardown() -> None:
    """Shut down the shared GUI machinery `bootup` started. The counterpart to it, and its mirror image.

    **An app does not call this: `shutdown` does, as its last step.** Call it directly only where something
    ran `bootup` without being an app — a test fixture — and so has no `shutdown` to call. Either way, after
    the render loop (if any) has exited and before `dpg.destroy_context()`, from the main thread.

    What it currently does is stop the Markdown renderer's worker threads and the file drop worker. Those
    are daemon threads, so they do not hold up interpreter exit — which is exactly what makes them easy to
    overlook. They are also free to wake up *during* teardown, and a DPG call against a destroyed context
    does not raise: it takes the process down, with no traceback and nothing in the log.

    Safe in an app that never rendered any Markdown or installed file drop; there is then nothing to stop.

    Every GUI app needs this to run, whether or not it mentions the renderer by name — a help card's prose
    goes through it, so an app that only ever shows an F1 card has the threads running too. That is why
    `shutdown` always includes it.
    """
    dpg_markdown.shutdown()
    # The file drop worker runs app handlers, which call DPG. Imported here because `filedrop` imports this
    # module; `stop` is a no-op where no app installed it.
    from . import filedrop
    filedrop.stop()

# Python-side, so that reading it is safe from any thread at any time — which a DPG call is not: once
# `destroy_context` has run, every call into the library is into freed memory, `is_dearpygui_running`
# included, and it segfaults rather than raising.
_shutting_down = threading.Event()

def is_shutting_down() -> bool:
    """Whether the app has begun shutting its GUI down — set by `shutdown`, cleared by `bootup`.

    Safe from any thread, at any time, including after `dpg.destroy_context()`. A background thread that
    calls DPG should check this before each call, and stop once it is set. Do not use
    `dpg.is_dearpygui_running` for that: it is itself a DPG call, and segfaults once the context is gone.
    """
    return _shutting_down.is_set()

def shutdown(cancel_tasks: Callable[[], None] | None = None,
             release: Callable[[], None] | None = None) -> None:
    """Shut the app's GUI down, in order: the one call an app makes at exit. Then call `dpg.destroy_context()`.

    Call from the render loop's `finally`, on the main thread, once the loop has exited. It includes
    `teardown`, so an app does not call that separately.

    `cancel_tasks`: The app's first phase: signal its background work to stop, **without waiting**. Omit
                    if the app has no background work.
    `release`: The app's second phase: wait for that work to finish, and release whatever touches DPG —
               file dialogs, the animator, the app's own threads.

    The order is: set `is_shutting_down`, so that threads which check it stop calling DPG; `cancel_tasks`;
    `release`; then `teardown`, which stops the shared machinery `bootup` started.
    """
    _shutting_down.set()
    # A phase that raises must not skip the ones after it: whatever they would have stopped would then still
    # be calling DPG when the app destroys the context, which is a segfault rather than an exception.
    for name, phase in (("cancel_tasks", cancel_tasks), ("release", release), ("teardown", teardown)):
        if phase is None:
            continue
        try:
            phase()
        except Exception as exc:
            logger.exception(f"shutdown: {name} raised, continuing with the rest of the shutdown: {type(exc)}: {exc}")

def load_extra_font(themes_and_fonts: env,
                    font_size: int,
                    font_basename: str,
                    variant: str | None) -> str | int:
    """Load another (non-default) font.

    `themes_and_fonts`: Obtain by calling `raven.common.gui.utils.bootup` at app start time.
                        The font will be cached here.
    `font_size`: in pixels, as in DPG functions that handle fonts.
    `font_basename`: passed to `get_font_path`, which see.
    `variant`: passed to `get_font_path`, which see.

    Returns the tuple `(key, id)`, where:

      - `key` is the name of the font.
              You can get the corresponding DPG font ID as `themes_and_fonts[key]`.

              Key depends on all of `font_basename`, `variant` (if applicable),
              and `font_size`.

      - `id` is DPG ID of the loaded font. For convenience,
             so you don't have to fish it out of `themes_and_fonts`.

    If the font is already loaded (same variant, at the same size),
    the cached font is returned.
    """
    if variant is None:
        variant_str = ""
    else:
        variant_str = f"_{variant}"  # e.g. "OpenSans-Regular"
    key = f"{font_basename}{variant_str}_{font_size}"

    if key not in themes_and_fonts:
        logger.info(f"load_extra_font: Loading and caching font {key}.")
        new_font = dpg.add_font(get_font_path(font_basename, variant=variant),
                                font_size,
                                parent=themes_and_fonts.font_registry)
        themes_and_fonts[key] = new_font

    return key, themes_and_fonts[key]

def get_font_path(font_basename: str = "OpenSans",
                  variant: str | None = "Regular") -> pathlib.Path:
    """Get the path of a TTF font installed with Raven.

    `font_basename`: The part of the TTF filename before the font variant and the file extension.
                     For example, the basename of "OpenSans-Regular.ttf" is "OpenSans".

    `variant`: Usually one of "Regular", "Bold", "Italic", or "BoldItalic".

               FontAwesome icon fonts are an exception; for them, put the full filename into
               `font_basename` (including the ".ttf" file extension) and use `variant=None`.
               Then, this will just prepend the Raven fonts path to the filename.

    Returns the path to the font file as a `pathlib.Path`.
    """
    if variant is None:
        variant_str = ""
        ext = ""  # icon font names include the file extension
    else:
        variant_str = f"-{variant}"  # e.g. "OpenSans-Regular"
        ext = ".ttf"
    filename = f"{font_basename}{variant_str}{ext}"
    logger.info(f"get_font_path: basename '{font_basename}', variant '{variant}' -> '{filename}'")
    return pathlib.Path(os.path.join(os.path.dirname(__file__), "..", "..", "fonts", filename)).expanduser().resolve()

def setup_default_font(font_size: int,
                       font_basename: str = "OpenSans") -> int:
    """Set up the default GUI font with extended Unicode ranges.

    Creates a DPG font registry, loads the default text font, and binds it
    as the DPG default.

    Must be called after `dpg.create_context()`.

    Returns the DPG font registry ID. Pass it to `setup_icon_fonts`,
    `setup_markdown`, or both, depending on what the app needs.
    """
    # https://dearpygui.readthedocs.io/en/latest/documentation/fonts.html
    with dpg.font_registry() as font_registry:
        default_font = dpg.add_font(get_font_path(font_basename, variant="Regular"),
                                    font_size)
        dpg.bind_font(default_font)
    return font_registry

def setup_icon_fonts(font_registry: int,
                     font_size: int) -> env:
    """Load FontAwesome icon fonts (regular and solid) into an existing font registry.

    `font_registry`: DPG font registry ID (from `setup_default_font` or your own).
    `font_size`: icon size in pixels (usually matches the GUI font size).

    Returns an `unpythonic.env` with:
        - `icon_font_regular` (DPG font ID)
        - `icon_font_solid` (DPG font ID)
    """
    icon_font_regular = dpg.add_font(get_font_path(fa.FONT_ICON_FILE_NAME_FAR, variant=None),
                                     font_size, parent=font_registry)
    icon_font_solid = dpg.add_font(get_font_path(fa.FONT_ICON_FILE_NAME_FAS, variant=None),
                                   font_size, parent=font_registry)
    return env(icon_font_regular=icon_font_regular,
               icon_font_solid=icon_font_solid)

def setup_markdown(font_registry: int,
                   font_size: int,
                   font_basename: str = "OpenSans") -> None:
    """Configure the `DearPyGui_Markdown` renderer.

    Call after creating a DPG font registry. Fonts are loaded lazily — the first
    use of `dpg_markdown.add_text` at a given size triggers the actual font load.

    `font_registry`: DPG font registry ID to register markdown fonts in.
    `font_size`: base font size in pixels.
    `font_basename`: font family name (looked up via `get_font_path`).

    NOTE: It may still be a good idea to create a dummy GUI element that forces
    `DearPyGui_Markdown` to load its fonts at app startup time. Place it somewhere
    offscreen, and render it once.

    During app startup, do **NOT** add more than one Markdown GUI element.
    Once startup is complete, Markdown GUI elements can be added freely.

    See `raven.visualizer.app` for an example.
    """
    # https://github.com/IvanNazaruk/DearPyGui-Markdown
    dpg_markdown.restart()  # in case an earlier context in this process was torn down
    dpg_markdown.set_font_registry(font_registry)
    dpg_markdown.set_add_font_function(fontsetup.markdown_add_font_callback)
    dpg_markdown.set_font(font_size=font_size,
                          default=get_font_path(font_basename, variant="Regular"),
                          bold=get_font_path(font_basename, variant="Bold"),
                          italic=get_font_path(font_basename, variant="Italic"),
                          italic_bold=get_font_path(font_basename, variant="BoldItalic"))

def setup_themes() -> env:
    """Set up DPG themes: rounded global theme, tight-layout theme, and disabled control themes.

    Binds the global theme (rounded widgets) as the DPG default. Also registers named
    themes: ``"my_no_spacing_theme"``, ``"disablable_widget_theme"``,
    ``"disablable_red_widget_theme"``, ``"disablable_blue_widget_theme"``.

    Returns an `unpythonic.env` with:
        - `global_theme`
        - `my_no_spacing_theme`
        - `disablable_widget_theme`
        - `disablable_red_widget_theme`
        - `disablable_blue_widget_theme`
    """
    with dpg.theme() as global_theme:
        with dpg.theme_component(dpg.mvAll):
            # dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive, (53, 168, 84))  # same color as Linux Mint default selection color in the green theme
            # Declaring the text colour changes nothing on screen — it is the measured value of what DPG
            # already renders. What it buys is a *readable* one: DPG has no getter for a colour in effect,
            # so without this the value exists only inside the toolkit, and code that needs to fade back to
            # normal text has nothing to aim at.
            dpg.add_theme_color(dpg.mvThemeCol_Text, DEFAULT_TEXT_COLOR, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button, DEFAULT_BUTTON_BG_COLOR, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 6, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 8, category=dpg.mvThemeCat_Core)
            # A combo's dropdown list is a *popup*, not a frame and not a window, so it took none of the
            # three above and fell back to ImGui's default of no rounding at all — square corners hanging
            # off a rounded control. Matched to the frame rather than the window, since the list reads as
            # an extension of the box it drops out of.
            dpg.add_theme_style(dpg.mvStyleVar_PopupRounding, 6, category=dpg.mvThemeCat_Core)
            # A slider's grab, matched to the frame it slides in. ImGui's default is square.
            dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, 6, category=dpg.mvThemeCat_Core)
            # These two are ImGui's own defaults (as of the ImGui 1.92.5 in DPG 2.3.1), written out so that
            # all seven rounding vars are stated here rather than three of them inherited.
            dpg.add_theme_style(dpg.mvStyleVar_ScrollbarRounding, 9, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_TabRounding, 5, category=dpg.mvThemeCat_Core)
    dpg.bind_theme(global_theme)  # set this theme as the default

    # Tight text layout
    with dpg.theme(tag="my_no_spacing_theme") as my_no_spacing_theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, category=dpg.mvThemeCat_Core)

    # FIX disabled controls not showing as disabled.
    # DPG does not provide a default disabled-item theme, so we provide our own.
    # Everything else is automatically inherited from DPG's global theme.
    #     https://github.com/hoffstadt/DearPyGui/issues/2068
    # TODO: Figure out how to get colors from a theme. Might not always be `(45, 45, 48)`.
    #   - Maybe see how DPG's built-in theme editor does it - unless it's implemented at the C++ level.
    #   - See also the theme color editor in https://github.com/hoffstadt/DearPyGui/wiki/Tools-and-Widgets
    disabled_color = DISABLED_TEXT_COLOR
    disabled_button_color = (45, 45, 48)
    disabled_button_hover_color = (45, 45, 48)
    disabled_button_active_color = (45, 45, 48)
    with dpg.theme(tag="disablable_widget_theme") as disablable_widget_theme:
        # We customize just this. Everything else is inherited from the global theme.
        with dpg.theme_component(dpg.mvButton, enabled_state=False):
            dpg.add_theme_color(dpg.mvThemeCol_Text, disabled_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button, disabled_button_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, disabled_button_hover_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, disabled_button_active_color, category=dpg.mvThemeCat_Core)
        # Checkboxes: the label and the check mark both dim, the box itself keeps the global frame colour.
        with dpg.theme_component(dpg.mvCheckbox, enabled_state=False):
            dpg.add_theme_color(dpg.mvThemeCol_Text, disabled_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark, disabled_color, category=dpg.mvThemeCat_Core)
        # Same for combos (used by cherrypick toolbar).
        with dpg.theme_component(dpg.mvCombo, enabled_state=False):
            dpg.add_theme_color(dpg.mvThemeCol_Text, disabled_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, disabled_button_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, disabled_button_hover_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, disabled_button_active_color, category=dpg.mvThemeCat_Core)

    with dpg.theme(tag="disablable_red_widget_theme") as disablable_red_widget_theme:  # useful for dangerous delete buttons and such
        with dpg.theme_component(dpg.mvButton, enabled_state=False):
            dpg.add_theme_color(dpg.mvThemeCol_Text, disabled_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button, disabled_button_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, disabled_button_hover_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, disabled_button_active_color, category=dpg.mvThemeCat_Core)
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 96, 96))

    with dpg.theme(tag="disablable_blue_widget_theme") as disablable_blue_widget_theme:  # Librarian think block
        with dpg.theme_component(dpg.mvButton, enabled_state=False):
            dpg.add_theme_color(dpg.mvThemeCol_Text, disabled_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button, disabled_button_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, disabled_button_hover_color, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, disabled_button_active_color, category=dpg.mvThemeCat_Core)
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_Text, color.hex_to_rgb("#9ea2eeff"))

    # A button that stays down: the chosen one of a set of mode buttons, or a toggle that is on. DPG has no
    # such state of its own.
    with dpg.theme(tag="toggled_button_theme") as toggled_button_theme:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, TOGGLED_BUTTON_COLOR, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, TOGGLED_BUTTON_HOVER_COLOR, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, TOGGLED_BUTTON_HOVER_COLOR, category=dpg.mvThemeCat_Core)

    return env(global_theme=global_theme,
               my_no_spacing_theme=my_no_spacing_theme,
               disablable_widget_theme=disablable_widget_theme,
               disablable_red_widget_theme=disablable_red_widget_theme,
               disablable_blue_widget_theme=disablable_blue_widget_theme,
               toggled_button_theme=toggled_button_theme)


def set_toggled(button: str | int, toggled: bool) -> None:
    """Show `button` (DPG tag or ID) as held down, or release it, with `toggled_button_theme` from `setup_themes`.

    For a set of mode buttons, call this on each of them with whether it is the chosen one. A released button
    gets no theme of its own, so it looks like any other button.
    """
    dpg.bind_item_theme(button, "toggled_button_theme" if toggled else None)  # tag

# ---------------------------------------------------------------------------
# DPG item management
# ---------------------------------------------------------------------------

def _exception_chain_mentions(exc, text: str, case_sensitive: bool = True) -> bool:
    """Whether `text` appears in `exc` or anywhere along its `__cause__` chain."""
    # The string check is ugly but necessary given DPG's refusal to use a proper exception subclass.
    # The chain walk is not optional: what surfaces at the call site is a `SystemError` saying only that
    # some built-in "returned a result with an exception set", and DPG's own message is its cause.
    # TODO: tighten to a specific exception type if DPG ever provides one
    if case_sensitive:
        return any(text in str(cause) for cause in _causes(exc))
    return any(text.lower() in str(cause).lower() for cause in _causes(exc))

def _is_dpg_item_not_found(exc):
    """Check exception chain for DPG 'item not found' error (code 1005)."""
    # Case-insensitive, because DPG spells it both ways: "Item not found" when the item being operated on
    # is gone, "Theme item not found" when the one gone is a theme being bound to it.
    return _exception_chain_mentions(exc, "item not found", case_sensitive=False)

def _is_dpg_parent_gone(exc):
    """Check exception chain for DPG's 'parent could not be deduced' error (code 1011)."""
    return _exception_chain_mentions(exc, "Parent could not be deduced")

def _describe_suppressed_dpg_error(what: str, excvalue, traceback) -> str:
    """Say what was swallowed, which line of ours asked for it, and — where knowable — on what.

    Returned rather than only logged, so that a caller inspecting `nonexistent_ok.errored` can put it in
    a message of its own. Debug logging is usually off, so a caller that reports the failure at a level
    people actually see must carry the identifying half with it or lose it.
    """
    # Because a suppressed exception that leaves no trace is a debugging session nobody can start.
    #
    # The identity is the awkward half, and it is worth knowing why the line reads as it does. For a
    # `[1005]` DPG names the item itself, so its own message is the answer. For a `[1011]` it names the item
    # being *created* and never the parent that could not be found — so the only place that knowledge still
    # exists is the frame that made the call, and this reads `parent` out of its locals. Best-effort by
    # construction: it finds the value at a call site that named it `parent`, which is every `dpg.add_*`
    # spelling in this codebase, and quietly says nothing anywhere else.
    frames = []  # (frame, lineno), innermost last
    while traceback is not None:
        frames.append((traceback.tb_frame, traceback.tb_lineno))
        traceback = traceback.tb_next
    ours = [entry for entry in frames if "dearpygui" not in entry[0].f_code.co_filename]  # skip the toolkit's wrapper
    site = (ours or frames)[-1] if frames else None

    if site is None:
        where = "unknown site"
        on_what = ""
    else:
        frame, lineno = site
        where = f"{frame.f_code.co_filename}:{lineno} in {frame.f_code.co_name}"
        maybe_parent = frame.f_locals.get("parent")
        on_what = f", parent={describe_item(maybe_parent)}" if maybe_parent is not None else ""

    detail = " | ".join(str(exc).strip().replace("\n", " ") for exc in _causes(excvalue) if "Error:" in str(exc))
    return f"suppressed DPG '{what}' at {where}{on_what} -- {detail or excvalue}"

def _causes(exc):
    """Yield `exc` and every exception along its `__cause__` chain."""
    while exc is not None:
        yield exc
        exc = exc.__cause__

class nonexistent_ok:
    """Silently ignore DPG 'item not found' errors, exiting the context at the first one.

    `parent_gone_ok`: also ignore "parent could not be deduced", which is what an `add_*` says when the
                      parent it was given no longer exists. Off by default — see below.

    DPG raises either `SystemError` (older versions) or `Exception` (newer)
    when operating on a nonexistent item. This wrapper catches both, using
    EAFP to avoid TOCTTOU that would occur if we checked for item existence
    beforehand.

    Usage::

        with nonexistent_ok() as nok:
            dpg.show_item(x)
        print(nok.errored)  # whether the context exited due to an exception
        print(nok.detail)   # ...and what it was: which item, and the line of ours that asked

    `detail` is `None` while nothing has been suppressed. It exists because the same description is
    logged at DEBUG, which is normally off — so a caller reporting the failure at a level people see has
    to carry the identifying half itself or lose it.
    """
    # Why `parent_gone_ok` is opt-in rather than simply part of the default answer:
    #
    # A dead item is reported two different ways depending on what you did with it. Ask DPG to *operate* on
    # one — `set_value`, `delete_item`, `show_item` — and it says `[1005] Item not found`. Hand one to an
    # `add_*` as the parent, and it says `[1011] Parent could not be deduced` instead, naming neither the
    # item nor the fact that it once existed. Measured 2026-08-27; both are in `dpg-notes.md`.
    #
    # The trouble is that [1011] is also what you get for `add_*(parent=0)` with an empty container stack —
    # which is a plain mistake in the calling code, and the three cases are indistinguishable from the
    # outside. So a guard that swallowed it everywhere would silence "you forgot the parent" for good, and
    # the symptom of *that* is a widget which never appears, with nothing logged.
    #
    # Hence the split: a caller that renders into a parent handed to it from elsewhere — which is the case
    # where the parent can genuinely die mid-render — asks for it explicitly, and everyone else keeps a
    # guard that still complains about their own mistakes.
    def __init__(self, parent_gone_ok: bool = False):
        self.parent_gone_ok = parent_gone_ok
        self.errored = False
        self.detail: str | None = None
    def __enter__(self):
        return self
    def __exit__(self, exctype, excvalue, traceback):
        if exctype is not None:
            self.errored = True
            if _is_dpg_item_not_found(excvalue):
                self._record("item not found", excvalue, traceback)
                return True  # suppress
            if self.parent_gone_ok and _is_dpg_parent_gone(excvalue):  # noqa: SIM103 -- True/False are the context-manager protocol's suppress/reraise signals, not a generic boolean return
                self._record("parent gone", excvalue, traceback)
                return True  # suppress
            return False  # reraise
    def _record(self, what: str, excvalue, traceback) -> None:
        """Keep the description for the caller, and log it.

        DEBUG rather than WARNING: on the render path this is the expected outcome of a view rebuild
        landing mid-draw, and at WARNING it would be a wall of noise on every branch switch. A caller for
        whom it is *not* routine reads `detail` and says so at its own level.
        """
        self.detail = _describe_suppressed_dpg_error(what, excvalue, traceback)
        logger.debug(f"nonexistent_ok: {self.detail}")

def maybe_delete_item(item: str | int) -> None:
    """Delete `item` (DPG ID or tag), if it exists. If not, the error is ignored."""
    logger.debug(f"maybe_delete_item: Deleting old GUI item '{item}', if it exists.")
    with nonexistent_ok():
        dpg.delete_item(item)

def has_child_items(widget: str | int) -> bool:
    """Return whether `widget` (DPG tag or ID) has child items in any of its slots."""
    return any(len(dpg.get_item_children(widget, slot=slot)) for slot in range(4))

def find_hidden_ancestor(item: str | int) -> str | int | None:
    """Return the first item at or above `item` (DPG tag or ID), up to its window, that is hidden; `None` if none is.

    What keeps `item` from being laid out, if anything: a hidden item is not laid out, so its size and position
    cannot be read. Being off screen does not count — an item scrolled out of view is still laid out.

    Raises DPG's error if `item` does not exist.
    """
    while item:
        if not dpg.is_item_shown(item):
            return item
        item = dpg.get_item_parent(item)
    return None

def is_shown_all_the_way_up(item: str | int) -> bool:
    """Return whether `item` (DPG tag or ID) and every container above it, up to its window, is shown.

    Which is whether DPG lays it out; see `find_hidden_ancestor`. Raises DPG's error if `item` does not exist.
    """
    return find_hidden_ancestor(item) is None

def item_identifiers(widget: str | int) -> set:
    """Return every name DPG may answer with for `widget` — its tag and its numeric ID, whichever exist.

    For testing whether a widget DPG handed back *is* one you are holding, when you cannot control which
    form arrives::

        if dpg.get_focused_item() in item_identifiers(my_combo):
            ...
    """
    # **A getter that returns a widget answers with its alias when it has one, and with its ID when it does
    # not** — measured 2026-08-21 on `get_focused_item`, which came back as the string `'filter_combo'` for
    # a tagged combo and as a bare `71` for the untagged window above it. Same convention as `add_*`
    # returning the tag it was given, except that here the caller never chose the form.
    #
    # So an identity test against one name is right for some widgets and quietly wrong for the rest, and
    # the failure mode is the bad kind: never matching is indistinguishable from the widget never being the
    # one asked about, so the feature does nothing and reports nothing. Comparing against the set is what
    # makes the question answerable without knowing which form DPG felt like using.
    identifiers = {widget}
    if isinstance(widget, str):
        identifiers.add(dpg.get_alias_id(widget))
    else:
        alias = dpg.get_item_alias(widget)
        if alias:  # `""` when the item has none
            identifiers.add(alias)
    return identifiers

def describe_item(widget: str | int | None) -> str:
    """A widget's identity in both spellings, for a log line: `'my_tag' (id 42)`.

    The reading half of `item_identifiers`: that one answers "is this the same widget", this one answers
    "which widget is this" for a human. Reports whichever spellings DPG can supply, and says when the item
    no longer exists.

    Safe on a dead or bogus widget — every question is asked defensively, since the usual reason to be
    describing one is that something has just gone wrong with it.
    """
    # The liveness marker is not decoration, and neither is asking for it separately. DPG frees items
    # lazily, so a deleted widget goes on answering `get_item_alias` with its tag — measured 2026-08-27 —
    # and a description that merely named it would read exactly like a description of a live one. Which is
    # backwards from what a reader needs, since the usual reason to be describing a widget at all is that
    # it has just gone away. `does_item_exist` is the only authority on that.
    if widget is None:
        return "None"

    def ask(question):
        """`question()`'s answer, or `None` if DPG declined to give one."""
        try:
            return question()
        except Exception:  # noqa: BLE001 -- describing a widget must never be the thing that raises
            return None

    if isinstance(widget, str):
        item_id = ask(lambda: dpg.get_alias_id(widget))
        described = f"'{widget}'" + (f" (id {item_id})" if item_id else "")
    else:
        alias = ask(lambda: dpg.get_item_alias(widget))
        described = (f"'{alias}' (id {widget})" if alias else f"id {widget}")

    if ask(lambda: dpg.does_item_exist(widget)) is False:
        described += " [deleted]"
    return described

# ---------------------------------------------------------------------------
# Widget geometry
# ---------------------------------------------------------------------------

# Metrics of DPG's default theme that Raven's layout math has to know.
#
# DPG exposes no getter for theme values, so code that must line up with the theme — converting a widget's
# viewport position into a scroll offset, sizing a panel to its content area — cannot ask, and has to carry
# the number. These are the default-theme values, and they live here rather than in a per-app config because
# they are facts about DPG, not choices any app made.
#
# **Named after the style variable each mirrors, not after what it is used for.** Several are equal by
# coincidence in the default theme (`WindowPadding.x` and `ItemSpacing.x` are both 8), so a constant called
# "margin" would assert that two distinct quantities are one, and could not be corrected if a future theme
# separated them. Same convention as `raven.xdot_viewer.config` and `raven.conference_timer.config`, which
# named theirs first.
DPG_WINDOW_PADDING = 8  # mvStyleVar_WindowPadding; both components are 8 in the default theme
DPG_ITEM_SPACING_X = 8  # mvStyleVar_ItemSpacing[0]; the gap a horizontal group leaves between two items
DPG_FRAME_PADDING_Y = 3  # mvStyleVar_FramePadding[1] (the x component is 4, and is not needed so far)
DPG_SCROLLBAR_SIZE = 14  # mvStyleVar_ScrollbarSize; the width a vertical scrollbar takes off a scrollable region
DPG_BORDER_COLOR = (78, 78, 78, 255)  # mvThemeCol_Border; read off DPG 2.3.1's style editor, 2026-09-28


def get_widget_pos(widget: str | int) -> tuple[int, int]:
    """Return `widget`'s (DPG tag or ID) position `(x0, y0)`, in viewport coordinates.

    This papers over the fact that most items support `dpg.get_item_rect_min`, but windows and child
    windows do not — measured 2026-08-14, with a mapped viewport and rendered frames, so this is a
    property of those item types rather than of a missing frame.

    For those, `dpg.get_item_pos` answers a *different question*: it is the position relative to the
    parent container. One level below a window at the origin the two agree, which is why using it directly
    went unnoticed — and why the failure appears only in deeply nested layouts, where it is total. In a
    modal dialog three levels down it reported `(0, 0)` for a widget at `(46, 149)`, which turned the file
    dialog's thumbnail grid into a listing whose tiles could not be clicked.

    So the position is accumulated up the parent chain, **skipping groups**. That exception is the whole
    subtlety: a group is a layout container with no coordinate space of its own, so an item inside one
    reports its position relative to the enclosing *window* — while the group also reports a position of its
    own, and adding both counts the group twice. Measured 2026-08-14; with a group in the chain the sum
    overshot by 16 x 35 px, which put a file dialog's grid origin below the tiles the user was clicking, so
    the top band of the grid rejected every click as "outside the widget".

    Verified against `rect_min` — a true viewport position — at two different depths of the same tree.

    **A scrolled ancestor is corrected for, not merely warned about.** `get_item_pos` is a layout position
    and knows nothing of how far its container has been scrolled, so on its own it reports where the widget
    would be at scroll zero. Subtracting each ancestor's own scroll recovers the true position — measured
    against `rect_min` at three scroll offsets, exact at each. The widget's *own* scroll is deliberately not
    subtracted: that moves its contents, not the widget.

    **The `rect_min` answer above needs no such correction, and that is not an oversight.** `rect_min` is a
    *rendered* position, so it has already moved with every scroll between the widget and the viewport;
    `get_item_pos` is a layout position and has not. That difference is what the whole accumulation exists
    to make up for, and it is asserted in the tests rather than assumed.
    """
    try:
        x0, y0 = dpg.get_item_rect_min(widget)
        return x0, y0
    except KeyError:  # windows and child windows have no `rect_min`
        pass
    x0 = y0 = 0
    item = widget
    is_the_widget_itself = True
    while item:
        try:
            if not dpg.get_item_type(item).endswith("mvGroup"):  # a group carries no coordinate space
                px, py = dpg.get_item_pos(item)
                x0 += px
                y0 += py
            if not is_the_widget_itself:
                try:
                    x0 -= dpg.get_x_scroll(item)
                    y0 -= dpg.get_y_scroll(item)
                except Exception:  # noqa: BLE001 -- DPG raises a bare Exception for a non-scrollable type
                    pass  # groups, and anything else that cannot scroll
            is_the_widget_itself = False
            item = dpg.get_item_parent(item)
        except (KeyError, SystemError):  # ran past the top of the tree
            break
    return x0, y0

def get_widget_size(widget: str | int) -> tuple[int, int]:
    """Return `widget`'s (DPG tag or ID) size `(width, height)`, in pixels where DPG knows them.

    This papers over the fact that most items support `dpg.get_item_rect_size`,
    but some — a `mvTable`, for one — have no `rect_size` in their item state at
    all, and answer only from the item configuration.

    **A negative component means "unknown", not a size.** The configuration holds
    what the item was *asked* for, and `-1` there is the layout directive "fill
    the available space" rather than a measurement; for an item with no
    `rect_size` there is nothing to resolve it against, so it comes back as it
    went in. Check for it before doing arithmetic — `-1` is truthy, so a bare
    falsiness guard passes it straight through, and the result is an off-screen
    scroll or a zero-size layout rather than an error.

    Where an autosizing item must be measured, measure the container that holds
    it: a child window does report a resolved `rect_size` even when it, too, was
    configured `-1`.
    """
    try:
        w, h = dpg.get_item_rect_size(widget)
    except KeyError:  # e.g. child window
        config = dpg.get_item_configuration(widget)
        w = config["width"]
        h = config["height"]
    return w, h

def get_widget_relative_pos(widget: str | int,
                            reference: str | int) -> tuple[int, int]:
    """Return `widget`'s (DPG tag or ID) position, measured relative to the `reference` widget (DPG tag or ID).

    This is handy when you need child window coordinates (use the child window as `reference`).
    """
    x0, y0 = get_widget_pos(widget)  # in viewport coordinates  # tag
    x0_c, y0_c = get_widget_pos(reference)  # in viewport coordinates
    x0_local = x0 - x0_c
    y0_local = y0 - y0_c
    return x0_local, y0_local

# ---------------------------------------------------------------------------
# Mouse
# ---------------------------------------------------------------------------

def get_mouse_relative_pos(widget: str | int) -> tuple[int, int]:
    """Return the mouse cursor's position, measured relative to the origin of `widget` (DPG tag or ID)."""
    x0, y0 = get_widget_pos(widget)
    m = dpg.get_mouse_pos(local=False)  # in viewport coordinates
    return (m[0] - x0, m[1] - y0)

def is_mouse_on_widget(widget: str | int) -> bool:
    """Return whether the mouse cursor is on `widget` (DPG ID or tag), with nothing else on top of it.

    Every caller asks this in order to decide whether a mouse event was *theirs*: a wheel over the chat
    log, a click in the graph, a drag on an image. So the answer has to account for what is drawn over the
    widget, and ImGui's own hover test is what does.

    **Changed in v0.2.9.** Up to v0.2.8 this was `is_mouse_inside_widget`, and it was rectangle
    arithmetic — which knows nothing about what covers the rectangle. Every global mouse handler built on
    it therefore claimed events aimed at windows above it, with only an "is a modal up?" guard in the way;
    modality has nothing to do with occlusion, so every non-modal window went straight through. The bug
    that surfaced it: the audio input panel's close button did nothing, because the chat graph beneath
    claimed the click and moved the keyboard, taking the focus from the panel mid-press. See
    `chatgraph_panel._on_click_anywhere`.

    Renamed with the change, rather than left saying "inside": a point can be inside a widget's rect while
    the pointer is on a window in front of it, so the old name now describes a different question from the
    one this answers. Nothing asks the geometric one any more; a caller that genuinely wants a rect test
    should say so in its own name rather than borrowing this one.
    """
    return dpg.is_item_hovered(widget)

# ---------------------------------------------------------------------------
# Pacing the render loop
# ---------------------------------------------------------------------------

def sleep_until_next_frame(t0: float, framerate: float) -> float:
    """Sleep off whatever is left of one frame's budget at `framerate`. Return the seconds slept.

    `t0`: when the frame started, as a `time.perf_counter()` reading.
    `framerate`: the rate to pace at, in frames per second. For the constellation's idle rate, pass
                 `raven.config.GUI_IDLE_FRAMERATE`.

    A frame that has already spent its budget gets no sleep at all, and the return value is then zero. So
    this caps the frame *rate* and not the effort: the app runs flat out whenever a frame costs more than
    the budget, which is what "twelve frames a second unless you cannot" means.

    Call it at the foot of the render loop, having taken `t0` at the head::

        while dpg.is_dearpygui_running():
            t0 = time.perf_counter()
            update_animations()
            dpg.render_dearpygui_frame()
            if not _is_busy():
                guiutils.sleep_until_next_frame(t0, global_config.GUI_IDLE_FRAMERATE)
    """
    budget = 1.0 / framerate
    remaining = max(0.0, budget - (time.perf_counter() - t0))
    time.sleep(remaining)
    return remaining

def log_render_loop_stopped(app_logger: logging.Logger) -> None:
    """Log that the render loop ended because DPG stopped running, on `app_logger` (the app's own).

    Call it right after the render loop, inside the `try` whose `except` logs an exception escaping the loop,
    so that every way out leaves a line: an exception is logged there, a quit signal by
    `raven.common.quitsignal`, and this covers the rest — a window close, or the app's own `stop_dearpygui`.
    """
    # DPG reports no reason for stopping, and its exit callback cannot supply one: it runs during
    # `destroy_context`, the same way for every cause (`investigations/dpg-exit-callback/`).
    app_logger.info("App render loop: DPG stopped running — the window was closed, or the app asked to stop "
                    "(a quit signal, or an error that stopped it, is logged above if so).")

# ---------------------------------------------------------------------------
# Waiting for frames, without deadlocking
# ---------------------------------------------------------------------------

def is_render_thread() -> bool:
    """Whether the calling thread is the one that runs the DPG render loop.

    Waiting for a frame from that thread can never succeed, because the thread that would have to
    produce the frame is the one blocking. Every Raven app drives the loop explicitly from the main
    thread (`while dpg.is_dearpygui_running(): ... dpg.render_dearpygui_frame()`), so "the render
    thread" and "the main thread" are the same thread, and asking about the latter answers for both.

    Everything DPG dispatches for us answers `False` and may wait freely: event callbacks, frame
    callbacks, and `bgtask` workers all run on other threads.

    The main thread also runs app *startup*, before the loop begins — where a wait would block
    forever waiting for a loop that this thread has not started yet. So one predicate covers both
    hazards, which are otherwise documented separately.
    """
    return threading.current_thread() is threading.main_thread()

def split_frame(*, operation: str, required: bool = True) -> bool:
    """Wait for the render loop to complete one frame — `dpg.split_frame`, but reporting the cases it cannot.

    Two situations make a wait impossible. This detects and names both; neither becomes possible.

      - **Called from the render loop thread.** The thread that must produce the frame is the one that
        would block, so a bare `dpg.split_frame` hangs — with no traceback, no log line and nothing to
        bisect, indistinguishable from a slow model or a wedged GPU.
      - **No render loop is running**, before one starts or after one exits. DPG raises there, and on a
        background thread the exception escapes and kills the thread.

    `operation`: What the caller is waiting for. Named in the message, so make it specific enough to
                 find the call site from a log line.
    `required`: Whether the caller's job is *impossible* without the wait.
                `True` (default): raise `RuntimeError` rather than hang. Fail fast, and loudly.
                `False`: log a warning and return, letting the caller carry on with whatever
                         (possibly stale) geometry it already has.

    Returns whether the wait actually happened, so a `required=False` caller can adapt.

    Prefer this to a bare `dpg.split_frame()` anywhere the calling thread is not obvious from two lines of
    context, and in anything that runs during startup or teardown. A `RuntimeError` naming the operation is
    strictly more useful than either failure above, and `required=False` degrades to a cosmetic
    imperfection instead.
    """
    if is_render_thread():
        message = (f"split_frame: {operation}: waiting for a frame from the render loop thread cannot "
                   "succeed — the thread that would render it is the one waiting. (App startup counts: "
                   "it runs on this thread too, before the loop begins.) Move this work to a background "
                   "thread or a DPG event callback. A frame callback also works, but `dpg.set_frame_callback` "
                   "holds only one callback per frame number and a later registration for the same frame "
                   "silently replaces the earlier one, so combine them into one callback or pick a free frame.")
        if required:
            raise RuntimeError(message)
        logger.warning(f"{message} Proceeding without waiting.")
        return False
    # The other way a wait cannot succeed: there is no render loop at all. DPG raises a bare `Exception`
    # for it ("split_frame is exiting: there is no active rendering loop"), which on a background thread
    # escapes and kills that thread — a shutdown or startup condition arriving as a dead worker and a
    # traceback. Reported the same way as the case above, for the same reason: a named failure beats one
    # that has to be recognized from a stack trace.
    #
    # Asked for rather than checked: `dpg.is_dearpygui_running()` would answer the same question, and
    # calling it from a background thread after `destroy_context` is itself a segfault — a guard against a
    # freed library that is a call into it. See the teardown items in `TODO_DEFERRED.md`.
    try:
        dpg.split_frame()
    except Exception as exc:
        message = (f"split_frame: {operation}: DPG declined to wait ({type(exc)}: {exc}). The usual cause "
                   "is that no render loop is running — either it has not started yet, or it has exited.")
        if required:
            raise RuntimeError(message) from exc
        logger.warning(f"{message} Proceeding without waiting.")
        return False
    return True

def wait_for_resize(widget: str | int,
                    wait_frames_max: int = 10,
                    *,
                    park_each_frame: bool = False) -> bool:
    """Wait until the on-screen size of `widget` (DPG tag or ID) changes.

    If `wait_frames_max` frames have elapsed without the size changing, return.

    Return `True` if the size changed, `False` otherwise.

    `park_each_frame`: pass `True` when the caller has parked the widget offscreen to resize it unseen.
                       `park_offscreen` is then called before each frame waited, which is what it takes:
                       a park holds for one frame, so every frame after the first would otherwise be drawn
                       back inside the viewport.

    Waiting *is* the operation here, so calling this from the render loop thread raises
    `RuntimeError` instead of hanging. See `split_frame`.
    """
    waited = 0
    old_size = get_widget_size(widget)
    while waited < wait_frames_max:
        if park_each_frame:
            park_offscreen(widget)
        split_frame(operation=f"wait_for_resize: autosize of widget {widget}")  # let the autosize happen
        waited += 1

        new_size = get_widget_size(widget)
        if new_size != old_size:
            logger.debug(f"wait_for_resize: waited {waited} frame{'s' if waited != 1 else ''} for resize of DPG widget {widget}")
            return True
    else:
        logger.debug(f"wait_for_resize: timeout ({wait_frames_max} frames) when waiting for resize of DPG widget {widget}")
    return False

def park_offscreen(widget: str | int) -> None:
    """Move `widget` (DPG ID or tag) to where nothing will be seen: the viewport's bottom-right corner.

    Its top-left corner then sits at the far corner of the visible area, so the whole of it falls outside
    however large it is. This is how a window is given geometry without being seen — the only way, since a
    hidden item is not laid out at all, so hiding it merely postpones the badly-sized frame.

    **A park lasts one frame, so renew it before every frame you spend parked.** ImGui clamps a window back
    inside the viewport on any frame whose position did not come through the API, and only the frame right
    after this call is exempt. Measured 2026-08-21: a modal is pulled *fully* into view, an ordinary window
    to 19 px shy of the corner, and `no_move` exempts neither. `wait_for_resize(..., park_each_frame=True)` and
    `helpcard.HelpWindow.settle_offscreen` are the two packaged forms; a per-frame state machine such as
    `tooltip.Tooltip` calls this on each of its settling frames instead.
    """
    dpg.set_item_pos(widget, (dpg.get_viewport_client_width(), dpg.get_viewport_client_height()))

def recenter_window(thewindow: str | int, *, reference_window: str | int, update_window_size: bool = True) -> None:
    """Reposition `thewindow` (DPG ID or tag), so that it is centered on `reference_window`.

    To center on viewport, pass your maximized main window as `reference_window`.

    `update_window_size` renders the window offscreen for one frame first, to read its final autosized
    size. That wait is skipped (with a warning) when called from the render loop thread, since an
    off-center window is a much better outcome than a hung app. See `split_frame`.
    """
    if reference_window is None:
        return
    if thewindow is None:
        return
    # Sanity check. Just try to call *some* DPG function with `thewindow` to check that the handle is valid.
    try:
        dpg.get_item_alias(thewindow)
    except Exception:
        logger.debug(f"recenter_window: {thewindow} does not exist, skipping.")
        return

    reference_window_w, reference_window_h = get_widget_size(reference_window)
    logger.debug(f"recenter_window: Reference window (tag '{dpg.get_item_alias(reference_window)}', type {dpg.get_item_type(reference_window)}) size is {reference_window_w}x{reference_window_h}.")

    # Render offscreen so we get the final size. Only needed if the size can change.
    if update_window_size:
        logger.debug("recenter_window: Updating window size.")
        # The park has to be the *viewport's* corner, not the reference window's. They coincide when the
        # reference is the maximized main window, which is the usual case and why this went unnoticed —
        # but a window centered on something smaller (a dialog offering a help card) parks in the middle
        # of the screen and is drawn there for the frame below, as a corner of itself.
        #
        # One frame is spent parked here, which is exactly what a park is good for; see `park_offscreen`.
        park_offscreen(thewindow)
        dpg.show_item(thewindow)
        logger.debug(f"recenter_window: After show command: Window is visible? {dpg.is_item_visible(thewindow)}.")
        # Not required: without the frame we center on the pre-autosize size, so the window lands
        # off-center. Visibly imperfect, and worth a warning, but not worth hanging over.
        split_frame(operation=f"recenter_window: offscreen render for the final size of window {thewindow}",
                    required=False)
        logger.debug(f"recenter_window: After wait for render: Window is visible? {dpg.is_item_visible(thewindow)}.")

    w, h = get_widget_size(thewindow)
    logger.debug(f"recenter_window: Window {thewindow} (tag '{dpg.get_item_alias(thewindow)}', type {dpg.get_item_type(thewindow)}) size is {w}x{h}.")

    # Center the window in the viewport
    dpg.set_item_pos(thewindow,
                     (max(0, (reference_window_w - w) // 2),
                      max(0, (reference_window_h - h) // 2)))

# ---------------------------------------------------------------------------
# Tooltips, toolbars
# ---------------------------------------------------------------------------

def snap_slider(sender: str | int,
                value: float,
                *,
                decimals: int = 1) -> float:
    """Round a float slider's value to `decimals`, snap its handle onto that, and return it.

    Call from the slider's own callback, passing the `sender` and `app_data` DPG handed you.

    `decimals`: how many decimals to keep. Match the slider's `format` — `"%.1f"` wants `1`.

    ImGui's float slider has no step, so `format` decides only how the number is *drawn*: a drag
    hands over 1.5327194213867188 and shows "1.5". Without this, that is the figure that reaches
    whatever stores the setting, and the next reader of a config or state file finds seventeen
    digits under a control that offered one.

    Snapping the handle matters as much as rounding the value: otherwise the widget goes on holding
    the unrounded number, and the next drag starts from a value nothing ever stored — a drift the
    display hides, since it rounds either way.
    """
    value = round(float(value), decimals)
    dpg.set_value(sender, value)
    return value

def toggle_checkbox(widget: str | int, callback: Callable | None = None) -> bool:
    """Flip a checkbox (DPG tag or ID) exactly as a click would, callback and all, and return its new value.

    For giving a checkbox a hotkey, or reaching one from anywhere else that is not the mouse.

    `callback`: what to run afterwards, or `None` to run the checkbox's own `callback=`, which is what
                makes this a click rather than an assignment. To flip one *without* running anything, there
                is already a spelling for that: `dpg.set_value`.

    The callback receives what DPG would give it: its parameters filled positionally from
    `(sender, app_data, user_data)`, as many as its signature declares.
    """
    # Firing the callback is the whole point, because DPG is not consistent here and Raven is: a click runs
    # a checkbox's callback and `set_value` does not, so code that reaches a checkbox from the keyboard has
    # to remember which of the two it is imitating. It always wants the click.
    #
    # The value before the callback, which is also DPG's order — a checkbox's callback runs after the click
    # has flipped it. Reversed, a callback that reads the widget back rather than tracking the state itself
    # sees the old value, and the row ends up showing the opposite of what just happened.
    value = not dpg.get_value(widget)
    dpg.set_value(widget, value)
    _run_callback_as_a_click_would(widget, value, callback)
    return value


def _run_callback_as_a_click_would(widget: str | int, value: Any, callback: Callable | None) -> None:
    """Run `callback`, or `widget`'s own `callback=` when it is `None`, as DPG does after a click sets `value`.

    The callback receives its parameters filled positionally from `(sender, app_data, user_data)`, as many as its
    signature declares. For `toggle_checkbox` and `browse_combo`.
    """
    configuration = dpg.get_item_configuration(widget)
    if callback is None:
        callback = configuration.get("callback")
    if callback is not None:
        # The dispatch is mirrored from `dearpygui.run_callbacks` rather than simplified, because this
        # calls the very object a click calls: a callback that worked one way and not the other would be
        # worse than no helper at all. It inherits that rule's sharp edge along with it — `len(parameters)`
        # counts keyword-only and defaulted parameters too, so a general-purpose function is often not
        # bindable however it reads at the call site (`snap_slider` is the worked example).
        #
        # `sender` is the numeric ID, as DPG passes it, so a callback may compare it against one.
        sender = dpg.get_alias_id(widget) if isinstance(widget, str) else widget
        available = (sender, value, configuration.get("user_data"))
        n_parameters = len(inspect.signature(callback).parameters)
        callback(*available[:n_parameters])


#: The keys that browse a combo while it has the keyboard: one step up or down, or to either end.
COMBO_BROWSE_KEYS = (dpg.mvKey_Up, dpg.mvKey_Down, dpg.mvKey_Home, dpg.mvKey_End)


def step_choice(choices: Sequence[str], current: str, key: int) -> str | None:
    """The choice `key` moves to from `current`: Up and Down by one, stopping at the ends, Home and End to either end.

    `None` when `key` is not one of `COMBO_BROWSE_KEYS`, or there are no choices. A `current` that is not among
    `choices` counts as the first.
    """
    if key not in COMBO_BROWSE_KEYS or not choices:
        return None
    index = choices.index(current) if current in choices else 0
    if key == dpg.mvKey_Up:
        index = max(index - 1, 0)
    elif key == dpg.mvKey_Down:
        index = min(index + 1, len(choices) - 1)
    elif key == dpg.mvKey_Home:
        index = 0
    else:  # End
        index = len(choices) - 1
    return choices[index]


def has_focus(widget: str | int) -> bool:
    """Whether `widget` (DPG tag or ID) has DPG's focus, whichever name DPG answers with (`item_identifiers`)."""
    return dpg.get_focused_item() in item_identifiers(widget)


def browse_combo(combo: str | int, key: int, *,
                 choices: Sequence[str] | None = None,
                 callback: Callable | None = None) -> bool:
    """Move combo `combo` (DPG tag or ID) by `key` as Raven's apps do while a combo has the keyboard, and return
    whether `key` was one that browses (`COMBO_BROWSE_KEYS`).

    Deciding that the combo has the keyboard is the caller's (`has_focus` answers it for a combo browsed while
    focused), and so is what Escape does, since where the keyboard goes back to differs by app.

    `choices`: the combo's items, read off the combo when `None`.
    `callback`: run when the value changes, or `None` to run the combo's own `callback=`, as a click would; as for
                `toggle_checkbox`. At an end, where the key moves nothing, nothing runs.
    """
    if key not in COMBO_BROWSE_KEYS:
        return False
    if choices is None:
        choices = list(dpg.get_item_configuration(combo)["items"])
    current = dpg.get_value(combo)
    new = step_choice(choices, current, key)
    if new is not None and new != current:
        dpg.set_value(combo, new)  # which fires no callback; the next line is what makes it a click
        _run_callback_as_a_click_would(combo, new, callback)
    return True

# The programmatic focus change in flight, if any: `(identifiers of its target, deadline)`, the deadline as
# `time.monotonic_ns()`. Set by `focus_item`, read and cleared by `focus_arrived`. One for the process, there
# being one keyboard.
_expected_focus: tuple[set, int] | None = None
_expected_focus_lock = threading.Lock()
_EXPECTED_FOCUS_WINDOW_NS = 150_000_000  # the transits measured in `dpg-notes.md` lasted 25-100 ms

def focus_item(widget: str | int) -> None:
    """`dpg.focus_item(widget)`, recording where the focus is going. Callable from any thread.

    Use it in place of `dpg.focus_item`. While the change is in flight, `focus_arrived` answers `False` for every
    widget but `widget`, so that a keyboard mark does not light on a control the focus merely passes through on
    the way. That lasts until `widget` has the focus, or for at most 150 ms — which is how a park on a button
    ends, nothing reporting its arrival there.

    `raven.common.gui.animation.give_caret` and `give_focus` go through this, and so does `release_caret`.
    """
    global _expected_focus
    expectation = (item_identifiers(widget), time.monotonic_ns() + _EXPECTED_FOCUS_WINDOW_NS)
    with _expected_focus_lock:
        _expected_focus = expectation
    dpg.focus_item(widget)  # after the expectation is in place, so that no frame sees the move without it

def focus_arrived(identifiers: set, holds: bool, t: int) -> bool:
    """Whether the widget known by `identifiers` has the keyboard this frame, when DPG says `holds`.

    `holds` unless a change `focus_item` made is in flight to some other widget. For whatever shows where the
    keyboard is — `raven.common.gui.keyboardmark`'s followers — and meant to be asked once per frame, from the
    render thread.

    `identifiers`: from `item_identifiers`.
    `holds`: whether DPG reports the widget as having the keyboard — focused, or for a text field, active.
    `t`: the frame's time, as `time.monotonic_ns()`.
    """
    # A programmatic focus change is not instantaneous, and for a frame or two something else holds the
    # focus — measured in `FileDialog`, mechanism not established (`dpg-notes.md`, "A focus change is not
    # instantaneous"). A mark following the focus lights that something for as long, which reads as a
    # flash on a control nobody touched. So while a change is in flight, only its target has arrived; and the
    # moment the target has the focus, the expectation ends, so that nothing the user does afterwards is held
    # back by it.
    #
    # Locked, because `focus_item` writes this slot from whichever thread handles a key while the followers
    # read and clear it on the render thread. Unlocked, a new expectation set between the read and the clear
    # would be erased, and that move's transit would flash. A lock taken per frame in the render loop is safe
    # here only because of what it guards: reading and replacing one tuple, with no DPG call and no waiting
    # inside, so the render thread can be held up by nothing longer than that.
    global _expected_focus
    with _expected_focus_lock:
        expected = _expected_focus
        if expected is None:
            return holds
        expected_identifiers, deadline = expected
        if t >= deadline:
            _expected_focus = None
            return holds
        if set(identifiers).isdisjoint(expected_identifiers):
            return False
        if holds:
            _expected_focus = None
        return holds

#: How many frames `set_input_text` will wait for a text field to give up the caret before giving up on it.
#: Two is what it takes (measured 2026-09-10); the rest is headroom, so that a change in DPG costs a log line
#: rather than a hang.
#:
#: **A bound, not a pass count**, which is what separates it from the constellation's other settle numbers —
#: `helpcard._PAGE_FIT_PASSES`, `tooltip._SETTLE_FRAMES`, `chat_controller._SCROLL_SETTLE_FRAMES`. Those say
#: how many frames a thing *takes*, so each has to be right, and each was measured for its own mechanism
#: (column widths, autosize reporting, scroll position — this one is focus). This one only has to be
#: generous, the loop exiting on the state rather than on the count. Four for the family resemblance; it
#: would be no more correct at ten.
_INPUT_TEXT_DEACTIVATION_FRAME_LIMIT = 4

def release_caret(field: str | int, *, park_focus_on: str | int) -> bool:
    """Take the caret out of the text field `field` (DPG tag or ID), and wait until it has let go.

    `park_focus_on`: a widget to move focus to — a button is the safe choice.

    Returns whether the field no longer holds the caret. Does nothing, and returns `True` at once, if it did not
    hold it to begin with.

    Waits for frames while the field gives up the caret, so call it off the render thread: from a callback or a
    hotkey handler, not from the render loop.
    """
    # Focus parks on a real widget rather than on a panel: `dpg.focus_item` cannot focus a child window, and asked
    # to, it activates the enclosing window's first navigable item — which may well be the very field being
    # left. A focused button is inert, DPG leaving ImGui's keyboard-nav activation off.
    #
    # See `dpg-notes.md`, "Keyboard input", and `investigations/dpg-focus/`.
    if dpg.is_item_active(field):
        focus_item(park_focus_on)
        # Wait for the deactivation rather than counting frames to it. Measured 2026-09-10 it takes two —
        # `focus_item` lands on the next frame, and the field gives up the caret on the one after — but a number
        # measured today is a number the next DPG release may falsify silently, where a wait cannot be wrong.
        for _ in range(_INPUT_TEXT_DEACTIVATION_FRAME_LIMIT):
            split_frame(operation="taking the caret out of a text field", required=True)
            if not dpg.is_item_active(field):
                break
        else:
            logger.warning(f"release_caret: '{field}' still holds the caret after "
                           f"{_INPUT_TEXT_DEACTIVATION_FRAME_LIMIT} frames.")
            return False
    return True


def set_input_text(field: str | int, value: str, *, park_focus_on: str | int) -> None:
    """Write `value` into the text field `field` (DPG tag or ID), even while it holds the caret.

    `park_focus_on`: a widget to move focus to while the field is deactivated — a button is the safe choice.

    Waits for frames while the field gives up the caret, so call it off the render thread: from a callback or a
    hotkey handler, not from the render loop. Fires no callback, as `dpg.set_value` does not; call whatever the
    field's edit should trigger afterwards.
    """
    # ImGui keeps its own edit buffer for an *active* `InputText`, and that buffer wins: a `set_value` on a field
    # holding the caret is written back from the buffer on the next frame — and fires the edit callback while
    # doing it, so a cleared search would come back rather than merely failing to clear. `configure_item
    # (default_value=...)` does not get around it either. There is no spelling of the write that survives, so the
    # field has to be deactivated first, and only then written.
    if not release_caret(field, park_focus_on=park_focus_on):
        # Never silently: a write from here is about to be reverted, and the visible result is a write that did
        # nothing — which is a long way from its cause.
        logger.warning(f"set_input_text: '{field}' still holds the caret; writing into it will not take.")
    dpg.set_value(field, value)

def add_section_separator(*,
                          spacing: int = SECTION_SEPARATOR_SPACING,
                          tag: int | str | None = None,
                          parent: int | str | None = None) -> int | str:
    """Add a horizontal rule with room around it, between sections of a vertical layout.

    `dpg.add_separator` draws its line flush against whatever sits above and below, so it reads as
    something attached to one of them rather than as a break between the two.

    `spacing`: pixels of blank space above and below the line. Defaults to `SECTION_SEPARATOR_SPACING`.
    `tag`: DPG tag for the group, if the caller wants to name it — to hide and show the separator with
           a section, say. The three items inside are unnamed; nothing has business addressing them
           separately.
    `parent`: explicit DPG parent. `None` uses the implicit container stack, which is what you want
              inside a `with dpg.window(...)` during a GUI build.

    Returns the DPG item ID of the group holding the three items — so a caller can hide, show or
    delete the whole separator as one thing, and so it reads as one node in the item registry
    inspector rather than as three loose items among the widgets it divides.

    See `add_toolbar_separator` for the other axis. That one draws into a drawlist and needs the
    toolbar's cross-axis size in pixels, which a window that sizes itself to its content cannot say.
    """
    kwargs = {} if parent is None else {"parent": parent}
    if tag is not None:
        kwargs["tag"] = tag
    # `parent=` rather than `with dpg.group(...)`: the container stack is one global, and DPG lets any
    # thread create widgets — so two builders running at once interleave their pushes and pops on it,
    # and a `with` here can capture whatever the other thread happened to add. Naming the parent is
    # what makes a helper safe to call from a background task.
    group = dpg.add_group(label="section separator", **kwargs)
    dpg.add_spacer(height=spacing, parent=group)
    dpg.add_separator(parent=group)
    dpg.add_spacer(height=spacing, parent=group)
    return group

def add_toolbar_separator(*,
                          horizontal: bool,
                          toolbar_extent: int,
                          size: int,
                          line: bool = True,
                          line_offset: int | None = None,
                          line_length: int | None = None,
                          color: tuple[int, int, int, int] = (140, 140, 140, 255),
                          parent: int | str | None = None) -> int | str:
    """Add a visual separator between sections in a DPG toolbar.

    Draws a thin dividing line via a drawlist, or an invisible spacer.

    `horizontal`: ``True`` for a horizontal toolbar (separator is a vertical line),
                  ``False`` for a vertical toolbar (separator is a horizontal line).
    `toolbar_extent`: the toolbar's cross-axis size in pixels — height for a
                      horizontal toolbar, width for a vertical toolbar.
    `size`: separator size in pixels — width for horizontal, height for vertical.
    `line`: if ``True``, draw a visible divider line; if ``False``, just add a spacer.
    `line_offset`: pixel offset of the line within the separator. Defaults to center,
                   which is `size // 2`. x offset for horizontal; y offset for vertical.
    `line_length`: the line's length across the toolbar, in pixels, centred in `toolbar_extent`;
                   ``None`` (default) draws it the whole of `toolbar_extent`.
    `color`: RGBA tuple for the line.
    `parent`: explicit DPG parent. ``None`` uses the implicit container stack
              (fine during initial GUI build in ``main()``).

    Returns the DPG item ID of the created drawlist or spacer.
    """
    if line_offset is None:
        line_offset = size // 2
    if line_length is None:
        line_length = toolbar_extent
    start = (toolbar_extent - line_length) / 2  # across the toolbar
    end = start + line_length
    kwargs = {} if parent is None else {"parent": parent}
    if line:
        if horizontal:
            dl = dpg.add_drawlist(width=size, height=toolbar_extent, **kwargs)
            dpg.draw_line((line_offset, start), (line_offset, end),
                          color=color, thickness=1, parent=dl)
        else:
            dl = dpg.add_drawlist(width=toolbar_extent, height=size, **kwargs)
            dpg.draw_line((start, line_offset), (end, line_offset),
                          color=color, thickness=1, parent=dl)
        return dl
    else:
        if horizontal:
            return dpg.add_spacer(width=size, height=toolbar_extent, **kwargs)
        else:
            return dpg.add_spacer(width=toolbar_extent, height=size, **kwargs)

# ---------------------------------------------------------------------------
# Status lights
# ---------------------------------------------------------------------------

class MinimumShowTime:
    """Show widgets at once, and hide each only after it has been shown for at least `min_duration` seconds.

    For status lights whose work can be over in a frame or two: shown and hidden as the work goes, such a
    light reads as a glitch rather than as a signal. `show(widget)` shows it, `hide(widget)` hides it — at
    once if it has been up long enough, otherwise when it has. `hide(widget, linger=s)` additionally keeps
    it up for `s` seconds after the call, for a light that says something on its way out ("Done"). A `show`
    while a hide is pending cancels the hide, so a light switched off and straight back on stays lit.

    Any number of widgets; each is tracked separately. Callable from any thread, as DPG allows. A widget that
    no longer exists when its delayed hide comes due is ignored.
    """

    def __init__(self, min_duration: float) -> None:
        self.min_duration = min_duration
        self._lock = threading.Lock()
        self._shown_at: dict[str | int, float] = {}  # widget -> when it was shown, while shown
        self._generation: dict[str | int, int] = {}  # widget -> counter a pending hide checks it still owns

    def show(self, widget: str | int) -> None:
        """Show `widget`, cancelling any hide pending for it."""
        with self._lock:
            self._generation[widget] = self._generation.get(widget, 0) + 1
            if widget in self._shown_at:  # still up: keep the time it went up
                return
            self._shown_at[widget] = time.monotonic()
        with nonexistent_ok():
            dpg.show_item(widget)

    def hide(self, widget: str | int, linger: float = 0.0) -> None:
        """Hide `widget`, once it has been shown for at least the minimum, and at least `linger` seconds from now."""
        with self._lock:
            if widget not in self._shown_at:
                return
            generation = self._generation.get(widget, 0)
            remaining = max(self.min_duration - (time.monotonic() - self._shown_at[widget]), linger)
        if remaining <= 0:
            self._hide_if_still_wanted(widget, generation)
        else:
            timer = threading.Timer(remaining, self._hide_if_still_wanted, args=(widget, generation))
            timer.daemon = True  # a pending hide must not hold the app open at exit
            timer.start()

    def _hide_if_still_wanted(self, widget: str | int, generation: int) -> None:
        with self._lock:
            if self._generation.get(widget, 0) != generation or widget not in self._shown_at:
                return  # shown again since this hide was asked for
            del self._shown_at[widget]
        with nonexistent_ok():
            dpg.hide_item(widget)


# ---------------------------------------------------------------------------
# Plotter utilities
# ---------------------------------------------------------------------------

def get_pixels_per_plotter_data_unit(plot_widget: str | int,
                                     xaxis: str | int,
                                     yaxis: str | int) -> tuple[int, int]:
    """Estimate pixels per DPG plotter data unit, for conversion between viewport space and data space.

    `plot_widget`: dpg tag or ID, the plotter widget (`dpg.plot`).
    `xaxis`: dpg tag or ID, the x axis widget of the plotter (`dpg.add_plot_axis(dpg.mvXAxis, ...)`).
    `yaxis`: dpg tag or ID, the y axis widget of the plotter (`dpg.add_plot_axis(dpg.mvYAxis, ...)`).

    This is subtly wrong, because the plot widget includes also the space for the axis labels and such.
    But there seems to be no way to get pixels per data unit from a plot in DPG (unless using a custom series,
    which we don't).

    Raven uses this for estimation of on-screen distances in data space. For that purpose this is good enough.

    Returns the tuple `(pixels_per_data_unit_x, pixels_per_data_unit_y)`.

    Note that if axes are not equal aspect, the x/y results may be different.
    """
    # x0, y0 = dpg.get_item_rect_min("plot")
    pixels_w, pixels_h = dpg.get_item_rect_size(plot_widget)
    xmin, xmax = dpg.get_axis_limits(xaxis)  # in data space
    ymin, ymax = dpg.get_axis_limits(yaxis)  # in data space
    data_w = xmax - xmin
    data_h = ymax - ymin
    if data_w == 0 or data_h == 0:  # no data in view (can happen e.g. if the plot hasn't been rendered yet)
        return [0.0, 0.0]
    pixels_per_data_unit_x = pixels_w / data_w
    pixels_per_data_unit_y = pixels_h / data_h
    return pixels_per_data_unit_x, pixels_per_data_unit_y


class PlotScreenMap:
    """Viewport position to plot data coordinates for a DPG plot, beyond the edges of its plotting area too.

    DPG's `get_plot_mouse_pos` stops updating once the mouse leaves the plot, and DPG does not report where the
    plotting area is inside the plot widget (the axis labels and the title take part of the widget's rectangle).
    So this learns the plotting area from the mouse: call `observe` once per frame from the render loop, and
    whenever the mouse is over the plot, the frame's viewport position and plot position are a matched pair. Two
    pairs far enough apart, on each axis, place that axis's pixel extent, after which `to_data` converts any
    viewport position under the plot's current axis limits — so zooming and panning keep it valid. Moving or
    resizing the plot widget starts the learning over.

    `plot_widget`, `xaxis`, `yaxis`: DPG tags or IDs of the plot and its two axes.

    Not thread-safe; `observe` and `to_data` are meant for the render thread, where the mouse position and the
    plot's own reading of it come from the same frame.
    """
    _MIN_SPREAD_PIXELS = 20  # a pair closer than this on an axis places its extent too roughly to use

    def __init__(self, plot_widget: str | int, xaxis: str | int, yaxis: str | int):
        self.plot_widget = plot_widget
        self.xaxis = xaxis
        self.yaxis = yaxis
        self._reset(None)

    def _reset(self, rect) -> None:
        self._rect = rect  # the plot widget's `(rect_min, rect_size)` the samples below were taken under
        # Per axis, the samples at the smallest and the largest fraction across the axis limits, as `(fraction, pixel)`.
        self._x_lo = self._x_hi = self._y_lo = self._y_hi = None

    def observe(self) -> None:
        """Take this frame's sample, if the mouse is over the plot. Call once per frame, from the render loop."""
        state = dpg.get_item_state(self.plot_widget)
        rect = (tuple(state.get("rect_min", ())), tuple(state.get("rect_size", ())))
        if rect != self._rect:
            self._reset(rect)
        if not state.get("hovered", False):
            return
        sx, sy = dpg.get_mouse_pos(local=False)
        px, py = dpg.get_plot_mouse_pos()
        xmin, xmax = dpg.get_axis_limits(self.xaxis)
        ymin, ymax = dpg.get_axis_limits(self.yaxis)
        if xmax == xmin or ymax == ymin:
            return
        u = (px - xmin) / (xmax - xmin)
        v = (py - ymin) / (ymax - ymin)
        if self._x_lo is None or u < self._x_lo[0]:
            self._x_lo = (u, sx)
        if self._x_hi is None or u > self._x_hi[0]:
            self._x_hi = (u, sx)
        if self._y_lo is None or v < self._y_lo[0]:
            self._y_lo = (v, sy)
        if self._y_hi is None or v > self._y_hi[0]:
            self._y_hi = (v, sy)

    @staticmethod
    def _extent(lo, hi):
        """The pixel at fraction 0 of the axis limits, and the pixels per unit fraction, or `None` if not known yet."""
        if lo is None or hi is None or abs(hi[1] - lo[1]) < PlotScreenMap._MIN_SPREAD_PIXELS:
            return None
        (u1, s1), (u2, s2) = lo, hi
        scale = (s2 - s1) / (u2 - u1)
        return s1 - u1 * scale, scale

    def is_calibrated(self) -> bool:
        """Whether both axes have been placed, so that `to_data` can answer."""
        return self._extent(self._x_lo, self._x_hi) is not None and self._extent(self._y_lo, self._y_hi) is not None

    def to_data(self, viewport_pos=None):
        """The plot data coordinates `(x, y)` of `viewport_pos` (default: the mouse), or `None` until calibrated."""
        ex = self._extent(self._x_lo, self._x_hi)
        ey = self._extent(self._y_lo, self._y_hi)
        if ex is None or ey is None:
            return None
        sx, sy = viewport_pos if viewport_pos is not None else dpg.get_mouse_pos(local=False)
        xmin, xmax = dpg.get_axis_limits(self.xaxis)
        ymin, ymax = dpg.get_axis_limits(self.yaxis)
        return (xmin + (sx - ex[0]) / ex[1] * (xmax - xmin),
                ymin + (sy - ey[0]) / ey[1] * (ymax - ymin))
