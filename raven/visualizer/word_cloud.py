"""Word cloud rendering, display, and PNG save for the Visualizer.

A cloud is laid out once per selection, as a square of `gui_config.word_cloud_layout_size` pixels, and drawn from
that layout at the size wanted: the largest square the window has room for, drawn again when it is resized, and a
saved PNG at one of `EXPORT_SIZES`, chosen in the window. Every size shows the same cloud.

Three modes: phrases (the default), summing the noun phrases each record carries; words, summing its
single-word counts; and themes, the LLM's keywords for each cluster, weighted by how many of the selected records
are in the clusters that have them. A dataset imported before records carried phrases has no phrases, and one
keyworded without the LLM has no themes; the mode control offers what the dataset has.

Fairly self-contained: the only cross-module dependencies are
`app_state.{dataset, bg, filedialog_save, themes_and_fonts,
selection_data_idxs_box, enter_modal_mode, exit_modal_mode}`.

Public API is registered in `__all__`. Internal state — the last-rendered
dataset id, the last-rendered selection, the texture array, the last
generated `WordCloud` object — stays module-local.
"""

__all__ = ["MODES", "themes_keep_corpus_wide", "EXPORT_SIZES", "DEFAULT_SIZE",
           "get_mode", "set_mode", "set_themes_keep_corpus_wide", "cycle_mode", "available_modes", "add_mode_control",
           "get_export_size", "set_export_size", "cycle_export_size", "toggle_shared_themes", "add_export_size_control", "on_window_resized", "on_mouse_released",
           "update",
           "toggle_window",
           "handle_key",
           "show_save_dialog",
           "save_callback",
           "save_to_file",
           "is_save_dialog_visible",
           "clear_tasks"]

import collections
import copy
import zlib
import logging
logger = logging.getLogger(__name__)

import numpy as np

import dearpygui.dearpygui as dpg

from unpythonic import box, unbox
from unpythonic.env import env as envcls

import matplotlib
import matplotlib.colors

from wordcloud import WordCloud

from ..common import bgtask
from ..common import keyphrases
from ..common.gui import animation as gui_animation
from ..common.gui import resizableimage
from ..common.gui import utils as guiutils

from ..vendor.IconsFontAwesome6 import IconsFontAwesome6 as fa

from . import colorscale
from . import config as visualizer_config
from .app_state import app_state

gui_config = visualizer_config.gui_config

# --------------------------------------------------------------------------------
# Module-local state

_task_manager = None  # bgtask.TaskManager, lazily created on first `update` call (needs `app_state.bg`)

_last_dataset_addr = None  # `id()` of the last dataset the word cloud was generated for (detect user opening a different file)
_last_data_idxs = set()  # last selection, to detect selection changes
_data_box = box(None)  # the last laid-out `WordCloud`, drawn from at any size; `None` where there is nothing to draw
_drawn_side = None  # the side the window's image was last drawn at, in pixels
_snap_pending = False  # a resize has happened, and the window is to be made square around the cloud when it ends

MODES = ("phrases", "words", "themes")
_mode_box = box("phrases")  # what the user chose; the app sets it from the saved state at startup
_last_background = None  # the figures' background the last cloud was coloured for
_last_render_key = None  # what the last cloud was rendered with (`_render_key`), part of what the render cache keys on

# Whether the themes cloud keeps the themes the LLM gave too many clusters, as the cluster labels do not. Off, the cloud
# shows what tells the selection's clusters apart; on, a theme most clusters share leads it. The window's checkbox sets
# it, for comparing the two on real selections; whether the checkbox stays depends on what that shows.
themes_keep_corpus_wide = False

_MODE_TOOLTIP = ("Build the word cloud from noun phrases, from single words, or from the clusters' themes [Shift+F10: next mode]\n"
                 "\n"
                 "Themes are weighted by how many of the selected items are in the clusters that have them.")
EXPORT_SIZES = (512, 768, 1024, 1536, 2048)  # a saved PNG's side, in pixels
DEFAULT_SIZE = (768, 768)  # pixels: the window's image when it first opens
_MIN_SIZE = (256, 256)  # pixels; a smaller window shows a handful of words
_export_size_box = box(1024)  # what the user chose; the app sets it from the saved state at startup
_image = None  # the window's `ResizableImage`, made on first use, as the window is built after this module loads
_EXPORT_SIZE_TOOLTIP = ("The side of a saved word cloud, in pixels [Ctrl+Shift+S: next size]\n"
                        "\n"
                        "Every size shows the same cloud as the window.")

_MODE_TOOLTIP_MISSING = {"phrases": "This dataset has no phrases. Import it again to get them.",
                         "themes": "This dataset has no themes. Import it with LLM keywords to get them."}


# --------------------------------------------------------------------------------
# The mode

def get_mode() -> str:
    """The mode the user chose, one of `MODES`, whether or not the current dataset can render it."""
    return unbox(_mode_box)


def set_mode(mode: str) -> None:
    """Choose what the word cloud is built from, one of `MODES`, and redraw it if it is open."""
    if mode not in MODES:
        raise ValueError(f"set_mode: unknown mode {mode!r}; expected one of {MODES}")
    _mode_box << mode
    if not dpg.does_item_exist("word_cloud_window"):  # tag  # at startup, restoring the saved mode before the GUI exists
        return
    _sync_mode_control(app_state.dataset)
    update(unbox(app_state.selection_data_idxs_box), only_if_visible=True)


def _on_background_change() -> None:
    """Redraw the cloud on the figures' new background, if it is open."""
    if dpg.does_item_exist("word_cloud_window"):  # tag  # at startup, restoring the saved background before the GUI exists
        update(unbox(app_state.selection_data_idxs_box), only_if_visible=True)


colorscale.on_figure_background_change(_on_background_change)


def set_themes_keep_corpus_wide(keep: bool) -> None:
    """Keep the themes most clusters share in the themes cloud, or leave them out, and redraw it if it is open."""
    global themes_keep_corpus_wide
    themes_keep_corpus_wide = keep
    if not dpg.does_item_exist("word_cloud_window"):  # tag
        return
    if dpg.does_item_exist("word_cloud_shared_themes_checkbox"):  # tag
        dpg.set_value("word_cloud_shared_themes_checkbox", keep)  # tag
    update(unbox(app_state.selection_data_idxs_box), only_if_visible=True)


def cycle_mode() -> None:
    """Switch to the next of the modes the dataset has, in the order of `MODES`. Does nothing while it has only one."""
    modes = available_modes(app_state.dataset)
    if len(modes) > 1:
        current = _effective_mode(app_state.dataset)
        set_mode(modes[(modes.index(current) + 1) % len(modes)])


def available_modes(ds) -> tuple[str, ...]:
    """The modes dataset `ds` can render, in the order of `MODES`.

    Words always. Phrases where the records carry them, which they do not in a dataset imported by an older version.
    Themes where the dataset keeps the LLM's keywords for each cluster (`clusters_keyword_method` `"llm"` or
    `"hybrid"`).
    """
    file_content = getattr(ds, "file_content", None)
    have = {"words": True,
            "phrases": getattr(file_content, "keyphrase_display", None) is not None,
            "themes": getattr(file_content, "cluster_llm_keywords", None) is not None}
    return tuple(mode for mode in MODES if have[mode])


def _effective_mode(ds) -> str:
    """The chosen mode where the dataset has it, otherwise the first it has (phrases, else words)."""
    modes = available_modes(ds)
    return get_mode() if get_mode() in modes else modes[0]


def _render_key(ds) -> tuple:
    """What a cloud of `ds` is laid out with, beside the selection: the effective mode, and in themes mode the
    switch. The background is not in it: a new background recolours the cloud already laid out."""
    mode = _effective_mode(ds)
    return (mode, themes_keep_corpus_wide if mode == "themes" else None)


def _sync_mode_control(ds) -> None:
    """Offer the dataset's modes in the window's control, showing the effective one; disabled when there is only one."""
    if not dpg.does_item_exist("word_cloud_mode_radio"):  # tag  # not built yet, or in a test without the window
        return
    modes = available_modes(ds)
    dpg.configure_item("word_cloud_mode_radio", items=[mode.capitalize() for mode in modes], enabled=len(modes) > 1)  # tag
    dpg.set_value("word_cloud_mode_radio", _effective_mode(ds).capitalize())  # tag
    if dpg.does_item_exist("word_cloud_shared_themes_checkbox"):  # tag
        dpg.configure_item("word_cloud_shared_themes_checkbox", enabled=_effective_mode(ds) == "themes")  # tag
    if dpg.does_item_exist("word_cloud_mode_tooltip_text"):  # tag
        missing = [_MODE_TOOLTIP_MISSING[mode] for mode in MODES if mode not in modes]
        dpg.set_value("word_cloud_mode_tooltip_text", "\n\n".join([_MODE_TOOLTIP] + missing))  # tag


def add_mode_control() -> None:
    """Add the mode control to the current DPG container, with its tooltip. Call once, when building the window."""
    def callback(sender, app_data, user_data):  # `app_data` is the label chosen, such as "Phrases"
        set_mode(app_data.lower())
    dpg.add_radio_button(items=[mode.capitalize() for mode in MODES], tag="word_cloud_mode_radio", horizontal=True,
                         default_value=get_mode().capitalize(), callback=callback)
    # Disabled rather than hidden outside themes mode, so that nothing beside it moves.
    dpg.add_checkbox(label="Shared themes", tag="word_cloud_shared_themes_checkbox", default_value=themes_keep_corpus_wide,
                     enabled=get_mode() == "themes",
                     callback=lambda sender, app_data: set_themes_keep_corpus_wide(app_data))
    dpg.bind_item_theme("word_cloud_shared_themes_checkbox", "disablable_widget_theme")  # tag
    # The window's tooltips are ImGui's own: a self-sizing `Tooltip` is a window, and would sit beneath this
    # non-modal window once it has been clicked, ImGui keeping windows in focus order.
    dpg.add_text("In themes mode, include the themes most clusters share [Ctrl+F10]\n"
                 "\n"
                 "Left out, the cloud shows what tells the selected clusters apart, as the cluster labels do.",
                 parent=dpg.add_tooltip("word_cloud_shared_themes_checkbox"))  # tag
    # Its text changes with what the loaded dataset can do, which happens when no one is hovering it.
    dpg.add_text(_MODE_TOOLTIP, tag="word_cloud_mode_tooltip_text", parent=dpg.add_tooltip("word_cloud_mode_radio"))  # tag


def _get_image() -> resizableimage.ResizableImage:
    global _image
    if _image is None:
        _image = resizableimage.ResizableImage(window="word_cloud_window", image="word_cloud_image",  # tag
                                               texture="word_cloud_texture", texture_registry="app_textures",  # tag
                                               default_size=DEFAULT_SIZE, min_size=_MIN_SIZE)
    return _image


def get_export_size() -> int:
    """The side of a saved word cloud, in pixels, one of `EXPORT_SIZES`."""
    return unbox(_export_size_box)


def set_export_size(size: int) -> None:
    """Choose the side of a saved word cloud, in pixels, one of `EXPORT_SIZES`."""
    if size not in EXPORT_SIZES:
        raise ValueError(f"set_export_size: unknown size {size!r}; expected one of {EXPORT_SIZES}")
    _export_size_box << size
    if dpg.does_item_exist("word_cloud_export_size_combo"):  # tag  # not built yet, at startup
        dpg.set_value("word_cloud_export_size_combo", str(size))  # tag


def cycle_export_size(direction: int = 1) -> None:
    """Choose the next export size (`direction` 1), or the previous one (-1), in `EXPORT_SIZES` order. Hotkey handler."""
    size = get_export_size()
    set_export_size(EXPORT_SIZES[(EXPORT_SIZES.index(size) + direction) % len(EXPORT_SIZES)])


def toggle_shared_themes() -> None:
    """Flip the Shared themes checkbox as a click would, while it can be used, which is in themes mode. Hotkey handler."""
    if dpg.does_item_exist("word_cloud_shared_themes_checkbox") and dpg.is_item_enabled("word_cloud_shared_themes_checkbox"):  # tag
        guiutils.toggle_checkbox("word_cloud_shared_themes_checkbox")  # tag


def add_export_size_control() -> None:
    """Add the export size control to the current DPG container, with its tooltip. Call once, when building the
    window."""
    dpg.add_text("Save at", color=guiutils.DIM_TEXT_COLOR)
    dpg.add_combo(items=[str(size) for size in EXPORT_SIZES], default_value=str(get_export_size()),
                  tag="word_cloud_export_size_combo", width=70,
                  callback=lambda sender, app_data: set_export_size(int(app_data)))
    dpg.add_text("px", color=guiutils.DIM_TEXT_COLOR)
    dpg.add_text(_EXPORT_SIZE_TOOLTIP, parent=dpg.add_tooltip("word_cloud_export_size_combo"))  # tag


def _shown_side() -> int:
    """The side of the cloud as the window shows it, in pixels: the largest square the window leaves room for."""
    return min(_get_image().available_size())


def _draw(wc, side: int) -> np.ndarray:
    """The cloud `wc` laid out, drawn as a `side` × `side` RGBA image in [0, 1]; black where there is no cloud."""
    image = np.ones([side, side, 4], dtype=np.float32)
    if wc is None:
        image[:, :, :3] = 0.0
        return image
    scaled = copy.copy(wc)  # its own scale, so a save and a redraw at once each draw at theirs
    scaled.scale = side / gui_config.word_cloud_layout_size
    rgb = scaled.to_array()
    h, w = min(side, rgb.shape[0]), min(side, rgb.shape[1])  # rounding at a fractional scale can miss by a pixel
    image[:, :, :3] = 0.0
    image[:h, :w, :3] = rgb[:h, :w] / 255
    return image


def on_window_resized() -> None:
    """When the window is resized: stretch the cloud shown to the new size at once, then draw it at that size.
    Callback of the window's resize handler."""
    global _snap_pending
    image = _get_image()
    if not image.margins_known:
        return
    _snap_pending = True
    side = _shown_side()
    if (side, side) != image.display_size:
        image.set_display_size((side, side))
        update(unbox(app_state.selection_data_idxs_box), only_if_visible=True)


def on_mouse_released() -> None:
    """When a mouse button is released: if that ended a resize of the window, trim the window to the cloud, the largest
    square it has room for, so that no strip of background is left beside it. After the drag rather than during it,
    which would fight it. Callback of the app's mouse release handler."""
    global _snap_pending
    image = _get_image()
    if not (_snap_pending and image.margins_known and dpg.does_item_exist("word_cloud_window")):  # tag
        return
    _snap_pending = False
    margin_w, margin_h = image.margins
    viewport_w, viewport_h = dpg.get_viewport_client_width(), dpg.get_viewport_client_height()
    side = min(_shown_side(), viewport_w - margin_w, viewport_h - margin_h)  # a window dragged past the viewport comes back
    toolbar_w = guiutils.get_widget_size("word_cloud_toolbar")[0]  # tag  # a cloud narrower than the toolbar leaves it the width
    size = (int(max(side, toolbar_w) + margin_w), int(side + margin_h))
    if size != tuple(guiutils.get_widget_size("word_cloud_window")):  # tag
        dpg.configure_item("word_cloud_window", width=size[0], height=size[1])  # tag
    image.keep_window_in_viewport()


def _theme_weights(cluster_llm_keywords, cluster_sizes, *, keep_corpus_wide: bool = False) -> dict[str, int]:
    """Each theme's weight: how many of the selected records are in the clusters whose LLM keywords include it.

    `cluster_llm_keywords`: the dataset's, a list of keywords per cluster ID.
    `cluster_sizes`: `{cluster ID: how many of the selected records are in it}`; Misc (-1) has no themes.
    `keep_corpus_wide`: keep the themes the LLM gave too many clusters to tell any apart
                        (`keyphrases.without_umbrella_terms`), which are left out otherwise, as in the cluster labels.

    One theme spelled two ways by two clusters ("Large language models", "large language models") counts once, under
    the spelling met first.
    """
    if not keep_corpus_wide:
        cluster_llm_keywords = keyphrases.without_umbrella_terms(
            cluster_llm_keywords, threshold_fraction=visualizer_config.clusters_keyword_umbrella_fraction)
    weights: dict[str, int] = {}
    spelled: dict[str, str] = {}
    for cluster_id, n in cluster_sizes.items():
        if cluster_id < 0 or cluster_id >= len(cluster_llm_keywords):
            continue
        for theme in dict.fromkeys(cluster_llm_keywords[cluster_id]):  # once per cluster, in order
            if theme == "<unknown topic>":  # the importer's marker for a cluster the LLM found no theme in
                continue
            shown = spelled.setdefault(theme.casefold(), theme)
            weights[shown] = weights.get(shown, 0) + n
    return weights


def _get_task_manager():
    """Lazy-create the word cloud render task manager. Requires `app_state.bg` to be set."""
    global _task_manager
    if _task_manager is None:
        _task_manager = bgtask.TaskManager(name="word_cloud_update",
                                           mode="sequential",
                                           executor=app_state.bg)
    return _task_manager


# --------------------------------------------------------------------------------
# Rendering

def update(data_idxs, *, only_if_visible=False, wait=False):
    """Compute a word cloud for the given data points, updating the texture. Show the window when done.

    Task submitter.

    We only actually update the word cloud if the selection has changed or a new dataset has been loaded;
    otherwise we just (re-)show the existing word cloud.

    `data_idxs`: rank-1 np.array, indices into `sorted_xxx`.
    `only_if_visible`: bool. If `True`, only actually run the update if the word cloud window is already visible.
                       Used for live-updating when the selection changes (no point in updating if hidden).
    `wait`: bool, whether to wait for more keyboard/mouse input before starting the update.
    """
    doit = True
    if only_if_visible and not dpg.is_item_visible("word_cloud_window"):
        doit = False
    if not doit:
        return

    render_task = bgtask.ManagedTask(category="raven_visualizer_word_cloud_render",
                                     entrypoint=_render_worker,
                                     running_poll_interval=0.1,
                                     pending_wait_duration=0.1)
    _get_task_manager().submit(render_task, envcls(wait=wait,
                                                   data_idxs=data_idxs))


def _render_worker(*, task_env):
    """Compute a word cloud for the given data points, updating the texture. Show the window when done.

    Worker.

    This handles also updating the GUI, to indicate that the word cloud is being updated,
    as well as resetting those notifications when done.

    `task_env`: Handled by `update`. Importantly, contains the `cancelled` flag for the task.
                Also contains `data_idxs`, specifying which entries to render the word cloud for.
    """
    global _last_dataset_addr
    global _last_data_idxs
    global _last_render_key
    global _last_background
    global _drawn_side

    logger.debug(f"_render_worker: {task_env.task_name}: Word cloud update task running.")
    try:
        assert task_env is not None
        if task_env.cancelled:
            logger.debug(f"_render_worker: {task_env.task_name}: Word cloud update task cancelled (before starting).")
            return

        data_idxs = task_env.data_idxs
        ds = app_state.dataset  # capture once; a concurrent `open_file` may atomically swap `app_state.dataset` mid-run — keep one consistent view
        side = _shown_side()
        image = _get_image()

        if ds is None:
            logger.debug(f"_render_worker: {task_env.task_name}: No dataset loaded. Clearing texture.")
            _data_box << None
        else:
            mode = _effective_mode(ds)
            _sync_mode_control(ds)
            # The same cloud as last time: draw it again only if the window's size changed, without laying it out.
            if id(ds) == _last_dataset_addr and set(data_idxs) == _last_data_idxs and _render_key(ds) == _last_render_key:
                wc = unbox(_data_box)
                if wc is not None and colorscale.get_figure_background() != _last_background:
                    logger.debug(f"_render_worker: {task_env.task_name}: Same cloud on a new background, recoloured.")
                    wc.background_color = colorscale.figure_background_color()
                    wc.recolor(color_func=_color_func())
                    _last_background = colorscale.get_figure_background()
                    image.show(_draw(wc, side))
                    _drawn_side = side
                elif side != _drawn_side:
                    logger.debug(f"_render_worker: {task_env.task_name}: Same cloud, drawn again at {side} px.")
                    image.show(_draw(unbox(_data_box), side))
                    _drawn_side = side
                dpg.show_item("word_cloud_window")
                return

            if not len(data_idxs):  # no selected data points?
                logger.debug(f"_render_worker: {task_env.task_name}: No data points selected. Clearing texture.")
                _data_box << None
            else:
                dpg.set_item_label("word_cloud_window", "Word cloud [updating]")
                dpg.set_item_label("word_cloud_button", fa.ICON_CLOUD_BOLT)
                app_state.word_cloud_tooltip.text = "Generating word cloud, just for you. Please wait. [F10]"
                gui_animation.flash_button(button="word_cloud_button",  # tag
                                           duration=gui_config.acknowledgment_duration)  # the tooltip is handled manually, so it is not flashed along

                # Combine the keyword counts of the specified items: in phrase mode, how many of them hold each
                # phrase, nested phrases counting once as in the cluster labels; in word mode, each word's count;
                # in theme mode, how many of them are in the clusters having each theme.
                logger.debug(f"_render_worker: {task_env.task_name}: Collecting {mode} for selected data points.")
                keywords = collections.defaultdict(lambda: 0)
                record_terms = []
                cluster_sizes = collections.Counter()
                for data_idx in data_idxs:
                    if task_env.cancelled:
                        logger.debug(f"_render_worker: {task_env.task_name}: Word cloud update task cancelled (while collecting keywords).")
                        return
                    entry = ds.sorted_entries[data_idx]
                    if mode == "phrases":
                        record_terms.append(set(getattr(entry, "keyphrases", ())))
                    elif mode == "themes":
                        cluster_sizes[entry.cluster_id] += 1  # the importer's cluster, which the themes describe
                    else:
                        for kw, count in entry.keywords.items():
                            keywords[kw] += count
                if mode == "phrases":
                    display = ds.file_content.keyphrase_display
                    for term, count in keyphrases.top_terms(record_terms, gui_config.word_cloud_max_phrases):
                        keywords[display.get(term, term)] += count
                elif mode == "themes":
                    keywords.update(_theme_weights(ds.file_content.cluster_llm_keywords, cluster_sizes,
                                                   keep_corpus_wide=themes_keep_corpus_wide))
                else:  # words: the importer counts each form apart, so a plural and its singular, and a British and
                    # an American spelling, meet here
                    keywords = keyphrases.fold_spellings(keyphrases.fold_plurals(keywords))

                if not keywords:  # `generate_from_frequencies` raises on nothing; a selection can hold no words at all
                    logger.debug(f"_render_worker: {task_env.task_name}: Nothing to draw for this selection. Clearing texture.")
                    _data_box << None
                else:
                    logger.debug(f"_render_worker: {task_env.task_name}: Laying out the word cloud.")
                    layout_size = gui_config.word_cloud_layout_size
                    wc = WordCloud(width=layout_size,
                                   height=layout_size,
                                   background_color=colorscale.figure_background_color(),
                                   color_func=_color_func(),
                                   max_words=1000)
                    wc.generate_from_frequencies(keywords)
                    _data_box << wc

        logger.debug(f"_render_worker: {task_env.task_name}: Drawing at {side} px. Showing word cloud window.")
        image.show(_draw(unbox(_data_box), side))
        _drawn_side = side
        dpg.show_item("word_cloud_window")
        image.measure_margins()

        _last_dataset_addr = id(ds)  # Conserve RAM by not storing the actual dataset object, but only its memory address. If this changes, it means that the dataset has changed.
        _last_data_idxs = set(data_idxs)
        _last_render_key = _render_key(ds) if ds is not None else None
        _last_background = colorscale.get_figure_background()

        logger.debug(f"_render_worker: {task_env.task_name}: Word cloud update task completed.")

    finally:
        dpg.set_item_label("word_cloud_window", "Word cloud")  # TODO: DRY duplicate definitions for labels
        dpg.set_item_label("word_cloud_button", fa.ICON_CLOUD)
        app_state.word_cloud_tooltip.text = "Toggle word cloud window [F10]"  # TODO: DRY duplicate definitions for labels


def _colormap_for_background():
    """`gui_config.word_cloud_colormap`, cut to the part that shows against the figures' background."""
    first, last = colorscale.colormap_range_for(colorscale.figure_background_color())
    full = matplotlib.colormaps[gui_config.word_cloud_colormap]
    return matplotlib.colors.ListedColormap(full(np.linspace(first, last, 256)), name=f"{full.name}_cut")


def _color_func():
    """A `WordCloud` colour function: each word at a place on `_colormap_for_background` that its spelling decides.

    Stable, so that a recolour for a new background keeps each word's place on the colormap, moving only the range.
    """
    # `wordcloud`'s own colormap colouring draws a random place per word, so a recolour would shuffle the colours.
    cmap = _colormap_for_background()

    def color(word, **kwargs) -> str:
        r, g, b, _ = cmap(zlib.crc32(word.encode("utf-8")) / 2**32)
        return f"rgb({int(255 * r)}, {int(255 * g)}, {int(255 * b)})"
    return color


def toggle_window():
    """Show/hide the word cloud window.

    Will update the word cloud first if necessary.
    """
    if dpg.is_item_visible("word_cloud_window"):
        dpg.hide_item("word_cloud_window")
    else:
        update(unbox(app_state.selection_data_idxs_box))  # will show the window when done


# --------------------------------------------------------------------------------
# Saving

def handle_key(key, ctrl_pressed: bool, shift_pressed: bool) -> bool:
    """Act on `key` if this window binds it. Returns whether it did.

    The bindings live here, beside the window they act on, and the app asks each of its non-modal windows
    in turn. Returning whether the key was taken is what lets a key this window does not bind carry on to
    whoever does — the app itself, or another window that is also open.
    """
    if ctrl_pressed and shift_pressed and key == dpg.mvKey_S:
        cycle_export_size()
        return True
    if ctrl_pressed and shift_pressed and key == dpg.mvKey_O:
        app_state.word_cloud_folder_button.open()
        return True
    if ctrl_pressed and key == dpg.mvKey_S:
        show_save_dialog()
        return True
    return False


def show_save_dialog():
    """Show the "save word cloud" file dialog, to ask the user for a filename to save the word cloud image as."""
    logger.debug("show_save_dialog: Showing save word cloud dialog.")
    app_state.filedialog_save.show_file_dialog()
    app_state.enter_modal_mode()
    logger.debug("show_save_dialog: Done.")


def save_callback(selected_files):
    """Callback that fires when the "save word cloud" dialog closes.

    Wired up when the save-word-cloud FileDialog is created (in `app.py`'s `initialize_filedialogs`).
    """
    logger.debug("save_callback: Save word cloud dialog callback triggered.")
    if len(selected_files) > 1:  # Should not happen, since `multi_selection=False`.
        raise ValueError(f"Expected at most one selected file, got {len(selected_files)}.")
    app_state.exit_modal_mode()
    if selected_files:
        selected_file = selected_files[0]
        logger.debug(f"save_callback: User selected the file '{selected_file}'.")
        save_to_file(selected_file)  # Overwrite confirmation is handled on the file dialog side; if we get here, the user has allowed the overwrite.
    else:
        logger.debug("save_callback: Cancelled.")


def save_to_file(filename):
    """Save the word cloud image to a file in the background, and say in the GUI whether it worked: the save button
    flashes green once the file is written, red if it could not be.

    This is called *after* the "save word cloud" dialog closes.
    """
    logger.debug(f"save_to_file: Dispatching a save to '{filename}'.")
    size = get_export_size()

    def acknowledge(message: str, *, ok: bool) -> None:
        gui_animation.flash_button(button="word_cloud_save_button", message=message,  # tag
                                   duration=gui_config.acknowledgment_duration,
                                   tooltip="word_cloud_save_tooltip", text="word_cloud_save_tooltip_text", ok=ok)  # tag

    def write_task():
        maybe_wc = unbox(_data_box)
        if maybe_wc is None:
            logger.warning(f"save_to_file.write_task: no word cloud to save, so nothing saved to '{filename}'.")
            acknowledge("Nothing to save", ok=False)
            return
        logger.debug(f"save_to_file.write_task: Saving word cloud image to '{filename}', at {size} px.")
        scaled = copy.copy(maybe_wc)  # its own scale, as for drawing in the window
        scaled.scale = size / gui_config.word_cloud_layout_size
        try:  # the executor keeps a task's exception to itself, so a failed save would go unreported
            scaled.to_file(filename)
        except Exception as exc:
            logger.error(f"save_to_file.write_task: could not save to '{filename}': {type(exc)}: {exc}")
            acknowledge(f"Could not write '{filename}'", ok=False)
            return
        logger.debug("save_to_file.write_task: Done.")
        app_state.word_cloud_folder_button.set_file(filename)  # the folder button beside the save opens this one's folder
        acknowledge(f"Saved to '{filename}'!", ok=True)
    app_state.bg.submit(write_task)  # just add it manually to the thread pool executor; we don't need any fancy management here.


def is_save_dialog_visible():
    """Return whether the "save word cloud" dialog is open.

    We have this abstraction (not just `dpg.is_item_visible`) because the dialog might not exist yet.
    """
    if app_state.filedialog_save is None:
        return False
    return app_state.filedialog_save.is_visible()


def clear_tasks(wait=False):
    """Cancel any pending word cloud render tasks. Called at app shutdown and on dataset reload."""
    if _task_manager is not None:
        _task_manager.clear(wait=wait)
