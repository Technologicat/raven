"""Unit tests for raven.visualizer.word_cloud.

Three kinds of decision live here, and none of them needs a rendered window:

  - **when not to render.** The window is usually hidden and the selection usually has not moved, so the
    module has two guards -- `only_if_visible` at submission, and a "same dataset, same selection" check
    inside the worker -- that between them are what keep toggling the window cheap.
  - **what goes into the cloud.** Keyword counts are summed across the selected entries, which is the one
    piece of data handling in the module.
  - **what happens when the render does not finish.** A cancelled task must leave the cache saying the
    texture is stale, and the toolbar must go back to saying "Toggle word cloud window" whatever happened.

As in `test_selection.py`, DPG is a recording stand-in rather than a context: the module's calls are
commands (`show_item`, `set_value`, `set_item_label`) plus one query it is asked to answer
(`is_item_visible`), so what a test can assert is what the module told the GUI to do. `WordCloud` itself
is stubbed -- generating a real one is the expensive thing the guards exist to avoid, and its output is
the library's business rather than Raven's.
"""

import numpy as np

import pytest

word_cloud = pytest.importorskip("raven.visualizer.word_cloud")

from unpythonic import box, unbox  # noqa: E402 -- after importorskip by design
from unpythonic.env import env  # noqa: E402 -- ditto

from raven.visualizer import colorscale  # noqa: E402 -- ditto
from raven.visualizer import config as visualizer_config  # noqa: E402 -- ditto
from raven.visualizer.app_state import app_state  # noqa: E402 -- ditto

gui_config = visualizer_config.gui_config

WINDOW = "word_cloud_window"  # tag
class FakeImage:
    """Stands in for the window's `ResizableImage`, recording the images it was asked to show."""

    def __init__(self):
        self.shown = []  # (image, display_size), in call order
        self.margins_known = False
        self.display_size = word_cloud.DEFAULT_SIZE

    def available_size(self):
        return word_cloud.DEFAULT_SIZE

    def show(self, image, *, display_size=None):
        self.shown.append((np.array(image), display_size))

    def set_display_size(self, display_size):
        self.display_size = display_size

    def measure_margins(self):
        pass
BUTTON = "word_cloud_button"  # tag


class RecordingDPG:
    """Stands in for `dearpygui.dearpygui`, recording what `word_cloud` does to the GUI.

    `visible` and `existing` are the GUI state the module reads back, so they are what a test sets up.
    """

    def __init__(self, real_dpg):
        self._real_dpg = real_dpg
        self.visible = {}  # tag -> bool
        self.shown = []  # tags, in call order
        self.hidden = []  # tags, in call order
        self.labels = {}  # tag -> label, as last set
        self.values = {}  # tag -> value, as last set
        self.existing = set()  # tags that `does_item_exist` reports
        self.configured = {}  # tag -> {option: value}, as last configured

    def __getattr__(self, name):
        return getattr(self._real_dpg, name)

    def does_item_exist(self, tag):
        return tag in self.existing

    def configure_item(self, tag, **options):
        self.configured.setdefault(tag, {}).update(options)

    def is_item_visible(self, tag):
        return self.visible.get(tag, False)

    def show_item(self, tag):
        self.shown.append(tag)
        self.visible[tag] = True

    def hide_item(self, tag):
        self.hidden.append(tag)
        self.visible[tag] = False

    def set_item_label(self, tag, label):
        self.labels[tag] = label

    def set_value(self, tag, value):
        self.values[tag] = value


class FakeWordCloud:
    """Stands in for `wordcloud.WordCloud`, recording the frequencies it was asked to render."""
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.frequencies = None
        self.saved_to = None
        FakeWordCloud.instances.append(self)

    def generate_from_frequencies(self, frequencies):
        self.frequencies = dict(frequencies)
        self.background_color = self.kwargs.get("background_color")
        self.recolored = 0

    def recolor(self, **kwargs):
        self.recolored += 1

    def to_array(self):
        # The shape the worker expects: [h, w, 3], 0..255. A flat mid-grey, so an assertion can tell a
        # rendered texture from a cleared one.
        side = round(self.kwargs["width"] * getattr(self, "scale", 1))
        return np.full([side, side, 3], 128, dtype=np.uint8)

    def to_file(self, filename):
        self.saved_to = filename
        self.saved_at_scale = getattr(self, "scale", 1)


def make_entry(**keywords):
    return env(keywords=keywords)


@pytest.fixture
def gui(monkeypatch):
    """A Visualizer whose word cloud has never been rendered, with the GUI replaced by recorders."""
    fake_dpg = RecordingDPG(word_cloud.dpg)
    monkeypatch.setattr(word_cloud, "dpg", fake_dpg)

    FakeWordCloud.instances = []
    monkeypatch.setattr(word_cloud, "WordCloud", FakeWordCloud)
    monkeypatch.setattr(word_cloud.gui_animation, "flash_button", lambda **kwargs: None)

    # The render cache is module-local and outlives a test, so every test starts with it cold.
    monkeypatch.setattr(word_cloud, "_last_dataset_addr", None)
    monkeypatch.setattr(word_cloud, "_last_data_idxs", set())
    image = FakeImage()
    monkeypatch.setattr(word_cloud, "_image", image)
    monkeypatch.setattr(word_cloud, "_export_size_box", box(1024))
    monkeypatch.setattr(word_cloud, "_drawn_side", None)
    monkeypatch.setattr(word_cloud, "_data_box", box(None))
    monkeypatch.setattr(word_cloud, "_mode_box", box("phrases"))
    monkeypatch.setattr(word_cloud, "_last_render_key", None)
    monkeypatch.setattr(word_cloud, "_last_background", None)
    monkeypatch.setattr(word_cloud, "themes_keep_corpus_wide", False)

    dataset = env(sorted_entries=[make_entry(laser=3, ablation=1),
                                  make_entry(laser=2, welding=5),
                                  make_entry(photocatalysis=7)])
    monkeypatch.setattr(app_state, "dataset", dataset, raising=False)
    monkeypatch.setattr(app_state, "word_cloud_tooltip", env(text=""), raising=False)
    saved_files = []  # what the folder button beside the save was told
    monkeypatch.setattr(app_state, "word_cloud_folder_button", env(set_file=saved_files.append), raising=False)

    return env(dpg=fake_dpg, dataset=dataset, image=image, saved_files=saved_files)


def render(data_idxs, *, cancelled=False, cancel_after=None):
    """Run the render worker directly, standing in for the task manager that normally would.

    `cancel_after`: cancel once this many entries have been visited, for the mid-render case.
    """
    counter = [0]

    class TaskEnv:
        task_name = "test_render"
        data_idxs = None

        @property
        def cancelled(self):
            if cancelled:
                return True
            if cancel_after is None:
                return False
            hit = counter[0] >= cancel_after
            counter[0] += 1
            return hit

    task_env = TaskEnv()
    task_env.data_idxs = data_idxs
    word_cloud._render_worker(task_env=task_env)
    return task_env


def texture_is_blank(gui):
    """Whether the last image shown was the cleared (black) one."""
    uploaded = gui.image.shown[-1][0]
    return bool(np.all(uploaded.reshape([-1, 4])[:, :3] == 0.0))


# --------------------------------------------------------------------------------
# When not to render: the submission guard

@pytest.fixture
def submissions(monkeypatch):
    """Replaces the render task manager, so a test can ask whether a render was submitted at all."""
    submitted = []

    class FakeTaskManager:
        def submit(self, task, task_env):
            submitted.append((task, task_env))

    monkeypatch.setattr(word_cloud, "_get_task_manager", FakeTaskManager)
    return submitted


class TestWhenNotToRenderTheSubmissionGuard:
    def test_a_hidden_window_is_not_rendered_into_when_the_selection_changes(self, gui, submissions):
        # This is the common case by a wide margin: the word cloud is off, and every selection change would
        # otherwise pay for a render nobody is looking at.
        gui.dpg.visible[WINDOW] = False
        word_cloud.update([0, 1], only_if_visible=True)
        assert submissions == []

    def test_a_visible_window_is_rendered_into_when_the_selection_changes(self, gui, submissions):
        # Negative control for the test above: with the window up, the same call does submit -- so the guard
        # is reading the window's visibility rather than declining always.
        gui.dpg.visible[WINDOW] = True
        word_cloud.update([0, 1], only_if_visible=True)
        assert len(submissions) == 1

    def test_an_explicit_request_renders_even_into_a_hidden_window(self, gui, submissions):
        # Opening the window is exactly the case where it is not visible yet and a render is wanted.
        gui.dpg.visible[WINDOW] = False
        word_cloud.update([0, 1])
        assert len(submissions) == 1

    def test_the_submitted_task_carries_the_selection_and_the_wait_flag(self, gui, submissions):
        gui.dpg.visible[WINDOW] = False
        word_cloud.update([0, 1], wait=True)
        _, task_env = submissions[0]
        assert list(task_env.data_idxs) == [0, 1]
        assert task_env.wait is True


# --------------------------------------------------------------------------------
# When not to render: the worker's cache

class TestWhenNotToRenderTheWorkerSCache:
    def test_the_same_selection_twice_is_rendered_once(self, gui):
        render([0, 1])
        assert len(FakeWordCloud.instances) == 1
        render([0, 1])
        assert len(FakeWordCloud.instances) == 1, "an unchanged selection should be shown, not recomputed"
        assert gui.dpg.shown.count(WINDOW) == 2, "...and shown both times, since that is what a toggle asks for"

    def test_a_changed_selection_is_rendered_again(self, gui):
        # Negative control for the test above: it would pass against a worker that renders only once ever.
        render([0, 1])
        render([0, 2])
        assert len(FakeWordCloud.instances) == 2

    def test_reordering_the_same_selection_is_not_a_change(self, gui):
        # The selection arrives as an index array whose order is not meaningful -- the combine modes in
        # `selection` go through Python sets -- so the cache compares sets.
        render([0, 1])
        render([1, 0])
        assert len(FakeWordCloud.instances) == 1

    def test_a_new_dataset_with_the_same_selection_is_rendered_again(self, gui, monkeypatch):
        # Indices mean different items after a file is opened, so the identity of the dataset is half of the
        # cache key. Same indices, different data, and the cloud on screen would otherwise be the old one.
        render([0, 1])
        monkeypatch.setattr(app_state, "dataset",
                            env(sorted_entries=[make_entry(entirely=1), make_entry(different=1)]),
                            raising=False)
        render([0, 1])
        assert len(FakeWordCloud.instances) == 2


# --------------------------------------------------------------------------------
# What goes into the cloud

class TestWhatGoesIntoTheCloud:
    def test_keyword_counts_are_summed_across_the_selected_entries(self, gui):
        render([0, 1])
        assert FakeWordCloud.instances[0].frequencies == {"laser": 5, "ablation": 1, "welding": 5}

    def test_unselected_entries_contribute_nothing(self, gui):
        # Negative control for the test above, which selects two of three: the third entry's keyword must be
        # absent, or the sum says nothing about which entries were read.
        render([0, 1])
        assert "photocatalysis" not in FakeWordCloud.instances[0].frequencies

    def test_an_empty_selection_clears_the_cloud_rather_than_rendering_one(self, gui):
        render([])
        assert FakeWordCloud.instances == [], "there is nothing to render, and an empty cloud raises"
        assert texture_is_blank(gui)
        assert WINDOW in gui.dpg.shown

    def test_with_no_dataset_loaded_the_cloud_is_cleared(self, gui, monkeypatch):
        monkeypatch.setattr(app_state, "dataset", None, raising=False)
        render([0, 1])
        assert FakeWordCloud.instances == []
        assert texture_is_blank(gui)

    def test_a_rendered_cloud_reaches_the_texture(self, gui):
        # Negative control for the two above: a worker that cleared the texture unconditionally would satisfy
        # both of them.
        render([0, 1])
        assert not texture_is_blank(gui)

    def test_a_british_and_an_american_spelling_count_as_one_word(self, gui):
        gui.dataset.sorted_entries[:] = [make_entry(behaviour=2, programme=1), make_entry(behavior=5, program=1)]
        render([0, 1])
        assert FakeWordCloud.instances[0].frequencies == {"behavior": 7, "programme": 2}

    def test_a_plural_counts_with_its_singular(self, gui):
        gui.dataset.sorted_entries[:] = [make_entry(schools=2, curricula=1), make_entry(school=5, curriculum=3)]
        render([0, 1])
        assert FakeWordCloud.instances[0].frequencies == {"school": 7, "curriculum": 4}

    def test_a_spelling_with_no_other_in_the_selection_is_kept_as_it_is(self, gui):
        # Negative control for the test above: the fold must not rewrite a word just because a rule matches it.
        gui.dataset.sorted_entries[:] = [make_entry(behaviour=2), make_entry(behavior=5)]
        render([0])
        assert FakeWordCloud.instances[0].frequencies == {"behaviour": 2}

    def test_the_rendered_cloud_is_kept_for_saving(self, gui):
        # `save_to_file` writes whatever was last rendered, so the worker has to leave it somewhere.
        render([0, 1])
        assert unbox(word_cloud._data_box) is FakeWordCloud.instances[0]


# --------------------------------------------------------------------------------
# When the render does not finish

class TestWhenTheRenderDoesNotFinish:
    def test_a_task_cancelled_before_starting_touches_nothing(self, gui):
        render([0, 1], cancelled=True)
        assert FakeWordCloud.instances == []
        assert not gui.image.shown
        assert WINDOW not in gui.dpg.shown

    def test_a_task_cancelled_partway_leaves_the_cache_cold(self, gui):
        # The cache says "the texture already shows this selection", so a run that did not get as far as
        # updating the texture must not claim it did -- otherwise the next request for the same selection is
        # answered by showing a window with the *previous* cloud in it.
        render([0, 1], cancel_after=1)
        assert FakeWordCloud.instances == [], "cancelled while collecting keywords, before any rendering"
        render([0, 1])
        assert len(FakeWordCloud.instances) == 1, "the retry must actually render"

    def test_the_toolbar_is_restored_even_when_the_render_fails(self, gui, monkeypatch):
        # The button and its tooltip say "working" for the duration, and a raise on the way through would
        # otherwise leave them saying it forever.
        class ExplodingWordCloud(FakeWordCloud):
            def generate_from_frequencies(self, frequencies):
                raise RuntimeError("word cloud generation exploded")

        monkeypatch.setattr(word_cloud, "WordCloud", ExplodingWordCloud)
        with pytest.raises(RuntimeError):
            render([0, 1])
        assert gui.dpg.labels[WINDOW] == "Word cloud"
        assert app_state.word_cloud_tooltip.text == "Toggle word cloud window [F10]"


# --------------------------------------------------------------------------------
# The window toggle

class TestTheWindowToggle:
    def test_toggling_a_visible_window_hides_it_without_rendering(self, gui, submissions):
        gui.dpg.visible[WINDOW] = True
        word_cloud.toggle_window()
        assert gui.dpg.hidden == [WINDOW]
        assert submissions == [], "hiding is not a reason to compute anything"

    def test_toggling_a_hidden_window_renders_the_current_selection(self, gui, submissions, monkeypatch):
        # The window is shown by the worker when it finishes, so the toggle's job is to ask for the render.
        monkeypatch.setattr(app_state, "selection_data_idxs_box", box(np.array([0, 2])), raising=False)
        gui.dpg.visible[WINDOW] = False
        word_cloud.toggle_window()
        assert len(submissions) == 1
        _, task_env = submissions[0]
        assert list(task_env.data_idxs) == [0, 2]


# --------------------------------------------------------------------------------
# Saving

@pytest.fixture
def closing_the_dialog(monkeypatch):
    """Wires up what `save_callback` touches, and records both of the things it can do."""
    exited = []
    saved = []
    monkeypatch.setattr(app_state, "exit_modal_mode", lambda: exited.append(True), raising=False)
    monkeypatch.setattr(word_cloud, "save_to_file", lambda filename: saved.append(filename))
    return env(exited=exited, saved=saved)


class TestSaving:
    def test_showing_the_save_dialog_puts_the_app_into_modal_mode(self, gui, monkeypatch):
        # Entering modal mode is what takes the plotter's annotation tooltip off the screen and lifts the
        # info panel's keyboard mark, so the two go together: a dialog shown without it leaves a tooltip
        # floating over the dialog.
        shown = []
        monkeypatch.setattr(app_state, "filedialog_save",
                            env(show_file_dialog=lambda: shown.append("dialog")), raising=False)
        entered = []
        monkeypatch.setattr(app_state, "enter_modal_mode", lambda: entered.append(True), raising=False)
        word_cloud.show_save_dialog()
        assert shown == ["dialog"]
        assert entered == [True]

    def test_choosing_a_file_saves_to_it(self, closing_the_dialog):
        word_cloud.save_callback(["/tmp/cloud.png"])
        assert closing_the_dialog.saved == ["/tmp/cloud.png"]
        assert closing_the_dialog.exited == [True]

    def test_cancelling_the_dialog_saves_nothing_but_still_leaves_modal_mode(self, closing_the_dialog):
        # Negative control for the test above, and the case that matters: a cancel that forgot to leave modal
        # mode would lock the plot's input handlers out for the rest of the session.
        word_cloud.save_callback([])
        assert closing_the_dialog.saved == []
        assert closing_the_dialog.exited == [True]

    def test_more_than_one_file_is_refused(self, closing_the_dialog):
        # The dialog is built with `multi_selection=False`, so this cannot happen -- which is the reason it
        # raises rather than picking one: silently saving to whichever came first would hide the day the
        # dialog is rewired.
        with pytest.raises(ValueError):
            word_cloud.save_callback(["/tmp/a.png", "/tmp/b.png"])

    def test_saving_writes_the_cloud_that_was_last_rendered(self, gui, monkeypatch):
        render([0, 1])
        written = []
        monkeypatch.setattr(app_state, "bg", env(submit=lambda task: written.append(task())), raising=False)
        saved = []
        monkeypatch.setattr(FakeWordCloud, "to_file", lambda self, filename: saved.append((self, filename)))
        word_cloud.save_to_file("/tmp/cloud.png")
        (copy, filename), = saved
        assert filename == "/tmp/cloud.png"
        assert copy.kwargs is FakeWordCloud.instances[0].kwargs, "drawn from the layout last rendered"
        assert copy is not FakeWordCloud.instances[0], "a copy, so its scale cannot disturb a redraw"


# --------------------------------------------------------------------------------
# Odds and ends with a stated contract

class TestOddsAndEndsWithAStatedContract:
    def test_the_save_dialog_is_not_visible_before_it_exists(self, monkeypatch):
        # The hotkey that asks this fires from the first frame, before `initialize_filedialogs` has run.
        monkeypatch.setattr(app_state, "filedialog_save", None, raising=False)
        assert word_cloud.is_save_dialog_visible() is False

    def test_the_save_dialog_reports_its_own_visibility_once_it_exists(self, monkeypatch):
        # Negative control for the test above: the guard is about existence, not a hardcoded False.
        monkeypatch.setattr(app_state, "filedialog_save", env(is_visible=lambda: True), raising=False)
        assert word_cloud.is_save_dialog_visible() is True

    def test_clearing_tasks_before_anything_has_been_rendered_is_harmless(self, monkeypatch):
        # Shutdown runs this whether or not the word cloud was ever opened, and the task manager is created
        # lazily on the first render.
        monkeypatch.setattr(word_cloud, "_task_manager", None)
        word_cloud.clear_tasks()

    def test_clearing_tasks_reaches_the_task_manager_once_there_is_one(self, monkeypatch):
        # Negative control for the test above: the guard skips a missing manager rather than skipping always.
        cleared = []

        class FakeTaskManager:  # not an `env`: `clear` is one of its reserved names
            def clear(self, wait):
                cleared.append(wait)

        monkeypatch.setattr(word_cloud, "_task_manager", FakeTaskManager())
        word_cloud.clear_tasks(wait=True)
        assert cleared == [True]


# ---------------------------------------------------------------------------
# Tests: the window's own hotkeys
# ---------------------------------------------------------------------------

class TestHandleKey:
    """`handle_key` reports whether it acted, which is what lets the app offer a key to several windows.

    The app's non-modal windows can be on screen together, so it asks each of them in turn and stops at
    the first that takes the key. A handler that claimed everything, or that acted without saying so,
    would put the others' bindings out of reach — which is the defect this contract exists to prevent.
    """

    @staticmethod
    def calls(monkeypatch):
        """Record what `handle_key` reaches for, instead of opening a real dialog."""
        opened = []
        monkeypatch.setattr(word_cloud, "show_save_dialog", lambda: opened.append("save"))
        return opened

    def test_ctrl_s_saves_and_says_it_did(self, monkeypatch):
        opened = self.calls(monkeypatch)
        assert word_cloud.handle_key(word_cloud.dpg.mvKey_S, ctrl_pressed=True, shift_pressed=False) is True
        assert opened == ["save"]

    def test_a_key_it_does_not_bind_is_declined_untouched(self, monkeypatch):
        """Declining has to be silent as well as False: the next window is about to be offered this key."""
        opened = self.calls(monkeypatch)
        assert word_cloud.handle_key(word_cloud.dpg.mvKey_O, ctrl_pressed=True, shift_pressed=False) is False
        assert word_cloud.handle_key(word_cloud.dpg.mvKey_Return, ctrl_pressed=True, shift_pressed=False) is False
        assert opened == [], "it acted on a key it did not claim"

    def test_ctrl_shift_s_steps_the_save_size_and_does_not_save(self, monkeypatch):
        opened = self.calls(monkeypatch)
        monkeypatch.setattr(word_cloud, "_export_size_box", word_cloud.box(word_cloud.EXPORT_SIZES[0]))
        # No DPG context in this class, and a DPG call without one takes the process down rather than raising.
        monkeypatch.setattr(word_cloud.dpg, "does_item_exist", lambda tag: False)
        assert word_cloud.handle_key(word_cloud.dpg.mvKey_S, ctrl_pressed=True, shift_pressed=True) is True
        assert word_cloud.get_export_size() == word_cloud.EXPORT_SIZES[1]
        assert opened == [], "the shifted chord is its own key, not Ctrl+S"

    def test_ctrl_shift_o_opens_the_save_folder(self, monkeypatch):
        opened = self.calls(monkeypatch)
        monkeypatch.setattr(app_state, "word_cloud_folder_button", env(open=lambda: opened.append("folder")), raising=False)
        assert word_cloud.handle_key(word_cloud.dpg.mvKey_O, ctrl_pressed=True, shift_pressed=True) is True
        assert opened == ["folder"]

    def test_the_bare_key_is_not_enough(self, monkeypatch):
        """S alone belongs to whoever is typing, not to this window."""
        opened = self.calls(monkeypatch)
        assert word_cloud.handle_key(word_cloud.dpg.mvKey_S, ctrl_pressed=False, shift_pressed=False) is False
        assert opened == []


# --------------------------------------------------------------------------------
# Phrase mode

def make_phrase_entry(phrases, **keywords):
    return env(keywords=keywords, keyphrases=sorted(phrases))


@pytest.fixture
def phrase_gui(gui, monkeypatch):
    """The `gui` fixture, with a dataset that carries phrases."""
    dataset = env(sorted_entries=[make_phrase_entry({"large language model", "language model"}, model=2),
                                  make_phrase_entry({"large language model", "language model"}, model=1),
                                  make_phrase_entry({"self-regulated learning"}, learning=3)],
                  file_content=env(keyphrase_display={"self-regulated learning": "self-regulated learning",
                                                      "large language model": "large language model",
                                                      "language model": "language model"}))
    monkeypatch.setattr(app_state, "dataset", dataset, raising=False)
    monkeypatch.setattr(app_state, "selection_data_idxs_box", box(np.array([0, 1, 2])), raising=False)
    gui.dataset = dataset
    return gui


class TestPhraseMode:
    def test_phrases_are_counted_by_record_with_nested_ones_once(self, phrase_gui):
        render([0, 1, 2])
        assert FakeWordCloud.instances[0].frequencies == {"large language model": 2, "self-regulated learning": 1}

    def test_word_mode_sums_the_word_counts(self, phrase_gui):
        """Negative control for the test above: the same selection, in the other mode."""
        word_cloud._mode_box << "words"
        render([0, 1, 2])
        assert FakeWordCloud.instances[0].frequencies == {"model": 3, "learning": 3}

    def test_a_display_form_is_what_the_cloud_shows(self, phrase_gui):
        phrase_gui.dataset.file_content.keyphrase_display["self-regulated learning"] = "SRL"
        render([2])
        assert FakeWordCloud.instances[0].frequencies == {"SRL": 1}

    def test_a_dataset_without_phrases_draws_words_whatever_the_mode(self, gui):
        assert word_cloud.get_mode() == "phrases"
        render([0, 1])
        assert FakeWordCloud.instances[0].frequencies == {"laser": 5, "ablation": 1, "welding": 5}

    def test_changing_the_mode_renders_the_same_selection_again(self, phrase_gui):
        render([0, 1, 2])
        word_cloud._mode_box << "words"
        render([0, 1, 2])
        assert len(FakeWordCloud.instances) == 2, "the render cache must key on the mode too"

    def test_a_selection_with_nothing_to_draw_clears_the_cloud(self, phrase_gui):
        phrase_gui.dataset.sorted_entries.append(make_phrase_entry(set()))
        render([3])
        assert FakeWordCloud.instances == [], "an empty cloud raises in the generator"
        assert texture_is_blank(phrase_gui)


class TestTheModeControl:
    def test_set_mode_rejects_an_unknown_mode(self, phrase_gui):
        with pytest.raises(ValueError):
            word_cloud.set_mode("letters")

    def test_cycling_goes_through_the_modes_the_dataset_has(self, phrase_gui):
        word_cloud.cycle_mode()
        assert word_cloud.get_mode() == "words"
        word_cloud.cycle_mode()
        assert word_cloud.get_mode() == "phrases", "no themes in this dataset, so back round to phrases"

    def test_cycling_reaches_themes_where_the_dataset_has_them(self, theme_gui):
        modes = []
        for _ in range(3):
            word_cloud.cycle_mode()
            modes.append(word_cloud.get_mode())
        assert modes == ["words", "themes", "phrases"]

    def test_cycling_does_nothing_with_words_alone(self, gui, monkeypatch):
        monkeypatch.setattr(app_state, "selection_data_idxs_box", box(np.array([0])), raising=False)
        word_cloud.cycle_mode()
        assert word_cloud.get_mode() == "phrases"

    def test_the_control_offers_the_dataset_s_modes(self, theme_gui):
        theme_gui.dpg.existing.add("word_cloud_mode_radio")  # tag
        render([0])
        assert theme_gui.dpg.configured["word_cloud_mode_radio"]["items"] == ["Phrases", "Words", "Themes"]  # tag
        assert theme_gui.dpg.values["word_cloud_mode_radio"] == "Phrases"  # tag
        assert theme_gui.dpg.configured["word_cloud_mode_radio"]["enabled"] is True  # tag

    def test_the_control_is_disabled_and_shows_words_without_phrases_or_themes(self, gui):
        """Control for the test above: a dataset with words alone offers nothing to choose."""
        gui.dpg.existing.add("word_cloud_mode_radio")  # tag
        render([0])
        assert gui.dpg.configured["word_cloud_mode_radio"]["items"] == ["Words"]  # tag
        assert gui.dpg.values["word_cloud_mode_radio"] == "Words"  # tag
        assert gui.dpg.configured["word_cloud_mode_radio"]["enabled"] is False  # tag


@pytest.fixture
def theme_gui(phrase_gui, monkeypatch):
    """The `phrase_gui` fixture, its dataset keyworded with the LLM too: records 0 and 1 in cluster 0, 2 in cluster 1."""
    for entry, cluster_id in zip(phrase_gui.dataset.sorted_entries, (0, 0, 1)):
        entry.cluster_id = cluster_id
    phrase_gui.dataset.file_content.cluster_llm_keywords = [["Large language models", "Reasoning"],
                                                            ["large language models", "Self-regulated learning"]]
    return phrase_gui


def test_every_mode_can_be_saved_between_sessions():
    # `savedstate` cannot import this module, so it lists the modes itself; a mode missing there is reset on load.
    from raven.visualizer import savedstate
    assert savedstate.ALLOWED["word_cloud_mode"] == word_cloud.MODES


class TestThemeMode:
    def test_a_theme_weighs_the_selected_records_in_the_clusters_having_it(self, theme_gui, monkeypatch):
        monkeypatch.setattr(word_cloud, "themes_keep_corpus_wide", True)
        word_cloud._mode_box << "themes"
        render([0, 1, 2])
        assert FakeWordCloud.instances[0].frequencies == {"Large language models": 3, "Reasoning": 2,
                                                          "Self-regulated learning": 1}

    def test_by_default_a_theme_every_cluster_shares_is_left_out(self, theme_gui):
        """Control for the test above: the same selection, with the switch at its default."""
        word_cloud._mode_box << "themes"
        render([0, 1, 2])
        assert FakeWordCloud.instances[0].frequencies == {"Reasoning": 2, "Self-regulated learning": 1}

    def test_flipping_the_switch_renders_the_same_selection_again(self, theme_gui, monkeypatch):
        word_cloud._mode_box << "themes"
        render([0, 1, 2])
        monkeypatch.setattr(word_cloud, "themes_keep_corpus_wide", True)
        render([0, 1, 2])
        assert len(FakeWordCloud.instances) == 2, "the render cache must key on the switch too"

    def test_only_the_selection_counts(self, theme_gui, monkeypatch):
        monkeypatch.setattr(word_cloud, "themes_keep_corpus_wide", True)
        word_cloud._mode_box << "themes"
        render([2])
        assert FakeWordCloud.instances[0].frequencies == {"large language models": 1, "Self-regulated learning": 1}

    def test_misc_and_unknown_topics_add_nothing(self, theme_gui):
        theme_gui.dataset.sorted_entries[2].cluster_id = -1
        theme_gui.dataset.file_content.cluster_llm_keywords[0] = ["<unknown topic>"]
        word_cloud._mode_box << "themes"
        render([0, 2])
        assert FakeWordCloud.instances == [], "nothing to draw, which the generator refuses"

    def test_a_dataset_without_themes_draws_phrases_when_themes_are_chosen(self, phrase_gui):
        word_cloud._mode_box << "themes"
        render([0, 1, 2])
        assert FakeWordCloud.instances[0].frequencies == {"large language model": 2, "self-regulated learning": 1}


@pytest.mark.parametrize("background, ends", [("dark", (0.2, 1.0)), ("light", (0.0, 0.85))])
def test_the_colormap_is_cut_to_what_shows_against_the_background(monkeypatch, background, ends):
    import matplotlib
    monkeypatch.setattr(colorscale, "_figure_background", background)
    monkeypatch.setattr(word_cloud.gui_config, "colormap_ranges", {"dark": (0.2, 1.0), "light": (0.0, 0.85)})
    full = matplotlib.colormaps[word_cloud.gui_config.word_cloud_colormap]
    cut = word_cloud._colormap_for_background()
    assert np.allclose(cut(0.0), full(ends[0]), atol=0.01) and np.allclose(cut(1.0), full(ends[1]), atol=0.01)


class TestTheBackground:
    def test_a_new_background_recolours_the_cloud_without_laying_it_out_again(self, gui, monkeypatch):
        monkeypatch.setattr(colorscale, "_figure_background", "dark")
        render([0, 1])
        monkeypatch.setattr(colorscale, "_figure_background", "light")
        render([0, 1])
        assert len(FakeWordCloud.instances) == 1, "a new layout was made for a new background"
        wc = FakeWordCloud.instances[0]
        assert (wc.background_color, wc.recolored) == ("white", 1)

    def test_the_same_background_reuses_the_cloud_as_it_is(self, gui, monkeypatch):
        """Control for the test above: with nothing changed, the cache answers and nothing is recoloured."""
        monkeypatch.setattr(colorscale, "_figure_background", "dark")
        render([0, 1])
        render([0, 1])
        assert len(FakeWordCloud.instances) == 1 and FakeWordCloud.instances[0].recolored == 0

    def test_a_word_s_colour_depends_on_the_word_and_the_background_only(self, monkeypatch):
        words = ("health", "school", "education")
        monkeypatch.setattr(colorscale, "_figure_background", "dark")
        dark = [word_cloud._color_func()(w) for w in words]
        assert [word_cloud._color_func()(w) for w in words] == dark, "a word's colour changed between two calls"
        assert len(set(dark)) == len(words), "the words share a colour, so this fixture cannot tell them apart"
        monkeypatch.setattr(colorscale, "_figure_background", "light")
        light = [word_cloud._color_func()(w) for w in words]
        assert all(on_dark != on_light for on_dark, on_light in zip(dark, light)), "the colours did not move to the light background's range"


# --------------------------------------------------------------------------------
# The size

class TestTheSize:
    def test_the_cloud_is_laid_out_once_at_the_configured_size_and_drawn_at_the_window_s(self, gui):
        render([0, 1])
        wc = FakeWordCloud.instances[-1]
        layout = word_cloud.gui_config.word_cloud_layout_size
        assert (wc.kwargs["width"], wc.kwargs["height"]) == (layout, layout)
        shown = gui.image.shown[-1][0]
        assert shown.shape[:2] == (768, 768), "the largest square the window has room for"
        assert not texture_is_blank(gui)

    def test_a_new_window_size_draws_the_same_layout_again(self, gui, monkeypatch):
        render([0, 1])
        monkeypatch.setattr(gui.image, "available_size", lambda: (900, 500))
        render([0, 1])
        assert len(FakeWordCloud.instances) == 1, "not laid out again"
        assert gui.image.shown[-1][0].shape[:2] == (500, 500)
        render([0, 1])
        assert len(gui.image.shown) == 2, "control: the same size again draws nothing"

    def test_a_save_draws_the_layout_at_the_export_size(self, gui, monkeypatch):
        render([0, 1])
        word_cloud.set_export_size(2048)
        monkeypatch.setattr(word_cloud.app_state, "bg", env(submit=lambda f: f()), raising=False)
        drawn = []
        monkeypatch.setattr(FakeWordCloud, "to_file", lambda self, filename: drawn.append(self.scale))
        word_cloud.save_to_file("cloud.png")
        assert drawn == [2048 / word_cloud.gui_config.word_cloud_layout_size]

    def test_set_export_size_rejects_an_unknown_size(self, gui):
        with pytest.raises(ValueError):
            word_cloud.set_export_size(777)


class TestTheSaveAcknowledgment:
    """The save button says what happened, after it happened: green once the file is written, red if it was not."""

    @pytest.fixture
    def flashes(self, gui, monkeypatch):
        recorded = []
        def record(**kwargs):
            if kwargs["button"] == "word_cloud_save_button":  # tag  # rendering flashes the toolbar's button too
                recorded.append(kwargs)
        monkeypatch.setattr(word_cloud.gui_animation, "flash_button", record)
        monkeypatch.setattr(app_state, "bg", env(submit=lambda task: task()), raising=False)
        return recorded

    def test_a_written_file_flashes_green(self, gui, flashes):
        render([0, 1])
        word_cloud.save_to_file("/tmp/cloud.png")
        assert [f["ok"] for f in flashes] == [True]
        assert "Saved" in flashes[0]["message"]
        assert gui.saved_files == ["/tmp/cloud.png"], "the folder button opens where it was written"

    def test_a_failed_write_flashes_red_and_not_green(self, gui, flashes, monkeypatch):
        render([0, 1])

        def refuse(self, filename):
            raise PermissionError(13, "Permission denied", filename)
        monkeypatch.setattr(FakeWordCloud, "to_file", refuse)
        word_cloud.save_to_file("/root/cloud.png")
        assert [f["ok"] for f in flashes] == [False]
        assert "Could not write" in flashes[0]["message"]
        assert gui.saved_files == [], "nothing was written there, so the folder button is not pointed at it"

    def test_with_nothing_to_save_it_says_so_in_red(self, gui, flashes, monkeypatch):
        monkeypatch.setattr(word_cloud, "_data_box", box(None))
        word_cloud.save_to_file("/tmp/cloud.png")
        assert [f["ok"] for f in flashes] == [False]
