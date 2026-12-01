import logging
import re
import threading
import time
import traceback
from typing import List, Any, Callable, Iterable, Union, Tuple

import dearpygui.dearpygui as dpg

logger = logging.getLogger(__name__)

# `raven.common.gui.utils` is imported inside the two functions that need it rather than here, because it
# imports *this* module at module level and a top-level import back would be a cycle. It does so to hand
# the renderer its fonts: `setup_markdown` calls `set_font_registry`, `set_add_font_function` and
# `set_font`, which is how a size Raven has not loaded yet gets loaded on demand.

# The setup functions are re-exported from the submodules further down, so that a caller configures the
# renderer through the package it imported rather than having to know which module owns which setter.
__all__ = ["get_text_size", "shutdown", "restart",
           "CallInNextFrame", "WaitUntilShown", "CallWhenDPGStarted",

           "set_font_registry", "set_add_font_function", "set_font", "set_url_secondary_action",

           "wrap_text_entity", "MarkdownText", "predict_height_change",

           "add_text",
           "add_text_italic", "add_text_bold", "add_text_bold_italic"]


# How many frames to let pass while waiting for a font to reach the atlas. **Slack over a mechanism that
# should need one**: the load lands at a frame boundary. Chosen rather than measured, and the choice is
# nearly free — the case that actually bites is "no frame can ever arrive", and that exits on the first
# pass, so any value above one behaves the same unless the atlas genuinely lags.
#
# Deliberately its own number rather than shared with the settle-waits elsewhere in the constellation
# (`helpcard._PAGE_FIT_PASSES`, `tooltip._SETTLE_FRAMES`, `chat_controller._SCROLL_SETTLE_FRAMES`). Those
# count different things — column widths, autosize reporting, scroll position — and a shared constant would
# assert a sameness that is not there, letting a re-measurement of one silently move the rest.
_TEXT_SIZE_WAIT_FRAMES = 3


def get_text_size(text: str, *, wrap_width: float = -1.0, font: int | str = 0, **kwargs) -> list[float | int] | tuple[float | int, ...]:
    """Measure `text` in `font`, waiting for the font atlas if it cannot be measured yet.

    DPG answers `None`, or a zero size, while the font this text wants is not in the atlas — a font is
    loaded on first use at a given size, and reaches the atlas only between frames. So this waits for a
    frame, and raises `RuntimeError` where no frame can arrive rather than waiting for one that cannot.

    Two situations make the wait impossible, and both are ways of building Markdown too early:

      - **Called from the render loop thread**, app startup included, since that runs on the same thread
        before the loop begins. The thread that would produce the frame is the one waiting for it.
      - **No frame arrives within `_TEXT_SIZE_WAIT_S`** for any other reason.

    Hence the standing rule that a Raven app builds at most one piece of Markdown before its first frame:
    the first call loads the font, and the second one needs the atlas the first call has not yet reached.
    """
    strip_text = text.strip()

    def measured() -> list | tuple | None:
        size = dpg.get_text_size(text, wrap_width=wrap_width, font=font, **kwargs)
        if size is None or size[1] == 0:
            return None
        if size[0] == 0 and len(strip_text) != 0:
            return None
        return size

    size = measured()
    if size is not None:
        return size

    # Not measurable yet, so what this is waiting for is a frame — which is exactly what `split_frame` waits
    # for, including the two cases where waiting cannot work. Those are reported rather than waited out: an
    # unbounded retry here is indistinguishable from a wedged GPU or a slow model, and leaves nothing in the
    # log to bisect.
    from ...common.gui import utils as guiutils  # local import: see the note beside the imports
    excerpt = strip_text[:60] + ("..." if len(strip_text) > 60 else "")
    advice = ("Build wrapped Markdown from a frame callback or a background thread instead. Before the "
              "first frame, `wrap` is the part that cannot work: an unwrapped `add_text` never measures "
              "anything, so it is fine there and is how an app preloads the faces it will need.")
    def fail(reason: str) -> "RuntimeError":
        """Log `reason`, with the stack that reached here, and return the error to raise with it.

        Logged as well as raised because the commonest caller is `CallInNextFrame`'s worker, which catches
        whatever a render step raises and prints the traceback to *stdout*. An app started with `--log PATH`
        would otherwise have no record of this at all.

        `stack_info`, not `exc_info`: what a reader needs is which caller built wrapped Markdown too early,
        and that is the stack at this point. An exception that has been constructed but not yet raised
        carries no traceback of its own, and `logger.exception` reads the one being *handled*, of which
        there is none here.
        """
        message = f"DearPyGui_Markdown.get_text_size: cannot measure {excerpt!r}: {reason} {advice}"
        logger.error(message, stack_info=True)
        return RuntimeError(message)

    for _ in range(_TEXT_SIZE_WAIT_FRAMES):
        if not guiutils.split_frame(operation=f"DearPyGui_Markdown: measuring {excerpt!r} once its font is "
                                              "in the atlas",
                                    required=False):
            # Both cases are named here rather than left to `split_frame`'s own log line: several threads
            # write to that log, so "the line above" is not reliably the one meant.
            raise fail("the font is not in the atlas, and a font reaches it only between frames — but no "
                       "frame can arrive, either because this call is on the render loop thread (app "
                       "startup included, which runs on it before the loop begins) or because no render "
                       "loop is running.")
        size = measured()
        if size is not None:
            return size
    raise fail(f"the font has not reached the atlas after {_TEXT_SIZE_WAIT_FRAMES} frames.")


# Set by `shutdown`, and cleared only by `restart`, for a new context. Both worker threads below check it,
# because both otherwise sit in a poll loop that calls into DPG — and after `destroy_context` such a call is
# a *segfault* rather than an exception. So it must stay set for the rest of the old context's life, which
# is why clearing it is a separate call made for the new one rather than the last step of `shutdown`: work
# queued between `shutdown` and `destroy_context` would otherwise start a fresh worker against the context
# on its way out.
_stopping = threading.Event()

# Bumped by `restart`. Each worker remembers the generation it was started in and exits once that is no
# longer current, so a worker that outlived its `shutdown` cannot serve the next context. The case is real:
# in a context whose render loop never runs — every unmapped test context — `dpg.split_frame` waits
# forever, and a worker parked there cannot be joined.
_generation = 0


def _retired(generation: int) -> bool:
    return _stopping.is_set() or generation != _generation


# Pulsed when work is queued, so the idle wait is a wait rather than a poll — and so `shutdown` can end it
# immediately instead of leaving up to one sleep interval of exposure.
_work_ready = threading.Event()


def shutdown(timeout: float = 1.0) -> None:
    """Stop the renderer's worker threads. Call before `dpg.destroy_context()`.

    The renderer defers work to two daemon threads, both of which call into DPG. A daemon thread does not
    hold up interpreter exit, which is what makes this easy to skip — but it is also free to wake *during*
    teardown, and a DPG call against a destroyed context takes the process down with no traceback.

    `timeout`: seconds to wait for each worker to leave DPG. Waiting is the point: returning before they
               are out only moves the race. A worker already parked in `split_frame` is released by the
               render loop stopping, so this is short in practice.

    Idempotent, and safe where the renderer was never used — there may be no threads to stop.
    """
    _stopping.set()
    _work_ready.set()
    for thread in (CallInNextFrame.worker_thread, CallWhenDPGStarted.worker_thread):
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning(f"shutdown: {thread.name} did not stop within {timeout} s; it may still be "
                               "inside a DPG call, which `dpg.destroy_context()` would pull out from under it.")


def restart() -> None:
    """Undo `shutdown`, so the renderer works again in a new DPG context.

    Call after `dpg.create_context()` for the new context. `raven.common.gui.utils.setup_markdown` does, so
    an app or a test that goes through `bootup` needs nothing more.

    Idempotent, and a no-op while the workers are running normally. Otherwise, work queued for the old
    context is dropped, its widgets having gone with that context. That includes a worker that stood down on
    its own because no render loop was running: it is started again on next use.

    A worker from before the `shutdown` that is still running is logged and left behind. It is retired: it
    exits the next time it wakes, without touching DPG again.
    """
    global _generation
    live = [thread for thread in (CallInNextFrame.worker_thread, CallWhenDPGStarted.worker_thread)
            if thread is not None and thread.is_alive()]
    if live and not _stopping.is_set():
        return  # running normally: nothing to restart
    for thread in live:
        logger.warning(f"restart: {thread.name} is still running after `shutdown`, most likely waiting for a "
                       "frame that never came; retiring it.")
    _generation += 1
    _stopping.clear()
    _work_ready.clear()
    CallInNextFrame._reset()
    WaitUntilShown._reset()
    CallWhenDPGStarted._reset()


class CallInNextFrame:
    __started = False
    worker_thread = None
    now_frame_queue = []
    # Taken by `append` and by the worker's hand-off of the queue. Without it, work appended by another thread
    # between the worker copying the queue and clearing it is dropped unseen.
    _queue_lock = threading.Lock()

    def __new__(cls, func):
        def decorator(*args, **kwargs):
            cls.append(func, *args, **kwargs)

        return decorator

    @classmethod
    def _reset(cls):
        cls.__started = False
        cls.worker_thread = None
        with cls._queue_lock:
            cls.now_frame_queue.clear()

    @classmethod
    def append(cls, func, *args, **kwargs):
        if _stopping.is_set():
            # Tearing down. Queueing more work would queue calls into a context that is about to go away.
            return
        if cls.__started is False:
            cls.__started = True
            cls.worker_thread = threading.Thread(target=cls._worker, args=(_generation,), daemon=True,
                                                 name="DearPyGui_Markdown.CallInNextFrame")
            cls.worker_thread.start()
        with cls._queue_lock:
            cls.now_frame_queue.append([func, args, kwargs])
        _work_ready.set()

    @classmethod
    def _worker(cls, generation):
        while not _retired(generation):
            if len(cls.now_frame_queue) == 0 and not WaitUntilShown.is_waiting():
                # Waited on rather than slept through, so `shutdown` gets this thread out of the way at
                # once instead of after up to one interval.
                _work_ready.wait(0.015)
                _work_ready.clear()
                continue
            with cls._queue_lock:
                next_frame_queue = cls.now_frame_queue.copy()
                cls.now_frame_queue.clear()
            # A bare `dpg.split_frame()` *raises* where no render loop is running — before one starts, and
            # after one exits — and on this thread the exception escapes and takes the worker with it.
            from ...common.gui import utils as guiutils  # local import: see the note beside the imports
            if not guiutils.split_frame(operation="DearPyGui_Markdown: deferring render work to the next frame",
                                        required=False):
                # No render loop, so no next frame will ever come and this queue cannot be served. Stand
                # down rather than poll: the condition arises at teardown, and every further call into DPG
                # from here lands in a context that has been destroyed, which *segfaults* rather than
                # raising. A worker that retries is a worker that eventually crashes the app on exit.
                #
                # This is what used to happen by accident — the bare `dpg.split_frame` raised, the
                # exception escaped, and the thread died with a traceback. Same outcome, on purpose and
                # quietly, with `split_frame` naming the reason in the log.
                return
            if _retired(generation):  # the frame wait is where a retired worker is likely to have been
                return
            WaitUntilShown.release_shown()  # queues what the frame just rendered has revealed, for the next pass
            for func, args, kwargs in next_frame_queue:
                if _retired(generation):
                    # Teardown began while this thread was waiting for its frame. Every remaining call in
                    # the batch would land in a context on its way out, or already gone.
                    return
                try:
                    func(*args, **kwargs)
                except Exception:
                    traceback.print_exc()


class WaitUntilShown:
    """Deferred render work that needs its widget laid out, held until the widget is shown.

    A hidden widget is not laid out, so anything sized from it measures `[0, 0]` — decorations in particular.
    Work that finds its widget hidden is registered here under the widget's *blocker*, the first hidden item
    at or above it, and leaves the queue. Once per frame the worker asks each blocker, not each piece of work,
    whether it has been shown: a collapsed section holding many decorations costs one DPG call per frame.
    A shown blocker's work is queued again, and re-registers under a further blocker if there is one; a
    deleted blocker's work is dropped, its widgets having gone with it.

    Off screen is not hidden: an item scrolled out of view is laid out, and never waits here.
    """
    _lock = threading.Lock()
    _by_blocker = {}  # blocker (DPG ID) -> [(func, args, kwargs), ...]

    @classmethod
    def _reset(cls) -> None:
        with cls._lock:
            cls._by_blocker.clear()

    @classmethod
    def call_when_shown(cls, item, func, *args, **kwargs) -> None:
        """Call `func(*args, **kwargs)` on the worker once `item` (DPG tag or ID) is shown all the way up.

        If it is shown already, that is the next frame. If `item` is gone, never. Call from the worker, which is
        where the work that needs this runs.
        """
        from ...common.gui import utils as guiutils  # local import: see the note beside the imports
        with guiutils.nonexistent_ok() as nok:
            maybe_blocker = guiutils.find_hidden_ancestor(item)
        if nok.errored:
            return
        if maybe_blocker is None:  # shown all the way up
            CallInNextFrame.append(func, *args, **kwargs)
            return
        with cls._lock:
            cls._by_blocker.setdefault(maybe_blocker, []).append((func, args, kwargs))

    @classmethod
    def is_waiting(cls) -> bool:
        return bool(cls._by_blocker)

    @classmethod
    def release_shown(cls) -> None:
        """Queue the work of every blocker that has been shown, and drop that of every blocker that is gone."""
        from ...common.gui import utils as guiutils  # local import: see the note beside the imports
        with cls._lock:
            released = []
            for blocker in list(cls._by_blocker):
                with guiutils.nonexistent_ok() as nok:
                    still_hidden = not dpg.is_item_shown(blocker)
                if nok.errored:
                    cls._by_blocker.pop(blocker)
                elif not still_hidden:
                    released.extend(cls._by_blocker.pop(blocker))
        for func, args, kwargs in released:
            CallInNextFrame.append(func, *args, **kwargs)


class CallWhenDPGStarted:
    __thread = None
    worker_thread = None
    STARTUP_DONE = False
    functions_queue = []

    @classmethod
    def _reset(cls):
        cls.__thread = None
        cls.worker_thread = None
        cls.STARTUP_DONE = False
        cls.functions_queue = []  # the worker deletes it once served

    @classmethod
    def append(cls, func, *args, **kwargs):
        if _stopping.is_set():
            return
        if cls.__thread is None:
            cls.__thread = True
            cls.worker_thread = threading.Thread(target=cls._worker, args=(_generation,), daemon=True,
                                                 name="DearPyGui_Markdown.CallWhenDPGStarted")
            cls.worker_thread.start()
        if not cls.STARTUP_DONE:
            cls.functions_queue.append(
                [func, args, kwargs]
            )
            return
        try:
            func(*args, **kwargs)
        except Exception:
            traceback.print_exc()

    @classmethod
    def _worker(cls, generation):
        # `get_frame_count` is a DPG call, so this poll must stop the moment teardown begins: after
        # `destroy_context` it would be a call into freed memory.
        while dpg.get_frame_count() <= 1:
            if _retired(generation):
                return
            time.sleep(0.01)
        if _retired(generation):
            return
        # Same reasoning as in `CallInNextFrame._worker`: a bare `dpg.split_frame()` raises where no render
        # loop is running, and the exception would kill this thread rather than delay it. Standing down
        # leaves `STARTUP_DONE` unset, which is the safe state — callers then queue their work instead of
        # rendering it, and nothing here touches DPG again.
        from ...common.gui import utils as guiutils  # local import: see the note beside the imports
        if not guiutils.split_frame(operation="DearPyGui_Markdown: waiting for the GUI to start",
                                    required=False):
            return
        if _retired(generation):
            return
        cls.STARTUP_DONE = True
        for func, args, kwargs in cls.functions_queue:
            try:
                func(*args, **kwargs)
            except Exception:
                traceback.print_exc()
        del cls.functions_queue


from . import font_attributes
from . import line_attributes
from . import parser
from . import text_attributes
from . import text_entities
from .attribute_types import set_font_registry, set_add_font_function
from .font_attributes import set_font
from .text_attributes import set_url_secondary_action


def _highlight_entities(clear_text: str,
                        highlight: Iterable[re.Pattern | None],
                        color: str | list | tuple,
                        bold: bool) -> list[parser.MessageEntity]:
    """Entities marking every match of the regexes in `highlight` in `clear_text`, the text as displayed.

    Offsets are plain string indices, which is what `parser.parse`'s offsets are too.

    Matches may overlap, whether of different regexes or of one: a search's fragments arrive as one
    alternation, and for the query "photo otoca", "photocatalytic" holds "photo" at 0-5 and "otoca" at 2-7,
    which a scan resuming where its last match ended would not find. So each scan resumes one character past
    where its match began. Each match gets its own entities, and a segment covered twice is still rendered
    once: `AttributeController` keeps one `Bold`, and both highlights carry the same colour.
    """
    entities = []
    for maybe_regex in highlight:
        if maybe_regex is None:
            continue
        position = 0
        while (match := maybe_regex.search(clear_text, position)) is not None:
            position = match.start() + 1
            start, end = match.span()
            if end <= start:  # an empty match highlights nothing, and a zero-length entity breaks segmenting
                continue
            entities.append(parser.MessageEntityHighlight(offset=start, length=end - start, color=color))
            if bold:
                entities.append(parser.MessageEntityBold(offset=start, length=end - start))
    return entities


def wrap_text_entity(text: text_entities.StrEntity | text_entities.TextEntity, width: int | float = -1) -> text_entities.LineEntity:
    def get_width(str_entity: text_entities.StrEntity | text_entities.TextEntity) -> int | float:
        return text_entities.LineEntity.get_width(str_entity)

    def to_words(str_entity: text_entities.StrEntity | text_entities.TextEntity) -> list[text_entities.StrEntity | text_entities.TextEntity]:
        words_list = []
        word = None
        chars = str_entity.chars()
        for char in chars:
            if str(char) == " ":
                if word is not None:
                    words_list.append(word)
                words_list.append(char)
                word = None
            else:
                if word is None:
                    word = char
                else:
                    word = word + char
        if word is not None:
            words_list.append(word)
        return words_list

    print_text = text_entities.LineEntity()
    paragraphs_list = text.split('\n')
    if width < 0:
        for paragraph in paragraphs_list:
            print_text.append(paragraph)
        return print_text

    for paragraph in paragraphs_list:
        sentence = text_entities.StrEntity('')
        if len(paragraph) == 0:
            print_text.append(paragraph)
            continue

        words_list = to_words(paragraph)
        for word in words_list:
            sentence_with_next_word = sentence + word
            if get_width(sentence_with_next_word) <= width:
                sentence = sentence_with_next_word
                continue
            if len(sentence) != 0:
                print_text.append(sentence)
                if get_width(word) <= width:
                    sentence = word
                    continue

            sentence = text_entities.StrEntity('')
            for i, char in enumerate(word.chars()):
                sentence_with_next_char = sentence + char
                if get_width(sentence_with_next_char) <= width:
                    sentence = sentence_with_next_char
                else:
                    if len(sentence) > 0:
                        print_text.append(sentence)
                    sentence = char
        print_text.append(sentence)

    return print_text


class _ConvertedMessageEntity:
    # Colour for a list marker, resolved once by `MarkdownText` and handed to every `List` this entity
    # mints. It has to live here rather than on the object, because `object` below is a property that
    # constructs a *new* attribute instance on every access - one per segment the list spans.
    marker_color: list[int, int, int, int] | None = None

    def __init__(self, entity: parser.MessageEntity):
        self.entity = entity
        self.offset = entity.offset
        match type(self.entity):
            case parser.MessageEntitySeparator:
                self.end = self.offset
            case _:
                self.end = self.offset + entity.length

    @property
    def object(self):
        match type(self.entity):
            case parser.MessageEntityBold:
                return font_attributes.Bold
            case parser.MessageEntityItalic:
                return font_attributes.Italic
            case parser.MessageEntityUnderline:
                return text_attributes.Underline
            case parser.MessageEntityStrike:
                return text_attributes.Strike
            case parser.MessageEntityCode:
                return text_attributes.Code
            case parser.MessageEntityPre:
                return text_attributes.Pre(attribute_connector=self.entity.attribute_connector)
            case parser.MessageEntityTextUrl:
                return text_attributes.Url(self.entity.url,
                                           attribute_connector=self.entity.attribute_connector)
            case parser.MessageEntityFont:
                return font_attributes.Font(self.entity.color,
                                            self.entity.size)
            case parser.MessageEntityHighlight:
                return text_attributes.Highlight(self.entity.color)
            case parser.MessageEntityBlockquote:
                return line_attributes.Blockquote(self.entity.depth,
                                                  attribute_connector=self.entity.attribute_connector)
            case parser.MessageEntityUnorderedList:
                return line_attributes.List(self.entity.depth,
                                            attribute_connector=self.entity.attribute_connector,
                                            task=self.entity.task,
                                            task_done=self.entity.task_done,
                                            color=self.marker_color)
            case parser.MessageEntityOrderedList:
                return line_attributes.List(self.entity.depth,
                                            attribute_connector=self.entity.attribute_connector,
                                            ordered=True,
                                            index=self.entity.index,
                                            task=self.entity.task,
                                            task_done=self.entity.task_done,
                                            color=self.marker_color)
            case parser.MessageEntitySeparator:
                return line_attributes.Separator
            case parser.MessageEntityH1:
                return font_attributes.H1
            case parser.MessageEntityH2:
                return font_attributes.H2
            case parser.MessageEntityH3:
                return font_attributes.H3
            case parser.MessageEntityH4:
                return font_attributes.H4
            case parser.MessageEntityH5:
                return font_attributes.H5
            case parser.MessageEntityH6:
                return font_attributes.H6
            case _:
                raise ValueError(f'Unidentified MessageEntity: {type(self.entity)}')

    def __repr__(self):
        return f'<{self.offset}, {self.end} {self.entity}>'

    def __eq__(self, index: int):
        if isinstance(self.entity, parser.MessageEntitySeparator):
            return self.offset == index
        return self.offset < index <= self.end


class MarkdownText:
    text_entity: text_entities.TextEntity | text_entities.StrEntity

    def __init__(self,
                 markdown_text: str,
                 color: str | list | tuple | None = None,
                 highlight: Iterable[re.Pattern | None] | None = None,
                 highlight_color: str | list | tuple = (255, 0, 0, 255),
                 highlight_bold: bool = True):
        '''
        :param markdown_text: The Markdown source to render.
        :param color: Colour for text the source does not colour itself, in any spelling a `<font
                      color=...>` attribute accepts. `None` keeps the renderer's white.
        :param highlight: Compiled regexes whose matches to highlight, e.g. search terms. `None` entries are
                          skipped, so a pair of maybe-regexes can be passed as is. Matched against the text
                          as displayed, markup removed, so a match can span styling (`**las**er`) and cannot
                          match inside a link target or the markup itself.
        :param highlight_color: Colour of the highlighted text. Wins over every other colour, a link's included.
        :param highlight_bold: Whether highlighted text is also bold.
        '''
        clear_text, attributes = parser.parse(markdown_text)
        if highlight is not None and clear_text:
            attributes.extend(_highlight_entities(clear_text, highlight, highlight_color, highlight_bold))
        for i in range(len(attributes)):
            attributes[i] = _ConvertedMessageEntity(attributes[i])

        # Give each list marker the colour of the text it sits beside. Resolved here, on the raw entity
        # spans, rather than from the attributes that end up sharing a segment with the list: a segment
        # carries whatever markup happens to be inside the item, so taking the colour from there would let
        # an item beginning with a coloured span tint the bullet. Containment is the question a *marker*
        # asks - what encloses this list - and the innermost enclosing `<font>` is the answer.
        #
        # A `<font>` opening mid-list encloses nothing and so is correctly ignored, leaving that list on the
        # document colour.
        default_marker_color = font_attributes.parse_color(color) if color is not None else None
        for entity in attributes:
            if not isinstance(entity.entity, parser.MessageEntityList):
                continue
            enclosing = [other for other in attributes
                         if isinstance(other.entity, parser.MessageEntityFont)
                         and other.offset <= entity.offset and entity.end <= other.end]
            if enclosing:
                innermost = min(enclosing, key=lambda other: other.end - other.offset)
                entity.marker_color = font_attributes.parse_color(innermost.entity.color)
            else:
                entity.marker_color = default_marker_color

        attribute_points = []
        for entity in attributes:
            attribute_points.append(entity.offset)
            attribute_points.append(entity.end)

        attribute_points.append(len(clear_text))
        attribute_points = list(set(attribute_points))
        attribute_points.sort()

        if len(attribute_points) == 0:
            self.text_entity = text_entities.StrEntity(clear_text)
        else:
            self.text_entity = text_entities.TextEntity()

        for i, point in enumerate(attribute_points):
            str_attributes = []
            for entity in attributes:
                if point == entity:
                    str_attributes.append(entity.object)

            past_point = attribute_points[i - 1] if i != 0 else 0

            str_entity = text_entities.StrEntity(clear_text[past_point:point:])
            if line_attributes.Separator in str_attributes:
                del str_attributes[str_attributes.index(line_attributes.Separator)]
                if len(str(str_entity)) > 0:
                    str_entity = text_entities.StrEntity(str(str_entity).removesuffix('\n'))
                    str_entity.set_attributes(str_attributes)
                    self.text_entity.append(str_entity)

                if point != 0:
                    self.text_entity.append(
                        text_entities.StrEntity('\n')
                    )
                str_entity = text_entities.StrEntity(' ')
                str_entity.set_attributes([line_attributes.Separator])  # noqa
                self.text_entity.append(str_entity)
            else:
                str_entity.set_attributes(str_attributes)
                self.text_entity.append(str_entity)

        if color is not None:
            text_entities.set_default_text_color(self.text_entity,
                                                 font_attributes.parse_color(color))

    def add(self, wrap: int | float = -1, parent: int | str = 0, tag: int | str = 0, before: int | str = 0,
            show: bool = True):
        '''
        :param wrap: Number of pixels from the start of the item until wrapping starts.
        :param parent: Parent to add this item to. (runtime adding)
        :param tag: DPG tag/alias for the top-level group of the rendered Markdown.
        :param before: Item to insert the rendered Markdown before, among `parent`'s children.
        :param show: Whether the rendered Markdown is shown. `False` hides it from the moment its group exists,
                     so no frame can draw it half built. Its decorations wait until it is shown.
        :return: group with rendered text

        Afterwards, `rows` holds `(height, is_rule)` for each row laid out, or `None` if rendering was
        deferred until DPG has started. See `rows`.
        '''
        print_text: text_entities.LineEntity = wrap_text_entity(self.text_entity, width=wrap)

        group = dpg.add_group(parent=parent, before=before, horizontal=True, tag=tag, show=show)
        text_group = dpg.add_group(parent=group)
        attributes_group = dpg.add_group(parent=group)

        if not CallWhenDPGStarted.STARTUP_DONE:
            CallWhenDPGStarted.append(dpg.bind_item_theme, group, text_entities.AttributeController.dpg_group_theme)
            CallWhenDPGStarted.append(print_text.render, parent=text_group, attributes_group=attributes_group)
            self.rows = None
        else:
            dpg.bind_item_theme(group, text_entities.AttributeController.dpg_group_theme)
            print_text.render(parent=text_group, attributes_group=attributes_group)
            self.rows = print_text.rows
        return group

    # What `add` laid out, for predicting the rendered height before a frame has laid it out. Measured
    # 2026-09-17 over 3923 builds (`investigations/chat-search-highlight/`): every row of text came out exactly
    # 6 px taller than its height here, and the nine rule-like lines in the sample came out exactly as tall.
    # The 6 px was not traced to its source, which is why this reports rows rather than a height with an offset
    # baked in: a caller calibrates the offset against a paragraph that is already laid out.
    rows: list[tuple[float | int, bool]] | None = None


def predict_height_change(old_rows: list[tuple[float | int, bool]] | None,
                          old_height: float | int,
                          new_rows: list[tuple[float | int, bool]] | None) -> int:
    """How much taller, in pixels, Markdown laid out as `new_rows` will be than the laid-out `old_height`.

    `old_rows`, `new_rows`: `MarkdownText.rows` of the two renders.
    `old_height`: the laid-out height of the old render, as `dpg.get_item_rect_size` reports it.

    The extra height a laid-out row of text has over its `rows` entry is read off the old render rather than
    assumed. Returns 0 where there is nothing to calibrate from — either render's rows unknown, the old one not
    laid out (hidden, or not yet drawn), or no rows of text in it — which is also the right answer for a render
    whose height does not matter because it is not shown.
    """
    if old_rows is None or new_rows is None or old_height <= 0:
        return 0
    old_text_rows = sum(1 for height, is_rule in old_rows if not is_rule)
    if old_text_rows == 0:
        return 0
    per_row_extra = (old_height - sum(height for height, is_rule in old_rows)) / old_text_rows
    new_text_rows = sum(1 for height, is_rule in new_rows if not is_rule)
    predicted = sum(height for height, is_rule in new_rows) + per_row_extra * new_text_rows
    return round(predicted - old_height)


def add_text(markdown_text: str,
             wrap: float | int = -1,
             parent: int | str = 0,
             pos: list[int | float, int | float] | tuple[int | float, int | float] | None = None,
             tag: int | str = 0,
             color: str | list | tuple | None = None,
             before: int | str = 0,
             show: bool = True,
             highlight: Iterable[re.Pattern | None] | None = None,
             highlight_color: str | list | tuple = (255, 0, 0, 255),
             highlight_bold: bool = True) -> int:
    ''' Adds Markdown text.
    :param wrap: Number of pixels from the start of the item until wrapping starts.
    :param parent: Parent to add this item to. (runtime adding)
    :pos: Places the item relative to window coordinates, [0,0] is top left.
    :param tag: DPG tag/alias for the top-level group of the rendered Markdown.
    :param color: Colour for text the Markdown does not colour itself, in any spelling a `<font
                  color=...>` attribute accepts. `None` keeps the renderer's white. Prefer this to
                  wrapping the source in a `<font>` tag: an open tag on the same line as the content
                  makes the whole thing one paragraph as far as CommonMark is concerned, and a heading
                  cannot occur inside a paragraph.
    :param before, show: See `MarkdownText.add`.
    :param highlight, highlight_color, highlight_bold: See `MarkdownText`.
    :return: group with rendered Markdown text
    '''
    markdown = MarkdownText(markdown_text=markdown_text, color=color,
                            highlight=highlight, highlight_color=highlight_color, highlight_bold=highlight_bold)
    rendered_group = markdown.add(wrap=wrap, parent=parent, tag=tag, before=before, show=show)
    if pos is not None:
        dpg.set_item_pos(rendered_group, pos)
    return rendered_group


def add_text_italic(default_value: str = '', *, label: str = None, user_data: Any = None, use_internal_label: bool = True, tag: Union[int, str] = 0, indent: int = -1, parent: Union[int, str] = 0, before: Union[int, str] = 0, source: Union[int, str] = 0, payload_type: str = '$$DPG_PAYLOAD', drag_callback: Callable = None, drop_callback: Callable = None, show: bool = True, pos: Union[List[int], Tuple[int, ...]] = [], filter_key: str = '', tracked: bool = False, track_offset: float = 0.5, wrap: int = -1, bullet: bool = False, color: Union[List[int], Tuple[int, ...]] = (-255, 0, 0, 255), show_label: bool = False, **kwargs) -> Union[int, str]:
    """	 Adds italic text. Text can have an optional label that will display to the right of the text.

        Args:
                default_value (str, optional):
                label (str, optional): Overrides 'name' as label.
                user_data (Any, optional): User data for callbacks
                use_internal_label (bool, optional): Use generated internal label instead of user specified (appends ### uuid).
                tag (Union[int, str], optional): Unique id used to programmatically refer to the item.If label is unused this will be the label.
                indent (int, optional): Offsets the widget to the right the specified number multiplied by the indent style.
                parent (Union[int, str], optional): Parent to add this item to. (runtime adding)
                before (Union[int, str], optional): This item will be displayed before the specified item in the parent.
                source (Union[int, str], optional): Overrides 'id' as value storage key.
                payload_type (str, optional): Sender string type must be the same as the target for the target to run the payload_callback.
                drag_callback (Callable, optional): Registers a drag callback for drag and drop.
                drop_callback (Callable, optional): Registers a drop callback for drag and drop.
                show (bool, optional): Attempt to render widget.
                pos (Union[List[int], Tuple[int, ...]], optional): Places the item relative to window coordinates, [0,0] is top left.
                filter_key (str, optional): Used by filter widget.
                tracked (bool, optional): Scroll tracking
                track_offset (float, optional): 0.0f:top, 0.5f:center, 1.0f:bottom
                wrap (int, optional): Number of pixels from the start of the item until wrapping starts.
                bullet (bool, optional): Places a bullet to the left of the text.
                color (Union[List[int], Tuple[int, ...]], optional): Color of the text (rgba).
                show_label (bool, optional): Displays the label to the right of the text.
                id (Union[int, str], optional): (deprecated)
        Returns:
                Union[int, str]
        """
    dpg_text = dpg.add_text(default_value, label=label, user_data=user_data, use_internal_label=use_internal_label, tag=tag, indent=indent, parent=parent, before=before, source=source, payload_type=payload_type, drag_callback=drag_callback, drop_callback=drop_callback, show=show, pos=pos, filter_key=filter_key, tracked=tracked, track_offset=track_offset, wrap=wrap, bullet=bullet, color=color, show_label=show_label, **kwargs)
    dpg.bind_item_font(dpg_text,
                       font=font_attributes.Italic.get_font())
    return dpg_text


def add_text_bold(default_value: str = '', *, label: str = None, user_data: Any = None, use_internal_label: bool = True, tag: Union[int, str] = 0, indent: int = -1, parent: Union[int, str] = 0, before: Union[int, str] = 0, source: Union[int, str] = 0, payload_type: str = '$$DPG_PAYLOAD', drag_callback: Callable = None, drop_callback: Callable = None, show: bool = True, pos: Union[List[int], Tuple[int, ...]] = [], filter_key: str = '', tracked: bool = False, track_offset: float = 0.5, wrap: int = -1, bullet: bool = False, color: Union[List[int], Tuple[int, ...]] = (-255, 0, 0, 255), show_label: bool = False, **kwargs) -> Union[int, str]:
    """	 Adds bold text. Text can have an optional label that will display to the right of the text.

        Args:
                default_value (str, optional):
                label (str, optional): Overrides 'name' as label.
                user_data (Any, optional): User data for callbacks
                use_internal_label (bool, optional): Use generated internal label instead of user specified (appends ### uuid).
                tag (Union[int, str], optional): Unique id used to programmatically refer to the item.If label is unused this will be the label.
                indent (int, optional): Offsets the widget to the right the specified number multiplied by the indent style.
                parent (Union[int, str], optional): Parent to add this item to. (runtime adding)
                before (Union[int, str], optional): This item will be displayed before the specified item in the parent.
                source (Union[int, str], optional): Overrides 'id' as value storage key.
                payload_type (str, optional): Sender string type must be the same as the target for the target to run the payload_callback.
                drag_callback (Callable, optional): Registers a drag callback for drag and drop.
                drop_callback (Callable, optional): Registers a drop callback for drag and drop.
                show (bool, optional): Attempt to render widget.
                pos (Union[List[int], Tuple[int, ...]], optional): Places the item relative to window coordinates, [0,0] is top left.
                filter_key (str, optional): Used by filter widget.
                tracked (bool, optional): Scroll tracking
                track_offset (float, optional): 0.0f:top, 0.5f:center, 1.0f:bottom
                wrap (int, optional): Number of pixels from the start of the item until wrapping starts.
                bullet (bool, optional): Places a bullet to the left of the text.
                color (Union[List[int], Tuple[int, ...]], optional): Color of the text (rgba).
                show_label (bool, optional): Displays the label to the right of the text.
                id (Union[int, str], optional): (deprecated)
        Returns:
                Union[int, str]
        """
    dpg_text = dpg.add_text(default_value, label=label, user_data=user_data, use_internal_label=use_internal_label, tag=tag, indent=indent, parent=parent, before=before, source=source, payload_type=payload_type, drag_callback=drag_callback, drop_callback=drop_callback, show=show, pos=pos, filter_key=filter_key, tracked=tracked, track_offset=track_offset, wrap=wrap, bullet=bullet, color=color, show_label=show_label, **kwargs)
    dpg.bind_item_font(dpg_text,
                       font=font_attributes.Bold.get_font())
    return dpg_text


def add_text_bold_italic(default_value: str = '', *, label: str = None, user_data: Any = None, use_internal_label: bool = True, tag: Union[int, str] = 0, indent: int = -1, parent: Union[int, str] = 0, before: Union[int, str] = 0, source: Union[int, str] = 0, payload_type: str = '$$DPG_PAYLOAD', drag_callback: Callable = None, drop_callback: Callable = None, show: bool = True, pos: Union[List[int], Tuple[int, ...]] = [], filter_key: str = '', tracked: bool = False, track_offset: float = 0.5, wrap: int = -1, bullet: bool = False, color: Union[List[int], Tuple[int, ...]] = (-255, 0, 0, 255), show_label: bool = False, **kwargs) -> Union[int, str]:
    """	 Adds bold italic text. Text can have an optional label that will display to the right of the text.

        Args:
                default_value (str, optional):
                label (str, optional): Overrides 'name' as label.
                user_data (Any, optional): User data for callbacks
                use_internal_label (bool, optional): Use generated internal label instead of user specified (appends ### uuid).
                tag (Union[int, str], optional): Unique id used to programmatically refer to the item.If label is unused this will be the label.
                indent (int, optional): Offsets the widget to the right the specified number multiplied by the indent style.
                parent (Union[int, str], optional): Parent to add this item to. (runtime adding)
                before (Union[int, str], optional): This item will be displayed before the specified item in the parent.
                source (Union[int, str], optional): Overrides 'id' as value storage key.
                payload_type (str, optional): Sender string type must be the same as the target for the target to run the payload_callback.
                drag_callback (Callable, optional): Registers a drag callback for drag and drop.
                drop_callback (Callable, optional): Registers a drop callback for drag and drop.
                show (bool, optional): Attempt to render widget.
                pos (Union[List[int], Tuple[int, ...]], optional): Places the item relative to window coordinates, [0,0] is top left.
                filter_key (str, optional): Used by filter widget.
                tracked (bool, optional): Scroll tracking
                track_offset (float, optional): 0.0f:top, 0.5f:center, 1.0f:bottom
                wrap (int, optional): Number of pixels from the start of the item until wrapping starts.
                bullet (bool, optional): Places a bullet to the left of the text.
                color (Union[List[int], Tuple[int, ...]], optional): Color of the text (rgba).
                show_label (bool, optional): Displays the label to the right of the text.
                id (Union[int, str], optional): (deprecated)
        Returns:
                Union[int, str]
        """
    dpg_text = dpg.add_text(default_value, label=label, user_data=user_data, use_internal_label=use_internal_label, tag=tag, indent=indent, parent=parent, before=before, source=source, payload_type=payload_type, drag_callback=drag_callback, drop_callback=drop_callback, show=show, pos=pos, filter_key=filter_key, tracked=tracked, track_offset=track_offset, wrap=wrap, bullet=bullet, color=color, show_label=show_label, **kwargs)
    dpg.bind_item_font(dpg_text,
                       font=font_attributes.BoldItalic.get_font())
    return dpg_text
