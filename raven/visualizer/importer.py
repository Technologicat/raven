"""Extract BibTeX data for visualization. This can put an entire field of science into one picture.

Performs the analysis and writes the visualization data file. See `app.py` to plot the results.

Library module — used both by the visualizer GUI (via the *Import BibTeX* window) and by
the `raven-importer` CLI shell. The CLI entry point lives in `importer_cli.py`; this
module stays free of argparse and logging configuration so the GUI can host it safely.
"""

__all__ = ["MISSING_TITLE", "MISSING_AUTHOR", "MISSING_YEAR",
           "MISSING_FIELD_PLACEHOLDERS",

           "llm_required", "llm_optional", "llm_disabled",  # what a run does with the LLM it asks for
           "LLMBackendUnavailable", "LLMBackedStage", "llm_backed_stages",

           "is_missing_field",

           "result_successful", "result_cancelled", "result_errored",
           "init", "start_task", "has_task", "cancel_task",
           "import_bibtex"]

import logging
logger = logging.getLogger(__name__)

import atexit
import collections
import copy
import hashlib
import itertools
import math
import os
import pathlib
import pickle
import re
import threading
from typing import NamedTuple, Optional

from unpythonic.env import env
from unpythonic import box, dyn, ETAEstimator, islice, make_dynvar, sym, timer, uniqify

import numpy as np

import torch

from sklearn.cluster import HDBSCAN

from bibtexparser.model import DuplicateBlockKeyBlock, DuplicateFieldKeyBlock, MiddlewareErrorBlock

from ..client import config as client_config
from ..client import mayberemote
from ..client import util as client_util

from ..common import bgtask
from ..common import deviceinfo
from ..common import keyphrases
from ..common import nlptools
from ..common import text as textutil
from ..common import utils as common_utils

from ..papers import bibtex

from . import config as visualizer_config
from . import displaystate

# What a record's bibliographic fields become when its BibTeX entry omits them. Shown, rather than left
# blank, so that a reader meets a stated fact about the data instead of what looks like a rendering
# fault; the brackets mark them as ours rather than as something a database actually said.
#
# All three are display only. `author` and `year` never reach the analysis stages at all — they say who
# and when rather than what — and `_analysis_title` keeps the title placeholder out of them, since it
# would otherwise be the same text on every such record and would cluster them on it.
MISSING_TITLE = "[Title not specified]"
MISSING_AUTHOR = "[Author not specified]"
MISSING_YEAR = "[Year not specified]"

MISSING_FIELD_PLACEHOLDERS = frozenset({MISSING_TITLE, MISSING_AUTHOR, MISSING_YEAR})

# What a run does when it asks for an LLM backend and does not get one. The frontends differ because their
# situations do, rather than by taste: a batch tool has nobody to tell and nothing to show, so it stops and
# says why on its way out, where a GUI has a window, a user watching it, and a Stop button already wired.
llm_required = sym("llm_required")  # no usable backend -> raise `LLMBackendUnavailable`
llm_optional = sym("llm_optional")  # no usable backend -> run without the LLM-backed stages, and say so
llm_disabled = sym("llm_disabled")  # never connect -> run without the LLM-backed stages, as asked

class LLMBackendUnavailable(RuntimeError):
    """The LLM-backed stages were asked for, and no usable backend answered.

    Carries `headline` and `advice` — the two halves `llmclient.describe_backend_status` produces — so a
    frontend can render them as it likes, and `backend_url` for saying which one was tried.
    """
    def __init__(self, headline: str, advice: str, backend_url: str):
        super().__init__(f"{headline} {advice}")
        self.headline = headline
        self.advice = advice
        self.backend_url = backend_url


# All three bound by `_setup_llm_backend`, at the start of a run that needs a backend, and `None` until
# then. The two modules are deferred for the reason `importer_gui._importer` defers *this* module, one
# layer up: the LLM stack costs over a second to import, and a dataset built with phrase keywords and
# no summaries never touches it.
agent = None
llmclient = None
llm_settings = None

# How many times a task is asked again after the backend failed on it, once the backend answers again.
_MAX_BACKEND_RETRIES = 3


def _llm_turn(prompt: str, what: str):
    """One turn of an LLM-backed task, with no character and no tools, as an `agent.TurnRecord` the model wrote.

    `what`: the task, for the log, such as `"keywords for cluster #4"`.

    A turn the backend failed comes back with Raven's error message as its reply (`record.generation is None`).
    That is waited out (`llmclient.wait_for_backend`) and asked again, up to `_MAX_BACKEND_RETRIES` times, so a
    network blip does not cost a cluster its keywords or store an error message as a paper's summary.

    Raises `LLMBackendUnavailable` when the backend does not come back, when it comes back with another model, or
    when it keeps failing although it answers.
    """
    # No character and no tools: the outputs go into dataset fields and are parsed, and the character card asks
    # for Markdown, a reported train of thought, and conversational prose, all of which would have to be undone.
    for _retry in range(_MAX_BACKEND_RETRIES + 1):
        record = agent.turn(llm_settings,
                            prompt,
                            use_character_card=False,
                            tools_enabled=False,
                            on_progress=llmclient.make_console_progress_handler("."))
        if record.generation is not None:  # the model wrote this reply, rather than Raven reporting a failure
            return record
        logger.warning(f"_llm_turn: the LLM backend failed on {what}: {record.reply}")
        status, swapped = llmclient.wait_for_backend(llm_settings, log=logger, caller="_llm_turn")
        if swapped:
            raise LLMBackendUnavailable("The backend's model changed during the import.",
                                        "Answers from another model would mix two instruments; run the import again.",
                                        llm_settings.backend_url)
        if status is not llmclient.backend_ready:
            headline, advice = llmclient.describe_backend_status(status, llm_settings.backend_url)
            raise LLMBackendUnavailable(headline, advice, llm_settings.backend_url)
    raise LLMBackendUnavailable(f"The backend failed {_MAX_BACKEND_RETRIES + 1} times on {what}, though it answers.",
                                "Its log should say why.", llm_settings.backend_url)

# What this run had to do without, for a frontend to show: an `LLMBackendUnavailable` describing the
# backend that did not answer, or `None` where nothing was given up. Written once per run by
# `_setup_llm_backend` and read from the GUI thread.
#
# No lock. A single `<<` is one attribute assignment and the payload is never mutated after it is built,
# so a reader sees either the old value or the new one and both are whole. `status_box` beside it takes
# `status_lock` because its writer composes as well as assigns.
llm_fallback_box = box(None)


class LLMBackedStage(NamedTuple):
    """One stage that needs an LLM, in the three ways something has to say it.

    `name`: what it is, for a reader — "cluster keywords".
    `setting`: the configuration line that asks for it — `clusters_keyword_method = "llm"`.
    `without`: what a run that cannot have it does instead — "using phrase keywords".
    """
    name: str
    setting: str
    without: str


def llm_backed_stages(clustering_method: Optional[str] = None) -> tuple[LLMBackedStage, ...]:
    """Which stages this configuration asks an LLM for.

    Empty when the configuration needs no backend, so `if llm_backed_stages():` is how to ask that.

    `clustering_method`: the clustering method to describe, for a frontend whose run has not started; `None`
                         takes the one this run was asked for (`_configured_clustering_method`).

    One source for a condition two frontends act on and three messages describe. They render it
    differently — `raven-importer` prints the settings, having a terminal and a reader about to go and
    edit one, where the importer window has room for a phrase about the result — so what is returned is
    the parts rather than a finished line.
    """
    return tuple(stage for stage, wanted in
                 ((LLMBackedStage("cluster keywords",
                                  f'clusters_keyword_method = "{visualizer_config.clusters_keyword_method}"',
                                  "using phrase keywords"),
                   visualizer_config.clusters_keyword_method in LLM_KEYWORD_METHODS),
                  (LLMBackedStage("entry summaries", "summarize = True", "no summaries"),
                   visualizer_config.summarize),
                  (LLMBackedStage("clusters", 'clustering_method = "llm"', "clustering agglomeratively instead"),
                   (clustering_method or _configured_clustering_method()) == "llm"))
                 if wanted)


def _effective_keyword_method() -> str:
    """Which cluster keyword method this run is actually using.

    The configured `raven.visualizer.config.clusters_keyword_method`, except that `"llm"` and `"hybrid"`
    read as `"phrases"` where no usable LLM backend answered for this run.

    Meaningful only once `_setup_llm_backend` has run, which is what binds `llm_settings`; before that
    it reports a fallback that has not been decided yet.
    """
    if _effective_clustering_method() == "llm":
        return "llm grouping"  # the theme names are the keywords
    if visualizer_config.clusters_keyword_method in LLM_KEYWORD_METHODS and llm_settings is None:
        return "phrases"
    return visualizer_config.clusters_keyword_method


KEYWORD_METHODS = ("phrases", "llm", "hybrid")
LLM_KEYWORD_METHODS = ("llm", "hybrid")  # the ones that ask the LLM backend


def _check_keyword_method() -> None:
    """Raise `ValueError` for a configured `clusters_keyword_method` this version does not have.

    Called before any expensive stage, so that a stale configuration costs nothing to find out about.
    """
    method = visualizer_config.clusters_keyword_method
    if method == "frequencies":
        raise ValueError('`clusters_keyword_method = "frequencies"` was replaced by "phrases", which picks noun '
                         'phrases rather than single words. Please update `raven.visualizer.config` (or your '
                         'overrides file).')
    if method not in KEYWORD_METHODS:
        raise ValueError(f"Unknown `clusters_keyword_method` {method!r}; expected one of {KEYWORD_METHODS}. "
                         f"Please check `raven.visualizer.config`.")


def _effective_clustering_method() -> str:
    """Which clustering method this run is actually using.

    The configured `raven.visualizer.config.clustering_method`, except that `"llm"` reads as `"agglomerative"`
    where no usable LLM backend answered for this run. Meaningful only once `_setup_llm_backend` has run.
    """
    method = _configured_clustering_method()
    if method == "llm" and llm_settings is None:
        return "agglomerative"
    return method


def _configured_clustering_method() -> str:
    """The clustering method this run was asked for: `import_bibtex`'s `clustering_method`, else the configured
    `raven.visualizer.config.clustering_method`."""
    return dyn.clustering_method_override or visualizer_config.clustering_method


def _setup_llm_backend(backend_url: Optional[str] = None, *, llm_policy=llm_required) -> None:
    """Connect the LLM-backed stages to their backend, binding `llm_settings`. No-op if none is needed.

    `backend_url`: which backend to use. `None` (the default) takes the configured
                   `raven.librarian.config.llm_backend_url`.

    `llm_policy`: what to do when no usable backend answers.

                  `llm_required` (the default): raise `LLMBackendUnavailable`.

                  `llm_optional`: leave `llm_settings` unbound, so every LLM-backed stage skips and the
                  run finishes on what it can do without one, and publish the diagnosis to
                  `llm_fallback_box` for a frontend to show.

                  `llm_disabled`: skip every LLM-backed stage without trying a backend at all. Nothing is
                  published to `llm_fallback_box`, since nothing was given up that was not declined.

    Raises `LLMBackendUnavailable` under `llm_required` when the backend cannot be reached, or answers
    without a model loaded.
    """
    # **Called when a run starts, not when this module is imported.** It used to be the latter, and that
    # made a library module decide the fate of a process: `raven-visualizer` would `sys.exit(255)` before
    # drawing its first frame — no window, no message — whenever the configured backend happened to be
    # down, for a feature that only matters during an import, which most sessions never do. It took the
    # test suite's collection with it too.
    #
    # The *check* was always right and is unchanged. An import can run for an hour, so a precise diagnosis
    # before starting beats one failed LLM call per cluster and per abstract. Reachable and
    # reachable-with-a-model are separate questions, and the second is the one that reads as a bug when
    # unchecked — the backend answers, so nothing looks wrong until every keyword list comes back empty.
    #
    # It remains a check at the start and nothing more: a backend that goes away mid-run is not recovered
    # from, and every remaining LLM step fails. Recovering properly means deciding how long to wait and
    # what to do with the entries already done, which is a design question rather than a missing line. The
    # interactive frontends do reconnect; see `llmclient.reconnect`.
    global agent, llmclient, llm_settings
    llm_settings = None
    llm_fallback_box << None  # a fresh run has not fallen back on anything yet

    stages = llm_backed_stages()
    if not stages:
        return
    if llm_policy is llm_disabled:
        logger.info(f"_setup_llm_backend: LLM disabled for this run. Going without: "
                    f"{', '.join(f'{stage.name} ({stage.without})' for stage in stages)}.")
        return

    def unavailable(headline: str, advice: str, url: str) -> None:
        """Report no usable backend, in whichever way this run asked for.

        One description of the failure, two dispositions — so a frontend cannot be told a different
        story depending on which of the two checks below found the problem.
        """
        if llm_policy is llm_required:
            raise LLMBackendUnavailable(headline, advice, url)
        logger.warning(f"_setup_llm_backend: {headline} {advice} Continuing without: {', '.join(stage.name for stage in stages)}.")
        llm_fallback_box << LLMBackendUnavailable(headline, advice, url)

    logger.info("LLM backend needed (for cluster keywords and/or summarization). Setting up connection.")
    from ..librarian import agent as agent_module  # noqa: PLC0415 -- intentional deferred import
    from ..librarian import config as librarian_config  # noqa: PLC0415 -- intentional deferred import
    from ..librarian import llmclient as llmclient_module  # noqa: PLC0415 -- intentional deferred import
    agent, llmclient = agent_module, llmclient_module
    llm_backend_url = backend_url if backend_url is not None else librarian_config.llm_backend_url
    if backend_url is not None:
        logger.info(f"_setup_llm_backend: using LLM backend '{llm_backend_url}' from --backend-url, overriding the configured '{librarian_config.llm_backend_url}'.")

    if not llmclient.test_connection(llm_backend_url):
        # Deliberately not a restatement of what `test_connection` just reported — it prints the "cannot
        # connect, is it running?" line itself. This one says what that means *for the import*.
        return unavailable(f"This import needs an LLM backend, and none answered at {llm_backend_url}.",
                           "Start it, point the run at another one, or turn off the stages that need it.",
                           llm_backend_url)
    settings = llmclient.setup(backend_url=llm_backend_url)
    if (status := llmclient.backend_status(settings)) is llmclient.backend_has_no_model:
        headline, advice = llmclient.describe_backend_status(status, llm_backend_url)
        return unavailable(headline, advice, llm_backend_url)

    llm_settings = settings
    # Which model did the keywording and summarizing is worth having in the log of an import that can run
    # for an hour. No character logged: these steps run with `use_character_card=False`, so the configured
    # persona takes no part in them.
    logger.info(f"Using LLM model: {llm_settings.model}")

# --------------------------------------------------------------------------------
# Inits that must run before we proceed any further

deviceinfo.validate(client_config.devices)  # modifies in-place if CPU fallback needed

# The extended stopword set (with custom additional stopwords tuned for English-language scientific text).
extended_stopwords = copy.copy(nlptools.default_stopwords)
extended_stopwords.update(x.lower() for x in visualizer_config.custom_stopwords)

# Running Raven-server is optional for us (Raven-visualizer importer): when reachable,
# we call into its NLP modules to avoid loading an extra copy of potentially large
# models in VRAM (relevant when Raven-librarian is also running); when not, we fall
# back to in-process models via `mayberemote`. Either way, `raven.client.api` must be
# initialized before any `mayberemote` call. That initialization is the responsibility
# of whoever uses this module:
#
#   - GUI (`raven-visualizer`): initialized by `raven.visualizer.app` at startup.
#   - CLI (`raven-importer`):    initialized by `main()` below.
#
# Keeping it out of module-top imports means importing this module (e.g. from the
# Visualizer GUI for its `start_task` / `cancel_task` API) has no side effects on
# the client API's device-validation state.

# --------------------------------------------------------------------------------
# Common helpers

def _update_status_and_log(msg, *, log_indent=0):
    """Log `msg` at info level.

    Additionally, if the optional GUI status update function has been set,
    call that function with `msg` as only argument.

    `msg`: str, the message to display/log.
    `log_indent`: int, indent level for the log message (4 spaces per level).
    """
    dyn.maybe_update_status(msg)  # see the `make_dynvar` call further below; the default behavior is a no-op
    logger.info((4 * log_indent * " ") + msg)


# # https://github.com/sciunto-org/python-bibtexparser/issues/467
# from bibtexparser.library import Library
# from bibtexparser.model import Block, Entry
# class NormalizeFieldNames(bibtexparser.middlewares.middleware.BlockMiddleware):
#     def __init__(self, allow_inplace_modification: bool = True):
#         super().__init__(allow_inplace_modification=allow_inplace_modification,
#                          allow_parallel_execution=True)
#
#     def transform_entry(self, entry: Entry, library: "Library") -> Union[Block, Collection[Block], None]:
#         for field in entry.fields:
#             field.key = field.key.lower()
#         return entry

# # TODO: For some reason, this doesn't see the duplicates. The `seen` set is collected correctly (judging by its `len` after reading in the .bib file), but the warning never triggers though there are duplicate blocks.
#
# from typing import Collection, Union
# from bibtexparser.middlewares import BlockMiddleware
# from bibtexparser.library import Library
# from bibtexparser.model import Block, Entry
# class DetectDuplicateKeys(BlockMiddleware):
#     def __init__(self, allow_inplace_modification: bool = True):
#         super().__init__(allow_inplace_modification=allow_inplace_modification,
#                          allow_parallel_execution=False)
#         self.seen = set()
#
#     def transform_entry(self, entry: Entry, library: "Library") -> Union[Block, Collection[Block], None]:
#         if entry.key in self.seen:
#             logger.warning(f"Duplicate BibTeX entry key detected: '{entry.key}'")
#         self.seen.add(entry.key)
#         return entry

# --------------------------------------------------------------------------------

def _recover_failed_block(failed_block):
    """Try to rescue one record `bibtexparser` refused. Returns the recovered entry, or `None`.

    Only ever runs on a record that has *already* failed, so nothing that currently parses can be affected
    by it. `bibtex.repair_failed_block`, which see, does the work: it escapes stray braces, merges a field
    the record names twice, or rewrites an author list BibTeX could not split, the same repairs `raven-fixbib` makes.
    """
    maybe_repaired = bibtex.repair_failed_block(failed_block)
    if maybe_repaired is None:
        return None
    library = bibtex.parse_string(maybe_repaired)
    return library.entries[0] if library.entries else None

def _report_unparseable_records(filename, library):
    """Rescue what can be rescued of the records `bibtexparser` refused, and warn about the rest.

    Worth its own pass because of the asymmetry it removes. A record that parses but lacks `author`, `year`
    or `title` is skipped further down with a warning naming it; a record that never became an entry at all
    would otherwise vanish without a word - and that is the case the user has no other way to notice, since
    nothing downstream can miss what it never saw.

    The usual cause is field content that is not valid BibTeX rather than anything structural: unbalanced
    braces inside an `Abstract` abort the parse of the whole record, title and all. Where those braces are
    stray literals - mathematics that reached the file through a PDF extractor, most often - escaping them
    recovers the record whole, and it is added to `library.entries` as though it had parsed. A record that
    names a field twice is recovered the same way, by merging the repeats; one whose author list BibTeX
    cannot split, by rewriting the list; and one repeating an earlier record's key is read under a new key,
    `key-2` and onward, since nothing in it is broken. What cannot be recovered is
    reported as before, pointing at the offending line, which is where a fix has to happen.

    Raven repairs its own reading of the file and never the file: a user's bibliography is theirs, and
    fixing it is `raven-fixbib`'s job, which they run deliberately.
    """
    if not library.failed_blocks:
        return

    # A record repeating an earlier record's key is not broken, so it is read under a new key here rather
    # than offered to the repairs below, which would report it as unparseable and blame braces.
    for repeated_key, maybe_entry in bibtex.read_repeated_keys(library):
        if maybe_entry is not None:
            library.add(maybe_entry)
            logger.warning(f"_parse_input_files: a record in {filename} repeats the key '{repeated_key}' of an earlier "
                           f"one, and was read as '{maybe_entry.key}'. The file itself is unchanged.")
        else:
            logger.warning(f"_parse_input_files: a record in {filename} repeats the key '{repeated_key}' of an earlier "
                           f"one, and does not read on its own either. It will be missing from the dataset.")

    recovered, lost = [], []
    for failed_block in library.failed_blocks:
        if isinstance(failed_block, DuplicateBlockKeyBlock):
            continue  # handled above
        entry = _recover_failed_block(failed_block)
        (recovered if entry is not None else lost).append((failed_block, entry))

    for failed_block, entry in recovered:
        library.add(entry)
        if isinstance(failed_block, DuplicateFieldKeyBlock):
            how = "by merging a field it names more than once"
        elif isinstance(failed_block, MiddlewareErrorBlock):
            how = "by rewriting an author list BibTeX could not split"
        else:
            how = "by escaping unbalanced braces in a field value"
        logger.warning(f"_parse_input_files: recovered record '{entry.key}' at line {failed_block.start_line} "
                       f"of {filename} {how}. The file itself is unchanged; `raven-fixbib` writes the repair back.")

    if not lost:
        return
    plural_s = "s" if len(lost) != 1 else ""
    logger.warning(f"_parse_input_files: {len(lost)} record{plural_s} in {filename} could not "
                   f"be parsed as BibTeX, and will be missing from the dataset. Usual cause: unbalanced "
                   f"braces in a field value.")
    for failed_block, _ in lost:
        # A failed block has no parsed key - that is what failing means - but its raw text still begins with
        # the `@type{key,` header line that would have provided one.
        header_line = failed_block.raw.lstrip().split("\n", 1)[0]
        key = bibtex.header_key(header_line) or "?"
        unbalanced = bibtex.unbalanced_field_names(failed_block.raw)
        suspects = f" Suspect field{textutil.plural_s(len(unbalanced))}: {', '.join(unbalanced)}." if unbalanced else ""
        logger.warning(f"_parse_input_files: unparseable record '{key}' at line {failed_block.start_line} "
                       f"of {filename}.{suspects}")

def _parse_input_files(*filenames):
    """Read in and parse BibTeX files `filenames`, and return an `unpythonic.env` containing the parsed data."""
    resolved_filenames = list(uniqify(str(pathlib.Path(fn).expanduser().resolve()) for fn in filenames))

    logger.info(f"Reading input file{'s' if len(resolved_filenames) != 1 else ''}...")
    bibtex_entries_by_filename = {}
    with timer() as tim:
        for j, filename in enumerate(resolved_filenames, start=1):
            _update_status_and_log(f"[{j} out of {len(resolved_filenames)}] Reading {filename}...", log_indent=1)
            filename = str(pathlib.Path(filename).expanduser().resolve())
            library = bibtex.parse_file(filename)
            _report_unparseable_records(filename, library)
            bibtex_entries_by_filename[filename] = library.entries
    logger.info(f"    Done in {tim.dt:0.6g}s.")

    logger.info("Extracting data from input records...")
    parsed_data_by_filename = {}
    dehyphenator = None
    with timer() as tim:
        n_total_entries = sum(len(entries) for entries in bibtex_entries_by_filename.values())
        progress.set_micro_count(n_total_entries)
        for j, (filename, entries) in enumerate(bibtex_entries_by_filename.items(), start=1):
            _update_status_and_log(f"[{j} out of {len(bibtex_entries_by_filename)}] Extracting data from {filename}...", log_indent=1)
            parsed_data_by_filename[filename] = []
            for entry in entries:
                if _is_cancelled():
                    return

                # A record we cannot process costs us that record and nothing else. Bibliographies come
                # from exporters nobody here controls, carrying text nobody here has seen, so the useful
                # guard is not against any particular defect but against the shape they all share: one
                # bad record used to abort the run, discarding every record already processed - an hour
                # of work on a large bibliography - and leaving no way to get past it. Skipping is what
                # a record missing a mandatory field already does; this widens it to anything that
                # throws. The cancellation check stays outside, since that is not a failure.
                try:
                    fields = entry.fields_dict

                    # An incomplete record is not a missing record. A database export can omit any of the
                    # bibliographic fields while carrying the rest — conference proceedings arrive
                    # without authors, and repository deposits without titles — and dropping the entry
                    # loses everything it *did* carry, which for a record with an abstract is the part a
                    # reader forms a view from. So each missing field is named as absent and the record
                    # is kept.
                    #
                    # The one thing it cannot do without is something to read. With neither a title nor
                    # an abstract there is no text at all, and the placeholder is the same string for
                    # every such record — so importing them would build a cluster out of Raven's own
                    # boilerplate rather than out of anything they have in common.
                    if not (("title" in fields and fields["title"].value) or
                            ("abstract" in fields and fields["abstract"].value)):
                        logger.warning(f"_parse_input_files: skipping entry '{entry.key}', "
                                       f"reason: no title and no abstract")
                        progress.tick()
                        continue

                    title = _field_or_placeholder(fields, "title", MISSING_TITLE, entry.key,
                                                  lambda value: common_utils.normalize_whitespace(common_utils.unicodize_basic_markup(value, escape_asterisks=True)))
                    authors_str = _field_or_placeholder(fields, "author", MISSING_AUTHOR, entry.key,
                                                        common_utils.format_bibtex_authors)
                    year = _field_or_placeholder(fields, "year", MISSING_YEAR, entry.key)

                    # abstract is optional
                    if "abstract" in fields and fields["abstract"].value:
                        # First, for the reason `_field_or_placeholder` gives: this is third-party text
                        # bound for an embedder and possibly a prompt, and the dehyphenator and the
                        # markup pass below both read it as text a person would see.
                        abstract = textutil.normalize(fields["abstract"].value)
                        if visualizer_config.dehyphenate:
                            if dehyphenator is None:  # delayed init - load only if needed, on first use
                                dehyphenator = mayberemote.Dehyphenator(allow_local=True,
                                                                        model_name=client_config.dehyphenation_model,
                                                                        device_string=client_config.devices["sanitize"]["device_string"])
                            # Nested inside the record-level guard on purpose, because the two decisions
                            # differ: dehyphenation is cosmetic, so a record it chokes on keeps its
                            # abstract untidied rather than being dropped, where a failure anywhere else
                            # means we do not have a record worth keeping.
                            try:
                                abstract = dehyphenator.dehyphenate(abstract)
                            except Exception as exc:
                                logger.warning(f"_parse_input_files: dehyphenation failed for entry '{entry.key}' "
                                               f"of {filename}, using the abstract as-is. "
                                               f"{type(exc)}: {exc}")
                        abstract = common_utils.unicodize_basic_markup(abstract, escape_asterisks=True)
                        # Last, so the notice is seen in the same form everything downstream will see. Markup
                        # conversion does not produce the copyright sign, but it does strip the grouping braces
                        # around `{\copyright}`, and the stripper knows that spelling too.
                        abstract = textutil.strip_boilerplate(abstract)
                    else:
                        abstract = None

                    # TODO: "keywords" may be populated (though it always isn't). We don't use them anyway, as we extract our own via NLP.
                    # TODO: WOS exports may also have "keywords-plus"
                    # TODO: Preserve what other fields? Or include a full dump of `entry` as-is? Or its `fields_dict`?

                    # Preserving the full author list in BibTeX format allows us to BibTeX export interesting entries from the GUI.
                    # `None` where the record named no authors, rather than the display placeholder: this
                    # is the value a re-export writes back into a `.bib`, and writing our own words there
                    # would put them in somebody's bibliography as though a database had said them.
                    parsed_data_by_filename[filename].append(env(author=authors_str,
                                                                 bibtex_author=fields["author"].value if "author" in fields else None,
                                                                 year=year,
                                                                 title=title,
                                                                 abstract=abstract,
                                                                 doi=_doi_of(fields),
                                                                 url=_url_of(fields)))
                except Exception as exc:
                    logger.warning(f"_parse_input_files: skipping entry '{entry.key}' of {filename}, "
                                   f"which failed to parse. {type(exc)}: {exc}")
                progress.tick()
    n_entries_total = sum(len(entries) for entries in bibtex_entries_by_filename.values())
    logger.info(f"    {n_entries_total} total entries processed.")
    logger.info(f"    Done in {tim.dt:0.6g}s [avg {n_entries_total / tim.dt:0.6g} entries/s].")

    return env(parsed_data_by_filename=parsed_data_by_filename,
               n_entries_total=n_entries_total,
               resolved_filenames=resolved_filenames)


def _field_text(fields, name: str) -> str | None:
    """BibTeX field `name` of a record (`fields`, its `fields_dict`), stripped of whitespace and grouping braces, or
    `None` where the record has none."""
    if name not in fields:
        return None
    text = str(fields[name].value).strip().strip("{}").strip()
    return text or None


def _doi_of(fields) -> str | None:
    """A record's DOI, bare, as "10.1000/xyz123": without a resolver prefix the field may carry, and with LaTeX's
    escapes undone (`_unescape_address`). `None` where it has none."""
    maybe_doi = _field_text(fields, "doi")
    if maybe_doi is None:
        return None
    doi = _unescape_address(maybe_doi)
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", doi, flags=re.IGNORECASE) or None


def _url_of(fields) -> str | None:
    """A record's URL, as a browser takes it: out of a `\\url{...}` or `\\href{...}{...}` the field may wrap it in,
    and with LaTeX's escapes undone (`_unescape_address`). `None` where it has none."""
    if "url" not in fields:
        return None
    # The raw value rather than `_field_text`'s, whose stripping takes every brace off the end, a closing one of a
    # group inside the URL with them. Here only whole groups go: the field's grouping braces, then the wrapper.
    url = str(fields["url"].value).strip()
    while url.startswith("{"):
        url = _braced_group(url, 1).strip()
    maybe_wrapped = re.match(r"\\(?:url|href)\s*\{", url)
    if maybe_wrapped:
        url = _braced_group(url, maybe_wrapped.end())
    return _unescape_address(url).strip() or None


def _braced_group(text: str, start: int) -> str:
    """The contents of the brace group whose opening brace is just before `start` in `text`: up to its matching
    closing brace, an escaped brace (`\\{`) not counting, or to the end where it is not closed."""
    depth, k = 1, start
    while k < len(text):
        if text[k] == "\\":
            k += 2
            continue
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[start:k]
        k += 1
    return text[start:]


def _unescape_address(text: str) -> str:
    """`text`, a DOI or a URL from a `.bib`, with LaTeX's escapes of its special characters undone: `\\%` as `%`,
    `\\_` as `_`, and so on for `& # $ ~ { }`, an empty group after one (`\\~{}`) included."""
    return re.sub(r"\\([%_&#$~{}])(?:\{\})?", r"\1", text)


def _inputs_digest(texts: list[str]) -> str:
    """A digest of the exact texts a cached stage computed over, in order."""
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")  # so that ["ab", "c"] and ["a", "bc"] differ
    return digest.hexdigest()

def _cache_mismatch(maybe_cached_digest: str | None, cached_count: int, texts: list[str]) -> str | None:
    """Why a per-file cache does not describe the records `texts` were made from, or `None` if it does.

    Compared by `_inputs_digest` where the cache stores one. A cache written before the digest was stored
    is compared by row count, which catches a record gained or lost though not one swapped for another.
    """
    # Needed beside the mtime check because a file can yield different records without changing: a parser
    # repair recovers a record that used to be dropped, and a cache judged by mtime alone then holds one
    # row fewer than the records it is paired with, which the 2D clusterer meets as an IndexError.
    if maybe_cached_digest is not None:
        return None if maybe_cached_digest == _inputs_digest(texts) else "cache file describes other records"
    if cached_count != len(texts):
        return f"cache file holds {cached_count} rows for {len(texts)} records"
    return None

def _make_embedder():
    """The configured embedding model, through Raven-server when it answers, else loaded here."""
    return mayberemote.Embedder(allow_local=True,
                                model_name=visualizer_config.embedding_model,
                                device_string=client_config.devices["embeddings"]["device_string"],
                                dtype=client_config.devices["embeddings"]["dtype"])


def _get_highdim_semantic_vectors(input_data):
    """Compute (or read from disk cache) the semantic embedding vectors for the given dataset.

    `input_data`: output of `_parse_input_files`, which see.

    NOTE: The semantic vectors produced by the embedder live on the surface of the unit hypersphere
    in the high-dimensional space - i.e., each vector is a direction in that space. If you need to
    compare them, you can use cosine similarity.
    """
    logger.info("Preparing semantic space...")

    # Caches are per input file, to make it fast to concatenate new files to the dataset.
    embeddings_cache_filenames = {fn: str(common_utils.cache_directory(fn) / "embeddings_cache.npz") for fn in input_data.resolved_filenames}

    all_vectors_by_filename = {}
    embedder = None
    progress.set_micro_count(len(input_data.parsed_data_by_filename))
    for j, (filename, entries) in enumerate(input_data.parsed_data_by_filename.items(), start=1):
        if _is_cancelled():
            return

        _update_status_and_log(f"[{j} out of {len(input_data.parsed_data_by_filename)}] Preparing semantic vectors for {filename}...", log_indent=1)

        # TODO: clear memory between input files to avoid running out of RAM/VRAM when we have lots of files

        # What to embed was arrived at by trying the alternatives: the title alone worked best with mpnet,
        # early snowflake versions used the abstract alone, and the keywords are no good because not every
        # entry has them. Title and abstract together is the best of both.
        all_inputs = [_format_entry_for_analysis(entry) for entry in entries]

        # Check embeddings cache for this input file
        embeddings_cache_filename = embeddings_cache_filenames[filename]
        cache_state = "unknown"
        if os.path.exists(embeddings_cache_filename):
            logger.info(f"        Checking cached embeddings '{embeddings_cache_filename}'...")
            if common_utils.validate_cache_mtime(embeddings_cache_filename, filename):  # is cache valid, judging by mtime
                with timer() as tim:
                    embeddings_cached_data = np.load(embeddings_cache_filename)
                logger.info(f"            Done in {tim.dt:0.6g}s.")
                embedding_model_for_this_cache = embeddings_cached_data["embedding_model"]
                maybe_digest = str(embeddings_cached_data["inputs_digest"]) if "inputs_digest" in embeddings_cached_data else None
                maybe_mismatch = _cache_mismatch(maybe_digest, len(embeddings_cached_data["all_vectors"]), all_inputs)
                if embedding_model_for_this_cache != visualizer_config.embedding_model:
                    cache_state = "cache file has different embedding model"
                elif maybe_mismatch is not None:
                    cache_state = maybe_mismatch
                else:
                    cache_state = "ok"
            else:
                cache_state = "cache file out of date, original file changed"
        else:
            cache_state = "no such file"
        if cache_state == "ok":  # use cache
            logger.info(f"        Using cached embeddings '{embeddings_cache_filename}'...")
            all_vectors = embeddings_cached_data["all_vectors"]
        else:  # no cache
            logger.info(f"        No cached embeddings '{embeddings_cache_filename}', reason: {cache_state}")
            logger.info("        Computing embeddings...")
            if embedder is None:  # delayed init - load only if needed, on first use
                embedder = _make_embedder()
            logger.info("        Encoding...")
            with timer() as tim:
                all_vectors = embedder.encode(all_inputs)
                # Round-trip to force truncation, if needed.
                # This matters to make the "cluster centers" coincide with the original datapoints when clustering is disabled.
                if embedder.is_local():  # TODO: We can only do this when running locally (otherwise, the device can be different from what we expect). What is the correct solution in the remote case?
                    all_vectors = torch.tensor(all_vectors,
                                               device=client_config.devices["embeddings"]["device_string"],
                                               dtype=client_config.devices["embeddings"]["dtype"])
                    all_vectors = all_vectors.detach().cpu().numpy()
            logger.info(f"            Done in {tim.dt:0.6g}s [avg {len(all_inputs) / tim.dt:0.6g} entries/s].")

            logger.info(f"        Caching embeddings for this dataset to '{embeddings_cache_filename}'...")
            with timer() as tim:
                os.makedirs(os.path.dirname(embeddings_cache_filename), exist_ok=True)
                np.savez_compressed(embeddings_cache_filename, all_vectors=all_vectors, embedding_model=visualizer_config.embedding_model,
                                    inputs_digest=_inputs_digest(all_inputs))
            logger.info(f"            Done in {tim.dt:0.6g}s.")
        all_vectors_by_filename[filename] = all_vectors
        progress.tick()
    all_vectors = np.concatenate(list(all_vectors_by_filename.values()))

    return all_vectors


_MAX_REPRESENTATIVES_PER_CLUSTER = 20  # how many points per seed cluster train the dimension reduction

def _cluster_highdim_semantic_vectors(all_vectors, max_n=10000):
    """Cluster the semantic vectors in the high-dimensional space.

    `all_vectors`: output of `_get_highdim_semantic_vectors`, which see.

    `max_n`: int, maximum number of vectors to use for clustering.

             If the dataset is larger than `max_n`, then `max_n` vectors are sampled uniformly at random.

             Typically, in a large dataset, many items are very similar. This improves performance,
             reducing both run time and memory use.

    Return a tuple `(unique_vs, n_clusters)`, where:

        `unique_vs`: Rank-2 `np.array` of shape `[N, highdim]`, a sample of representative vectors,
                     stratified across detected clusters: up to `_MAX_REPRESENTATIVES_PER_CLUSTER`
                     from each, so `N` is at most that times `n_clusters`. `max_n` does not bound it
                     directly — it bounds how many vectors are *fitted*, and so how many clusters
                     there can be to draw from.

        `n_clusters`: `int`, the number of detected clusters.

    NOTE: This is a first-step clustering, which gathers a stratified sample of high-dimensional vectors across the
          detected clusters. The final clustering for visualization is performed later, in 2D.

          This data is better than using just the cluster medoids for training the dimension reduction mapping.
          The `max_n` limit keeps the dimension reduction training reasonably fast.

    When no cluster is detected, `unique_vs` is the vectors fitted themselves, and `n_clusters` is 0. Raises
    `RuntimeError` when there are too few vectors for even one cluster (fewer than the clusterer's minimum
    cluster size).
    """
    _update_status_and_log("Detecting semantic clusters...", log_indent=1)
    logger.info(f"        Full dataset has {len(all_vectors)} data points.")
    with timer() as tim:
        # The semantic vectors represent directions in the latent space, so we can compare them using the cosine metric.
        #
        # `copy` guards the caller's array against in-place modification, which sklearn only ever does to a
        # precomputed distance matrix — never to the raw vectors we pass — so the value cannot change our
        # result. Passed explicitly because sklearn warns until it is: the default flips False -> True in 1.10,
        # and we may as well already be on the far side of that.
        min_cluster_size = 5
        clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=1, cluster_selection_method="leaf", metric="cosine", store_centers="medoid", copy=True)
        # clusterer = HDBSCAN(min_cluster_size=5, min_samples=1, cluster_selection_method="leaf", metric="euclidean", store_centers="medoid", algorithm="kd_tree")
        # clusterer = HDBSCAN(min_cluster_size=20, min_samples=5, metric="cosine", store_centers="medoid")  # n_jobs=6,  # n_jobs=-1,
        if len(all_vectors) <= max_n:
            logger.info(f"        Dataset is small ({len(all_vectors)} ≤ {max_n}), using the full dataset.")
            fit_idxs = np.arange(len(all_vectors), dtype=np.int64)
            fit_vectors = all_vectors
        else:  # Too many (HDBSCAN runs out of memory on 32GB for ~50k).
            # Take a random set of `max_n` entries, and hope we hit all the important clusters.
            #
            # Without replacement, so that the sample really is `max_n` distinct entries. Drawing
            # independently instead would spend roughly a tenth of a 10k-of-50k sample on duplicates,
            # which costs the clusterer that much of the coverage this branch exists to buy.
            logger.info(f"        Dataset is large ({len(all_vectors)} > {max_n}), picking {max_n} random entries for cluster detection.")
            fit_idxs = np.random.choice(len(all_vectors), size=max_n, replace=False)
            fit_vectors = all_vectors[fit_idxs]

        dyn.maybe_update_status(f"Detecting semantic clusters using {len(fit_vectors)} samples...")
        clusterer.fit(fit_vectors)
        unique_vs = clusterer.medoids_
        n_clusters = np.shape(unique_vs)[0]
        n_outliers = sum(clusterer.labels_ == -1)

        # Pick representative points for training the dimension reduction.
        if n_clusters > 0:
            logger.info(f"        Detected {n_clusters} seed clusters in high-dimensional space, with {n_outliers} outlier data points (out of {len(fit_vectors)} data points used).")

            # Instead of using the medoids, pick a few random representative points from each cluster. We just take the first up-to-k points for now.
            # TODO: This discards the medoids (`clusterer.medoids_`). Include them, too?
            points_by_cluster = [all_vectors[fit_idxs[clusterer.labels_ == label]] for label in range(n_clusters)]  # gather sublists by cluster, discard outliers (label -1)
            samples_by_cluster = [points[:_MAX_REPRESENTATIVES_PER_CLUSTER, :] for points in points_by_cluster]
            unique_vs = np.concatenate(samples_by_cluster)
            logger.info(f"        Picked a total of {len(unique_vs)} representative points from the detected seed clusters.")
        elif len(fit_vectors) >= min_cluster_size:
            # Spread out rather than too small: no cluster held, so there is no stratum to sample from, and
            # the vectors fitted are themselves the training set.
            logger.info(f"        No clusters detected in high-dimensional data; training the dimension reduction on all {len(fit_vectors)} data points used.")
            unique_vs = fit_vectors
        else:
            logger.info("        No clusters detected in high-dimensional data. Cannot train dimension reduction for this dataset. Canceling.")
            raise RuntimeError("No clusters detected in high-dimensional data. Cannot train dimension reduction for this dataset. Canceling.")
    logger.info(f"        Done in {tim.dt:0.6g}s.")

    return unique_vs, n_clusters


def _reduce_dimension(unique_vs, n_clusters, all_vectors):
    """Reduce the dimensionality of the semantic vectors from the high-dimensional space into 2D.

    `unique_vs`: output of `_cluster_highdim_semantic_vectors`, which see: the sample UMAP is fitted on. `None` for
                 t-SNE, which is fitted on every entry.
    `n_clusters`: output of `_cluster_highdim_semantic_vectors`, which see. `None` for t-SNE.
    `all_vectors`: output of `_get_highdim_semantic_vectors`, which see.

    Returns `lowdim_data`, a rank-2 `np.array` of shape `[N, 2]`, containing a 2D point for each entry.
    In the 2D representation, semantically similar entries are mapped near each other, facilitating
    semantic exploration.

    NOTE: The only structure in the resulting 2D map is that similar entries appear near each other.
          Long distances in the 2D map are meaningless. Similarly, gaps are meaningless.

    NOTE: It is meaningless to try to interpolate between clusters to guess what could be there.
          This is not a projection of a metric space, but rather just an arbitrary, compressed
          representation of a given dataset. Essentially, the high-dimensional data manifold
          (in this case, hypersphere surface) is forcibly crumpled into a planar 2D representation,
          using the available plot area efficiently.

    t-SNE is fitted on every entry, centered as the agglomerative clustering centers them. UMAP is fitted on the
    representative sample and the rest of the dataset placed by it, which is what keeps UMAP's run time bearable.
    """
    logger.info("Dimension reduction for visualization...")
    _update_status_and_log(f"Loading dimension reduction library for '{visualizer_config.vis_method}'...", log_indent=1)
    progress.set_micro_count(3)  # load library, train mapping, apply mapping
    with timer() as tim:
        if visualizer_config.vis_method == "tsne":
            # t-distributed Stochastic Neighbor Embedding
            #
            # We use the empirical settings by Gove et al. (2022) that generally (across 691 different datasets)
            # prioritize accurate neighbors (rather than accurate distances).
            #
            # Gove et al. write:
            #
            #   If those hyperparameters don’t produce good visualizations, try using perplexity in the range 2-16,
            #   exaggeration in the range 1-8, and learning rate in the range 10-640. We found that accurate visualizations
            #   tended to have hyperparameters in these ranges. To guide your exploration, you can first try perplexity
            #   near 16 or n/100 (where n is the number of data points); exaggeration near 1; and learning rate near 10 or n/12.
            #
            # Blog post, with link to preprint PDF (Gove et al., 2022. New Guidance for Using t-SNE: Alternative Defaults,
            # Hyperparameter Selection Automation, and Comparative Evaluation):
            #   https://twosixtech.com/new-guidance-for-using-t-sne/
            #
            # See also Böhm et al. (2022), which discusses the similarities between the nonlinear projections produced by
            # t-SNE, UMAP, and laplacian eigenmaps.
            #   https://arxiv.org/abs/2007.08902
            #
            # See also:
            #   https://pgg1610.github.io/blog_fastpages/python/data-visualization/2021/02/03/tSNEvsUMAP.html
            #
            # Fitted on every entry, not on a sample placed with `transform`: on a crowded corpus the sample (from the
            # high-dimensional seed pass) is thin, and the map then loses most of the cluster structure. Measured in
            # `investigations/highdim-clustering/` ("The 2D map"): neighbour agreement with the high-D clusters 0.31
            # from the sample, 0.58 from every entry; a full fit with FFT gradients took 12 s at 12k entries.
            import openTSNE
            trans = openTSNE.TSNE(n_components=2,
                                  perplexity=max(16.0, len(all_vectors) / 100.0),
                                  exaggeration=1.0,
                                  learning_rate=10.0,
                                  metric="cosine",
                                  n_iter=500,
                                  negative_gradient_method="fft",
                                  n_jobs=8,
                                  random_state=42)
        elif visualizer_config.vis_method == "umap":
            # UMAP (Uniform Manifold Approximation and Projection) assumes that the data is uniformly distributed
            # on a Riemannian manifold; the Riemannian metric is locally constant (at least approximately);
            # and that the manifold is locally connected. It attempts to preserve the topological structure
            # of this manifold.
            #
            # When the assumptions hold, it typically produces very nice-looking results, but it is
            # very, very much (multiple times) slower than t-SNE. See the link to Böhm et al. (2022) above;
            # with appropriate hyperparameter values, t-SNE can produce results that look like those from UMAP.
            #
            # See McInnes et al. (2020, revised v3 of paper originally published in 2018):
            #   https://arxiv.org/abs/1802.03426
            #
            # NOTE: UMAP needs to load TensorFlow, whereas the rest of the importer uses PyTorch.
            import umap
            trans = umap.UMAP(n_components=2,
                              # n_neighbors=max(1, len(unique_vs) // 2),
                              n_neighbors=100,
                              metric="cosine",
                              min_dist=0.8,
                              # n_jobs=20,
                              random_state=42,
                              low_memory=False)
        else:
            raise ValueError(f"Unknown `config.vis_method` '{visualizer_config.vis_method}'; valid: 'tsne', 'umap'; please check your `raven/visualizer/config.py` and restart the app.")
    progress.tick()
    logger.info(f"        Done in {tim.dt:0.6g}s.")

    if _is_cancelled():
        return

    if visualizer_config.vis_method == "tsne":
        with timer() as tim:
            _update_status_and_log(f"Mapping the full dataset into 2D [n = {len(all_vectors)}]...", log_indent=1)
            lowdim_data = np.asarray(trans.fit(_centered(all_vectors)))
        progress.tick()
        progress.tick()
        logger.info(f"        Done in {tim.dt:0.6g}s.")
        return lowdim_data

    with timer() as tim:
        _update_status_and_log(f"Learning dimension reduction into 2D from the detected {n_clusters} semantic clusters, using {len(unique_vs)} representative points...", log_indent=1)
        trans = trans.fit(unique_vs)
    progress.tick()
    logger.info(f"        Done in {tim.dt:0.6g}s.")

    if _is_cancelled():
        return

    with timer() as tim:
        _update_status_and_log(f"Applying learned dimension reduction to full dataset [n = {len(all_vectors)}]...", log_indent=1)
        lowdim_data = trans.transform(all_vectors)
        # lowdim_reprs = trans.transform(unique_vs)  # DEBUG: where did our representative points end up in the 2D representation?
    progress.tick()
    logger.info(f"        Done in {tim.dt:0.6g}s.")

    return lowdim_data


CLUSTERING_METHODS = ("hdbscan_2d", "agglomerative", "llm")


def _centered(vectors) -> np.ndarray:
    """`vectors` normalized, the corpus mean direction removed, and normalized again, as `float64`.

    Embeddings share a large common component, which crowds every cosine similarity into a narrow band; removing it
    widens the range a clustering or a map works over. Measured in `investigations/highdim-clustering/` (finding 7).
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    vectors = vectors - vectors.mean(axis=0, keepdims=True)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


#: How many of a record's nearest neighbours `_cluster_purities` looks at, at most.
PURITY_MAX_NEIGHBOURS = 10


def _cluster_purities(all_vectors, labels) -> tuple[list[float | None], float | None]:
    """How much each cluster's members have their nearest neighbours inside it, and the same for the dataset.

    `all_vectors`: rank-2 `np.array` of shape `[N, highdim]`, as `_get_highdim_semantic_vectors` returns.
    `labels`: each record's cluster ID, -1 for an outlier.

    For a record in a cluster of `s` members, its share is the fraction of its `k = min(s - 1,
    PURITY_MAX_NEIGHBOURS)` nearest neighbours, in the centered embedding space by cosine, that are in its cluster.
    A cluster's purity is its members' mean share, and the dataset's is the mean share over every record in a
    cluster.

    Returns `(cluster_purities, maybe_dataset_purity)`: a list indexed by cluster ID, `None` for a cluster of one
    (which has no neighbours of its own to count), and `None` for the dataset when no record is in a cluster.
    """
    from sklearn.neighbors import NearestNeighbors

    labels = np.asarray(labels)
    n_clusters = int(labels.max()) + 1 if len(labels) else 0
    if n_clusters == 0:
        return [], None
    vectors = _centered(all_vectors)
    n_neighbors = min(PURITY_MAX_NEIGHBOURS + 1, len(vectors))
    _, neighbours = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine").fit(vectors).kneighbors(vectors)
    shares_by_cluster: list[list[float]] = [[] for _ in range(n_clusters)]
    for cluster_id in range(n_clusters):
        members = np.where(labels == cluster_id)[0]
        k = min(len(members) - 1, PURITY_MAX_NEIGHBOURS)
        if k < 1:
            continue
        for idx in members:
            # A record need not come first among its own neighbours: an identical record ties with it.
            others = [j for j in neighbours[idx] if j != idx][:k]
            shares_by_cluster[cluster_id].append(float(np.isin(others, members).mean()))
    cluster_purities = [float(np.mean(shares)) if shares else None for shares in shares_by_cluster]
    all_shares = [share for shares in shares_by_cluster for share in shares]
    return cluster_purities, (float(np.mean(all_shares)) if all_shares else None)


def _agglomerative_labels(all_vectors, *, n_clusters, min_cluster_size, min_mean_cluster_size):
    """Cluster labels from agglomerative clustering of the high-dimensional vectors.

    `all_vectors`: rank-2 `np.array` of shape `[N, highdim]`, as `_get_highdim_semantic_vectors` returns.
    `n_clusters`: where to cut the tree, at most; see `min_mean_cluster_size`.
    `min_cluster_size`: a cluster smaller than this is not a topic anyone would read, so its members become
                        outliers.
    `min_mean_cluster_size`: the cut is lowered, for a small dataset, so that clusters hold at least this many
                             records on average: `min(n_clusters, N // min_mean_cluster_size)`, and at least one.

    Returns a rank-1 `np.array` of cluster IDs, numbered from 0 by order of first appearance in the data, with
    outliers marked -1.
    """
    from sklearn.cluster import AgglomerativeClustering

    if len(all_vectors) < 2:
        return np.full(len(all_vectors), -1, dtype=np.int64)
    # The method and the cut below are the ones measured in `investigations/highdim-clustering/`.
    vectors = _centered(all_vectors)
    # Without the lowering, a fixed cut splits a small corpus into fragments under `min_cluster_size`, and every
    # record comes out an outlier: a corpus of 117 records had no cluster at all at a cut of 100.
    n_clusters = max(1, min(n_clusters, len(vectors) // min_mean_cluster_size))
    raw = AgglomerativeClustering(n_clusters=n_clusters,
                                  metric="cosine",
                                  linkage="average").fit_predict(vectors)

    # Agglomerative assigns every point, so it has no outliers of its own: a cut deep enough to be useful leaves a
    # tail of two- and three-member clusters, which are shown as outliers rather than as topics.
    labels = np.full(len(raw), -1, dtype=np.int64)
    sizes = collections.Counter(raw.tolist())
    renumber = {}
    for idx, cluster in enumerate(raw.tolist()):
        if sizes[cluster] >= min_cluster_size:
            labels[idx] = renumber.setdefault(cluster, len(renumber))
    return labels


def _cluster_vis_data(input_data, lowdim_data, all_vectors):
    """Find the clusters the map shows, by the method `visualizer_config.clustering_method` names: `"hdbscan_2d"` or
    `"agglomerative"`. (`"llm"` finds the map as well as the clusters, so it is `_cluster_with_llm`.)

    `input_data`: output of `_parse_input_files`, which see.
    `lowdim_data`: output of `_reduce_dimension`, which see. What `"hdbscan_2d"` clusters.
    `all_vectors`: output of `_get_highdim_semantic_vectors`, which see. What `"agglomerative"` clusters.

    Returns (`vis_data`, `labels`, `n_vis_clusters`, `n_vis_outliers`), where:
        - `vis_data`: list, concatenated entries from all input files in `input_data` (this is what the visualizer reads)
        - `labels`: rank-1 `np.array`, cluster ID (0-based) for each item in `vis_data`. Outliers get the cluster ID -1.
        - `n_vis_clusters`: int, how many clusters were detected
        - `n_vis_outliers`: int, how many data points were left without any cluster

    Mutates `input_data`, adding the fields `item.cluster_id` and `item.cluster_probability` (confidence value;
    `"agglomerative"` has none, so it is 1.0 for a cluster's members and 0.0 for an outlier).
    """
    if _configured_clustering_method() not in CLUSTERING_METHODS:
        raise ValueError(f"_cluster_vis_data: unknown `clustering_method` {_configured_clustering_method()!r}; "
                         f"expected one of {CLUSTERING_METHODS}")
    method = _effective_clustering_method()
    if method == "llm":
        raise ValueError("_cluster_vis_data: `clustering_method = \"llm\"` makes the map too; use `_cluster_with_llm`")

    # Concatenate data from individual input files into one large dataset. This is what we will visualize.
    vis_data = list(itertools.chain.from_iterable(input_data.parsed_data_by_filename.values()))

    with timer() as tim:
        if method == "hdbscan_2d":
            # Judging by paper titles in the test dataset, the initial high-dimensional clustering (and then training the dimension
            # reduction using those points) seems to "seed" the 2D clusters reasonably, so that the t-SNE fit, using the representative
            # points only, maps the full dataset into the 2D space in a semantically sensible manner.
            _update_status_and_log("Detecting clusters in 2D semantic map...", log_indent=1)
            # On `copy`, see the semantic clustering pass; same reasoning, and the same no-op.
            vis_clusterer = HDBSCAN(min_cluster_size=10, min_samples=2, cluster_selection_method="leaf", metric="euclidean", store_centers="medoid", copy=True)
            vis_clusterer.fit(lowdim_data)
            labels = vis_clusterer.labels_
            probabilities = vis_clusterer.probabilities_
        else:
            _update_status_and_log("Detecting clusters in the high-dimensional semantic space...", log_indent=1)
            labels = _agglomerative_labels(all_vectors,
                                           n_clusters=visualizer_config.clustering_n_clusters,
                                           min_cluster_size=visualizer_config.clustering_min_cluster_size,
                                           min_mean_cluster_size=visualizer_config.clustering_min_mean_cluster_size)
            probabilities = (labels != -1).astype(np.float64)
        n_vis_clusters = len(set(labels.tolist()) - {-1})
        n_vis_outliers = int(np.sum(labels == -1))
        # Tag the data points with the cluster IDs. Outliers get the tag -1.
        for idx, entry in enumerate(vis_data):
            entry.cluster_id = labels[idx]
            entry.cluster_probability = probabilities[idx]
        if n_vis_clusters > 0:
            logger.info(f"        Detected {n_vis_clusters} clusters ({method}), with {n_vis_outliers} outlier data points (out of {len(vis_data)} data points total).")
    logger.info(f"        Done in {tim.dt:0.6g}s.")

    return vis_data, labels, n_vis_clusters, n_vis_outliers


def _cluster_with_llm(input_data):
    """Group the dataset into themes with an LLM, and lay the themes out as circles: `"llm"` clustering.

    `input_data`: output of `_parse_input_files`, which see.

    Returns (`vis_data`, `labels`, `n_vis_clusters`, `n_vis_outliers`, `lowdim_data`, `themes`): the first four as
    `_cluster_vis_data` returns them, `lowdim_data` the made-up map in place of a dimension reduction, and
    `themes` the grouping, each with its name, description and every placement (`raven.visualizer.llmclustering`).

    Mutates `input_data` as `_cluster_vis_data` does, `cluster_probability` being 1.0 for a theme's members.

    Raises `llmclustering.PromptTooLarge` when the dataset does not fit in one prompt.
    """
    from . import llmclustering  # noqa: PLC0415 -- deferred: needed only by this method

    _update_status_and_log("Grouping the dataset into themes with the LLM...", log_indent=1)
    vis_data = list(itertools.chain.from_iterable(input_data.parsed_data_by_filename.values()))
    with timer() as tim:
        labels, lowdim_data, themes = llmclustering.cluster(llm_settings, vis_data,
                                                            maybe_aim=dyn.clustering_aim)
        n_vis_clusters = len(themes)
        n_vis_outliers = int(np.sum(labels == -1))
        for idx, entry in enumerate(vis_data):
            entry.cluster_id = labels[idx]
            entry.cluster_probability = 0.0 if labels[idx] == -1 else 1.0
        logger.info(f"        The LLM found {n_vis_clusters} themes, placing all but {n_vis_outliers} of {len(vis_data)} data points.")
    logger.info(f"        Done in {tim.dt:0.6g}s.")
    return vis_data, labels, n_vis_clusters, n_vis_outliers, lowdim_data, themes


def _field_or_placeholder(fields, name: str, placeholder: str, entry_key: str, transform=None) -> str:
    """One bibliographic field of a record, or a placeholder naming it as absent.

    `transform` is applied to a value that is present — whitespace normalization for a title, name
    formatting for an author list — and never to the placeholder, which is already the text to display.

    The absence is logged per record rather than counted, because the two questions a reader has about an
    import are *how many* and *which ones*, and only the second lets them go and look.
    """
    if name in fields and fields[name].value:
        value = fields[name].value
        result = transform(value) if transform is not None else value
        # A bibliography is somebody else's text — a publisher's export, a database's — and it ends up
        # embedded, keyworded and, where the config asks for it, in a prompt. So it gets the defensive
        # normalization the web paths get, at the point it enters rather than at each place that reads it.
        #
        # After the transform rather than before, because a field's raw value is not always a string:
        # `author` arrives as a list of parsed name parts, and normalizing that is not a thing one can do.
        # Every transform returns display text, so this catches all of them at one point.
        return textutil.normalize(result)
    logger.warning(f"_parse_input_files: entry '{entry_key}' has no {name}; "
                   f"importing it as {placeholder}")
    return placeholder


def is_missing_field(value: str) -> bool:
    """Whether a field holds one of Raven's placeholders rather than something a database actually said.

    Worth asking wherever a field is *computed with* rather than shown. `_analysis_title` is the caller
    today; the one that makes this public is the Visualizer's planned date-range filter, which will meet
    `MISSING_YEAR` in a field that is otherwise a bare four-digit number on essentially every record a
    database exports. A filter parsing `year` needs a branch for a value it cannot read either way; this
    is how it tells ours from a database's own oddity.
    """
    return value in MISSING_FIELD_PLACEHOLDERS


def _analysis_title(entry: env) -> str:
    """The entry's title as the analysis stages should see it: empty where Raven supplied the placeholder.

    `MISSING_TITLE` is our word rather than the record's, so handing it to the embedder or the keyword
    extractor would have Raven analyzing its own boilerplate. That is not merely noise: it is the *same*
    boilerplate for every such record, so it would pull them together into a cluster whose members have
    nothing in common but a field their database omitted.
    """
    return "" if is_missing_field(entry.title) else entry.title


def _format_entry_for_analysis(entry: env) -> str:
    """The text of an entry, for any stage that reads it for meaning — vectorization, keyword extraction.

    Three cases, because a record can be missing either half: title and abstract are joined by a full stop
    and a blank line, and either one alone is used as it stands. Authors and year are left out; they say
    who and when rather than what, and neither stage is asking that.

    `_parse_input_files` refuses a record with neither, so the result is never empty.
    """
    title = _analysis_title(entry)
    if title and entry.abstract:
        return title + ".\n\n" + entry.abstract
    return title or entry.abstract


def _format_entry_for_keyword_extraction(entry: env) -> str:
    """Format a BibTeX entry into plain text for the keyword extraction step.

    Output format:

        If the entry has both a title and an abstract:

            Entry title here.

            Blah blah blah...
            Blah blah...

        The full-stop and the two newlines after the title are added.

        If the entry has only one of them — no abstract, or a title its database omitted:

            Entry title or abstract here

    Two changes on the way, both for the keyword extraction's sake: a title in Title Case or ALL CAPS is
    lowercased (`keyphrases.sentence_case`), and the whole is Unicode-NFKC-normalized ("TiO₂" to "TiO2").

    Note that authors and year are never mentioned.
    This is because they are not relevant for keyword extraction.
    """
    title = keyphrases.sentence_case(_analysis_title(entry))
    text = title + ".\n\n" + entry.abstract if title and entry.abstract else title or entry.abstract
    return keyphrases.nfkc(text)


def _extract_keywords(input_data, max_vis_kw=6):
    """Extract keywords for the dataset.

    This is based on a combination of word frequency analysis (ignoring stopwords) and named entity recognition (NER),
    the latter powered by a NLP model.

    `input_data`: output of `_parse_input_files`, which see.
    `max_vis_kw`: how many highest-frequency keywords (after ignoring stopwords) to keep for `item.vis_keywords` (see below).

    Returns a `dict`: `{keyword0: count0, ...}`, sorted by number of occurrences, descending.
    The counts are measured across the whole dataset.

    Additionally, `input_data` is mutated to add the keyword fields to each item:
        `item.keywords` is in the same format as the return value of `_extract_keywords` (but for keywords of that one item).
        `item.entities` is a `set` of `str`, because entities do not have the number of occurrences available.
        `item.vis_keywords` is a `list` of `str`, which contains the `max_vis_kw` highest-frequency keywords in that item,
                            and all detected named entities that did not already occur among those highest-frequency keywords.

    and a field to `input_data` itself:
        `input_data.keyphrases` is a `list`, one item per record in the order the input files' records are
                                concatenated in, each `keyphrases.extract`'s output for that record. What the
                                `"phrases"` cluster keywords are made from. Kept here rather than on the records,
                                so that it does not go into the dataset file.

    The per-item `keywords` are what the word cloud sums over a selection.
    """
    logger.info("NLP analysis...")

    # Caches are per input file, so that it is fast to concatenate new files to the dataset.
    nlp_cache_filenames = {fn: str(common_utils.cache_directory(fn) / "nlp_cache.pickle") for fn in input_data.resolved_filenames}
    nlp_cache_version = 2  # 2: the records' keyphrase candidates
    input_data.keyphrases = []

    all_keywords_by_filename = {}
    nlp = None
    progress.set_micro_count(len(input_data.parsed_data_by_filename))
    for j, (filename, entries) in enumerate(input_data.parsed_data_by_filename.items(), start=1):
        if _is_cancelled():
            return

        _update_status_and_log(f"[{j} out of {len(input_data.parsed_data_by_filename)}] NLP analysis for {filename}...", log_indent=1)

        all_texts_for_nlp_for_this_file = [_format_entry_for_keyword_extraction(entry) for entry in entries]

        nlp_cache_filename = nlp_cache_filenames[filename]
        cache_state = "unknown"
        if os.path.exists(nlp_cache_filename):
            logger.info(f"        Checking cached NLP data '{nlp_cache_filename}'...")
            if common_utils.validate_cache_mtime(nlp_cache_filename, filename):  # is cache valid, judging by mtime
                with timer() as tim:
                    with open(nlp_cache_filename, "rb") as nlp_cache_file:
                        nlp_cached_data = pickle.load(nlp_cache_file)
                logger.info(f"            Done in {tim.dt:0.6g}s.")
                maybe_mismatch = _cache_mismatch(nlp_cached_data.get("inputs_digest"), len(nlp_cached_data["entry_keywords"]),
                                                 all_texts_for_nlp_for_this_file)
                if nlp_cached_data["version"] != nlp_cache_version:
                    cache_state = f"cache file has version {nlp_cached_data['version']}, expected {nlp_cache_version}"
                elif nlp_cached_data.get("keyphrase_extraction_version") != keyphrases.EXTRACTION_VERSION:
                    cache_state = "cache file's keyphrases were extracted by another version"
                elif maybe_mismatch is not None:
                    cache_state = maybe_mismatch
                else:
                    cache_state = "ok"
            else:
                cache_state = "cache file out of date, original file changed"
        else:
            cache_state = "no such file"
        if cache_state == "ok":
            logger.info(f"        Using cached NLP data {nlp_cache_filename}...")
            all_keywords_for_this_file = nlp_cached_data["all_keywords"]
            entry_keywords_for_this_file = nlp_cached_data["entry_keywords"]
            entry_entities_for_this_file = nlp_cached_data["entry_entities"]
            entry_keyphrases_for_this_file = nlp_cached_data["entry_keyphrases"]
            logger.info(f"        {len(all_keywords_for_this_file)} keywords collected from {filename} (cached).")

            all_keywords_by_filename[filename] = all_keywords_for_this_file
        else:
            logger.info(f"        No cached NLP data '{nlp_cache_filename}', reason: {cache_state}")
            logger.info("        Extracting keywords...")
            if nlp is None:
                _update_status_and_log("Loading NLP pipeline for keyword analysis...", log_indent=2)
                nlp = mayberemote.NLP(allow_local=True,
                                      model_name=visualizer_config.spacy_model,
                                      device_string=client_config.devices["nlp"]["device_string"])
                _update_status_and_log(f"[{j} out of {len(input_data.parsed_data_by_filename)}] NLP analysis for {filename}...", log_indent=1)  # restore old message  # TODO: DRY log messages

            logger.info("        Computing keyword set...")
            logger.info(f"            Running NLP pipeline for data from {filename}...")
            with timer() as tim:
                # The pipe-batched version processed about 25 entries per second on an RTX 3070 Ti mobile GPU.
                # TODO: Can we minibatch the NLP pipelining to save VRAM when using the Transformers model?
                # all_docs_for_this_file = [nlp.analyze(text) for text in all_texts_for_nlp_for_this_file]
                all_docs_for_this_file = nlp.analyze(all_texts_for_nlp_for_this_file)
                # all_docs_for_this_file = []
                # for j, text in enumerate(all_texts_for_nlp_for_this_file):
                #     if j % 100 == 0:
                #         logger.info(f"    {j + 1} out of {len(all_texts_for_nlp_for_this_file)}...")
                #     all_docs_for_this_file.append(nlp.analyze(text))
            logger.info(f"                Done in {tim.dt:0.6g}s [avg {input_data.n_entries_total / tim.dt:0.6g} entries/s].")

            # TODO: Should we trim the keywords across the whole dataset? We currently trim each input file separately.
            logger.info(f"            Frequency analysis across all documents from NLP pipeline results for data from {filename}...")
            with timer() as tim:
                all_keywords_for_this_file = nlptools.count_frequencies(all_docs_for_this_file,
                                                                        stopwords=extended_stopwords)
                all_keywords_for_this_file = dict(sorted(all_keywords_for_this_file.items(), key=lambda kv: -kv[1]))  # sort by number of occurrences, descending
                # all_keywords_for_this_file = " ".join(sorted(all_keywords_for_this_file.keys()))
                # logger.info(f"keywords collected from {filename}: {all_keywords_for_this_file}")  # DEBUG
            logger.info(f"                Done in {tim.dt:0.6g}s.")

            logger.info(f"        {len(all_keywords_for_this_file)} keywords collected from {filename}.")
            all_keywords_by_filename[filename] = all_keywords_for_this_file

            # logger.info(f"Keywords for {filename}, in order of frequency (descending):")
            # logger.info(all_keywords_for_this_file)
            # logger.info("The same keywords, alphabetically:")
            # alphabetized_keywords_debug = dict(sorted(all_keywords_for_this_file.items(), key=lambda kv: kv[0]))
            # logger.info(", ".join(alphabetized_keywords_debug.keys()))  # DEBUG

            # Per-document analysis.
            logger.info(f"        Per-document frequency analysis and NER (named entity recognition) for data from {filename}...")
            fa_times = []
            ner_times = []
            with timer() as tim:
                entry_keywords_for_this_file = []
                entry_entities_for_this_file = []
                entry_keyphrases_for_this_file = []
                for entry, doc in zip(entries, all_docs_for_this_file):
                    if _is_cancelled():
                        return

                    # This is essentially just dumb occurrence counting, aided by an extended list of stopwords manually tuned for scientific texts.
                    # Everything smarter occurs further below, in `_collect_cluster_keywords`, where we actually analyze this data to ignore uselessly
                    # common words (when determining keywords for clusters).

                    # Frequency analysis.
                    with timer() as tim2:
                        kws = nlptools.count_frequencies(doc,
                                                         stopwords=extended_stopwords)
                    fa_times.append(tim2.dt)

                    # Named entity recognition (NER).
                    # TODO: Update named entities to the cluster keywords, too. The thing is, we don't have frequency information for named entities, so we can't decide which are the most relevant ones. TODO: Now we do. Fix this.
                    with timer() as tim2:
                        ents = set(nlptools.detect_named_entities(doc,
                                                                  stopwords=extended_stopwords).keys())
                    ner_times.append(tim2.dt)

                    # for cache saving (and unified handling)
                    entry_keywords_for_this_file.append(kws)
                    entry_entities_for_this_file.append(ents)
                    entry_keyphrases_for_this_file.append(keyphrases.extract(doc, stopwords=extended_stopwords))
            logger.info(f"            Done in {tim.dt:0.6g}s (frequency analysis {math.fsum(fa_times):0.6g}s, NER {math.fsum(ner_times):0.6g}s).")

            # Save into cache
            logger.info(f"        Caching NLP data '{nlp_cache_filename}'...")
            with timer() as tim:
                nlp_cached_data = {"version": nlp_cache_version,
                                   "keyphrase_extraction_version": keyphrases.EXTRACTION_VERSION,
                                   "entry_keywords": entry_keywords_for_this_file,
                                   "entry_entities": entry_entities_for_this_file,
                                   "entry_keyphrases": entry_keyphrases_for_this_file,
                                   "all_keywords": all_keywords_for_this_file,
                                   "inputs_digest": _inputs_digest(all_texts_for_nlp_for_this_file)}
                os.makedirs(os.path.dirname(nlp_cache_filename), exist_ok=True)
                with open(nlp_cache_filename, "wb") as nlp_cache_file:
                    pickle.dump(nlp_cached_data, nlp_cache_file)
            logger.info(f"            Done in {tim.dt:0.6g}s.")

        # Populate the detected keywords and named entities into the parsed data items.
        #
        logger.info(f"        Tagging data from {filename} with keywords...")
        with timer() as tim:
            for entry, kws, ents in zip(entries, entry_keywords_for_this_file, entry_entities_for_this_file):
                entry.keywords = kws  # counter
                entry.entities = ents  # no frequency information, so just a set
            input_data.keyphrases.extend(entry_keyphrases_for_this_file)
        logger.info(f"            Done in {tim.dt:0.6g}s.")
        progress.tick()

    # Merge the keyword data from all input files.
    #
    _update_status_and_log("Combining keywords from all input files...", log_indent=1)
    with timer() as tim:
        all_keywords = collections.defaultdict(lambda: 0)
        for filename, kws in all_keywords_by_filename.items():
            logger.info(f"        Combining keywords from {filename}...")
            for kw, count in kws.items():
                all_keywords[kw] += count
        all_keywords = dict(sorted(all_keywords.items(), key=lambda kv: -kv[1]))  # sort by number of occurrences, descending
    logger.info(f"        Done in {tim.dt:0.6g}s.")
    logger.info(f"        {len(all_keywords)} unique keywords collected across the whole dataset.")

    logger.info("        Top 20 keywords across the whole dataset (in order of decreasing frequency):")
    for k, (kw, count) in enumerate(islice(all_keywords.items())[:20], start=1):
        logger.info(f"            {k:2d}. {kw} ({count})")

    # Postprocess the keywords, for use in visualization.
    #
    # This part is cheap, so we always recompute it, so that we can mod the algorithm easily.
    #
    # TODO: Currently the visualization keywords for individual entries (`entry.vis_keywords`) are unused. We use vis keywords for clusters, computed further below.
    #
    _update_status_and_log("Tagging data with visualization keywords...", log_indent=1)
    with timer() as tim:
        for filename, entries in input_data.parsed_data_by_filename.items():
            logger.info(f"        Tagging visualization keywords for {filename}...")
            for entry in entries:
                kws = entry.keywords
                ents = entry.entities

                # Find the highest-frequency keywords for this entry.
                kws = {k: v for k, v in kws.items() if k in all_keywords}  # Drop keywords that did not appear in the trimmed keyword analysis across the whole dataset.
                kws = list(sorted(kws.keys(),
                                  key=lambda word: all_keywords.get(word, 0),  # sort by frequency in full corpus, descending
                                  reverse=True))
                kws = kws[:max_vis_kw]

                # Add in the named entities.
                ents = {x for x in ents if x.lower() not in kws}  # omit entities already present in the highest-frequency keywords
                ents = list(sorted(ents))

                # Human-readable list of the most important detected keywords for this entry. Currently unused.
                entry.vis_keywords = kws + ents
    logger.info(f"        Done in {tim.dt:0.6g}s.")

    # for filename, entries in parsed_data_by_filename.items():  # DEBUG - prints the full dataset!
    #    for entry in entries:
    #        logger.info(f"{entry.author} ({entry.year}): {entry.title}")
    #        logger.info(f"    {entry.abstract}" if entry.abstract else "[no abstract]")
    #
    #        logger.info(f"    {entry.vis_keywords}")
    #        logger.info("")

    return all_keywords

# A keyword is a noun phrase. These bounds are what separates one from the failure mode actually seen -
# the model answering with a bulleted prose summary instead of a list, despite the prompt saying that a
# program would read the result. Generous on purpose: the longest real keyword observed across five
# corpora is 43 characters ("Artificial Intelligence in Higher Education"), and no cluster produced more
# than a dozen.
_MAX_KEYWORD_LENGTH = 80
_MAX_KEYWORDS_PER_CLUSTER = 25


def _parse_keyword_list(reply):
    """Parse an LLM keyword reply.

    `reply`: the model's answer to `config.clusters_llm_keyword_extraction_prompt`.

    Returns:
        - a `list` of `str`, the keywords, when the reply is a keyword list;
        - `[]` when the model declined, having answered with its failure sentinel. That is a valid
          answer to the question and there is nothing to retry;
        - `None` when the reply is not a keyword list at all, which is worth another attempt.

    The distinction between the last two is the point. Measured across 338 clusters of five corpora, one
    reply came back as bulleted prose - rare, and left unchecked it becomes twenty-odd sentence fragments
    recorded as a cluster's keywords. Ranking by rarity would then put them first, since a fragment
    occurs in exactly one cluster, so the failure is promoted rather than buried.
    """
    reply = reply.strip()
    if reply.lower() == "keyword extraction failed":
        return []
    keywords = [keyword.strip() for keyword in reply.split(",") if keyword.strip()]
    if not keywords or len(keywords) > _MAX_KEYWORDS_PER_CLUSTER:
        return None
    if any(len(keyword) > _MAX_KEYWORD_LENGTH or "\n" in keyword for keyword in keywords):
        return None
    return keywords


_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(.*)$")  # "- ", "* ", "\u2022 " (BULLET), "1. ", "1) "
# A heading that names the keywords, as in "Keywords:", "**Suggested keywords:**", "Recommended cluster keywords:",
# with what may follow it on the same line.
_KEYWORDS_HEADING = re.compile(r"^\s*(?:\*\*)?[\w ]*\bkeywords\s*:\s*(?:\*\*)?\s*(.*)$", flags=re.IGNORECASE)


def _parse_bulleted_keyword_list(reply):
    """Parse an LLM keyword reply written as a Markdown list, under an optional header line ending in a colon.

    Returns the keywords as a `list` of `str`, or `None` when the reply is not such a list, an item ending in a
    full stop counting as a sentence. Bold markers are dropped; the limits of `_parse_keyword_list` apply.
    """
    lines = [line.rstrip() for line in reply.strip().splitlines() if line.strip()]
    if lines and not _BULLET.match(lines[0]) and lines[0].replace("*", "").strip().endswith(":"):
        lines = lines[1:]
    keywords = []
    for line in lines:
        match = _BULLET.match(line)
        if not match:
            return None
        keyword = match.group(1).replace("**", "").strip().rstrip(",;")
        # A sentence is no keyword: a bulleted summary is the reply this must keep rejecting.
        if not keyword or len(keyword) > _MAX_KEYWORD_LENGTH or keyword.endswith("."):
            return None
        keywords.append(keyword)
    if not keywords or len(keywords) > _MAX_KEYWORDS_PER_CLUSTER:
        return None
    return keywords


def _parse_keywords_section(reply):
    """Parse an LLM keyword reply that states its theme first and then lists the keywords under a heading.

    The keywords are what follows the last heading naming them (`"Keywords:"`, `"**Suggested keywords:**"`): a
    comma-separated list on the heading's own line, or a bulleted or numbered list below it, read as
    `_parse_keyword_list` and `_parse_bulleted_keyword_list` read them. Whatever precedes the heading is ignored.

    Returns the keywords as a `list` of `str`, or `None` when the reply has no such heading or nothing usable under it.
    """
    lines = reply.strip().splitlines()
    for k in range(len(lines) - 1, -1, -1):
        match = _KEYWORDS_HEADING.match(lines[k])
        if match is None:
            continue
        inline = match.group(1).strip()
        if inline:
            return _parse_keyword_list(inline)
        return _parse_bulleted_keyword_list("\n".join(lines[k + 1:]))
    return None


def _parse_keyword_reply(reply, what: str):
    """`_parse_keyword_list`, falling back to `_parse_bulleted_keyword_list` and then to `_parse_keywords_section`,
    which it logs. `what` names the group the reply is about, for the log: "cluster #4", "year 2015"."""
    parsed = _parse_keyword_list(reply)
    if parsed is not None:
        return parsed
    parsed = _parse_bulleted_keyword_list(reply)
    if parsed is not None:
        logger.warning(f"_parse_keyword_reply: the LLM's reply for {what} is a bulleted list, "
                       f"not the comma-separated one asked for; read it as a list.")
        return parsed
    parsed = _parse_keywords_section(reply)
    if parsed is not None:
        logger.warning(f"_parse_keyword_reply: the LLM's reply for {what} states its theme before "
                       f"listing the keywords under a heading; read the list under the heading.")
    return parsed


def _parse_canonicalization_mapping(text, known_keywords):
    """Parse the LLM's `original -> replacement` lines into a mapping, discarding what cannot be trusted.

    `text`: the model's reply.
    `known_keywords`: the set of keywords the first pass actually produced.

    Returns a `dict` `{original: replacement}`, containing only entries where **both sides are keywords
    that were actually extracted**. That check is the point of asking for a mapping instead of for a
    rewritten keyword list: a model that invents a term, or rephrases one, cannot get it into the output,
    because a replacement nobody extracted is dropped rather than trusted. Self-mappings and chains are
    dropped too, the latter because resolving them needs an ordering the model was never asked for.
    """
    mapping = {}
    for line in text.splitlines():
        original, separator, replacement = line.partition("->")
        if not separator:
            continue
        original = original.strip()
        replacement = replacement.strip()
        if original in known_keywords and replacement in known_keywords and original != replacement:
            mapping[original] = replacement
    # A replacement that is itself replaced would need resolving in order, and an ordering the model did
    # not give us is one we would be inventing. Dropping the far end of each chain leaves a mapping that
    # is right as far as it goes.
    return {original: replacement for original, replacement in mapping.items()
            if replacement not in mapping}


def _canonicalize_cluster_keywords(vis_keywords_by_cluster, answer_cache=None):
    """Fold spelling variants of one concept together across clusters, using the LLM.

    `vis_keywords_by_cluster`: output of `_collect_cluster_keywords`'s `llm` branch.
    `answer_cache`: an `_AnswerCache` to look the prompt up in first, and to keep the answer in; `None` asks afresh.

    Returns a new list in the same shape, with variants replaced and any duplicates a replacement
    created removed from each cluster (order preserved, first occurrence kept).

    Returns the input unchanged when there is nothing to do, or when the model declines.
    """
    known_keywords = {keyword for keywords in vis_keywords_by_cluster for keyword in keywords}
    known_keywords.discard("<unknown topic>")  # our own sentinel, not a keyword anyone extracted
    if len(known_keywords) < 2:
        return vis_keywords_by_cluster

    _update_status_and_log(f"Canonicalizing {len(known_keywords)} cluster keywords...", log_indent=1)
    listing = "\n".join(sorted(known_keywords))
    prompt = f"{visualizer_config.clusters_llm_keyword_canonicalization_prompt}\n-----\n\n{listing}"

    maybe_saved = answer_cache.get(prompt) if answer_cache is not None else None
    if maybe_saved is not None:
        record = env(reply=maybe_saved["reply"], reasoning=maybe_saved.get("reasoning", []))
        logger.info("        The canonicalization, saved by an earlier run, is reused.")
    else:
        record = _llm_turn(prompt, "keyword canonicalization")
        if answer_cache is not None:
            answer_cache.put(prompt, record)
    for reasoning in record.reasoning:
        logger.info(f"        LLM thoughts for keyword canonicalization:\n{reasoning}")
    logger.info(f"        LLM output (final answer) for keyword canonicalization:\n{record.reply}")

    mapping = _parse_canonicalization_mapping(record.reply, known_keywords)
    if not mapping:
        logger.info("        No keyword replacements to apply.")
        return vis_keywords_by_cluster
    logger.info(f"        Applying {len(mapping)} keyword replacement{textutil.plural_s(len(mapping))}: "
                + ", ".join(f"'{original}' -> '{replacement}'" for original, replacement in sorted(mapping.items())))

    canonicalized = []
    for keywords in vis_keywords_by_cluster:
        # A replacement can collide with a keyword the cluster already had, so deduplicate - but keep the
        # order, which is the order the model gave and reads as most-important-first.
        seen = {}
        for keyword in keywords:
            seen.setdefault(mapping.get(keyword, keyword), None)
        canonicalized.append(list(seen))
    return canonicalized


class _AnswerCache:
    """The LLM's answers to the importer's prompts, kept in a ledger so that an import run again asks nothing twice.

    `maybe_directory`: where the ledger goes, typically `llm/` in the first input's cache directory; `None` keeps
                       nothing, as does a run with no LLM backend.
    `task`: what is being asked, "cluster keywords" or "summaries"; one ledger each.

    An answer is filed under a hash of its whole prompt, so a prompt that changes in any way, its records or its
    evidence, is asked afresh; and the ledger's name carries a fingerprint of the model, so another model asks
    everything afresh. Each answer's whole turn, its thinking included, goes into the ledger's traces.
    """

    def __init__(self, maybe_directory, task: str):
        self._ledger = None
        self._answers = {}
        if maybe_directory is None or llm_settings is None:
            return
        from ..librarian import sweep  # here rather than at the top: only a run that asks an LLM needs it
        self._sweep = sweep
        self._ledger = sweep.Ledger(maybe_directory, task.replace(" ", "-"), sweep.fingerprint(llm_settings, task))
        self._answers = self._ledger.answers()
        self._header_written = False
        if self._answers:
            logger.info(f"        {len(self._answers)} {task} answers saved by an earlier run are reused "
                        f"('{self._ledger.path}').")

    def get(self, prompt: str):
        """The saved reply to `prompt`, as `{"reply": str, "reasoning": [str, ...]}`, or `None`."""
        if self._ledger is None:
            return None
        return self._answers.get(self._sweep.digest(prompt))

    def put(self, prompt: str, record) -> None:
        """Save `record`, an `agent.turn` result, as the reply to `prompt`."""
        if self._ledger is None:
            return
        if not self._header_written:
            self._ledger.write_header(self._sweep.instrument_header(llm_settings))
            self._header_written = True
        item_id = self._sweep.digest(prompt)
        answer = {"reply": record.reply, "reasoning": list(record.reasoning)}
        self._ledger.write_answer(item_id, answer)
        self._ledger.write_trace([item_id], [record])
        self._answers[item_id] = answer


def _phrase_keyword_lists(vis_data, n_vis_clusters, all_vectors, keyphrase_terms, keyphrase_display, max_vis_kw, *,
                          group_ids=None, umbrella_fraction=None):
    """Each cluster's list of `(phrase, share)`, best first, by `keyphrases.label_groups`.

    The arguments are `_collect_cluster_keywords`'s, which see. Returns a list indexed by cluster ID, or by group
    with `group_ids`.
    """
    if keyphrase_terms is None or keyphrase_display is None or len(keyphrase_terms) != len(vis_data):
        raise ValueError("_collect_cluster_keywords: `keyphrase_terms` must hold one item per record of "
                         "`vis_data`, with `keyphrase_display` beside it; see `_normalize_keyphrases`")
    if group_ids is None:
        group_ids = [int(entry.cluster_id) for entry in vis_data]
    groups = [int(g) if g >= 0 else None for g in group_ids]
    if umbrella_fraction is None:
        umbrella_fraction = visualizer_config.clusters_keyword_umbrella_fraction
    embedder = _make_embedder()

    def embed_terms(texts):
        logger.info(f"        Embedding {len(texts)} candidate keywords...")
        return np.asarray(embedder.encode(texts))

    lists = keyphrases.label_groups(keyphrase_terms, groups,
                                    display=keyphrase_display,
                                    record_vectors=all_vectors,
                                    embed_terms=embed_terms,
                                    top=visualizer_config.clusters_keyword_list_length,
                                    shown=max_vis_kw,
                                    pool=visualizer_config.clusters_keyword_pool,
                                    umbrella_fraction=umbrella_fraction)
    return [lists.get(cluster_id, []) for cluster_id in range(n_vis_clusters)]


def _collect_cluster_keywords(vis_data, n_vis_clusters, all_vectors=None, *, keyphrase_terms=None, keyphrase_display=None,
                              casing=None, maybe_answer_directory=None,
                              max_vis_kw=6, max_prompt_entries=60, max_keyword_attempts=3,
                              group_ids=None, group_noun="cluster", group_names=None, umbrella_fraction=None,
                              extraction_prompt=None, evidence_prompt=None):
    """Collect a set of keywords for each visualization cluster (2D), by `config.clusters_keyword_method`.

    `group_ids`, `group_noun`, `group_names`, `umbrella_fraction`, `extraction_prompt`, `evidence_prompt`: to keyword another
    grouping of the records than the clusters, such as their years (`_collect_year_keywords`). `group_ids` is each
    record's group, in the order of `vis_data`, numbered from 0, or -1 for none; `n_vis_clusters` is then the number
    of groups. `group_noun` names a group in the log, and `group_names`, if given, each group by its number: a year
    rather than its index, so that the log says "year 2015" where it says "cluster #7". The other three replace their
    `config.clusters_...` settings.

    `vis_data`: output of `_cluster_vis_data`, which see.
    `n_vis_clusters`: output of `_cluster_vis_data`, which see.

    `all_vectors`: Output of `_get_highdim_semantic_vectors`, which see. Must be in the same order as
                   `vis_data`. Required. With `"phrases"`, a cluster's centroid is the mean of its records'
                   vectors; with `"llm"`, they choose which entries of an oversized cluster to describe it by.

    `keyphrase_terms`, `keyphrase_display`: Required with `config.clusters_keyword_method` `"phrases"` or
                                            `"hybrid"`, and with `"llm"` when
                                            `config.clusters_llm_keyword_evidence` is on.

                                            Output of `_normalize_keyphrases`, which see: each record's phrase
                                            terms, in the order of `vis_data`, and their display forms.

    `casing`: with `"llm"` and `"hybrid"`, how the corpus capitalizes its words (`keyphrases.casing_table`); the
              LLM's keywords are recased by it (`keyphrases.recase`), undoing its random title case while keeping
              proper names. `None` leaves them as the LLM wrote them.

    `maybe_answer_directory`: where to keep the LLM's answers, so that a run stopped part way and started again
                              asks only what it has not asked (`_AnswerCache`); `None` keeps nothing.

    `max_vis_kw`: how many keywords to keep for each cluster.

    `max_prompt_entries`: Used with `"llm"` and `"hybrid"`.

                          At most this many of a cluster's entries are sent to the LLM to be described.
                          A cluster with more is sampled evenly, ordered from its center outwards; a
                          cluster with fewer is sent whole. Exists because a large cluster with abstracts
                          otherwise builds a prompt no backend will accept.

    `max_keyword_attempts`: Used with `"llm"` and `"hybrid"`.

                            How many times to ask before giving a cluster up as unlabelled. A reply that
                            is not a keyword list at all is retried; the model *declining* is not, that
                            being a valid answer. Running out logs an error and leaves the cluster with
                            `"<unknown topic>"`.

    Returns `(vis_keywords_by_cluster, maybe_keyword_lists_by_cluster, maybe_llm_keywords_by_cluster)`:

      - `vis_keywords_by_cluster`: a list, where the `k`th item is the list of keywords (`str`) for cluster ID
        `k`, the most telling first.
      - `maybe_keyword_lists_by_cluster`: with `"phrases"`, a list, where the `k`th item is cluster `k`'s longer
        list of `(keyword, share)`, `config.clusters_keyword_list_length` of them at most, the share being that
        of the cluster's records containing the keyword; it begins with the cluster's `vis_keywords_by_cluster`.
        With `"hybrid"`, the same phrase lists. With `"llm"`, the same when the evidence setting computed them,
        else `None`.
      - `maybe_llm_keywords_by_cluster`: with `"llm"` and `"hybrid"`, a list, where the `k`th item is the LLM's
        own keywords for cluster `k`, all of them, as canonicalized; `[]` for a cluster with no records. With
        `"phrases"`, `None`. In hybrid mode it is what says which of a label's terms the LLM gave, and which of
        its themes the label had no room for.

    With `"hybrid"`, a cluster's keywords are the LLM's first `config.clusters_keyword_hybrid_llm_count`, leaving
    out those it gives too many clusters (`keyphrases.without_umbrella_terms`), then its phrases that add
    something new (`keyphrases.lead_with`); a cluster the LLM found no theme in gets its phrase keywords alone.
    """
    _update_status_and_log(f"Extracting keywords for each {group_noun}...", log_indent=1)

    def label(group: int) -> str:
        """How the log names `group`: "cluster #7", or "year 2015" given `group_names`."""
        return f"{group_noun} {group_names[group]}" if group_names is not None else f"{group_noun} #{group}"

    # The *effective* method throughout, so that a run whose backend did not answer takes the phrase
    # branch here rather than the LLM one it was configured for. Under `llm_required` the two agree, the
    # run having stopped before reaching this.
    keyword_method = _effective_keyword_method()
    if group_ids is None:
        group_ids = [int(entry.cluster_id) for entry in vis_data]
    if umbrella_fraction is None:
        umbrella_fraction = visualizer_config.clusters_keyword_umbrella_fraction
    if extraction_prompt is None:
        extraction_prompt = visualizer_config.clusters_llm_keyword_extraction_prompt
    if evidence_prompt is None:
        evidence_prompt = visualizer_config.clusters_llm_keyword_evidence_prompt
    maybe_keyword_lists_by_cluster = None
    maybe_llm_keywords_by_cluster = None
    if keyword_method == "phrases":
        with timer() as tim:
            maybe_keyword_lists_by_cluster = _phrase_keyword_lists(vis_data, n_vis_clusters, all_vectors,
                                                                   keyphrase_terms, keyphrase_display, max_vis_kw,
                                                                   group_ids=group_ids,
                                                                   umbrella_fraction=umbrella_fraction)
            vis_keywords_by_cluster = [[keyword for keyword, _share in keyword_list[:max_vis_kw]]
                                       for keyword_list in maybe_keyword_lists_by_cluster]
        logger.info(f"        Done in {tim.dt:0.6g}s.")
    elif keyword_method in LLM_KEYWORD_METHODS:
        # First, group entries by cluster. The index of each entry is kept alongside it, because
        # `all_vectors` is in the same order as `vis_data` - both are the per-input-file lists
        # concatenated the same way - and the capping below needs the vector for each entry.
        entries_by_cluster = collections.defaultdict(list)  # {cluster_id0: [(idx0, entry0), ...], ...}
        for idx, (entry, group_id) in enumerate(zip(vis_data, group_ids)):
            if group_id >= 0:  # not an outlier
                entries_by_cluster[group_id].append((idx, entry))

        # The phrases over each whole cluster: given to the model as evidence beside the records it is shown,
        # which for a big cluster are a sample, and in hybrid mode the second half of each label. Computed
        # before the loop, being one pass over every cluster.
        if keyword_method == "hybrid" or visualizer_config.clusters_llm_keyword_evidence:
            maybe_keyword_lists_by_cluster = _phrase_keyword_lists(vis_data, n_vis_clusters, all_vectors,
                                                                   keyphrase_terms, keyphrase_display, max_vis_kw,
                                                                   group_ids=group_ids,
                                                                   umbrella_fraction=umbrella_fraction)

        answer_cache = _AnswerCache(maybe_answer_directory, "cluster keywords")
        eta_estimator = ETAEstimator(total=len(entries_by_cluster), keep_last=50)
        vis_keywords_by_cluster = []
        llm_cluster_ids = []  # which cluster each item of `vis_keywords_by_cluster` belongs to
        for cluster_id, indexed_entries in sorted(entries_by_cluster.items()):  # default sort is fine, since the key is the cluster ID
            logger.info(f"        Extracting keywords for {label(cluster_id)} (number of {group_noun}s: {len(entries_by_cluster.items())}); {eta_estimator.formatted_eta}")

            # A big cluster does not fit in a prompt. Every entry used to go in, which holds while the
            # clusters are small and does not in general: on a corpus whose search aimed at one topic, the
            # largest cluster can hold hundreds of entries, and with abstracts attached that is a prompt of
            # a few hundred thousand tokens. What the backend then does - refuse the request, or silently
            # drop the far end of it - is its own business, and neither of those is a keyword list. The
            # cluster it happens to is the largest one, whose label matters most.
            #
            # Which entries to keep is decided from the vectors rather than from anything the clusterer
            # reports about its own members, so that this survives a change of clustering algorithm:
            # ordering by similarity to the cluster's own mean direction is a property of the labels and
            # the embedding, and reads the same whether the labels came from HDBSCAN, an agglomerative
            # method, or k-means.
            #
            # The sample is then spread evenly along that ordering rather than taken from the top of it.
            # Taking the most central entries would describe the cluster's densest part, and a big cluster
            # on a crowded corpus is exactly the one likely to span several subtopics - so that reads as a
            # confident answer about a third of the cluster. Even spacing keeps the core, which comes
            # first, while giving the edges a proportional say. It also needs no random seed to be
            # reproducible, which sampling uniformly at random would.
            if len(indexed_entries) > max_prompt_entries:
                member_vectors = all_vectors[[idx for idx, _entry in indexed_entries]]
                center = member_vectors.mean(axis=0)
                center = center / max(np.linalg.norm(center), 1e-12)
                by_centrality = np.argsort(-(member_vectors @ center))
                picks = np.linspace(0, len(by_centrality) - 1, max_prompt_entries).round().astype(int)
                entries = [indexed_entries[by_centrality[k]][1] for k in picks]
                logger.info(f"            {label(cluster_id).capitalize()} has {len(indexed_entries)} entries; keywording from "
                            f"{max_prompt_entries} of them, spread from its center outwards.")
            else:
                entries = [entry for _idx, entry in indexed_entries]

            # Use two blank lines as an entry separator (works also when the abstract has paragraph breaks; also clearly associates which title goes with which abstract).
            cluster_texts = "\n\n\n".join(_format_entry_for_keyword_extraction(entry).strip() for entry in entries)
            prompt = f"{extraction_prompt}\n-----\n\n{cluster_texts}"
            if visualizer_config.clusters_llm_keyword_evidence and maybe_keyword_lists_by_cluster[cluster_id]:
                evidence = "\n".join(f"- {phrase} ({share:.0%})"
                                     for phrase, share in maybe_keyword_lists_by_cluster[cluster_id])
                evidence_intro = evidence_prompt.format(n=len(indexed_entries))
                prompt = f"{prompt}\n\n-----\n\n{evidence_intro}\n\n{evidence}"
            prompt = f"{prompt}\n\n-----\n\n{visualizer_config.clusters_llm_keyword_format_prompt}"

            logger.info(f"        LLM prompt for {label(cluster_id)}:\n{prompt}")

            # Ask the LLM to provide keywords.
            #
            # A reply that is not a keyword list is worth asking again for, since the failure is
            # occasional rather than systematic - one cluster in 338, across five corpora - and the
            # second attempt costs one request against a run that is minutes long either way. Declining
            # is not a failure and is not retried: "keyword extraction failed" is a valid answer to the
            # question asked, and asking again would only pester the model into inventing a theme.
            cluster_keywords = None
            maybe_saved = answer_cache.get(prompt)
            if maybe_saved is not None:  # only answers that parsed are saved, so this one does
                parsed = _parse_keyword_reply(maybe_saved["reply"], label(cluster_id))
                cluster_keywords = ["<unknown topic>"] if parsed == [] else parsed
                logger.info(f"        Keywords for {label(cluster_id)}, saved by an earlier run: {maybe_saved['reply']}")
            for attempt in (range(1, max_keyword_attempts + 1) if cluster_keywords is None else ()):
                record = _llm_turn(prompt, f"keywords for {label(cluster_id)}")
                scrubbed_output_text = record.reply

                for reasoning in record.reasoning:
                    logger.info(f"        LLM thoughts for {label(cluster_id)}:\n{reasoning}")
                logger.info(f"        LLM output (final answer) for {label(cluster_id)}:\n{scrubbed_output_text}")

                parsed = _parse_keyword_reply(scrubbed_output_text, label(cluster_id))
                if parsed == []:
                    logger.warning(f"        The LLM could not identify a common theme for {label(cluster_id)}.")
                    cluster_keywords = ["<unknown topic>"]
                    answer_cache.put(prompt, record)
                    break
                if parsed is not None:
                    cluster_keywords = parsed
                    answer_cache.put(prompt, record)
                    break
                logger.warning(f"        The LLM's reply for {label(cluster_id)} is not a keyword list "
                               f"(attempt {attempt} of {max_keyword_attempts}).")

            if cluster_keywords is None:
                # Out of attempts. An error rather than a warning: every other cluster got a real label,
                # so this one is a hole in the map that somebody should see in the log.
                logger.error(f"        Giving up on keywords for {label(cluster_id)} after "
                             f"{max_keyword_attempts} attempts; the LLM never answered with a keyword list.")
                cluster_keywords = ["<unknown topic>"]
            vis_keywords_by_cluster.append(cluster_keywords)
            llm_cluster_ids.append(cluster_id)
            eta_estimator.tick()

        # Each cluster above was keyworded on its own, so one concept can have come back under several
        # spellings. Fold them together now that the whole vocabulary is known - which is the earliest
        # this can be done, and why it is a second pass rather than part of the loop.
        vis_keywords_by_cluster = _canonicalize_cluster_keywords(vis_keywords_by_cluster, answer_cache)
        if casing is not None:
            vis_keywords_by_cluster = [[keyphrases.recase(k, casing) for k in keywords]
                                       for keywords in vis_keywords_by_cluster]

        maybe_llm_keywords_by_cluster = [[] for _ in range(n_vis_clusters)]
        for cluster_id, llm_keywords in zip(llm_cluster_ids, vis_keywords_by_cluster):
            maybe_llm_keywords_by_cluster[cluster_id] = list(llm_keywords)

        if keyword_method == "llm":  # the label shows the first few; the dataset keeps them all, above
            vis_keywords_by_cluster = [keywords[:max_vis_kw] for keywords in vis_keywords_by_cluster]

        if keyword_method == "hybrid":
            # The LLM's terms for most clusters ("large language models", in a corpus about them) say what the
            # corpus is about rather than the cluster, and would take a leading place from one that does.
            n_leading = visualizer_config.clusters_keyword_hybrid_llm_count
            distinctive = keyphrases.without_umbrella_terms(vis_keywords_by_cluster, threshold_fraction=umbrella_fraction)
            for k, (cluster_id, llm_keywords) in enumerate(zip(llm_cluster_ids, vis_keywords_by_cluster)):
                phrase_list = maybe_keyword_lists_by_cluster[cluster_id]
                leading = [] if llm_keywords == ["<unknown topic>"] else distinctive[k][:n_leading]
                if leading or phrase_list:
                    vis_keywords_by_cluster[k] = keyphrases.lead_with(leading, phrase_list, max_vis_kw,
                                                                      display=keyphrase_display)
    else:
        error_msg = f"Unknown cluster keyword method '{keyword_method}'; valid: {KEYWORD_METHODS}. Please check your `raven.visualizer.config`."
        logger.error(f"_collect_cluster_keywords: {error_msg}")
        raise ValueError(error_msg)

    return vis_keywords_by_cluster, maybe_keyword_lists_by_cluster, maybe_llm_keywords_by_cluster


def _collect_year_keywords(vis_data, all_vectors, **kwargs):
    """Keywords for each year the records have, as `_collect_cluster_keywords` gives them for the clusters, with the
    years' own prompts and threshold (`config.years_llm_keyword_extraction_prompt` and friends).

    `kwargs`: passed on to `_collect_cluster_keywords`, which see.

    Returns `(years, vis_keywords_by_year, maybe_keyword_lists_by_year, maybe_llm_keywords_by_year,
    maybe_salient_by_year)`, `years` sorted and each list indexed as it is; a record with no year is in none. The last is
    each year's most characteristic phrases, `(phrase, z)` pairs, by `keyphrases.salient_terms`, where the records'
    phrases were given (`keyphrase_terms`); else `None`.
    """
    record_years = [displaystate.year_of(entry) for entry in vis_data]
    years = sorted({year for year in record_years if year is not None})
    index = {year: k for k, year in enumerate(years)}
    group_ids = [index[year] if year is not None else -1 for year in record_years]
    keywords, lists, llm_keywords = _collect_cluster_keywords(
        vis_data, len(years), all_vectors, group_ids=group_ids, group_noun="year", group_names=[str(year) for year in years],
        umbrella_fraction=visualizer_config.years_keyword_umbrella_fraction,
        extraction_prompt=visualizer_config.years_llm_keyword_extraction_prompt,
        evidence_prompt=visualizer_config.years_llm_keyword_evidence_prompt, **kwargs)
    maybe_salient = None
    if kwargs.get("keyphrase_terms") is not None:
        salient = keyphrases.salient_terms(kwargs["keyphrase_terms"], [g if g >= 0 else None for g in group_ids],
                                           top=visualizer_config.years_keyword_shown,
                                           z_min=visualizer_config.years_salient_z_min)
        maybe_salient = [salient.get(k, []) for k in range(len(years))]
    return years, keywords, lists, llm_keywords, maybe_salient


def _normalize_keyphrases(input_data, vis_data):
    """Normalize the records' phrase candidates over the whole corpus, and tag each record with its terms.

    `input_data`: output of `_parse_input_files`, after `_extract_keywords`, which leaves `input_data.keyphrases`.
    `vis_data`: output of `_cluster_vis_data` (or `_cluster_with_llm`): the records, in the order of
                `input_data.keyphrases`.

    Returns `(terms, display)`, as `keyphrases.normalize` does: each record's set of canonical terms, and the
    form each term is displayed in.

    Mutates `vis_data`, adding `item.keyphrases`, a sorted list of the record's terms, which is what the
    phrase word cloud sums over a selection.
    """
    with timer() as tim:
        terms, display = keyphrases.normalize(input_data.keyphrases,
                                              short_form_share=visualizer_config.clusters_keyword_short_form_share)
        for entry, record_terms in zip(vis_data, terms):
            entry.keyphrases = sorted(record_terms)
    logger.info(f"    Normalized the phrase candidates of {len(terms)} records in {tim.dt:0.6g}s.")
    return terms, display


def _summarize(input_data, *, keep_answers=True):
    """Summarize each item of the dataset, using an LLM.

    Requires an LLM backend and `visualizer_config.summarize = True`.

    `input_data`: output of `_parse_input_files`, which see.
    `keep_answers`: keep the LLM's summaries in `llm/` in each input file's cache directory, so that an import
                    run again, or another dataset made from the same file, asks only what it has not asked
                    (`_AnswerCache`).

    No return value.

    Mutates `input_data`, adding an `item.summary` field to each item. The field value is:
        - `str`, the summary, if there was an abstract (so a summary could be created).
        - `None`, if there was no abstract (so a summary could not be created).
    """
    logger.info("Summarizing abstracts using LLM...")
    n_total_entries = sum(len(entries) for entries in input_data.parsed_data_by_filename.values())
    progress.set_micro_count(n_total_entries)
    for k, (filename, entries) in enumerate(input_data.parsed_data_by_filename.items(), start=1):
        # Per file, a summary being of one record, so a file used in several datasets keeps its summaries.
        answer_cache = _AnswerCache(common_utils.cache_directory(filename) / "llm" if keep_answers else None, "summaries")
        logger.info(f"    [input file {k} out of {len(input_data.parsed_data_by_filename)}] Summarizing abstracts from {filename}...")
        with timer() as tim:
            for j, entry in enumerate(entries, start=1):
                if _is_cancelled():
                    return

                if entry.abstract:
                    _update_status_and_log(f"[input file {k} out of {len(input_data.parsed_data_by_filename)}] Summarizing entry {j} out of {len(entries)}: {entry.author} ({entry.year}): {entry.title}",
                                           log_indent=2)
                    entry_text = f"Title: {entry.title}\n\nAbstract: {entry.abstract}"
                    prompt = f"{visualizer_config.summarize_llm_prompt}\n-----\n\n{entry_text}"

                    maybe_saved = answer_cache.get(prompt)
                    if maybe_saved is not None:
                        scrubbed_output_text = maybe_saved["reply"]
                        logger.info(f"        Summary saved by an earlier run:\n{scrubbed_output_text}")
                    else:
                        # As in `_collect_cluster_keywords`: the summary goes into a dataset field, not into a
                        # chat, and the failure sentinel below has to arrive verbatim.
                        record = _llm_turn(prompt, f"the summary of {entry.author} ({entry.year})")
                        scrubbed_output_text = record.reply
                        answer_cache.put(prompt, record)

                        for reasoning in record.reasoning:
                            logger.info(f"        LLM thoughts:\n{reasoning}")
                        logger.info(f"        LLM output (final answer):\n{scrubbed_output_text}")

                    if scrubbed_output_text.strip().lower() == "summarization failed":
                        logger.warning(f"        The LLM could not _summarize entry: {entry.author} ({entry.year}): {entry.title}")
                        summary = None
                    else:
                        summary = scrubbed_output_text.strip()
                else:
                    _update_status_and_log(f"[input file {k} out of {len(input_data.parsed_data_by_filename)}] Skipping entry {j} out of {len(entries)} (no abstract to _summarize): {entry.author} ({entry.year}): {entry.title}",
                                           log_indent=2)
                    summary = None
                entry.summary = summary
                progress.tick()
        logger.info(f"        Done in {tim.dt:0.6g}s [avg {len(entries) / tim.dt:0.6g} entries/s].")

# --------------------------------------------------------------------------------
# Background task management

# TODO: Return value for whether the background task succeeded or failed? (Can use the `task_env.done_callback` mechanism for this.)

status_box = box("")  # status message for GUI to pull
status_lock = threading.Lock()

result_successful = sym("successful")
result_cancelled = sym("cancelled")
result_errored = sym("errored")

class _Progress:
    def __init__(self) -> None:
        """_Progress counter for currently running importer task."""
        self.reset()

    def reset(self) -> None:
        """Reset the progress counter."""
        self._macrosteps_done = 0
        self._macrosteps_count = 8  # parse, hiD vectors, hiD cluster, reduce, 2D cluster, entry keywords, cluster keywords, LLM _summarize.

        # Microsteps take place within the current macrostep.
        self._microsteps_done = 0
        self._microsteps_count = 1

    def tick(self) -> None:
        """Increment progress counter by one microstep within the current macrostep."""
        self._microsteps_done += 1

    def tock(self) -> None:
        """Increment progress counter to the start of the next macrostep."""
        self._macrosteps_done += 1
        self._microsteps_done = 0
        self._microsteps_count = 1

    def set_micro_count(self, newcount: int) -> None:
        """Set the number of microsteps in the current macrostep."""
        self._microsteps_count = newcount

    def _get(self) -> Optional[float]:
        if has_task():
            # We partition the progress bar so that each macrostep gets the same amount of space.
            # The microsteps within the current macrostep then contribute a fractional part
            # that can be used to provide smoother motion (when progress information inside a given macrostep is available).
            return (self._macrosteps_done + (self._microsteps_done / self._microsteps_count)) / self._macrosteps_count
        return None
    value = property(_get, doc="_Progress of currently running import task as a float in [0, 1], or `None` when no task is running.")
progress = _Progress()

def _discard_message(new_msg):
    pass
make_dynvar(maybe_update_status=_discard_message)
make_dynvar(clustering_method_override=None, clustering_aim="")  # `import_bibtex`'s per-run choices, for the stages it calls

bg = None
task_manager = None
def init(executor):
    """Initialize this module. Must be called before `start_task` can be used.

    `executor`: A `ThreadPoolExecutor` or something duck-compatible with it.
                Used for running the background task.
    """
    global bg
    global task_manager
    if bg is not None:  # already initialized?
        return
    bg = executor
    try:
        task_manager = bgtask.TaskManager(name="bibtex_importer",
                                          mode="concurrent",
                                          executor=bg)
        def clear_background_tasks():
            task_manager.clear(wait=False)  # signal background tasks to exit
        atexit.register(clear_background_tasks)
    except Exception:
        bg = None
        task_manager = None
        raise

def start_task(started_callback, done_callback, output_filename, *input_filenames, llm_backend_url=None, llm_policy=llm_required,
               clustering_method=None, clustering_aim=None) -> bool:
    """Spawn a background task to convert BibTeX files into a Raven-visualizer dataset file.

    `started_callback`: callable or `None`.

                       If provided, must take a single `unpythonic.env.env` argument.
                       Called when the task actually starts running (it may first
                       have to wait in the queue for a short while, depending on
                       available resources in the executor).

                       The return value of `started_callback` is ignored.

                       Useful e.g. for updating GUI status to show the task has started.

    `done_callback`: callable or `None`.

                     If provided, must take a single `unpythonic.env.env` argument.
                     Called when the task exits.

                     If the task completed successfully:
                       - `env.result_code` will be `result_successful`.
                       - `env.cancelled` will be `False`.

                     If the task was cancelled (by calling `cancel_task`):
                       - `env.result_code` will be `result_cancelled`.
                       - `env.cancelled` will be `True`.

                     If the task completed successfully:
                       - `env.result_code` will be `result_errored`.
                       - `env.cancelled` will be `True` (since the task did not run to completion).
                       - `env.exc` will contain the exception instance.

                     The return value of `done_callback` is ignored.

    `output_filename`: The name of the Raven-visualizer dataset file to write.

    `input_filenames`: The name(s) of the input BibTeX file(s)
                       from which to create the Raven-visualizer dataset.

    `llm_backend_url`: As in `import_bibtex`, which see.

    `llm_policy`: As in `import_bibtex`, which see. A GUI frontend wants `llm_optional`: it has a window
                  to report the fallback in, and a Stop button for a user who would rather wait for the
                  backend than keep the result.

    `clustering_method`, `clustering_aim`: As in `import_bibtex`, which see.

    Return value is `True` if the task was successfully submitted, and `False` otherwise.
    Task submission may fail if the module has not been initialized, or if an importer
    task is already running.

    The task proceeds asynchronously. To check if it is still running, call `has_task`.

    An `LLMBackendUnavailable`, like any other failure inside the task, reaches the caller as
    `result_errored` on the task env plus a status update; it is not raised here.
    """
    logger.info("start_task: entered.")
    if task_manager is None:
        logger.warning("start_task: no `task_manager`, canceling. Maybe `importer.init()` has not been called?")
        return False
    if has_task():  # Only allow one importer task to be spawned simultaneously, because it takes a lot of GPU/CPU resources.
        logger.info("start_task: an importer task is already running, canceling.")
        return False

    def update_status(new_msg):
        with status_lock:
            status_box << new_msg

    def importer_task(task_env):
        logger.info(f"importer_task: {task_env.task_name}: entered.")
        if task_env.cancelled:  # if cancelled while waiting in queue -> we're done.
            logger.info(f"importer_task: {task_env.task_name}: cancelled (from task queue)")
            return
        try:
            if started_callback is not None:
                logger.info(f"importer_task: {task_env.task_name}: `started_callback` exists, calling it now.")
                started_callback(task_env)
            with dyn.let(task_env=task_env):
                logger.info(f"importer_task: {task_env.task_name}: entering `import_bibtex` function.")
                import_bibtex(update_status, output_filename, *input_filenames, llm_backend_url=llm_backend_url, llm_policy=llm_policy,
                              clustering_method=clustering_method, clustering_aim=clustering_aim)  # get args from closure, no need to have them in `task_env`
                logger.info(f"importer_task: {task_env.task_name}: done.")
        # Used to be VERY IMPORTANT, to not silently swallow uncaught exceptions from background task.
        # But now `TaskManager._done_callback` does this. However, we need to update the GUI with the
        # error message.
        except Exception as exc:
            logger.warning(f"importer_task: {task_env.task_name}: exited with exception", exc_info=True)
            exc_msg = exc.args[0] if (hasattr(exc, "args") and exc.args and exc.args[0]) else f"{type(exc)} (see log for details)"  # show exception message if available, else the type
            update_status(f"Error during import: {exc_msg}")
            task_env.result_code = result_errored
            task_env.exc = exc  # for debugging
            raise
        else:
            if not task_env.cancelled:
                task_env.result_code = result_successful
                finished = "complete"
            else:
                task_env.result_code = result_cancelled
                finished = "cancelled"
            update_status(f"[Import {finished}. To start a new one, select files, and then click the play button.]")
        finally:
            progress.reset()

    update_status("Importer task queued, waiting to start.")
    task_manager.submit(importer_task, env(done_callback=done_callback))  # `task_manager` needs the `done_callback` to be in the `task_env`.
    logger.info("start_task: importer task submitted.")
    return True

def _is_cancelled():
    """Internal function, for the task to check whether it has been cancelled while it is still running."""
    return bool("task_env" in dyn and dyn.task_env.cancelled)

def has_task():
    """Return whether an importer task currently exists.

    This is useful for e.g. enabling/disabling the GUI button to start the importer.
    We only allow one importer task to be spawned simultaneously, because it takes
    a lot of GPU/CPU resources.
    """
    if task_manager is None:
        return False
    return task_manager.has_tasks()

def cancel_task():
    """Cancel the running importer task, if any."""
    if task_manager is None:
        return
    task_manager.clear(wait=True)  # we must wait for the task to exit so that its `done_callback` gets triggered

# --------------------------------------------------------------------------------
# The actual BibTeX importer function (BibTeX to Raven-visualizer dataset)

def import_bibtex(status_update_callback, output_filename, *input_filenames, llm_backend_url=None, llm_policy=llm_required,
                  clustering_method=None, clustering_aim=None) -> None:
    """Import BibTeX file(s) into a Raven-visualizer dataset.

    This is the synchronous, foreground function that actually performs the task,
    which is mainly useful in a CLI tool that doesn't mind blocking the main thread
    until the import is done.

    To run the import in the background (e.g. in a GUI app), use `start_task` instead.

    `status_update_callback`: callable or `None`.

                              If provided, must take a single `str` argument.
                              Used for sending human-readable status messages
                              while the importer runs.

                              When the importer finishes, it will send a
                              blank string as the final status update.

                              Return value is ignored.

    `output_filename`: The name of the Raven-visualizer dataset file to write.

    `input_filenames`: The name(s) of the input BibTeX file(s)
                       from which to create the Raven-visualizer dataset.

    `llm_backend_url`: Which LLM backend the LLM-backed stages should use, overriding the configured
                       `raven.librarian.config.llm_backend_url`. `None` (the default) takes the
                       configured one. Consulted only when the configuration has a stage that needs a
                       backend — LLM cluster keywords, or summaries.

    `llm_policy`: what to do when such a stage is configured and no usable backend answers.
                  `llm_required` (the default) stops the run; `llm_optional` finishes it without those
                  stages; `llm_disabled` runs without them and never tries a backend. See
                  `_setup_llm_backend`, whose parameter this is.

    `clustering_method`: how to find the map's clusters, one of `CLUSTERING_METHODS`, for this run. `None` (the
                         default) takes the configured `raven.visualizer.config.clustering_method`.

    `clustering_aim`: for `"llm"` clustering, what the collection is for, told to the model as context. `None`
                      or empty tells it nothing. Ignored by the other methods.

    No return value.

    Filenames are automatically converted to absolute paths via `_parse_input_files`,
    which see.

    Raises `LLMBackendUnavailable` under `llm_required` when such a stage is configured and no usable
    backend answers. That check runs before any of the expensive stages, so nothing is lost by it.
    """
    if status_update_callback is not None:
        maybe_update_status = status_update_callback
    else:
        maybe_update_status = _discard_message

    if clustering_method is not None and clustering_method not in CLUSTERING_METHODS:
        raise ValueError(f"import_bibtex: unknown `clustering_method` {clustering_method!r}; expected one of {CLUSTERING_METHODS}")
    if visualizer_config.extract_keywords:
        _check_keyword_method()

    # An import is batch work wherever it runs, a GUI app included, so it rides out a network drop to Raven-server
    # rather than failing as soon as an interactive app would.
    with dyn.let(maybe_update_status=maybe_update_status,
                 clustering_method_override=clustering_method,
                 clustering_aim=clustering_aim or ""), \
            client_util.network_retry(client_config.network_retry_batch):  # dynamic assignment is the clean solution to pass the status update function to anything we call while this block is running.
        # --------------------------------------------------------------------------------
        # Connect to the LLM backend, if this configuration has a stage that needs one
        #
        # First, before any of the expensive stages: a diagnosis now costs the caller nothing, where the
        # same one after the embeddings have been computed costs however long that took.
        _setup_llm_backend(llm_backend_url, llm_policy=llm_policy)

        # --------------------------------------------------------------------------------
        # Prepare input data

        input_data = _parse_input_files(*input_filenames)
        progress.tock()

        if _is_cancelled():
            return False

        # --------------------------------------------------------------------------------
        # Prepare filenames

        # Figures are for the whole input dataset, which consists of all input files.
        # For the visualizer, gather all input filenames into a string that can be used in the filenames of the output figures to easily identify where they came from.
        all_input_filenames_list = [common_utils.strip_ext(os.path.basename(fn)) for fn in input_data.resolved_filenames]
        all_input_filenames_str = "_".join(all_input_filenames_list)

        # --------------------------------------------------------------------------------
        # Prepare the high-dimensional semantic space (embedding space, latent space)

        all_vectors = _get_highdim_semantic_vectors(input_data)
        progress.tock()

        if _is_cancelled():
            return False

        # --------------------------------------------------------------------------------
        # Dimension reduction hiD -> 2D

        maybe_llm_themes = None
        if _effective_clustering_method() == "llm":  # the themes make both the clusters and the map
            vis_data, labels, n_vis_clusters, n_vis_outliers, lowdim_data, maybe_llm_themes = _cluster_with_llm(input_data)
            progress.tock()
            progress.tock()
            progress.tock()
        else:
            if visualizer_config.vis_method == "umap":  # fitted on a sample, which this finds; t-SNE is fitted on everything
                unique_vs, n_clusters = _cluster_highdim_semantic_vectors(all_vectors)
            else:
                unique_vs, n_clusters = None, None
            progress.tock()
            if _is_cancelled():
                return False
            lowdim_data = _reduce_dimension(unique_vs, n_clusters, all_vectors)  # train the dimension reduction mapping, map the full dataset
            progress.tock()
            if _is_cancelled():
                return False
            vis_data, labels, n_vis_clusters, n_vis_outliers = _cluster_vis_data(input_data, lowdim_data, all_vectors)  # find the map's clusters
            progress.tock()
        if _is_cancelled():
            return False

        with timer() as tim:
            cluster_purities, maybe_dataset_purity = _cluster_purities(all_vectors, labels)
        if maybe_dataset_purity is not None:
            logger.info(f"    Cluster purity: on average, {maybe_dataset_purity:.0%} of a clustered record's closest neighbours are in its own cluster. Done in {tim.dt:0.6g}s.")

        # --------------------------------------------------------------------------------
        # Find representative keywords via NLP analysis over the whole dataset

        # The LLM's cluster keywords, for an import stopped part way and started again. A cluster's prompt draws
        # on every input, so no one input owns it; the first one's cache directory is as good a home as any, the
        # answers being filed by their prompts. Summaries are per input, in `_summarize`.
        answer_directory = common_utils.cache_directory(input_data.resolved_filenames[0]) / "llm"

        keyphrase_terms = keyphrase_display = keyphrase_casing = None
        if visualizer_config.extract_keywords:
            all_keywords = _extract_keywords(input_data)
            if _is_cancelled():
                return False
            keyphrase_terms, keyphrase_display = _normalize_keyphrases(input_data, vis_data)
            keyphrase_casing = keyphrases.casing_table(input_data.keyphrases)
        else:
            logger.info("Keyword extraction disabled, skipping NLP analysis.")
            all_keywords = {}
        progress.tock()
        if _is_cancelled():
            return False

        # --------------------------------------------------------------------------------
        # Find a set of keywords for each cluster

        maybe_keyword_lists_by_cluster = None
        maybe_llm_keywords_by_cluster = None
        if maybe_llm_themes is not None:
            vis_keywords_by_cluster = [[theme["name"]] for theme in maybe_llm_themes]
        elif visualizer_config.extract_keywords:
            vis_keywords_by_cluster, maybe_keyword_lists_by_cluster, maybe_llm_keywords_by_cluster = _collect_cluster_keywords(
                vis_data, n_vis_clusters, all_vectors,
                keyphrase_terms=keyphrase_terms, keyphrase_display=keyphrase_display, casing=keyphrase_casing,
                maybe_answer_directory=answer_directory)
        else:
            vis_keywords_by_cluster = []
        maybe_year_keywords = None
        if maybe_llm_themes is None and visualizer_config.extract_keywords and visualizer_config.year_keywords:
            _update_status_and_log("Extracting keywords for each year...", log_indent=1)
            years, year_keywords, year_keyword_lists, year_llm_keywords, year_salient = _collect_year_keywords(
                vis_data, all_vectors,
                keyphrase_terms=keyphrase_terms, keyphrase_display=keyphrase_display, casing=keyphrase_casing,
                maybe_answer_directory=answer_directory)
            maybe_year_keywords = {"years": years, "keywords": year_keywords, "keyword_lists": year_keyword_lists,
                                   "llm_keywords": year_llm_keywords, "salient": year_salient}
        progress.tock()
        if _is_cancelled():
            return False

        # --------------------------------------------------------------------------------
        # Write LLM summary for each item

        if visualizer_config.summarize and llm_settings is not None:
            _summarize(input_data)  # mutates its input
        elif visualizer_config.summarize:
            # Distinguished from "off" in the log, because the two produce the same dataset and only one
            # of them is what was asked for. Under `llm_required` this is unreachable, the run having
            # stopped at `_setup_llm_backend`.
            logger.warning("LLM summarization was configured, but no LLM backend answered for this run. Skipping.")
        else:
            logger.info("LLM summarization disabled, skipping.")
        progress.tock()

        # Do not need to allow cancellation after this point, because all that is left is to save the results.

        # --------------------------------------------------------------------------------
        # Save the resulting Raven-visualizer dataset file

        logger.info(f"Saving visualization datafile {output_filename}...")

        # Be sure to save the values of any settings that affect data availability and interpretation! (E.g. `_extract_keywords` -> whether annotations and word cloud can be plotted from this data.)

        output_file_version = 1  # must be a version supported by the visualizer
        with timer() as tim:
            output_data = {"version": output_file_version,
                           "all_input_filenames_raw": input_data.resolved_filenames,  # actual paths
                           "all_input_filenames_list": all_input_filenames_list,  # just the filenames (no path)
                           "all_input_filenames_str": all_input_filenames_str,  # concatenated, "file1_file2_..._fileN", for naming output figures for this combination of input files
                           "embedding_model": visualizer_config.embedding_model,
                           "vis_method": visualizer_config.vis_method,  # dimension reduction method
                           "clustering_method": _effective_clustering_method(),  # how the clusters were found, after any fallback
                           "llm_themes": maybe_llm_themes,  # `"llm"` clustering's themes, every placement included; else `None`
                           "n_vis_clusters": n_vis_clusters,  # number of clusters detected
                           "n_vis_outliers": n_vis_outliers,  # number of outlier points, not belonging to any cluster
                           "labels": labels,
                           "vis_data": vis_data,  # list, concatenated entries from all input files
                           "lowdim_data": lowdim_data,  # rank-2 `np.array` of shape `[N, 2]`, 2D points from the semantic mapping, after dimension reduction
                           "keywords_available": visualizer_config.extract_keywords or maybe_llm_themes is not None,
                           # Which method produced `vis_keywords_by_cluster`, because the keywords themselves
                           # do not say: a list of six nouns looks the same whichever way it was arrived at,
                           # so without this the dataset cannot be told apart from one built the other way.
                           # The method *used*, not the one configured — a run whose backend was unavailable
                           # falls back, and the fallback is exactly what a later reader needs to know about.
                           "clusters_keyword_method": _effective_keyword_method(),
                           "all_keywords": all_keywords,
                           "vis_keywords_by_cluster": vis_keywords_by_cluster,
                           # Each cluster's longer phrase list, `(keyword, share)` pairs, best first: with
                           # `"phrases"` and `"hybrid"`, and with `"llm"` when the evidence setting is on;
                           # `None` otherwise. With `"phrases"` it begins with `vis_keywords_by_cluster`.
                           # Nothing in the GUI reads it yet.
                           "cluster_keyword_lists": maybe_keyword_lists_by_cluster,
                           # With `"llm"` and `"hybrid"`, each cluster's keywords as the LLM gave them, all of
                           # them; `None` otherwise. In hybrid mode, the label holds only the first few.
                           "cluster_llm_keywords": maybe_llm_keywords_by_cluster,
                           # How each record's `keyphrases` term is displayed; `None` when keywords were not
                           # extracted. The phrase word cloud reads both.
                           "keyphrase_display": keyphrase_display,
                           # The same keywords for each year, where `config.year_keywords` asked for them: a dict
                           # of `"years"`, sorted, and `"keywords"`, `"keyword_lists"` and `"llm_keywords"`, each
                           # indexed as `"years"` is and shaped as its cluster counterpart, and `"salient"`, each
                           # year's most characteristic phrases (`keyphrases.salient_terms`); else `None`.
                           "year_keywords": maybe_year_keywords,
                           # Each record's embedding, in the order of `vis_data`, as float16: what the clusters were
                           # found in, for whatever needs the records' similarity afterwards, such as picking a
                           # cluster's example titles from its core outwards.
                           "vectors": np.asarray(all_vectors, dtype=np.float16) if all_vectors is not None else None,
                           "cluster_purities": cluster_purities,  # per cluster ID, see `_cluster_purities`; `None` where undefined
                           "dataset_purity": maybe_dataset_purity}  # `None` when no record is in a cluster
            with open(output_filename, "wb") as output_file:
                pickle.dump(output_data, output_file)
        logger.info(f"    Done in {tim.dt:0.6g}s.")

        return True
