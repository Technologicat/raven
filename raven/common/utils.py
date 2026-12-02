"""Miscellaneous general utilities."""

__all__ = ["absolutize_filename", "canonical_path",
           "strip_ext", "make_cache_filename", "cache_directory", "validate_cache_mtime", "create_directory", "atomic_write",
           "user_directory",
           "open_file", "open_in_file_manager",
           "make_blank_index_array", "bail", "gc_suspended",
           "notify",
           "format_bibtex_author", "format_bibtex_author_full", "format_bibtex_authors",
           "normalize_whitespace", "normalize_unicode", "strip_diacritics",
           "unicodize_basic_markup",
           "normalize_search_string", "search_string_to_fragments", "make_search_matcher",
           "search_fragment_to_highlight_regex_fragment", "compile_search_highlight_regexes", "has_search_highlight", "search_highlight_spans",
           "chunkify_text",
           "toml_string"]

import logging
logger = logging.getLogger(__name__)

import atexit
import contextlib
import functools
import gc
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import IO, Any, Callable, Dict, Iterator, List, NoReturn, Optional, Union
import unicodedata

import numpy as np

from . import stringmaps
from .text import emphasis
from .text import entities

# --------------------------------------------------------------------------------
# File utilities

def absolutize_filename(filename: str) -> str:
    """Convert `filename` to an absolute filename, following symlinks.

    Use when you want the *file itself*, however it was reached — deduplicating two paths that name one
    file, or recording where something really lives. Use `canonical_path` instead when the path is an
    identity within a directory tree, since resolving can move it out of that tree.
    """
    return str(pathlib.Path(filename).expanduser().resolve())

def canonical_path(path: Union[str, pathlib.Path]) -> pathlib.Path:
    """Convert `path` to an absolute, lexically normalized path, **without** following symlinks.

    The counterpart to `absolutize_filename`, and the right one whenever a path serves as an *identity
    relative to some root* — a document id built as "where this sits under the documents directory", a
    check that a file lies within a permitted tree. Resolving a symlink can relocate the path outside
    that root, so the identity is lost and the containment check fails on exactly the arrangement it
    was meant to allow.

    Nothing is given up by not resolving: the OS follows symlinks on open and on `os.stat`, so reading
    a file or asking its size and mtime through the unresolved path still reaches the real one.

    `..` segments are removed lexically (`os.path.abspath`), so the result never escapes upward through
    a symlinked directory the way a naive join would.
    """
    return pathlib.Path(os.path.abspath(pathlib.Path(path).expanduser()))

def strip_ext(filename: str) -> str:
    """/foo/bar.bib -> /foo/bar"""
    return os.path.splitext(filename)[0]

def make_cache_filename(origfullpath: Union[str, pathlib.Path], suffix: str, ext: str) -> str:
    """foo/bar.bib -> foo/bar_<suffix>.<ext>

    Useful e.g. for naming a cache file based on the input filename.
    """
    origdirname = os.path.dirname(origfullpath)  # "foo/bar.bib" -> "foo"
    origfilename = strip_ext(os.path.basename(origfullpath))  # "foo/bar.bib" -> "bar"
    return os.path.join(origdirname, f"{origfilename}_{suffix}.{ext}")

def cache_directory(origfullpath: Union[str, pathlib.Path]) -> pathlib.Path:
    """foo/bar.bib -> foo/bar/, the directory a tool keeps its caches for that input in.

    One directory per input keeps the caches of each together and out of the way of the inputs beside it. Not
    created here; create it when there is something to write.
    """
    origfullpath = pathlib.Path(origfullpath)
    return origfullpath.parent / strip_ext(origfullpath.name)

def validate_cache_mtime(cachefullpath: Union[str, pathlib.Path], origfullpath: Union[str, pathlib.Path]) -> bool:
    """Return whether a cache file at `cachefullpath` is valid, by comparing its mtime to that of the original file at `origfullpath`."""
    stat_result_cache = os.stat(cachefullpath)
    stat_result_orig = os.stat(origfullpath)
    return stat_result_orig.st_mtime_ns <= stat_result_cache.st_mtime_ns

# def delete_directory_recursively(path: str) -> None:
#     """Delete a directory recursively, like 'rm -rf' in the shell.
#
#     Ignores `FileNotFoundError`, but other errors raise. If an error occurs,
#     some files and directories may already have been deleted.
#     """
#     path = pathlib.Path(path).expanduser().resolve()
#
#     for root, dirs, files in os.walk(path, topdown=False, followlinks=False):
#         for x in files:
#             try:
#                 os.unlink(os.path.join(root, x))
#             except FileNotFoundError:
#                 pass
#
#         for x in dirs:
#             try:
#                 os.rmdir(os.path.join(root, x))
#             except FileNotFoundError:
#                 pass
#
#     try:
#         os.rmdir(path)
#     except FileNotFoundError:
#         pass

def create_directory(path: Union[str, pathlib.Path], *, readme: str | None = None) -> None:
    """Create the directory `path`, with its parents, if it does not exist.

    `readme`: text for a `README.md` written into the directory, saying what it is for. Written only when this
              call creates the directory, so a README its owner has edited or deleted stays that way.
    """
    p = pathlib.Path(path).expanduser().resolve()
    existed = p.is_dir()
    pathlib.Path.mkdir(p, parents=True, exist_ok=True)
    if readme is not None and not existed:
        (p / "README.md").write_text(readme, encoding="utf-8")

# On Windows, a file another program holds open — an antivirus scanner looking at what was just written, a search
# indexer, a sync client — cannot be replaced for as long as it is held, and `os.replace` raises `PermissionError`.
# So the replace is tried again, waiting twice as long each time up to a second between tries, and the error is let
# through only once the budget is spent. A scan of a large file can take seconds, which is what sizes the budget.
# Not on other platforms, where a `PermissionError` means the permissions really are wrong and waiting cannot help.
_RETRY_REPLACE_ON_PERMISSION_ERROR = (os.name == "nt")
_REPLACE_RETRY_FIRST_DELAY = 0.1  # seconds
_REPLACE_RETRY_MAX_DELAY = 1.0  # seconds
_REPLACE_RETRY_BUDGET = 10.0  # seconds

def _replace_retrying_a_sharing_violation(source: str, destination: Union[str, pathlib.Path]) -> None:
    deadline = time.monotonic() + _REPLACE_RETRY_BUDGET
    delay = _REPLACE_RETRY_FIRST_DELAY
    attempt = 1
    while True:
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            if not _RETRY_REPLACE_ON_PERMISSION_ERROR or time.monotonic() + delay > deadline:
                raise
            logger.debug(f"atomic_write: replacing '{destination}' failed on attempt {attempt}, trying again in {delay:0.1f} seconds: {type(exc)}: {exc}")
            time.sleep(delay)
            delay = min(2 * delay, _REPLACE_RETRY_MAX_DELAY)
            attempt += 1

@contextlib.contextmanager
def atomic_write(path: Union[str, pathlib.Path],
                 mode: str = "w",
                 encoding: str | None = "utf-8") -> Iterator[IO]:
    """Write a file so that readers see either its previous content or the new one, never a partial file.

    Use like `open`::

        with atomic_write(path) as f:
            json.dump(data, f)

    The file is replaced only when the block exits normally. If it raises, the previous content stays as it
    was, and the exception propagates. On Windows, a replace refused because another program has the file open
    is tried again for up to ten seconds.

    `path`: The file to write. A symlink is followed, so its target is what gets replaced. The directory must
            exist.

    `mode`: `"w"` for text, `"wb"` for bytes.

    `encoding`: For text mode. Ignored in binary mode.
    """
    # Written to a sibling temp file and moved into place, because the obvious form - open the real file for
    # writing and serialize into it - truncates it as its first act. A process that dies anywhere in the
    # write then leaves a fragment where the previous content used to be.
    #
    # `os.replace` is atomic only within a filesystem, so the temp file is created in the destination's own
    # directory rather than in the system temp area, which may be a different mount.
    if mode not in ("w", "wb"):
        raise ValueError(f"atomic_write: `mode` must be 'w' or 'wb'; got {mode!r}")
    absolute_path = pathlib.Path(path).expanduser().resolve()
    temporary_file = tempfile.NamedTemporaryFile(mode=mode,  # noqa: SIM115 -- it *is* entered as a context manager below; the name has to outlive that block so the failure path can find the file to unlink
                                                 encoding=(encoding if mode == "w" else None),
                                                 dir=absolute_path.parent,
                                                 prefix=f"{absolute_path.name}.",
                                                 suffix=".tmp",
                                                 delete=False)
    try:
        with temporary_file as f:
            yield f
            f.flush()
            os.fsync(f.fileno())  # the bytes must be on disk before the name points at them
        _replace_retrying_a_sharing_violation(temporary_file.name, absolute_path)
    except BaseException:
        # Includes KeyboardInterrupt and SystemExit: saves run at interpreter exit, where those are live
        # possibilities, and leaving a stray `*.tmp` behind on every one of them would accumulate beside the file.
        with contextlib.suppress(OSError):
            os.unlink(temporary_file.name)
        raise

# def clear_and_create_directory(path: str) -> None:
#     delete_directory_recursively(path)
#     create_directory(path)

# The XDG names for the directories a "places" shortcut list offers, keyed by the English folder name that
# is also the fallback. `XDG_DOWNLOAD_DIR` is singular where the others are plural; that is the spec, not a
# typo here.
_XDG_USER_DIRS = {"Desktop": "XDG_DESKTOP_DIR",
                  "Downloads": "XDG_DOWNLOAD_DIR",
                  "Documents": "XDG_DOCUMENTS_DIR",
                  "Music": "XDG_MUSIC_DIR",
                  "Pictures": "XDG_PICTURES_DIR",
                  "Videos": "XDG_VIDEOS_DIR"}

def _xdg_user_dirs_file() -> pathlib.Path:
    """Where the XDG user-directory definitions live."""
    config_home = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return pathlib.Path(config_home).expanduser() / "user-dirs.dirs"

def _read_xdg_user_dir(xdg_key: str) -> pathlib.Path | None:
    """Look `xdg_key` up in the user's `user-dirs.dirs`, or `None` if it is not answered there.

    The file is shell fragments meant to be sourced — `XDG_PICTURES_DIR="$HOME/Kuvat"` — so an exported
    value takes precedence over the file, that being what sourcing it would have produced.
    """
    from_env = os.environ.get(xdg_key)
    if from_env:
        return pathlib.Path(os.path.expandvars(from_env)).expanduser()

    path = _xdg_user_dirs_file()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:  # no such file, or unreadable — neither is exceptional, the file is optional
        return None

    for line in lines:
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() != xdg_key:
            continue
        value = value.strip().strip('"').strip("'")
        if not value:
            return None  # present but unset: nothing to say, so fall back like a missing key
        return pathlib.Path(os.path.expandvars(value)).expanduser()
    return None

def user_directory(name: str) -> pathlib.Path:
    """Where the user's `name` directory actually is. `name` is the English folder name — "Pictures", "Home", ...

    Accepts "Home" and the six keys of `_XDG_USER_DIRS`; anything else resolves to `~/<name>`, which is also
    what every name falls back to when the platform has nothing better to say.

    The returned path is not checked for existence — a user may genuinely have no `Videos` directory, and
    whether that means "skip this shortcut" or "offer it anyway" is the caller's decision, not this one's.
    """
    # Only Linux and the BSDs rename these directories on disk; `~/Pictures` is `~/Kuvat` on a Finnish
    # desktop, and joining `~` with an English name finds nothing. Windows and macOS localize the *displayed*
    # name and leave the directory itself in English, so the fallback is the right answer there.
    home = pathlib.Path("~").expanduser()
    if name == "Home":
        return home
    if sys.platform not in ("win32", "darwin"):
        xdg_key = _XDG_USER_DIRS.get(name)
        if xdg_key is not None:
            from_xdg = _read_xdg_user_dir(xdg_key)
            if from_xdg is not None:
                return from_xdg
    return home / name

def _os_open(path: str | pathlib.Path) -> None:
    """Hand `path` to the operating system's default open mechanism.

    Cross-platform dispatch: `xdg-open` (Linux/*BSD), `open` (macOS), `os.startfile` (Windows). The OS handler
    decides what "open" means for the path — a file opens in its default application, a directory in the file
    manager — so `open_file` and `open_in_file_manager` share this one dispatcher and differ only in the intent
    they name at their call sites.

    Raises `OSError` on any failure, so a caller has a single type to catch and turn into a non-intrusive
    message. That covers a missing target (`FileNotFoundError`, an `OSError` subclass), a missing opener binary
    (likewise), and the opener running but reporting failure — no handler registered for the type — which the
    subprocess helpers surface as `CalledProcessError`; that one is not an `OSError`, so it is caught and
    re-raised as one (`raise from`, cause preserved).
    """
    resolved = pathlib.Path(path).expanduser()
    if not resolved.exists():
        raise FileNotFoundError(f"_os_open: no such path: '{resolved}'")
    target = str(resolved)
    try:
        if sys.platform == "win32":
            os.startfile(target)  # Windows-only API; this branch never runs on other platforms
        elif sys.platform == "darwin":
            subprocess.run(["open", target], check=True)
        else:
            subprocess.run(["xdg-open", target], check=True)
    except subprocess.CalledProcessError as exc:
        raise OSError(f"_os_open: the platform opener failed on '{target}' (exit code {exc.returncode}).") from exc

def open_file(path: str | pathlib.Path) -> None:
    """Open a file in the operating system's default application for its type (image viewer, PDF reader, ...).

    Cross-platform (see `_os_open`). Raises `OSError` if the file is gone or no application is registered for
    the type — callers surface that as a transient message, not a modal dialog.
    """
    _os_open(path)

def open_in_file_manager(path: str | pathlib.Path) -> None:
    """Open a directory in the operating system's file manager.

    Cross-platform (see `_os_open`). Intended for directories (the RAG document drop folder, a chat's datastore
    directory, the image-sidecar directory); passing a file would open it in its default application instead.
    Raises `OSError` if the directory is gone or the platform launch fails.
    """
    _os_open(path)

# --------------------------------------------------------------------------------
# Misc utilities

def make_blank_index_array() -> np.array:
    """Make a blank array of the same type as that used for slicing an array in NumPy."""
    return np.array([], dtype=np.int64)

def bail(exitcode: int = 0) -> NoReturn:
    """Terminate the calling process immediately, skipping interpreter finalization.

    Runs registered `atexit` handlers explicitly (Librarian chat persistence,
    `logging.shutdown`, ...), then hard-exits via `os._exit`.

    This sidesteps C-extension teardown, which SIGBUSes on macOS during DearPyGui's
    static destructor / dlclose phase — the SIGBUS otherwise triggers the macOS crash
    reporter dialog.
    """
    atexit._run_exitfuncs()   # honor the atexit contract before bailing
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exitcode)

# How many `gc_suspended` blocks are open, across all threads, and whether the collector was on before the
# first of them. The collector is process-wide, so the state saved and restored has to be too: a per-call
# copy lets whichever block exits first turn it back on while another is still inside.
_gc_suspension_lock = threading.Lock()
_gc_suspension_depth = 0
_gc_was_enabled = False

@contextlib.contextmanager
def gc_suspended() -> Iterator[None]:
    """Pause Python's cycle collector for the duration of the `with` block, then restore it as it was.

    For a block that builds a great many objects none of which can form a reference cycle — parsing a large
    JSON file, say. The allocations alone keep triggering the collector, including full passes over
    everything the process holds, so pausing it can save a large share of the block's time.

    The collector is process-wide, so this pauses it for every thread, not just the caller. Reference
    counting still frees what goes out of scope; only cycles wait. Nestable, and thread-safe.
    """
    global _gc_suspension_depth, _gc_was_enabled
    with _gc_suspension_lock:
        if _gc_suspension_depth == 0:
            _gc_was_enabled = gc.isenabled()
            gc.disable()
        _gc_suspension_depth += 1
    try:
        yield
    finally:
        with _gc_suspension_lock:
            _gc_suspension_depth -= 1
            if _gc_suspension_depth == 0 and _gc_was_enabled:
                gc.enable()

# --------------------------------------------------------------------------------
# Observer callbacks

def notify(what: str,
           maybe_callback: Callable | None,
           *args,
           _default: Any = None,
           _reraise: tuple[type[BaseException], ...] = (),
           **kwargs) -> Any:
    """Call an observer callback, treating a failure in it as the observer's problem, not the caller's.

    `what`: the callback's parameter name, for the log line.
    `maybe_callback`: the observer's function, or `None` for "nobody is listening".
    `*args`, `**kwargs`: passed to the callback.
    `_default`: returned in place of the callback's answer when it is absent or raised.
    `_reraise`: exception types to let through, for the ones that are not observer failures at all —
                a cancellation arriving through whichever frame happens to be on the stack, typically.

    Returns the callback's answer, or `_default`. Anything raised outside `_reraise` is logged with its
    traceback and swallowed.
    """
    # The leading underscores are load-bearing. This forwards keyword arguments to somebody else's
    # function, so every name in its own signature is a name the callback cannot use — and since Raven's
    # convention is to pass by name, that is a real collision rather than a theoretical one: `default` is
    # an ordinary thing for a callback to be given. The underscore marks these two as the wrapper's own.
    # For an API that reports progress to whoever asked for the work — an event-callback protocol, of which
    # Raven has several. The observer is watching the work; it is not doing it. So a fault in one costs its
    # own output and nothing else, and the operation it was watching finishes and returns its result.
    #
    # Letting one abort the operation instead is worse than the missing notification twice over: the work is
    # lost, and it is lost with a diagnosis pointing at whatever the operation does rather than at the
    # listener. A caller that classifies a raised exception by *what it was doing* will then record a
    # failure of that, which is how a chat reply came to be replaced by a backend-error message on
    # 2026-08-27 after a GUI repaint hit a stale widget.
    #
    # The `reraise` list is what keeps this from being a blanket `except Exception` around user code: it is
    # for exceptions that are *control*, not failure, and are therefore not the observer's to be blamed for.
    if maybe_callback is None:
        return _default
    try:
        return maybe_callback(*args, **kwargs)
    except _reraise:
        raise
    except Exception:
        logger.exception(f"notify: the `{what}` callback raised; continuing without it. Traceback follows.")
        return _default

# --------------------------------------------------------------------------------
# BibTeX author formatting
#
# Rendering a parsed author name for display, which is a citation-formatting job rather than a BibTeX one
# — the input is `bibtexparser`'s `NameParts`, and the output goes into a label. Reading and repairing
# BibTeX lives in `raven.papers.bibtex`.

def format_bibtex_author(author):
    """Format an author name for use in a citation.

    `author`: output of `bibtexparser.middlewares.SplitNameParts`.

    Examples of `author` format, from `bibtexparser/middlewares/names.py`:

        >>> parse_single_name_into_parts("Donald E. Knuth")
        {'last': ['Knuth'], 'von': [], 'first': ['Donald', 'E.'], 'jr': []}

        >>> parse_single_name_into_parts("Brinch Hansen, Per")
        {'last': ['Brinch', 'Hansen'], 'von': [], 'first': ['Per'], 'jr': []}

        >>> parse_single_name_into_parts("Beeblebrox, IV, Zaphod")
        {'last': ['Beeblebrox'], 'von': [], 'first': ['Zaphod'], 'jr': ['IV']}

        >>> parse_single_name_into_parts("Ludwig van Beethoven")
        {'last': ['Beethoven'], 'von': ['van'], 'first': ['Ludwig'], 'jr': []}

    In these examples, we return:

        "Knuth"
        "Brinch Hansen"
        "Beeblebrox IV"
        "van Beethoven"
    """
    if not author.last:
        raise ValueError(f"missing last name in author {author}")
    von_part = f"{' '.join(author.von)} " if author.von else ""
    last_part = f"{' '.join(author.last)}"
    jr_part = f" {' '.join(author.jr)}" if author.jr else ""
    return f"{von_part}{last_part}{jr_part}"


def format_bibtex_author_full(author) -> str:
    """Format an author's whole name, as written in running text: "Donald E. Knuth", "Ludwig van Beethoven".

    `author`: output of `bibtexparser.middlewares.SplitNameParts`, as for `format_bibtex_author`, which gives the
              surname alone. LaTeX markup is converted to Unicode, as `format_bibtex_authors` does.
    """
    if not author.last:
        raise ValueError(f"missing last name in author {author}")
    return unicodize_basic_markup(" ".join([*author.first, *author.von, *author.last, *author.jr]))

def format_bibtex_authors(authors, *, conjunction: str = "and") -> str:
    """Format an author list for use in a citation.

    `author`: a list, where each element is an outputs of `bibtexparser.middlewares.SplitNameParts`.
              For details of that format, see the docstring of `format_bibtex_author`.

    `conjunction`: what joins two authors; `"&"` gives the "Author & Other" form some citation styles use.

    Returns an `str` suitable for use in a citation:
        - One author: "Author"
        - Two authors: "Author and Other"
        - Three or more: "Author et al."

    The authors are kept in the same order as in the original list.

    The result is for reading, so LaTeX markup is converted to Unicode the same way titles and
    abstracts are - "H{\\"a}m{\\"a}l{\\"a}inen" is a spelling of "Hämäläinen", not a name. Callers
    wanting the name as written should keep the raw BibTeX field alongside; the Visualizer importer
    stores it as `bibtex_author` for exactly this reason, so export stays lossless.
    """
    try:
        authors_list = [unicodize_basic_markup(format_bibtex_author(author)) for author in authors]
    except ValueError:
        logger.warning("format_bibtex_authors: failed, caught exception", exc_info=True)
        return ""
    if len(authors_list) >= 3:
        authors_str = f"{authors_list[0]} et al."
    elif len(authors_list) == 2:
        authors_str = f"{authors_list[0]} {conjunction} {authors_list[1]}"
    elif len(authors_list) == 1:
        authors_str = authors_list[0]
    else:  # empty author list
        logger.warning("format_bibtex_authors: got an empty authors list")
        authors_str = ""
    return authors_str

# --------------------------------------------------------------------------------
# String utilities

def normalize_whitespace(s: str) -> str:
    """Normalize whitespace in a string, by replacing any consecutive whitespace by a single space.
    """
    # # https://stackoverflow.com/questions/46501292/normalize-whitespace-with-python
    return " ".join(s.strip().split())

# The Unicode hyphens, as the ASCII one: fonts often lack them, and a search typed with "-" should find them.
# NFKC already turns the non-breaking hyphen into the plain one; both are listed so neither depends on that.
_HYPHENS = str.maketrans({"\u2010": "-",   # HYPHEN
                          "\u2011": "-"})  # NON-BREAKING HYPHEN

def normalize_unicode(s: str) -> str:  # SillyTavern-extras/server.py
    """Normalize a Unicode string.

    Convert `s` into NFKC form (see `unicodedata.normalize`), and the Unicode hyphens (U+2010, U+2011) into "-".
    """
    # https://stackoverflow.com/questions/16467479/normalizing-unicode
    return unicodedata.normalize("NFKC", s).translate(_HYPHENS)

def strip_diacritics(s: str) -> str:
    """`s` with its diacritics removed, and compatibility forms flattened: `"Sá"` -> `"Sa"`, `"ﬁ"` -> `"fi"`.

    For comparing and sorting, where `"Sá"` should sit next to `"Sa"`; not for display.
    """
    # NFKD splits an accented letter into base + combining mark, so dropping the marks leaves the base.
    # Compatibility decomposition also flattens ligatures and full-width forms.
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))

# LaTeX accent commands → Unicode combining diacritic.
# Applied to the following base letter; NFC at the end composes the result into
# the precomposed form where one exists (e.g. "ä" → "ä").
# Forms: `\X{c}` (required for letter-based accents `c v u H k r`)
#    and `\Xc` (for the non-letter accents `" ' ` ^ ~ = .`).
_latex_accent_to_combining = {
    '"': "̈",  # diaeresis / umlaut:      \"a  → ä
    "'": "́",  # acute:                   \'e  → é
    "`": "̀",  # grave:                   \`a  → à
    "^": "̂",  # circumflex:              \^o  → ô
    "~": "̃",  # tilde:                   \~n  → ñ
    "=": "̄",  # macron:                  \=a  → ā
    ".": "̇",  # dot above:               \.z  → ż
    "c": "̧",  # cedilla:                 \c{c} → ç
    "v": "̌",  # caron (háček):           \v{s} → š
    "u": "̆",  # breve:                   \u{a} → ă
    "H": "̋",  # double acute:            \H{o} → ő
    "k": "̨",  # ogonek:                  \k{a} → ą
    "r": "̊",  # ring above:              \r{a} → å
}

# LaTeX single-token ligatures / special letters → Unicode.
_latex_ligatures = {
    r"\aa": "å", r"\AA": "Å",
    r"\ae": "æ", r"\AE": "Æ",
    r"\oe": "œ", r"\OE": "Œ",
    r"\o": "ø", r"\O": "Ø",
    r"\l": "ł", r"\L": "Ł",
    r"\ss": "ß",
    r"\i": "ı", r"\j": "ȷ",
}

# Any of them, the longest first, so `\ss` is not read as `\s` and an `s`; a letter after one makes it a longer
# command, so it is left alone.
_LATEX_LIGATURE = re.compile("(" + "|".join(re.escape(cmd) for cmd in sorted(_latex_ligatures, key=len, reverse=True))
                             + r")(?![a-zA-Z])")

# LaTeX text-style commands → the HTML tag `unicodize_basic_markup` handles the same thing as.
_latex_text_styles = {
    "textbf": "b",
    "textit": "i", "emph": "i", "textsl": "i",
    "underline": "u",
    "textsuperscript": "sup", "textsubscript": "sub",
}

def _apply_latex_accent(match_obj):
    """Replace a `\\X{c}` or `\\Xc` LaTeX accent match with `c + combining-mark`."""
    accent, letter = match_obj.group(1), match_obj.group(2)
    combining = _latex_accent_to_combining.get(accent)
    if combining is None:  # unknown accent; leave as-is (defensive — regex only matches known accents)
        return match_obj.group(0)
    return letter + combining

def _substitute_chars(mapping, html_tag_name, marker, match_obj):
    """Replacer for `re.sub`: an HTML sub- or superscript as Unicode characters, where it can be.

    For chemical formulas ("CO₂", "NOₓ") and math ("x²"). Converted only when every character has a Unicode
    form in `mapping`; Unicode's sub- and superscripts are a partial alphabet, and a half-converted script
    ("Mₐgₑ") reads worse than none. Otherwise written in LaTeX's notation, which a researcher or a model reads
    without help: `marker` and the character for one character (`x_q`), `marker` and a braced group for more
    (`M_{age}`).

    `mapping`: `stringmaps.regular_to_subscript` or `stringmaps.regular_to_superscript`.
    `html_tag_name`: the tag the match is wrapped in, e.g. "sub", to strip.
    `marker`: "_" for a subscript, "^" for a superscript.
    `match_obj`: provided by `re.sub`.

    Example::

        substitute_sub = functools.partial(_substitute_chars, stringmaps.regular_to_subscript, "sub", "_")
        text = re.sub(r"<sub>(.*?)</sub>", substitute_sub, text, flags=re.IGNORECASE)
    """
    s = match_obj.group()[len(f"<{html_tag_name}>"):-len(f"</{html_tag_name}>")]
    if all(c in mapping for c in s):
        return "".join(mapping[c] for c in s)
    return f"{marker}{s}" if len(s) == 1 else f"{marker}{{{s}}}"

def _markdown_emphasis(delimiter, match_obj):
    """Replacer for `re.sub`: wrap an HTML emphasis match's text in a Markdown `delimiter`.

    Whitespace just inside the tags moves outside the delimiters, since Markdown does not read
    `** bold **` as emphasis. An emphasis holding nothing but whitespace keeps the whitespace only.
    """
    text = match_obj.group(2)
    content = text.strip()
    if not content:
        return text
    leading = text[:len(text) - len(text.lstrip())]
    trailing = text[len(text.rstrip()):]
    return f"{leading}{delimiter}{content}{delimiter}{trailing}"

def unicodize_basic_markup(s, *, escape_asterisks: bool = False):
    """Convert simple HTML/LaTeX markup into Unicode, as far as reasonably possible.

    Apply `normalize_unicode` (which see), and then convert
    applicable parts of HTML and LaTeX (e.g. superscripts, subscripts)
    to their Unicode equivalents.

    Bold and italic, in either dialect, become Markdown (`**bold**`, `*italic*`).

    `escape_asterisks`: whether to escape the asterisks already in `s` (`\\*`), so that only the emphasis this
                        writes reads as emphasis; for text a reader sees through `raven.common.text.emphasis`.
                        Off, a footnote mark or a "Cp*" stays as it is, and two of them in one text may pair up.
    """
    s = normalize_unicode(s)
    if escape_asterisks:  # before the emphasis passes below write any
        s = emphasis.escape(s)

    # Each group of passes below runs only where the character every one of its patterns needs is in the text: a
    # backslash for the LaTeX ones, `<` or `&` for the HTML ones. Most text has none of them, and skipping a pass
    # that cannot match changes nothing.
    has_latex = "\\" in s

    # LaTeX single-token ligatures (`\ae`, `\oe`, `\o`, `\l`, `\ss`, `\aa`, `\i`, `\j`, …).
    # Must run before brace stripping. The idiomatic way to write e.g. "ønly" in
    # BibTeX is `{\o}nly` — the braces terminate the `\o` command. Once we strip the
    # braces, `{\o}nly` becomes `\only`, and `\o` followed by a letter no longer matches.
    # The right-side letter-lookahead prevents false matches inside longer identifiers.
    if has_latex:
        s = _LATEX_LIGATURE.sub(lambda m: _latex_ligatures[m.group(1)], s)

    # LaTeX accent commands of the form `\X{c}` (braced argument). Must run before
    # brace stripping — otherwise the braces disappear and `\c{c}` collapses to the
    # ambiguous `\cc`. The non-letter accents (`\"a`, `\'e`, …) can also appear
    # without braces, and are handled in a second pass below after brace stripping.
    # `\w` (not `[a-zA-Z]`) so we match e.g. `\"{ı}` — which arises from `\"{\i}`
    # after the ligature pass above has turned `\i` into dotless-i (U+0131).
    if has_latex:
        s = re.sub(r"""\\(["'`^~=.cvuHkr])\{(\w)\}""", _apply_latex_accent, s)

    # The same letter-named accents, space-terminated instead of braced (`\c e`, `\k a`, `\v s`).
    # A LaTeX control word ends at the first non-letter, so the space *is* the terminator and this
    # is exactly equivalent to the braced form. In `.bib` files it is if anything the commoner
    # spelling, because the idiom is to wrap the whole thing in a case-protecting group:
    # `Tr{\c e}bicki`, not `Tr\c{e}bicki`. Must run before brace stripping for the same reason the
    # braced pass does — afterwards `\c e` has lost the group that told us where it ended.
    # Only the letter-named accents: for `\"a` and friends the command name is punctuation, which
    # self-terminates, so a space there would be a literal space rather than a separator.
    if has_latex:
        s = re.sub(r"""\\([cvuHkr])\s+(\w)""", _apply_latex_accent, s)

    # LaTeX text-style commands, rewritten as the HTML tags they correspond to, so that the HTML passes
    # below handle both dialects alike. Must run before brace stripping, which would otherwise leave the
    # command name glued to its argument (`\textit{in vitro}` → `\textitin vitro`). The argument may hold
    # one level of grouping braces (`\textit{{AutoPBL}}`); those go with the brace-stripping pass.
    for command, tag in (_latex_text_styles.items() if has_latex else ()):
        s = re.sub(r"\\" + command + r"\{((?:[^{}]|\{[^{}]*\})*)\}", rf"<{tag}>\1</{tag}>", s)

    # LaTeX's text-mode angle brackets, written as the entities so that the tag passes below cannot take
    # `\textless b\textgreater` for markup; the last entity pass turns them into the characters. Before
    # brace stripping, which would lose the difference between `\textless{} x`, whose space is text, and
    # `\textless x`, whose space only ends the command's name and goes with it.
    if has_latex:
        s = re.sub(r"\\textless(\{\}|(?![a-zA-Z]) ?)", "&lt;", s)
    if has_latex:
        s = re.sub(r"\\textgreater(\{\}|(?![a-zA-Z]) ?)", "&gt;", s)

    # Strip BibTeX case-preservation grouping braces (`{Word}`, `{ACRONYM}`, and nested
    # forms like `{{AutoPBL}}`). `bibtexparser` is a pure parser: it hands us the raw
    # field value with the grouping braces still in. biblatex/bibtex would strip these
    # at format time; we never format, so we strip them here.
    #
    # Literal escaped braces (`\{`, `\}` — produced by `raven.papers.utils.bibtex_escape`
    # for actual `{`/`}` characters in source text) must survive this pass. We park
    # them on private-use-area sentinels, strip the grouping braces, then restore.
    # Private-use characters are normalization-stable and appear nowhere in real text.
    s = s.replace(r"\{", "").replace(r"\}", "")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("", "{").replace("", "}")

    # LaTeX accent commands of the form `\Xc` (no braces). Only the non-letter accents:
    # the letter-named ones (`\c`, `\v`, `\u`, `\H`, `\k`, `\r`) need *some* separator from their
    # argument, brace or space, and both spellings were handled above.
    if has_latex:
        s = re.sub(r"""\\(["'`^~=.])(\w)""", _apply_latex_accent, s)

    # Remove LaTeX escapes (including those produced by `raven.papers.utils.bibtex_escape`).
    # `\{` and `\}` are not listed here — they were handled by the brace-stripping pass above.
    if has_latex:
        s = s.replace(r"\%", "%").replace(r"\$", "$").replace(r"\#", "#").replace(r"\&", "&")

    # HTML entities, all but the three that could become markup or another entity, so that what is inside
    # a `<sub>` or `<sup>` is characters by the time the next pass maps them. A no-break space folds to a
    # plain one, since what reads this wants word boundaries.
    if "&" in s:
        s = entities.decode(s, fold_spaces=True, spare="<>&")

    # Replace HTML with Unicode in chemical formulas (e.g. "CO₂", "NOₓ") and math (e.g. "x²")
    if "<" in s:
        substitute_sub = functools.partial(_substitute_chars, stringmaps.regular_to_subscript, "sub", "_")
        substitute_sup = functools.partial(_substitute_chars, stringmaps.regular_to_superscript, "sup", "^")
        s = re.sub(r"<sub>(.*?)</sub>", substitute_sub, s, flags=re.IGNORECASE)
        s = re.sub(r"<sup>(.*?)</sup>", substitute_sup, s, flags=re.IGNORECASE)

    # Emphasis becomes Markdown. Underline has no Markdown syntax of its own (`_x_` is italic), so `<u>` stays,
    # as the raw inline HTML that CommonMark passes through.
    if "<" in s:
        s = re.sub(r"<(b|strong)>(.*?)</\1>", functools.partial(_markdown_emphasis, "**"), s, flags=re.IGNORECASE)
        s = re.sub(r"<(i|em)>(.*?)</\1>", functools.partial(_markdown_emphasis, "*"), s, flags=re.IGNORECASE)

    # Then the entities for `<`, `>` and `&`, after the tag passes, so that `&lt;b&gt;` written as entities
    # stays text rather than becoming markup they would act on. One pass, so a source's `&amp;lt;` comes
    # out as the literal "&lt;" its author wrote; and the pass above produced no `&`, so it cannot have
    # made an entity for this one to find.
    #
    # `\&` is unescaped near the top of this function, so a BibTeX file's `Q\&amp;A` arrives here as
    # `Q&amp;A` — the commonest entity in a database export by a wide margin.
    if "&" in s:
        s = entities.decode(s, fold_spaces=True)

    # The LaTeX sequence `\"{\i}` (→ "naïve") uses dotless-i purely as a typesetting
    # trick — the intended letter is i, written dotless so the diaeresis dots don't
    # collide with the letter's own dot. Unicode encodes the common combinations as
    # precomposed "i with accent" characters (ï, í, ì, î, …) but has no precomposed
    # "dotless-i with accent" — so if we leave the dotless form in place, the NFC
    # pass below can't compose the sequence. Swap dotless → dotted whenever a
    # combining diacritic follows, so NFC can do its job. Same story for \j → ȷ.
    if "ı" in s or "ȷ" in s:
        s = re.sub("ı([̀-ͯ])", r"i\1", s)
        s = re.sub("ȷ([̀-ͯ])", r"j\1", s)

    # Final NFC pass composes the `base + combining-mark` sequences produced by
    # the LaTeX accent passes (e.g. "ä" → "ä") into their precomposed forms
    # where Unicode has one. The initial NFKC pass only applied to the input;
    # combining marks introduced afterwards need a second round.
    s = unicodedata.normalize("NFC", s)

    return s

def normalize_search_string(s):
    """Normalize a string for use in text search.

    Apply `normalize_unicode` and then `normalize_whitespace` (which see).
    Then convert subscripts and superscripts into their regular equivalents.
    E.g. "O₂" -> "O2",  "x²" -> "x2".
    """
    # TODO: search string normalization: we could additionally apply the `dehyphen` package here.
    s = normalize_whitespace(normalize_unicode(s))
    for k, v in stringmaps.subscript_to_regular.items():
        s = s.replace(k, v)
    for k, v in stringmaps.superscript_to_regular.items():
        s = s.replace(k, v)
    return s

def search_string_to_fragments(s, *, sort):
    """Convert search string `s` into `(case_sensitive_fragments, case_insensitive_fragments)`.

    This first applies `normalize_search_string`, which see.

    `sort`: if `True`, sort the fragments (in each set) from longest to shortest.

    Incremental fragment search, like in Emacs HELM, or in Firefox address bar:
      - "cat photo" matches "photocatalytic".
      - Lowercase search term means case-insensitive for that term (handled in functions
        that perform search, such as `update_search` and `update_info_panel`).
    """
    search_terms = [normalize_search_string(x.strip()) for x in s.split()]
    is_case_sensitive = [x.lower() != x for x in search_terms]
    case_sensitive_fragments = [x for x, sens in zip(search_terms, is_case_sensitive) if sens]
    case_insensitive_fragments = [x for x, sens in zip(search_terms, is_case_sensitive) if not sens]
    if sort:
        case_sensitive_fragments = list(sorted(case_sensitive_fragments, key=lambda x: -len(x)))  # longest to shortest
        case_insensitive_fragments = list(sorted(case_insensitive_fragments, key=lambda x: -len(x)))  # longest to shortest
    return case_sensitive_fragments, case_insensitive_fragments

def make_search_matcher(s):
    """Compile search string `s` into a predicate `matches(text) -> bool`.

    The predicate is the incremental fragment search `search_string_to_fragments` describes: every fragment
    must appear somewhere in `text`, in any order, and a lowercase fragment matches case-insensitively while
    one carrying an uppercase letter matches exactly. An empty search string yields a predicate that accepts
    everything, so "no query" needs no special case at the call site.

    Compiling once and testing many is the point: splitting the search string is per-query work, and the
    predicate is what runs per candidate.

    Note `text` is matched as given. Where the corpus has a normalized form (as Visualizer's entries do),
    pass that — `s` is normalized by `normalize_search_string`, so an unnormalized `text` can fail to match
    on exactly the characters normalization exists to reconcile.
    """
    case_sensitive_fragments, case_insensitive_fragments = search_string_to_fragments(s, sort=False)  # all must match, so sorting buys nothing

    def matches(text):
        text_lowercase = text.lower()
        return (all(fragment in text_lowercase for fragment in case_insensitive_fragments) and
                all(fragment in text for fragment in case_sensitive_fragments))
    return matches

def search_fragment_to_highlight_regex_fragment(s):
    """Make a search fragment usable in a regex for search highlighting."""
    # Every metacharacter, since users type `C++`, `a|b` and `x*`. `re.escape` leaves digits alone, so the
    # expansion below still finds them.
    s = re.escape(s)
    # Look also for superscript and subscript variants of numbers.
    # We can't do this for letters, because there are simply too many letters in each item title. :)
    for digit in "0123456789":
        s = s.replace(digit, f"({digit}|{stringmaps.regular_to_subscript_numbers[digit]}|{stringmaps.regular_to_superscript_numbers[digit]})")
    return s

def compile_search_highlight_regexes(search_string):
    """Compile alternation regexes for highlighting the fragments of `search_string` in text.

    Same approach as SillyTavern-Timelines: sort fragments so the longest matches first
    (prefers longest match when fragments share substrings, e.g. "laser las").

    Returns `(maybe_regex_case_sensitive, maybe_regex_case_insensitive)`. Each entry is either a compiled
    `re.Pattern` (truthy), or `None` (falsy) if no fragments of that kind exist — including when
    `search_string` is empty, in which case both are `None`. The pair can be passed as is to
    `has_search_highlight`, and to `dpg_markdown.add_text(..., highlight=...)`, which skips a `None`.
    """
    if not search_string:
        return None, None

    case_sensitive_fragments, case_insensitive_fragments = search_string_to_fragments(search_string, sort=True)

    case_sensitive_fragments = [search_fragment_to_highlight_regex_fragment(x) for x in case_sensitive_fragments]
    case_insensitive_fragments = [search_fragment_to_highlight_regex_fragment(x) for x in case_insensitive_fragments]

    maybe_regex_case_sensitive = None
    maybe_regex_case_insensitive = None
    if case_sensitive_fragments:
        maybe_regex_case_sensitive = re.compile(f"({'|'.join(case_sensitive_fragments)})")
    if case_insensitive_fragments:
        maybe_regex_case_insensitive = re.compile(f"({'|'.join(case_insensitive_fragments)})", re.IGNORECASE)

    return maybe_regex_case_sensitive, maybe_regex_case_insensitive

def has_search_highlight(text, maybe_regex_case_sensitive, maybe_regex_case_insensitive):
    """Whether any search-match fragment occurs in `text`.

    `maybe_regex_case_sensitive`, `maybe_regex_case_insensitive`: from `compile_search_highlight_regexes`,
        which see. Either may be `None`, and both are when no search is active, in which case this is False.

    Worth asking before rendering: text with nothing to highlight renders as plain text, which is much
    faster than Markdown.
    """
    return any(maybe_regex.search(text)
               for maybe_regex in (maybe_regex_case_sensitive, maybe_regex_case_insensitive)
               if maybe_regex)


def search_highlight_spans(text: str, regexes) -> list[tuple[int, int]]:
    """Return `(start, end)` for every search match in `text`, in order, merged where they touch or overlap, so
    that one highlighted stretch is one span.

    `regexes`: compiled patterns or `None`s, such as the pair from `compile_search_highlight_regexes`.

    Overlapping matches count, of different patterns and of one: a query's fragments become one alternation,
    so for the query "photo otoca", "photocatalytic" holds "photo" at 0-5 and "otoca" at 2-7, and the result
    is `[(0, 7)]`.
    """
    spans = []
    for regex in regexes:
        if not regex:
            continue
        # `finditer` resumes where its last match ended, and so would find "photo" alone in the example
        # above; resuming one past where each match began finds the overlapping ones too.
        position = 0
        while (match := regex.search(text, position)) is not None:
            if match.end() > match.start():  # an empty match highlights nothing
                spans.append(match.span())
            position = match.start() + 1
    spans.sort()
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged

def chunkify_text(text: str, chunk_size: int, overlap: int, extra: float, trimmer: Optional[Callable] = None) -> List[Dict]:
    """Sliding-window text chunker with overlap, e.g. for chunking documents for fine-grained search.

    See also `raven.librarian.hybridir.merge_contiguous_spans`, which does unchunking (the inverse operation)
    for its search results.

    `text`: The text to be chunked.

    `chunk_size`: The length of one chunk, in characters (technically, Unicode codepoints,
                  because Python's internal string format).

                  The final chunk may be up to `extra` larger, to avoid leaving a very short chunk at the end
                  (if the length of `text` did not divide well with `chunk_size`).

    `extra`:   Orphan control parameter, as fraction of `chunk_size`, to avoid leaving a very small amount
               of text into a chunk of its own at the end of the document (in the common case where the length
               of the document does not divide evenly by `chunk_size`).

               E.g. `extra=0.4` allows placing an extra 40% of `chunk_size` of text into the last chunk of the
               document. Hence the remainder of text at the end of the document is split into a separate small
               chunk only if that extra 40% is not enough to accommodate it. If it fits into that, we instead
               make the previous chunk larger (by up to 40%), and place the remainder there.

    `overlap`: How much of the end of the previous chunk should be included in the next chunk,
               to avoid losing context at the seams.

               E.g. if `chunk_size` is 2000 characters and you want a 25% overlap, set `overlap=500`.

               For non-overlapping fixed-size chunking, set `overlap=0`.

    `trimmer`: Optional callback to clean up the start/end of a chunk, e.g. to a whole-sentence
               or whole-word boundary.

               Signature: str -> (str, int)

               The `trimmer` receives three arguments:
                  `overlap`: the `overlap` argument above, passed through.
                             You'll need this if you want to trim at the beginning of the chunk (see below).
                  `mode`: one of "first", "middle", "last"
                          "first" means this is the first chunk, so the beginning MUST NOT be trimmed.
                          "middle" means this chunk is in anywhere in the middle.
                          "last" means this is the last chunk, so the end MUST NOT be trimmed.
                  `text`: the text of the chunk before trimming

               The `trimmer` must return a tuple `(trimmed_chunk, offset)`, where `offset` means
               how many characters were trimmed from the beginning. If you trimmed the end only,
               then return `offset=0`.

               Trim only, DO NOT make any other edits!

               Note that when a trimmer is in use:
                   - The final size of any given chunk, after trimming, may be smaller than `chunk_size`.
                   - `overlap` is counted backward from the end of the *trimmed* chunk.
                   - If the beginning is trimmed more than there is overlap, then some text will be dropped.
                     It is highly recommended to avoid doing so.

               An NLP pipeline can be useful as a component for building a high-quality trimmer.

    Returns a list of chunks of the form
        `{"text": actual_content, "chunk_id": running_number, "offset": start_offset_in_original_text}`.

    The `chunk_id` is provided primarily just for information and for debugging.
    The chunks are numbered 0, 1, ...

    The offsets can be used e.g. for unchunking search results (see `merge_contiguous_spans`
    in `raven.librarian.hybridir` for an example).

    If `text` is at most `chunk_size` characters in length, returns a single chunk in the same format.
    """
    # TODO: better `extra` mechanism: adjust chunk size instead, to spread the extra content evenly?

    if len(text) <= (1 + extra) * chunk_size:
        return [{"text": text, "chunk_id": 0, "offset": 0}]

    chunks = []
    chunk_id = 0
    start = 0
    is_last = False
    while start < len(text):
        if len(text) - start <= (1 + extra) * chunk_size:
            chunk = text[start:]
            is_last = True
        else:
            chunk = text[start:start + chunk_size]

        if trimmer is not None:
            if start == 0:
                mode = "first"
            elif is_last:
                mode = "last"
            else:
                mode = "middle"
            chunk, offset = trimmer(overlap, mode, chunk)
            start = start + offset

        chunks.append({"text": chunk,
                       "chunk_id": chunk_id,
                       "offset": start})
        if is_last:
            break
        delta = len(chunk) - overlap
        if delta <= 0:
            assert False
        start += delta
        chunk_id += 1
    return chunks


def toml_string(value: str) -> str:
    """`value` as a TOML basic string. The standard library reads TOML (`tomllib`) and does not write it, so a
    file written by hand quotes its strings with this."""
    escapes = {"\\": "\\\\", '"': '\\"', "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}
    return '"' + "".join(escapes.get(char, f"\\u{ord(char):04x}" if ord(char) < 0x20 or ord(char) == 0x7f else char)
                         for char in value) + '"'
