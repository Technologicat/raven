"""Unit tests for raven.common.utils."""

import gc
import logging
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

from raven.common import utils
from raven.common.text import emphasis


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_name_parts(*, last, von=None, first=None, jr=None):
    """Create a mock bibtexparser NameParts-like object."""
    return types.SimpleNamespace(last=last,
                                 von=von or [],
                                 first=first or [],
                                 jr=jr or [])


# ---------------------------------------------------------------------------
# File utilities
# ---------------------------------------------------------------------------

class TestAbsolutizeFilename:
    def test_relative_becomes_absolute(self):
        result = utils.absolutize_filename("foo/bar.txt")
        assert os.path.isabs(result)

    def test_tilde_expanded(self):
        result = utils.absolutize_filename("~/foo.txt")
        assert "~" not in result

    def test_already_absolute(self):
        # Use this test file's own path as a known-absolute input: it exists,
        # it's absolute on every OS, and `absolutize_filename` (which calls
        # `Path.resolve()`) should return it as a fixed point.  A hardcoded
        # POSIX path like "/tmp/foo.txt" does NOT work cross-platform:
        #  - On macOS, `/tmp` is a symlink to `/private/tmp`, so `resolve()`
        #    returns `/private/tmp/foo.txt` — assertion fails.
        #  - On Windows, `/tmp/foo.txt` is not absolute at all; `resolve()`
        #    drive-prefixes it to something like `D:\tmp\foo.txt`.
        # Resolving the reference first makes the comparison symlink-proof.
        already_absolute = str(pathlib.Path(__file__).resolve())
        result = utils.absolutize_filename(already_absolute)
        assert result == already_absolute


class TestStripExt:
    def test_basic(self):
        assert utils.strip_ext("/foo/bar.bib") == "/foo/bar"

    def test_no_extension(self):
        assert utils.strip_ext("/foo/bar") == "/foo/bar"

    def test_multiple_dots(self):
        assert utils.strip_ext("/foo/bar.tar.gz") == "/foo/bar.tar"


class TestMakeCacheFilename:
    # `make_cache_filename` uses `os.path.join` internally, which returns
    # results with the native path separator — `/` on POSIX, `\` on
    # Windows.  Compare against `os.path.join` (same idiom) rather than
    # hardcoded forward-slash strings, so the expected value matches the
    # function's actual output on every OS.
    def test_basic(self):
        result = utils.make_cache_filename("data/papers.bib", "vectors", "npy")
        assert result == os.path.join("data", "papers_vectors.npy")

    def test_pathlib_input(self):
        result = utils.make_cache_filename(pathlib.Path("data/papers.bib"), "cache", "pkl")
        assert result == os.path.join("data", "papers_cache.pkl")

    def test_no_directory(self):
        result = utils.make_cache_filename("papers.bib", "vectors", "npy")
        assert result == "papers_vectors.npy"


class TestCacheDirectory:
    def test_the_directory_is_named_for_the_input_beside_it(self):
        assert utils.cache_directory("data/papers.bib") == pathlib.Path("data") / "papers"

    def test_a_str_and_a_path_give_the_same(self):
        assert utils.cache_directory("data/papers.bib") == utils.cache_directory(pathlib.Path("data/papers.bib"))


class TestValidateCacheMtime:
    def test_cache_newer_than_original(self, tmp_path):
        orig = tmp_path / "orig.txt"
        orig.write_text("original")
        time.sleep(0.05)
        cache = tmp_path / "cache.txt"
        cache.write_text("cached")
        assert utils.validate_cache_mtime(str(cache), str(orig)) is True

    def test_cache_older_than_original(self, tmp_path):
        cache = tmp_path / "cache.txt"
        cache.write_text("cached")
        time.sleep(0.05)
        orig = tmp_path / "orig.txt"
        orig.write_text("original")
        assert utils.validate_cache_mtime(str(cache), str(orig)) is False


class TestAtomicWrite:
    def test_writes_text(self, tmp_path):
        target = tmp_path / "state.json"
        with utils.atomic_write(target) as f:
            f.write("héllo")
        assert target.read_text(encoding="utf-8") == "héllo"

    def test_writes_bytes(self, tmp_path):
        target = tmp_path / "blob.bin"
        with utils.atomic_write(target, mode="wb") as f:
            f.write(b"\x00\x01")
        assert target.read_bytes() == b"\x00\x01"

    def test_replaces_existing_content(self, tmp_path):
        target = tmp_path / "state.json"
        target.write_text("old", encoding="utf-8")
        with utils.atomic_write(target) as f:
            f.write("new")
        assert target.read_text(encoding="utf-8") == "new"

    @pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
    def test_a_write_that_dies_partway_keeps_the_previous_content(self, tmp_path, exc_type):
        # KeyboardInterrupt too: saves run at interpreter exit, where it is a live possibility.
        target = tmp_path / "state.json"
        target.write_text("previous", encoding="utf-8")
        with pytest.raises(exc_type):
            with utils.atomic_write(target) as f:
                f.write("a fragment")
                f.flush()
                raise exc_type()
        assert target.read_text(encoding="utf-8") == "previous"
        assert list(tmp_path.iterdir()) == [target], f"a temp file was left behind: {list(tmp_path.iterdir())}"

    @staticmethod
    def _held_open(monkeypatch, refusals: int) -> list:
        """Make `os.replace` refuse the first `refusals` calls, as Windows does while another program has the file
        open. Returns the list of attempts made, which grows as they happen."""
        real_replace = os.replace
        attempts = []
        def replace(source, destination):
            attempts.append(destination)
            if len(attempts) <= refusals:
                raise PermissionError(13, "The process cannot access the file because it is being used by another process")
            real_replace(source, destination)
        monkeypatch.setattr(utils.os, "replace", replace)
        monkeypatch.setattr(utils, "_REPLACE_RETRY_FIRST_DELAY", 0.001)
        monkeypatch.setattr(utils, "_REPLACE_RETRY_MAX_DELAY", 0.001)
        return attempts

    def test_on_windows_a_replace_refused_while_the_file_is_held_open_is_tried_again(self, tmp_path, monkeypatch):
        monkeypatch.setattr(utils, "_RETRY_REPLACE_ON_PERMISSION_ERROR", True)
        attempts = self._held_open(monkeypatch, refusals=2)
        target = tmp_path / "chat.json"
        target.write_text("previous", encoding="utf-8")
        with utils.atomic_write(target) as f:
            f.write("new")
        assert len(attempts) == 3, "the fixture did not refuse the replace, so this tests nothing"
        assert target.read_text(encoding="utf-8") == "new"
        assert list(tmp_path.iterdir()) == [target], f"a temp file was left behind: {list(tmp_path.iterdir())}"

    def test_on_windows_a_file_held_open_for_too_long_still_fails_and_keeps_the_previous_content(self, tmp_path, monkeypatch):
        monkeypatch.setattr(utils, "_RETRY_REPLACE_ON_PERMISSION_ERROR", True)
        attempts = self._held_open(monkeypatch, refusals=10**9)
        monkeypatch.setattr(utils, "_REPLACE_RETRY_BUDGET", 0.05)
        target = tmp_path / "chat.json"
        target.write_text("previous", encoding="utf-8")
        with pytest.raises(PermissionError):
            with utils.atomic_write(target) as f:
                f.write("new")
        assert len(attempts) > 1, "the replace was not tried again before the budget ran out"
        assert target.read_text(encoding="utf-8") == "previous"
        assert list(tmp_path.iterdir()) == [target], f"a temp file was left behind: {list(tmp_path.iterdir())}"

    def test_elsewhere_a_permission_error_is_not_waited_out(self, tmp_path, monkeypatch):
        """There it means the permissions really are wrong, and a second of retrying would only delay the error."""
        monkeypatch.setattr(utils, "_RETRY_REPLACE_ON_PERMISSION_ERROR", False)
        attempts = self._held_open(monkeypatch, refusals=1)
        target = tmp_path / "chat.json"
        with pytest.raises(PermissionError):
            with utils.atomic_write(target) as f:
                f.write("new")
        assert len(attempts) == 1

    def test_a_symlink_has_its_target_replaced(self, tmp_path):
        real = tmp_path / "real.json"
        real.write_text("old", encoding="utf-8")
        link = tmp_path / "link.json"
        try:
            link.symlink_to(real)
        except OSError:  # Windows without the privilege to create symlinks
            pytest.skip("cannot create a symlink here")
        with utils.atomic_write(link) as f:
            f.write("new")
        assert link.is_symlink(), "the link itself was replaced by a regular file"
        assert real.read_text(encoding="utf-8") == "new"

    def test_rejects_other_modes(self, tmp_path):
        with pytest.raises(ValueError):
            with utils.atomic_write(tmp_path / "x", mode="a"):
                pass


class TestOsOpen:
    """`open_file` / `open_in_file_manager` cross-platform dispatch and unified error contract.

    `subprocess.run` is always monkeypatched so no real file manager / viewer is ever launched by the suite.
    """
    def _capture_run(self, monkeypatch):
        """Patch `subprocess.run` to record the command instead of running it; return the record list."""
        calls = []
        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
        monkeypatch.setattr(subprocess, "run", fake_run)
        return calls

    def test_missing_path_raises_filenotfounderror(self, tmp_path):
        # FileNotFoundError is an OSError subclass, so the unified `OSError` contract holds here too.
        with pytest.raises(FileNotFoundError):
            utils.open_file(tmp_path / "does_not_exist.png")

    def test_linux_open_file_dispatches_xdg_open(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        calls = self._capture_run(monkeypatch)
        target = tmp_path / "image.png"
        target.write_bytes(b"x")
        utils.open_file(target)
        assert calls == [["xdg-open", str(target.expanduser())]]

    def test_linux_open_in_file_manager_dispatches_xdg_open(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        calls = self._capture_run(monkeypatch)
        utils.open_in_file_manager(tmp_path)  # a directory
        assert calls == [["xdg-open", str(tmp_path.expanduser())]]

    def test_macos_dispatches_open(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        calls = self._capture_run(monkeypatch)
        target = tmp_path / "image.png"
        target.write_bytes(b"x")
        utils.open_file(target)
        assert calls == [["open", str(target.expanduser())]]

    def test_windows_dispatches_startfile(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        started = []
        # os.startfile exists only on Windows, so it isn't there to patch on Linux CI — inject it.
        monkeypatch.setattr(os, "startfile", (lambda p: started.append(p)), raising=False)
        target = tmp_path / "image.png"
        target.write_bytes(b"x")
        utils.open_file(target)
        assert started == [str(target.expanduser())]

    def test_called_process_error_is_reraised_as_oserror(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        def fake_run(cmd, *args, **kwargs):
            raise subprocess.CalledProcessError(returncode=4, cmd=cmd)
        monkeypatch.setattr(subprocess, "run", fake_run)
        target = tmp_path / "image.png"
        target.write_bytes(b"x")
        with pytest.raises(OSError) as excinfo:
            utils.open_file(target)
        assert not isinstance(excinfo.value, subprocess.CalledProcessError)  # unified to OSError, not the raw subprocess type
        assert isinstance(excinfo.value.__cause__, subprocess.CalledProcessError)  # but the cause is preserved


# ---------------------------------------------------------------------------
# Misc utilities
# ---------------------------------------------------------------------------

class TestMakeBlankIndexArray:
    def test_empty_int64(self):
        result = utils.make_blank_index_array()
        assert isinstance(result, np.ndarray)
        assert len(result) == 0
        assert result.dtype == np.int64


# ---------------------------------------------------------------------------
# BibTeX author formatting
# ---------------------------------------------------------------------------

class TestFormatBibtexAuthor:
    def test_simple_last_name(self):
        author = _make_name_parts(last=["Knuth"])
        assert utils.format_bibtex_author(author) == "Knuth"

    def test_multi_word_last_name(self):
        author = _make_name_parts(last=["Brinch", "Hansen"])
        assert utils.format_bibtex_author(author) == "Brinch Hansen"

    def test_von_part(self):
        author = _make_name_parts(von=["van"], last=["Beethoven"])
        assert utils.format_bibtex_author(author) == "van Beethoven"

    def test_jr_part(self):
        author = _make_name_parts(last=["Beeblebrox"], jr=["IV"])
        assert utils.format_bibtex_author(author) == "Beeblebrox IV"

    def test_all_parts(self):
        author = _make_name_parts(von=["de", "la"], last=["Cruz"], jr=["III"], first=["Juan"])
        assert utils.format_bibtex_author(author) == "de la Cruz III"

    def test_empty_last_raises(self):
        author = _make_name_parts(last=[])
        with pytest.raises(ValueError, match="missing last name"):
            utils.format_bibtex_author(author)


class TestFormatBibtexAuthors:
    def test_single_author(self):
        authors = [_make_name_parts(last=["Knuth"])]
        assert utils.format_bibtex_authors(authors) == "Knuth"

    def test_two_authors(self):
        authors = [_make_name_parts(last=["Knuth"]),
                   _make_name_parts(last=["Lamport"])]
        assert utils.format_bibtex_authors(authors) == "Knuth and Lamport"

    def test_two_authors_with_another_conjunction(self):
        authors = [_make_name_parts(last=["Knuth"]),
                   _make_name_parts(last=["Lamport"])]
        assert utils.format_bibtex_authors(authors, conjunction="&") == "Knuth & Lamport"

    def test_three_authors_et_al(self):
        authors = [_make_name_parts(last=["Knuth"]),
                   _make_name_parts(last=["Lamport"]),
                   _make_name_parts(last=["Dijkstra"])]
        assert utils.format_bibtex_authors(authors) == "Knuth et al."

    def test_empty_list(self):
        assert utils.format_bibtex_authors([]) == ""

    def test_invalid_author_returns_empty(self):
        # An author with no last name should cause a warning and return ""
        authors = [_make_name_parts(last=[])]
        assert utils.format_bibtex_authors(authors) == ""

    def test_latex_accents_are_decoded_like_titles_and_abstracts(self):
        """A citation string is for reading, so it gets the same treatment the title already got.

        `H{\\"a}m{\\"a}l{\\"a}inen` is a spelling of a name, not a name. Titles and abstracts have always
        run through `unicodize_basic_markup`; authors did not, which is how a citation could read
        `H{"a}m{"a}l{"a}inen` on screen while the title beside it rendered correctly.
        """
        authors = [_make_name_parts(last=[r'H{\"a}m{\"a}l{\"a}inen']),
                   _make_name_parts(last=[r'Erkkil{\"a}'])]
        assert utils.format_bibtex_authors(authors) == "Hämäläinen and Erkkilä"

    def test_the_raw_field_is_not_this_function_s_concern(self):
        # Lossless export is served by keeping the BibTeX field alongside (the Visualizer importer
        # stores `bibtex_author`), not by refusing to decode here.
        authors = [_make_name_parts(last=[r'Bj{\"o}rklund'])]
        assert utils.format_bibtex_authors(authors) == "Björklund"


# ---------------------------------------------------------------------------
# String normalization
# ---------------------------------------------------------------------------

class TestNormalizeWhitespace:
    def test_multiple_spaces(self):
        assert utils.normalize_whitespace("hello   world") == "hello world"

    def test_tabs_and_newlines(self):
        assert utils.normalize_whitespace("hello\t\nworld") == "hello world"

    def test_leading_trailing(self):
        assert utils.normalize_whitespace("  hello  ") == "hello"

    def test_empty_string(self):
        assert utils.normalize_whitespace("") == ""

    def test_already_normal(self):
        assert utils.normalize_whitespace("hello world") == "hello world"


class TestNormalizeUnicode:
    def test_nfkc_normalization(self):
        # Fullwidth "Ａ" (U+FF21) → regular "A"
        assert utils.normalize_unicode("\uff21") == "A"

    def test_regular_ascii_unchanged(self):
        assert utils.normalize_unicode("hello") == "hello"

    def test_compatibility_superscript(self):
        # Unicode superscript 2 (U+00B2) stays as ² in NFKC
        # But ﬁ (U+FB01, fi ligature) → "fi"
        assert utils.normalize_unicode("\ufb01") == "fi"

    def test_the_unicode_hyphens_become_the_ascii_one(self):
        import unicodedata
        word = "co\u2010occurrence"  # HYPHEN, which UI fonts often lack
        assert unicodedata.normalize("NFKC", word) != "co-occurrence", "control: NFKC alone keeps it"
        assert utils.normalize_unicode(word) == "co-occurrence"
        assert utils.normalize_unicode("self\u2011regulated") == "self-regulated"  # NON-BREAKING HYPHEN
        assert utils.unicodize_basic_markup(word) == "co-occurrence", "what a title or an abstract is cleaned with"
        assert utils.normalize_search_string(word) == utils.normalize_search_string("co-occurrence"), \
            "a search typed with the ASCII hyphen finds it"


class TestStripDiacritics:
    def test_accents_go_and_the_base_letters_stay(self):
        assert utils.strip_diacritics("S\u00e1 Garc\u00eda-Taibo P\u00e9rez \u00c4") == "Sa Garcia-Taibo Perez A"

    def test_a_decomposed_accent_goes_too(self):
        assert utils.strip_diacritics("e\u0301") == "e"  # "e" + COMBINING ACUTE ACCENT

    def test_compatibility_forms_are_flattened(self):
        assert utils.strip_diacritics("\ufb01\uff21") == "fiA"  # fi ligature, fullwidth A

    def test_letters_that_are_not_an_accented_base_are_kept(self):
        # No decomposition exists for these, so they are not "diacritics" to strip.
        assert utils.strip_diacritics("Bra\u00dfler \u00d8vreb\u00f8") == "Bra\u00dfler \u00d8vreb\u00f8"


class TestUnicodizeBasicMarkup:
    def test_html_subscript(self):
        assert utils.unicodize_basic_markup("CO<sub>2</sub>") == "CO₂"

    def test_html_superscript(self):
        assert utils.unicodize_basic_markup("x<sup>2</sup>") == "x²"

    def test_latex_percent(self):
        assert utils.unicodize_basic_markup(r"100\%") == "100%"

    def test_latex_dollar(self):
        assert utils.unicodize_basic_markup(r"\$5") == "$5"

    def test_html_entity_le(self):
        assert utils.unicodize_basic_markup("x &le; y") == "x ≤ y"

    def test_html_entity_ge(self):
        assert utils.unicodize_basic_markup("x &ge; y") == "x ≥ y"

    def test_html_entity_auml(self):
        assert utils.unicodize_basic_markup("&auml;") == "ä"

    def test_html_entity_amp(self):
        assert utils.unicodize_basic_markup("Bell &amp; Howell") == "Bell & Howell"

    def test_html_entity_amp_after_a_bibtex_escape(self):
        # How this one actually arrives: a database exports HTML into a BibTeX field, something escapes
        # the ampersand for BibTeX, and `\&amp;` reaches here. The `\&` is unescaped early in the
        # function, so the entity is what is left to decode.
        assert utils.unicodize_basic_markup(r"in-context Q\&amp;A") == "in-context Q&A"

    def test_html_entity_nbsp_becomes_an_ordinary_space(self):
        assert utils.unicodize_basic_markup(r"1)\&nbsp;additional examples") == "1) additional examples"

    def test_an_escaped_entity_decodes_only_once(self):
        """`&amp;lt;` is how a source writes a literal `&lt;`, and it must stay one.

        The property this pins is that each entity is decoded once: the `&` that `&amp;` produces must not
        combine with what follows into a second entity. Decoding it that way would turn this into `<` —
        the text made to say something the author did not write, silently.
        """
        assert utils.unicodize_basic_markup("&amp;lt;") == "&lt;"

    def test_a_numeric_ampersand_decodes_only_once_too(self):
        # The same property by the other spelling, which the two-stage decode has to spare in its first
        # stage: `&#38;` is an ampersand as surely as `&amp;` is.
        assert utils.unicodize_basic_markup("&#38;lt;") == "&lt;"

    def test_any_named_html5_entity_is_decoded(self):
        assert utils.unicodize_basic_markup("caf&eacute; &mdash; na&iuml;ve") == "café — naïve"

    def test_numeric_entities_are_decoded(self):
        # The commonest in a database export: a typographic apostrophe, in either base.
        assert utils.unicodize_basic_markup("Smith&#8217;s and Jones&#x2019;s") == "Smith’s and Jones’s"

    def test_an_entity_inside_a_subscript_is_decoded_before_the_subscript_pass(self):
        # Otherwise the pass sees the entity's letters rather than one α, and writes `H_{&alpha;}`.
        # Unicode has no subscript α, so the decoded one is written in LaTeX's notation.
        assert utils.unicodize_basic_markup("H<sub>&alpha;</sub>") == "H_α"

    def test_an_entity_naming_nothing_is_left_alone(self):
        assert utils.unicodize_basic_markup("a &foo; b") == "a &foo; b"

    def test_an_entity_without_its_semicolon_is_left_alone(self):
        # HTML5 decodes `&copy` bare, which would turn "&copyright" into "©right".
        assert utils.unicodize_basic_markup("the &copyright notice") == "the &copyright notice"

    def test_html_entity_ouml(self):
        assert utils.unicodize_basic_markup("&Ouml;") == "Ö"

    def test_html_bold_becomes_markdown(self):
        assert utils.unicodize_basic_markup("<b>bold</b>") == "**bold**"
        assert utils.unicodize_basic_markup("<strong>bold</strong>") == "**bold**"

    def test_html_italic_becomes_markdown(self):
        assert utils.unicodize_basic_markup("<i>italic</i>") == "*italic*"

    def test_asterisks_already_there_can_be_escaped_so_only_the_written_emphasis_reads_as_emphasis(self):
        text = utils.unicodize_basic_markup("Cp*Ir and Cp*Rh, <i>in vitro</i>", escape_asterisks=True)
        assert text == r"Cp\*Ir and Cp\*Rh, *in vitro*"
        # control: unescaped, the two literal asterisks pair up as emphasis
        assert "Ir and Cp" in [run for run, style in emphasis.parse(utils.unicodize_basic_markup("Cp*Ir and Cp*Rh"))
                               if style == "italic"]
        assert utils.unicodize_basic_markup("<em>italic</em>") == "*italic*"

    def test_underline_stays_inline_html(self):
        # Markdown has no underline syntax (`_x_` is italic); CommonMark passes raw `<u>` through.
        assert utils.unicodize_basic_markup("<u>underline</u>") == "<u>underline</u>"
        assert utils.unicodize_basic_markup(r"\underline{underline}") == "<u>underline</u>"

    def test_whitespace_inside_emphasis_moves_outside(self):
        # `** Methods **` is not emphasis to a Markdown reader.
        assert utils.unicodize_basic_markup("a<b> Methods </b>b") == "a **Methods** b"
        assert utils.unicodize_basic_markup("a<i> </i>b") == "a b"

    def test_latex_emphasis_becomes_markdown(self):
        assert utils.unicodize_basic_markup(r"the \textit{in vitro} case") == "the *in vitro* case"
        assert utils.unicodize_basic_markup(r"\emph{very} \textbf{bold}") == "*very* **bold**"

    def test_latex_emphasis_around_a_case_protected_group(self):
        assert utils.unicodize_basic_markup(r"\textit{{AutoPBL}} rules") == "*AutoPBL* rules"

    def test_latex_angle_brackets(self):
        assert utils.unicodize_basic_markup(r"p \textless .001, d \textgreater{} 0.5") == "p <.001, d > 0.5"

    def test_latex_angle_brackets_do_not_make_markup(self):
        assert utils.unicodize_basic_markup(r"\textless b\textgreater x") == "<b>x"

    def test_a_script_converts_only_when_every_character_can(self):
        # Unicode has no subscript g, and a half-converted "Mₐgₑ" reads worse than none.
        assert utils.unicodize_basic_markup("M<sub>age</sub> = 12.9") == "M_{age} = 12.9"
        assert utils.unicodize_basic_markup("x<sup>n+1</sup>") == "xⁿ⁺¹"

    def test_a_single_unconvertible_character_takes_no_braces(self):
        assert utils.unicodize_basic_markup("x<sub>q</sub>") == "x_q"

    def test_latex_scripts_keep_their_braces_through_brace_stripping(self):
        # What the Visualizer's importer meets in a `.bib` written by `raven-fillbib`.
        assert utils.unicodize_basic_markup(r"M\textsubscript{age} and T\textsubscript{{eff}}") == "M_{age} and T_{eff}"

    def test_latex_super_and_subscripts(self):
        assert utils.unicodize_basic_markup(r"CO\textsubscript{2} at 10\textsuperscript{3} K") == "CO₂ at 10³ K"

    def test_lt_gt_entities_last(self):
        # &lt; and &gt; should be replaced after HTML tags are processed
        assert utils.unicodize_basic_markup("a &lt; b &gt; c") == "a < b > c"

    def test_combined(self):
        result = utils.unicodize_basic_markup("H<sub>2</sub>O at 100&le;T")
        assert result == "H₂O at 100≤T"

    # BibTeX case-preservation grouping braces: `bibtexparser` hands us the raw
    # field value, and `{Word}` / `{ACRONYM}` grouping braces must be stripped
    # before the text is shown to the user.

    # Letter-named accent commands (`\c`, `\v`, `\u`, `\H`, `\k`, `\r`) accept their argument either
    # braced or space-separated: a LaTeX control word ends at the first non-letter, so the space *is*
    # the terminator. Real `.bib` files use the space form heavily, because the idiom wraps the whole
    # accent in a case-protecting group — `Tr{\c e}bicki` rather than `Tr\c{e}bicki`.

    def test_letter_accent_with_braced_argument(self):
        assert utils.unicodize_basic_markup(r"Tr\c{e}bicki") == "Trȩbicki"

    def test_letter_accent_with_space_separated_argument(self):
        assert utils.unicodize_basic_markup(r"Tr{\c e}bicki") == "Trȩbicki"

    def test_both_spellings_of_a_letter_accent_agree(self):
        for braced, spaced in ((r"\k{a}", r"{\k a}"),
                               (r"\v{s}", r"{\v s}"),
                               (r"\r{a}", r"{\r a}")):
            assert utils.unicodize_basic_markup(braced) == utils.unicodize_basic_markup(spaced)

    def test_punctuation_accents_do_not_take_a_space(self):
        # `\"` self-terminates, so a space after it is a literal space, not a separator. Decoding
        # `\" a` as "ä" would silently eat a word boundary.
        assert utils.unicodize_basic_markup(r'H\"am\"al\"ainen') == "Hämäläinen"
        assert "ä" not in utils.unicodize_basic_markup(r'x \" a y')

    def test_bibtex_case_group_single_word(self):
        assert utils.unicodize_basic_markup("{AutoPBL}") == "AutoPBL"

    def test_bibtex_case_groups_multiple(self):
        assert utils.unicodize_basic_markup("{An} {LLM}-powered") == "An LLM-powered"

    def test_bibtex_case_group_nested(self):
        # Doubly-wrapped forms like `{{AutoPBL}}` do occur (e.g. from Zotero export).
        assert utils.unicodize_basic_markup("{{AutoPBL}}") == "AutoPBL"

    def test_bibtex_case_group_realistic_title(self):
        src = "{AutoPBL}: {An} {LLM}-powered {Platform}"
        assert utils.unicodize_basic_markup(src) == "AutoPBL: An LLM-powered Platform"

    # `\{` / `\}` (literal escaped braces, produced by `raven.papers.utils.bibtex_escape`)
    # must survive the grouping-brace stripping pass. Regression guard for commit ea7a095.

    def test_latex_literal_braces_preserved(self):
        assert utils.unicodize_basic_markup(r"\{literal\}") == "{literal}"

    def test_latex_literal_braces_mixed_with_grouping(self):
        assert utils.unicodize_basic_markup(r"{Word} and \{literal\}") == "Word and {literal}"

    # LaTeX diacritics: both braced (`\X{c}`) and unbraced (`\Xc`) forms of accent
    # commands, plus single-token ligatures. Coverage spans the common European
    # cases that show up in author names and paper titles in bibliographies.

    def test_latex_diacritic_umlaut_unbraced(self):
        assert utils.unicodize_basic_markup(r'Jer\"onen') == "Jerönen"

    def test_latex_diacritic_acute_unbraced(self):
        assert utils.unicodize_basic_markup(r"caf\'e") == "café"

    def test_latex_diacritic_umlaut_braced(self):
        assert utils.unicodize_basic_markup(r'{\"u}ber') == "über"

    def test_latex_diacritic_umlaut_braced_capital(self):
        assert utils.unicodize_basic_markup(r'The \"{O}stberg effect') == "The Östberg effect"

    def test_latex_diacritic_cedilla_braced(self):
        assert utils.unicodize_basic_markup(r"\c{c}edilla") == "çedilla"

    def test_latex_diacritic_caron_braced(self):
        assert utils.unicodize_basic_markup(r"\v{s}afe") == "šafe"

    def test_latex_diacritic_dotless_i_under_umlaut(self):
        # `\"{\i}` uses dotless-i as a typesetting trick; intended letter is i.
        assert utils.unicodize_basic_markup(r'na\"{\i}ve') == "naïve"

    def test_latex_ligature_ae(self):
        assert utils.unicodize_basic_markup(r"\ae on") == "æ on"

    def test_latex_ligature_oslash_braced(self):
        # The idiomatic `{\o}` form — braces are the command terminator,
        # not case-preservation.
        assert utils.unicodize_basic_markup(r"{\o}nly") == "ønly"

    def test_latex_ligature_ss(self):
        assert utils.unicodize_basic_markup(r"\ss tr") == "ß tr"

    def test_latex_ligature_does_not_match_inside_identifier(self):
        # `\oethr` isn't a real LaTeX command; lookahead must prevent `\oe` from
        # being stripped out of longer backslash-sequences.
        assert utils.unicodize_basic_markup(r"\oethr") == r"\oethr"


# ---------------------------------------------------------------------------
# Search utilities
# ---------------------------------------------------------------------------

class TestNormalizeSearchString:
    def test_whitespace_and_unicode(self):
        assert utils.normalize_search_string("  hello   world  ") == "hello world"

    def test_subscript_to_regular(self):
        assert utils.normalize_search_string("O₂") == "O2"

    def test_superscript_to_regular(self):
        assert utils.normalize_search_string("x²") == "x2"

    def test_mixed(self):
        assert utils.normalize_search_string("CO₂  and  x²") == "CO2 and x2"


class TestSearchStringToFragments:
    def test_all_lowercase_is_case_insensitive(self):
        cs, ci = utils.search_string_to_fragments("cat photo", sort=False)
        assert cs == []
        assert ci == ["cat", "photo"]

    def test_uppercase_is_case_sensitive(self):
        cs, ci = utils.search_string_to_fragments("Cat photo", sort=False)
        assert cs == ["Cat"]
        assert ci == ["photo"]

    def test_sort_longest_first(self):
        cs, ci = utils.search_string_to_fragments("a bb ccc", sort=True)
        assert ci == ["ccc", "bb", "a"]

    def test_unsorted_preserves_order(self):
        cs, ci = utils.search_string_to_fragments("a bb ccc", sort=False)
        assert ci == ["a", "bb", "ccc"]

    def test_empty_string(self):
        cs, ci = utils.search_string_to_fragments("", sort=False)
        assert cs == []
        assert ci == []

    def test_single_fragment(self):
        cs, ci = utils.search_string_to_fragments("photocatalytic", sort=False)
        assert ci == ["photocatalytic"]

    def test_subscripts_normalized(self):
        cs, ci = utils.search_string_to_fragments("CO₂", sort=False)
        # "CO2" has uppercase letters, so it's case-sensitive
        assert cs == ["CO2"]
        assert ci == []


class TestMakeSearchMatcher:
    def test_lowercase_query_ignores_case(self):
        matches = utils.make_search_matcher("readme")
        assert matches("README.txt")
        assert matches("readme.txt")
        assert matches("ReadMe.TXT")

    def test_query_with_uppercase_is_case_sensitive(self):
        matches = utils.make_search_matcher("README")
        assert matches("README.txt")
        assert not matches("readme.txt")

    def test_fragments_match_anywhere_and_in_any_order(self):
        """The HELM/Firefox behavior: fragments are ANDed, position and order are free."""
        matches = utils.make_search_matcher("photo cat")
        assert matches("photocatalytic")
        assert matches("cat_photo.png")
        assert not matches("photosynthesis")

    def test_mixed_case_fragments_are_judged_separately(self):
        matches = utils.make_search_matcher("Cat photo")
        assert matches("Cat photo")
        assert matches("Cat PHOTO")  # "photo" is lowercase in the query, so its case is free
        assert not matches("cat photo")  # ...but "Cat" is not, so this one must match exactly

    def test_empty_query_accepts_everything(self):
        """So a call site with no query needs no special case, which is the reason it is spelled this way."""
        matches = utils.make_search_matcher("")
        assert matches("anything at all")
        assert matches("")

    def test_query_is_normalized(self):
        """`normalize_search_string` runs on the query, so a subscript typed by the user still finds "CO2"."""
        matches = utils.make_search_matcher("CO₂")
        assert matches("CO2 capture")

    def test_matcher_can_be_reused(self):
        """Compile once, test many — the whole point of returning a predicate."""
        matches = utils.make_search_matcher("report")
        assert [name for name in ["report.pdf", "notes.txt", "final_report.docx"] if matches(name)] == ["report.pdf", "final_report.docx"]


class TestSearchFragmentToHighlightRegex:
    def test_parens_escaped(self):
        result = utils.search_fragment_to_highlight_regex_fragment("f(x)")
        assert r"\(" in result
        assert r"\)" in result

    def test_dot_escaped(self):
        result = utils.search_fragment_to_highlight_regex_fragment("e.g.")
        assert r"\." in result

    def test_brackets_escaped(self):
        result = utils.search_fragment_to_highlight_regex_fragment("[a]")
        assert r"\[" in result
        assert r"\]" in result

    def test_digits_expanded(self):
        result = utils.search_fragment_to_highlight_regex_fragment("H2O")
        # "2" should be expanded to include subscript and superscript variants
        assert "₂" in result
        assert "²" in result

    def test_result_is_valid_regex(self):
        result = utils.search_fragment_to_highlight_regex_fragment("CO2")
        # Should compile without error
        re.compile(result)

    @pytest.mark.parametrize("fragment", ["c++", "a|b", "why?", "x*", "back\\slash", "^caret$", "{2}"])
    def test_every_metacharacter_is_matched_literally(self, fragment):
        # Unescaped, these compile — `++` is a possessive quantifier — and match something else: `c++` marks
        # the `c` alone, `a|b` every `a` and `b`, and `x*` the empty string everywhere.
        regex = re.compile(utils.search_fragment_to_highlight_regex_fragment(fragment))
        haystack = f"a b c {fragment} end"
        assert [m.group(0) for m in regex.finditer(haystack)] == [fragment]


# ---------------------------------------------------------------------------
# Search highlighting
# ---------------------------------------------------------------------------

class TestSearchHighlight:
    @staticmethod
    def highlight(maybe_regex, text):
        """Apply a highlighter the way the consumers do, marking matches so they are visible in an assertion."""
        return maybe_regex.sub(r"<\1>", text)

    def test_no_search_means_no_highlighters(self):
        assert utils.compile_search_highlight_regexes("") == (None, None)

    def test_a_lowercase_fragment_highlights_case_insensitively(self):
        case_sensitive, case_insensitive = utils.compile_search_highlight_regexes("laser")
        assert case_sensitive is None, "a lowercase fragment asks for no case-sensitive highlighting"
        assert self.highlight(case_insensitive, "Laser ablation") == "<Laser> ablation"

    def test_a_fragment_carrying_a_capital_highlights_case_sensitively(self):
        case_sensitive, case_insensitive = utils.compile_search_highlight_regexes("Laser")
        assert case_insensitive is None
        assert self.highlight(case_sensitive, "Laser laser") == "<Laser> laser"

    def test_the_two_kinds_of_fragment_are_compiled_separately(self):
        case_sensitive, case_insensitive = utils.compile_search_highlight_regexes("Laser ablation")
        assert self.highlight(case_sensitive, "Laser Ablation") == "<Laser> Ablation"
        assert self.highlight(case_insensitive, "Laser Ablation") == "Laser <Ablation>"

    def test_the_longest_matching_fragment_wins(self):
        # Fragments share substrings all the time while a search is being typed ("las" is a prefix of
        # "laser"), and an alternation takes the first branch that matches -- so the order they are joined
        # in decides whether the reader sees the whole word marked or just its first three letters.
        _, case_insensitive = utils.compile_search_highlight_regexes("las laser")
        assert self.highlight(case_insensitive, "laser") == "<laser>"

    def test_regex_metacharacters_in_a_fragment_are_matched_literally(self):
        # Search strings are typed by users, and titles are full of parentheses and dots. Unescaped, "f(x)"
        # would compile to a group matching a bare "f", so the highlight would land on the wrong span.
        _, case_insensitive = utils.compile_search_highlight_regexes("f(x)")
        assert self.highlight(case_insensitive, "f(x) and f alone") == "<f(x)> and f alone"

    def test_a_digit_in_a_fragment_also_matches_its_sub_and_superscript_forms(self):
        # Chemical formulae and exponents reach the corpus in both spellings, so a search for "co2" has to
        # find "CO₂" -- the entry the reader was looking at when they typed it.
        _, case_insensitive = utils.compile_search_highlight_regexes("co2")
        assert self.highlight(case_insensitive, "CO₂ capture") == "<CO₂> capture"
        assert self.highlight(case_insensitive, "CO2 capture") == "<CO2> capture"

    # Deciding whether text needs the Markdown renderer. The renderer marks the matches itself
    # (`dpg_markdown`'s own tests cover that); what is left here is the question callers ask first, since
    # text with nothing to highlight renders as plain text, much faster.
    @staticmethod
    def has_highlight(text, search_string):
        case_sensitive, case_insensitive = utils.compile_search_highlight_regexes(search_string)
        return utils.has_search_highlight(text, case_sensitive, case_insensitive)

    def test_a_title_with_no_search_running_has_nothing_to_highlight(self):
        assert not self.has_highlight("Laser ablation of steel", "")

    def test_a_title_that_matches_nothing_has_nothing_to_highlight(self):
        assert not self.has_highlight("Laser ablation of steel", "photocatalysis")

    def test_a_title_matching_a_fragment_of_either_kind_has_a_highlight(self):
        # The control for the two above: the same title, with a search that does match it.
        assert self.has_highlight("Laser ablation of steel", "ablation")
        assert self.has_highlight("Laser ablation of steel", "Laser")

    def test_a_case_sensitive_fragment_in_the_wrong_case_is_no_highlight(self):
        assert not self.has_highlight("laser ablation", "Laser")

    # Where the matches are, for a caller that paints them itself.
    @staticmethod
    def spans(text, search_string):
        return utils.search_highlight_spans(text, utils.compile_search_highlight_regexes(search_string))

    def test_overlapping_matches_of_one_query_are_all_found_and_merged(self):
        # The fragments become one alternation: "photo" is 0-5 and "otoca" 2-7.
        assert self.spans("photocatalytic", "photo otoca") == [(0, 7)]

    def test_matches_of_both_case_rules_merge_where_they_touch(self):
        assert self.spans("TiOxide", "TiO xide") == [(0, 7)]
        # control: apart, they stay apart
        assert self.spans("TiO and xide", "TiO xide") == [(0, 3), (8, 12)]

    def test_no_search_and_no_match_give_no_spans(self):
        assert self.spans("Laser ablation", "") == []
        assert self.spans("Laser ablation", "photocatalysis") == []

    def test_the_compiled_highlighters_are_regexes(self):
        # The contract the docstring states, and what `has_search_highlight`'s truthiness test relies on.
        case_sensitive, case_insensitive = utils.compile_search_highlight_regexes("Laser ablation")
        assert isinstance(case_sensitive, re.Pattern)
        assert isinstance(case_insensitive, re.Pattern)


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

class TestChunkifyText:
    def test_short_text_single_chunk(self):
        chunks = utils.chunkify_text("hello", chunk_size=100, overlap=0, extra=0.4)
        assert len(chunks) == 1
        assert chunks[0]["text"] == "hello"
        assert chunks[0]["chunk_id"] == 0
        assert chunks[0]["offset"] == 0

    def test_exact_chunk_size_single_chunk(self):
        text = "a" * 100
        chunks = utils.chunkify_text(text, chunk_size=100, overlap=0, extra=0.4)
        assert len(chunks) == 1

    def test_multiple_chunks(self):
        text = "a" * 300
        chunks = utils.chunkify_text(text, chunk_size=100, overlap=0, extra=0.0)
        assert len(chunks) == 3
        for i, chunk in enumerate(chunks):
            assert chunk["chunk_id"] == i

    def test_overlap_shared_content(self):
        text = "abcdefghij" * 10  # 100 chars
        chunks = utils.chunkify_text(text, chunk_size=40, overlap=10, extra=0.0)
        assert len(chunks) > 1
        # The end of chunk[0] should appear at the start of chunk[1]
        overlap_from_first = chunks[0]["text"][-10:]
        assert chunks[1]["text"].startswith(overlap_from_first)

    def test_zero_overlap(self):
        text = "a" * 200
        chunks = utils.chunkify_text(text, chunk_size=100, overlap=0, extra=0.0)
        total_len = sum(len(c["text"]) for c in chunks)
        assert total_len == 200

    def test_orphan_control_folds_remainder(self):
        # 130 chars with chunk_size=100 and extra=0.4:
        # remainder is 30, which is < 0.4*100=40, so it should fold into one chunk
        text = "a" * 130
        chunks = utils.chunkify_text(text, chunk_size=100, overlap=0, extra=0.4)
        assert len(chunks) == 1
        assert len(chunks[0]["text"]) == 130

    def test_orphan_control_separate_chunk(self):
        # 160 chars with chunk_size=100 and extra=0.1:
        # remainder is 60, which is > 0.1*100=10, so it becomes a separate chunk
        text = "a" * 160
        chunks = utils.chunkify_text(text, chunk_size=100, overlap=0, extra=0.1)
        assert len(chunks) == 2

    def test_offsets_correct(self):
        text = "a" * 300
        chunks = utils.chunkify_text(text, chunk_size=100, overlap=0, extra=0.0)
        for chunk in chunks:
            assert text[chunk["offset"]:chunk["offset"] + len(chunk["text"])] == chunk["text"]

    def test_chunk_ids_sequential(self):
        text = "a" * 500
        chunks = utils.chunkify_text(text, chunk_size=100, overlap=0, extra=0.0)
        ids = [c["chunk_id"] for c in chunks]
        assert ids == list(range(len(chunks)))

    def test_with_trimmer(self):
        # Trimmer that strips 5 chars from the beginning (except first chunk) and 5 from the end (except last chunk)
        def trimmer(overlap, mode, text):
            if mode == "first":
                return text[:-5], 0
            elif mode == "last":
                return text[5:], 5
            else:  # middle
                return text[5:-5], 5
        text = "a" * 300
        chunks = utils.chunkify_text(text, chunk_size=100, overlap=10, extra=0.0, trimmer=trimmer)
        assert len(chunks) >= 2
        # First chunk should have trimmed end
        assert len(chunks[0]["text"]) == 95

    def test_empty_text(self):
        chunks = utils.chunkify_text("", chunk_size=100, overlap=0, extra=0.4)
        assert len(chunks) == 1
        assert chunks[0]["text"] == ""


class TestCreateDirectory:
    def test_it_creates_the_parents_too(self, tmp_path):
        for spelling in (str(tmp_path / "a" / "b"), tmp_path / "c" / "d"):
            utils.create_directory(spelling)
            assert pathlib.Path(spelling).is_dir()
        assert not (tmp_path / "a" / "b" / "README.md").exists(), "no `readme`, no README"

    def test_a_readme_is_written_into_a_directory_it_creates(self, tmp_path):
        utils.create_directory(tmp_path / "new", readme="Put your things here.")
        assert (tmp_path / "new" / "README.md").read_text(encoding="utf-8") == "Put your things here."

    def test_an_existing_directory_is_left_as_it_is(self, tmp_path):
        # Its owner may have edited the README, or deleted it on purpose; neither is undone.
        (tmp_path / "edited").mkdir()
        (tmp_path / "edited" / "README.md").write_text("My notes.", encoding="utf-8")
        (tmp_path / "deleted").mkdir()
        utils.create_directory(tmp_path / "edited", readme="Put your things here.")
        utils.create_directory(tmp_path / "deleted", readme="Put your things here.")
        assert (tmp_path / "edited" / "README.md").read_text(encoding="utf-8") == "My notes."
        assert not (tmp_path / "deleted" / "README.md").exists()


class TestUserDirectory:
    """Finding the user's Pictures directory when it is not called "Pictures".

    On Linux the XDG user directories are renamed *on disk* — a Finnish desktop has `~/Kuvat`, not
    `~/Pictures` — so joining the home directory with an English name finds nothing. Windows and macOS
    localize what the file manager displays and leave the directory itself in English, so the join is the
    right answer there and asking XDG would be wrong.
    """

    @pytest.fixture
    def home(self, tmp_path, monkeypatch):
        """A home directory of our own, with no inherited XDG settings leaking in from the real one.

        Both variables are needed, and for different consumers. `expanduser` reads `HOME` through
        `posixpath` and `USERPROFILE` through `ntpath` — never `HOME` on Windows — so setting only the
        former leaves every fallback assertion pointing at the real profile of whoever runs the suite.
        `expandvars`, which expands the `$HOME` inside an XDG value, uses plain environment substitution
        on all platforms and so was satisfied by `HOME` alone; that is why the Windows runner failed on
        exactly the tests that do *not* read an XDG file.
        """
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
        for key in utils._XDG_USER_DIRS.values():
            monkeypatch.delenv(key, raising=False)
        return tmp_path

    def write_user_dirs(self, home, text):
        config = home / ".config"
        config.mkdir(parents=True, exist_ok=True)
        (config / "user-dirs.dirs").write_text(text, encoding="utf-8")

    def test_home_is_the_home_directory(self, home, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        assert utils.user_directory("Home") == home

    def test_a_localized_directory_is_found_through_xdg(self, home, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        self.write_user_dirs(home, 'XDG_PICTURES_DIR="$HOME/Kuvat"\n')
        assert utils.user_directory("Pictures") == home / "Kuvat"

    def test_an_absolute_xdg_path_is_taken_as_given(self, home, monkeypatch):
        """The value need not live under the home directory — a photo library on another disk is normal."""
        monkeypatch.setattr(sys, "platform", "linux")
        self.write_user_dirs(home, 'XDG_PICTURES_DIR="/mnt/photos"\n')
        assert utils.user_directory("Pictures") == pathlib.Path("/mnt/photos")

    def test_comments_and_other_keys_are_skipped(self, home, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        self.write_user_dirs(home, '# generated by xdg-user-dirs-update\n'
                                   'XDG_MUSIC_DIR="$HOME/Musiikki"\n'
                                   'XDG_PICTURES_DIR="$HOME/Kuvat"\n')
        assert utils.user_directory("Pictures") == home / "Kuvat"
        assert utils.user_directory("Music") == home / "Musiikki"

    def test_an_exported_value_beats_the_file(self, home, monkeypatch):
        """The file is meant to be *sourced*, so an exported value is what sourcing it would have produced."""
        monkeypatch.setattr(sys, "platform", "linux")
        self.write_user_dirs(home, 'XDG_PICTURES_DIR="$HOME/Kuvat"\n')
        monkeypatch.setenv("XDG_PICTURES_DIR", str(home / "Bilder"))
        assert utils.user_directory("Pictures") == home / "Bilder"

    def test_a_missing_file_falls_back_to_the_english_name(self, home, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        assert utils.user_directory("Pictures") == home / "Pictures"

    def test_a_key_the_file_does_not_answer_falls_back(self, home, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        self.write_user_dirs(home, 'XDG_MUSIC_DIR="$HOME/Musiikki"\n')
        assert utils.user_directory("Pictures") == home / "Pictures"

    def test_an_empty_value_falls_back(self, home, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        self.write_user_dirs(home, 'XDG_PICTURES_DIR=""\n')
        assert utils.user_directory("Pictures") == home / "Pictures"

    @pytest.mark.parametrize("platform_name", ["win32", "darwin"])
    def test_windows_and_macos_ignore_xdg(self, home, monkeypatch, platform_name):
        """Those two keep the directory itself in English, so an XDG file — if any — is not theirs to read."""
        monkeypatch.setattr(sys, "platform", platform_name)
        self.write_user_dirs(home, 'XDG_PICTURES_DIR="$HOME/Kuvat"\n')
        assert utils.user_directory("Pictures") == home / "Pictures"

    def test_an_unknown_name_falls_back(self, home, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        assert utils.user_directory("Screenshots") == home / "Screenshots"

    def test_the_download_key_is_singular(self, home, monkeypatch):
        """`XDG_DOWNLOAD_DIR` where every sibling is plural — the spec's own inconsistency, easy to mistype."""
        monkeypatch.setattr(sys, "platform", "linux")
        self.write_user_dirs(home, 'XDG_DOWNLOAD_DIR="$HOME/Lataukset"\n')
        assert utils.user_directory("Downloads") == home / "Lataukset"


class TestNotify:
    """`notify` calls an observer and refuses to be taken down by it."""

    def test_the_answer_comes_back(self):
        assert utils.notify("on_thing", lambda x, y: x + y, 1, 2) == 3

    def test_arguments_pass_by_name_too(self):
        """Raven's convention is to pass by name, so a forwarder that only forwarded positionals would
        be unusable with most of the callbacks anyone here writes."""
        assert utils.notify("on_thing", lambda *, a, b: f"{a}{b}", a="x", b="y") == "xy"

    def test_nobody_listening_is_not_an_error(self):
        assert utils.notify("on_thing", None, _default="fallback") == "fallback"

    def test_the_wrappers_own_options_do_not_shadow_the_callbacks(self):
        """The underscores exist for this: a callback may perfectly well take a `default` of its own."""
        assert utils.notify("on_thing", lambda *, default: f"got {default}",
                            default="theirs", _default="ours") == "got theirs"

    def test_a_raising_observer_yields_the_default(self, caplog):
        def boom():
            raise RuntimeError("the observer is on fire")

        with caplog.at_level(logging.ERROR):
            assert utils.notify("on_thing", boom, _default="fallback") == "fallback"
        assert "on_thing" in caplog.text, "the log line must name which callback failed"

    def test_a_reraised_type_is_not_swallowed(self):
        """The negative control: without a `reraise` list this is the same call as the test above.

        It is what keeps `notify` from being a blanket `except Exception` wrapped around user code — a
        cancellation reaching the caller through an observer's frame has to stay a cancellation.
        """
        def boom():
            raise KeyError("control, not failure")

        assert utils.notify("on_thing", boom, _default="fallback") == "fallback"  # ...swallowed without it
        with pytest.raises(KeyError):
            utils.notify("on_thing", boom, _default="fallback", _reraise=(KeyError,))


class TestGcSuspended:
    @pytest.fixture(autouse=True)
    def _restore_gc(self):
        was_enabled = gc.isenabled()
        yield
        (gc.enable if was_enabled else gc.disable)()

    def test_the_collector_is_paused_inside_and_running_again_after(self):
        gc.enable()
        with utils.gc_suspended():
            assert not gc.isenabled()
        assert gc.isenabled()

    def test_the_collector_comes_back_when_the_block_raises(self):
        gc.enable()
        with pytest.raises(ValueError):
            with utils.gc_suspended():
                raise ValueError("inside")
        assert gc.isenabled()

    def test_an_inner_block_leaves_the_collector_paused_for_the_outer_one(self):
        gc.enable()
        with utils.gc_suspended():
            with utils.gc_suspended():
                pass
            assert not gc.isenabled(), "the inner block re-enabled the collector inside the outer one"
        assert gc.isenabled()

    def test_a_collector_that_was_already_off_stays_off(self):
        gc.disable()
        with utils.gc_suspended():
            pass
        assert not gc.isenabled()

    def test_overlapping_blocks_on_two_threads_keep_it_paused_until_both_are_out(self):
        gc.enable()
        first_inside, second_inside, first_out = threading.Event(), threading.Event(), threading.Event()
        def first():
            with utils.gc_suspended():
                first_inside.set()
                second_inside.wait(5.0)
            first_out.set()
        thread = threading.Thread(target=first)
        thread.start()
        assert first_inside.wait(5.0)
        with utils.gc_suspended():
            second_inside.set()
            assert first_out.wait(5.0)
            assert not gc.isenabled(), "the block that exited first turned the collector back on under the other"
        thread.join(5.0)
        assert gc.isenabled()


class TestTomlString:
    @pytest.mark.parametrize("value", ["plain", 'a "quote" and \\ a backslash', "tab\there\nand a newline",
                                       "a control \x01 character", "ünïcödé", ""])
    def test_what_is_written_reads_back_as_written(self, value):
        import tomllib
        assert tomllib.loads(f"key = {utils.toml_string(value)}")["key"] == value
