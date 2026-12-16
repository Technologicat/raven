"""Unit tests for raven.visualizer.importer.

The first tests in this package. `importer` is reachable from pytest because everything expensive in it
is loaded lazily -- the LLM connection is set up at import time only when the config asks for cluster
keywords or summaries, and the NLP and embedding models are loaded on first use -- so `_parse_input_files`
can be exercised against a `.bib` written into `tmp_path`, with the one remote service it touches
(dehyphenation) replaced.
"""

import concurrent.futures
import itertools
import logging
import threading

import pytest

# `raven.visualizer.importer` reaches sklearn, torch and spaCy, none of which CI installs -- and a
# module-level import failure is a *collection* error rather than a skip, so it would turn the matrix
# red rather than quietly sitting out. Guarding on the module itself rather than on a list of packages
# keeps this correct as the import chain changes. `scripts/check_ci_imports.py` is what reports it.
importer = pytest.importorskip("raven.visualizer.importer")

pytestmark = pytest.mark.ml

from unpythonic import box, unbox  # noqa: E402 -- must follow the guard above

from raven.visualizer import config as visualizer_config  # noqa: E402 -- ditto


TWO_RECORDS = """
@article{alpha2024,
  author = {Alpha, Anna},
  year = {2024},
  title = {A first paper about something},
  abstract = {An abstract that mentions auto-\nmatic hyphenation.}
}

@article{beta2024,
  author = {Beta, Bob},
  year = {2024},
  title = {A second paper about something else},
  abstract = {A second abstract, with no hyphenation in it at all.}
}
"""


class FakeRecord:
    """Stands in for `agent.turn`'s `TurnRecord`, of which only these fields are read here.

    `backend_failed`: Raven wrote the reply to report a failed call, which a real record says with `generation`
                      `None`; otherwise the model wrote it.
    """

    def __init__(self, reply, *, backend_failed=False):
        self.reply = reply
        self.reasoning = []
        self.generation = None if backend_failed else {"model": "fake-model"}


class ExplodingDehyphenator:
    """Stands in for `mayberemote.Dehyphenator`, failing the way a real one has been seen to."""

    def __init__(self, *args, **kwargs):
        pass

    def dehyphenate(self, text):
        raise RuntimeError("dehyphenation exploded")


@pytest.fixture
def two_record_bib(tmp_path):
    path = tmp_path / "two_records.bib"
    path.write_text(TWO_RECORDS, encoding="utf-8")
    return path


def parsed_entries(input_data):
    """Flatten `_parse_input_files` output into one list, as `import_bibtex` does."""
    return list(itertools.chain.from_iterable(input_data.parsed_data_by_filename.values()))


def test_parse_input_files_reads_both_records(two_record_bib, monkeypatch):
    # Negative control for the test below: with dehyphenation off, nothing can throw, so a fixture that
    # only ever ran this way could not tell a surviving import from a lucky one.
    monkeypatch.setattr(visualizer_config, "dehyphenate", False)
    entries = parsed_entries(importer._parse_input_files(str(two_record_bib)))
    assert len(entries) == 2
    assert entries[0].title == "A first paper about something"
    assert entries[1].title == "A second paper about something else"


MISSING_FIELDS = """
@article{notitle2023,
  author = {Gamma, Gemma},
  year = {2023},
  abstract = {A record whose database exported everything except the title.}
}

@article{noauthor2023,
  year = {2023},
  title = {A paper whose database omitted its authors},
  abstract = {ECCOMAS 2024 exported records in this shape.}
}

@article{noyear2023,
  author = {Epsilon, Eve},
  title = {A paper whose database omitted its year}
}

@article{nothing2023,
  author = {Delta, Dee},
  year = {2023}
}
"""


@pytest.fixture
def missing_fields_bib(tmp_path):
    path = tmp_path / "missing_fields.bib"
    path.write_text(MISSING_FIELDS, encoding="utf-8")
    return path


def test_an_incomplete_record_is_imported_with_each_missing_field_named(missing_fields_bib, monkeypatch, caplog):
    # A database export can omit any of the bibliographic fields while carrying the rest, and dropping
    # the record loses everything it did carry. So each of the three is named as absent rather than
    # costing the record its place, and all three are handled alike.
    monkeypatch.setattr(visualizer_config, "dehyphenate", False)
    with caplog.at_level(logging.WARNING, logger="raven.visualizer.importer"):
        entries = parsed_entries(importer._parse_input_files(str(missing_fields_bib)))

    by_placeholder = {entry.title: entry for entry in entries}
    assert len(entries) == 3, "only the record with nothing to read should be skipped"

    no_title = by_placeholder[importer.MISSING_TITLE]
    assert "everything except the title" in no_title.abstract, "it kept what made it worth keeping"

    no_author = next(e for e in entries if e.author == importer.MISSING_AUTHOR)
    assert no_author.title == "A paper whose database omitted its authors"
    no_year = next(e for e in entries if e.year == importer.MISSING_YEAR)
    assert no_year.title == "A paper whose database omitted its year"

    # Each substitution says so. A reader meeting a placeholder later has no way to tell it from
    # something a database actually said.
    messages = [record.message for record in caplog.records]
    for key in ("notitle2023", "noauthor2023", "noyear2023"):
        assert any(key in message and "has no" in message for message in messages)


def test_invisible_characters_in_a_record_do_not_reach_the_analysis(tmp_path, monkeypatch):
    # A `.bib` is somebody else's text — a publisher's export, a database's — and its fields go on to be
    # embedded, keyworded and, where the config asks, put in a prompt. That is the same threat the web
    # paths normalize against, so the bibliography gets it too.
    zwsp = chr(0x200B)   # ZERO WIDTH SPACE -- built rather than pasted: a literal one is invisible in
    smuggled = chr(0xE0041)  # this file too, and a reformat would take it out without changing how the
    #                          test reads. U+E0041 is the ASCII-smuggler block's "A".
    source = (f"@article{{sneaky2024,\n"
              f"  author = {{Alpha, Ann}},\n"
              f"  year = {{2024}},\n"
              f"  title = {{A perfectly{zwsp} ordinary title{smuggled}}},\n"
              f"  abstract = {{An abstract with{zwsp} nothing visibly wrong with it.}}\n"
              f"}}\n")
    path = tmp_path / "sneaky.bib"
    path.write_text(source, encoding="utf-8")

    # The control: if the fixture lost its invisible characters on the way to disk, everything below
    # passes against text that never carried anything to strip.
    assert zwsp in path.read_text(encoding="utf-8"), "the fixture reached disk without its zero-width space"

    monkeypatch.setattr(visualizer_config, "dehyphenate", False)
    entries = parsed_entries(importer._parse_input_files(str(path)))

    assert len(entries) == 1
    assert entries[0].title == "A perfectly ordinary title"
    assert entries[0].abstract == "An abstract with nothing visibly wrong with it."


def test_a_record_with_neither_a_title_nor_an_abstract_is_skipped(missing_fields_bib, monkeypatch, caplog):
    # The one thing a record cannot do without is something to read. The title placeholder is the same
    # string on every such record, so importing them would cluster them on Raven's own boilerplate.
    monkeypatch.setattr(visualizer_config, "dehyphenate", False)
    with caplog.at_level(logging.WARNING, logger="raven.visualizer.importer"):
        entries = parsed_entries(importer._parse_input_files(str(missing_fields_bib)))

    assert "nothing2023" not in {entry.title for entry in entries}
    # The negative control: the other two incomplete records are also missing a mandatory-looking field
    # and *are* imported, so this fixture is showing that having nothing to read is what decides, rather
    # than incompleteness in general.
    assert len(entries) == 3
    assert any("nothing2023" in record.message and "no title and no abstract" in record.message
               for record in caplog.records)


def test_parse_input_files_keeps_the_doi_bare_and_the_url(tmp_path, monkeypatch):
    path = tmp_path / "links.bib"
    path.write_text(
        "@article{a,\n  title = {With a DOI},\n  author = {Bloggs, Joan},\n  year = {2021},\n"
        "  doi = {https://doi.org/10.1000/XYZ123},\n}\n"
        "@article{b,\n  title = {With a URL},\n  author = {Bloggs, Joan},\n  year = {2021},\n"
        "  url = {https://example.org/paper},\n}\n",
        encoding="utf-8")
    monkeypatch.setattr(importer.visualizer_config, "dehyphenate", False)
    entries = parsed_entries(importer._parse_input_files(str(path)))
    assert (entries[0].doi, entries[0].url) == ("10.1000/XYZ123", None), "the resolver prefix goes, the case stays"
    assert (entries[1].doi, entries[1].url) == (None, "https://example.org/paper")


def test_parse_input_files_undoes_latex_in_a_doi_and_a_url(tmp_path, monkeypatch):
    # A `.bib` may wrap a URL in `\url{...}` and escape its special characters, which a browser does not undo.
    path = tmp_path / "escaped.bib"
    path.write_text(
        "@article{a,\n  title = {Escaped},\n  author = {Bloggs, Joan},\n  year = {2021},\n"
        "  doi = {10.1000/abc\\_def},\n"
        "  url = {https://example.org/a\\_b/c\\%20d?x=1\\&y=2\\#top},\n}\n"
        "@article{b,\n  title = {Wrapped},\n  author = {Bloggs, Joan},\n  year = {2021},\n"
        "  url = {\\url{http://example.org/en\\_GX/\\~{}x/{y}}},\n}\n"
        "@article{c,\n  title = {Linked},\n  author = {Bloggs, Joan},\n  year = {2021},\n"
        "  url = {\\href{https://example.org/h}{the page}},\n}\n",
        encoding="utf-8")
    monkeypatch.setattr(importer.visualizer_config, "dehyphenate", False)
    entries = parsed_entries(importer._parse_input_files(str(path)))
    assert entries[0].doi == "10.1000/abc_def"
    assert entries[0].url == "https://example.org/a_b/c%20d?x=1&y=2#top"
    assert entries[1].url == "http://example.org/en_GX/~x/{y}", "a brace group inside the wrapper is part of it"
    assert entries[2].url == "https://example.org/h"


def test_parse_input_files_survives_a_failing_dehyphenator(two_record_bib, monkeypatch, caplog):
    # One malformed abstract used to abort the whole import, discarding every record already processed --
    # an hour's work on a large bibliography, with no way to skip the offending record. Dehyphenation is
    # cosmetic, so a failure now costs that one abstract its tidying and nothing else.
    monkeypatch.setattr(visualizer_config, "dehyphenate", True)
    monkeypatch.setattr(importer.mayberemote, "Dehyphenator", ExplodingDehyphenator)

    with caplog.at_level("WARNING"):
        entries = parsed_entries(importer._parse_input_files(str(two_record_bib)))

    # Both records survive: the run continues past the failure rather than stopping at it.
    assert len(entries) == 2, "a failing dehyphenator must not cost us any records"
    # The record that failed keeps its abstract, untidied rather than dropped.
    assert entries[0].abstract is not None
    assert "hyphenation" in entries[0].abstract
    # The failure is reported rather than swallowed, and names the record so it can be found.
    assert any("alpha2024" in record.message for record in caplog.records), \
        f"the warning should name the offending entry; got {[r.message for r in caplog.records]}"


def test_parse_input_files_skips_a_record_that_fails_anywhere_else(two_record_bib, monkeypatch, caplog):
    # The guard above is specific to dehyphenation, which is cosmetic. This one is the general case:
    # anything else that throws costs its own record and lets the run continue. Bibliographies arrive
    # from exporters we do not control, so the point is not this particular failure but that no single
    # record can end the import.
    monkeypatch.setattr(visualizer_config, "dehyphenate", False)

    real_format_authors = importer.common_utils.format_bibtex_authors

    def explode_on_alpha(author_field):
        # `fields["author"].value` is bibtexparser's parsed name list, not a string, so match on its
        # repr rather than on the value -- checking `"Alpha" in author_field` silently matches nothing
        # and the test then passes against the unfixed code, having exercised no failure at all.
        if "Alpha" in str(author_field):
            raise ValueError("author field exploded")
        return real_format_authors(author_field)

    monkeypatch.setattr(importer.common_utils, "format_bibtex_authors", explode_on_alpha)

    with caplog.at_level("WARNING"):
        entries = parsed_entries(importer._parse_input_files(str(two_record_bib)))

    # The good record survives, so the failure did not end the run. Note this is the assertion that
    # distinguishes "skipped it" from "crashed": both leave the bad record out.
    assert len(entries) == 1, "the record after the failing one must still be parsed"
    assert entries[0].title == "A second paper about something else"
    assert any("beta2024" not in record.message and "alpha2024" in record.message
               for record in caplog.records), \
        f"the warning should name the skipped entry; got {[r.message for r in caplog.records]}"


# ---------------------------------------------------------------------------
# Cluster keyword canonicalization


class TestClusterKeywordCanonicalization:
    def test_canonicalization_mapping_keeps_only_verifiable_replacements(self):
        # The mapping is parsed rather than trusted, which is the whole reason the prompt asks for a mapping
        # instead of for a rewritten keyword list. Anything whose replacement was not itself extracted is
        # dropped, so a model that invents or rephrases a term cannot get it into the dataset.
        known = {"LLM", "Large Language Models", "Chain-of-Thought", "Reasoning"}
        reply = ("LLM -> Large Language Models\n"
                 "Chain-of-Thought -> Chain of Thought Prompting\n"   # replacement was never extracted
                 "Reasoning -> Reasoning\n"                           # self-mapping, no-op
                 "Nonexistent -> Reasoning\n"                         # original was never extracted
                 "this line has no arrow at all\n")
        mapping = importer._parse_canonicalization_mapping(reply, known)
        assert mapping == {"LLM": "Large Language Models"}

    def test_canonicalization_mapping_drops_chains(self):
        # `a -> b` together with `b -> c` needs resolving in an order the model was never asked to give, so
        # the far end is dropped rather than guessed at.
        known = {"a", "b", "c"}
        mapping = importer._parse_canonicalization_mapping("a -> b\nb -> c\n", known)
        assert mapping == {"b": "c"}

    def test_a_saved_canonicalization_is_reused_without_asking(self, monkeypatch):
        clusters = [["LLM"], ["Large Language Models"]]
        asked = []

        def fake_turn(settings, prompt, **kwargs):
            asked.append(prompt)
            return FakeRecord("LLM -> Large Language Models")
        monkeypatch.setattr(importer, "agent", type("_FakeAgent", (), {"turn": staticmethod(fake_turn)}), raising=False)
        monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
        monkeypatch.setattr(importer, "llmclient",
                            type("_FakeLLMClient", (),
                                 {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)

        class Cache:  # an `_AnswerCache` that holds what it is given
            def __init__(self):
                self.saved = {}

            def get(self, prompt):
                return self.saved.get(prompt)

            def put(self, prompt, record):
                self.saved[prompt] = {"reply": record.reply, "reasoning": list(record.reasoning)}
        cache = Cache()
        first = importer._canonicalize_cluster_keywords(clusters, cache)
        assert len(asked) == 1, "control: an empty cache asks"
        second = importer._canonicalize_cluster_keywords(clusters, cache)
        assert len(asked) == 1, "the saved answer is reused"
        assert second == first == [["Large Language Models"], ["Large Language Models"]]

    def test_canonicalize_cluster_keywords_merges_variants_without_reordering(self, monkeypatch):
        clusters = [["LLM", "Reasoning"],
                    ["Large Language Models", "Benchmarking"],
                    ["Reasoning", "LLM"]]  # a cluster where the replacement collides with a keyword it has

        def fake_turn(settings, prompt, **kwargs):
            return FakeRecord("LLM -> Large Language Models")

        # `agent` and `llm_settings` are bound at import time only when the config asks for LLM work, so a
        # test that drives this path has to supply them.
        monkeypatch.setattr(importer, "agent", type("_FakeAgent", (), {"turn": staticmethod(fake_turn)}), raising=False)
        monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
        monkeypatch.setattr(importer, "llmclient",
                            type("_FakeLLMClient", (),
                                 {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)

        out = importer._canonicalize_cluster_keywords(clusters)

        assert out[0] == ["Large Language Models", "Reasoning"]
        assert out[1] == ["Large Language Models", "Benchmarking"], "an untouched keyword keeps its place"
        # The replacement collides with a keyword the cluster already had; the duplicate goes and the
        # original order survives, since that order is the model's ranking and reads as most-important-first.
        assert out[2] == ["Reasoning", "Large Language Models"]

    def test_canonicalize_cluster_keywords_passes_through_when_nothing_to_do(self, monkeypatch):
        # Negative control for the test above: with one keyword there is nothing to canonicalize, so the LLM
        # is never consulted. Were it consulted, the fake below would raise and this would fail rather than
        # quietly agreeing with the treatment case.
        def explode(*args, **kwargs):
            raise AssertionError("the model should not be asked when there is nothing to canonicalize")

        monkeypatch.setattr(importer, "agent", type("_FakeAgent", (), {"turn": staticmethod(explode)}), raising=False)
        clusters = [["Large Language Models"]]
        assert importer._canonicalize_cluster_keywords(clusters) is clusters


# ---------------------------------------------------------------------------
# Oversized clusters


class TestOversizedClusters:
    def test_oversized_cluster_is_sampled_from_its_center_outwards(self, monkeypatch):
        # A cluster with hundreds of entries builds a prompt no backend will take, so it is capped. The
        # sample is spread along the centrality ordering rather than taken from the top of it, because the
        # top of it describes the cluster's densest part and a big cluster is the one most likely to span
        # several subtopics.
        #
        # The fixture is built so the two behaviours disagree: nine entries share one direction and the
        # tenth is orthogonal to them, so it sorts last by centrality. Taking the five *most central* would
        # leave it out; spreading five picks across the ordering includes it. Asserting that it is present
        # is therefore an assertion about the spreading, not merely about the capping.
        import numpy as np
        from unpythonic.env import env

        vis_data = [env(title=f"central {i}", abstract="", cluster_id=0, cluster_probability=1.0)
                    for i in range(9)]
        vis_data.append(env(title="the outlier", abstract="", cluster_id=0, cluster_probability=1.0))
        all_vectors = np.array([[1.0, 0.0]] * 9 + [[0.0, 1.0]])

        prompts = []

        def fake_turn(settings, prompt, **kwargs):
            prompts.append(prompt)
            return FakeRecord("Keyword A, Keyword B")

        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
        monkeypatch.setattr(importer, "agent", type("_FakeAgent", (), {"turn": staticmethod(fake_turn)}), raising=False)
        monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
        monkeypatch.setattr(importer, "llmclient",
                            type("_FakeLLMClient", (),
                                 {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)
        monkeypatch.setattr(importer, "_canonicalize_cluster_keywords", lambda keywords, *_args: keywords)

        importer._collect_cluster_keywords(vis_data, 1, all_vectors, max_prompt_entries=5)

        assert len(prompts) == 1
        body = prompts[0].split("-----", 1)[1]
        assert body.count("\n\n\n") + 1 == 5, "the prompt should carry exactly the capped number of entries"
        assert "the outlier" in body, \
            "the least central entry should still be sampled; taking the most central ones would drop it"

    def test_small_cluster_is_sent_whole(self, monkeypatch):
        # Negative control for the test above: below the cap nothing is sampled, so every entry is present.
        # Without this, a bug that sent one entry per cluster would still satisfy the assertions above.
        import numpy as np
        from unpythonic.env import env

        vis_data = [env(title=f"paper {i}", abstract="", cluster_id=0, cluster_probability=1.0)
                    for i in range(4)]
        all_vectors = np.array([[1.0, 0.0]] * 4)

        prompts = []

        def fake_turn(settings, prompt, **kwargs):
            prompts.append(prompt)
            return FakeRecord("Keyword A")

        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
        monkeypatch.setattr(importer, "agent", type("_FakeAgent", (), {"turn": staticmethod(fake_turn)}), raising=False)
        monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
        monkeypatch.setattr(importer, "llmclient",
                            type("_FakeLLMClient", (),
                                 {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)
        monkeypatch.setattr(importer, "_canonicalize_cluster_keywords", lambda keywords, *_args: keywords)

        importer._collect_cluster_keywords(vis_data, 1, all_vectors, max_prompt_entries=60)

        body = prompts[0].split("-----", 1)[1]
        for i in range(4):
            assert f"paper {i}" in body


# ---------------------------------------------------------------------------
# Records `bibtexparser` refused


STRAY_BRACE = """@article{stray2024,
  author = {Alpha, Anna},
  year = {2024},
  title = {A paper with a stray brace},
  abstract = {We consider the set {a, b and nothing closes it.}
}
"""

REPEATED_FIELD = """@article{twice2024,
  author = {Delta, Dana},
  year = {2024},
  title = {A paper with two notes},
  annote = {First note.},
  annote = {Second note.}
}
"""

# Not a brace fault at all: the field has no `=`, so there is nothing for the brace repair to propose.
BEYOND_REPAIR = """@article{hopeless2024,
  author {Beta, Bob},
  year = {2024},
  title = {A paper that cannot be saved}
}
"""

GOOD_RECORD = """@article{fine2024,
  author = {Gamma, Gil},
  year = {2024},
  title = {A paper that parses},
  abstract = {Nothing wrong here.}
}
"""


def parse_bib(text):
    from raven.papers import bibtex
    return bibtex.parse_string(text)


class TestRecordsBibtexparserRefused:
    def test_a_record_with_a_stray_brace_is_recovered_into_the_library(self):
        # A stray `{` in an abstract -- mathematics arriving through a PDF extractor is the usual source --
        # aborts the parse of the whole record, title and all. Escaping it recovers the record whole, and the
        # entry is added as though it had parsed.
        library = parse_bib(STRAY_BRACE + "\n" + GOOD_RECORD)
        assert [entry.key for entry in library.entries] == ["fine2024"], \
            "the stray-brace record parsed on its own, so this fixture cannot tell a recovery from a no-op"

        importer._report_unparseable_records("test.bib", library)
        assert sorted(entry.key for entry in library.entries) == ["fine2024", "stray2024"]

    def test_a_recovered_record_keeps_the_fields_that_were_lost_with_it(self):
        # The point of recovering is the whole record, not just its key: everything downstream needs the
        # title, and the reason the record failed was a field the user cannot see is missing.
        library = parse_bib(STRAY_BRACE)
        importer._report_unparseable_records("test.bib", library)
        recovered = next(entry for entry in library.entries if entry.key == "stray2024")
        assert recovered["title"] == "A paper with a stray brace"
        assert set(recovered.fields_dict) >= {"author", "year", "title", "abstract"}
        assert "a, b" in recovered["abstract"], "the field the record died on should be there, brace and all"

    def test_a_recovery_is_reported_naming_the_record_and_the_file(self, caplog):
        # Raven repairs its own reading of the file and never the file, so the user has to be told that a
        # record in their bibliography needs fixing and where -- `raven-fixbib` is what writes it back.
        library = parse_bib(STRAY_BRACE)
        with caplog.at_level("WARNING"):
            importer._report_unparseable_records("mybib.bib", library)
        messages = [record.message for record in caplog.records]
        assert any("stray2024" in message and "mybib.bib" in message for message in messages), messages
        assert any("raven-fixbib" in message for message in messages), messages

    def test_a_record_naming_a_field_twice_is_recovered_with_both_values(self, caplog):
        # `bibtexparser` refuses a record with a repeated field outright. Merging the repeats keeps every
        # character, so the record arrives whole -- and the report says which repair was made.
        library = parse_bib(REPEATED_FIELD + "\n" + GOOD_RECORD)
        assert [entry.key for entry in library.entries] == ["fine2024"], \
            "the repeated-field record parsed on its own, so this fixture cannot tell a recovery from a no-op"

        with caplog.at_level("WARNING"):
            importer._report_unparseable_records("mybib.bib", library)
        recovered = next(entry for entry in library.entries if entry.key == "twice2024")
        assert "First note." in recovered["annote"] and "Second note." in recovered["annote"]
        messages = [record.message for record in caplog.records]
        assert any("twice2024" in message and "more than once" in message for message in messages), messages

    def test_a_record_repeating_an_earlier_key_is_read_under_a_new_one(self, caplog):
        # Nothing in such a record is broken, so it must not be offered to the brace repair, which used to
        # report it as unparseable and blame braces.
        second = GOOD_RECORD.replace("A paper that parses", "A different paper under the same key")
        library = parse_bib(GOOD_RECORD + "\n" + second)
        assert [entry.key for entry in library.entries] == ["fine2024"], \
            "the second record parsed on its own, so this fixture cannot tell a recovery from a no-op"

        with caplog.at_level("WARNING"):
            importer._report_unparseable_records("mybib.bib", library)
        assert [(entry.key, entry["title"]) for entry in library.entries] == [
            ("fine2024", "A paper that parses"), ("fine2024-2", "A different paper under the same key")]
        messages = [record.message for record in caplog.records]
        assert any("repeats the key 'fine2024'" in message and "fine2024-2" in message for message in messages), messages
        assert not any("braces" in message for message in messages), messages

    def test_a_record_with_an_apa_author_list_is_recovered(self, caplog):
        apa = GOOD_RECORD.replace("Gamma, Gil", "Gamma, G., Delta, D., & Epsilon, E.").replace("fine2024", "apa2024")
        library = parse_bib(apa)
        assert library.entries == [], "the APA record parsed on its own, so this fixture cannot tell a recovery from a no-op"
        with caplog.at_level("WARNING"):
            importer._report_unparseable_records("mybib.bib", library)
        assert [" ".join(name.last) for name in library.entries[0]["author"]] == ["Gamma", "Delta", "Epsilon"]
        assert any("author list" in record.message for record in caplog.records)

    def test_a_record_that_cannot_be_recovered_is_reported_rather_than_vanishing(self, caplog):
        # The asymmetry this removes: a record that parses but lacks `author`, `year` or `title` is skipped
        # further down with a warning naming it, while a record that never became an entry at all would
        # otherwise disappear silently -- and that is the case the user has no other way to notice.
        library = parse_bib(BEYOND_REPAIR + "\n" + GOOD_RECORD)
        with caplog.at_level("WARNING"):
            importer._report_unparseable_records("mybib.bib", library)

        assert [entry.key for entry in library.entries] == ["fine2024"], "nothing should have been recovered here"
        messages = [record.message for record in caplog.records]
        assert any("hopeless2024" in message for message in messages), \
            f"the unparseable record should be named; got {messages}"

    def test_the_report_counts_the_lost_records(self, caplog):
        library = parse_bib(BEYOND_REPAIR + "\n" + BEYOND_REPAIR.replace("hopeless2024", "hopeless2025"))
        with caplog.at_level("WARNING"):
            importer._report_unparseable_records("mybib.bib", library)
        assert any("2 records" in record.message for record in caplog.records), \
            [record.message for record in caplog.records]

    def test_a_clean_file_is_reported_on_at_all(self, caplog):
        # Negative control for the four above: with nothing to report the pass returns immediately, so a
        # warning here would mean the check fires on healthy files too.
        library = parse_bib(GOOD_RECORD)
        with caplog.at_level("WARNING"):
            importer._report_unparseable_records("mybib.bib", library)
        assert not [record for record in caplog.records if record.levelname == "WARNING"]


# ---------------------------------------------------------------------------
# Progress reporting


@pytest.fixture
def progress(monkeypatch):
    """A fresh progress counter that believes a task is running, since that is what it reports for."""
    monkeypatch.setattr(importer, "has_task", lambda: True)
    counter = importer._Progress()
    return counter


class TestProgressReporting:
    def test_progress_is_none_when_no_task_is_running(self, monkeypatch):
        # The branch `importer_gui.update_status` handles by showing 0%: the counter has no meaning between
        # runs, and reporting a stale fraction would be worse than reporting nothing.
        monkeypatch.setattr(importer, "has_task", lambda: False)
        assert importer._Progress().value is None

    def test_progress_starts_at_zero_and_each_macrostep_is_an_equal_share(self, progress):
        assert progress.value == pytest.approx(0.0)
        progress.tock()
        assert progress.value == pytest.approx(1 / 8), "eight macrosteps, so each is an eighth"
        progress.tock()
        assert progress.value == pytest.approx(2 / 8)

    def test_microsteps_interpolate_within_the_current_macrostep(self, progress):
        progress.tock()
        progress.set_micro_count(4)
        progress.tick()
        progress.tick()
        # Half way through the second macrostep: one whole macrostep, plus half of the next one's share.
        assert progress.value == pytest.approx((1 + 0.5) / 8)

    def test_a_macrostep_does_not_inherit_the_previous_one_s_microstep_count(self, progress):
        # Without the reset, a macrostep that never calls `set_micro_count` would divide its single tick by
        # whatever the previous step happened to use, and the bar would crawl instead of stepping.
        progress.set_micro_count(100)
        progress.tock()
        progress.tick()
        assert progress.value == pytest.approx((1 + 1) / 8)

    def test_resetting_takes_the_counter_back_to_the_start(self, progress):
        progress.set_micro_count(4)
        progress.tick()
        progress.tock()
        assert progress.value > 0.0, "nothing advanced, so this fixture cannot tell a reset from a fresh counter"
        progress.reset()
        assert progress.value == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Formatting an entry for keyword extraction


class TestFormattingAnEntryForKeywordExtraction:
    def test_a_title_case_title_is_sentence_cased(self):
        from unpythonic.env import env
        entry = env(title="Free Vibration Of Rectangular Plates", abstract="An abstract.", author="", year="")
        assert importer._format_entry_for_keyword_extraction(entry) == "free vibration of rectangular plates.\n\nAn abstract."

    def test_compatibility_characters_are_normalized(self):
        from unpythonic.env import env
        entry = env(title="Photocatalysis on TiO\u2082", abstract="", author="", year="")  # SUBSCRIPT TWO
        assert importer._format_entry_for_keyword_extraction(entry) == "Photocatalysis on TiO2"

    def test_an_entry_with_an_abstract_is_its_title_then_the_abstract(self):
        from unpythonic.env import env
        entry = env(title="A title", abstract="An abstract.", author="Alpha, Anna", year="2024")
        assert importer._format_entry_for_keyword_extraction(entry) == "A title.\n\nAn abstract."

    def test_an_entry_without_an_abstract_is_its_bare_title(self):
        # No full stop is added here, unlike the case above, where the stop separates title from abstract.
        from unpythonic.env import env
        entry = env(title="A title", abstract="", author="Alpha, Anna", year="2024")
        assert importer._format_entry_for_keyword_extraction(entry) == "A title"

    def test_an_entry_whose_title_is_the_placeholder_is_analyzed_from_its_abstract_alone(self):
        # `MISSING_TITLE` is Raven's word, not the record's, and it is the *same* word on every such record —
        # so letting it reach the embedder or the keyword extractor would gather those records into a cluster
        # whose members share nothing but a field their database omitted.
        from unpythonic.env import env
        entry = env(title=importer.MISSING_TITLE, abstract="An abstract.", author="Alpha, Anna", year="2024")
        assert importer._format_entry_for_keyword_extraction(entry) == "An abstract."

        # The negative control: an ordinary title in the same position *is* joined on, so this fixture is
        # showing that the placeholder is treated specially rather than that the abstract wins in general.
        ordinary = env(title="A title", abstract="An abstract.", author="Alpha, Anna", year="2024")
        assert importer._format_entry_for_keyword_extraction(ordinary) == "A title.\n\nAn abstract."

    def test_authors_and_year_are_left_out(self):
        # They are not relevant to what a paper is about, and an author name repeated across a cluster's
        # entries would read to a frequency count as a keyword.
        from unpythonic.env import env
        entry = env(title="A title", abstract="An abstract.", author="Zzyzx, Quentin", year="1999")
        formatted = importer._format_entry_for_keyword_extraction(entry)
        assert "Zzyzx" not in formatted
        assert "1999" not in formatted


# ---------------------------------------------------------------------------
# Status updates


class TestStatusUpdates:
    def test_a_status_update_goes_nowhere_when_nobody_is_listening(self):
        # The dynvar's default is a no-op, which is what lets the pipeline call this unconditionally --
        # `raven-importer` on the command line has no GUI to update.
        importer._update_status_and_log("Parsing input files...")

    def test_a_status_update_reaches_the_listener_verbatim(self):
        from unpythonic import dyn
        seen = []
        with dyn.let(maybe_update_status=seen.append):
            importer._update_status_and_log("Parsing input files...")
        assert seen == ["Parsing input files..."]

    def test_the_log_indent_does_not_reach_the_listener(self, caplog):
        # The indent is for reading the log as a tree of steps; the GUI's status line is one line wide and
        # would show it as leading blanks.
        from unpythonic import dyn
        seen = []
        with caplog.at_level("INFO"):
            with dyn.let(maybe_update_status=seen.append):
                importer._update_status_and_log("Clustering...", log_indent=2)
        assert seen == ["Clustering..."]
        assert any(record.message == "        Clustering..." for record in caplog.records), \
            f"the log line should carry four spaces per indent level; got {[r.message for r in caplog.records]}"


# ---------------------------------------------------------------------------
# The background task


@pytest.fixture
def uninitialized(monkeypatch):
    """`importer` as it is on a fresh import: no executor, no task manager."""
    monkeypatch.setattr(importer, "bg", None)
    monkeypatch.setattr(importer, "task_manager", None)


@pytest.fixture
def initialized(uninitialized, monkeypatch):
    """`importer` with a real executor behind it, torn down afterwards.

    The executor is real because the point of these tests is the task wrapper -- callbacks, result codes,
    the status the GUI reads -- and a fake one would be asserting against the fake. What is replaced is
    `import_bibtex`, the hour-long part.

    `init` registers an `atexit` cleanup that reads the module-level `task_manager` when the interpreter
    exits -- long after this fixture has put it back to `None`. Left alone, every test using this fixture
    contributes an `AttributeError` to the end of the run. Collecting the registrations instead of making
    them keeps the teardown honest, and `test_initialization_registers_a_cleanup` is what covers the real
    one.
    """
    registered = []
    monkeypatch.setattr(importer.atexit, "register", registered.append)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    importer.init(executor)
    yield registered
    if importer.task_manager is not None:
        importer.task_manager.clear(wait=True)
    executor.shutdown(wait=True)


def pipeline_stub(body=None):
    """Stand in for `import_bibtex`, mirroring its signature. `body` is called with `(out, input_files)`.

    The signature is mirrored here rather than in each test that needs a stub. A stub taking `**kwargs`
    would accept anything and so stop checking how `importer_task` calls the pipeline, which is part of
    what these tests are for; a stub per test restating the signature breaks every test at once when a
    parameter is added, which has now happened three times -- `llm_backend_url`, `llm_policy`, then the
    clustering method and aim.
    """
    def stub(status_cb, out, *ins, llm_backend_url=None, llm_policy=None, clustering_method=None, clustering_aim=None):
        if body is not None:
            return body(out, ins)
    return stub


def run_one_task(fake_import_bibtex, monkeypatch, timeout=10.0):
    """Start an import whose pipeline is `fake_import_bibtex`, wait for it, and return its `task_env`."""
    monkeypatch.setattr(importer, "import_bibtex", fake_import_bibtex)
    finished = threading.Event()
    seen = []

    def done_callback(task_env):
        seen.append(task_env)
        finished.set()

    assert importer.start_task(None, done_callback, "/out/dataset.pickle", "/in/one.bib") is True
    assert finished.wait(timeout), "the importer task never finished"
    return seen[0]


class TestTheBackgroundTask:
    def test_no_task_exists_before_the_module_is_initialized(self, uninitialized):
        assert importer.has_task() is False

    def test_cancelling_before_initialization_is_a_no_op(self, uninitialized):
        # Teardown paths call this whatever killed the app, including a failure during bootup.
        importer.cancel_task()

    def test_an_import_cannot_start_before_the_module_is_initialized(self, uninitialized):
        # The GUI's start button is live from the first frame, and `init` happens later in the app's bootup.
        assert importer.start_task(None, None, "/out/dataset.pickle", "/in/one.bib") is False

    def test_initialization_registers_a_cleanup(self, initialized):
        # An import holds a worker thread, so a process exiting mid-import would otherwise hang waiting for it.
        assert len(initialized) == 1

    def test_initialization_is_idempotent(self, initialized):
        # `init` is called from the app's bootup and from `raven-importer`; a second call must not swap the
        # executor out from under a task that is already using it.
        first = importer.task_manager
        importer.init(concurrent.futures.ThreadPoolExecutor(max_workers=1))
        assert importer.task_manager is first

    def test_a_task_runs_the_pipeline_with_the_filenames_it_was_given(self, initialized, monkeypatch):
        called = []
        task_env = run_one_task(pipeline_stub(lambda out, ins: called.append((out, ins))), monkeypatch)
        assert called == [("/out/dataset.pickle", ("/in/one.bib",))]
        assert task_env.result_code is importer.result_successful

    def test_only_one_import_runs_at_a_time(self, initialized, monkeypatch):
        # An import takes a lot of GPU and CPU, so a second one alongside the first would make both slower
        # and could exhaust VRAM.
        release = threading.Event()
        monkeypatch.setattr(importer, "import_bibtex", pipeline_stub(lambda out, ins: release.wait(10.0)))
        assert importer.start_task(None, None, "/out/dataset.pickle", "/in/one.bib") is True
        try:
            assert importer.has_task(), "nothing was running, so this fixture cannot tell a refusal from a start"
            assert importer.start_task(None, None, "/out/other.pickle", "/in/two.bib") is False
        finally:
            release.set()

    def test_the_started_callback_fires_before_the_pipeline_does(self, initialized, monkeypatch):
        # The GUI re-enables its stop button from this callback, so it must arrive while there is still
        # something to stop.
        order = []
        monkeypatch.setattr(importer, "import_bibtex", pipeline_stub(lambda out, ins: order.append("pipeline")))
        finished = threading.Event()
        importer.start_task(lambda task_env: order.append("started"), lambda task_env: finished.set(),
                            "/out/dataset.pickle", "/in/one.bib")
        assert finished.wait(10.0)
        assert order == ["started", "pipeline"]

    def test_a_failing_import_is_reported_in_the_status_the_gui_reads(self, initialized, monkeypatch):
        # The task dies on a background thread, so the exception itself never reaches the user. The status
        # line is the only place they learn the import did not happen.
        def explode(out, ins):
            raise RuntimeError("the embedder went away")

        task_env = run_one_task(pipeline_stub(explode), monkeypatch)
        assert task_env.result_code is importer.result_errored
        assert isinstance(task_env.exc, RuntimeError)
        assert "the embedder went away" in unbox(importer.status_box)

    def test_a_finished_import_says_so_and_says_how_to_start_another(self, initialized, monkeypatch):
        run_one_task(pipeline_stub(), monkeypatch)
        assert "complete" in unbox(importer.status_box)

    def test_a_finished_task_leaves_the_progress_counter_at_the_start(self, initialized, monkeypatch):
        advanced = []

        def advance(out, ins):
            importer.progress.tock()
            importer.progress.tock()
            advanced.append(importer.progress._macrosteps_done)

        monkeypatch.setattr(importer, "has_task", importer.has_task)  # keep the real one; the fixture has a task
        run_one_task(pipeline_stub(advance), monkeypatch)
        # The negative control. A stub that died before advancing anything leaves the counter at zero, which is
        # also what a correct reset looks like -- so without this, the assertion below would pass whether or not
        # there was ever anything to reset.
        assert advanced and advanced[0] > 0, "the pipeline stub never advanced the counter, so this fixture cannot tell a reset from an untouched one"
        # With no task running the counter reports `None` rather than a number, so the reset is checked on
        # the underlying macrostep count -- which is what the *next* run would otherwise inherit.
        assert importer.progress._macrosteps_done == 0


# ---------------------------------------------------------------------------
# Keyword replies that are not keyword lists


PROSE_REPLY = (
    "Based on the five abstracts provided, here is a structured summary of the research.\n"
    "*   Investigated physiological signal-based prediction.\n"
    "*   Applied standard machine learning algorithms and integrated explainability techniques.\n")


class TestKeywordRepliesThatAreNotKeywordLists:
    def test_parse_keyword_list_separates_declining_from_malformed(self):
        # Three outcomes, and the middle one is the reason this function exists. A model that declines has
        # answered the question; a model that returns prose has not, and only the second is worth retrying.
        assert importer._parse_keyword_list("Alpha, Beta Gamma, Delta") == ["Alpha", "Beta Gamma", "Delta"]
        assert importer._parse_keyword_list("  Keyword Extraction Failed  ") == []
        assert importer._parse_keyword_list(PROSE_REPLY) is None, \
            "a bulleted prose summary is not a keyword list"
        assert importer._parse_keyword_list(", ".join(f"kw{i}" for i in range(40))) is None, \
            "forty keywords is not an answer to a request for six"
        assert importer._parse_keyword_list("") is None

    def test_a_bulleted_keyword_list_is_read(self):
        # ECCOMAS's cluster 52 answered three times like this, and every answer was rejected.
        reply = ("**Recommended cluster keywords:**\n\n- **patient-specific modelling**\n- in silico simulation  \n"
                 "- clinical outcome prediction\n")
        assert importer._parse_keyword_list(reply) is None, "not the comma-separated format, so the fallback is needed"
        assert importer._parse_bulleted_keyword_list(reply) == ["patient-specific modelling", "in silico simulation",
                                                                 "clinical outcome prediction"]

    def test_a_bulleted_summary_is_still_rejected(self):
        """Control for the test above: sentences under a header are prose, whatever their bullets."""
        assert importer._parse_bulleted_keyword_list(PROSE_REPLY) is None
        summary = "Summary:\n- Investigated physiological signal-based prediction.\n- Applied explainability.\n"
        assert importer._parse_bulleted_keyword_list(summary) is None

    @pytest.mark.parametrize("reply", [
        "**Common theme:**  \nReinforcement learning for reasoning.\n\n**Suggested keywords:**\n- Reinforcement learning  \n"
        "- Policy optimization\n",
        "Theme: Reinforcement learning methods.\n\nKeywords:\n1. Reinforcement learning\n2. Policy optimization\n",
        "Common theme: reinforcement learning.\n\nKeywords: Reinforcement learning, Policy optimization",
    ])
    def test_a_theme_then_keywords_under_a_heading_is_read(self, reply):
        # The three shapes one cluster's six rejected replies took, a theme stated before the list.
        assert importer._parse_bulleted_keyword_list(reply) is None, "prose before the list, so the list reading fails"
        assert importer._parse_keywords_section(reply) == ["Reinforcement learning", "Policy optimization"]

    def test_prose_without_a_keywords_heading_is_still_rejected(self):
        """Control for the test above: a summary names no keywords, so nothing in it is read as a list."""
        assert importer._parse_keywords_section(PROSE_REPLY) is None
        summary = "Summary:\n- Investigated physiological signal-based prediction.\n"
        assert importer._parse_keywords_section(summary) is None

    def test_the_answer_format_ends_the_prompt(self):
        prompt = visualizer_config.clusters_llm_keyword_extraction_prompt
        assert "comma-separated" not in prompt, "the format rules come after the items and the evidence"
        assert "comma-separated" in visualizer_config.clusters_llm_keyword_format_prompt

    def test_keyword_extraction_retries_a_malformed_reply(self, monkeypatch, caplog):
        # The failure is occasional rather than systematic -- one cluster in 338 across five corpora -- so a
        # second ask is worth one request against a run that takes minutes either way.
        replies = iter([PROSE_REPLY, "Knowledge Distillation, Model Compression"])

        def fake_turn(settings, prompt, **kwargs):
            return FakeRecord(next(replies))

        keywords = run_keyword_extraction(monkeypatch, fake_turn, caplog)
        assert keywords == [["Knowledge Distillation", "Model Compression"]], \
            "the retry's answer should be used, not the prose"
        assert any("not a keyword list" in r.message for r in caplog.records)

    def test_keyword_extraction_gives_up_and_logs_an_error(self, monkeypatch, caplog):
        # Out of attempts, the cluster is a hole in the map and somebody should see it in the log -- an
        # error, where every other cluster in the run got a real label.
        def always_prose(settings, prompt, **kwargs):
            return FakeRecord(PROSE_REPLY)

        keywords = run_keyword_extraction(monkeypatch, always_prose, caplog)
        assert keywords == [["<unknown topic>"]]
        assert any(r.levelname == "ERROR" and "Giving up" in r.message for r in caplog.records)

    def test_keyword_extraction_does_not_retry_a_decline(self, monkeypatch, caplog):
        # Negative control for the two above: declining is a valid answer, so it must be taken at face value
        # rather than retried. Were it retried, the counter below would exceed one and this would fail --
        # which is what separates "handles malformed replies" from "asks repeatedly whenever it dislikes an
        # answer", and the second would pester the model into inventing a theme it had just said was absent.
        calls = []

        def declines(settings, prompt, **kwargs):
            calls.append(prompt)
            return FakeRecord("keyword extraction failed")

        keywords = run_keyword_extraction(monkeypatch, declines, caplog)
        assert keywords == [["<unknown topic>"]]
        assert len(calls) == 1, f"a decline should be accepted, not retried; got {len(calls)} calls"


class TestABackendFailure:
    """A turn the backend failed is waited out and asked again, never taken for the model's answer."""

    def test_the_keywords_are_asked_again_once_the_backend_answers(self, monkeypatch, caplog):
        replies = iter([FakeRecord("**The language model backend returned an error.**", backend_failed=True),
                        FakeRecord("Knowledge Distillation, Model Compression")])
        waits = []
        from raven.librarian import llmclient
        keywords = run_keyword_extraction(monkeypatch, lambda settings, prompt, **kw: next(replies), caplog,
                                          wait_for_backend=lambda settings, **kw: waits.append(kw) or
                                          (llmclient.backend_ready, False))
        assert keywords == [["Knowledge Distillation", "Model Compression"]]
        assert len(waits) == 1, "the backend should be waited for once, before asking again"
        assert not any("not a keyword list" in r.message for r in caplog.records), \
            "a backend failure is not a malformed reply, so it costs no format attempt"

    def test_a_backend_that_stays_down_stops_the_import(self, monkeypatch, caplog):
        """Control for the test above: no answer after the wait, so nothing is recorded as the cluster's keywords."""
        from raven.librarian import llmclient
        failing = lambda settings, prompt, **kw: FakeRecord("error", backend_failed=True)  # noqa: E731 -- one line
        with pytest.raises(importer.LLMBackendUnavailable):
            run_keyword_extraction(monkeypatch, failing, caplog,
                                   wait_for_backend=lambda settings, **kw: (llmclient.backend_unreachable, False))


def run_keyword_extraction(monkeypatch, fake_turn, caplog, *, wait_for_backend=None, level="WARNING", **kwargs):
    """Drive `_collect_cluster_keywords`'s LLM branch over one two-record cluster.

    `wait_for_backend`: stands in for `llmclient.wait_for_backend`, for a test that makes the backend fail.
    `level`: the least log level `caplog` captures. `kwargs` go to `_collect_cluster_keywords`.
    """
    import numpy as np
    from unpythonic.env import env
    from raven.librarian import llmclient as real_llmclient  # for its status symbols

    vis_data = [env(title=f"paper {i}", abstract="", cluster_id=0, cluster_probability=1.0)
                for i in range(2)]
    all_vectors = np.array([[1.0, 0.0]] * 2)

    monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
    monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
    monkeypatch.setattr(importer, "agent", type("_FakeAgent", (), {"turn": staticmethod(fake_turn)}), raising=False)
    monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
    monkeypatch.setattr(importer, "llmclient",
                        type("_FakeLLMClient", (),
                             {"make_console_progress_handler": staticmethod(lambda _: None),
                              "wait_for_backend": staticmethod(wait_for_backend or (lambda settings, **kw: None)),
                              "backend_ready": real_llmclient.backend_ready,
                              "describe_backend_status": staticmethod(real_llmclient.describe_backend_status)}),
                        raising=False)
    monkeypatch.setattr(importer, "llm_settings", env(backend_url="http://fake:8080"), raising=False)
    monkeypatch.setattr(importer, "_canonicalize_cluster_keywords", lambda keywords, *_args: keywords)

    with caplog.at_level(level):
        vis_keywords_by_cluster, _maybe_lists, _maybe_llm = importer._collect_cluster_keywords(vis_data, 1, all_vectors,
                                                                                                **kwargs)
        return vis_keywords_by_cluster


class TestKeywordLogNamesTheGroup:
    """The LLM keyword stage's log names what it is keywording: a cluster by number, a year by its year."""

    def _prompt_lines(self, monkeypatch, caplog, **kwargs):
        run_keyword_extraction(monkeypatch, lambda settings, prompt, **kw: FakeRecord("Topic Modeling, Embeddings"),
                               caplog, level="INFO", **kwargs)
        return [r.message.splitlines()[0].strip() for r in caplog.records if "LLM prompt for" in r.message]

    def test_a_year_is_named_by_its_year(self, monkeypatch, caplog):
        lines = self._prompt_lines(monkeypatch, caplog, group_ids=[0, 0], group_noun="year", group_names=["2015"])
        assert lines == ["LLM prompt for year 2015:"]

    def test_a_cluster_is_named_by_its_number(self, monkeypatch, caplog):
        # Control for the test above: without names, a group is named by its index, as a cluster is.
        assert self._prompt_lines(monkeypatch, caplog) == ["LLM prompt for cluster #0:"]


class TestLLMAnswersAreKept:
    """An import stopped part way and run again asks the LLM only what it has not asked."""

    def _run(self, monkeypatch, tmp_path, replies, *, titles=("paper 0", "paper 1")):
        import numpy as np
        from unpythonic.env import env
        calls = []
        replies = list(replies)

        def fake_turn(settings, prompt, **kwargs):
            calls.append(prompt)
            return env(generation={"model": "fake-model"}, reply=replies.pop(0), reasoning=["thinking"], to_dict=lambda: {"reply": "..."})

        record = env(model_id="test-model", label="test", quantization="Q4", bits_per_weight=4.5, load_config=None)
        settings = env(model_record=record, backend_url="http://localhost:1", backend_flavor="test", model_id="test-model")
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
        monkeypatch.setattr(importer, "agent", type("_A", (), {"turn": staticmethod(fake_turn)}), raising=False)
        monkeypatch.setattr(importer, "llm_settings", settings, raising=False)
        monkeypatch.setattr(importer, "llmclient", type("_L", (), {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)
        monkeypatch.setattr(importer, "_canonicalize_cluster_keywords", lambda keywords, *_args: keywords)
        vis_data = [env(title=t, abstract="", cluster_id=0, cluster_probability=1.0) for t in titles]
        keywords, _lists, _llm = importer._collect_cluster_keywords(vis_data, 1, np.ones((len(titles), 4)),
                                                                    maybe_answer_directory=tmp_path / "llm")
        return keywords, calls

    def test_a_second_run_asks_nothing_and_gets_the_same_keywords(self, monkeypatch, tmp_path):
        first, calls = self._run(monkeypatch, tmp_path, ["neural networks, deep learning"])
        assert len(calls) == 1
        second, calls = self._run(monkeypatch, tmp_path, [])
        assert calls == []
        assert second == first == [["neural networks", "deep learning"]]

    def test_the_label_shows_six_and_the_dataset_keeps_them_all(self, monkeypatch, tmp_path):
        reply = ", ".join(f"topic {i}" for i in range(9))
        keywords, _calls = self._run(monkeypatch, tmp_path, [reply])
        assert keywords == [[f"topic {i}" for i in range(6)]]
        saved = importer._AnswerCache(tmp_path / "llm", "cluster keywords")
        assert len(next(iter(saved._answers.values()))["reply"].split(",")) == 9

    def test_a_changed_prompt_is_asked_again(self, monkeypatch, tmp_path):
        """Control for the test above: other records make another prompt."""
        self._run(monkeypatch, tmp_path, ["neural networks"])
        _keywords, calls = self._run(monkeypatch, tmp_path, ["robotics"], titles=("paper 7", "paper 8"))
        assert len(calls) == 1

    def test_a_reply_that_never_parsed_is_not_kept(self, monkeypatch, tmp_path):
        malformed = "Here are the keywords:\n\n- one\n- two\n\nI hope this helps, and so on, at length."
        keywords, calls = self._run(monkeypatch, tmp_path, [malformed] * 3)
        assert keywords == [["<unknown topic>"]] and len(calls) == 3, "the fixture's reply parsed after all"
        _keywords, calls = self._run(monkeypatch, tmp_path, ["neural networks"])
        assert len(calls) == 1


class TestSummariesAreKeptPerFile:
    def test_each_file_s_summaries_go_in_its_own_folder_and_are_reused(self, monkeypatch, tmp_path):
        from unpythonic.env import env
        calls = []

        def fake_turn(settings, prompt, **kwargs):
            calls.append(prompt)
            return env(generation={"model": "fake-model"}, reply=f"summary {len(calls)}", reasoning=[], to_dict=lambda: {})

        record = env(model_id="test-model", label="test", quantization="Q4", bits_per_weight=4.5, load_config=None)
        settings = env(model_record=record, backend_url="http://localhost:1", backend_flavor="test", model_id="test-model")
        monkeypatch.setattr(importer, "agent", type("_A", (), {"turn": staticmethod(fake_turn)}), raising=False)
        monkeypatch.setattr(importer, "llm_settings", settings, raising=False)
        monkeypatch.setattr(importer, "llmclient", type("_L", (), {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)

        def input_data():
            return env(parsed_data_by_filename={
                str(tmp_path / f"{name}.bib"): [env(title=f"title {name}", abstract=f"abstract {name}",
                                                    author="A", year="2026")]
                for name in ("a", "b")})

        first = input_data()
        importer._summarize(first)
        assert len(calls) == 2
        assert (tmp_path / "a" / "llm").is_dir() and (tmp_path / "b" / "llm").is_dir()
        again = input_data()
        importer._summarize(again)
        assert len(calls) == 2, "the second run asked again"
        assert [e.summary for es in again.parsed_data_by_filename.values() for e in es] == ["summary 1", "summary 2"]

    def test_a_summary_the_backend_failed_is_neither_kept_nor_saved(self, monkeypatch, tmp_path):
        # The failure's text arrives as the reply. Stored, it would be the paper's summary, and saved, a rerun
        # would keep it.
        from unpythonic.env import env
        from raven.librarian import llmclient as real_llmclient
        replies = iter([env(generation=None, reply="**The language model backend returned an error.**", reasoning=[],
                            to_dict=lambda: {}),
                        env(generation={"model": "fake-model"}, reply="a real summary", reasoning=[], to_dict=lambda: {})])
        waits = []
        record = env(model_id="test-model", label="test", quantization="Q4", bits_per_weight=4.5, load_config=None)
        settings = env(model_record=record, backend_url="http://localhost:1", backend_flavor="test", model_id="test-model")
        monkeypatch.setattr(importer, "agent", type("_A", (), {"turn": staticmethod(lambda s, p, **kw: next(replies))}),
                            raising=False)
        monkeypatch.setattr(importer, "llm_settings", settings, raising=False)
        monkeypatch.setattr(importer, "llmclient",
                            type("_L", (), {"make_console_progress_handler": staticmethod(lambda _: None),
                                            "wait_for_backend": staticmethod(lambda s, **kw: waits.append(kw) or
                                                                             (real_llmclient.backend_ready, False)),
                                            "backend_ready": real_llmclient.backend_ready}),
                            raising=False)
        data = env(parsed_data_by_filename={str(tmp_path / "a.bib"): [env(title="t", abstract="an abstract", author="A",
                                                                          year="2026")]})
        importer._summarize(data)
        assert [e.summary for es in data.parsed_data_by_filename.values() for e in es] == ["a real summary"]
        assert len(waits) == 1
        ledger_text = "".join(f.read_text() for f in (tmp_path / "a" / "llm").rglob("*.jsonl"))
        assert "returned an error" not in ledger_text, "the failure was saved as an answer"
        assert "a real summary" in ledger_text, "the answer was not saved, so this check could not see one"


class TestPhraseKeywords:
    """The `"phrases"` branch of `_collect_cluster_keywords`, on hand-built candidates and a stand-in embedder."""

    @pytest.fixture
    def two_clusters(self, monkeypatch):
        import numpy as np
        from unpythonic.env import env
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "phrases")
        monkeypatch.setattr(importer, "_make_embedder",
                            lambda: type("_E", (), {"encode": staticmethod(lambda texts: np.ones((len(texts), 4)))})())
        vis_data = [env(title=f"paper {i}", abstract="", cluster_id=c, cluster_probability=1.0)
                    for i, c in enumerate([0, 0, 0, 1, 1, 1, -1])]
        candidates = ([{"phrases": ["deep learning", "neural network"], "definitions": [], "nouns": []}] * 3 +
                      [{"phrases": ["diffusion model", "image generation"], "definitions": [], "nouns": []}] * 3 +
                      [{"phrases": ["outlier topic"], "definitions": [], "nouns": []}])
        all_vectors = np.random.default_rng(0).standard_normal((7, 4))
        terms, display = importer._normalize_keyphrases(env(keyphrases=candidates), vis_data)
        return vis_data, terms, display, all_vectors

    def test_each_record_is_tagged_with_its_terms(self, two_clusters):
        vis_data, _terms, _display, _all_vectors = two_clusters
        assert vis_data[0].keyphrases == ["deep learning", "neural network"]
        assert vis_data[-1].keyphrases == ["outlier topic"]

    def test_each_cluster_gets_its_own_phrases(self, two_clusters):
        vis_data, terms, display, all_vectors = two_clusters
        keywords, lists, _maybe_llm = importer._collect_cluster_keywords(vis_data, 2, all_vectors, keyphrase_terms=terms,
                                                                         keyphrase_display=display)
        assert set(keywords[0]) == {"deep learning", "neural network"}
        assert set(keywords[1]) == {"diffusion model", "image generation"}

    def test_no_llm_keywords_are_reported(self, two_clusters):
        vis_data, terms, display, all_vectors = two_clusters
        _keywords, _lists, maybe_llm = importer._collect_cluster_keywords(vis_data, 2, all_vectors, keyphrase_terms=terms,
                                                                          keyphrase_display=display)
        assert maybe_llm is None

    def test_the_longer_lists_begin_with_the_keywords_and_carry_shares(self, two_clusters):
        vis_data, terms, display, all_vectors = two_clusters
        keywords, lists, _maybe_llm = importer._collect_cluster_keywords(vis_data, 2, all_vectors, keyphrase_terms=terms,
                                                                         keyphrase_display=display)
        for cluster_id in range(2):
            assert [k for k, _ in lists[cluster_id][:len(keywords[cluster_id])]] == keywords[cluster_id]
            assert all(share == 1.0 for _, share in lists[cluster_id])

    def test_terms_out_of_step_with_the_records_are_refused(self, two_clusters):
        vis_data, terms, display, all_vectors = two_clusters
        with pytest.raises(ValueError, match="one item per record"):
            importer._collect_cluster_keywords(vis_data, 2, all_vectors, keyphrase_terms=terms[:-1],
                                               keyphrase_display=display)


class TestLLMKeywordEvidence:
    """The LLM branch given the phrases over the whole cluster, beside the records it is shown."""

    def _run(self, monkeypatch, *, evidence):
        import numpy as np
        from unpythonic.env import env
        prompts = []

        def fake_turn(settings, prompt, **kwargs):
            prompts.append(prompt)
            return env(generation={"model": "fake-model"}, reply="neural networks", reasoning=[])

        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", evidence)
        monkeypatch.setattr(importer, "agent", type("_A", (), {"turn": staticmethod(fake_turn)}), raising=False)
        monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
        monkeypatch.setattr(importer, "llmclient", type("_L", (), {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)
        monkeypatch.setattr(importer, "_canonicalize_cluster_keywords", lambda keywords, *_args: keywords)
        monkeypatch.setattr(importer, "_make_embedder",
                            lambda: type("_E", (), {"encode": staticmethod(lambda texts: np.ones((len(texts), 4)))})())
        vis_data = [env(title=f"paper {i}", abstract="", cluster_id=0, cluster_probability=1.0) for i in range(3)]
        candidates = [{"phrases": ["deep learning", "neural network"], "definitions": [], "nouns": []}] * 3
        terms, display = importer._normalize_keyphrases(env(keyphrases=candidates), vis_data)
        result = importer._collect_cluster_keywords(vis_data, 1, np.ones((3, 4)), keyphrase_terms=terms,
                                                    keyphrase_display=display)
        return prompts, result

    def test_the_prompt_carries_the_phrases_and_their_shares(self, monkeypatch):
        prompts, _ = self._run(monkeypatch, evidence=True)
        assert "Evidence from the whole cluster" in prompts[0]
        assert "3 items" in prompts[0]
        assert "- deep learning (100%)" in prompts[0]

    def test_without_the_setting_the_prompt_is_as_before(self, monkeypatch):
        """Negative control for the test above: the same cluster, with the evidence off."""
        prompts, (_keywords, lists, _llm) = self._run(monkeypatch, evidence=False)
        assert "Evidence" not in prompts[0]
        assert lists is None

    def test_the_phrase_lists_are_kept_with_the_llm_keywords(self, monkeypatch):
        _prompts, (keywords, lists, _llm) = self._run(monkeypatch, evidence=True)
        assert keywords == [["neural networks"]]
        assert [k for k, _ in lists[0]] == ["deep learning", "neural network"]


class TestHybridKeywords:
    """`"hybrid"`: the LLM's first keywords lead each label, and the phrases that add something follow."""

    def _run(self, monkeypatch, replies, *, evidence=False, n_leading=2):
        import numpy as np
        from unpythonic.env import env
        prompts = []
        replies = list(replies)

        def fake_turn(settings, prompt, **kwargs):
            prompts.append(prompt)
            return env(generation={"model": "fake-model"}, reply=replies.pop(0), reasoning=[])

        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "hybrid")
        monkeypatch.setattr(visualizer_config, "clusters_keyword_hybrid_llm_count", n_leading)
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", evidence)
        monkeypatch.setattr(importer, "agent", type("_A", (), {"turn": staticmethod(fake_turn)}), raising=False)
        monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
        monkeypatch.setattr(importer, "llmclient", type("_L", (), {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)
        monkeypatch.setattr(importer, "_canonicalize_cluster_keywords", lambda keywords, *_args: keywords)
        monkeypatch.setattr(importer, "_make_embedder",
                            lambda: type("_E", (), {"encode": staticmethod(lambda texts: np.ones((len(texts), 4)))})())
        vis_data = [env(title=f"paper {i}", abstract="", cluster_id=c, cluster_probability=1.0)
                    for i, c in enumerate([0, 0, 0, 1, 1, 1])]
        candidates = ([{"phrases": ["deep learning", "neural network"], "definitions": [], "nouns": []}] * 3 +
                      [{"phrases": ["diffusion model", "image generation"], "definitions": [], "nouns": []}] * 3)
        terms, display = importer._normalize_keyphrases(env(keyphrases=candidates), vis_data)
        keywords, lists, llm = importer._collect_cluster_keywords(vis_data, 2, np.random.default_rng(0).standard_normal((6, 4)),
                                                                  keyphrase_terms=terms, keyphrase_display=display)
        return prompts, keywords, lists, llm

    def test_the_llm_leads_and_the_phrases_that_add_something_follow(self, monkeypatch):
        _prompts, keywords, lists, _llm = self._run(monkeypatch, ["machine learning, neural networks, artificial intelligence",
                                                    "generative models"])
        assert "neural network" in [p for p, _ in lists[0]], "no phrase repeats the LLM's, so nothing is tested"
        assert keywords[0] == ["machine learning", "neural networks", "deep learning"]
        assert keywords[1][0] == "generative models"
        assert set(keywords[1][1:]) == {"diffusion model", "image generation"}

    def test_the_llm_s_whole_list_is_kept_beside_the_label(self, monkeypatch):
        _prompts, keywords, _lists, llm = self._run(monkeypatch, ["machine learning, neural networks, artificial intelligence",
                                                                  "generative models"])
        assert "artificial intelligence" not in keywords[0], "the label kept all of the LLM's, so nothing is tested"
        assert llm == [["machine learning", "neural networks", "artificial intelligence"], ["generative models"]]

    def test_the_llm_s_title_case_is_undone_and_the_corpus_s_capitals_kept(self, monkeypatch):
        import numpy as np
        from unpythonic.env import env
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
        monkeypatch.setattr(importer, "agent", type("_A", (), {"turn": staticmethod(
            lambda settings, prompt, **kw: env(generation={"model": "fake-model"}, reply="Foundation Models, Solomonoff Induction", reasoning=[]))}),
            raising=False)
        monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
        monkeypatch.setattr(importer, "llmclient", type("_L", (), {"make_console_progress_handler": staticmethod(lambda _: None)}),
                            raising=False)
        monkeypatch.setattr(importer, "_canonicalize_cluster_keywords", lambda keywords, *_args: keywords)
        vis_data = [env(title=f"paper {i}", abstract="", cluster_id=0, cluster_probability=1.0) for i in range(2)]
        keywords, _lists, _llm = importer._collect_cluster_keywords(vis_data, 1, np.ones((2, 4)),
                                                                    casing={"solomonoff": "Solomonoff"})
        assert keywords == [["foundation models", "Solomonoff induction"]]

    def test_a_term_the_llm_gives_every_cluster_does_not_lead(self, monkeypatch):
        _prompts, keywords, _lists, llm = self._run(monkeypatch, ["large language models, machine learning",
                                                                  "large language models, generative models"])
        assert all("large language models" in kws for kws in llm), "the LLM did not repeat the term; nothing tested"
        assert keywords[0][0] == "machine learning"
        assert "large language models" not in keywords[0] + keywords[1]

    def test_only_the_configured_number_of_llm_keywords_lead(self, monkeypatch):
        _prompts, keywords, _lists, _llm = self._run(monkeypatch, ["machine learning, artificial intelligence, robots",
                                                     "generative models"], n_leading=1)
        assert keywords[0][0] == "machine learning"
        assert "artificial intelligence" not in keywords[0]

    def test_a_cluster_the_llm_found_no_theme_in_gets_its_phrase_label(self, monkeypatch):
        _prompts, keywords, lists, _llm = self._run(monkeypatch, ["keyword extraction failed", "generative models"])
        assert set(keywords[0]) == {"deep learning", "neural network"}
        assert keywords[0] == [p for p, _ in lists[0]][:len(keywords[0])]

    def test_the_phrase_lists_are_kept_without_the_evidence_setting(self, monkeypatch):
        prompts, _keywords, lists, _llm = self._run(monkeypatch, ["machine learning", "generative models"], evidence=False)
        assert lists is not None and all(lists)
        assert "Evidence from the whole cluster" not in prompts[0]

    def test_the_evidence_setting_reaches_the_prompt_as_with_llm(self, monkeypatch):
        prompts, _keywords, _lists, _llm = self._run(monkeypatch, ["machine learning", "generative models"], evidence=True)
        assert "Evidence from the whole cluster" in prompts[0]

    def test_without_a_backend_it_falls_back_to_phrases(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "hybrid")
        monkeypatch.setattr(importer, "llm_settings", None, raising=False)
        monkeypatch.setattr(importer, "_effective_clustering_method", lambda: "agglomerative")
        assert importer._effective_keyword_method() == "phrases"

    def test_it_is_named_as_a_stage_needing_the_llm(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "hybrid")
        stages = importer.llm_backed_stages(clustering_method="agglomerative")
        assert [s.setting for s in stages if s.name == "cluster keywords"] == ['clusters_keyword_method = "hybrid"']


class TestKeywordMethodCheck:
    def test_the_retired_frequency_method_names_its_replacement(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "frequencies")
        with pytest.raises(ValueError, match='replaced by "phrases"'):
            importer._check_keyword_method()

    def test_an_unknown_method_is_refused(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "vibes")
        with pytest.raises(ValueError, match="Unknown"):
            importer._check_keyword_method()

    @pytest.mark.parametrize("method", importer.KEYWORD_METHODS)
    def test_the_supported_methods_pass(self, monkeypatch, method):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", method)
        importer._check_keyword_method()


# ---------------------------------------------------------------------------
# What the dataset records about how it was built
#
# The keywords themselves do not say which method produced them -- six nouns look alike either way -- so a
# dataset built by the fallback is indistinguishable from one built as configured unless the run writes down
# which it was.


@pytest.fixture
def no_backend(monkeypatch):
    """Configure LLM cluster keywords and summaries, and make the backend refuse to answer.

    The one probe is stubbed on the real `llmclient`, rather than a stand-in module put into
    `sys.modules`: `_setup_llm_backend` also imports `agent`, which reaches `scaffold`, which reads
    names off `llmclient` at import time -- so a stand-in breaks the import before the test begins.
    """
    from raven.librarian import llmclient
    monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
    monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
    monkeypatch.setattr(visualizer_config, "summarize", True)
    monkeypatch.setattr(importer, "llm_fallback_box", box(None), raising=False)
    monkeypatch.setattr(llmclient, "test_connection", lambda url: False)


class TestWhatTheDatasetRecordsAboutHowItWasBuilt:
    def test_a_run_that_had_a_backend_records_the_llm_method(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
        monkeypatch.setattr(importer, "llm_settings", object(), raising=False)
        assert importer._effective_keyword_method() == "llm"

    def test_a_run_that_had_no_backend_records_the_fallback_it_actually_used(self, monkeypatch):
        # The pair with the test above: same configuration, and only `llm_settings` differs, so a fallback that
        # went unrecorded would show up here as the two agreeing.
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
        monkeypatch.setattr(importer, "llm_settings", None, raising=False)
        assert importer._effective_keyword_method() == "phrases"

    @pytest.mark.parametrize("settings", [object(), None], ids=["backend", "no backend"])
    def test_configured_phrase_keywords_are_recorded_whatever_the_backend_did(self, monkeypatch, settings):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "phrases")
        monkeypatch.setattr(importer, "llm_settings", settings, raising=False)
        assert importer._effective_keyword_method() == "phrases"

    def test_a_required_backend_that_does_not_answer_stops_the_run(self, no_backend):
        with pytest.raises(importer.LLMBackendUnavailable):
            importer._setup_llm_backend(llm_policy=importer.llm_required)

    def test_an_optional_backend_that_does_not_answer_lets_the_run_continue(self, no_backend):
        # The pair with the test above, and the whole of the GUI's policy: same configuration, same dead
        # backend, and the only difference is what the caller asked for. Returning rather than raising is the
        # claim; the fallback assertion is the control, since `llm_settings` reads `None` before the call too,
        # so on its own it would pass against a function that did nothing at all.
        importer._setup_llm_backend(llm_policy=importer.llm_optional)
        assert unbox(importer.llm_fallback_box) is not None, "no fallback was recorded, so the run did not reach the unavailable path and this asserts nothing"
        assert importer.llm_settings is None

    def test_the_run_that_continued_says_which_backend_it_gave_up_on(self, no_backend):
        importer._setup_llm_backend(llm_policy=importer.llm_optional)
        fallback = unbox(importer.llm_fallback_box)
        assert isinstance(fallback, importer.LLMBackendUnavailable)
        assert fallback.headline and fallback.advice

    def test_a_disabled_llm_is_never_asked_and_the_run_continues(self, no_backend, monkeypatch):
        # The third of the policies, against the same dead backend. Not trying it is the claim, so the probe
        # is replaced by one that fails the test if called; the backend being dead is what makes the first
        # two policies raise or fall back, and so what this one has to be seen to ignore.
        from raven.librarian import llmclient
        def must_not_be_called(url):
            raise AssertionError("llm_disabled tried the backend")
        monkeypatch.setattr(llmclient, "test_connection", must_not_be_called)
        importer._setup_llm_backend(llm_policy=importer.llm_disabled)
        assert importer.llm_settings is None
        assert importer._effective_keyword_method() == "phrases"
        assert unbox(importer.llm_fallback_box) is None, "nothing was given up that was not declined"

    def test_a_run_that_gives_up_nothing_publishes_no_fallback(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "phrases")
        monkeypatch.setattr(visualizer_config, "summarize", False)
        monkeypatch.setattr(importer, "llm_fallback_box", box("stale, from an earlier run"), raising=False)
        importer._setup_llm_backend(llm_policy=importer.llm_optional)
        assert unbox(importer.llm_fallback_box) is None

    def test_every_llm_stage_drops_together(self, no_backend):
        """Keywords fall back and summaries are skipped, rather than one of the two going ahead."""
        importer._setup_llm_backend(llm_policy=importer.llm_optional)
        assert importer._effective_keyword_method() == "phrases"
        # What the summarize gate in `import_bibtex` tests. Summaries are still *configured* -- the run simply
        # has nothing to make them with, which is the state the gate has to notice.
        assert visualizer_config.summarize is True
        assert importer.llm_settings is None

    def test_a_configuration_wanting_no_llm_names_no_stages(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "phrases")
        monkeypatch.setattr(visualizer_config, "summarize", False)
        assert importer.llm_backed_stages() == ()

    def test_each_named_stage_says_what_a_run_without_it_does(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clusters_keyword_method", "llm")
        monkeypatch.setattr(visualizer_config, "clusters_llm_keyword_evidence", False)  # no phrase data here
        monkeypatch.setattr(visualizer_config, "summarize", True)
        stages = importer.llm_backed_stages()
        assert [stage.name for stage in stages] == ["cluster keywords", "entry summaries"]
        assert all(stage.setting and stage.without for stage in stages)

    def test_the_saved_dataset_carries_the_keyword_method(self):
        """The method reaches the file, not just the helper.

        Read from the source, because the save is inline in `import_bibtex` and reaching it for real means a
        whole pipeline run -- embeddings, clustering and all -- to assert on one key. What is checked is
        syntactic anyway: that the dict literal written to the file has the entry.
        """
        import ast
        import pathlib
        source = (pathlib.Path(importer.__file__)).read_text(encoding="utf-8")
        saved_keys = {key.value
                      for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Dict)
                      for key in node.keys
                      if isinstance(key, ast.Constant) and isinstance(key.value, str)
                      if any(isinstance(other, ast.Constant) and other.value == "lowdim_data"
                             for other in node.keys)}
        assert saved_keys, "no dict literal here looks like the saved dataset, so this test checks nothing"
        assert "clusters_keyword_method" in saved_keys
        assert "cluster_llm_keywords" in saved_keys


class TestCachesDescribeTheirRecords:
    def test_a_cache_of_the_same_texts_matches(self):
        texts = ["one", "two"]
        assert importer._cache_mismatch(importer._inputs_digest(texts), 2, texts) is None

    def test_a_cache_of_other_texts_does_not(self):
        digest = importer._inputs_digest(["one", "two"])
        assert importer._cache_mismatch(digest, 2, ["one", "three"]) is not None

    def test_the_boundary_between_texts_is_part_of_the_digest(self):
        assert importer._inputs_digest(["ab", "c"]) != importer._inputs_digest(["a", "bc"])

    def test_a_cache_without_a_digest_is_judged_by_its_row_count(self):
        assert importer._cache_mismatch(None, 2, ["one", "two"]) is None
        assert importer._cache_mismatch(None, 2, ["one", "two", "three"]) is not None


# ---------------------------------------------------------------------------
# Clustering
#
# These need scikit-learn but no model and no server, so they are the cheap half of the `ml` group. The
# vectors are synthetic and well separated on purpose: what is asserted is the shape of the answer and the
# alignment between the answer and the data, not HDBSCAN's judgement, which is the library's business.


def two_directions(n_per_cluster=40, dim=8, spread=0.05, seed=42):
    """Two tight groups of unit vectors pointing along different axes, as one `[2 * n, dim]` array.

    The high-dimensional pass compares by cosine, so what has to differ between the groups is *direction*.
    An isotropic blob around the origin has none — it comes back as no clusters at all, and the step
    raises rather than returning an empty answer. This is also the shape the step really sees: the
    embedder's output lives on the unit hypersphere.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    groups = []
    for axis in np.eye(dim)[:2]:
        vectors = axis + rng.normal(0.0, spread, size=(n_per_cluster, dim))
        groups.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    return np.concatenate(groups, axis=0)


def two_blobs(n_per_blob=40, dim=2, separation=10.0, seed=42):
    """Two well-separated Gaussian blobs, as one `[2 * n_per_blob, dim]` array.

    For the 2D pass, which compares by euclidean distance — unlike `two_directions` above.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    first = rng.normal(0.0, 1.0, size=(n_per_blob, dim))
    second = rng.normal(0.0, 1.0, size=(n_per_blob, dim)) + separation
    return np.concatenate([first, second], axis=0)


def directions_with_strays(n_per_cluster=20, n_groups=3, n_strays=3, dim=16, spread=0.05, seed=7):
    """`n_groups` tight groups of unit vectors along different axes, then `n_strays` single vectors along axes of
    their own, as one array. The strays are what a cut leaves as clusters of one."""
    import numpy as np
    rng = np.random.default_rng(seed)
    axes = np.eye(dim)
    groups = [axes[g] + rng.normal(0.0, spread, size=(n_per_cluster, dim)) for g in range(n_groups)]
    strays = [axes[n_groups + k][None, :] + rng.normal(0.0, spread, size=(1, dim)) for k in range(n_strays)]
    vectors = np.concatenate(groups + strays, axis=0)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class TestAgglomerativeClustering:
    def test_groups_become_clusters_and_a_cluster_of_one_becomes_an_outlier(self):
        import numpy as np
        vectors = directions_with_strays()
        labels = importer._agglomerative_labels(vectors, n_clusters=6, min_cluster_size=5, min_mean_cluster_size=10)
        assert sorted(set(labels.tolist())) == [-1, 0, 1, 2]
        assert np.all(labels[-3:] == -1), "each stray is a cluster of one, under the size limit"
        for g in range(3):  # each group is one cluster of its own
            group = labels[g * 20:(g + 1) * 20]
            assert len(set(group.tolist())) == 1 and group[0] != -1

    def test_the_survivors_are_numbered_from_zero_without_gaps(self):
        labels = importer._agglomerative_labels(directions_with_strays(), n_clusters=6, min_cluster_size=5, min_mean_cluster_size=10)
        kept = sorted(set(labels.tolist()) - {-1})
        assert kept == list(range(len(kept)))

    def test_with_no_size_limit_every_point_is_in_a_cluster(self):
        # The control for the test above: the same cut keeps the strays when nothing is too small, so it is the
        # size limit that made them outliers.
        labels = importer._agglomerative_labels(directions_with_strays(), n_clusters=6, min_cluster_size=1, min_mean_cluster_size=10)
        assert -1 not in set(labels.tolist())
        assert len(set(labels.tolist())) == 6

    def test_a_cut_above_the_number_of_points_is_capped(self):
        labels = importer._agglomerative_labels(directions_with_strays(n_per_cluster=1, n_groups=2, n_strays=1),
                                                n_clusters=100, min_cluster_size=5, min_mean_cluster_size=10)
        assert list(labels) == [-1, -1, -1]

    def test_a_small_corpus_is_cut_into_clusters_it_can_fill(self):
        # 63 records and a cut of 100: unlowered, every record is a cluster of one and all of them outliers.
        import numpy as np
        vectors = directions_with_strays()
        unlowered = importer._agglomerative_labels(vectors, n_clusters=100, min_cluster_size=5, min_mean_cluster_size=1)
        assert np.all(unlowered == -1), "the cut fitted this fixture anyway, so it cannot show the lowering"
        labels = importer._agglomerative_labels(vectors, n_clusters=100, min_cluster_size=5, min_mean_cluster_size=10)
        assert sorted(set(labels.tolist())) == [-1, 0, 1, 2]

    def test_the_map_step_clusters_the_highdim_vectors_when_configured_to(self, monkeypatch):
        # The 2D points here are all the same, so any cluster found has to have come from the high-dimensional
        # vectors -- which is what this method is for.
        import numpy as np
        monkeypatch.setattr(visualizer_config, "clustering_method", "agglomerative")
        monkeypatch.setattr(visualizer_config, "clustering_n_clusters", 6)
        monkeypatch.setattr(visualizer_config, "clustering_min_cluster_size", 5)
        vectors = directions_with_strays()
        entries_env = _entries_env(len(vectors))
        vis_data, labels, n_vis_clusters, n_vis_outliers = importer._cluster_vis_data(entries_env, np.zeros((len(vectors), 2)), vectors)
        assert (n_vis_clusters, n_vis_outliers) == (3, 3)
        for entry, label in zip(vis_data, labels):
            assert entry.cluster_id == label
            assert entry.cluster_probability == (0.0 if label == -1 else 1.0)

    def test_an_unknown_method_is_refused_by_name(self, monkeypatch):
        import numpy as np
        monkeypatch.setattr(visualizer_config, "clustering_method", "kmeans")
        with pytest.raises(ValueError, match="kmeans"):
            importer._cluster_vis_data(_entries_env(4), np.zeros((4, 2)), np.eye(4))


class TestClusterPurity:
    def test_a_tight_group_labelled_as_one_cluster_is_pure(self):
        import numpy as np
        vectors = directions_with_strays()
        labels = np.array([0] * 20 + [1] * 20 + [2] * 20 + [-1] * 3)
        purities, dataset_purity = importer._cluster_purities(vectors, labels)
        assert purities == [1.0, 1.0, 1.0]
        assert dataset_purity == 1.0

    def test_a_group_split_between_two_labels_is_not(self):
        # Group 0 alternates between labels 0 and 3, so each half's nearest neighbours are as often in the other
        # half as in its own. Groups 1 and 2, labelled whole, are the control.
        import numpy as np
        vectors = directions_with_strays()
        labels = np.array([0, 3] * 10 + [1] * 20 + [2] * 20 + [-1] * 3)
        purities, dataset_purity = importer._cluster_purities(vectors, labels)
        assert purities[1] == purities[2] == 1.0, "the groups labelled whole should be pure"
        assert purities[0] < 0.7 and purities[3] < 0.7, f"a group split in two came out pure: {purities}"
        assert dataset_purity < 1.0

    def test_the_dataset_figure_weights_each_clustered_record_equally(self):
        # A mean over records, not over clusters: a large pure cluster outweighs a small mixed pair.
        import numpy as np
        vectors = directions_with_strays()
        labels = np.array([0, 3] * 10 + [1] * 20 + [2] * 20 + [-1] * 3)
        purities, dataset_purity = importer._cluster_purities(vectors, labels)
        by_record = np.mean([purities[0]] * 10 + [purities[3]] * 10 + [1.0] * 40)
        assert dataset_purity == pytest.approx(by_record)
        assert dataset_purity != pytest.approx(np.mean(purities)), "this fixture cannot tell the two means apart"

    def test_a_cluster_of_one_has_no_purity(self):
        import numpy as np
        vectors = directions_with_strays()
        labels = np.array([0] * 20 + [1] * 20 + [2] * 20 + [3, -1, -1])
        purities, _ = importer._cluster_purities(vectors, labels)
        assert purities[3] is None

    def test_with_no_cluster_there_is_nothing_to_measure(self):
        import numpy as np
        assert importer._cluster_purities(directions_with_strays(), np.full(63, -1)) == ([], None)


class TestLLMClustering:
    def test_a_runs_own_method_wins_over_the_configured_one(self, monkeypatch):
        from unpythonic import dyn
        monkeypatch.setattr(visualizer_config, "clustering_method", "hdbscan_2d")
        assert importer._configured_clustering_method() == "hdbscan_2d"
        with dyn.let(clustering_method_override="llm"):
            assert importer._configured_clustering_method() == "llm"
            assert "clusters" in [stage.name for stage in importer.llm_backed_stages()]

    def test_the_stage_list_can_describe_a_method_before_its_run(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clustering_method", "hdbscan_2d")
        assert "clusters" not in [stage.name for stage in importer.llm_backed_stages()]
        assert "clusters" in [stage.name for stage in importer.llm_backed_stages("llm")]

    def test_an_unknown_method_is_refused_before_the_run_starts(self):
        with pytest.raises(ValueError, match="kmeans"):
            importer.import_bibtex(None, "/out/never.pickle", "/in/never.bib", clustering_method="kmeans")

    def test_without_a_backend_the_llm_method_falls_back_to_agglomerative(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clustering_method", "llm")
        monkeypatch.setattr(importer, "llm_settings", None)
        assert importer._effective_clustering_method() == "agglomerative"
        monkeypatch.setattr(importer, "llm_settings", object())  # the control: with one, it is the LLM
        assert importer._effective_clustering_method() == "llm"

    def test_the_llm_method_names_its_keywords_after_the_themes(self, monkeypatch):
        monkeypatch.setattr(visualizer_config, "clustering_method", "llm")
        monkeypatch.setattr(importer, "llm_settings", object())
        assert importer._effective_keyword_method() == "llm grouping"

    def test_the_2d_and_agglomerative_step_refuses_the_llm_method(self, monkeypatch):
        import numpy as np
        monkeypatch.setattr(visualizer_config, "clustering_method", "llm")
        monkeypatch.setattr(importer, "llm_settings", object())
        with pytest.raises(ValueError, match="_cluster_with_llm"):
            importer._cluster_vis_data(_entries_env(4), np.zeros((4, 2)), np.eye(4))

    def test_the_llm_step_tags_each_entry_with_its_theme(self, monkeypatch):
        import numpy as np
        from raven.visualizer import llmclustering
        themes = [{"name": "A", "description": "", "placements": []}, {"name": "B", "description": "", "placements": []}]
        labels = np.array([0, 1, 0, -1])
        monkeypatch.setattr(llmclustering, "cluster", lambda settings, entries, maybe_aim=None: (labels, np.zeros((4, 2)), themes))
        monkeypatch.setattr(importer, "llm_settings", object())
        vis_data, got_labels, n_clusters, n_outliers, lowdim, got_themes = importer._cluster_with_llm(_entries_env(4))
        assert (n_clusters, n_outliers) == (2, 1) and got_themes is themes and lowdim.shape == (4, 2)
        assert [entry.cluster_id for entry in vis_data] == [0, 1, 0, -1]
        assert [entry.cluster_probability for entry in vis_data] == [1.0, 1.0, 1.0, 0.0]


class TestClustering:
    def test_the_highdim_pass_finds_the_clusters_that_are_there(self):
        _, n_clusters = importer._cluster_highdim_semantic_vectors(two_directions())
        assert n_clusters >= 2, "two groups pointing different ways should not come back as one cluster"

    def test_the_highdim_pass_returns_a_bounded_sample_per_cluster(self):
        # What comes back is training data for the dimension reduction, so it is stratified rather than
        # complete: up to `_MAX_REPRESENTATIVES_PER_CLUSTER` from each detected cluster. `max_n` does not
        # bound it — that bounds how many vectors are *fitted*.
        cap = importer._MAX_REPRESENTATIVES_PER_CLUSTER
        n_per_cluster = 40  # a literal, deliberately: sizing the fixture from `cap` would grow it with the
        assert cap < n_per_cluster, ("the cap now exceeds what this fixture supplies per cluster, so it "
                                     "cannot bite and this test asserts nothing -- raise `n_per_cluster`")
        all_vectors = two_directions(n_per_cluster=n_per_cluster)
        unique_vs, n_clusters = importer._cluster_highdim_semantic_vectors(all_vectors, max_n=10000)

        assert unique_vs.shape[1] == all_vectors.shape[1], "the vectors keep their dimensionality"
        assert len(unique_vs) <= cap * n_clusters
        # Every cluster holds more than the cap, so a run that returned everything is the thing to rule out.
        assert len(unique_vs) < len(all_vectors)

    def test_the_highdim_pass_fits_on_a_sample_when_the_dataset_is_large(self, caplog):
        # HDBSCAN runs out of memory somewhere around 50k vectors, so above `max_n` it sees a random subset.
        # The representative points still come from that subset, so `max_n` bounds them too.
        all_vectors = two_directions(n_per_cluster=100)
        with caplog.at_level("INFO"):
            unique_vs, _ = importer._cluster_highdim_semantic_vectors(all_vectors, max_n=120)
        assert any("Dataset is large" in record.message for record in caplog.records), \
            "the sampling branch was not taken, so this fixture says nothing about the cap"
        assert len(unique_vs) <= 120

    def test_the_sample_a_large_dataset_is_fitted_on_holds_distinct_entries(self):
        # The subset is drawn without replacement, so no entry is fitted twice. Drawing independently instead
        # spends part of the sample on duplicates -- roughly a tenth of a 10k-of-50k draw -- and the duplicates
        # reach the representative points, where they weight the dimension reduction's training set toward
        # whichever entries happened to be drawn more than once.
        #
        # Observable from outside because the fixture has no repeated rows of its own: a duplicate row in the
        # output can only have come from a repeated index.
        import numpy as np
        all_vectors = two_directions(n_per_cluster=100)
        unique_vs, _ = importer._cluster_highdim_semantic_vectors(all_vectors, max_n=150)
        assert len(np.unique(unique_vs, axis=0)) == len(unique_vs), "the same entry was picked more than once"

    def test_the_highdim_pass_refuses_a_dataset_too_small_for_any_cluster(self):
        # Documented behaviour: a bibliography of a handful of entries stops here -- the clusterer's
        # `min_cluster_size` is 5, so four entries cannot form one however they are arranged, and there is
        # too little to train a dimension reduction on. (Scattering points at random does *not* get here:
        # with `min_samples=1` and leaf selection, HDBSCAN finds structure in noise.)
        with pytest.raises(RuntimeError):
            importer._cluster_highdim_semantic_vectors(two_directions(n_per_cluster=2))

    def test_a_spread_out_dataset_with_no_cluster_trains_on_every_vector(self):
        # Large enough for a cluster, and none forms: mutually orthogonal vectors are all equally far apart.
        # A real case was a screened bibliography of forty records. The fitted vectors are then the training set.
        import numpy as np
        vectors = np.eye(12, 64)
        unique_vs, n_clusters = importer._cluster_highdim_semantic_vectors(vectors)
        assert n_clusters == 0
        assert np.array_equal(unique_vs, vectors)

    def test_the_tsne_map_keeps_each_group_among_its_own(self, monkeypatch):
        # Every entry's nearest neighbours on the map should come from its own direction. Two directions is the
        # smallest fixture where a map that had lost the structure would show it.
        import numpy as np
        from sklearn.neighbors import NearestNeighbors
        monkeypatch.setattr(importer.visualizer_config, "vis_method", "tsne")
        all_vectors = two_directions(n_per_cluster=40)
        group = np.repeat([0, 1], 40)
        lowdim = importer._reduce_dimension(None, None, all_vectors)
        assert lowdim.shape == (80, 2)
        _, idx = NearestNeighbors(n_neighbors=6).fit(lowdim).kneighbors(lowdim)
        agreement = (group[idx[:, 1:]] == group[:, None]).mean()
        assert agreement > 0.95, f"only {agreement:.2f} of each entry's map neighbours share its group"

    def test_the_tsne_map_is_fitted_on_every_entry(self, monkeypatch):
        # Fitting t-SNE on the seed pass's sample and placing the rest with `transform` lost most of the cluster
        # structure on a crowded corpus; the fit takes every entry, centered.
        monkeypatch.setattr(importer.visualizer_config, "vis_method", "tsne")
        fitted = []
        real_centered = importer._centered

        def recording_centered(vectors):
            fitted.append(len(vectors))
            return real_centered(vectors)

        monkeypatch.setattr(importer, "_centered", recording_centered)
        importer._reduce_dimension(None, None, two_directions(n_per_cluster=20))
        assert fitted == [40], "t-SNE was not fitted on every entry"

    def test_the_2d_pass_tags_each_entry_with_its_own_cluster(self):
        # The tagging walks `vis_data` and `labels` by the same index, so an off-by-one here would mislabel
        # every point in the dataset while looking perfectly healthy -- every entry still gets *a* cluster.
        from unpythonic.env import env

        lowdim = two_blobs(n_per_blob=40, dim=2)
        entries = [env(title=f"paper {i}", abstract="") for i in range(len(lowdim))]
        input_data = env(parsed_data_by_filename={"a.bib": entries})

        vis_data, labels, n_vis_clusters, n_vis_outliers = importer._cluster_vis_data(input_data, lowdim, None)

        assert vis_data == entries, "the concatenation should preserve order; the labels are indexed by it"
        assert len(labels) == len(lowdim)
        for entry, label in zip(vis_data, labels):
            assert entry.cluster_id == label
            assert 0.0 <= entry.cluster_probability <= 1.0
        # The two blobs are far apart, so the tags must actually separate them -- otherwise every assertion
        # above is satisfied by a run that put everything in one cluster.
        assert len({int(label) for label in labels} - {-1}) >= 2
        assert n_vis_clusters >= 2

    def test_the_2d_pass_counts_outliers_as_the_points_it_left_unclustered(self):
        import numpy as np

        lowdim = two_blobs(n_per_blob=40, dim=2)
        entries_env = _entries_env(len(lowdim))
        _, labels, _, n_vis_outliers = importer._cluster_vis_data(entries_env, lowdim, None)
        assert n_vis_outliers == int(np.sum(labels == -1))

    def test_the_2d_pass_concatenates_across_input_files_in_order(self):
        # A multi-file import is the normal case, and the 2D coordinates arrive as one array for the whole
        # dataset -- so the concatenation order here is what aligns entries to their points.
        from unpythonic.env import env

        lowdim = two_blobs(n_per_blob=40, dim=2)
        first = [env(title=f"first {i}", abstract="") for i in range(len(lowdim) // 2)]
        second = [env(title=f"second {i}", abstract="") for i in range(len(lowdim) // 2)]
        input_data = env(parsed_data_by_filename={"a.bib": first, "b.bib": second})

        vis_data, _, _, _ = importer._cluster_vis_data(input_data, lowdim, None)
        assert vis_data == first + second


def _entries_env(n):
    """An `input_data`-shaped namespace holding `n` blank entries in one file."""
    from unpythonic.env import env
    return env(parsed_data_by_filename={"a.bib": [env(title=f"paper {i}", abstract="") for i in range(n)]})


# ---------------------------------------------------------------------------
# The steps that need a model
#
# `mayberemote` with `allow_local=True` means these run whether or not raven-server is up: with a server
# they go over HTTP, without one they load the model in-process. Either way they need `raven.client.api`
# initialized first, and either way they are slow -- which is what the `ml` marker on this file is for.


@pytest.fixture(scope="module")
def initialized_api():
    """Initialize the client API, as every app does during its bootup, before any `mayberemote` call."""
    from raven.client import api
    from raven.client import config as client_config
    api.initialize(raven_server_url=client_config.raven_server_url,
                   maybe_network_retry=client_config.network_retry_batch,
                   raven_api_key_file=client_config.raven_api_key_file)


@pytest.fixture
def two_entry_input_data(tmp_path):
    """`_parse_input_files` output for two real entries, with its caches under `tmp_path`.

    The caches matter: both steps below write one beside each input file, keyed on the file's mtime. A
    fixture pointing at a repo path would leave those lying around and, worse, would let one test's cache
    answer another test's question.
    """
    from unpythonic.env import env
    path = tmp_path / "two_records.bib"
    path.write_text(TWO_RECORDS, encoding="utf-8")
    entries = [env(author="Alpha, Anna", bibtex_author="Alpha, Anna", year="2024",
                   title="Laser ablation of titanium alloys",
                   abstract="We study laser ablation thresholds for titanium alloys in Helsinki."),
               env(author="Beta, Bob", bibtex_author="Beta, Bob", year="2024",
                   title="A paper with no abstract at all",
                   abstract=None)]
    return env(parsed_data_by_filename={str(path): entries},
               n_entries_total=len(entries),
               resolved_filenames=[str(path)])


class TestTheStepsThatNeedAModel:
    def test_embedding_vectors_land_on_the_unit_hypersphere(self, initialized_api, two_entry_input_data):
        # The module documents this as a property callers may rely on -- it is what makes cosine similarity
        # the right comparison downstream, and what the high-dimensional clustering assumes.
        import numpy as np
        all_vectors = importer._get_highdim_semantic_vectors(two_entry_input_data)
        assert all_vectors.shape[0] == 2
        norms = np.linalg.norm(all_vectors, axis=1)
        # The tolerance is fp16-sized on purpose: the configured embedding device may use half precision, and
        # measured norms then sit a few times 1e-4 off unity. Tightening this to 1e-4 fails on a correct run.
        assert np.allclose(norms, 1.0, atol=1e-3), f"vectors are not unit-length: {norms}"

    def test_a_second_embedding_pass_reads_the_cache_rather_than_the_model(self, initialized_api, two_entry_input_data, caplog):
        # Caches are per input file so that adding a file to a dataset does not re-embed the ones already
        # done. On a real corpus this is the difference between seconds and an hour.
        first = importer._get_highdim_semantic_vectors(two_entry_input_data)
        # `caplog.records` holds the whole test, not just the block below. Where an earlier test has left the
        # importer's logger at INFO, the first pass's "Computing embeddings" is in there too.
        caplog.clear()
        with caplog.at_level("INFO"):
            second = importer._get_highdim_semantic_vectors(two_entry_input_data)

        import numpy as np
        assert np.allclose(first, second)
        assert not any("Computing embeddings" in record.message for record in caplog.records), \
            "the second pass recomputed the embeddings instead of reading its cache"

    def test_a_record_gained_since_the_cache_was_written_is_embedded(self, initialized_api, two_entry_input_data, caplog):
        """A file can yield more records without changing, when a parser repair recovers one. The cache is
        then current by mtime and short by a row, and must be recomputed rather than handed back."""
        from unpythonic.env import env
        first = importer._get_highdim_semantic_vectors(two_entry_input_data)
        entries = two_entry_input_data.parsed_data_by_filename[two_entry_input_data.resolved_filenames[0]]
        entries.append(env(author="Gamma, Gil", bibtex_author="Gamma, Gil", year="2024",
                           title="A record the parser used to refuse", abstract=""))
        caplog.clear()
        with caplog.at_level("INFO"):
            second = importer._get_highdim_semantic_vectors(two_entry_input_data)
        assert first.shape[0] == 2
        assert second.shape[0] == 3, "the cache was handed back for records it does not describe"
        assert any("Computing embeddings" in record.message for record in caplog.records)

    def test_keyword_extraction_fills_in_the_three_fields_the_dataset_needs(self, initialized_api, two_entry_input_data):
        all_keywords = importer._extract_keywords(two_entry_input_data)
        entries = two_entry_input_data.parsed_data_by_filename[two_entry_input_data.resolved_filenames[0]]

        assert isinstance(all_keywords, dict) and all_keywords, "the dataset-wide keyword counts should be populated"
        for entry in entries:
            assert isinstance(entry.keywords, dict)
            assert isinstance(entry.entities, set)
            assert isinstance(entry.vis_keywords, list)

        # The entry with an abstract has more to say than the one without; without this the assertions above
        # are satisfied by an extractor that returned empty containers for both.
        with_abstract, without_abstract = entries
        assert with_abstract.keywords, f"nothing was extracted from an abstract-bearing entry: {with_abstract.title}"
        assert len(with_abstract.keywords) > len(without_abstract.keywords)

    def test_keyword_extraction_leaves_one_set_of_phrase_candidates_per_record(self, initialized_api,
                                                                               two_entry_input_data):
        importer._extract_keywords(two_entry_input_data)
        entries = two_entry_input_data.parsed_data_by_filename[two_entry_input_data.resolved_filenames[0]]
        assert len(two_entry_input_data.keyphrases) == len(entries)
        with_abstract, without_abstract = two_entry_input_data.keyphrases
        assert with_abstract["phrases"], "no phrases were extracted from an abstract-bearing entry"
        assert len(with_abstract["phrases"]) > len(without_abstract["phrases"])

    def test_the_dataset_wide_keyword_counts_are_sorted_by_frequency(self, initialized_api, two_entry_input_data):
        all_keywords = importer._extract_keywords(two_entry_input_data)
        counts = list(all_keywords.values())
        assert counts == sorted(counts, reverse=True)

    def test_the_visualized_keywords_per_entry_are_capped(self, initialized_api, two_entry_input_data):
        # `vis_keywords` is what reaches the GUI, so its length is a display decision rather than an analysis
        # one. Named entities are added on top of the cap, so the bound is on the frequency-ranked part.
        max_vis_kw = 2
        importer._extract_keywords(two_entry_input_data, max_vis_kw=max_vis_kw)
        entries = two_entry_input_data.parsed_data_by_filename[two_entry_input_data.resolved_filenames[0]]
        for entry in entries:
            frequency_ranked = [kw for kw in entry.vis_keywords if kw not in entry.entities]
            assert len(frequency_ranked) <= max_vis_kw, f"{entry.title}: {entry.vis_keywords}"


# ---------------------------------------------------------------------------
# Summarization, against a live LLM backend
#
# What a mock cannot say: whether a real model, given Raven's own prompt, produces something the importer
# stores as a summary rather than tripping its failure sentinel. Shape only -- the model differs between
# machines and over time, so asserting on wording would be a test of the model.


@pytest.fixture
def live_llm(request, monkeypatch):
    """Give `importer` a real LLM connection, whatever its config said when it was imported.

    `importer` binds `llm_settings` in `_setup_llm_backend`, at the start of a run, and only when the config
    asks for cluster keywords or summaries -- so a test that waited for that would have to start a real
    import, on a machine configured for one, which is not the common case and would make it a test that
    rarely runs. It is built here instead, exactly as the module builds its own, and injected the way the
    fake-LLM tests inject theirs.

    Only the *connection* is built here. The LLM call itself belongs to `_summarize`, which makes it
    through `agent.turn` -- so this fixture must not make one of its own, or the test would be asserting
    against its own request rather than against the one the importer sends. Same gate as
    `raven/librarian/tests/test_live_backend.py`, and for the same reason: a skip has to name what was
    wrong, since a skip and a pass look alike.
    """
    from raven.librarian import agent
    from raven.librarian import config as librarian_config
    from raven.librarian import llmclient

    backend_url = request.config.getoption("--backend-url") or librarian_config.llm_backend_url
    if not llmclient.test_connection(backend_url, quiet=True):
        pytest.skip(f"no LLM backend answering at {backend_url} -- start one, or point this somewhere "
                    f"else with: pytest --backend-url http://host:port")
    settings = llmclient.setup(backend_url, quiet=True)
    status = llmclient.backend_status(settings)
    if status is not llmclient.backend_ready:
        pytest.skip(f"backend at {backend_url} is not ready: "
                    f"{llmclient.describe_backend_status(status, backend_url)}")

    monkeypatch.setattr(importer, "agent", agent, raising=False)
    monkeypatch.setattr(importer, "llmclient", llmclient, raising=False)
    monkeypatch.setattr(importer, "llm_settings", settings, raising=False)
    return settings


class TestSummarizationAgainstALiveLLMBackend:
    @pytest.mark.llm
    def test_an_abstract_is_summarized_and_a_missing_one_is_not(self, live_llm, two_entry_input_data, monkeypatch):
        monkeypatch.setattr(visualizer_config, "summarize", True)
        importer._summarize(two_entry_input_data)

        with_abstract, without_abstract = two_entry_input_data.parsed_data_by_filename[two_entry_input_data.resolved_filenames[0]]
        assert without_abstract.summary is None, "an entry with no abstract has nothing to summarize"
        # `None` here too would mean the model answered with the failure sentinel, which is the outcome worth
        # knowing about: the prompt no longer works on whatever model is loaded.
        assert isinstance(with_abstract.summary, str) and with_abstract.summary.strip(), \
            "the model returned no usable summary for an abstract; the prompt may no longer suit it"
