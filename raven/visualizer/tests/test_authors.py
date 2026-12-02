"""Unit tests for raven.visualizer.authors: who is who across the records, and which author's group each record is in."""

import pytest

pytest.importorskip("bibtexparser", reason="bibtexparser not installed")

from bibtexparser.middlewares.names import NameParts  # noqa: E402 -- after importorskip by design
from unpythonic.env import env  # noqa: E402 -- ditto

from raven.visualizer import authors, search  # noqa: E402 -- ditto


def record(*names):
    """A record by `names`, each "Given Names Surname", read as the importer reads them."""
    entry = env(title="t", author="x", year="2021",
                bibtex_author=[NameParts(first=name.split()[:-1], von=[], last=[name.split()[-1]], jr=[])
                               for name in names])
    search.prepare_authors(entry)
    return entry


def find(entries, *, max_authors=100, min_papers=2):
    return authors.find_prolific(entries, max_authors=max_authors, min_papers=min_papers)


class TestIdentity:
    def test_initials_are_the_one_full_name_that_fits_them(self):
        entries = [record("Joan Quinn Bloggs"), record("J. Q. Bloggs")]
        prolific = find(entries)
        assert prolific.names == ["Joan Quinn Bloggs"] and prolific.counts == [2]

    def test_initials_two_full_names_fit_stay_an_author_of_their_own(self):
        entries = [record("Joan Bloggs"), record("Jack Bloggs"), record("J. Bloggs"), record("J. Bloggs")]
        prolific = find(entries)
        assert prolific.names == ["J. Bloggs"], "neither Joan nor Jack has two papers; the initials, ambiguous, do"

    def test_a_placeholder_is_no_author(self):
        entries = [record("Unknown"), record("Unknown"), record("Unknown")]
        assert find(entries).names == []
        assert [entry.author_group for entry in entries] == [authors.OTHERS] * 3


class TestGroups:
    def test_an_author_on_fewer_records_than_the_minimum_is_not_a_group(self):
        entries = [record("Ada Aaltonen"), record("Ada Aaltonen"), record("Bo Berg")]
        assert find(entries).names == ["Ada Aaltonen"]
        assert [entry.author_group for entry in entries] == [0, 0, authors.OTHERS]

    def test_at_most_the_maximum_most_prolific(self):
        entries = [record("Ada Aaltonen")] * 3 + [record("Bo Berg")] * 2 + [record("Cy Castro")] * 2
        assert find(entries, max_authors=2).names == ["Ada Aaltonen", "Bo Berg"], "a tie goes by name"

    def test_a_record_by_two_goes_to_the_more_prolific(self):
        entries = [record("Ada Aaltonen")] * 2 + [record("Bo Berg", "Ada Aaltonen")] + [record("Bo Berg")] * 3
        prolific = find(entries)
        assert prolific.names[0] == "Bo Berg", "four papers to Aaltonen's three"
        assert entries[2].author_group == 0, "their joint paper is in Berg's group"

    def test_by_name_orders_by_surname(self):
        entries = [record("Cy Castro")] * 3 + [record("Ada Aaltonen")] * 2 + [record("Bo Berg")] * 2
        prolific = find(entries)
        assert [prolific.names[group] for group in prolific.by_name] == ["Ada Aaltonen", "Bo Berg", "Cy Castro"]
        assert prolific.names == ["Cy Castro", "Ada Aaltonen", "Bo Berg"], "control: by papers, most prolific first"

    def test_a_byline_marks_the_author_whose_group_a_record_is_in(self):
        from raven.visualizer import displaystate
        entries = [record("Ada Aaltonen", "Bo Berg", "Dee Dahl", "Cy Castro")] + [record("Cy Castro")] * 2
        find(entries)
        assert entries[0].author_group_index == 3
        assert search.group_author(entries[0], displaystate.AUTHORS_BY_PAPERS) == 3
        text, highlighted = search.format_byline(entries[0], {}, maybe_group_author=3)
        assert text == "A. Aaltonen, …, C. Castro (2021)" and highlighted == [], "shown, and not as a search match"
        parts = search.byline_parts(entries[0], {}, maybe_group_author=3)
        assert [part.text for part in parts if part.group] == ["C. Castro"]
        assert search.group_author(entries[0], displaystate.CLUSTER) is None, "control: grouped by cluster, none"

    def test_the_name_shown_is_the_commonest_with_the_given_names_written_out(self):
        entries = [record("J. Q. Bloggs")] * 3 + [record("Joan Quinn Bloggs")]
        assert find(entries).names == ["Joan Quinn Bloggs"]


class TestShownOrder:
    def test_by_papers_the_author_of_most_of_what_is_shown_comes_first(self):
        from raven.visualizer import colorscale, displaystate
        ds = env(prolific_authors=authors.ProlificAuthors(names=["Ada", "Bo", "Cy"], counts=[9, 5, 3],
                                                           surnames=["a", "b", "c"], by_name=[0, 1, 2]))
        assert colorscale.maybe_ranking(ds, displaystate.AUTHORS_BY_PAPERS) == [0, 1, 2], "control: the global order"
        assert colorscale.maybe_ranking(ds, displaystate.AUTHORS_BY_PAPERS, shown_counts={0: 1, 1: 4, 2: 4}) == [1, 2, 0]
        assert colorscale.maybe_ranking(ds, displaystate.AUTHORS_BY_NAME, shown_counts={0: 1, 1: 4}) == [0, 1, 2], \
            "by name, the counts do not matter"



class TestFocus:
    def test_focus_is_the_mean_similarity_of_every_two_papers(self):
        import numpy as np
        prolific = authors.ProlificAuthors(names=["A", "B", "C"], counts=[2, 3, 1], surnames=["a", "b", "c"],
                                           by_name=[0, 1, 2], papers=[[0, 1], [2, 3, 4], [5]])
        vectors = np.array([[1, 0], [1, 0],            # A: two papers on one topic
                            [1, 0], [0, 1], [-1, 0],   # B: three spread out
                            [1, 1]], dtype=np.float32)
        focus = authors.focus(prolific, vectors)
        assert focus[0] == pytest.approx(1.0)
        assert focus[1] == pytest.approx((0 - 1 + 0) / 3), "the pairs: (1,0)·(0,1), (1,0)·(-1,0), (0,1)·(-1,0)"
        assert focus[2] is None, "one paper has no pair"

    def test_find_prolific_lists_every_paper_of_an_author_not_only_their_group(self):
        entries = [record("Ada Aaltonen")] * 2 + [record("Bo Berg", "Ada Aaltonen")] + [record("Bo Berg")] * 3
        prolific = find(entries)
        assert prolific.names == ["Bo Berg", "Ada Aaltonen"]
        assert prolific.papers[1] == [0, 1, 2], "the joint paper is in Berg's group, and still Aaltonen's paper"


class TestConcentration:
    def test_the_gini_coefficient_of_papers_per_author(self):
        # Two authors on one paper each and two on three each: G = 0.25, the README's example.
        entries = [record("Ada Aaltonen")] + [record("Bo Berg")] + [record("Cy Castro", "Dee Dahl")] * 3
        c = authors.concentration(entries)
        assert c.authors == 4 and c.single_share == 0.5
        assert c.gini == pytest.approx(0.25)
        even = authors.concentration([record("Ada Aaltonen", "Bo Berg")] * 3)
        assert even.gini == pytest.approx(0.0), "control: every author on as many papers"

    def test_no_authors_no_concentration(self):
        assert authors.concentration([record()]) is None

    def test_the_readout(self):
        c = authors.Concentration(authors=3767, single_share=0.886, gini=0.1234)
        assert authors.format_concentration(c) == "3,767 authors, 89% with one paper, Gini 0.12"
        assert authors.format_concentration(c, short=True) == "3,767 authors, 89% w/ one paper, Gini 0.12"
        assert authors.format_concentration(None) is None
