"""Unit tests for raven.visualizer.entry_renderer.

The rendering vocabulary the annotation tooltip and the info panel share, which is what makes pinning it
worth doing before either grows: a change to how items are grouped, ordered or truncated is a change to
both consumers at once, and neither of them is under test.

Nothing here needs DPG. `entry_renderer` deliberately stops at the data layer, so the whole module is
plain functions over a dataset -- which the fixtures below stand up as `env` records shaped the way
`plotter.load_dataset` builds them.
"""

import pytest

from unpythonic.env import env

from raven.visualizer import displaystate, entry_renderer
from raven.visualizer.app_state import app_state


def make_entry(title, cluster_id, **fields):
    """One record of `dataset.sorted_entries`, carrying the fields these tests sort or group by, shown under the
    importer's label as `raven.visualizer.displaystate.init` leaves it."""
    return env(title=title, cluster_id=cluster_id, current_label_id=cluster_id, **fields)


def make_dataset(entries, *, keywords_available=True, vis_keywords_by_cluster=None):
    """The slice of a Visualizer dataset that `entry_renderer` reads.

    `vis_keywords_by_cluster` is a list indexed by cluster ID, as the importer writes it -- which is
    what lets the misc-group test below say something: on a list, index -1 is the *last cluster's*
    keywords rather than a missing key, so a special case that failed to fire would return keywords
    instead of raising.
    """
    return env(sorted_entries=entries,
               file_content=env(keywords_available=keywords_available,
                                vis_keywords_by_cluster=vis_keywords_by_cluster or []))


@pytest.fixture
def two_clusters():
    """Six items in two clusters, deliberately neither alphabetical nor grouped in index order."""
    return make_dataset([make_entry("Zebras", 0),          # 0
                         make_entry("apples", 1),          # 1
                         make_entry("  Bananas ", 1),      # 2 -- leading/trailing space, capitalized
                         make_entry("mangoes", 0),         # 3
                         make_entry("Cherries", 1),        # 4
                         make_entry("Aardvarks", 0)],      # 5
                        vis_keywords_by_cluster=[["animals", "fauna"],
                                                 ["fruit"]])


# --------------------------------------------------------------------------------
# Grouping and ordering

class TestGroupingAndOrdering:
    def test_entries_are_grouped_by_year_when_asked(self):
        dataset = make_dataset([make_entry("b", 0, year="2021"), make_entry("a", 0, year="2022"),
                                make_entry("c", 1, year="2021"), make_entry("d", 1, year="[Year not specified]")])
        entries_by_group, formatter = entry_renderer.get_entries_for_selection([0, 1, 2, 3], dataset=dataset,
                                                                               grouping="year")
        assert {g: {i for i, _ in es} for g, es in entries_by_group.items()} == {2021: {0, 2}, 2022: {1}, -1: {3}}
        title, keywords, _content, _more = formatter(-1)
        assert (title, keywords) == ("No year", [])

    def test_entries_are_grouped_by_cluster(self, two_clusters):
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1, 2, 3, 4, 5], dataset=two_clusters)
        assert set(entries_by_cluster.keys()) == {0, 1}
        assert {data_idx for data_idx, _ in entries_by_cluster[0]} == {0, 3, 5}
        assert {data_idx for data_idx, _ in entries_by_cluster[1]} == {1, 2, 4}

    def test_only_the_selection_is_gathered(self, two_clusters):
        # Negative control for the test above: it selects everything, so it cannot tell "gathered the
        # selection" from "gathered the dataset".
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1], dataset=two_clusters)
        assert set(entries_by_cluster.keys()) == {0, 1}
        assert [data_idx for data_idx, _ in entries_by_cluster[0]] == [0]
        assert [data_idx for data_idx, _ in entries_by_cluster[1]] == [1]

    def test_entries_are_alphabetized_within_each_cluster(self, two_clusters):
        # Case-insensitively and ignoring surrounding whitespace, which is the point: a title arriving from
        # BibTeX as "  Bananas " must sort where a reader glancing down the list expects to find it, not
        # ahead of everything because a space sorts low.
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1, 2, 3, 4, 5], dataset=two_clusters)
        assert [entry.title for _, entry in entries_by_cluster[0]] == ["Aardvarks", "mangoes", "Zebras"]
        assert [entry.title for _, entry in entries_by_cluster[1]] == ["apples", "  Bananas ", "Cherries"]

    def test_entries_are_in_reference_list_order_within_each_cluster(self):
        # Each pair differs in only one field, the others being chosen to sort the opposite way, so each
        # assertion can only pass if that field outranks the ones after it.
        dataset = make_dataset([make_entry("Aardvarks", 0, author="Sipos et al.", year="2008"),
                                make_entry("Zebras", 0, author="Gale et al.", year="2015"),
                                make_entry("Aardvarks", 0, author="Gale et al.", year="2019"),
                                make_entry("Bananas", 0, author="gale et al.", year="2015")])
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1, 2, 3], dataset=dataset)
        assert [(entry.author, entry.year, entry.title) for _, entry in entries_by_cluster[0]] == [
            ("gale et al.", "2015", "Bananas"),
            ("Gale et al.", "2015", "Zebras"),
            ("Gale et al.", "2019", "Aardvarks"),
            ("Sipos et al.", "2008", "Aardvarks")]

    def test_a_record_with_no_authors_sorts_by_its_title_in_their_place(self):
        # Blank-first would put it ahead of everyone; it belongs between Gale and Sipos, at "M".
        dataset = make_dataset([make_entry("Sustainability in schools", 0, author="Sipos et al.", year="2008"),
                                make_entry("Mapping health education", 0, author="", year="2020"),
                                make_entry("Four impediments", 0, author="Gale et al.", year="2015")])
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1, 2], dataset=dataset)
        assert [entry.title for _, entry in entries_by_cluster[0]] == [
            "Four impediments", "Mapping health education", "Sustainability in schools"]

    def test_an_accented_letter_sorts_with_its_base_letter(self):
        # Compared code point by code point, "á" sorts after every ASCII letter, which put Sá after Sipos.
        dataset = make_dataset([make_entry("B", 0, author="Sipos et al.", year="2008"),
                                make_entry("A", 0, author="Sá et al.", year="2022")])
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1], dataset=dataset)
        assert [entry.author for _, entry in entries_by_cluster[0]] == ["Sá et al.", "Sipos et al."]

    def test_an_undated_work_follows_the_dated_ones_by_the_same_authors(self):
        dataset = make_dataset([make_entry("Aardvarks", 0, author="Gale et al.", year=""),
                                make_entry("Zebras", 0, author="Gale et al.", year="2015")])
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1], dataset=dataset)
        assert [entry.year for _, entry in entries_by_cluster[0]] == ["2015", ""]

    def test_a_record_blank_but_for_its_abstract_sorts_by_the_abstract(self):
        dataset = make_dataset([make_entry("", 0, author="", year="", abstract="Zoonoses in the curriculum."),
                                make_entry("", 0, author="", year="", abstract="Active learning strategies."),
                                make_entry("Mapping", 0, author="Gale et al.", year="2015", abstract="")])
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1, 2], dataset=dataset)
        assert [entry.abstract or entry.author for _, entry in entries_by_cluster[0]] == [
            "Active learning strategies.", "Gale et al.", "Zoonoses in the curriculum."]

    def test_records_identical_in_every_field_keep_a_fixed_order(self):
        # The last tie-break: without it, two such records could swap places between two rebuilds.
        twins = [make_entry("Same", 0, author="Gale", year="2015", data_idx=i) for i in (7, 3)]
        assert sorted(twins, key=entry_renderer.reference_order) == [twins[1], twins[0]]

    def test_sort_key_selects_the_order_within_the_cluster(self):
        dataset = make_dataset([make_entry("Zebras", 0, author="Ahlberg", year="1999"),
                                make_entry("Aardvarks", 0, author="Zimmerman", year="2024")])
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0, 1], sort_key=lambda entry: entry.title,
                                                                         dataset=dataset)
        # The default order would put Ahlberg's "Zebras" first, so this says the key was honored rather
        # than that some ordering happened.
        assert [entry.title for _, entry in entries_by_cluster[0]] == ["Aardvarks", "Zebras"]
        default, _ = entry_renderer.get_entries_for_selection([0, 1], dataset=dataset)
        assert [entry.title for _, entry in default[0]] == ["Zebras", "Aardvarks"]

    def test_an_empty_selection_gathers_nothing_and_does_not_divide_by_zero(self, two_clusters):
        # `max_n` is shared out over the clusters present, so an empty selection is the case where that
        # division has no denominator.
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([], max_n=10, dataset=two_clusters)
        assert not entries_by_cluster

    def test_the_dataset_defaults_to_the_live_one(self, two_clusters, monkeypatch):
        # Callers on the main thread omit `dataset`; only background workers capture a snapshot to pass in.
        monkeypatch.setattr(app_state, "dataset", two_clusters, raising=False)
        entries_by_cluster, _ = entry_renderer.get_entries_for_selection([0])
        assert [entry.title for _, entry in entries_by_cluster[0]] == ["Zebras"]


# --------------------------------------------------------------------------------
# Cluster annotations

class TestClusterAnnotations:
    def test_a_cluster_is_annotated_with_its_number_and_keywords(self, two_clusters):
        _, formatter = entry_renderer.get_entries_for_selection([0, 1], max_n=10, dataset=two_clusters)
        cluster_title, cluster_keywords, _, _ = formatter(0)
        assert cluster_title == "#0"
        assert cluster_keywords == [(None, "[animals, fauna]")]

    def test_the_misc_group_is_named_rather_than_numbered(self):
        # Cluster -1 collects the outliers, which have no keywords in common by construction. The dataset
        # here *does* have keywords available and a list filed under -1, so this says the misc group is
        # special-cased rather than that there was nothing to show.
        dataset = make_dataset([make_entry("Odd one out", -1)],
                               vis_keywords_by_cluster=[["should", "not", "appear"]])
        _, formatter = entry_renderer.get_entries_for_selection([0], max_n=10, dataset=dataset)
        cluster_title, cluster_keywords, _, _ = formatter(-1)
        assert cluster_title == "Misc"
        assert cluster_keywords == []

    def test_a_dataset_imported_without_keyword_extraction_still_annotates_its_clusters(self):
        # Keyword extraction is a config switch at import time, so a dataset can legitimately have none.
        dataset = make_dataset([make_entry("Zebras", 0)], keywords_available=False)
        _, formatter = entry_renderer.get_entries_for_selection([0], max_n=10, dataset=dataset)
        cluster_title, cluster_keywords, _, _ = formatter(0)
        assert cluster_title == "#0"
        assert cluster_keywords == []


class TestSelectionHeading:
    def test_misc_is_named_rather_than_counted(self):
        assert entry_renderer.format_selection_heading(1274, list(range(68)) + [-1]) == "[1274 items total in 68 clusters + Misc]"

    def test_without_misc_only_clusters_are_counted(self):
        """Control: with no Misc in the selection, the count is the whole story."""
        assert entry_renderer.format_selection_heading(5, [3, 4]) == "[5 items total in 2 clusters]"

    def test_misc_alone(self):
        assert entry_renderer.format_selection_heading(1, [-1]) == "[1 item total in Misc]"

    def test_by_year_the_groups_are_years(self):
        assert (entry_renderer.format_selection_heading(40, [2021, 2022, -1], grouping="year") ==
                "[40 items total in 2 years + No year]")

    def test_one_cluster_and_misc(self):
        assert entry_renderer.format_selection_heading(3, [7, -1]) == "[3 items total in 1 cluster + Misc]"


class TestThemesAndQuoted:
    """Where a dataset has both the LLM's keywords and the phrases, a cluster shows both, on two lines."""

    @staticmethod
    def content(**fields):
        return env(vis_keywords_by_cluster=[["label term"]] * 8, **fields)

    def test_both_lists_give_two_lines(self):
        fc = self.content(cluster_llm_keywords=[["existential risk", "AI safety"]],
                          cluster_keyword_lists=[[("intelligence", 0.5), ("consciousness", 0.3)]])
        assert entry_renderer.format_cluster_keywords(fc, 0) == [("Themes", "existential risk, AI safety"),
                                                                 ("Quoted", "intelligence, consciousness")]

    def test_a_term_repeating_a_theme_is_left_out_but_a_longer_one_containing_it_is_not(self):
        fc = self.content(cluster_llm_keywords=[["intelligence"]],
                          cluster_keyword_lists=[[("Intelligence", 0.6), ("artificial general intelligence", 0.4)]])
        assert entry_renderer.format_cluster_keywords(fc, 0) == [("Themes", "intelligence"),
                                                                 ("Quoted", "artificial general intelligence")]

    def test_a_line_shows_at_most_n(self):
        fc = self.content(cluster_llm_keywords=[[f"theme {i}" for i in range(15)]],
                          cluster_keyword_lists=[[(f"term {i}", 0.1) for i in range(30)]])
        (_, themes), (_, terms) = entry_renderer.format_cluster_keywords(fc, 0)
        assert len(themes.split(", ")) == 6 and len(terms.split(", ")) == 6

    def test_a_theme_most_clusters_share_is_left_out(self):
        llm = [["large language models", f"topic {i}"] for i in range(8)]
        fc = self.content(cluster_llm_keywords=llm, cluster_keyword_lists=[[("phrase", 0.5)]] * 8)
        assert entry_renderer.format_cluster_keywords(fc, 3)[0] == ("Themes", "topic 3")

    def test_no_terms_line_when_every_phrase_repeats_a_theme(self):
        fc = self.content(cluster_llm_keywords=[["titanium", "thin films"]],
                          cluster_keyword_lists=[[("titanium", 0.5), ("thin film", 0.4)]])
        assert entry_renderer.format_cluster_keywords(fc, 0) == [("Themes", "titanium, thin films")]

    def test_themes_only_gives_the_one_line(self):
        fc = self.content(cluster_llm_keywords=[["existential risk"]], cluster_keyword_lists=[[("intelligence", 0.5)]])
        assert entry_renderer.format_cluster_keywords(fc, 0, themes_only=True) == [("Themes", "existential risk")]

    def test_without_the_phrases_the_label_shows_as_before(self):
        """Control: a dataset with the LLM's keywords alone, as `"llm"` without the evidence writes."""
        fc = self.content(cluster_llm_keywords=[["existential risk"]], cluster_keyword_lists=None)
        assert entry_renderer.format_cluster_keywords(fc, 0) == [(None, "[label term]")]

    def test_an_older_dataset_shows_its_label(self):
        assert entry_renderer.format_cluster_keywords(self.content(), 0) == [(None, "[label term]")]

    def test_a_cluster_the_llm_found_no_theme_in_shows_its_phrases(self):
        fc = self.content(cluster_llm_keywords=[["<unknown topic>"]], cluster_keyword_lists=[[("intelligence", 0.5)]])
        assert entry_renderer.format_cluster_keywords(fc, 0) == [("Quoted", "intelligence")]

    def test_no_theme_and_no_phrases_shows_no_line(self):
        """Control for the test above: with neither list, the heading stands alone rather than "[<unknown topic>]"."""
        fc = self.content(cluster_llm_keywords=[["<unknown topic>"]], cluster_keyword_lists=[[]])
        assert entry_renderer.format_cluster_keywords(fc, 0) == []

    def test_themes_without_phrases_show_the_themes(self):
        fc = self.content(cluster_llm_keywords=[["existential risk"]], cluster_keyword_lists=[[]])
        assert entry_renderer.format_cluster_keywords(fc, 0) == [("Themes", "existential risk")]

    def test_a_crowded_tooltip_shows_the_quoted_line_of_a_cluster_without_themes(self):
        fc = self.content(cluster_llm_keywords=[["<unknown topic>"]], cluster_keyword_lists=[[("intelligence", 0.5)]])
        assert entry_renderer.format_cluster_keywords(fc, 0, themes_only=True) == [("Quoted", "intelligence")]

    def test_a_dataset_with_one_list_shows_its_label(self):
        """Control for the tests above: the two lines are for a dataset carrying both lists."""
        fc = self.content(cluster_keyword_lists=[[("intelligence", 0.5)]])
        assert entry_renderer.format_cluster_keywords(fc, 0) == [(None, "[label term]")]

    def test_a_report_puts_the_lines_on_one(self):
        assert entry_renderer.format_keyword_lines([("Themes", "a, b"), ("Quoted", "c")]) == "Themes: a, b; Quoted: c"
        assert entry_renderer.format_keyword_lines([(None, "[a, b]")]) == "[a, b]"


# --------------------------------------------------------------------------------
# The `max_n` budget

def cluster_of(n):
    """A dataset of `n` items in one cluster, titled so that alphabetical order is index order."""
    return make_dataset([make_entry(f"Item {i:02d}", 0) for i in range(n)],
                        keywords_available=False)  # these tests are about the budget, not the annotation


class TestYearKeywords:
    """A year's keywords, where the dataset was imported with them, show as a cluster's do."""

    @staticmethod
    def content(**year_fields):
        return env(vis_keywords_by_cluster=[["cluster term"]],
                   cluster_llm_keywords=[["a cluster theme"]], cluster_keyword_lists=[[("cluster phrase", 0.5)]],
                   year_keywords=dict(years=[2021, 2023], **year_fields))

    def test_a_year_shows_its_themes_and_quoted_phrases(self):
        fc = self.content(keywords=[["k"], ["k"]], llm_keywords=[["early theme"], ["chatbots", "ChatGPT"]],
                          keyword_lists=[[("survey", 0.4)], [("student", 0.5)]])
        lines = entry_renderer.format_group_keywords(fc, displaystate.YEAR, 2023)
        assert lines == [("Themes", "chatbots, ChatGPT"), ("Quoted", "student")]
        # control: the same dataset's cluster still reads the cluster fields
        assert entry_renderer.format_group_keywords(fc, displaystate.CLUSTER, 0)[0] == ("Themes", "a cluster theme")

    def test_a_year_with_no_keywords_and_a_dataset_without_them_show_nothing(self):
        fc = self.content(keywords=[["k"], ["k"]], llm_keywords=[["x"], ["y"]], keyword_lists=[[], []])
        assert entry_renderer.format_group_keywords(fc, displaystate.YEAR, 2022) == []  # a year not among them
        older = env(vis_keywords_by_cluster=[["cluster term"]])
        assert entry_renderer.format_group_keywords(older, displaystate.YEAR, 2023) == []

    def test_a_year_shows_twice_the_themes_a_cluster_does(self):
        themes = [[f"theme {i} of year {y}" for i in range(15)] for y in (2021, 2023)]
        fc = self.content(keywords=[["k"], ["k"]], llm_keywords=themes, keyword_lists=[[], []])
        fc.cluster_llm_keywords = [[f"cluster theme {i}" for i in range(15)]]
        year_line = dict(entry_renderer.format_group_keywords(fc, displaystate.YEAR, 2023))["Themes"]
        cluster_line = dict(entry_renderer.format_group_keywords(fc, displaystate.CLUSTER, 0))["Themes"]
        assert len(year_line.split(", ")) == 12 and len(cluster_line.split(", ")) == 6

    def test_a_year_s_quoted_line_is_its_salient_phrases_where_the_dataset_has_them(self):
        fc = self.content(keywords=[["k"], ["k"]], llm_keywords=[["x"], ["chatbots"]],
                          keyword_lists=[[("model", 0.9)], [("model", 0.9), ("student", 0.5)]],
                          salient=[[], [("ChatGPT", 2.6), ("GPT-4", 3.5)]])
        lines = dict(entry_renderer.format_group_keywords(fc, displaystate.YEAR, 2023))
        assert lines["Quoted"] == "ChatGPT, GPT-4"
        # control: the year with no salient phrase shows no Quoted line, rather than falling back to its commonest
        assert "Quoted" not in dict(entry_renderer.format_group_keywords(fc, displaystate.YEAR, 2021))

    def test_a_phrases_only_dataset_shows_the_year_s_label(self):
        fc = self.content(keywords=[["survey"], ["chatbot", "student"]], llm_keywords=None, keyword_lists=None)
        assert entry_renderer.format_group_keywords(fc, displaystate.YEAR, 2023) == [(None, "[chatbot, student]")]


class TestTheMaxNBudget:
    def test_a_selection_that_fits_the_budget_is_shown_whole(self):
        dataset = cluster_of(3)
        _, formatter = entry_renderer.get_entries_for_selection(range(3), max_n=5, dataset=dataset)
        _, _, cluster_content, more = formatter(0)
        assert len(cluster_content) == 3
        assert more == ""

    def test_going_one_or_two_over_the_budget_is_tolerated_rather_than_cut(self):
        # Cutting two entries to save two lines reads as pedantic, and the "...N more..." line costs one of
        # them back. So the limit is soft by up to two entries.
        dataset = cluster_of(5)
        _, formatter = entry_renderer.get_entries_for_selection(range(5), max_n=3, dataset=dataset)
        _, _, cluster_content, more = formatter(0)
        assert len(cluster_content) == 5, "two entries over the limit should still be shown in full"
        assert more == ""

    def test_going_three_or_more_over_the_budget_cuts_at_the_limit(self):
        # One more entry than the case above, and the tolerance stops applying: cut, and say how many were
        # hidden. The pair is what pins where the threshold sits.
        dataset = cluster_of(6)
        _, formatter = entry_renderer.get_entries_for_selection(range(6), max_n=3, dataset=dataset)
        _, _, cluster_content, more = formatter(0)
        assert [entry.title for _, entry in cluster_content] == ["Item 00", "Item 01", "Item 02"]
        assert more == "[...3 more entries in #0...]"

    def test_every_cluster_gets_at_least_one_entry_however_small_the_budget(self):
        # The budget is shared out per cluster, rounding up, so a selection spanning more clusters than the
        # budget has entries still shows what it found in each -- a cluster silently missing from the panel
        # would read as "no items here", which is a different statement from "too many to list".
        dataset = make_dataset([make_entry(f"Item {i:02d}", cluster_id)
                                for cluster_id in range(3)
                                for i in range(4)],
                               keywords_available=False)
        entries_by_cluster, formatter = entry_renderer.get_entries_for_selection(range(12), max_n=2, dataset=dataset)
        assert set(entries_by_cluster.keys()) == {0, 1, 2}
        for cluster_id in (0, 1, 2):
            _, _, cluster_content, more = formatter(cluster_id)
            assert len(cluster_content) == 1
            assert more == f"[...3 more entries in #{cluster_id}...]"

    def test_no_budget_means_no_limit(self):
        # `max_n=None` is the documented default, and the only caller of it is whoever wants the whole
        # selection. It used to raise `UnboundLocalError` from the formatter, the "how many more" text
        # being computed only on the truncating path.
        dataset = cluster_of(50)
        _, formatter = entry_renderer.get_entries_for_selection(range(50), dataset=dataset)
        _, _, cluster_content, more = formatter(0)
        assert len(cluster_content) == 50
        assert more == ""


# --------------------------------------------------------------------------------
# Cluster ID ordering

class TestClusterIDOrdering:
    def test_cluster_ids_sort_ascending_with_misc_last(self):
        assert entry_renderer.order_cluster_ids([3, -1, 0, 12]) == [0, 3, 12, -1]

    def test_cluster_ids_are_deduplicated(self):
        assert entry_renderer.order_cluster_ids([2, 0, 2, 0]) == [0, 2]

    def test_ordering_cluster_ids_without_a_misc_group_leaves_the_tail_alone(self):
        # Negative control: the rule moves -1 specifically, rather than rotating the list.
        assert entry_renderer.order_cluster_ids([2, 0, 1]) == [0, 1, 2]

    def test_an_empty_cluster_id_list_stays_empty(self):
        assert entry_renderer.order_cluster_ids([]) == []

    def test_the_misc_group_alone_is_still_the_misc_group(self):
        assert entry_renderer.order_cluster_ids([-1]) == [-1]


# --------------------------------------------------------------------------------
# Cluster purity, in words

class TestPurityReadouts:
    def test_the_dataset_purity_is_a_short_readout_with_a_percentage(self):
        assert entry_renderer.format_dataset_purity(env(dataset_purity=0.583)) == "Cluster purity: 58% on average"

    def test_a_dataset_imported_before_purity_was_measured_has_no_readout(self):
        # The field is absent from the file altogether, not `None`.
        assert entry_renderer.format_dataset_purity(env(labels=[])) is None

    def test_a_dataset_with_no_clusters_has_no_readout(self):
        assert entry_renderer.format_dataset_purity(env(dataset_purity=None)) is None

    def test_each_cluster_reads_its_own_purity(self):
        file_content = env(cluster_purities=[0.62, 0.35])
        assert entry_renderer.format_cluster_purity(file_content, 0) == "purity 62%"
        assert entry_renderer.format_cluster_purity(file_content, 1) == "purity 35%"

    def test_misc_and_undefined_clusters_show_nothing(self):
        file_content = env(cluster_purities=[0.62, None])
        assert entry_renderer.format_cluster_purity(file_content, -1) is None
        assert entry_renderer.format_cluster_purity(file_content, 1) is None
        assert entry_renderer.format_cluster_purity(env(labels=[]), 0) is None


class TestYearPrefix:
    def test_a_year_shows_in_parentheses(self):
        assert entry_renderer.format_year_prefix(env(year="2022")) == "(2022)"

    def test_no_year_shows_nothing(self):
        """Control for the test above: the importer's placeholder is no year."""
        assert entry_renderer.format_year_prefix(env(year="[Year not specified]")) is None
        assert entry_renderer.format_year_prefix(env()) is None


class TestGroupTitle:
    def test_a_cluster_is_numbered_and_misc_named(self):
        assert entry_renderer.format_group_title(42, "cluster") == "#42"
        assert entry_renderer.format_group_title(-1, "cluster") == "Misc"

    def test_a_year_is_its_number_and_no_year_named(self):
        assert entry_renderer.format_group_title(2022, "year") == "2022"
        assert entry_renderer.format_group_title(-1, "year") == "No year"


def test_clusters_can_be_listed_in_a_ranked_order_with_misc_last():
    assert entry_renderer.order_cluster_ids([3, -1, 0, 7], maybe_ranking=[7, 0, 3]) == [7, 0, 3, -1]
    assert entry_renderer.order_cluster_ids([3, -1, 0, 7]) == [0, 3, 7, -1], "without a ranking, by number"
