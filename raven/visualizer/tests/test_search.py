"""Unit tests for raven.visualizer.search.

`find_matches` is the whole reason this module exists apart from `app.py`: what the Visualizer counts as
a match, stated without a GUI. The rest of the module reports the answer -- the plotter's highlight
series, the header that doubles as a match counter, the colour of the field -- and is exercised here
against a recording stand-in, since those are commands rather than measurements.

The matching *rule* is `common_utils.make_search_matcher`, and is tested where it lives. What is tested
here is what this package does with it: which field it looks in, what it hands back, and that a query
matching nothing is distinguishable from no query at all.
"""

import numpy as np

import pytest

search = pytest.importorskip("raven.visualizer.search")

from unpythonic import unbox  # noqa: E402 -- after importorskip by design
from unpythonic.env import env  # noqa: E402 -- ditto

from raven.common import utils as common_utils  # noqa: E402 -- ditto
from raven.visualizer import displaystate  # noqa: E402 -- ditto
from raven.visualizer.app_state import app_state  # noqa: E402 -- ditto

SEARCH_FIELD = "search_field"  # tag
HEADER = "search_header_text"  # tag
RESULTS_SERIES = "my_search_results_scatter_series"  # tag
FIELD_COLOR = "search_field_text_color"  # tag


class RecordingDPG:
    """Stands in for `dearpygui.dearpygui`: holds the search field's text, records everything set."""

    def __init__(self, real_dpg):
        self._real_dpg = real_dpg
        self.values = {}

    def __getattr__(self, name):
        return getattr(self._real_dpg, name)

    def get_value(self, tag):
        return self.values.get(tag, "")

    def set_value(self, tag, value):
        self.values[tag] = value


def make_entry(title):
    """One entry, with the normalized title the scan actually looks at."""
    return env(title=title, normalized_title=common_utils.normalize_search_string(title.strip()),
               visibility=displaystate.SHOWN)


TITLES = ["Photocatalytic degradation of methanol",
          "Laser ablation of steel",
          "A study of CO₂ capture",
          "Catalysis without photons"]


@pytest.fixture
def dataset():
    return env(sorted_entries=[make_entry(title) for title in TITLES],
               sorted_lowdim_data=np.array([[float(i), float(10 * i)] for i in range(len(TITLES))]))


@pytest.fixture
def gui(monkeypatch, dataset):
    fake_dpg = RecordingDPG(search.dpg)
    monkeypatch.setattr(search, "dpg", fake_dpg)
    monkeypatch.setattr(app_state, "dataset", dataset, raising=False)
    monkeypatch.setattr(app_state, "grayed_selectable", False, raising=False)
    monkeypatch.setattr(app_state, "update_info_panel", lambda **kwargs: None, raising=False)
    monkeypatch.setattr(app_state, "update_mouse_hover", lambda **kwargs: None, raising=False)
    return env(dpg=fake_dpg, dataset=dataset)


def titles_matching(dataset, query):
    return [dataset.sorted_entries[i].title for i in search.find_matches(dataset, query)]


# --------------------------------------------------------------------------------
# What counts as a match
#
# The help card's "How search works" section (`app.render_help_extras`) states these same rules to users,
# in prose, with worked examples. If a test here has to change, that text is now wrong and nothing will
# say so -- these tests are what makes a rule change visible, so this is where the reminder belongs.

class TestWhatCountsAsAMatch:
    def test_a_fragment_matches_anywhere_in_the_title(self, dataset):
        # Incremental fragment search: "cat" finds "photocatalytic", which is the point of not tokenizing.
        assert titles_matching(dataset, "cat") == ["Photocatalytic degradation of methanol",
                                                   "Catalysis without photons"]

    def test_every_fragment_has_to_match(self, dataset):
        # Fragments are ANDed, in any order -- so adding one narrows rather than widens.
        assert titles_matching(dataset, "cat photo") == ["Photocatalytic degradation of methanol",
                                                         "Catalysis without photons"]
        assert titles_matching(dataset, "cat methanol") == ["Photocatalytic degradation of methanol"]

    def test_a_lowercase_stopword_matches_inside_longer_words(self, dataset):
        """Why the info panel's arrow button strips stopwords before sending a title here as a query.

        Matching is by substring rather than by word, so a short common word matches wherever its letters
        happen to fall — which for a title-shaped query is nearly everywhere, and the highlighter then paints
        those fragments across the panel. Stripping them is the caller's policy; *this* is the property that
        makes it necessary, and it belongs here because it is `find_matches` that could stop being true.

        If this test ever has to change, look at `info_panel._search_or_select_entry`: the stripping there
        exists only for this, and may have become unnecessary or wrong.
        """
        # "an" is inside meth·an·ol, and inside abl·a·tion? No -- but inside "degradation" it is not either.
        # It is the one in "methanol" that matters, and one hit is enough to make the point.
        assert titles_matching(dataset, "an") == ["Photocatalytic degradation of methanol"]

        # An uppercase letter makes a fragment case-sensitive, so the same word typed the way someone
        # deliberately searching for it would type it does not do this. That is the escape hatch, and it is
        # also the control here: without it, this test would pass against a matcher that ignored case
        # entirely and the case rule could be lost without anything failing.
        assert titles_matching(dataset, "An") == []

    def test_the_titles_are_matched_in_their_normalized_form(self, dataset):
        # The query is normalized too, so a title written "CO₂" has to be findable by typing "CO2" -- which
        # is what someone reading the subscript on screen will type.
        assert titles_matching(dataset, "CO2") == ["A study of CO₂ capture"]

    def test_a_query_that_matches_nothing_returns_nothing(self, dataset):
        assert titles_matching(dataset, "superconductivity") == []

    def test_an_empty_query_matches_nothing_rather_than_everything(self, dataset):
        # The distinction is load-bearing: "no search is running" and "every item matched" would look the
        # same in a result set, and the GUI reads that set to decide whether to dim the non-matches.
        assert titles_matching(dataset, "") == []

    def test_the_result_is_an_index_array_even_when_nothing_matched(self, dataset):
        # These are used to slice `sorted_lowdim_data` with, and NumPy types an empty list as float64,
        # which raises when indexed with.
        for query in ("", "superconductivity"):
            matched = search.find_matches(dataset, query)
            assert dataset.sorted_lowdim_data[matched, 0].shape == (0,), \
                f"the result of '{query}' must still be usable as the index array it is"


# --------------------------------------------------------------------------------
# Reporting the answer

def run_search(gui, query):
    gui.dpg.values[SEARCH_FIELD] = query
    search.update()


class TestFindingAClusterByNumber:
    @pytest.fixture
    def clustered(self):
        entries = [make_entry(title) for title in ("Cluster seven paper", "Another #7 paper", "Cluster two paper")]
        for entry, cluster_id in zip(entries, (7, 7, 2)):
            entry.cluster_id = cluster_id
        entries[1].cluster_id = 3  # a title containing "#7" is in cluster 3, so a title match would mislead
        return env(sorted_entries=entries)

    def test_hash_and_a_number_finds_that_cluster(self, clustered):
        assert titles_matching(clustered, "#7") == ["Cluster seven paper"]
        assert titles_matching(clustered, " #2 ") == ["Cluster two paper"]

    def test_cluster_colon_and_a_range(self, clustered):
        assert titles_matching(clustered, "cluster:7") == ["Cluster seven paper"]
        assert titles_matching(clustered, "#2-3") == ["Another #7 paper", "Cluster two paper"]
        assert titles_matching(clustered, "cluster:3-") == ["Cluster seven paper", "Another #7 paper"]

    def test_misc_is_not_in_an_open_range(self, clustered):
        """Misc's -1 is no cluster number, so an open range does not reach it."""
        clustered.sorted_entries[2].cluster_id = -1
        assert titles_matching(clustered, "#-3") == ["Another #7 paper"]

    def test_misc_is_found_by_its_name(self, clustered):
        clustered.sorted_entries[2].cluster_id = -1
        assert titles_matching(clustered, "#misc") == ["Cluster two paper"]
        assert titles_matching(clustered, "cluster: Misc") == ["Cluster two paper"]

    def test_a_number_alone_is_an_ordinary_fragment(self, clustered):
        """Control: without the hash, "7" is searched for in the titles, and finds the title holding it."""
        assert titles_matching(clustered, "7") == ["Another #7 paper"]


class TestFindingByYear:
    @pytest.fixture
    def dated(self):
        entries = [make_entry(title) for title in ("Old paper", "Paper of 2020", "New paper", "Undated paper")]
        for entry, year in zip(entries, ("2015", "2019", "2022", "[Year not specified]")):
            entry.year = year
        return env(sorted_entries=entries)

    def test_a_tilde_and_a_year_finds_that_year(self, dated):
        assert titles_matching(dated, "~2022") == ["New paper"]

    def test_year_colon_is_the_same(self, dated):
        assert titles_matching(dated, "year:2022") == ["New paper"]
        assert titles_matching(dated, " Year: 2015 ") == ["Old paper"]

    @pytest.mark.parametrize("query, titles", [("~2015-2019", ["Old paper", "Paper of 2020"]),
                                               ("~2019-", ["Paper of 2020", "New paper"]),
                                               ("~-2019", ["Old paper", "Paper of 2020"])])
    def test_a_range_and_its_open_ends(self, dated, query, titles):
        assert titles_matching(dated, query) == titles

    def test_none_finds_the_records_with_no_year(self, dated):
        assert titles_matching(dated, "~none") == ["Undated paper"]
        assert titles_matching(dated, "Year: None") == ["Undated paper"]

    def test_a_year_alone_is_an_ordinary_fragment(self, dated):
        """Control: without the tilde, "2020" is searched for in the titles, and finds the title holding it."""
        assert titles_matching(dated, "2020") == ["Paper of 2020"]


class TestReportingTheAnswer:
    def test_running_a_search_publishes_the_query_and_its_results(self, gui):
        # The tooltip and the info panel read these boxes rather than re-running the search.
        run_search(gui, "cat")
        assert unbox(search.search_string_box) == "cat"
        assert len(unbox(search.search_result_data_idxs_box)) == 2

    def test_the_matched_datapoints_are_highlighted_on_the_plot(self, gui):
        run_search(gui, "methanol")
        xs, ys = gui.dpg.values[RESULTS_SERIES]
        assert xs == [0.0] and ys == [0.0], "the one match is the first entry"

    def test_the_highlight_is_cleared_when_nothing_matches(self, gui):
        run_search(gui, "methanol")
        run_search(gui, "superconductivity")
        assert gui.dpg.values[RESULTS_SERIES] == [[], []]

    def test_the_header_counts_the_matches(self, gui):
        run_search(gui, "cat")
        assert gui.dpg.values[HEADER] == "[2 matches]"

    def test_the_header_says_match_in_the_singular_for_one(self, gui):
        # Negative control for the plural: a counter that always said "matches" would satisfy the test above.
        run_search(gui, "methanol")
        assert gui.dpg.values[HEADER] == "[1 match]"

    def test_the_header_names_the_matches_a_display_filter_hides(self, gui):
        # The control is `test_the_header_counts_the_matches`: the same query, nothing hidden.
        gui.dataset.sorted_entries[3].visibility = displaystate.HIDDEN
        run_search(gui, "cat")
        assert gui.dpg.values[HEADER] == "[2 matches, 1 hidden]"

    def test_a_hidden_match_is_not_drawn_and_a_grayed_one_is(self, gui):
        gui.dataset.sorted_entries[0].visibility = displaystate.GRAYED
        gui.dataset.sorted_entries[3].visibility = displaystate.HIDDEN
        run_search(gui, "cat")
        xs, _ys = gui.dpg.values[RESULTS_SERIES]
        assert xs == [0.0], "the grayed match at x=0 is on screen; the hidden one at x=3 is not"

    def test_selecting_the_matches_takes_only_what_can_be_interacted_with(self, gui, monkeypatch):
        gui.dataset.sorted_entries[0].visibility = displaystate.GRAYED
        run_search(gui, "cat")
        assert list(search.interactable_matches()) == [3]
        monkeypatch.setattr(app_state, "grayed_selectable", True, raising=False)
        assert list(search.interactable_matches()) == [0, 3], "the grayed match too, once selectable"

    def test_the_header_says_so_when_a_search_found_nothing(self, gui):
        run_search(gui, "superconductivity")
        assert gui.dpg.values[HEADER] == "[no matches]"

    def test_the_header_goes_back_to_its_label_when_the_search_is_cleared(self, gui):
        # "no matches" and "not searching" are different things to say, and the header is the only place
        # that says either.
        run_search(gui, "superconductivity")
        run_search(gui, "")
        assert gui.dpg.values[HEADER] == "Search"


# --------------------------------------------------------------------------------
# The colour of the search field

class TestTheColourOfTheSearchField:
    def test_the_field_is_plain_while_no_search_is_running(self, gui):
        run_search(gui, "")
        search.update_field_color()
        assert gui.dpg.values[FIELD_COLOR] == search._COLOR_NO_SEARCH

    def test_the_field_goes_green_when_the_query_finds_something(self, gui):
        run_search(gui, "cat")
        search.update_field_color()
        assert gui.dpg.values[FIELD_COLOR] == search._COLOR_FOUND

    def test_the_field_goes_red_when_the_query_finds_nothing(self, gui):
        # The distinction that makes the colour worth having: a query you are partway through typing looks
        # exactly like one that is wrong, until the field tells you which.
        run_search(gui, "superconductivity")
        search.update_field_color()
        assert gui.dpg.values[FIELD_COLOR] == search._COLOR_NOT_FOUND


# --------------------------------------------------------------------------------
# Who gets told

class TestWhoGetsTold:
    def test_a_search_asks_the_info_panel_and_the_tooltip_to_refresh(self, gui, monkeypatch):
        # Both draw per-item match markers, so they are stale the moment the result set changes.
        told = []
        monkeypatch.setattr(app_state, "update_info_panel", lambda **kwargs: told.append(("panel", kwargs)), raising=False)
        monkeypatch.setattr(app_state, "update_mouse_hover", lambda **kwargs: told.append(("tooltip", kwargs)), raising=False)
        run_search(gui, "cat")
        assert [what for what, _ in told] == ["panel", "tooltip"]

    def test_the_wait_flag_reaches_both_of_them(self, gui, monkeypatch):
        # Typing is a burst, and the two renders are the expensive part; waiting is what collapses a burst
        # into one refresh.
        told = []
        monkeypatch.setattr(app_state, "update_info_panel", lambda **kwargs: told.append(kwargs), raising=False)
        monkeypatch.setattr(app_state, "update_mouse_hover", lambda **kwargs: told.append(kwargs), raising=False)
        gui.dpg.values[SEARCH_FIELD] = "cat"
        search.update(wait=False)
        assert all(kwargs["wait"] is False for kwargs in told)
        told.clear()
        search.update(wait=True)
        assert all(kwargs["wait"] is True for kwargs in told)

    def test_typing_in_the_field_runs_a_search_that_waits(self, gui):
        # DPG hands a callback its own three arguments, which is why the field has a callback of its own
        # rather than being wired straight to `update` -- `wait` would otherwise be the sender's widget ID.
        gui.dpg.values[SEARCH_FIELD] = "cat"
        search.search_field_callback(SEARCH_FIELD, "cat", None)
        assert unbox(search.search_string_box) == "cat"


class TestPhrases:
    """A quoted phrase finds what a keyword link has to: hyphens as spaces, a plural left off, an abbreviation alone."""
    @staticmethod
    def dataset():
        def entry(title, abstract=""):
            return env(title=title, abstract=abstract, normalized_title=common_utils.normalize_search_string(title),
                       normalized_abstract=common_utils.normalize_search_string(abstract))
        return env(sorted_entries=[entry("Training an LLM agent"),
                                   entry("A study", "We use chain-of-thought prompting."),
                                   entry("RLHF at scale"),
                                   entry("Unrelated", "Nothing about it; WORLDHF is not an abbreviation we use."),
                                   entry("Reinforcement learning from human feedback, revisited")])

    def found(self, query):
        return list(search.find_matches(self.dataset(), query))

    def test_hyphens_and_spaces_count_alike(self):
        assert self.found('"chain of thought"') == [1]
        assert self.found('"chain thought"') == [], "control: the words still have to be in order, all of them"

    def test_a_plural_finds_the_singular(self):
        assert self.found('"LLM agents"') == [0]
        assert self.found('"LLM agent"') == [0]

    def test_a_phrase_naming_its_abbreviation_finds_either_half(self):
        assert self.found('"reinforcement learning from human feedback (RLHF)"') == [2, 4]
        assert self.found('"reinforcement learning from human feedback"') == [4], "control: without it, the long form"

    def test_the_abbreviation_matches_as_a_whole_word_with_its_case(self):
        assert 3 not in self.found('"reinforcement learning from human feedback (RLHF)"'), "inside WORLDHF"
        assert self.found('"x (rlhf)"') == [], "lowercase is not the abbreviation"

    def test_a_phrase_is_highlighted_as_it_matched(self):
        regexes = search.highlight_regexes('"chain of thought"', "abstract")
        assert common_utils.search_highlight_spans("We use chain-of-thought prompting.", regexes) == [(7, 23)]


class TestLinks:
    def test_a_click_searches_for_the_link_s_term(self):
        assert search.added_search_string('"chain of thought"', "@smith", add=False) == '"chain of thought"'

    def test_with_shift_the_term_is_added_to_the_search(self):
        assert search.added_search_string('"chain of thought"', "@smith ", add=True) == '@smith "chain of thought"'
        assert search.added_search_string("~2021", "", add=True) == "~2021", "nothing to add it to"


class TestSearchingByField:
    """A plain query looks in the title and the abstract; a prefix narrows it to one field."""

    @staticmethod
    def dataset():
        from bibtexparser.middlewares.names import NameParts

        def entry(title, abstract, authors):
            e = env(title=title, abstract=abstract,
                    bibtex_author=[NameParts(first=first.split(), von=[], last=[last], jr=[]) for first, last in authors],
                    normalized_title=common_utils.normalize_search_string(title),
                    normalized_abstract=common_utils.normalize_search_string(abstract), visibility=displaystate.SHOWN)
            search.prepare_authors(e)
            return e
        return env(sorted_entries=[entry("Laser ablation", "We study plasma plumes.", [("Ada", "Aaltonen")]),
                                   entry("Plasma physics", "On ablation thresholds.",
                                         [("Ada", "Aaltonen"), ("John", "Smith"), ("Eve", "Virtanen")])])

    def test_a_plain_query_finds_the_abstract_as_well_as_the_title(self):
        assert list(search.find_matches(self.dataset(), "plasma")) == [0, 1]
        assert list(search.find_matches(self.dataset(), "title:plasma")) == [1], "control: the title alone"
        assert list(search.find_matches(self.dataset(), "abstract:plasma")) == [0]

    def test_an_author_query_finds_any_author_by_any_name(self):
        assert list(search.find_matches(self.dataset(), "@smith")) == [1]
        assert list(search.find_matches(self.dataset(), "author:john smith")) == [1]

    def test_a_plain_query_finds_authors_too_and_a_field_narrows_it(self):
        assert list(search.find_matches(self.dataset(), "smith")) == [1]
        assert list(search.find_matches(self.dataset(), "title:smith")) == [], "control: narrowed to the titles"

    def test_fragments_may_match_in_different_fields(self):
        # "smith" is an author of the second record, "thresholds" is in its abstract.
        assert list(search.find_matches(self.dataset(), "smith thresholds")) == [1]

    def test_a_prefix_alone_finds_nothing_yet(self):
        assert len(search.find_matches(self.dataset(), "@")) == 0
        assert len(search.find_matches(self.dataset(), "title: ")) == 0

    def test_the_names_are_prepared_in_both_forms(self):
        entry = self.dataset().sorted_entries[1]
        assert entry.author_full_names == ["Ada Aaltonen", "John Smith", "Eve Virtanen"]
        assert entry.author_surnames == ["Aaltonen", "Smith", "Virtanen"]

    def test_the_highlight_leaves_the_prefix_out(self):
        _, maybe_insensitive = search.highlight_regexes("@smith", "author")
        assert maybe_insensitive.search("Smith") and not maybe_insensitive.search("@")
        assert search.highlight_regexes("#7", "title") == (None, None), "a cluster term highlights nothing"

    def test_each_field_highlights_the_plain_terms_and_its_own(self):
        def highlights(query, field, text):
            return common_utils.has_search_highlight(text, *search.highlight_regexes(query, field))
        assert all(highlights("plasma", field, "plasma") for field in ("title", "abstract", "author"))
        assert highlights("title:plasma", "title", "plasma")
        assert not highlights("title:plasma", "abstract", "plasma"), "control: a prefix keeps its term to its field"
        assert highlights("laser title:plasma", "abstract", "laser"), "the plain term still highlights everywhere"


class TestTerms:
    def test_a_prefix_applies_to_its_own_term(self):
        assert search.parse_terms("Mo Fe title:Cu") == [search.Term("text", "Mo"), search.Term("text", "Fe"),
                                                        search.Term("title", "Cu")]

    def test_quotes_make_a_phrase_and_scope_a_prefix_to_all_of_it(self):
        assert search.parse_terms('title:"hydrogen fermentation" "cat photo"') == [
            search.Term("title", "hydrogen fermentation", True), search.Term("text", "cat photo", True)]

    def test_a_space_after_a_prefix_is_allowed_and_a_prefix_alone_is_left_out(self):
        assert search.parse_terms("title: hydrogen") == [search.Term("title", "hydrogen")]
        assert search.parse_terms("abc title:") == [search.Term("text", "abc")]

    def test_parentheses_give_a_prefix_several_terms_and_a_caret_is_title(self):
        assert search.parse_terms("^(Fe Mo Cu)") == [search.Term("title", "Fe", group=0), search.Term("title", "Mo", group=0),
                                                     search.Term("title", "Cu", group=0)]
        assert search.parse_terms("@(john smith) @(eve)") == [search.Term("author", "john", group=0),
                                                              search.Term("author", "smith", group=0),
                                                              search.Term("author", "eve", group=1)]

    def test_a_parenthesis_inside_a_word_is_text(self):
        """Users search for formulas such as f(x); only a parenthesis opening a term makes a group."""
        assert search.parse_terms("f(x)") == [search.Term("text", "f(x)")]

    def test_an_unclosed_quote_runs_to_the_end(self):
        """As while typing."""
        assert search.parse_terms('"cat pho') == [search.Term("text", "cat pho", True)]


class TestCombiningTerms:
    @staticmethod
    def dataset():
        def entry(title, abstract, cluster_id, year, names):
            e = env(title=title, abstract=abstract, author=f"{names[0][1]} et al.", year=year, cluster_id=cluster_id,
                    bibtex_author=None, normalized_title=common_utils.normalize_search_string(title),
                    normalized_abstract=common_utils.normalize_search_string(abstract))
            e.author_full_names = [f"{first} {last}" for first, last in names]
            e.author_surnames = [last for _, last in names]
            e.normalized_authors = common_utils.normalize_search_string("; ".join(e.author_full_names))
            return e
        return env(sorted_entries=[
            entry("Dark fermentation for hydrogen", "We use a cat photo of a reactor.", 1, "2023", [("John", "Smith")]),
            entry("Dark fermentation for hydrogen", "Photocatalytic water splitting.", 1, "2021", [("John", "Smith")]),
            entry("Hydrogen fermentation reviewed", "A review.", 2, "2023", [("Ada", "Aaltonen")])])

    def test_cluster_year_author_and_title_terms_narrow_together(self):
        assert list(search.find_matches(self.dataset(), "#1 ~2023 @smith title:hydrogen fermentation")) == [0]
        assert list(search.find_matches(self.dataset(), "#1 @smith title:hydrogen fermentation")) == [0, 1], \
            "control: without the year term, both of Smith's papers"

    def test_a_phrase_must_appear_as_written(self):
        assert list(search.find_matches(self.dataset(), '"cat photo"')) == [0]
        assert list(search.find_matches(self.dataset(), "cat photo")) == [0, 1], \
            "control: as fragments, photocatalytic matches too"

    def test_a_prefixed_phrase_stays_in_its_field(self):
        assert list(search.find_matches(self.dataset(), 'title:"hydrogen fermentation"')) == [2]
        assert list(search.find_matches(self.dataset(), "title:hydrogen title:fermentation")) == [0, 1, 2], \
            "control: as fragments, any order matches"

    def test_a_group_matches_in_any_order(self):
        assert list(search.find_matches(self.dataset(), "^(fermentation hydrogen)")) == [0, 1, 2]
        assert list(search.find_matches(self.dataset(), '^"fermentation hydrogen"')) == [], \
            "control: as a phrase, the order matters"

    def test_a_phrase_is_highlighted_whole(self):
        regexes = search.highlight_regexes('"cat photo"', "abstract")
        text = "a cat photo, a photocatalyst"
        assert [text[a:b] for a, b in common_utils.search_highlight_spans(text, regexes)] == ["cat photo"]


def authored(names, title="A study"):
    """An entry with `names` as its authors, `(given, surname)` pairs, read as the importer reads them."""
    from bibtexparser.middlewares.names import NameParts
    entry = env(title=title, author=f"{names[0][1]} et al.", year="2021",
                bibtex_author=[NameParts(first=given.split(), von=[], last=[surname], jr=[]) for given, surname in names])
    search.prepare_authors(entry)
    return entry


class TestAuthorTerms:
    def test_an_author_group_must_match_within_one_author(self):
        one = authored([("John", "Smith")])
        two = authored([("John", "Tinker"), ("Mary", "Smith")])
        dataset = env(sorted_entries=[one, two])
        for e in dataset.sorted_entries:
            e.normalized_title = e.title
        assert list(search.find_matches(dataset, "@(john smith)")) == [0]
        assert list(search.find_matches(dataset, "@john @smith")) == [0, 1], \
            "control: separate terms may match different authors"

    def test_initials_match_the_given_names_initials(self):
        one = authored([("Xiao-Ming", "Li")])
        two = authored([("Xin", "Li")])
        three = authored([("X.-M.", "Li")])
        dataset = env(sorted_entries=[one, two, three])
        for e in dataset.sorted_entries:
            e.normalized_title = e.title
        assert list(search.find_matches(dataset, "@(X.-M. Li)")) == [0, 2]
        assert list(search.find_matches(dataset, "@(X. Li)")) == [0, 1, 2], "control: one initial fits all three"

    def test_initials_match_from_the_first_and_in_quotes_exactly(self):
        dataset = env(sorted_entries=[authored([("Yu-Ting", "Wang")]), authored([("Yi", "Wang")]),
                                      authored([("Y.", "Wang")]), authored([("Tian", "Wang")])])
        for e in dataset.sorted_entries:
            e.normalized_title = e.title
        assert list(search.find_matches(dataset, "@(Y. Wang)")) == [0, 1, 2], "Y. finds Y.-T. too, as citations drop one"
        assert list(search.find_matches(dataset, '@"Y. Wang"')) == [1, 2], "quoted, the initials are all of them"
        assert list(search.find_matches(dataset, "@(T. Wang)")) == [3], "a later initial alone does not match"

    def test_only_the_authors_a_group_matched_are_highlighted(self):
        entry = authored([("John", "Tinker"), ("John", "Smith"), ("Mary", "Smithson")])
        assert list(search.matched_authors(entry, "@(john smith)")) == [1]
        assert list(search.matched_authors(entry, "@john @smith")) == [0, 1, 2], "control: separately, each term marks its own"


class TestByline:
    @staticmethod
    def entry(names):
        return authored(names)

    def byline(self, entry, query, **kwargs):
        return search.format_byline(entry, search.matched_authors(entry, query), **kwargs)

    NAMES = [("Ada", "Aaltonen"), ("Bo", "Berg"), ("John", "Smith"), ("Cy", "Castro"), ("Eve", "Virtanen")]
    # Two authors on each side of Smith, so neither gap is a single author, which the byline would show.
    LONG = [("Ada", "Aaltonen"), ("Bo", "Berg"), ("Dee", "Dahl"), ("John", "Smith"), ("Cy", "Castro"), ("Eve", "Virtanen")]

    def test_the_matched_author_shows_in_context(self):
        text, highlighted = self.byline(self.entry(self.LONG), "@smith")
        assert text == "A. Aaltonen, …, J. Smith, … (2021)" and highlighted == ["J. Smith"]

    def test_a_first_name_match_highlights_the_surname(self):
        text, highlighted = self.byline(self.entry(self.NAMES), "@john")
        assert highlighted == ["John Smith"] and "John Smith" in text

    def test_the_last_author_needs_no_trailing_ellipsis(self):
        text, _ = self.byline(self.entry(self.NAMES), "@virtanen")
        assert text == "A. Aaltonen, …, E. Virtanen (2021)"

    def test_a_single_author_left_out_is_shown_rather_than_an_ellipsis(self):
        text, _ = self.byline(self.entry(self.NAMES[:2]), "@aaltonen")
        assert text == "A. Aaltonen and B. Berg (2021)", "the second of two authors, after the first matched"
        text, _ = self.byline(self.entry(self.NAMES), "@smith")
        assert text == "A. Aaltonen, B. Berg, J. Smith, … (2021)", "between the first and the match; the two after stay an ellipsis"
        text, _ = self.byline(self.entry(self.NAMES), "@castro")
        assert text == "A. Aaltonen, …, C. Castro and E. Virtanen (2021)", "the last one, after the match"

    def test_neighbours_are_not_separated_by_an_ellipsis(self):
        text, _ = self.byline(self.entry(self.NAMES), "@berg")
        assert text == "A. Aaltonen, B. Berg, … (2021)"

    def test_the_highlight_marks_each_matched_author_s_whole_surname(self):
        """`@smith` on "Goldsmith" marks all of it, as a first-name match must: the byline shows no first names."""
        names = [("Ada", "Aaltonen"), ("Bo", "Goldsmith")]
        text, matched = self.byline(self.entry(names), "@smith")
        assert search.byline_highlight_regex(matched).findall(text) == ["B. Goldsmith"]
        assert search.byline_highlight_regex([]) is None, "control: no author matched, nothing to highlight"

    def test_the_year_can_be_left_out(self):
        assert self.byline(self.entry(self.LONG), "@smith", year=False)[0] == "A. Aaltonen, …, J. Smith, …"
        assert search.format_byline(self.entry(self.NAMES), {}, year=False) == ("A. Aaltonen et al.", [])

    def test_a_matched_author_shows_their_initials_hyphens_kept(self):
        """So an initials search shows what it matched: "J. R." in "J. R. Roe"."""
        entry = self.entry([("Ada", "Aaltonen"), ("John Ronald", "Roe"), ("Bo", "Berg"), ("Cy", "Castro"), ("Xiao-Ming", "Li")])
        assert self.byline(entry, "@J.R.")[0] == "A. Aaltonen, J. R. Roe, … (2021)"
        assert self.byline(entry, "@(X.-M. Li)")[0] == "A. Aaltonen, …, X.-M. Li (2021)"

    def test_a_match_in_the_given_names_shows_them_in_full(self):
        entry = self.entry([("Ada", "Aaltonen"), ("John", "Smith")])
        assert self.byline(entry, "@john")[0] == "A. Aaltonen and John Smith (2021)"
        assert self.byline(entry, "@smith")[0] == "A. Aaltonen and J. Smith (2021)", "control: a surname match shows initials"

    def test_a_suffix_among_the_given_names_goes_after_the_surname(self):
        """As a record may write it, "Bloggs, A. B. Jr."; the standard form is "Bloggs, Jr., A. B."."""
        from bibtexparser.middlewares.names import NameParts
        entry = env(title="t", author="Bloggs", year="2021",
                    bibtex_author=[NameParts(first=["A.", "B.", "Jr."], von=[], last=["Bloggs"], jr=[])])
        search.prepare_authors(entry)
        assert entry.author_full_names == ["A. B. Bloggs Jr."] and entry.author_initials == ["ab"]
        assert self.byline(entry, "@(A.B. bloggs)")[0] == "A. B. Bloggs Jr. (2021)"

    def test_the_authors_and_the_year_are_links_to_searches(self):
        entry = self.entry([("Ada", "Aaltonen"), ("John Ronald", "Roe")])
        links = [(part.text, part.maybe_query) for part in search.byline_parts(entry, {}) if part.maybe_query]
        assert links == [("A. Aaltonen", '@"A. Aaltonen"'), ("J. R. Roe", '@"J. R. Roe"'), ("2021", "~2021")]
        assert search.format_byline(entry, {})[0] == "A. Aaltonen and J. R. Roe (2021)"

    def test_the_parts_leaving_authors_out_toggle_the_full_list(self):
        toggles = [part.text for part in search.byline_parts(self.entry(self.NAMES), {}) if part.toggle]
        assert toggles == ["et al."]
        toggles = [part.text for part in search.byline_parts(self.entry(self.LONG), {3: False}) if part.toggle]
        assert toggles == ["…", "…"], "one for each gap"
        assert not any(part.toggle for part in search.byline_parts(self.entry(self.NAMES[:2]), {})), \
            "control: two authors leave nobody out"

    def test_the_expanded_byline_lists_every_author_and_can_be_shortened(self):
        parts = search.byline_parts(self.entry(self.NAMES), {2: True}, expanded=True)
        assert "".join(part.text for part in parts) == ("A. Aaltonen, B. Berg, John Smith, C. Castro and E. Virtanen (2021)"
                                                        "  fewer")
        assert [part.text for part in parts if part.toggle] == ["fewer"]
        assert [part.text for part in parts if part.highlighted] == ["John Smith"], "a match stays marked"

    def test_an_author_link_finds_that_person_exactly(self):
        """The link's query is the exact form, so it leaves out another author of the same surname and initial."""
        assert search.parse_terms('@"J. R. Roe"') == [search.Term("author", "J. R. Roe", True)]

    def test_no_match_keeps_the_short_byline(self):
        """Control for the tests above."""
        text, highlighted = self.byline(self.entry(self.NAMES), "@nobody")
        assert text == "A. Aaltonen et al. (2021)" and highlighted == []


class TestAbstractSnippet:
    ABSTRACT = ("Large language models are trained on text. We show that chain-of-thought prompting improves their "
                "accuracy on arithmetic, and that it fails on puzzles that need search.")

    def snippet(self, query, title="A study of models", context=40):
        entry = env(title=title, abstract=self.ABSTRACT)
        return search.abstract_snippet(entry, search.highlight_regexes(query, "abstract"), context=context)

    def test_shows_the_match_s_surroundings_cut_at_words(self):
        text = self.snippet("prompting", context=20)
        assert "chain-of-thought prompting improves" in text
        assert text.startswith("…") and text.endswith("…")
        assert not text[1].isspace() and " " in text[1:12], "cut at a word, not inside one"

    def test_shows_even_where_the_title_matches_too(self):
        assert self.snippet("prompting", title="Prompting in practice") is not None

    def test_none_where_the_abstract_has_no_match(self):
        assert self.snippet("practice", title="Prompting in practice") is None

    def test_a_search_not_looking_in_the_abstracts_has_none(self):
        assert self.snippet("abstract:prompting") is not None  # control: the same word, in the abstract's field
        assert self.snippet("title:prompting") is None
        assert self.snippet("@prompting") is None
