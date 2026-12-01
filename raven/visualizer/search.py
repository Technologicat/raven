"""Search over the currently loaded dataset, for the Visualizer.

Owns the search state — the query and the indices it matched — the scan that produces them, and the
three GUI elements that report them: the plotter's search-result highlight series, the "Search" header
that doubles as a match counter, and the colour of the search field itself.

A match among records a display filter hides is still a match: it is counted, as hidden, and not drawn. A
grayed one is on screen, so it is drawn; selecting the matches takes only what can be interacted with
(`interactable_matches`).

`find_matches` is the scan, and it touches no GUI: what the Visualizer counts as a match can be stated,
and changed, without one. The rest of this module is what shows the answer.

Public state, published on `app_state` at import so the annotation tooltip and the info panel can read
it without importing this module:

  - `search_string_box`: the current query, empty when no search is active.
  - `search_result_data_idxs_box`: indices into `sorted_xxx` of the entries it matched.

`app_state.update_search` is published the same way, since several places re-run the search after
writing to the search field.
"""

__all__ = ["search_string_box",
           "search_result_data_idxs_box",
           "FIELDS", "parse_query", "prepare_authors", "highlight_regexes", "highlights_in", "format_byline", "byline_highlight_regex", "abstract_snippet",
           "find_matches",
           "records_mentioning",
           "update",
           "interactable_matches",
           "format_match_count",
           "search_field_callback",
           "update_field_color"]

import logging
import math
logger = logging.getLogger(__name__)

import re

import numpy as np

import dearpygui.dearpygui as dpg

from unpythonic import box, unbox

from ..common import utils as common_utils
from ..common.text import emphasis

from .app_state import app_state
from . import colorscale
from . import displaystate

# --------------------------------------------------------------------------------
# Public state

search_string_box = box("")
search_result_data_idxs_box = box(common_utils.make_blank_index_array())

app_state.search_string_box = search_string_box
app_state.search_result_data_idxs_box = search_result_data_idxs_box

_COLOR_NO_SEARCH = (255, 255, 255)
_COLOR_FOUND = (180, 255, 180)
_COLOR_NOT_FOUND = (255, 128, 128)


# --------------------------------------------------------------------------------
# The scan

# What a plain query searches, and what each prefix narrows it to. A field takes a sigil to type and a prefix to
# read, both meaning one thing, as `#7` and `cluster:7` do.
FIELDS = ("text", "title", "abstract", "author")  # "text" is the title, the abstract and the authors together
_FIELD_PREFIXES = ((r"@|author:", "author"), (r"title:", "title"), (r"abstract:", "abstract"))


def parse_query(search_string: str) -> tuple[str, str]:
    """Split a query into the field it searches (one of `FIELDS`) and what it looks for there.

    `"@smith"` and `"author:smith"` search the authors; `"title:..."` the title alone; `"abstract:..."` the abstract
    alone; anything else, the title, the abstract and the authors together (`"text"`).
    """
    for lead, field in _FIELD_PREFIXES:
        maybe_match = re.fullmatch(rf"\s*(?:{lead})\s*(.*)", search_string, flags=re.IGNORECASE | re.DOTALL)
        if maybe_match is not None:
            return field, maybe_match.group(1).strip()
    return "text", search_string


def prepare_authors(entry) -> None:
    """Give `entry` its authors in the forms the search and the bylines use, from its `bibtex_author`.

    `entry.author_full_names`: each author's whole name, "Donald E. Knuth"; `entry.author_surnames`: each surname,
    "Knuth", in the same order; `entry.normalized_authors`: the full names, normalized for searching. Empty where the
    record has no authors, or where they cannot be read.
    """
    full, surnames = [], []
    for author in getattr(entry, "bibtex_author", None) or []:
        try:
            full.append(common_utils.format_bibtex_author_full(author))
            surnames.append(common_utils.unicodize_basic_markup(common_utils.format_bibtex_author(author)))
        except (ValueError, AttributeError):  # a name with no surname, or a field that is not a parsed list
            continue
    entry.author_full_names, entry.author_surnames = full, surnames
    entry.normalized_authors = common_utils.normalize_search_string("; ".join(full))


def highlight_regexes(search_string: str):
    """The highlight patterns for `search_string`'s fragments, its field prefix left out, as
    `common_utils.compile_search_highlight_regexes` gives them; `(None, None)` for a cluster or a year query, which
    finds nothing to highlight in text."""
    field, query = parse_query(search_string)
    if re.match(r"\s*(?:#|~|cluster:|year:)", query, flags=re.IGNORECASE):
        return None, None
    return common_utils.compile_search_highlight_regexes(query)


def highlights_in(search_string: str, field: str) -> bool:
    """Whether a match for `search_string` is to be highlighted in `field` ("title", "abstract" or "author")."""
    searched, _query = parse_query(search_string)
    return searched == field or searched == "text"


def format_byline(entry, regexes, *, year: bool = True) -> tuple[str, list[str]]:
    """`entry`'s byline as the panel shows it during an author search, and the surnames in it to highlight.

    `regexes`: the query's highlight patterns, from `highlight_regexes`; `(None, None)` for the plain byline.
    `year`: whether to end with the year, "(2021)". A view showing the year elsewhere leaves it out.

    The first author, then each author whose full name the patterns match, by surname, with "…" for the authors left
    out between them and after the last: "Aaltonen, …, Smith, … (2021)". Where no author matches, or the record has
    no authors to read, the usual short byline, "Aaltonen et al. (2021)", and nothing to highlight.
    """
    full_names, surnames = getattr(entry, "author_full_names", []), getattr(entry, "author_surnames", [])
    matched = [k for k, name in enumerate(full_names) if common_utils.has_search_highlight(name, *regexes)]
    year_suffix = f" ({entry.year})" if year else ""
    if not matched:
        return f"{entry.author}{year_suffix}", []
    shown, previous = [], None
    for k in sorted({0, *matched}):
        if previous is not None and k > previous + 1:
            shown.append("…")
        shown.append(surnames[k])
        previous = k
    if previous < len(surnames) - 1:
        shown.append("…")
    return f"{', '.join(shown)}{year_suffix}", [surnames[k] for k in matched]


def byline_highlight_regex(matched_surnames: list[str]):
    """The pattern to highlight in a byline from `format_byline`: each matched author's whole surname, which says that
    author matched, wherever in the full name the match was (the byline does not show first names). `None` where no
    author matched."""
    if not matched_surnames:
        return None
    return re.compile(f"({'|'.join(re.escape(name) for name in matched_surnames)})")


def abstract_snippet(entry, search_string: str, regexes, *, context: int = 40) -> str | None:
    """The stretch of `entry`'s abstract around its first match of `search_string`, for a view that shows no abstract:
    cut at spaces, with "…" where it was cut, as "…uses chain-of-thought prompting to…". `None` for a search that does
    not look in the abstracts, and where the abstract has no match.

    `regexes`: the query's highlight patterns, from `highlight_regexes`.
    `context`: about how many characters to keep on each side of the match.
    """
    field, _query = parse_query(search_string)
    if field not in ("text", "abstract"):
        return None
    abstract = emphasis.strip(getattr(entry, "abstract", "") or "")  # as a reader sees it, the excerpt being plain text
    starts = [m for regex in regexes if regex for m in [regex.search(abstract)] if m is not None]
    if not starts:
        return None
    first = min(starts, key=lambda m: m.start())
    start, end = max(0, first.start() - context), min(len(abstract), first.end() + context)
    if start > 0:  # to the start of a word
        start = abstract.rfind(" ", 0, start) + 1
    if end < len(abstract):  # to the end of a word
        maybe_space = abstract.find(" ", end)
        end = maybe_space if maybe_space != -1 else len(abstract)
    text = " ".join(abstract[start:end].split())
    return f"{'…' if start > 0 else ''}{text}{'…' if end < len(abstract) else ''}"


def find_matches(dataset, search_string):
    """Return the indices (into `sorted_xxx`) of the entries matching `search_string`.

    `dataset`: the dataset to search.
    `search_string`: the query. Empty means no search, which matches nothing rather than everything —
                     "no search is running" and "every item matched" look the same in a result set, and
                     the GUI needs to tell them apart to know whether to dim anything.

    A query of `#` and a number, or `cluster:` and one, matches that cluster's entries: `"#7"`, `"cluster:7"`. A query
    of `~` and a year, or `year:` and one, matches the entries of that year: `"~2022"`, `"year:2022"`. Either takes a
    range, with a dash, and an open end leaves out its number: `"#7-9"`, `"~2019-2022"`, `"~2019-"`, `"~-2015"`.
    `"#misc"` and `"cluster:misc"` match Misc, which has no number, and `"~none"` and `"year:none"` the entries with
    no year.

    Otherwise, incremental fragment search over the items' titles, abstracts and authors, or the one field a prefix names
    (`parse_query`: `@smith` or `author:smith` for the authors, `title:`, `abstract:`): every whitespace-separated
    fragment must appear somewhere in it, in any order, and a fragment carrying an uppercase letter matches
    case-sensitively. So "cat photo" finds "photocatalytic". See `common_utils.make_search_matcher`.

    The text is matched in its normalized form (`entry.normalized_title`, `normalized_abstract`,
    `normalized_authors`), which is what the query is normalized to as well — otherwise a search for "O2" would
    fail on a title spelling it "O₂".
    """
    # These rules are also stated to users, in prose, by the help card's "How search works" section
    # (`app.render_help_extras`) — including two worked examples, that "hydrogen" matches "Hydrogen" and
    # that "TiO" matches titanium oxide but not "bastion". Changing what counts as a match means editing
    # that text too. The tests below will notice a changed rule; nothing notices stale prose, which is
    # why the pointer is here rather than only in the help card.
    if not search_string:
        return common_utils.make_blank_index_array()

    # A field takes a sigil to type and a prefix to read, both meaning one thing, and a number or a range of them.
    #
    # "#7" names cluster 7, as its header does: its papers, by the importer's cluster, so that a cluster the purity
    # cutoff shows as Misc is still found by its number.
    def in_range(lead: str, value_of):
        maybe_match = re.fullmatch(rf"\s*(?:{lead})\s*(\d+)?\s*(-)?\s*(\d+)?\s*", search_string, flags=re.IGNORECASE)
        if maybe_match is None:
            return None
        first, dash, last = maybe_match.groups()
        if first is None and last is None:  # the lead alone, while typing, is nothing to look for yet
            return None
        low = int(first) if first is not None else -math.inf
        high = int(last) if last is not None else (math.inf if dash else low)
        return np.array([data_idx for data_idx, entry in enumerate(dataset.sorted_entries)
                         if (value := value_of(entry)) is not None and low <= value <= high],
                        dtype=np.int64)

    # Misc (-1) is not one of the clusters' numbers, so no number or range finds it; its name does.
    if re.fullmatch(r"\s*(?:#|cluster:)\s*misc\s*", search_string, flags=re.IGNORECASE):
        return np.array([data_idx for data_idx, entry in enumerate(dataset.sorted_entries) if entry.cluster_id == -1],
                        dtype=np.int64)
    if re.fullmatch(r"\s*(?:~|year:)\s*none\s*", search_string, flags=re.IGNORECASE):
        return np.array([data_idx for data_idx, entry in enumerate(dataset.sorted_entries)
                         if displaystate.year_of(entry) is None],
                        dtype=np.int64)
    for lead, value_of in ((r"#|cluster:", lambda entry: entry.cluster_id if entry.cluster_id >= 0 else None),
                           (r"~|year:", displaystate.year_of)):
        maybe_matches = in_range(lead, value_of)
        if maybe_matches is not None:
            return maybe_matches

    field, query = parse_query(search_string)
    if not query.strip():  # a prefix alone, while typing, is nothing to look for yet
        return common_utils.make_blank_index_array()

    # A plain O(n) scan. No stopwording, lemmatization or anything fancy.
    # TODO: Search also in document authors (full author list). For this, need to update the GUI wherever we show author names - e.g. searching for "Virtanen" in a paper "Aaltonen et al." that has 200 authors.
    # TODO: With `raven.librarian.hybridir.HybridIR`, we could integrate also a semi-intelligent (keyword + semantic) fulltext search here. Think about the GUI, as the classic mode is useful too.
    def text_of(entry) -> str:
        if field == "author":
            return getattr(entry, "normalized_authors", "")
        if field == "title":
            return entry.normalized_title
        if field == "abstract":
            return getattr(entry, "normalized_abstract", "")
        return (f"{entry.normalized_title}\n{getattr(entry, 'normalized_abstract', '')}\n"
                f"{getattr(entry, 'normalized_authors', '')}")
    matches_search = common_utils.make_search_matcher(query)
    data_idxs = [data_idx for data_idx, entry in enumerate(dataset.sorted_entries)  # `data_idx`: index to `sorted_xxx`
                 if matches_search(text_of(entry))]
    # The dtype is explicit because these are used to slice with, and NumPy types an empty list as
    # float64 — which a search that matched nothing produces, and which raises when indexed with.
    return np.array(data_idxs, dtype=np.int64)


def records_mentioning(dataset, term: str) -> np.ndarray:
    """The indices (into `sorted_xxx`) of the entries whose title or abstract mentions `term`, a keyword as a heading
    shows it, such as a theme or a quoted phrase.

    Matched as a phrase, without case, hyphens read as spaces and a plural "s" on its last word ignored, so "LLM agents"
    finds "LLM agent" and "chain of thought" finds "chain-of-thought". A term naming its abbreviation, as in
    "reinforcement learning from human feedback (RLHF)", also matches the abbreviation alone, as a whole word and with
    its case. Empty for a term no entry mentions, which an LLM's theme, worded as the model words it, can be.
    """
    def plain(text: str) -> str:
        return " ".join(text.lower().replace("-", " ").split())
    maybe_parts = re.fullmatch(r"\s*(.*?)\s*\(([^()]+)\)\s*", term)
    long_form, maybe_abbreviation = (maybe_parts.group(1), maybe_parts.group(2)) if maybe_parts else (term, None)
    phrase = plain(long_form)
    if phrase.endswith("s") and not phrase.endswith("ss") and len(phrase) > 3:
        phrase = phrase[:-1]  # the stem matches the singular and the plural alike
    maybe_abbreviation_re = (re.compile(rf"\b{re.escape(maybe_abbreviation)}s?\b") if maybe_abbreviation else None)
    data_idxs = []
    for data_idx, entry in enumerate(dataset.sorted_entries):
        text = f"{entry.title} {getattr(entry, 'abstract', '') or ''}"
        if (phrase and phrase in plain(text)) or (maybe_abbreviation_re is not None and maybe_abbreviation_re.search(text)):
            data_idxs.append(data_idx)
    return np.array(data_idxs, dtype=np.int64)


# --------------------------------------------------------------------------------
# Running a search, and reporting it

def update(wait=True):
    """Run the search for whatever the search field currently holds, and update the GUI.

    Called automatically when the search field changes, and explicitly by the places that write to the
    field themselves (the info panel's search-for-this-item action, and the hotkey that clears it).

    `wait`: whether to wait for more keyboard input before starting the info panel and tooltip renders,
            which are the expensive part. Passed on to both.
    """
    search_string = dpg.get_value("search_field")  # tag
    search_result_data_idxs = find_matches(app_state.dataset, search_string)

    # Send the new data into the boxes
    search_string_box << search_string
    search_result_data_idxs_box << search_result_data_idxs
    colorscale.update_glow()

    if len(search_result_data_idxs):
        # Highlight the search result data points (by plotting them as another series on top): those on screen.
        drawn = displaystate.on_screen(app_state.dataset.sorted_entries, search_result_data_idxs)
        dpg.set_value("my_search_results_scatter_series", [list(app_state.dataset.sorted_lowdim_data[drawn, 0]),  # tag
                                                           list(app_state.dataset.sorted_lowdim_data[drawn, 1])])
        # Re-use the "Search" header to show the number of matches.
        dpg.set_value("search_header_text", format_match_count(len(search_result_data_idxs),  # tag
                                                               len(search_result_data_idxs) - len(drawn)))
    else:
        dpg.set_value("my_search_results_scatter_series", [[], []])  # tag
        if not search_string:  # Search not active, restore the "Search" header
            dpg.set_value("search_header_text", "Search")  # tag  # TODO: DRY duplicate definitions for labels
        else:  # Search active, but no matches
            dpg.set_value("search_header_text", format_match_count(0, 0))  # tag

    # Update tooltip and info panel to update the highlight status.
    # TODO: Currently, this may cause the set of data points considered to be under the mouse cursor to change
    #       the first time this happens at a given mouse position (upon a click in the plot area). Debug this.
    #       If the plot mouse position is one frame out of date (update order?), that would explain it.
    app_state.update_info_panel(wait=wait)
    app_state.update_mouse_hover(force=True, wait=wait)


def interactable_matches() -> np.ndarray:
    """The current matches that can be hovered and selected (`displaystate.interactable`): what selecting the
    search results selects."""
    matches = unbox(search_result_data_idxs_box)
    if app_state.dataset is None:
        return common_utils.make_blank_index_array()
    return displaystate.interactable(app_state.dataset.sorted_entries, matches,
                                     grayed_selectable=app_state.grayed_selectable)


def format_match_count(n_matches: int, n_hidden: int) -> str:
    """The "Search" header's text for a search with `n_matches` matches, `n_hidden` of them hidden by a display
    filter: `"[7 matches, 3 hidden]"`, or `"[no matches]"`."""
    if not n_matches:
        return "[no matches]"
    text = f"[{n_matches} {'match' if n_matches == 1 else 'matches'}"  # plural
    return text + (f", {n_hidden} hidden]" if n_hidden else "]")


def search_field_callback(sender, app_data, user_data):
    """DPG callback for the search field. Runs the search as the user types."""
    update(wait=True)  # more keystrokes are the likely next event, so let the expensive renders wait for them


def update_field_color():
    """Colour the search field by whether the current query found anything. Called per frame."""
    search_string = unbox(search_string_box)
    search_result_data_idxs = unbox(search_result_data_idxs_box)
    if not search_string:
        color = _COLOR_NO_SEARCH  # no search active
    elif len(search_result_data_idxs):
        color = _COLOR_FOUND  # found, green
    else:
        color = _COLOR_NOT_FOUND  # not found, red
    dpg.set_value("search_field_text_color", color)  # tag


# Register on `app_state` so submodules (e.g. `info_panel`) can re-run the search without importing us.
app_state.update_search = update
