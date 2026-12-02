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
           "FIELDS", "Term", "parse_terms", "prepare_authors", "highlight_regexes", "BylinePart", "byline_parts", "format_byline", "added_search_string", "matched_authors", "group_author", "byline_highlight_regex", "abstract_snippet",
           "find_matches",
           "update",
           "interactable_matches",
           "format_match_count",
           "search_field_callback",
           "update_field_color"]

import logging
import collections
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

# What a term searches. A field takes a sigil to type and a prefix to read, both meaning one thing, as `#7` and
# `cluster:7` do. A term with no prefix searches the title, the abstract and the authors together ("text").
FIELDS = ("text", "title", "abstract", "author", "cluster", "year")
_PREFIXES = (("author:", "author"), ("@", "author"), ("title:", "title"), ("^", "title"), ("abstract:", "abstract"),
             ("cluster:", "cluster"), ("#", "cluster"), ("year:", "year"), ("~", "year"))

# A term: a run of non-space characters, or a prefix and a quoted phrase or a parenthesized group, either of which may
# hold spaces. An unclosed quote or parenthesis, as while typing, runs to the end.
_TERM = re.compile(r'[^\s"(]*"[^"]*"?|[^\s"(]*\([^)]*\)?|\S+')

# `group`: which parenthesized group the term came from, numbered from 0, or `None`. An author group must match within
# one author's name, where separate author terms may each match a different author.
Term = collections.namedtuple("Term", ["field", "value", "phrase", "group"], defaults=(False, None))


def parse_terms(search_string: str) -> list[Term]:
    """Split a query into its terms, each a `Term(field, value, phrase)` with `field` one of `FIELDS`.

    Terms are separated by spaces, and every term must match. A prefix applies to its own term. Quotes make a phrase,
    `phrase=True`, which must appear as written where a bare word may appear anywhere: `cat photo` finds
    "photocatalytic", `"cat photo"` only "cat photo". Parentheses give a prefix several terms in any order:
    `^(Fe Mo Cu)` is `^Fe ^Mo ^Cu`, except that an author group must match within one author's name. So `#1 ~2023 @smith ^"hydrogen fermentation"`. A space after a prefix is allowed,
    "title: hydrogen"; a prefix with nothing after it, as while typing, is left out.
    """
    terms = []
    n_groups = 0
    tokens = _TERM.findall(search_string)
    while tokens:
        token = tokens.pop(0)
        field, value = "text", token
        for prefix, prefix_field in _PREFIXES:
            if token[:len(prefix)].lower() == prefix:
                field, value = prefix_field, token[len(prefix):]
                if not value and tokens:  # a space after the prefix, as in "title: hydrogen": the next term is its value
                    value = tokens.pop(0)
                break
        if value.startswith("("):  # a group: each word a term of this field, in any order
            terms.extend(Term(field, word, group=n_groups) for word in value.strip("()").replace('"', "").split())
            n_groups += 1
            continue
        phrase = '"' in value
        value = " ".join(value.replace('"', "").split())
        if value:
            terms.append(Term(field, value, phrase and field not in ("cluster", "year")))
    return terms


# A generational suffix, as a word of a name: "Jr.", "Sr", "II", "III", "IV".
_SUFFIX = re.compile(r"(?:Jr|Sr)\.?,?|I{2,3},?|IV,?", flags=re.IGNORECASE)


def prepare_authors(entry) -> None:
    """Give `entry` its authors in the forms the search and the bylines use, from its `bibtex_author`.

    `entry.author_full_names`: each author's whole name, "Joan Q. Bloggs"; `entry.author_surnames`: each surname,
    "Bloggs"; `entry.author_initials`: the initials of each author's given names, lowercase, "jq", where "Xiao-Ming"
    gives "xm", for matching; `entry.author_display_initials`: the same as a byline writes them, "J. Q.", "X.-M.";
    `entry.author_given_names`: the given names as the record writes them, "Joan Q."; all in the same order.
    `entry.normalized_authors`: the full names, normalized for searching. Empty where the record has no authors, or
    where they cannot be read.

    A generational suffix the record writes among the given names, as in "Bloggs, A. B. Jr.", is moved after the
    surname, where "Bloggs, Jr., A. B." puts it: "A. B. Bloggs Jr.".
    """
    full, surnames, initials, display_initials, given_names = [], [], [], [], []
    for author in getattr(entry, "bibtex_author", None) or []:
        try:
            suffixes = [word for word in author.first if _SUFFIX.fullmatch(word)]
            if suffixes:
                author = type(author)(first=[word for word in author.first if not _SUFFIX.fullmatch(word)],
                                      von=author.von, last=author.last, jr=[*author.jr, *suffixes])
            full_name = common_utils.format_bibtex_author_full(author)
            surname = common_utils.unicodize_basic_markup(common_utils.format_bibtex_author(author))
        except (ValueError, AttributeError, TypeError):  # a name with no surname, or a field that is not a parsed list
            continue
        given_names.append(common_utils.unicodize_basic_markup(" ".join(author.first)))
        given = common_utils.strip_diacritics(given_names[-1])
        full.append(full_name)
        surnames.append(surname)
        initials.append("".join(part[0] for part in re.split(r"[\s\-.]+", given) if part).lower())
        # A word per name, its hyphenated parts kept together: "John Ronald" -> "J. R.", "Xiao-Ming" -> "X.-M.".
        display_initials.append(" ".join("-".join(f"{part[0].upper()}." for part in word.split("-") if part)
                                         for word in re.split(r"[\s.]+", given) if word.strip("-")))
    entry.author_full_names, entry.author_surnames, entry.author_initials = full, surnames, initials
    entry.author_display_initials, entry.author_given_names = display_initials, given_names
    entry.normalized_authors = common_utils.normalize_search_string("; ".join(full))


# A phrase naming its abbreviation: "fast weight programmer (FWP)".
_ABBREVIATED = re.compile(r"\s*(.*?)\s*\(([^()]+)\)\s*")


def _phrase_pattern(phrase: str) -> str:
    """The regex a quoted phrase matches, for finding it and for highlighting it alike.

    Its words in order, separated by spaces or hyphens, so "chain of thought" finds "chain-of-thought"; a plural "s"
    on its last word left off, so "LLM agents" finds "LLM agent" too; case-sensitively where it carries an uppercase
    letter. A phrase ending in an abbreviation in parentheses matches either half: the long form so, or the
    abbreviation alone as a whole word, with its case and an optional plural "s".
    """
    maybe_parts = _ABBREVIATED.fullmatch(phrase)
    long_form, maybe_abbreviation = (maybe_parts.group(1), maybe_parts.group(2).strip()) if maybe_parts else (phrase, None)
    words = [common_utils.normalize_search_string(word) for word in re.split(r"[\s\-]+", long_form) if word]
    alternatives = []
    if words:
        last = words[-1]
        if len(last) > 3 and last.endswith("s") and not last.endswith("ss"):  # the stem finds the singular and the plural
            words[-1] = last[:-1]
        body = r"[\s\-]+".join(common_utils.search_fragment_to_highlight_regex_fragment(word) for word in words)
        lowercase = " ".join(words).lower() == " ".join(words)
        alternatives.append(f"(?i:{body})" if lowercase else body)
    if maybe_abbreviation:
        abbreviation = common_utils.normalize_search_string(maybe_abbreviation)
        alternatives.append(rf"\b{common_utils.search_fragment_to_highlight_regex_fragment(abbreviation)}s?\b")
    return f"(?:{'|'.join(alternatives)})"


def highlight_regexes(search_string: str, field: str):
    """The highlight patterns for what `search_string` looks for in `field` ("title", "abstract" or "author"): its
    terms with no prefix, and those prefixed with that field, as `common_utils.compile_search_highlight_regexes` gives
    them. `(None, None)` where none applies."""
    pieces = []  # (normalized text, regex) of each fragment and phrase
    for term in parse_terms(search_string):
        if term.field not in ("text", field):
            continue
        if term.phrase:  # carries its own case rule (`_phrase_pattern`), so it goes with the case-sensitive pieces
            pieces.append((term.value, _phrase_pattern(term.value), True))
        else:
            fragment = common_utils.normalize_search_string(term.value)
            pieces.append((fragment, common_utils.search_fragment_to_highlight_regex_fragment(fragment),
                           fragment.lower() != fragment))
    if not pieces:
        return None, None
    # Longest first, so that where two share a stretch the alternation takes the whole of the longer, as
    # `common_utils.compile_search_highlight_regexes` does. A fragment carrying an uppercase letter is case-sensitive.
    pieces.sort(key=lambda piece: -len(piece[0]))
    case_sensitive = [regex for _text, regex, sensitive in pieces if sensitive]
    case_insensitive = [regex for _text, regex, sensitive in pieces if not sensitive]
    return (re.compile(f"({'|'.join(case_sensitive)})") if case_sensitive else None,
            re.compile(f"({'|'.join(case_insensitive)})", re.IGNORECASE) if case_insensitive else None)


BylinePart = collections.namedtuple("BylinePart", ["text", "maybe_query", "highlighted", "toggle", "group"],
                                    defaults=(None, False, False, False))


def byline_parts(entry, matched: dict[int, bool], *, maybe_group_author: int | None = None, year: bool = True,
                 expanded: bool = False) -> list[BylinePart]:
    """`entry`'s byline, in parts: each a `BylinePart(text, maybe_query, highlighted, toggle, group)`, the query being
    the search a click on that part runs (an author, as `@"J. Q. Bloggs"`, the exact form; the year, as `~2021`),
    `highlighted` marking an author the search matched, `toggle` a part that stands for authors left out ("et al.",
    "…"), or in the expanded byline, the part that shortens it again, and `group` the author whose group `entry` is in.
    Joined, the texts are `format_byline`'s byline.

    `matched`: which of `entry`'s authors the search matched, and whether in their given names, from
               `matched_authors`; `{}` for the plain byline.
    `maybe_group_author`: the index of the author whose group `entry` is in while grouping by author (`group_author`),
                          shown in the byline as a matched author is, with or without a search.
    `year`: whether to end with the year, "(2021)". A view showing the year elsewhere leaves it out.
    `expanded`: every author, ending with a toggle, "fewer", after the year.

    The last author, where the byline shows them right after the one before, follows an "and": "I. Adler and Y. Shani",
    "K. Hartley, M. Hayak and U. Ko".

    Every author the byline names is shown with their given names, in full where the search matched in them and as
    initials otherwise. With no author matched, the short byline: "J. Q. Bloggs", "J. Bloggs and B. Berg", "J. Bloggs et
    al.". With matches, the first author and each matched one, "…" standing for two or more authors left out between them or after
    the last, a single one being shown: "A. Aaltonen, …, J. R. Smith, …", or "A. Aaltonen, …, John Smith, …" for
    `@john`; "I. Adler, Y. Shani" for `@adler`.
    """
    surnames = getattr(entry, "author_surnames", [])
    display_initials = getattr(entry, "author_display_initials", [""] * len(surnames))
    given_names = getattr(entry, "author_given_names", [""] * len(surnames))

    def author(k: int) -> BylinePart:
        given = given_names[k] if matched.get(k) else display_initials[k]
        name = f"{given} {surnames[k]}" if given else surnames[k]
        query = f'@"{display_initials[k]} {surnames[k]}"' if display_initials[k] else f'@"{surnames[k]}"'
        return BylinePart(name, query, k in matched, group=k == maybe_group_author)

    shown_authors = {*matched, *([maybe_group_author] if maybe_group_author is not None else [])}

    parts = []
    if not surnames:  # no authors to read: the importer's byline, which says so
        parts.append(BylinePart(entry.author))
    elif expanded:
        last = len(surnames) - 1
        for k in range(len(surnames)):
            if k:
                parts.append(BylinePart(" and " if k == last else ", "))
            parts.append(author(k))
    elif not shown_authors:
        parts.append(author(0))
        if len(surnames) == 2:
            parts.extend([BylinePart(" and "), author(1)])
        elif len(surnames) > 2:
            parts.extend([BylinePart(" "), BylinePart("et al.", toggle=True)])
    else:
        # An ellipsis standing for one author takes about the room of the name, so that author is shown instead.
        shown = sorted({0, *shown_authors})
        last = len(surnames) - 1
        shown = sorted({*shown, *(a + 1 for a, b in zip(shown, shown[1:]) if b == a + 2),
                        *([last] if shown[-1] == last - 1 else [])})
        previous = None
        for k in shown:
            if previous is not None:
                parts.extend([BylinePart(", "), BylinePart("…", toggle=True), BylinePart(", ")] if k > previous + 1
                             else [BylinePart(" and " if k == last else ", ")])
            parts.append(author(k))
            previous = k
        if previous < len(surnames) - 1:
            parts.extend([BylinePart(", "), BylinePart("…", toggle=True)])
    if year and str(entry.year).strip():
        maybe_year = displaystate.year_of(entry)
        parts.extend([BylinePart(" ("), BylinePart(str(entry.year), f"~{maybe_year}" if maybe_year is not None else None),
                      BylinePart(")")])
    if expanded and len(surnames) > 2:
        parts.extend([BylinePart("  "), BylinePart("fewer", toggle=True)])
    return parts


def format_byline(entry, matched: dict[int, bool], *, maybe_group_author: int | None = None,
                  year: bool = True) -> tuple[str, list[str]]:
    """`entry`'s byline as text, as `byline_parts` describes it, and the matched authors' names as it shows them, to
    highlight: "A. Aaltonen, …, J. R. Smith, … (2021)" and `["J. R. Smith"]`. With no author matched, the short byline,
    "A. Aaltonen et al. (2021)", and nothing to highlight.

    `matched`, `maybe_group_author`: as for `byline_parts`; the group's author is shown, and not highlighted.
    `year`: whether to end with the year.
    """
    parts = byline_parts(entry, matched, maybe_group_author=maybe_group_author, year=year)
    return "".join(part.text for part in parts), [part.text for part in parts if part.highlighted]


def added_search_string(term: str, current: str, *, add: bool) -> str:
    """The search a link runs for `term`: `term` alone, or with `add`, `term` added to the `current` search as one more
    term, narrowing it."""
    return f"{current.rstrip()} {term}" if add and current.strip() else term


# A fragment made of initials alone: "Y.", "X.-M.", "J.R.", "J. Q."
_INITIALS = re.compile(r"(?:[^\W\d_]\.[\s\-]*)+")


def _initials_letters(text: str) -> str:
    """The letters of initials as written, lowercase, in order: "Y.-T." -> "yt", "J. R." -> "jr"."""
    return "".join(re.findall(r"[^\W\d_](?=\.)", common_utils.strip_diacritics(text))).lower()


def _author_term_matches(term: Term, entry, k: int) -> bool:
    """Whether `term` matches `entry`'s author number `k`: a fragment or a phrase somewhere in their full name,
    case-sensitively where it carries an uppercase letter.

    An author term written as initials alone matches the initials of the given names from the first on, so "Y." finds
    "Yu-Ting" and "Y.-T." alike, and "T." finds neither. In quotes, initials must be all of them: `@"Y. Wang"` is an
    author whose initials are exactly "Y." and whose name holds "Wang", which leaves "Y.-T. Wang" out.
    """
    if term.field == "author":
        if not term.phrase and _INITIALS.fullmatch(term.value):
            return entry.author_initials[k].startswith(_initials_letters(term.value))
        words = term.value.split()
        initials_words = [word for word in words if _INITIALS.fullmatch(word)]
        if term.phrase and initials_words:
            if entry.author_initials[k] != _initials_letters(" ".join(initials_words)):
                return False
            rest = [word for word in words if word not in initials_words]
            return all(_name_holds(word, entry.author_full_names[k]) for word in rest)
    return _name_holds(term.value, entry.author_full_names[k])


def _name_holds(value: str, name: str) -> bool:
    """Whether `name` holds `value`, normalized for searching, case-sensitively where `value` carries an uppercase
    letter."""
    value, name = common_utils.normalize_search_string(value), common_utils.normalize_search_string(name)
    return value in name if value.lower() != value else value in name.lower()


def _author_groups(terms: list[Term], fields: tuple) -> list[list[Term]]:
    """`terms` in `fields` gathered into the sets that must each match within one author: a parenthesized group
    together, every other term on its own."""
    groups = collections.defaultdict(list)
    singles = []
    for term in terms:
        if term.field not in fields:
            continue
        if term.group is not None:
            groups[term.group].append(term)
        else:
            singles.append([term])
    return list(groups.values()) + singles


def _authors_match(entry, author_groups: list[list[Term]]) -> bool:
    """Whether every one of `author_groups` matches within some single author of `entry`."""
    n = len(getattr(entry, "author_full_names", []))
    return all(any(all(_author_term_matches(term, entry, k) for term in group) for k in range(n))
               for group in author_groups)


def matched_authors(entry, search_string: str) -> dict[int, bool]:
    """Which of `entry`'s authors `search_string` matches: those within whose name an author term, an author group, or
    a term with no prefix matches. A dict from an index into `entry.author_full_names` to whether a fragment or a
    phrase of the search matched in that author's given names, in which case a byline shows them in full; in order.
    """
    groups = _author_groups(parse_terms(search_string), ("author", "text"))
    n = len(getattr(entry, "author_full_names", []))
    matched = {}
    for k in range(n):
        matching = [group for group in groups if all(_author_term_matches(term, entry, k) for term in group)]
        if matching:
            matched[k] = any(_matches_given_names(term, entry, k) for group in matching for term in group)
    return matched


def group_author(entry, grouping: str) -> int | None:
    """While grouping by author (`grouping`), the index of the author whose group `entry` is in, which a byline shows
    to say why the record is under that heading; else `None`."""
    return getattr(entry, "author_group_index", None) if displaystate.groups_are_authors(grouping) else None


def _matches_given_names(term: Term, entry, k: int) -> bool:
    """Whether `term`, a fragment or a phrase but not initials, matches in `entry`'s author number `k`'s given names."""
    if not term.phrase and _INITIALS.fullmatch(term.value):
        return False
    return _name_holds(term.value, entry.author_given_names[k])


def byline_highlight_regex(matched_names: list[str]):
    """The pattern to highlight in a byline from `format_byline`: each matched author's name as it shows it, whole,
    which says that author matched, wherever in the full name the match was. `None` where no author matched."""
    if not matched_names:
        return None
    return re.compile(f"({'|'.join(re.escape(name) for name in matched_names)})")


def abstract_snippet(entry, regexes, *, context: int = 40) -> str | None:
    """The stretch of `entry`'s abstract around its first match, for a view that shows no abstract: cut at spaces, with
    "…" where it was cut, as "…uses chain-of-thought prompting to…". `None` where the abstract has no match.

    `regexes`: the patterns for the abstract, from `highlight_regexes(search_string, "abstract")`.
    `context`: about how many characters to keep on each side of the match.
    """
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

    The query is a list of terms (`parse_terms`), and an entry matches when every term does:

      - A term with no prefix is a fragment of the title, the abstract or the authors; `@` or `author:`, `title:` and
        `abstract:` narrow it to one of them, and `^` is short for `title:`. A fragment must appear somewhere in its field, in any order with the
        others, and one carrying an uppercase letter matches case-sensitively. So "cat photo" finds
        "photocatalytic". See `common_utils.make_search_matcher`.
      - A quoted term is a phrase, its words in order: `"cat photo"` finds "cat photo" and not "photocatalytic".
        Hyphens and spaces count alike, a plural on its last word is left off, and a phrase ending in an
        abbreviation in parentheses finds either half: `"fast weight programmer (FWP)"`.
      - Parentheses give a prefix several terms, in any order: `^(Fe Mo Cu)`.
      - `#` or `cluster:` and a number takes in that cluster's entries, `~` or `year:` and a year that year's. Either
        takes a range, with a dash, and an open end leaves out its number: `"#7-9"`, `"~2019-2022"`, `"~2019-"`,
        `"~-2015"`. `"#misc"` matches Misc, which has no number, and `"~none"` the entries with no year.

    So `#1 ~2023 @smith title:"hydrogen fermentation"` finds the entries of cluster 1 from 2023 with a Smith among
    their authors and both words in their title.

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

    terms = parse_terms(search_string)
    if not terms:  # a prefix alone, while typing, is nothing to look for yet
        return common_utils.make_blank_index_array()

    # Every term narrows the result. The fragment and phrase terms are gathered by field, each field one matcher over
    # them, which is the same AND.
    # TODO: With `raven.librarian.hybridir.HybridIR`, we could integrate also a semi-intelligent (keyword + semantic) fulltext search here. Think about the GUI, as the classic mode is useful too.
    entries = dataset.sorted_entries
    mask = np.ones(len(entries), dtype=bool)
    terms_by_field = collections.defaultdict(list)
    for term in terms:
        if term.field in ("cluster", "year"):
            mask &= _range_mask(entries, term)
        else:
            terms_by_field[term.field].append(term)
    if "author" in terms_by_field:  # matched author by author, so that a group can ask for one author
        author_groups = _author_groups(terms_by_field.pop("author"), ("author",))
        mask &= np.fromiter((_authors_match(entry, author_groups) for entry in entries), dtype=bool, count=len(entries))
    for field, field_terms in terms_by_field.items():
        matches_search = _make_matcher(field_terms)
        mask &= np.fromiter((matches_search(_text_of(entry, field)) for entry in entries), dtype=bool, count=len(entries))
    # The dtype is explicit because these are used to slice with, and NumPy types an empty list as
    # float64 — which a search that matched nothing produces, and which raises when indexed with.
    return np.flatnonzero(mask).astype(np.int64)


def _make_matcher(terms: list[Term]):
    """A predicate `matches(text) -> bool` for fragment and phrase `terms`: every fragment somewhere in `text`,
    case-sensitively where it carries an uppercase letter, and every phrase as `_phrase_pattern` matches it."""
    matches_fragments = common_utils.make_search_matcher(" ".join(term.value for term in terms if not term.phrase))
    phrases = [re.compile(_phrase_pattern(term.value)) for term in terms if term.phrase]

    def matches(text: str) -> bool:
        return matches_fragments(text) and all(phrase.search(text) for phrase in phrases)
    return matches


def _text_of(entry, field: str) -> str:
    """What a fragment term in `field` is matched against: `entry`'s normalized text of that field."""
    if field == "author":
        return getattr(entry, "normalized_authors", "")
    if field == "title":
        return entry.normalized_title
    if field == "abstract":
        return getattr(entry, "normalized_abstract", "")
    return f"{entry.normalized_title}\n{getattr(entry, 'normalized_abstract', '')}\n{getattr(entry, 'normalized_authors', '')}"


def _range_mask(entries, term: Term) -> np.ndarray:
    """Which of `entries` a cluster or year term takes in: a number, or a range of them with a dash, an open end
    leaving out its number ("7", "7-9", "2019-", "-2015"); "misc" for Misc, which has no number, and "none" for the
    entries with no year. A value that is none of these takes in nothing."""
    value = term.value.lower()
    if term.field == "cluster":
        def value_of(entry):  # by the importer's cluster, so a cluster the purity cutoff shows as Misc is found by its number
            return entry.cluster_id if entry.cluster_id >= 0 else None
        if value == "misc":
            return np.fromiter((entry.cluster_id == -1 for entry in entries), dtype=bool, count=len(entries))
    else:
        value_of = displaystate.year_of
        if value == "none":
            return np.fromiter((displaystate.year_of(entry) is None for entry in entries), dtype=bool, count=len(entries))
    maybe_match = re.fullmatch(r"(\d+)?(-)?(\d+)?", value)
    if maybe_match is None or maybe_match.group(1) is None and maybe_match.group(3) is None:
        return np.zeros(len(entries), dtype=bool)
    first, dash, last = maybe_match.groups()
    low = int(first) if first is not None else -math.inf
    high = int(last) if last is not None else (math.inf if dash else low)
    return np.fromiter(((v := value_of(entry)) is not None and low <= v <= high for entry in entries),
                       dtype=bool, count=len(entries))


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
