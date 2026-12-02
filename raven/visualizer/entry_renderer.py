"""Shared rendering vocabulary for the annotation tooltip and the info panel.

The annotation tooltip (`annotation.py`) and the item information panel
(`info_panel.py`) share the data-gathering layer; this module collects what
they have in common. The search highlighting they also share is not
Visualizer-specific, and lives in `raven.common.utils`.

The two consumers diverge on *what* they render per item — the tooltip shows
compact icon-decorated titles, the info panel shows full per-item button rows
with abstracts and produces a clipboard report — so this module deliberately
stops at the data layer. It does not own DPG widgets.

Public API:

  - `get_entries_for_selection(data_idxs, *, sort_key, max_n)` — gather items
    by cluster, sorted within each cluster (`reference_order` by default). Returns
    `(entries_by_cluster, format_cluster_annotation)` where the formatter is a
    closure that yields `(cluster_title, cluster_keywords, cluster_content,
    more)` for a given cluster ID, `cluster_keywords` as `format_cluster_keywords`'s
    lines (`[]` where there are none); `themes_only=True` passes through to it.
  - `reference_order(entry)` — the sort key of a reference list: authors (or
    the title, when there are none), then year, then title.
  - `text_fonts()` — the italic, bold and bold italic faces titles and abstracts
    are drawn in, by style, for `raven.common.gui.highlighttext`.
  - `order_cluster_ids(cluster_ids)` — sort ascending with the misc group
    (cluster `-1`) moved to the end.
  - `format_dataset_purity(file_content)`, `format_cluster_purity(file_content,
    cluster_id)` — the importer's cluster purity, in words.
  - `format_cluster_keywords(file_content, cluster_id)` — a cluster's keywords as
    shown, as `(caption, text)` lines: its themes and terms where the dataset has both,
    else its label; `format_keyword_lines` puts them on one line of text.
    `format_group_keywords(file_content, grouping, group)` is the same for a year too.

Cross-module state read via `app_state`:
  `dataset` (for `sorted_entries`, `file_content.keywords_available`, and
  `file_content.vis_keywords_by_cluster`).
"""

__all__ = ["reference_order", "text_fonts", "format_year_prefix", "get_entries_for_selection",
           "format_group_title", "format_selection_heading", "order_cluster_ids",
           "PURITY_EXPLANATION", "format_dataset_purity", "format_cluster_purity",
           "format_cluster_keywords", "format_group_keywords", "format_keyword_lines"]

import collections
import math

from unpythonic.env import env

from ..common import keyphrases
from ..common import utils as common_utils
from ..common.gui import utils as guiutils

from . import config as visualizer_config
from . import displaystate

from .app_state import app_state


def reference_order(entry) -> tuple:
    """The sort key of a reference list for an entry of `sorted_entries`: authors, then year, then title.

    A record with no authors sorts by its title in their place, as a reference list puts it, and by its
    abstract where it has no title either. Within each criterion a blank sorts after every non-blank value,
    so an undated work follows the dated ones by the same authors. Ties fall to the title, then the
    abstract's opening, and last to `data_idx`, so the order is fully determined however much of a record
    is blank.

    Ignores case, diacritics and surrounding whitespace, so `Sá` sorts before `Sipos`. A field the entry
    lacks counts as blank.

    The key is kept on the entry, as `reference_key`, so a later sort reuses it.
    """
    # Every info panel build sorts the whole selection, so the key is computed once per record and kept:
    # computed per build, stripping the diacritics was most of a large selection's build time.
    try:
        return entry.reference_key
    except AttributeError:
        pass

    def text(field, max_chars=None):
        value = str(getattr(entry, field, ""))
        if max_chars is not None:  # the abstract only breaks ties, so its opening is enough
            value = value[:max_chars]
        return common_utils.strip_diacritics(value).strip().casefold()

    def blank_last(value):
        return (value == "", value)

    author, year, title, abstract = text("author"), text("year"), text("title"), text("abstract", max_chars=200)
    sort_as = author or title or abstract
    key = (blank_last(sort_as), blank_last(year), blank_last(title), blank_last(abstract),
           getattr(entry, "data_idx", 0))
    try:
        entry.reference_key = key
    except AttributeError:  # an entry that takes no attributes, such as a namedtuple: computed each time
        pass
    return key


def text_fonts() -> dict:
    """The faces titles and abstracts are drawn in besides the regular one, by style, as
    `raven.common.gui.highlighttext.add_highlighted_text` takes them: italic, bold and bold italic. Loaded on first
    use and cached."""
    def load(variant):
        return guiutils.load_extra_font(app_state.themes_and_fonts, visualizer_config.gui_config.font_size,
                                        "OpenSans", variant)[1]
    return {"italic": load("Italic"), "bold": load("Bold"), "bold_italic": load("BoldItalic")}


def format_year_prefix(entry) -> str | None:
    """`entry`'s year as a title shows it in front, `"(2022)"`, or `None` for a record with no year."""
    maybe_year = displaystate.year_of(entry)
    return f"({maybe_year})" if maybe_year is not None else None


def get_entries_for_selection(data_idxs, *, sort_key=reference_order, max_n=None, dataset=None,
                              grouping=displaystate.CLUSTER):
    """Gather item data for visualization, grouped by cluster, by year or by author.

    `data_idxs`: `list`, the selection of items to include in the report. Item indices into `sorted_xxx`.
    `sort_key`: the order within each group, as a key function on an entry of `sorted_entries`.
    `max_n`: `int`, how many entries can be displayed reasonably. Default `None` means no limit.
    `dataset`: the dataset to read entries from. Defaults to the live `app_state.dataset`. Background workers pass an
               explicitly captured snapshot, so that a concurrent `open_file` swap can't make `data_idxs` (computed
               against one dataset) index into a different dataset's `sorted_entries`.

    `grouping`: what to group by, one of `displaystate.GROUPINGS` (`displaystate.group_of`). A year group is titled
                with its year, an author group with the author's name, and neither carries keywords unless the dataset
                has them for years.

    Return value is... complicated, see `annotation._render_worker` and `info_panel._update_info_panel` for usage examples.
    """
    dataset = dataset if dataset is not None else app_state.dataset

    # Gather the relevant entries from the vis data.
    entries_by_cluster = collections.defaultdict(lambda: list())
    for data_idx in data_idxs:  # item indices into `sorted_xxx`
        entry = dataset.sorted_entries[data_idx]
        entries_by_cluster[displaystate.group_of(entry, grouping)].append((data_idx, entry))

    # Order within each cluster: by default, as a reference list is ordered.
    for entries_in_this_cluster in entries_by_cluster.values():
        entries_in_this_cluster.sort(key=lambda e: sort_key(e[1]))  # e: `(data_idx, entry)`

    # If `max_n` is enabled, determine how many entries we can display from each cluster to approximately match the total count.
    # But display at least one entry from each cluster.
    if max_n is not None:
        n_clusters_in_selection = len(entries_by_cluster)
        if n_clusters_in_selection > 0:
            max_entries_per_cluster = math.ceil(max_n / n_clusters_in_selection)
        else:
            max_n = None

    def format_cluster_annotation(cluster_id, *, themes_only=False):
        # The metadata for the group. Misc has no keywords computed, and a year has them only in a dataset imported with
        # them.
        cluster_title = format_group_title(cluster_id, grouping, dataset=dataset)
        if cluster_id != -1 and dataset.file_content.keywords_available:
            cluster_keywords = format_group_keywords(dataset.file_content, grouping, cluster_id, themes_only=themes_only)
        else:
            cluster_keywords = []

        # The entries themselves. Leave only the first few if there are too many to display.
        entries = entries_by_cluster[cluster_id]
        more = ""  # nothing was cut, until something is; also the answer when there is no limit at all
        if max_n is not None:
            # TODO: How to compact this in the worst case? Many clusters, with 3 data points in each -> will render 3 * n_clusters entries.
            n_extra_entries = len(entries) - max_entries_per_cluster
            if n_extra_entries > 0:
                if n_extra_entries < 3:  # less pedantic to avoid cutting if there are just 1 or 2 more entries than the limit would allow
                    pass
                else:  # >=3 extra entries, cut at the original limit
                    entries = entries[:max_entries_per_cluster]
                    more = f"[...{n_extra_entries} more entries in {cluster_title}...]"
        cluster_content = entries

        return cluster_title, cluster_keywords, cluster_content, more

    return entries_by_cluster, format_cluster_annotation


def format_group_title(group: int, grouping: str, *, dataset=None) -> str:
    """A group's heading as the tooltip and the info panel show it: `"#42"` or `"Misc"` for a cluster, `"2022"` or
    `"No year"` for a year, `"Joan Q. Bloggs"` or `"Others"` for an author (`displaystate.group_of`).

    `dataset`: where an author's name is read from (`dataset.prolific_authors`); the live `app_state.dataset` if not
               given.
    """
    if grouping == displaystate.YEAR:
        return str(group) if group != -1 else "No year"
    if displaystate.groups_are_authors(grouping):
        if group == -1:
            return "Others"
        dataset = dataset if dataset is not None else app_state.dataset
        return dataset.prolific_authors.names[group]
    return f"#{group}" if group != -1 else "Misc"


def format_selection_heading(n_items: int, cluster_ids, *, grouping: str = displaystate.CLUSTER) -> str:
    """The info panel's heading for a selection: `"[1274 items total in 68 clusters + Misc]"`, or by year,
    `"[1274 items total in 12 years + No year]"`, or by author, `"[1274 items total in 40 authors + Others]"`.

    `n_items`: how many items are selected.
    `cluster_ids`: the groups they are in (`displaystate.group_of` under `grouping`); `-1` is Misc, no year or Others,
                   which is named rather than counted, not being one of the numbers.
    """
    cluster_ids = set(cluster_ids)
    has_misc = -1 in cluster_ids
    n_clusters = len(cluster_ids - {-1})
    noun = "year" if grouping == displaystate.YEAR else "author" if displaystate.groups_are_authors(grouping) else "cluster"
    parts = []
    if n_clusters:
        parts.append(f"{n_clusters} {noun}{'s' if n_clusters != 1 else ''}")
    if has_misc:
        parts.append(format_group_title(-1, grouping))
    return f"[{n_items} item{'s' if n_items != 1 else ''} total in {' + '.join(parts)}]"


def order_cluster_ids(cluster_ids, *, maybe_ranking=None):
    """Sort `cluster_ids` ascending, or in the order of `maybe_ranking`, with the misc group (`-1`) moved to the end.

    `maybe_ranking`: the groups in the order to show them, such as `colorscale.ranked_groups` gives in a ranked
                     grouping (size, purity, the authors); one not in it comes after those that are, ascending. `None`
                     sorts ascending.

    Returns a new list. Duplicate IDs are removed.
    """
    rank_of = {cluster_id: rank for rank, cluster_id in enumerate(maybe_ranking or ())}
    out = sorted(set(cluster_ids), key=lambda c: (c == -1, rank_of.get(c, len(rank_of)), c))
    return out


#: What cluster purity means, and what the purity cutoff does; the tooltip of the readouts and the slider.
PURITY_EXPLANATION = ("Cluster purity: of a record's closest neighbours in meaning, the share in its own cluster.\n"
                      "The line gives the average over every record in a cluster; each cluster's header gives its own.\n"
                      "\n"
                      "The clusters at or above the cutoff keep their colours; the rest are shown as Misc, on the map\n"
                      "and in the info panel. With the size cutoff, this narrows the map to the clusters worth reading.\n"
                      "At 0%, every cluster is shown as itself. Ctrl+click the slider to type a value.")


def format_dataset_purity(file_content) -> str | None:
    """The dataset's cluster purity as a short readout, or `None` for a dataset that does not record it.

    `PURITY_EXPLANATION` is what it means, for a tooltip.

    `file_content`: a loaded dataset file (`dataset.file_content`). Datasets imported before purity was measured
                    lack it, as does one where no record is in a cluster.
    """
    maybe_purity = getattr(file_content, "dataset_purity", None)
    if maybe_purity is None:
        return None
    return f"Purity {maybe_purity:.0%}"


def format_cluster_purity(file_content, cluster_id: int) -> str | None:
    """Cluster `cluster_id`'s purity, as `"purity 62%"`, or `None` where there is none to show.

    `None` for the Misc group (-1), for a dataset that does not record purity, and for a cluster whose purity is
    undefined (a cluster of one). `format_dataset_purity` is the sentence that says what the number means.
    """
    purities = getattr(file_content, "cluster_purities", None)
    if cluster_id < 0 or purities is None or cluster_id >= len(purities) or purities[cluster_id] is None:
        return None
    return f"purity {purities[cluster_id]:.0%}"


def _keyword_source(file_content, grouping: str):
    """Where `grouping`'s keywords are in `file_content`, as `env(index, labels, llm_lists, phrase_lists, umbrella,
    shared)`, `index` mapping a group to its position in the lists; or `None` where the dataset has none for it."""
    if displaystate.groups_are_clusters(grouping):
        return env(index=lambda cluster_id: cluster_id,
                   labels=file_content.vis_keywords_by_cluster,
                   llm_lists=getattr(file_content, "cluster_llm_keywords", None),
                   phrase_lists=getattr(file_content, "cluster_keyword_lists", None),
                   umbrella=visualizer_config.clusters_keyword_umbrella_fraction,
                   shared=visualizer_config.clusters_keyword_shared_fraction,
                   shown=visualizer_config.clusters_keyword_shown)
    maybe_years = getattr(file_content, "year_keywords", None)
    if grouping == displaystate.YEAR and maybe_years is not None:
        positions = {year: k for k, year in enumerate(maybe_years["years"])}
        return env(index=lambda year: positions.get(year, -1),
                   labels=maybe_years["keywords"],
                   llm_lists=maybe_years["llm_keywords"],
                   # Its most characteristic phrases, where the dataset has them: a year's commonest phrases are its
                   # field's standing vocabulary.
                   phrase_lists=(maybe_years["salient"] if maybe_years.get("salient") is not None
                                 else maybe_years["keyword_lists"]),
                   umbrella=visualizer_config.years_keyword_umbrella_fraction,
                   shared=visualizer_config.years_keyword_shared_fraction,
                   shown=visualizer_config.years_keyword_shown)
    return None


def format_cluster_keywords(file_content, cluster_id: int, *, n: int | None = None,
                            themes_only: bool = False) -> list[tuple[str | None, str]]:
    """Cluster `cluster_id`'s keywords as the panel and the tooltip show them, as lines of `(caption, text)`;
    `format_group_keywords` for a cluster, which see."""
    return format_group_keywords(file_content, displaystate.CLUSTER, cluster_id, n=n, themes_only=themes_only)


def format_group_keywords(file_content, grouping: str, group: int, *, n: int | None = None,
                          themes_only: bool = False) -> list[tuple[str | None, str]]:
    """The keywords of cluster or year `group`, under `grouping`, as the panel and the tooltip show them, as lines of
    `(caption, text)`; `[]` where the dataset has none for it, as for a year in a dataset imported without them.

    `file_content`: a loaded dataset file (`dataset.file_content`).
    `n`: how many keywords a line shows; `clusters_keyword_shown` or `years_keyword_shown` in
         `raven.visualizer.config` if not given.
    `themes_only`: show the Themes line alone where the cluster has one, and its Quoted line where it has not; for a
                   tooltip crowded with clusters.

    Where the dataset has both the LLM's keywords and the phrases (`"hybrid"`, or `"llm"` with the evidence on), up to
    two lines: `("Themes", ...)`, the LLM's keywords, which name what the group's papers share, without those it gave
    too many groups to tell this one apart (`keyphrases.without_umbrella_terms`); and `("Quoted", ...)`, the
    phrases, which quote what the papers say, without a phrase that repeats a theme. Each is left out where it would
    be empty, so a group with neither has no lines. Otherwise `[(None, "[keyword0, ...]")]`, the group's label.
    """
    maybe_source = _keyword_source(file_content, grouping)
    if maybe_source is None:
        return []
    position = maybe_source.index(group)
    if n is None:
        n = maybe_source.shown

    def at(maybe_lists):
        return list(maybe_lists[position]) if maybe_lists is not None and 0 <= position < len(maybe_lists) else []

    if maybe_source.llm_lists is None or maybe_source.phrase_lists is None:  # one list only: the label says it
        label = at(maybe_source.labels)
        return [(None, f"[{', '.join(label)}]")] if label else []

    themes = [t for t in at(_distinctive_llm_keywords(file_content, grouping)) if t != "<unknown topic>"][:n]
    phrases = at(maybe_source.phrase_lists)
    display = getattr(file_content, "keyphrase_display", None) or {}
    # A small cluster may have no phrase left that a theme does not already say.
    terms = keyphrases.lead_with(themes, phrases, len(themes) + n, display=display, nested=False)[len(themes):]
    lines = ([("Themes", ", ".join(themes))] if themes else []) + ([("Quoted", ", ".join(terms))] if terms else [])
    if themes_only and themes:
        return lines[:1]
    return lines


def format_keyword_lines(lines: list[tuple[str | None, str]]) -> str:
    """`format_cluster_keywords`'s lines as one line of text, as a copied report shows them: "Themes: ...; Quoted: ..."."""
    return "; ".join(f"{caption}: {text}" if caption else text for caption, text in lines)


# One dataset's LLM keywords without the corpus-wide ones, per kind of group, kept for the dataset loaded last: every
# tooltip and panel build asks, and the answer needs every group's list. Keyed by identity, so a newly loaded dataset
# is computed afresh; holding the object keeps its identity from being reused.
_distinctive_cache: list = [None, {}]  # [file_content, {"clusters" or "years": its lists}]

def _distinctive_llm_keywords(file_content, grouping: str = displaystate.CLUSTER):
    """The LLM's keywords for `grouping`'s groups without the terms it gave too many of them, the terms other groups
    share too moved after the group's own but for the first two (`keyphrases.shared_last`), and each written as the
    corpus writes it (`keyphrases.display_forms`); or `None`."""
    if _distinctive_cache[0] is not file_content:
        _distinctive_cache[:] = [file_content, {}]
    kind = "clusters" if displaystate.groups_are_clusters(grouping) else grouping
    if kind not in _distinctive_cache[1]:
        maybe_source = _keyword_source(file_content, grouping)
        lists = maybe_source.llm_lists if maybe_source is not None else None
        display = getattr(file_content, "keyphrase_display", None) or {}
        _distinctive_cache[1][kind] = ([keyphrases.display_forms(terms, display) for terms in keyphrases.shared_last(
                                            keyphrases.without_umbrella_terms(lists, threshold_fraction=maybe_source.umbrella),
                                            shared_fraction=maybe_source.shared)]
                                       if lists is not None else None)
    return _distinctive_cache[1][kind]
