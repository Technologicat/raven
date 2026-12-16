"""A table of the clusters, the years or the prolific authors, for a spreadsheet or an article: each with its size and
its keywords.

The table follows the map's colouring: by cluster, the clusters in number order; by size or purity, the same clusters
ranked, the largest or the purest first; by year, the years; by author, the prolific authors. Each row carries a few example titles, picked from the
group's core outwards, or every title, in which case a spreadsheet becomes a row per record. Written in the format the
file's extension names: a spreadsheet (`.xlsx`, `.ods`, `.tsv`, by `raven.common.tabular`), or a document with a section
per group (`.md`, `.docx`, `.odt`, by `raven.common.docwrite`).

No DPG: the rows are a pure function of the dataset, and the save dialog lives in `app.py`.
"""

__all__ = ["FORMATS", "N_EXAMPLES", "example_records",
           "Filters", "Scope", "export_scope",
           "group_table", "group_document", "paper_table", "save"]

import collections
from collections.abc import Collection, Iterable
import dataclasses
import pathlib
import re

import numpy as np

from ..common import docwrite
from ..common import keyphrases
from ..common import tabular
from ..common.text import emphasis

from . import authors
from . import colorscale
from . import displaystate
from . import entry_renderer


FORMATS = tabular.FORMATS + docwrite.FORMATS  # what `save` writes, by the file's extension

N_EXAMPLES = 5  # example titles per group


def example_records(file_content, member_idxs, n: int = N_EXAMPLES) -> list:
    """`n` of the records at `member_idxs` (indices into `file_content.vis_data`) to stand for them, from their core
    outwards: ranked by similarity to their mean embedding, and picked at even steps along that ranking, so the most
    typical record comes first and the edges get a proportional say. A dataset without embeddings (imported before
    they were kept) gives even steps through the records in their order instead.
    """
    member_idxs = list(member_idxs)
    if len(member_idxs) <= n:
        order = member_idxs
    else:
        maybe_vectors = getattr(file_content, "vectors", None)
        if maybe_vectors is not None:
            vectors = np.asarray(maybe_vectors[member_idxs], dtype=np.float32)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            center = vectors.mean(axis=0)
            center /= max(float(np.linalg.norm(center)), 1e-12)
            order = [member_idxs[k] for k in np.argsort(-(vectors @ center), kind="stable")]
        else:
            order = member_idxs
        picks = np.linspace(0, len(order) - 1, n).round().astype(int)
        order = [order[k] for k in picks]
    return [file_content.vis_data[k] for k in order]


def _describe(entry, *, with_link: bool = False) -> str:
    """A record as the info panel shows it: "Coenen et al. (2021): Wordcraft: ...". With `with_link`, its `_link`
    after it, where it has one."""
    text = f"{entry.author} ({entry.year}): {emphasis.strip(entry.title)}"
    maybe_link = _link(entry) if with_link else None
    return f"{text} {maybe_link}" if maybe_link else text


def _describe_parts(entry, *, with_link: bool = False) -> list:
    """`_describe` as parts for `docwrite.bullets`, the link one a reader can click where it is a web address."""
    text = _describe(entry)
    maybe_link = _link(entry) if with_link else None
    if not maybe_link:
        return [text]
    return [text, " ", docwrite.link(maybe_link) if _is_web_address(maybe_link) else maybe_link]


def _is_web_address(link: str) -> bool:
    """Whether `link` opens in a browser as it stands. A URL field holds what the `.bib` had, which can lack its
    scheme ("www.example.org"); as a link that would go nowhere, so it stays text."""
    return re.match(r"https?://", link, flags=re.IGNORECASE) is not None


def _link(entry) -> str | None:
    """Where a record can be found: its DOI as a resolver URL, else its URL; `None` where the dataset has neither, as
    one imported before they were kept."""
    maybe_doi = getattr(entry, "doi", None)
    if maybe_doi:
        return f"https://doi.org/{maybe_doi}"
    return getattr(entry, "url", None) or None


def _members(file_content, grouping: str, *, with_misc: bool = False,
             maybe_record_idxs: Collection[int] | None = None) -> dict[int, list[int]]:
    """Indices into `file_content.vis_data` of each cluster's records, each year's, or each prolific author's group's.
    A cluster's are those the map shows in it (`current_label_id`): none, for a cluster the cutoffs show as Misc
    (`displaystate.relabel_by_cutoffs`). With `with_misc`, also the rest under -1: Misc, no year, or Others.

    `maybe_record_idxs`: indices into `file_content.vis_data` of the records to count, or `None` for all of them.
    """
    members = collections.defaultdict(list)
    for k, entry in enumerate(file_content.vis_data):
        if maybe_record_idxs is not None and k not in maybe_record_idxs:
            continue
        if grouping == displaystate.YEAR:
            group = displaystate.year_of(entry)
        elif displaystate.groups_are_authors(grouping):
            group = getattr(entry, "author_group", -1)
        else:
            group = int(entry.current_label_id)
        if group is None or group < 0:
            if with_misc:
                members[-1].append(k)
            continue
        members[group].append(k)
    return members


def _group_order(ds, grouping: str) -> list[int]:
    """The groups of `ds` under `grouping` in the order the table lists them: the clusters by number, or ranked by size
    or purity; the years; the prolific authors by paper count or by name."""
    if displaystate.groups_are_authors(grouping):
        if grouping == displaystate.AUTHORS_BY_FOCUS:
            return colorscale.ranked_groups(ds, grouping)
        prolific = ds.prolific_authors
        return list(range(len(prolific.names))) if grouping == displaystate.AUTHORS_BY_PAPERS else list(prolific.by_name)
    if grouping == displaystate.YEAR:
        maybe_years = getattr(ds.file_content, "year_keywords", None)
        if maybe_years is not None:
            return list(maybe_years["years"])
        return sorted({year for entry in ds.sorted_entries if (year := displaystate.year_of(entry)) is not None})
    if grouping in (displaystate.SIZE, displaystate.PURITY):
        return displaystate.rank_clusters(ds.sorted_entries, getattr(ds.file_content, "cluster_purities", None), grouping)
    return sorted(displaystate.cluster_sizes(ds.sorted_entries))


def _in_reference_order(file_content, member_idxs) -> list:
    """The records at `member_idxs` (indices into `file_content.vis_data`) as a reference list orders them."""
    return sorted((file_content.vis_data[k] for k in member_idxs), key=entry_renderer.reference_order)


@dataclasses.dataclass(frozen=True)
class Filters:
    """The display filters as the map has them set, for `export_scope` to name: the cutoffs as
    `displaystate.relabel_by_cutoffs` takes them, the Misc and year filters as `displaystate.apply_filters` does, and
    whether grayed records can be selected (`displaystate.interactable`)."""
    min_purity: float = 0.0
    min_size: int = 0
    misc_mode: str = displaystate.SHOWN
    maybe_year_range: tuple[int, int] | None = None
    year_mode: str = displaystate.GRAYED
    grayed_selectable: bool = False


@dataclasses.dataclass(frozen=True)
class Scope:
    """What an export covers (`export_scope`).

    `maybe_record_idxs`: indices into `file_content.vis_data` of the records to export, or `None` for every record.
    `maybe_description`: sentences saying which records those are, for the export's opening line; `None` where it is
                         every record, or to say only how many.
    """
    maybe_record_idxs: frozenset[int] | None = None
    maybe_description: str | None = None


def export_scope(ds, filters: Filters, *, selection_data_idxs: Iterable[int],
                 search_string: str = "", search_data_idxs: Iterable[int] = ()) -> Scope:
    """What an export of `ds` covers, as the map now stands: the selection, or with nothing selected, every record the
    display filters leave selectable, as selecting everything (F9) does at full zoom. With nothing selected and no
    filter set, every record.

    `ds`: the dataset, its records' visibility set from `filters` (`displaystate.apply_filters`), as the app keeps it.
    `filters`: the display filters, for the description to name those set.
    `selection_data_idxs`: the selection, indices into `ds.sorted_entries`; empty for none.
    `search_string`, `search_data_idxs`: the search, and every record it matched, indices into `ds.sorted_entries`;
                                         `""` for none.

    The description names the filters set, then the records exported, by what they equal where that has a name — the
    search's results passing the filters, which is what selecting them selects, or every record passing the filters —
    and by their count otherwise.
    """
    entries = ds.sorted_entries
    n = len(entries)
    passing = set(displaystate.interactable(entries, range(n), grayed_selectable=filters.grayed_selectable).tolist())
    selected = {int(k) for k in selection_data_idxs}
    maybe_filters = _describe_filters(ds, filters)

    def count(k: int, noun: str = "record") -> str:
        return f"{k:,} {noun}{'s' if k != 1 else ''}"

    if not selected:
        if maybe_filters is None and len(passing) == n:
            return Scope()
        chosen = passing
        what = f"Exported: the {count(len(passing))} passing the filters."
    elif search_string and selected == (matches := {int(k) for k in search_data_idxs}) & passing:
        chosen = selected
        what = f"Exported: the selection, the {count(len(selected), 'result')} of the search “{search_string}”"
        # Where the filters set some matches aside, the count is of those passing, and the search found more.
        what += f" passing the filters, of {len(matches):,} in all." if len(matches) > len(selected) else "."
    elif selected == passing:
        if maybe_filters is None and len(passing) == n:
            return Scope()
        chosen = selected
        what = f"Exported: the selection, all {count(len(selected))} passing the filters."
    else:
        chosen = selected
        what = (f"Exported: the selection, {len(selected):,} of the {count(len(passing))} passing the filters."
                if maybe_filters is not None else f"Exported: the selection, {len(selected):,} of them.")
    record_idxs = frozenset(int(ds.sorted_orig_data_idxs[k]) for k in chosen)
    return Scope(record_idxs, " ".join(filter(None, [maybe_filters, what])))


def _describe_filters(ds, filters: Filters) -> str | None:
    """A sentence naming the display filters set in the map, or `None` where none is. A cutoff that moves no cluster
    is not set: purity at 0, or on a dataset that records no purities, and size at 1 or less, as
    `displaystate.relabel_by_cutoffs` reads them; nor is the year filter, while its range is `None`."""
    parts = []
    cutoffs = []
    if filters.min_purity > 0 and getattr(ds.file_content, "cluster_purities", None) is not None:
        cutoffs.append(f"purity under {filters.min_purity:.0%}")
    if filters.min_size > 1:
        cutoffs.append(f"fewer than {filters.min_size:,} records")
    if cutoffs:
        parts.append(f"clusters with {' or '.join(cutoffs)} shown as Misc")
    if filters.misc_mode != displaystate.SHOWN:
        parts.append(f"Misc {filters.misc_mode}")
    if filters.maybe_year_range is not None:
        first, last = filters.maybe_year_range
        span = f"{first}" if first == last else f"{first}–{last}"
        parts.append(f"records not from {span} {filters.year_mode}")
    any_grayed = (filters.misc_mode == displaystate.GRAYED or
                  (filters.maybe_year_range is not None and filters.year_mode == displaystate.GRAYED))
    if filters.grayed_selectable and any_grayed:
        parts.append("grayed records selectable")
    if not parts:
        return None
    return f"Filters set in the map: {'; '.join(parts)}."


def _dataset_summary(ds, scope: Scope) -> str | None:
    """A line on `ds` as a whole: its records, its cluster purity, and how concentrated its authorship is, those it
    records; then which of its records are exported, where not all (`scope`). `None` for a whole dataset that records
    neither purity nor concentration."""
    file_content = ds.file_content
    parts = []
    maybe_purity = getattr(file_content, "dataset_purity", None)
    if maybe_purity is not None:
        parts.append(f"cluster purity {maybe_purity:.0%} on average")
    maybe_concentration = authors.format_concentration(getattr(ds, "author_concentration", None))
    if maybe_concentration is not None:
        parts.append(maybe_concentration)
    if not parts and scope.maybe_record_idxs is None:
        return None
    n = len(file_content.vis_data)
    line = f"The dataset: {n:,} record{'s' if n != 1 else ''}{''.join(f'; {part}' for part in parts)}."
    if scope.maybe_record_idxs is not None:
        line += f" {scope.maybe_description or f'Exported: {len(scope.maybe_record_idxs):,} of them.'}"
    return line


def group_table(ds, grouping: str, *, every_title: bool = False,
                scope: Scope = Scope()) -> tuple[list[str], list[str], list[list[object]]]:
    """The table of `ds`'s clusters, years or prolific authors under `grouping`, as `(comments, columns, rows)` for
    `tabular.write_table`.

    `ds`: a loaded dataset (`app_state.dataset`).
    `grouping`: one of `displaystate.GROUPINGS`.
    `every_title`: list every record's title, in reference-list order, rather than a few examples.
    `scope`: the records to export, and how to say which they are (`export_scope`); every record by default. When not
             every record, only the groups they reach get a row, and the counts and titles are theirs; purity stays
             the cluster's.

    A cluster's row: its number, how many records the importer put in it, its purity in percent, its Themes and Quoted
    lines as the info panel shows them, and all of the LLM's themes for it. A year's row: the year, its records, and
    the same three. A dataset keyworded by phrases alone has no themes; its label goes in the Quoted column. An
    author's row: their name, how many records they are on, how many are in their group (a record by a more prolific
    author being in theirs), and example titles from the group, as an author has no keywords. The counts are the whole
    dataset's, whatever the display filters show, or those of the records in `scope`. A cluster is the records the map
    shows in it, so one the cutoffs show as Misc has none, and gets no row.
    """
    comments, columns, rows = _group_rows(ds, grouping, every_title=every_title, with_links=every_title, scope=scope)
    return comments, columns, [[*row[:-1], "\n".join(_describe(entry, with_link=every_title) for entry in row[-1])]
                               for row in rows]


def _group_rows(ds, grouping: str, *, every_title: bool, with_links: bool,
                scope: Scope) -> tuple[list[str], list[str], list[list[object]]]:
    """`group_table`'s table, its last cell the list of records to list rather than their text, so that a document
    can give each its link. `with_links`: whether the titles will be listed with their links, which the comments
    say."""
    file_content = ds.file_content
    display = getattr(file_content, "keyphrase_display", None) or {}
    name = pathlib.Path(ds.filename).name if getattr(ds, "filename", None) else "the dataset"
    kind = "year" if grouping == displaystate.YEAR else "author" if displaystate.groups_are_authors(grouping) else "cluster"
    maybe_record_idxs = scope.maybe_record_idxs
    selected = maybe_record_idxs is not None
    comments = [f"Raven-visualizer: {name}, one row per {kind}.",
                *filter(None, [_dataset_summary(ds, scope)]),
                ("Records: how many of the exported records are in it." if selected else
                 "Records: how many records of the dataset are in it, whatever the display filters show."),
                "Themes, Quoted: the keywords as the info panel shows them. More themes: the LLM's other keywords for it.",
                f"Example titles: {N_EXAMPLES} of its records, from its core outwards, one per line"
                f"{', each with its DOI or URL where the dataset has it' if with_links else ''}."]
    if every_title:
        comments[-1] = ("Titles: every one of its records, as a reference list orders them, one per line, each with its "
                        "DOI or URL where the dataset has it.")
    titles_column = "Titles" if every_title else "Example titles"
    members = _members(file_content, grouping, maybe_record_idxs=maybe_record_idxs)
    # Exporting every record, every group gets a row, an empty one included; otherwise only those reached.
    order = [group for group in _group_order(ds, grouping) if not selected or members.get(group)]

    def examples(group: int) -> list:
        return (_in_reference_order(file_content, members.get(group, [])) if every_title
                else example_records(file_content, members.get(group, [])))

    def keyword_cells(group: int, maybe_all_themes) -> list[object]:
        lines = entry_renderer.format_group_keywords(file_content, grouping, group)
        captioned = dict(line for line in lines if line[0] is not None)
        label = next((text.strip("[]") for caption, text in lines if caption is None), None)
        themes = captioned.get("Themes")
        # The LLM's keywords not already on the Themes line, so the two say everything it gave without repeating.
        shown = {keyphrases._comparable(t) for t in themes.split(", ")} if themes else set()
        more = [t for t in keyphrases.display_forms(maybe_all_themes or [], display)
                if t != "<unknown topic>" and keyphrases._comparable(t) not in shown]
        return [themes, captioned.get("Quoted", label), ", ".join(more) or None]

    if displaystate.groups_are_authors(grouping):
        prolific = ds.prolific_authors
        # An author has no keywords, so the Records and Themes lines give way to one on the two counts; the title and
        # the summary stay, and so does the line on the titles.
        records_at = 2 if comments[1].startswith("The dataset:") else 1
        comments[records_at:records_at + 2] = [
            "Papers: how many records of the dataset the author is on. Records: how many of those are in the author's "
            f"group, a record by a more prolific author being in theirs{', and exported' if selected else ''}."]
        rows = [[prolific.names[group], int(prolific.counts[group]), len(members.get(group, [])), examples(group)]
                for group in order]
        return comments, ["Author", "Papers", "Records", titles_column], rows

    if grouping == displaystate.YEAR:
        maybe_years = getattr(file_content, "year_keywords", None)
        llm_by_year = dict(zip(maybe_years["years"], maybe_years["llm_keywords"])) if maybe_years is not None else {}
        rows = [[year, len(members.get(year, [])), *keyword_cells(year, llm_by_year.get(year)), examples(year)]
                for year in order]
        return comments, ["Year", "Records", "Themes", "Quoted", "More themes", titles_column], rows

    purities = getattr(file_content, "cluster_purities", None)
    maybe_llm = getattr(file_content, "cluster_llm_keywords", None)
    rows = []
    for cluster_id in order:
        purity = purities[cluster_id] if purities is not None and cluster_id < len(purities) else None
        all_themes = maybe_llm[cluster_id] if maybe_llm is not None and cluster_id < len(maybe_llm) else None
        # Plain Python numbers: a NumPy integer is not an `int`, and `write_table` would write it as text.
        rows.append([int(cluster_id), len(members.get(cluster_id, [])),
                     round(100 * float(purity), 1) if purity is not None else None,
                     *keyword_cells(cluster_id, all_themes), examples(cluster_id)])
    return comments, ["Cluster", "Records", "Purity (%)", "Themes", "Quoted", "More themes", titles_column], rows


def group_document(ds, grouping: str, *, every_title: bool = False, scope: Scope = Scope()) -> list[tuple]:
    """The same as `group_table`, as a document for `docwrite.write_document`: a section per cluster, year or author,
    its figures and keywords as labelled lines, and its example titles as a list, each with its link (`_link`).

    `every_title`: list every record of each group, and close with a section for the rest (Misc, no year, or Others),
    so that the document holds every record of the dataset, or of `scope`: a cluster the cutoffs show as Misc among
    the rest, as the map shows it.
    `scope`: as for `group_table`.
    """
    # A document links every title it lists, where a spreadsheet's cell of example titles cannot.
    comments, columns, rows = _group_rows(ds, grouping, every_title=every_title, with_links=True, scope=scope)
    kind = "Years" if grouping == displaystate.YEAR else "Authors" if displaystate.groups_are_authors(grouping) else "Clusters"
    maybe_summary = _dataset_summary(ds, scope)
    explanations = comments[2:] if maybe_summary is not None else comments[1:]  # the summary is the first after the title
    blocks = [docwrite.heading(1, f"{kind}: {comments[0].removeprefix('Raven-visualizer: ').split(',')[0]}"),
              *([docwrite.paragraph(maybe_summary)] if maybe_summary is not None else []),
              docwrite.paragraph(" ".join(explanations))]
    for row in rows:
        cells = dict(zip(columns, row))
        blocks.append(docwrite.heading(2, row[0] if columns[0] == "Author" else f"{columns[0]} {row[0]}"))
        figures = f"{cells['Records']} record{'s' if cells['Records'] != 1 else ''}"
        if cells.get("Papers") is not None:
            figures = f"{cells['Papers']} paper{'s' if cells['Papers'] != 1 else ''}, {figures} in the group"
        if cells.get("Purity (%)") is not None:
            figures += f", purity {cells['Purity (%)']:g}%"
        blocks.append(docwrite.paragraph(figures))
        for label in ("Themes", "Quoted", "More themes"):
            if cells.get(label):
                blocks.append(docwrite.paragraph(docwrite.bold(f"{label}:"), f" {cells[label]}"))
        records = cells[columns[-1]]
        if records:
            blocks.append(docwrite.bullets([_describe_parts(entry, with_link=True) for entry in records]))
    if every_title:
        maybe_rest = _members(ds.file_content, grouping, with_misc=True,
                              maybe_record_idxs=scope.maybe_record_idxs).get(-1)
        if maybe_rest:
            blocks.append(docwrite.heading(2, entry_renderer.format_group_title(-1, grouping, dataset=ds)))
            blocks.append(docwrite.paragraph(f"{len(maybe_rest)} record{'s' if len(maybe_rest) != 1 else ''}"))
            blocks.append(docwrite.bullets([_describe_parts(entry, with_link=True)
                                            for entry in _in_reference_order(ds.file_content, maybe_rest)]))
    return blocks


def _cell_link(maybe_link: str | None) -> str | None:
    """`maybe_link` as a spreadsheet cell: a link where it is a web address (`_is_web_address`), else its text."""
    if maybe_link and _is_web_address(maybe_link):
        return tabular.link(maybe_link)
    return maybe_link


def paper_table(ds, grouping: str, *,
                scope: Scope = Scope()) -> tuple[list[str], list[str], list[list[object]]]:
    """Every record of `ds`, a row each, as `(comments, columns, rows)` for `tabular.write_table`: its group under
    `grouping`, its title, authors, year, and where to find it (`_link`). The groups in the order `group_table` lists them, the rest (Misc, no
    year, or Others) last; the records in each as a reference list orders them.

    `scope`: the records to list, as for `group_table`. A cluster the cutoffs show as Misc goes with the rest.
    """
    file_content = ds.file_content
    name = pathlib.Path(ds.filename).name if getattr(ds, "filename", None) else "the dataset"
    kind = "Year" if grouping == displaystate.YEAR else "Author" if displaystate.groups_are_authors(grouping) else "Cluster"
    maybe_record_idxs = scope.maybe_record_idxs
    which = "every record" if maybe_record_idxs is None else "the exported records"
    comments = [f"Raven-visualizer: {name}, {which}, one row each, grouped by {kind.lower()}.",
                *filter(None, [_dataset_summary(ds, scope)]),
                "Link: the record's DOI as a link, else its URL, where the dataset has either."]
    members = _members(file_content, grouping, with_misc=True, maybe_record_idxs=maybe_record_idxs)

    def group_cell(group: int) -> object:
        # A plain number for a cluster or a year, which a spreadsheet can sort and filter as one; a name otherwise.
        if group != -1 and (displaystate.groups_are_clusters(grouping) or grouping == displaystate.YEAR):
            return int(group)
        return entry_renderer.format_group_title(group, grouping, dataset=ds)

    rows = []
    for group in [*_group_order(ds, grouping), -1]:
        for entry in _in_reference_order(file_content, members.get(group, [])):
            authors = "; ".join(getattr(entry, "author_full_names", None) or []) or entry.author
            rows.append([group_cell(group), emphasis.strip(entry.title), authors,
                         maybe_year if (maybe_year := displaystate.year_of(entry)) is not None else None,
                         _cell_link(_link(entry))])
    return comments, [kind, "Title", "Authors", "Year", "Link"], rows


def save(ds, grouping: str, path: str | pathlib.Path, *, every_title: bool = False, scope: Scope = Scope()) -> None:
    """Write the table of `ds`'s clusters, years or prolific authors under `grouping` to `path`, in the format its
    extension names (`FORMATS`): a spreadsheet (`group_table`) or a document (`group_document`).

    `every_title`: every record rather than a few examples per group: in a document, every title in each group's
    section; in a spreadsheet, a row per record (`paper_table`).
    `scope`: the records to export, and how to say which they are (`export_scope`); every record by default.
    """
    if pathlib.Path(path).suffix.lower().lstrip(".") in docwrite.FORMATS:
        docwrite.write_document(path, group_document(ds, grouping, every_title=every_title, scope=scope))
    else:
        comments, columns, rows = (paper_table(ds, grouping, scope=scope) if every_title
                                   else group_table(ds, grouping, scope=scope))
        tabular.write_table(path, comments, columns, rows)
