"""A table of the clusters, the years or the prolific authors, for a spreadsheet or an article: each with its size and
its keywords.

The table follows the map's colouring: by cluster, the clusters in number order; by size or purity, the same clusters
ranked, the largest or the purest first; by year, the years; by author, the prolific authors. Each row carries a few example titles, picked from the
group's core outwards, or every title, in which case a spreadsheet becomes a row per record. Written in the format the
file's extension names: a spreadsheet (`.xlsx`, `.ods`, `.tsv`, by `raven.common.tabular`), or a document with a section
per group (`.md`, `.docx`, `.odt`, by `raven.common.docwrite`).

No DPG: the rows are a pure function of the dataset, and the save dialog lives in `app.py`.
"""

__all__ = ["FORMATS", "N_EXAMPLES", "example_records", "group_table", "group_document", "paper_table", "save"]

import collections
import pathlib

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


def _link(entry) -> str | None:
    """Where a record can be found: its DOI as a resolver URL, else its URL; `None` where the dataset has neither, as
    one imported before they were kept."""
    maybe_doi = getattr(entry, "doi", None)
    if maybe_doi:
        return f"https://doi.org/{maybe_doi}"
    return getattr(entry, "url", None) or None


def _members(file_content, grouping: str, *, with_misc: bool = False) -> dict[int, list[int]]:
    """Indices into `file_content.vis_data` of each cluster's records, each year's, or each prolific author's group's,
    by the importer's clusters. With `with_misc`, also the rest under -1: Misc, no year, or Others."""
    members = collections.defaultdict(list)
    for k, entry in enumerate(file_content.vis_data):
        if grouping == displaystate.YEAR:
            group = displaystate.year_of(entry)
        elif displaystate.groups_are_authors(grouping):
            group = getattr(entry, "author_group", -1)
        else:
            group = int(entry.cluster_id)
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


def _dataset_summary(ds) -> str | None:
    """A line on `ds` as a whole: its records, its cluster purity, and how concentrated its authorship is, those it
    records; `None` for a dataset that records none of the last two."""
    file_content = ds.file_content
    parts = []
    maybe_purity = getattr(file_content, "dataset_purity", None)
    if maybe_purity is not None:
        parts.append(f"cluster purity {maybe_purity:.0%} on average")
    maybe_concentration = authors.format_concentration(getattr(ds, "author_concentration", None))
    if maybe_concentration is not None:
        parts.append(maybe_concentration)
    if not parts:
        return None
    n = len(file_content.vis_data)
    return f"The dataset: {n:,} record{'s' if n != 1 else ''}; {'; '.join(parts)}."


def group_table(ds, grouping: str, *, every_title: bool = False) -> tuple[list[str], list[str], list[list[object]]]:
    """The table of `ds`'s clusters, years or prolific authors under `grouping`, as `(comments, columns, rows)` for
    `tabular.write_table`.

    `ds`: a loaded dataset (`app_state.dataset`).
    `grouping`: one of `displaystate.GROUPINGS`.
    `every_title`: list every record's title, in reference-list order, rather than a few examples.

    A cluster's row: its number, how many records the importer put in it, its purity in percent, its Themes and Quoted
    lines as the info panel shows them, and all of the LLM's themes for it. A year's row: the year, its records, and
    the same three. A dataset keyworded by phrases alone has no themes; its label goes in the Quoted column. An
    author's row: their name, how many records they are on, how many are in their group (a record by a more prolific
    author being in theirs), and example titles from the group, as an author has no keywords. The counts are the whole
    dataset's, whatever the display filters show.
    """
    file_content = ds.file_content
    display = getattr(file_content, "keyphrase_display", None) or {}
    name = pathlib.Path(ds.filename).name if getattr(ds, "filename", None) else "the dataset"
    kind = "year" if grouping == displaystate.YEAR else "author" if displaystate.groups_are_authors(grouping) else "cluster"
    comments = [f"Raven-visualizer: {name}, one row per {kind}.",
                *filter(None, [_dataset_summary(ds)]),
                "Records: how many records of the dataset are in it, whatever the display filters show.",
                "Themes, Quoted: the keywords as the info panel shows them. More themes: the LLM's other keywords for it.",
                f"Example titles: {N_EXAMPLES} of its records, from its core outwards, one per line."]
    if every_title:
        comments[-1] = ("Titles: every one of its records, as a reference list orders them, one per line, each with its "
                        "DOI or URL where the dataset has it.")
    titles_column = "Titles" if every_title else "Example titles"
    members = _members(file_content, grouping)

    def examples(group: int) -> str:
        records = (_in_reference_order(file_content, members.get(group, [])) if every_title
                   else example_records(file_content, members.get(group, [])))
        return "\n".join(_describe(entry, with_link=every_title) for entry in records)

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
        comments[1:3] = ["Papers: how many records of the dataset the author is on. Records: how many of those are in "
                         "the author's group, a record by a more prolific author being in theirs."]
        rows = [[prolific.names[group], int(prolific.counts[group]), len(members.get(group, [])), examples(group)]
                for group in _group_order(ds, grouping)]
        return comments, ["Author", "Papers", "Records", titles_column], rows

    if grouping == displaystate.YEAR:
        counts = collections.Counter(displaystate.year_of(entry) for entry in ds.sorted_entries)
        maybe_years = getattr(file_content, "year_keywords", None)
        maybe_llm = maybe_years["llm_keywords"] if maybe_years is not None else None
        rows = [[year, counts.get(year, 0), *keyword_cells(year, maybe_llm[k] if maybe_llm is not None else None),
                 examples(year)]
                for k, year in enumerate(_group_order(ds, grouping))]
        return comments, ["Year", "Records", "Themes", "Quoted", "More themes", titles_column], rows

    sizes = displaystate.cluster_sizes(ds.sorted_entries)
    purities = getattr(file_content, "cluster_purities", None)
    maybe_llm = getattr(file_content, "cluster_llm_keywords", None)
    rows = []
    for cluster_id in _group_order(ds, grouping):
        purity = purities[cluster_id] if purities is not None and cluster_id < len(purities) else None
        all_themes = maybe_llm[cluster_id] if maybe_llm is not None and cluster_id < len(maybe_llm) else None
        # Plain Python numbers: a NumPy integer is not an `int`, and `write_table` would write it as text.
        rows.append([int(cluster_id), int(sizes.get(cluster_id, 0)),
                     round(100 * float(purity), 1) if purity is not None else None,
                     *keyword_cells(cluster_id, all_themes), examples(cluster_id)])
    return comments, ["Cluster", "Records", "Purity (%)", "Themes", "Quoted", "More themes", titles_column], rows


def group_document(ds, grouping: str, *, every_title: bool = False) -> list[tuple]:
    """The same as `group_table`, as a document for `docwrite.write_document`: a section per cluster, year or author,
    its figures and keywords as labelled lines, and its example titles as a list.

    `every_title`: list every record of each group, and close with a section for the rest (Misc, no year, or Others),
    so that the document holds every record of the dataset.
    """
    comments, columns, rows = group_table(ds, grouping, every_title=every_title)
    kind = "Years" if grouping == displaystate.YEAR else "Authors" if displaystate.groups_are_authors(grouping) else "Clusters"
    maybe_summary = _dataset_summary(ds)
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
        titles = cells[columns[-1]]
        if titles:
            blocks.append(docwrite.bullets(titles.split("\n")))
    if every_title:
        maybe_rest = _members(ds.file_content, grouping, with_misc=True).get(-1)
        if maybe_rest:
            blocks.append(docwrite.heading(2, entry_renderer.format_group_title(-1, grouping, dataset=ds)))
            blocks.append(docwrite.paragraph(f"{len(maybe_rest)} record{'s' if len(maybe_rest) != 1 else ''}"))
            blocks.append(docwrite.bullets([_describe(entry, with_link=True)
                                            for entry in _in_reference_order(ds.file_content, maybe_rest)]))
    return blocks


def paper_table(ds, grouping: str) -> tuple[list[str], list[str], list[list[object]]]:
    """Every record of `ds`, a row each, as `(comments, columns, rows)` for `tabular.write_table`: its group under
    `grouping`, its title, authors, year, and where to find it (`_link`). The groups in the order `group_table` lists them, the rest (Misc, no
    year, or Others) last; the records in each as a reference list orders them.
    """
    file_content = ds.file_content
    name = pathlib.Path(ds.filename).name if getattr(ds, "filename", None) else "the dataset"
    kind = "Year" if grouping == displaystate.YEAR else "Author" if displaystate.groups_are_authors(grouping) else "Cluster"
    comments = [f"Raven-visualizer: {name}, every record, one row each, grouped by {kind.lower()}.",
                *filter(None, [_dataset_summary(ds)]),
                "Link: the record's DOI as a link, else its URL, where the dataset has either."]
    members = _members(file_content, grouping, with_misc=True)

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
                         _link(entry)])
    return comments, [kind, "Title", "Authors", "Year", "Link"], rows


def save(ds, grouping: str, path: str | pathlib.Path, *, every_title: bool = False) -> None:
    """Write the table of `ds`'s clusters, years or prolific authors under `grouping` to `path`, in the format its
    extension names (`FORMATS`): a spreadsheet (`group_table`) or a document (`group_document`).

    `every_title`: every record rather than a few examples per group: in a document, every title in each group's
    section; in a spreadsheet, a row per record (`paper_table`).
    """
    if pathlib.Path(path).suffix.lower().lstrip(".") in docwrite.FORMATS:
        docwrite.write_document(path, group_document(ds, grouping, every_title=every_title))
    else:
        comments, columns, rows = paper_table(ds, grouping) if every_title else group_table(ds, grouping)
        tabular.write_table(path, comments, columns, rows)
