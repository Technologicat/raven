"""A table of the clusters, or of the years, for a spreadsheet or an article: each with its size and its keywords.

The table follows the map's colouring: by cluster, the clusters in number order; by size or purity, the same clusters
ranked, the largest or the purest first; by year, the years. Each row carries a few example titles, picked from the
group's core outwards. Written in the format the file's extension names: a spreadsheet (`.xlsx`, `.ods`, `.tsv`, by
`raven.common.tabular`), or a document with a section per group (`.md`, `.docx`, `.odt`, by `raven.common.docwrite`).

No DPG: the rows are a pure function of the dataset, and the save dialog lives in `app.py`.
"""

__all__ = ["FORMATS", "N_EXAMPLES", "example_records", "group_table", "group_document", "save"]

import collections
import pathlib

import numpy as np

from ..common import docwrite
from ..common import keyphrases
from ..common import tabular
from ..common.text import emphasis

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


def _describe(entry) -> str:
    """A record as the info panel shows it: "Coenen et al. (2021): Wordcraft: ..."."""
    return f"{entry.author} ({entry.year}): {emphasis.strip(entry.title)}"


def _members(file_content, grouping: str) -> dict[int, list[int]]:
    """Indices into `file_content.vis_data` of each cluster's records, each year's, or each prolific author's group's,
    by the importer's clusters."""
    members = collections.defaultdict(list)
    for k, entry in enumerate(file_content.vis_data):
        if grouping == displaystate.YEAR:
            group = displaystate.year_of(entry)
        elif displaystate.groups_are_authors(grouping):
            group = getattr(entry, "author_group", -1)
        else:
            group = int(entry.cluster_id)
        if group is not None and group >= 0:
            members[group].append(k)
    return members


def group_table(ds, grouping: str) -> tuple[list[str], list[str], list[list[object]]]:
    """The table of `ds`'s clusters, years or prolific authors under `grouping`, as `(comments, columns, rows)` for
    `tabular.write_table`.

    `ds`: a loaded dataset (`app_state.dataset`).
    `grouping`: one of `displaystate.GROUPINGS`.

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
                "Records: how many records of the dataset are in it, whatever the display filters show.",
                "Themes, Quoted: the keywords as the info panel shows them. More themes: the LLM's other keywords for it.",
                f"Example titles: {N_EXAMPLES} of its records, from its core outwards, one per line."]
    members = _members(file_content, grouping)

    def examples(group: int) -> str:
        return "\n".join(_describe(entry) for entry in example_records(file_content, members.get(group, [])))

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
        order = range(len(prolific.names)) if grouping == displaystate.AUTHORS_BY_PAPERS else prolific.by_name
        comments[1:3] = ["Papers: how many records of the dataset the author is on. Records: how many of those are in "
                         "the author's group, a record by a more prolific author being in theirs."]
        rows = [[prolific.names[group], int(prolific.counts[group]), len(members.get(group, [])), examples(group)]
                for group in order]
        return comments, ["Author", "Papers", "Records", "Example titles"], rows

    if grouping == displaystate.YEAR:
        counts = collections.Counter(displaystate.year_of(entry) for entry in ds.sorted_entries)
        maybe_years = getattr(file_content, "year_keywords", None)
        years = maybe_years["years"] if maybe_years is not None else sorted(y for y in counts if y is not None)
        maybe_llm = maybe_years["llm_keywords"] if maybe_years is not None else None
        rows = [[year, counts.get(year, 0), *keyword_cells(year, maybe_llm[k] if maybe_llm is not None else None),
                 examples(year)]
                for k, year in enumerate(years)]
        return comments, ["Year", "Records", "Themes", "Quoted", "More themes", "Example titles"], rows

    sizes = displaystate.cluster_sizes(ds.sorted_entries)
    purities = getattr(file_content, "cluster_purities", None)
    maybe_llm = getattr(file_content, "cluster_llm_keywords", None)
    if grouping in (displaystate.SIZE, displaystate.PURITY):
        order = displaystate.rank_clusters(ds.sorted_entries, purities, grouping)
    else:
        order = sorted(sizes)
    rows = []
    for cluster_id in order:
        purity = purities[cluster_id] if purities is not None and cluster_id < len(purities) else None
        all_themes = maybe_llm[cluster_id] if maybe_llm is not None and cluster_id < len(maybe_llm) else None
        # Plain Python numbers: a NumPy integer is not an `int`, and `write_table` would write it as text.
        rows.append([int(cluster_id), int(sizes.get(cluster_id, 0)),
                     round(100 * float(purity), 1) if purity is not None else None,
                     *keyword_cells(cluster_id, all_themes), examples(cluster_id)])
    return comments, ["Cluster", "Records", "Purity (%)", "Themes", "Quoted", "More themes", "Example titles"], rows


def group_document(ds, grouping: str) -> list[tuple]:
    """The same as `group_table`, as a document for `docwrite.write_document`: a section per cluster, year or author,
    its figures and keywords as labelled lines, and its example titles as a list."""
    comments, columns, rows = group_table(ds, grouping)
    kind = "Years" if grouping == displaystate.YEAR else "Authors" if displaystate.groups_are_authors(grouping) else "Clusters"
    blocks = [docwrite.heading(1, f"{kind}: {comments[0].removeprefix('Raven-visualizer: ').split(',')[0]}"),
              docwrite.paragraph(" ".join(comments[1:]))]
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
        if cells["Example titles"]:
            blocks.append(docwrite.bullets(cells["Example titles"].split("\n")))
    return blocks


def save(ds, grouping: str, path: str | pathlib.Path) -> None:
    """Write the table of `ds`'s clusters, years or prolific authors under `grouping` to `path`, in the format its extension names
    (`FORMATS`): a spreadsheet (`group_table`) or a document (`group_document`)."""
    if pathlib.Path(path).suffix.lower().lstrip(".") in docwrite.FORMATS:
        docwrite.write_document(path, group_document(ds, grouping))
    else:
        comments, columns, rows = group_table(ds, grouping)
        tabular.write_table(path, comments, columns, rows)
