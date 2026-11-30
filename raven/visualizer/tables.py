"""A table of the clusters, or of the years, for a spreadsheet or an article: each with its size and its keywords.

The table follows the map's colouring: by cluster, the clusters in number order; by size or purity, the same clusters
ranked, the largest or the purest first; by year, the years. Written by `raven.common.tabular`, in the format the
file's extension names (`.xlsx`, `.ods`, `.tsv`).

No DPG: the rows are a pure function of the dataset, and the save dialog lives in `app.py`.
"""

__all__ = ["group_table", "save"]

import collections
import pathlib

from ..common import keyphrases
from ..common import tabular

from . import displaystate
from . import entry_renderer


def group_table(ds, grouping: str) -> tuple[list[str], list[str], list[list[object]]]:
    """The table of `ds`'s clusters or years under `grouping`, as `(comments, columns, rows)` for
    `tabular.write_table`.

    `ds`: a loaded dataset (`app_state.dataset`).
    `grouping`: one of `displaystate.GROUPINGS`.

    A cluster's row: its number, how many records the importer put in it, its purity in percent, its Themes and Quoted
    lines as the info panel shows them, and all of the LLM's themes for it. A year's row: the year, its records, and
    the same three. A dataset keyworded by phrases alone has no themes; its label goes in the Quoted column. The counts
    are the whole dataset's, whatever the display filters show.
    """
    file_content = ds.file_content
    display = getattr(file_content, "keyphrase_display", None) or {}
    name = pathlib.Path(ds.filename).name if getattr(ds, "filename", None) else "the dataset"
    comments = [f"Raven-visualizer: {name}, one row per {'year' if grouping == displaystate.YEAR else 'cluster'}.",
                "Records: how many records of the dataset are in it, whatever the display filters show.",
                "Themes, Quoted: the keywords as the info panel shows them. All themes: every keyword the LLM gave it."]

    def keyword_cells(group: int, maybe_all_themes) -> list[object]:
        lines = entry_renderer.format_group_keywords(file_content, grouping, group)
        captioned = dict(line for line in lines if line[0] is not None)
        label = next((text.strip("[]") for caption, text in lines if caption is None), None)
        all_themes = (", ".join(t for t in keyphrases.display_forms(maybe_all_themes, display) if t != "<unknown topic>")
                      if maybe_all_themes else None)
        return [captioned.get("Themes"), captioned.get("Quoted", label), all_themes]

    if grouping == displaystate.YEAR:
        counts = collections.Counter(displaystate.year_of(entry) for entry in ds.sorted_entries)
        maybe_years = getattr(file_content, "year_keywords", None)
        years = maybe_years["years"] if maybe_years is not None else sorted(y for y in counts if y is not None)
        maybe_llm = maybe_years["llm_keywords"] if maybe_years is not None else None
        rows = [[year, counts.get(year, 0), *keyword_cells(year, maybe_llm[k] if maybe_llm is not None else None)]
                for k, year in enumerate(years)]
        return comments, ["Year", "Records", "Themes", "Quoted", "All themes"], rows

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
                     *keyword_cells(cluster_id, all_themes)])
    return comments, ["Cluster", "Records", "Purity (%)", "Themes", "Quoted", "All themes"], rows


def save(ds, grouping: str, path: str | pathlib.Path) -> None:
    """Write `group_table(ds, grouping)` to `path`, in the format its extension names (`tabular.FORMATS`)."""
    comments, columns, rows = group_table(ds, grouping)
    tabular.write_table(path, comments, columns, rows)
