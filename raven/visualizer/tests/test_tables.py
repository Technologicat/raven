"""Unit tests for raven.visualizer.tables: the table of the clusters or the years, built and written."""

import dataclasses

import numpy as np
import pytest

from unpythonic.env import env

from raven.common import tabular
from raven.visualizer import displaystate, tables


def entry(cluster_id: int, year: str, title: str = "t"):
    return env(cluster_id=np.int64(cluster_id), current_label_id=np.int64(cluster_id), year=year, title=title,
               author="Author")


@pytest.fixture
def ds():
    """Three clusters of 3, 2 and 1 records, purities 0.5, 0.9 and none; years 2021 and 2023; themes and phrases."""
    entries = ([entry(0, "2021")] * 3) + ([entry(1, "2023")] * 2) + [entry(2, "2023")]
    file_content = env(vis_keywords_by_cluster=[["a"], ["b"], ["c"]],
                       cluster_llm_keywords=[["chatbots", "LLMs"], ["simulation", "<unknown topic>"], ["games"]],
                       cluster_keyword_lists=[[("student", 0.5)], [("lab", 0.4)], [("play", 0.9)]],
                       cluster_purities=[0.5, 0.9, None], keyphrase_display={},
                       year_keywords=dict(years=[2021, 2023], keywords=[["k"], ["k"]],
                                          llm_keywords=[["early"], ["ChatGPT"]],
                                          keyword_lists=[[("model", 0.9)], [("model", 0.9)]],
                                          salient=[[], [("GPT-4", 3.5)]]))
    file_content.vis_data = entries
    return env(file_content=file_content, sorted_entries=entries, filename="/data/test.pickle")


class TestDatasetSummary:
    def test_the_export_says_what_the_dataset_is_as_a_whole(self, ds):
        from raven.visualizer import authors
        ds.file_content.dataset_purity = 0.56
        ds.author_concentration = authors.Concentration(authors=3767, single_share=0.886, gini=0.1234)
        line = "The dataset: 6 records; cluster purity 56% on average; 3,767 authors, 89% with one paper, Gini 0.12."
        assert tables.group_table(ds, displaystate.CLUSTER)[0][1] == line
        assert tables.paper_table(ds, displaystate.CLUSTER)[0][1] == line
        blocks = tables.group_document(ds, displaystate.CLUSTER)
        assert any(line in str(block) for block in blocks[:3]), "the document's intro"

    def test_a_dataset_recording_neither_gets_no_line(self, ds):
        assert not any(c.startswith("The dataset:") for c in tables.group_table(ds, displaystate.CLUSTER)[0])


class TestGroupTable:
    def test_clusters_by_number_with_size_purity_and_keywords(self, ds):
        _comments, columns, rows = tables.group_table(ds, displaystate.CLUSTER)
        assert columns == ["Cluster", "Records", "Purity (%)", "Themes", "Quoted", "More themes", "Example titles"]
        assert [row[:3] for row in rows] == [[0, 3, 50.0], [1, 2, 90.0], [2, 1, None]]
        assert rows[0][3:6] == ["chatbots, LLMs", "student", None], "nothing more than the Themes line"

    def test_ranked_groupings_order_the_same_rows(self, ds):
        _, _, by_purity = tables.group_table(ds, displaystate.PURITY)
        _, _, by_size = tables.group_table(ds, displaystate.SIZE)
        assert [row[0] for row in by_purity] == [1, 0, 2]  # a cluster with no purity last
        assert [row[0] for row in by_size] == [0, 1, 2]

    def test_more_themes_are_those_the_themes_line_left_out(self, ds):
        everything = ["chatbots", "LLMs", "tutoring", "ethics", "assessment", "feedback", "writing", "coding"]
        ds.file_content.cluster_llm_keywords[0] = everything
        _, _, rows = tables.group_table(ds, displaystate.CLUSTER)
        themes, more = rows[0][3].split(", "), rows[0][5].split(", ")
        assert len(themes) == 6 and not set(themes) & set(more), (themes, more)
        assert set(themes) | set(more) == set(everything), "together they say everything the LLM gave"

    def test_an_unknown_topic_is_left_out_of_more_themes(self, ds):
        ds.file_content.cluster_llm_keywords[1] = [f"theme {i}" for i in range(6)] + ["<unknown topic>", "lab work"]
        _, _, rows = tables.group_table(ds, displaystate.CLUSTER)
        assert rows[1][5] == "lab work"

    def test_years_with_their_records_themes_and_salient_phrases(self, ds):
        _, columns, rows = tables.group_table(ds, displaystate.YEAR)
        assert columns == ["Year", "Records", "Themes", "Quoted", "More themes", "Example titles"]
        assert [row[:5] for row in rows] == [[2021, 3, "early", None, None], [2023, 3, "ChatGPT", "GPT-4", None]]


class TestSave:
    def test_numbers_are_written_as_numbers(self, ds, tmp_path):
        """So that a spreadsheet sorts them as numbers: a NumPy integer would be written as text."""
        openpyxl = pytest.importorskip("openpyxl")
        path = tmp_path / "clusters.xlsx"
        tables.save(ds, displaystate.CLUSTER, path)
        sheet = openpyxl.load_workbook(path).worksheets[0]
        header = [cell.value for cell in sheet[1]]
        assert header[:2] == ["Cluster", "Records"]
        first = sheet[2]
        assert [first[0].data_type, first[1].data_type] == ["n", "n"]
        assert first[3].data_type == "s", "control: a text cell reads as text"
        assert [row["Cluster"] for row in tabular.read_table(path)] == ["0", "1", "2"]

    def test_a_path_as_a_string_works_too(self, ds, tmp_path):
        tables.save(ds, displaystate.YEAR, str(tmp_path / "years.tsv"))
        assert (tmp_path / "years.tsv").exists()


class TestExampleRecords:
    @staticmethod
    def content(vectors):
        """Nine records along a line in embedding space, titled by their position; the middle is the core."""
        entries = [entry(0, "2022", title=f"r{k}") for k in range(9)]
        return env(vis_data=entries, vectors=vectors)

    def test_the_core_comes_first_and_the_edges_follow(self):
        # Points on a circle's arc, `r4` at the middle: the mean direction points at it.
        angles = np.linspace(-1.0, 1.0, 9)
        fc = self.content(np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float16))
        picked = [e.title for e in tables.example_records(fc, range(9), n=3)]
        # Ranked by closeness to the core, the steps fall at ranks 0, 4 and 8: the core, halfway out, the edge.
        assert picked[0] == "r4", picked
        assert picked[1] in {"r2", "r6"} and picked[2] in {"r0", "r8"}, picked

    def test_without_embeddings_the_picks_step_through_the_records(self):
        """Control for the test above: the same records with no embeddings give even steps in their order."""
        picked = [e.title for e in tables.example_records(self.content(None), range(9), n=3)]
        assert picked == ["r0", "r4", "r8"]

    def test_a_small_group_gives_all_its_records(self):
        assert len(tables.example_records(self.content(None), [2, 5], n=5)) == 2


class TestDocument:
    def test_a_section_per_group_with_its_keywords_and_examples(self, ds, tmp_path):
        path = tmp_path / "clusters.md"
        tables.save(ds, displaystate.CLUSTER, path)
        text = path.read_text(encoding="utf-8")
        assert "## Cluster 0" in text and "3 records, purity 50%" in text
        assert "**Themes:** chatbots, LLMs" in text
        assert "- Author (2021): t" in text

    @pytest.mark.parametrize("suffix", [".docx", ".odt"])
    def test_word_and_opendocument_are_written_too(self, ds, tmp_path, suffix):
        from raven.common import docextract
        path = tmp_path / f"years{suffix}"
        tables.save(ds, displaystate.YEAR, path)
        assert "Year 2023" in docextract.extract_text(path)


class TestEveryTitle:
    @pytest.fixture
    def big(self):
        """Cluster 0 of seven papers, more than the five examples, and one paper in Misc."""
        entries = [entry(0, "2021", title=f"Paper {k}") for k in range(7)] + [entry(-1, "2022", title="Stray")]
        file_content = env(vis_keywords_by_cluster=[["a"]], cluster_purities=[0.5], keyphrase_display={},
                           vis_data=entries)
        return env(file_content=file_content, sorted_entries=entries, filename="/data/big.pickle")

    def test_every_title_lists_them_all_in_reference_order(self, big):
        _comments, columns, rows = tables.group_table(big, displaystate.CLUSTER, every_title=True)
        assert columns[-1] == "Titles"
        assert rows[0][-1].split("\n") == [f"Author (2021): Paper {k}" for k in range(7)]
        _comments, columns, rows = tables.group_table(big, displaystate.CLUSTER)
        assert len(rows[0][-1].split("\n")) == tables.N_EXAMPLES, "control: by default, the examples"

    def test_the_document_closes_with_the_rest(self, big, tmp_path):
        path = tmp_path / "every.md"
        tables.save(big, displaystate.CLUSTER, path, every_title=True)
        text = path.read_text(encoding="utf-8")
        assert "## Misc" in text and "- Author (2022): Stray" in text and "- Author (2021): Paper 6" in text
        tables.save(big, displaystate.CLUSTER, path)
        assert "Stray" not in path.read_text(encoding="utf-8"), "control: by default, the groups alone"

    def test_a_spreadsheet_gets_a_row_per_paper_the_rest_last(self, big, tmp_path):
        _comments, columns, rows = tables.paper_table(big, displaystate.CLUSTER)
        assert columns == ["Cluster", "Title", "Authors", "Year", "Link"]
        assert len(rows) == 8 and rows[0][:2] == [0, "Paper 0"] and rows[-1][:2] == ["Misc", "Stray"]
        assert rows[0][3] == 2021 and isinstance(rows[0][0], int), "numbers stay numbers, for sorting"
        path = tmp_path / "every.tsv"
        tables.save(big, displaystate.CLUSTER, path, every_title=True)
        assert "Stray" in path.read_text(encoding="utf-8")


class TestExportScope:
    """What an export covers, as the map stands, and how it says so (`tables.export_scope`)."""

    @pytest.fixture
    def mapped(self):
        """Clusters 0, 1 and 2 of 3, 2 and 1 records, the first two from 2021 and the rest from 2023, stored in an
        order other than the map's, so that the export's indices and the map's differ."""
        entries = [entry(c, y, title=f"Paper {k}") for k, (c, y) in enumerate([(0, "2021"), (0, "2021"), (0, "2023"),
                                                                                (1, "2023"), (1, "2023"), (2, "2023")])]
        vis_data = entries[::-1]  # as the dataset stores them; the map sorts by cluster
        order = np.array([vis_data.index(e) for e in entries])
        file_content = env(vis_keywords_by_cluster=[["a"], ["b"], ["c"]], cluster_purities=[0.5, 0.9, None],
                           keyphrase_display={}, vis_data=vis_data)
        ds = env(file_content=file_content, sorted_entries=entries, sorted_orig_data_idxs=order,
                 filename="/data/mapped.pickle")

        def apply(filters):
            displaystate.init(ds.sorted_entries)
            displaystate.relabel_by_cutoffs(ds.sorted_entries, file_content.cluster_purities,
                                            min_purity=filters.min_purity, min_size=filters.min_size)
            displaystate.apply_filters(ds.sorted_entries, misc_mode=filters.misc_mode,
                                       maybe_year_range=filters.maybe_year_range, year_mode=filters.year_mode)
            return filters
        ds.apply = apply
        return ds

    def titles(self, ds, scope):
        return sorted(ds.file_content.vis_data[k].title for k in scope.maybe_record_idxs)

    def test_nothing_selected_and_no_filter_is_every_record(self, mapped):
        filters = mapped.apply(tables.Filters())
        assert tables.export_scope(mapped, filters, selection_data_idxs=[]) == tables.Scope()

    def test_nothing_selected_exports_what_the_filters_leave_selectable(self, mapped):
        filters = mapped.apply(tables.Filters(min_size=3, misc_mode=displaystate.GRAYED))
        scope = tables.export_scope(mapped, filters, selection_data_idxs=[])
        assert self.titles(mapped, scope) == ["Paper 0", "Paper 1", "Paper 2"]
        assert scope.maybe_description == ("Filters set in the map: clusters with fewer than 3 records shown as Misc; "
                                           "Misc grayed. Exported: the 3 records passing the filters.")
        _, _, rows = tables.group_table(mapped, displaystate.CLUSTER, scope=scope)
        assert [row[:2] for row in rows] == [[0, 3]], "the clusters below the cutoff get no row"

    def test_a_cluster_below_the_cutoffs_goes_with_the_rest(self, mapped, tmp_path):
        filters = mapped.apply(tables.Filters(min_size=3))  # Misc shown, so its records stay selectable
        scope = tables.export_scope(mapped, filters, selection_data_idxs=[])
        assert len(scope.maybe_record_idxs) == 6
        path = tmp_path / "every.md"
        tables.save(mapped, displaystate.CLUSTER, path, every_title=True, scope=scope)
        text = path.read_text(encoding="utf-8")
        assert "## Cluster 0" in text and "## Cluster 1" not in text and "## Cluster 2" not in text
        rest = text[text.index("## Misc"):]
        assert all(f"Paper {k}" in rest for k in (3, 4, 5)), "the map shows them as Misc, and so does the export"
        mapped.apply(tables.Filters())
        tables.save(mapped, displaystate.CLUSTER, path, every_title=True)
        assert "## Cluster 1" in path.read_text(encoding="utf-8"), "control: without the cutoff, a cluster of its own"

    def test_a_selection_of_the_search_results_is_named_by_the_search(self, mapped):
        filters = mapped.apply(tables.Filters())
        scope = tables.export_scope(mapped, filters, selection_data_idxs=[3, 4],
                                    search_string='"cat photo" ~2023', search_data_idxs=[4, 3])
        assert scope.maybe_description == 'Exported: the selection, the 2 results of the search “"cat photo" ~2023”.'
        assert self.titles(mapped, scope) == ["Paper 3", "Paper 4"]
        other = tables.export_scope(mapped, filters, selection_data_idxs=[3],
                                    search_string='"cat photo" ~2023', search_data_idxs=[4, 3])
        assert other.maybe_description == "Exported: the selection, 1 of them.", "control: one fewer is not the search"

    def test_search_results_the_filters_set_aside_are_counted_apart(self, mapped):
        filters = mapped.apply(tables.Filters(min_size=3, misc_mode=displaystate.GRAYED))  # clusters 1 and 2 grayed
        scope = tables.export_scope(mapped, filters, selection_data_idxs=[2],
                                    search_string="~2023", search_data_idxs=[2, 3, 4, 5])
        assert scope.maybe_description.endswith(
            "Exported: the selection, the 1 result of the search “~2023” passing the filters, of 4 in all.")
        everything = tables.export_scope(mapped, filters, selection_data_idxs=[2, 3, 4, 5],
                                         search_string="~2023", search_data_idxs=[2, 3, 4, 5])
        assert "of the search" not in everything.maybe_description, \
            "control: a selection holding the matches the filters set aside is not what selecting the results selects"

    def test_a_selection_of_everything_passing_is_named_so(self, mapped):
        filters = mapped.apply(tables.Filters(maybe_year_range=(2023, 2023), year_mode=displaystate.HIDDEN))
        scope = tables.export_scope(mapped, filters, selection_data_idxs=[2, 3, 4, 5])
        assert scope.maybe_description == ("Filters set in the map: records not from 2023 hidden. "
                                           "Exported: the selection, all 4 records passing the filters.")
        part = tables.export_scope(mapped, filters, selection_data_idxs=[2, 3])
        assert part.maybe_description.endswith("Exported: the selection, 2 of the 4 records passing the filters.")
        unfiltered = mapped.apply(tables.Filters())
        assert tables.export_scope(mapped, unfiltered, selection_data_idxs=range(6)) == tables.Scope(), \
            "selecting everything with no filter set is every record"

    def test_the_filters_are_named_as_set(self, mapped):
        filters = mapped.apply(tables.Filters(min_purity=0.6, min_size=2, maybe_year_range=(2021, 2022),
                                              grayed_selectable=True))
        scope = tables.export_scope(mapped, filters, selection_data_idxs=[])
        assert scope.maybe_description.startswith(
            "Filters set in the map: clusters with purity under 60% or fewer than 2 records shown as Misc; "
            "records not from 2021–2022 grayed; grayed records selectable. ")
        hidden = mapped.apply(dataclasses.replace(filters, year_mode=displaystate.HIDDEN))
        assert "selectable" not in tables.export_scope(mapped, hidden, selection_data_idxs=[]).maybe_description, \
            "with nothing grayed, whether grayed records can be selected goes unsaid"
        mapped.file_content.cluster_purities = None
        unrecorded = mapped.apply(tables.Filters(min_purity=0.6))
        assert tables.export_scope(mapped, unrecorded, selection_data_idxs=[]) == tables.Scope(), \
            "a purity cutoff on a dataset without purities moves nothing"


class TestSelection:
    """The export of a selection: only the groups it reaches, counted and listed by it."""

    def test_only_the_selected_clusters_get_rows(self, ds):
        comments, _columns, rows = tables.group_table(ds, displaystate.CLUSTER, scope=tables.Scope(frozenset({3, 4, 5})))
        assert [row[:3] for row in rows] == [[1, 2, 90.0], [2, 1, None]]
        assert "The dataset: 6 records. Exported: 3 of them." in comments
        _, _, everything = tables.group_table(ds, displaystate.CLUSTER)
        assert len(everything) == 3, "control: without a selection, every cluster"

    def test_a_partly_selected_cluster_counts_the_selection_and_keeps_its_purity(self, ds):
        _, _, rows = tables.group_table(ds, displaystate.CLUSTER, scope=tables.Scope(frozenset({3})))
        assert [row[:3] for row in rows] == [[1, 1, 90.0]]

    def test_a_year_keeps_its_own_themes_when_the_years_before_it_drop_out(self, ds):
        _, _, rows = tables.group_table(ds, displaystate.YEAR, scope=tables.Scope(frozenset({3})))
        assert [row[:5] for row in rows] == [[2023, 1, "ChatGPT", "GPT-4", None]], "More themes: its own, not 2021's"

    def test_the_summary_line_is_kept_beside_the_dataset_figures(self, ds):
        ds.file_content.dataset_purity = 0.56
        comments, _, _ = tables.group_table(ds, displaystate.CLUSTER, scope=tables.Scope(frozenset({0})))
        assert comments[1] == "The dataset: 6 records; cluster purity 56% on average. Exported: 1 of them."
        assert comments[2] == "Records: how many of the exported records are in it."

    def test_every_title_and_the_rest_follow_the_selection(self, tmp_path):
        entries = [entry(0, "2021", title=f"Paper {k}") for k in range(3)] + [entry(-1, "2022", title="Stray")]
        file_content = env(vis_keywords_by_cluster=[["a"]], cluster_purities=[0.5], keyphrase_display={},
                           vis_data=entries)
        big = env(file_content=file_content, sorted_entries=entries, filename="/data/big.pickle")
        path = tmp_path / "every.md"
        tables.save(big, displaystate.CLUSTER, path, every_title=True, scope=tables.Scope(frozenset({0, 2})))
        text = path.read_text(encoding="utf-8")
        assert "Paper 0" in text and "Paper 2" in text and "Paper 1" not in text and "Stray" not in text
        _, _, rows = tables.paper_table(big, displaystate.CLUSTER, scope=tables.Scope(frozenset({1, 3})))
        assert [row[1] for row in rows] == ["Paper 1", "Stray"]
        tables.save(big, displaystate.CLUSTER, path, every_title=True)
        assert "Paper 1" in path.read_text(encoding="utf-8"), "control: without a selection, every record"


class TestAuthorTable:
    @pytest.fixture
    def by_author(self, ds):
        from raven.visualizer import authors
        for k, e in enumerate(ds.file_content.vis_data):
            ds.file_content.vis_data[k] = env(**{**dict(e.items()), "author_group": 0 if k < 4 else 1})
        ds.sorted_entries = ds.file_content.vis_data
        ds.prolific_authors = env(names=["Ann", "Bob"], counts=[4, 2], by_name=[0, 1])
        ds.author_concentration = authors.Concentration(authors=10, single_share=0.5, gini=0.2)
        return ds

    def test_the_summary_survives_and_the_counts_line_replaces_records_and_themes(self, by_author):
        comments, columns, rows = tables.group_table(by_author, displaystate.AUTHORS_BY_PAPERS)
        assert comments[1].startswith("The dataset:")
        assert comments[2].startswith("Papers:") and not any(c.startswith(("Records:", "Themes")) for c in comments)
        assert comments[3].startswith("Example titles:")
        assert columns == ["Author", "Papers", "Records", "Example titles"]
        assert [row[:3] for row in rows] == [["Ann", 4, 4], ["Bob", 2, 2]]


class TestLinks:
    def test_a_doi_links_through_the_resolver_and_a_url_stands_in_for_it(self):
        with_doi = env(author="A", year="2021", title="t", doi="10.1000/xyz", url="https://example.org/x")
        with_url = env(author="A", year="2021", title="t", doi=None, url="https://example.org/x")
        neither = env(author="A", year="2021", title="t")
        assert tables._link(with_doi) == "https://doi.org/10.1000/xyz"
        assert tables._link(with_url) == "https://example.org/x"
        assert tables._link(neither) is None, "a dataset imported before they were kept"
        assert tables._describe(with_doi, with_link=True) == "A (2021): t https://doi.org/10.1000/xyz"
        assert tables._describe(neither, with_link=True) == "A (2021): t"

    def test_the_exports_of_every_paper_make_the_links_clickable(self, tmp_path):
        docx = pytest.importorskip("docx")
        import openpyxl
        entries = [env(cluster_id=np.int64(0), current_label_id=np.int64(0), year="2021", title="Linked",
                       author="Author", doi="10.1000/xyz"),
                   env(cluster_id=np.int64(0), current_label_id=np.int64(0), year="2022", title="Unlinked",
                       author="Author")]
        file_content = env(vis_keywords_by_cluster=[["a"]], cluster_purities=[0.5], keyphrase_display={},
                           vis_data=entries)
        ds = env(file_content=file_content, sorted_entries=entries, filename="/data/linked.pickle")
        path = tmp_path / "every.docx"
        tables.save(ds, displaystate.CLUSTER, path, every_title=True)
        links = [h.address for p in docx.Document(str(path)).paragraphs for h in p.hyperlinks]
        assert links == ["https://doi.org/10.1000/xyz"]
        tables.save(ds, displaystate.CLUSTER, path)
        document = docx.Document(str(path))
        assert [h.address for p in document.paragraphs for h in p.hyperlinks] == ["https://doi.org/10.1000/xyz"], \
            "the example titles link too"
        assert any("each with its DOI or URL" in p.text for p in document.paragraphs)
        path = tmp_path / "every.xlsx"
        tables.save(ds, displaystate.CLUSTER, path, every_title=True)
        sheet = openpyxl.load_workbook(str(path)).worksheets[0]
        assert sheet["E2"].hyperlink.target == "https://doi.org/10.1000/xyz" and not sheet["E3"].value

    def test_only_a_web_address_is_made_a_link(self, tmp_path):
        docx = pytest.importorskip("docx")
        import openpyxl
        urls = ["http://example.org/old", "HTTPS://example.org/loud", "www.example.org/no-scheme"]
        entries = [env(cluster_id=np.int64(0), current_label_id=np.int64(0), year="2021", title=f"Paper {k}",
                       author="Author", doi=None, url=url) for k, url in enumerate(urls)]
        file_content = env(vis_keywords_by_cluster=[["a"]], cluster_purities=[0.5], keyphrase_display={},
                           vis_data=entries)
        ds = env(file_content=file_content, sorted_entries=entries, filename="/data/urls.pickle")
        path = tmp_path / "every.docx"
        tables.save(ds, displaystate.CLUSTER, path, every_title=True)
        document = docx.Document(str(path))
        assert [h.address for p in document.paragraphs for h in p.hyperlinks] == urls[:2]
        assert any(p.text.endswith("www.example.org/no-scheme") for p in document.paragraphs), \
            "the address without a scheme is still there, as text"
        path = tmp_path / "every.xlsx"
        tables.save(ds, displaystate.CLUSTER, path, every_title=True)
        sheet = openpyxl.load_workbook(str(path)).worksheets[0]
        assert [(c.value, c.hyperlink.target if c.hyperlink else None) for c in sheet["E"][1:]] == [
            (urls[0], urls[0]), (urls[1], urls[1]), (urls[2], None)]
