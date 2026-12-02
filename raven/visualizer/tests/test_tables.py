"""Unit tests for raven.visualizer.tables: the table of the clusters or the years, built and written."""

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
