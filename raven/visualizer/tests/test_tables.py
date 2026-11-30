"""Unit tests for raven.visualizer.tables: the table of the clusters or the years, built and written."""

import numpy as np
import pytest

from unpythonic.env import env

from raven.common import tabular
from raven.visualizer import displaystate, tables


def entry(cluster_id: int, year: str):
    return env(cluster_id=np.int64(cluster_id), current_label_id=np.int64(cluster_id), year=year, title="t")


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
    return env(file_content=file_content, sorted_entries=entries, filename="/data/test.pickle")


class TestGroupTable:
    def test_clusters_by_number_with_size_purity_and_keywords(self, ds):
        _comments, columns, rows = tables.group_table(ds, displaystate.CLUSTER)
        assert columns == ["Cluster", "Records", "Purity (%)", "Themes", "Quoted", "All themes"]
        assert [row[:3] for row in rows] == [[0, 3, 50.0], [1, 2, 90.0], [2, 1, None]]
        assert rows[0][3:] == ["chatbots, LLMs", "student", "chatbots, LLMs"]

    def test_ranked_groupings_order_the_same_rows(self, ds):
        _, _, by_purity = tables.group_table(ds, displaystate.PURITY)
        _, _, by_size = tables.group_table(ds, displaystate.SIZE)
        assert [row[0] for row in by_purity] == [1, 0, 2]  # a cluster with no purity last
        assert [row[0] for row in by_size] == [0, 1, 2]

    def test_an_unknown_topic_is_left_out_of_all_themes(self, ds):
        _, _, rows = tables.group_table(ds, displaystate.CLUSTER)
        assert rows[1][5] == "simulation"

    def test_years_with_their_records_themes_and_salient_phrases(self, ds):
        _, columns, rows = tables.group_table(ds, displaystate.YEAR)
        assert columns == ["Year", "Records", "Themes", "Quoted", "All themes"]
        assert rows == [[2021, 3, "early", None, "early"], [2023, 3, "ChatGPT", "GPT-4", "ChatGPT"]]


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
