"""Each year's Themes line under a few settings of the years' umbrella and shared thresholds, side by side.

`years_keyword_umbrella_fraction` drops a theme at least that share of the years have; `years_keyword_shared_fraction`
moves a theme that share of the years have after the year's own, past its first two shared ones. Neither changes
what the LLM is asked, only what the Themes line shows, so candidates cost nothing to compare. Written 2026-11-30,
when both were first guesses.

    python investigations/cluster-keywords/compare_year_thresholds.py DATASET.pickle [UMBRELLA:SHARED ...]

Defaults to three settings: 0.3:0.15, 0.5:0.25 (the shipped default) and 0.7:0.4. Writes Markdown to stdout, the
LLM's own list first for each year, and the Quoted line of the shipped setting last.
"""

import pickle
import sys

from unpythonic.env import env

from raven.visualizer import config as visualizer_config
from raven.visualizer import displaystate, entry_renderer


def themes_line(file_content, year: int, umbrella: float, shared: float) -> str:
    visualizer_config.years_keyword_umbrella_fraction = umbrella
    visualizer_config.years_keyword_shared_fraction = shared
    entry_renderer._distinctive_cache[:] = [None, {}]  # computed afresh for this setting
    lines = dict(entry_renderer.format_group_keywords(file_content, displaystate.YEAR, year))
    return lines.get("Themes", "")


def main() -> None:
    settings = [tuple(float(x) for x in arg.split(":")) for arg in sys.argv[2:]] or [(0.3, 0.15), (0.5, 0.25), (0.7, 0.4)]
    with open(sys.argv[1], "rb") as f:
        file_content = env(**pickle.load(f))
    years = file_content.year_keywords
    if years is None or years["llm_keywords"] is None:
        sys.exit("this dataset has no LLM keywords for its years")
    counts = {}
    for entry in file_content.vis_data:
        maybe_year = displaystate.year_of(entry)
        counts[maybe_year] = counts.get(maybe_year, 0) + 1
    for year, llm_keywords in zip(years["years"], years["llm_keywords"]):
        print(f"## {year} ({counts.get(year, 0)} records)\n")
        print(f"- LLM's list: {', '.join(llm_keywords)}")
        for umbrella, shared in settings:
            print(f"- **{umbrella:g} : {shared:g}**: {themes_line(file_content, year, umbrella, shared)}")
        themes_line(file_content, year, 0.5, 0.25)
        quoted = dict(entry_renderer.format_group_keywords(file_content, displaystate.YEAR, year)).get("Quoted", "")
        print(f"- Quoted: {quoted}\n")


if __name__ == "__main__":
    main()
