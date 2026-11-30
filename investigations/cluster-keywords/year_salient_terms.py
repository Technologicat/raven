"""The phrases most characteristic of each year: those the year's records use more than the other years' do.

The phrase keywords rank a group's phrases by how common they are in it, which suits a cluster, being one topic,
and not a year, which is a mixture of them: a year's commonest phrases are the field's standing vocabulary
("model", "capability"). The question for a year is which phrases it over-uses against the rest of the corpus.

The score is the log-odds ratio with an informative Dirichlet prior, z-scored: Monroe, Colaresi & Quinn (2008),
"Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict",
Political Analysis 16(4), https://doi.org/10.1093/pan/mpn018 (section 3.5). A phrase's count is the number of a
year's records using it. The prior is the whole corpus's counts, so a phrase used in one or two records is pulled
toward the corpus rate and cannot score high on its own; the z-score divides by the estimate's spread for the same
reason.

    python investigations/cluster-keywords/year_salient_terms.py DATASET.pickle NLP_CACHE.pickle [N]

`NLP_CACHE.pickle` is the importer's cache of the records' phrase candidates, beside the input BibTeX file, in the
records' order. Prints, per year, its `N` (default 12) most characteristic phrases with their z-score and the share
of the year's records using them, beside the dataset's own Quoted line for the year.
"""

import collections
import math
import pickle
import sys

from unpythonic.env import env

from raven.common import keyphrases
from raven.visualizer import displaystate, entry_renderer


def log_odds_z(year_counts: collections.Counter, rest_counts: collections.Counter,
               prior: dict[str, float]) -> dict[str, float]:
    """Each phrase's z-scored log-odds of being used in the year rather than in the rest, under `prior`."""
    n_year, n_rest, a0 = sum(year_counts.values()), sum(rest_counts.values()), sum(prior.values())
    scores = {}
    for term, a in prior.items():
        y_i, y_j = year_counts.get(term, 0), rest_counts.get(term, 0)
        delta = (math.log((y_i + a) / (n_year + a0 - y_i - a)) - math.log((y_j + a) / (n_rest + a0 - y_j - a)))
        scores[term] = delta / math.sqrt(1.0 / (y_i + a) + 1.0 / (y_j + a))
    return scores


def main() -> None:
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    with open(sys.argv[1], "rb") as f:
        file_content = env(**pickle.load(f))
    with open(sys.argv[2], "rb") as f:
        cache = pickle.load(f)
    terms, display = keyphrases.normalize(cache["entry_keyphrases"])
    if len(terms) != len(file_content.vis_data):
        sys.exit(f"the cache holds {len(terms)} records and the dataset {len(file_content.vis_data)}")
    by_year = collections.defaultdict(collections.Counter)  # year -> phrase -> records using it
    records = collections.Counter()
    for record_terms, entry in zip(terms, file_content.vis_data):
        maybe_year = displaystate.year_of(entry)
        if maybe_year is None:
            continue
        records[maybe_year] += 1
        by_year[maybe_year].update(set(record_terms))
    corpus = collections.Counter()
    for counts in by_year.values():
        corpus.update(counts)
    prior = dict(corpus)  # the corpus's own counts, weighing as much as the data
    for year in sorted(by_year):
        rest = corpus.copy()
        rest.subtract(by_year[year])
        scores = log_odds_z(by_year[year], rest, prior)
        top = sorted(scores, key=scores.get, reverse=True)[:n]
        print(f"## {year} ({records[year]} records)\n")
        print("- **Salient**: " + ", ".join(f"{display.get(t, t)} ({scores[t]:.1f}, {by_year[year][t] / records[year]:.0%})"
                                             for t in top))
        quoted = dict(entry_renderer.format_group_keywords(file_content, displaystate.YEAR, year)).get("Quoted", "")
        print(f"- Quoted now: {quoted}\n")


if __name__ == "__main__":
    main()
