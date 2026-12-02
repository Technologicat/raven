"""Three candidate measures of how focused a prolific author's work is, compared on Visualizer datasets.

- **share**: the fraction of an author's papers in their commonest cluster.
- **centroid**: the mean cosine similarity of each paper's embedding to the author's mean embedding.
- **pairwise**: the mean cosine similarity between every two of their papers (`raven.visualizer.authors.focus`).

Prints each measure's range, how many distinct values the share takes, and the Spearman rank correlations between
the measures and with the author's paper count. Needs datasets that keep the records' embeddings (`vectors`).

    python investigations/author-colouring/focus_measures.py investigations/cluster-keywords/data/aokk-v3-*-links.pickle
"""

import collections
import pathlib
import pickle
import sys

import numpy as np
from scipy.stats import spearmanr

from raven.visualizer import authors, config as visualizer_config, search

for path in sys.argv[1:]:
    with open(path, "rb") as f:
        file_content = pickle.load(f)
    entries, maybe_vectors = file_content["vis_data"], file_content.get("vectors")
    if maybe_vectors is None:
        print(f"{pathlib.Path(path).name}: no embeddings, skipped")
        continue
    for entry in entries:
        search.prepare_authors(entry)
    prolific = authors.find_prolific(entries, max_authors=visualizer_config.prolific_authors_max,
                                     min_papers=visualizer_config.prolific_authors_min_papers)
    pairwise = np.array(authors.focus(prolific, maybe_vectors), dtype=float)
    share, centroid = [], []
    for idxs in prolific.papers:
        clusters = collections.Counter(int(entries[k].cluster_id) for k in idxs)
        share.append(max(clusters.values()) / len(idxs))
        v = np.asarray(maybe_vectors[idxs], dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        mean = v.mean(axis=0)
        centroid.append(float((v @ (mean / np.linalg.norm(mean))).mean()))
    share, centroid, papers = np.array(share), np.array(centroid), np.array(prolific.counts)
    print(f"{pathlib.Path(path).name}: {len(pairwise)} authors")
    print(f"  pairwise {pairwise.min():.2f}-{pairwise.max():.2f}, median {np.median(pairwise):.2f}; "
          f"centroid {centroid.min():.2f}-{centroid.max():.2f}")
    print(f"  share: {len(set(np.round(share, 3)))} distinct values, 1.0 for {int((share == 1).sum())} authors")
    print(f"  Spearman: pairwise~share {spearmanr(pairwise, share).statistic:.2f}, "
          f"pairwise~centroid {spearmanr(pairwise, centroid).statistic:.2f}, "
          f"papers~pairwise {spearmanr(papers, pairwise).statistic:.2f}, "
          f"papers~centroid {spearmanr(papers, centroid).statistic:.2f}")
