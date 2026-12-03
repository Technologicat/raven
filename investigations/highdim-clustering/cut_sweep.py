#!/usr/bin/env python
"""Where to cut the agglomerative tree: for each cut, how many clusters are worth reading, and how much they hold.

    python investigations/highdim-clustering/cut_sweep.py NAME=EMBEDDINGS.npz[,EMBEDDINGS.npz...] [...] [--out-dir DIR]

Each corpus is clustered as the importer clusters it (`raven.visualizer.importer._agglomerative_labels`: centered
vectors, cosine, average linkage, clusters under `clustering_min_cluster_size` made outliers), but the tree is built
once and cut at many cluster counts. At each cut, each cluster's purity is measured as the importer measures it
(`raven.visualizer.importer._cluster_purities`), and a cluster counts as worth reading when its purity is at least
`--min-purity` and its size at least a threshold, under three candidate rules for the threshold:

- `fixed`: `--fixed` records, whatever the corpus's size;
- `share`: a share of the corpus, `--share`;
- `sqrt`: `--sqrt-factor` times the square root of the corpus's size.

The defaults make the three agree on a corpus of 1177 records: 20 records there.

Per corpus, writes `cut_sweep_NAME.tsv` (one row per cut) and prints, per rule, the cut that leaves the most records
in clusters worth reading, and the cut that gives the most such clusters.

Two checks run first, on one cut of each corpus, and stop the run if either fails: that the tree built here (SciPy)
cuts into the clusters the importer's scikit-learn call gives, and that the purity computed here, from neighbours
found once, equals the importer's.
"""

import argparse
import collections
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import clusterlab  # noqa: E402 -- beside this script


def importer_labels_from_raw(raw: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """The importer's post-processing of a raw cut: clusters under `min_cluster_size` become outliers (-1), the
    rest renumbered from 0 by first appearance (`_agglomerative_labels`)."""
    labels = np.full(len(raw), -1, dtype=np.int64)
    sizes = collections.Counter(raw.tolist())
    renumber = {}
    for idx, cluster in enumerate(raw.tolist()):
        if sizes[cluster] >= min_cluster_size:
            labels[idx] = renumber.setdefault(cluster, len(renumber))
    return labels


def purities(labels: np.ndarray, neighbours: np.ndarray, max_neighbours: int) -> list[tuple[int, float]]:
    """`(size, purity)` per cluster with a purity, from neighbours found once: the importer's measure."""
    result = []
    for cluster_id in range(int(labels.max()) + 1 if len(labels) else 0):
        members = np.where(labels == cluster_id)[0]
        k = min(len(members) - 1, max_neighbours)
        if k < 1:
            continue
        member_set = np.zeros(len(labels), dtype=bool)
        member_set[members] = True
        shares = []
        for idx in members:
            others = [j for j in neighbours[idx] if j != idx][:k]
            shares.append(float(member_set[others].mean()))
        result.append((len(members), float(np.mean(shares))))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpora", nargs="+", metavar="NAME=EMBEDDINGS.npz[,...]")
    parser.add_argument("--min-purity", type=float, default=0.5)
    parser.add_argument("--fixed", type=int, default=20)
    parser.add_argument("--share", type=float, default=20 / 1177)
    parser.add_argument("--sqrt-factor", type=float, default=20 / math.sqrt(1177))
    parser.add_argument("--out-dir", default=str(pathlib.Path(__file__).resolve().parent))
    opts = parser.parse_args()

    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import NearestNeighbors
    from raven.visualizer import config as visualizer_config
    from raven.visualizer import importer

    min_cluster_size = visualizer_config.clustering_min_cluster_size
    max_neighbours = importer.PURITY_MAX_NEIGHBOURS
    for spec in opts.corpora:
        name, paths = spec.split("=", 1)
        vectors = np.concatenate([clusterlab.load_vectors(path)[0] for path in paths.split(",")])
        n = len(vectors)
        thresholds = {"fixed": opts.fixed, "share": opts.share * n, "sqrt": opts.sqrt_factor * math.sqrt(n)}
        print(f"\n== {name}: {n} records; size thresholds: "
              + ", ".join(f"{rule} {t:.1f}" for rule, t in thresholds.items()), flush=True)

        t0 = time.perf_counter()
        centered = importer._centered(vectors)
        tree = linkage(centered, method="average", metric="cosine")
        _, neighbours = NearestNeighbors(n_neighbors=min(max_neighbours + 1, n), metric="cosine").fit(centered).kneighbors(centered)
        print(f"   tree and neighbours in {time.perf_counter() - t0:.1f} s", flush=True)

        # Check 1: the SciPy tree cuts as the importer's scikit-learn call does, at one cut.
        k_check = max(2, min(100, n // 10))
        ours = fcluster(tree, t=k_check, criterion="maxclust")
        theirs = AgglomerativeClustering(n_clusters=k_check, metric="cosine", linkage="average").fit_predict(centered)
        ari = adjusted_rand_score(theirs, ours)
        print(f"   check 1, the tree: at a cut of {k_check}, agreement with the importer's clustering ARI = {ari:.4f}")
        if ari < 0.99:
            print("   STOP: the tree built here does not cut as the importer's does", file=sys.stderr)
            return 1
        # Check 2: purity from neighbours found once equals the importer's.
        labels = importer_labels_from_raw(theirs, min_cluster_size)
        ref, _ = importer._cluster_purities(vectors, labels)
        here = [p for _, p in purities(labels, neighbours, max_neighbours)]
        ref = [p for p in ref if p is not None]
        if len(ref) != len(here) or not np.allclose(ref, here):
            print("   STOP: purity computed here differs from the importer's", file=sys.stderr)
            return 1
        print(f"   check 2, the purity: equal to the importer's on {len(here)} clusters")

        cuts = sorted(set(range(5, max(6, min(400, n // 3)), 5)))
        rows = []
        for k in cuts:
            labels = importer_labels_from_raw(fcluster(tree, t=k, criterion="maxclust"), min_cluster_size)
            clusters = purities(labels, neighbours, max_neighbours)
            row = {"cut": k, "clusters": len(clusters), "coverage": float(np.mean(labels >= 0))}
            for rule, threshold in thresholds.items():
                worth = [(size, p) for size, p in clusters if p >= opts.min_purity and size >= threshold]
                row[f"{rule}_clusters"] = len(worth)
                row[f"{rule}_records"] = sum(size for size, _ in worth)
            rows.append(row)

        pathlib.Path(opts.out_dir).mkdir(parents=True, exist_ok=True)
        out = pathlib.Path(opts.out_dir) / f"cut_sweep_{name}.tsv"
        columns = list(rows[0])
        out.write_text("\t".join(columns) + "\n" + "".join(
            "\t".join(f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in columns) + "\n"
            for row in rows))
        for rule in thresholds:
            best_records = max(rows, key=lambda row: (row[f"{rule}_records"], -row["cut"]))
            best_count = max(rows, key=lambda row: (row[f"{rule}_clusters"], -row["cut"]))
            print(f"   {rule:6s} most records at cut {best_records['cut']}: {best_records[f'{rule}_records']} records "
                  f"({best_records[f'{rule}_records'] / n:.0%}) in {best_records[f'{rule}_clusters']} clusters; "
                  f"most clusters at cut {best_count['cut']}: {best_count[f'{rule}_clusters']}")
        print(f"   wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
