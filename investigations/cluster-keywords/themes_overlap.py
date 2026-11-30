"""How much two imports' LLM themes agree, cluster by cluster: the yardstick for "is that difference noise?".

The LLM samples, so two runs of one prompt already differ. Given two datasets with the same clusters, prints per
cluster the overlap (Jaccard) of the LLM's whole theme lists and of the six shown, the corpus-wide mean and spread,
and where chosen clusters fall in that spread. Terms are compared as `keyphrases` compares repeats.

    python investigations/cluster-keywords/themes_overlap.py BEFORE.pickle AFTER.pickle [CLUSTER,CLUSTER,...]

Two runs of the same prompt measure the noise floor; two runs with a change between them measure noise plus the
change, so their overlap is a lower bound on what noise alone would give.
"""

import pickle
import statistics
import sys

from raven.common import keyphrases


def comparable_set(terms) -> set[str]:
    return {keyphrases._comparable(t) for t in terms if t != "<unknown topic>"}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def llm_lists(path: str) -> list[list[str]]:
    """A dataset's LLM keywords per cluster: `cluster_llm_keywords`, or, in a dataset from before that field (until
    2026-11-24), the label itself, which the LLM's keywords then were."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    lists = data.get("cluster_llm_keywords")
    return lists if lists is not None else data["vis_keywords_by_cluster"]


def main() -> None:
    before, after = llm_lists(sys.argv[1]), llm_lists(sys.argv[2])
    chosen = [int(c) for c in sys.argv[3].split(",")] if len(sys.argv) > 3 else []
    if len(before) != len(after):
        sys.exit(f"different clusterings: {len(before)} against {len(after)} clusters")
    whole = [jaccard(comparable_set(b), comparable_set(a)) for b, a in zip(before, after)]
    shown = [jaccard(comparable_set(b[:6]), comparable_set(a[:6])) for b, a in zip(before, after)]
    for name, values in (("whole lists", whole), ("first six", shown)):
        q = statistics.quantiles(values, n=4)
        print(f"{name}: mean {statistics.mean(values):.2f}, quartiles {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}, "
              f"min {min(values):.2f}")
    for c in chosen:
        rank_whole = sum(v < whole[c] for v in whole)
        print(f"cluster {c}: whole {whole[c]:.2f} (above {rank_whole} of {len(whole)}), first six {shown[c]:.2f}")


if __name__ == "__main__":
    main()
