"""The Themes line of chosen clusters under three settings of `keyphrases.shared_last`, side by side.

`shared_last` moves a theme other clusters also have to the end of a cluster's list, past the cut at six, except the
first `keep` of them; a theme counts as shared when `shared_by` clusters have it. Which setting reads best was not
obvious, so all three are printed for clusters known from the shortlist reads (2026-11-30):

- current: keep 1, shared by 2 or more
- A: keep 2, shared by 2 or more
- B: keep 1, shared by 4 or more
- C: keep 2, shared by 5% of the clusters, and at least 2: B's threshold on a large corpus, A's on a small one

    python investigations/cluster-keywords/compare_shared_last.py CORPUS:CLUSTER,CLUSTER,... [...]

Reads `data/CORPUS-evidence.pickle`; writes Markdown to stdout. The umbrella filter, the display forms and the cut
at six are the Visualizer's own (`entry_renderer.format_cluster_keywords`).
"""

import math
import pickle
import sys
import pathlib

from unpythonic.env import env

from raven.common import keyphrases
from raven.visualizer import config as visualizer_config
from raven.visualizer import entry_renderer

DATA = pathlib.Path(__file__).parent / "data"
VARIANTS = {"current": dict(keep=1, shared_by=2), "A: keep 2": dict(keep=2, shared_by=2),
            "B: shared by 4+": dict(keep=1, shared_by=4), "C: keep 2, shared by 5%": dict(keep=2, shared_fraction=0.05)}


def themes(file_content, cluster_id: int, *, keep: int, shared_by: int | None = None, shared_fraction: float = 0.0,
           n: int = 6) -> list[str]:
    lists = keyphrases.without_umbrella_terms(file_content.cluster_llm_keywords,
                                              threshold_fraction=visualizer_config.clusters_keyword_umbrella_fraction)
    if shared_by is None:
        shared_by = max(2, math.ceil(shared_fraction * len(lists)))
    lists = keyphrases.shared_last(lists, keep=keep, shared_by=shared_by)
    display = getattr(file_content, "keyphrase_display", None) or {}
    terms = keyphrases.display_forms(lists[cluster_id], display)
    return [t for t in terms if t != "<unknown topic>"][:n]


def main() -> None:
    for arg in sys.argv[1:]:
        corpus, clusters = arg.split(":")
        with open(DATA / f"{corpus}-evidence.pickle", "rb") as f:
            file_content = env(**pickle.load(f))
        print(f"# {corpus}\n")
        for cluster_id in (int(c) for c in clusters.split(",")):
            phrases = entry_renderer.format_cluster_keywords(file_content, cluster_id)
            quoted = next((text for caption, text in phrases if caption == "Quoted"), "")
            print(f"## Cluster {cluster_id}\n")
            print(f"- LLM's list: {', '.join(file_content.cluster_llm_keywords[cluster_id])}")
            for name, settings in VARIANTS.items():
                print(f"- **{name}**: {', '.join(themes(file_content, cluster_id, **settings))}")
            print(f"- Quoted: {quoted}\n")


if __name__ == "__main__":
    main()
