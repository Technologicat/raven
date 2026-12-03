#!/bin/bash
# Every test corpus again, with the importer as it stands at the current commit: LLM keywords given the phrase
# evidence, agglomerative clustering, the year keywords, embeddings, DOIs and URLs. The datasets of
# `run_llm_evidence_imports.sh` and both AOKK v3 variants of `run_aokk_years.sh`, without arXiv's repeat run.
#
# Runs from a worktree frozen at the current commit, so the main tree can change meanwhile. Outputs go beside the
# earlier ones, named with the suffix given as the first argument (default: today's date). Smallest corpora first;
# a dataset that already exists is skipped, so running this again resumes. Run from anywhere:
#
#     bash investigations/cluster-keywords/run_final_imports.sh [SUFFIX]
set -u
SUFFIX=${1:-$(date +%F)}
cd /home/jje/Documents/koodit/raven || exit 1
WT=.claude/worktrees/reimport-$SUFFIX
[ -e "$WT" ] || git worktree add --detach "$WT" HEAD > /dev/null 2>&1 || { echo "no worktree"; exit 1; }
echo "$(date +%T) importer at $(git -C "$WT" rev-parse --short HEAD), suffix $SUFFIX"
R=00_stuff/rawdata
H=$R/100000_most_relevant_refs_of_hydrogen_productionzip
OUT=investigations/cluster-keywords/data

run() {  # name, then the BibTeX inputs
    local name=$1-$SUFFIX; shift
    if [ -f "$OUT/$name.pickle" ]; then
        echo "$(date +%T) $name: already imported, skipping"
        return
    fi
    echo "$(date +%T) $name: importing"
    PYTHONPATH="$PWD/$WT" .venv/bin/python "$WT/investigations/cluster-keywords/import_with_evidence.py" on \
        --clustering agglomerative --llm required --log "$OUT/$name.log" "$OUT/$name.pickle" "$@" > /dev/null 2>&1
    echo "$(date +%T) $name: finished with status $?"
}

run geography-evidence $R/biology_geography_health_education/202512/geography.bib
run biology-evidence   $R/biology_geography_health_education/202508/biology.bib
run aokk-v3-kept-evidence          $R/AOKK/scopebib-2026-11-25-rules-v3/03c-kept.bib
run aokk-v3-kept-and-held-evidence $R/AOKK/scopebib-2026-11-25-rules-v3/kept-and-held.bib
run aokk-evidence      $R/AOKK/scopebib-2026-11-full/run-without-retracted/kept-and-held.bib
run arxiv-evidence     00_stuff/datasets/ai_papers/ai_papers_202611.bib
run eccomas-evidence   00_stuff/datasets/ECCOMAS2024/success_final_manually_fixed_and_added_missing_abstracts.bib
run hydrogen-evidence  $H/savedrecs.bib $H/savedrecs-2.bib $H/savedrecs-3.bib
echo "$(date +%T) all done"
