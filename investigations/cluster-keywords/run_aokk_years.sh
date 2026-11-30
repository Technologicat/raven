#!/bin/bash
# The two AOKK v3 variants again, with LLM keywords given the evidence, now with the year keywords, from a worktree
# frozen at the current commit, so the main tree can be pulled meanwhile. Outputs beside this morning's, as -years.
set -u
cd /home/jje/Documents/koodit/raven || exit 1
WT=.claude/worktrees/reimport-years
[ -e "$WT" ] || git worktree add --detach "$WT" HEAD > /dev/null 2>&1 || { echo "no worktree"; exit 1; }
R=00_stuff/rawdata
OUT=investigations/cluster-keywords/data
for pair in "aokk-v3-kept-and-held-evidence-years:$R/AOKK/scopebib-2026-11-25-rules-v3/kept-and-held.bib" \
            "aokk-v3-kept-evidence-years:$R/AOKK/scopebib-2026-11-25-rules-v3/03c-kept.bib"; do
    name=${pair%%:*}; bib=${pair#*:}
    if [ -f "$OUT/$name.pickle" ]; then echo "$(date +%T) $name: already imported, skipping"; continue; fi
    echo "$(date +%T) $name: importing"
    PYTHONPATH="$PWD/$WT" .venv/bin/python "$WT/investigations/cluster-keywords/import_with_evidence.py" on \
        --clustering agglomerative --llm required --log "$OUT/$name.log" "$OUT/$name.pickle" "$bib" > /dev/null 2>&1
    echo "$(date +%T) $name: finished with status $?"
done
