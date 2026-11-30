"""The LLM's noise floor: two answers to the very same prompt, from two importer answer ledgers.

The importer keeps the LLM's answers in a ledger keyed by a hash of the whole prompt (`raven.librarian.sweep`), so
an import run with its ledger held aside asks everything afresh, and the prompts both ledgers hold were asked twice,
word for word. How much those answers' keywords overlap is what a difference between two imports has to exceed
before it means anything.

    python investigations/cluster-keywords/ledger_overlap.py OLD.jsonl NEW.jsonl

Prints how many prompts the two share, the overlap (Jaccard) of the keywords on each shared prompt, as a whole and
for the first six, and the spread. A reply is read as the importer reads it (`importer._parse_keyword_reply`), so one
that ignored the requested format and wrote a list under some prose still counts; keywords are compared as
`keyphrases` compares repeats.
"""

import json
import statistics
import sys

from raven.common import keyphrases
from raven.visualizer import importer


def answers(path: str) -> dict[str, str]:
    """`{prompt id: reply}` for every answer in the ledger at `path` that came back."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record.get("status") == "ok" and "id" in record:
                out[record["id"]] = record["answer"]["reply"]
    return out


def keywords(reply: str) -> list[str]:
    return importer._parse_keyword_reply(reply, -1) or []


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = {keyphrases._comparable(t) for t in a}, {keyphrases._comparable(t) for t in b}
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def main() -> None:
    old, new = answers(sys.argv[1]), answers(sys.argv[2])
    shared = sorted(old.keys() & new.keys())
    print(f"{len(old)} answers in the old ledger, {len(new)} in the new, {len(shared)} to the same prompt")
    if len(shared) < 2:
        return
    whole = [jaccard(keywords(old[k]), keywords(new[k])) for k in shared]
    first_six = [jaccard(keywords(old[k])[:6], keywords(new[k])[:6]) for k in shared]
    for name, values in (("whole lists", whole), ("first six", first_six)):
        q = statistics.quantiles(values, n=4)
        print(f"{name}: mean {statistics.mean(values):.2f}, quartiles {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}, "
              f"min {min(values):.2f}, max {max(values):.2f}")


if __name__ == "__main__":
    main()
