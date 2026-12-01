"""Author identity by full first name, an initial-only form resolved to the one full name it can be, and coverage of
the K most prolific authors, first-author and any-author."""
import collections
import pickle
import re
import sys

from raven.common import utils as common_utils

def norm(s):
    return common_utils.strip_diacritics(s).casefold().strip()

def is_initials(first):
    return bool(re.fullmatch(r"(\w\.?[\s-]*)+", first)) and all(len(p.strip(".")) <= 1 for p in re.split(r"[\s-]+", first) if p)

def keyer(entries):
    """name -> canonical key. An initials-only first name joins the one full first name with that surname and initial."""
    full_by_initial = collections.defaultdict(set)
    for e in entries:
        for a in (getattr(e, "bibtex_author", None) or []):
            last, first = norm(" ".join(a.last)), norm(" ".join(a.first))
            if first and not is_initials(first):
                full_by_initial[(last, first[0])].add(first)
    def key(a):
        last, first = norm(" ".join(a.last)), norm(" ".join(a.first))
        if first and is_initials(first):
            candidates = full_by_initial.get((last, first[0]), set())
            if len(candidates) == 1:
                return (last, next(iter(candidates)))
        return (last, first)
    return key

for path in sys.argv[1:]:
    with open(path, "rb") as f:
        entries = pickle.load(f)["vis_data"]
    key = keyer(entries)
    name = path.split("/")[-1].replace("-evidence.pickle", "")
    firsts = [key(e.bibtex_author[0]) for e in entries if getattr(e, "bibtex_author", None)]
    fc = collections.Counter(firsts)
    franked = [c for _, c in fc.most_common()]
    anys = [{key(a) for a in (getattr(e, "bibtex_author", None) or [])} for e in entries]
    ac = collections.Counter(a for s in anys for a in s)
    aranked = [a for a, _ in ac.most_common()]
    n = len(entries)
    first_cov = {k: sum(franked[:k]) / n for k in (8, 12, 16)}
    any_cov = {k: sum(bool(s & set(aranked[:k])) for s in anys) / n for k in (8, 12, 16)}
    print(f"{name:10} first: " + " ".join(f"top{k} {v:5.1%}" for k, v in first_cov.items())
          + f" (12th has {franked[11]})   any: " + " ".join(f"top{k} {v:5.1%}" for k, v in any_cov.items())
          + f" (12th has {ac[aranked[11]]})")
    print(f"{'':10} top any: {[(' '.join(k[::-1]).title(), c) for k, c in ac.most_common(4)]}")
