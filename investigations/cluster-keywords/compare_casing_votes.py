"""Score casing-vote candidates against the surface-only vote (old), from one spaCy pass per corpus.

Run from the repository root with the venv's Python, the datasets as arguments:

    PYTHONPATH=. .venv/bin/python investigations/cluster-keywords/compare_casing_votes.py DATASET.pickle ...

Reproduces the importer's text (`_format_entry_for_analysis`: the title sentence-cased, then the abstract, NFKC)
and spaCy's `en_core_web_sm`, and recomputes each record's casing votes under every candidate from the same parse.

B  lemma votes from common nouns only
C  B, and a mixed-case spelling of the bare word in a record beats the lemma votes there
D1 B, dropping a capitalized lemma vote whose source word the corpus never writes in lowercase
D2 B, with no lemma vote ever giving an initial capital
E  D2 + C's mixed-case priority

Prints, per candidate, the words whose casing-table entry differs from the old vote's.
"""
import collections
import pickle
import sys

import spacy

from raven.common import keyphrases

def text_of(e):
    title = keyphrases.sentence_case(e.title or "")
    ab = getattr(e, "abstract", "") or ""
    t = title + ".\n\n" + ab if title and ab else title or ab
    return keyphrases.nfkc(t)

def region_tokens(doc):
    tokens = list(doc)
    breaks = [k for k, t in enumerate(tokens) if t.is_space and "\n\n" in t.text]
    region = tokens[breaks[0] + 1:] if breaks else tokens
    return [(t.text, t.lemma_.lower(), t.pos_) for t in region
            if not t.is_sent_start and any(ch.isalpha() for ch in t.text)]

def lemma_form(text, lemma):
    """The candidates' own copy of the case transfer, initial capital included, so that a later change to
    `keyphrases._lemma_form` cannot change what this script measures. `None` for mixed case."""
    if text.islower():
        return lemma
    if text.isupper() and len(text) > 1:
        return lemma.upper()
    if len(text) > 2 and text.endswith("s") and text[:-1].isupper():
        return lemma.upper()
    if text[:1].isupper() and text[1:].islower():
        return lemma.capitalize()
    return None

def is_capitalized(form):
    return form[:1].isupper() and form[1:].islower()

def record_casing(toks, variant, lower_anywhere=frozenset()):
    forms = collections.defaultdict(collections.Counter)
    surface = collections.defaultdict(collections.Counter)
    for text, lemma, pos in toks:
        forms[text.lower()][text] += 1
        surface[text.lower()][text] += 1
        if variant == "old" or pos != "NOUN" or not lemma or lemma == text.lower():
            continue
        f = lemma_form(text, lemma)
        if f is None:
            continue
        if variant in ("D2", "E") and is_capitalized(f):
            continue
        if variant == "D1" and is_capitalized(f) and text.lower() not in lower_anywhere:
            continue
        forms[lemma][f] += 1
    out = {w: max(c.items(), key=lambda kv: (kv[1], kv[0] == w))[0] for w, c in forms.items()}
    if variant in ("C", "E"):
        for w, c in surface.items():
            mixed = [(n, f) for f, n in c.items() if lemma_form(f, w) is None]
            if mixed:
                out[w] = max(mixed)[1]
    return out

nlp = spacy.load("en_core_web_sm")
for path in sys.argv[1:]:
    with open(path, "rb") as f:
        d = pickle.load(f)
    recs = [region_tokens(doc) for doc in nlp.pipe([text_of(e) for e in d["vis_data"]], batch_size=256)]
    lower_anywhere = frozenset(t for toks in recs for t, _, _ in toks if t.islower())
    tables = {v: keyphrases.casing_table([{"casing": record_casing(toks, v, lower_anywhere)} for toks in recs])
              for v in ("old", "B", "C", "D1", "D2", "E")}
    a = tables["old"]
    print(f"== {path.rsplit('/', 1)[1]}: {len(recs)} records", flush=True)
    for v in ("B", "C", "D1", "D2", "E"):
        b = tables[v]
        changed = sorted(w for w in set(a) | set(b) if a.get(w, w) != b.get(w, w))
        print(f"-- {v}: {len(changed)} changed")
        print("   " + "   ".join(f"{w}: {a.get(w, w)}->{b.get(w, w)}" for w in changed))
