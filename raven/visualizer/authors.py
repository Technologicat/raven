"""Prolific authors: who is who across a dataset's records, and which author's group each record goes in when the map is
coloured by author.

Author identity is the surname and the full given names. A record that gives only initials, "Bloggs, J. Q.", is that
author if the dataset knows exactly one full name to fit them, "Joan Quinn Bloggs"; where it knows several, the initials
stay an author of their own, there being no telling which is meant. Surname and initials alone would merge different
people wholesale, a common surname with a common initial being many researchers at once
(`investigations/author-colouring/` has the measurements).

The groups are the most prolific authors, counting every author of a record, at most `max_authors` of them and none with
fewer than `min_papers` papers; every other record is in Others (-1). A record by two of them goes to the more prolific,
so that it has one colour.
"""

__all__ = ["OTHERS", "ProlificAuthors", "find_prolific", "focus",
           "Concentration", "CONCENTRATION_EXPLANATION", "concentration", "format_concentration"]

import collections
import dataclasses
import re

import numpy as np

from ..common import utils as common_utils

OTHERS = -1

# Names standing for no author, which a database writes where it has none.
_PLACEHOLDERS = {"unknown", "anonymous", "anon", "n/a", "na"}


@dataclasses.dataclass
class ProlificAuthors:
    """The prolific authors of a dataset, most prolific first; an author's group number is their index here.

    `names`: each author as a byline writes them, "Joan Q. Bloggs".
    `counts`: how many of the dataset's records each author is on.
    `surnames`: each author's surname, normalized: lowercase, without diacritics.
    `by_name`: the group numbers in alphabetical order, by surname and then given names.
    `papers`: each author's records, as indices into the entries given to `find_prolific`: every record they are on,
              not only those in their group.
    """
    names: list[str]
    counts: list[int]
    surnames: list[str]
    by_name: list[int]
    papers: list[list[int]] = dataclasses.field(default_factory=list)


def _is_initials(given: str) -> bool:
    """Whether `given` names are initials alone: "J.", "J. Q.", "X.-M.", "JQ"."""
    parts = [part for part in re.split(r"[\s.\-]+", given) if part]
    return bool(parts) and all(len(part) == 1 or (part.isupper() and len(part) <= 3) for part in parts)


def _norm(text: str) -> str:
    return " ".join(common_utils.strip_diacritics(text).casefold().replace(".", " ").split())


def _authors(entries) -> list[list[tuple[tuple[str, str], str, str, int]]]:
    """Each entry's authors as `(key, full name, given names, index)`, the key being the identity `(surname, given
    names)`, normalized, and the index the author's position in `entry.author_surnames`, as
    `raven.visualizer.search.prepare_authors` gives them. A placeholder is left out."""
    full_by_initial = collections.defaultdict(set)  # (surname, first initial) -> the full given names seen with them
    for entry in entries:
        for surname, given in zip(getattr(entry, "author_surnames", []), getattr(entry, "author_given_names", [])):
            if given and not _is_initials(given):
                full_by_initial[(_norm(surname), _norm(given)[:1])].add(_norm(given))
    result = []
    for entry in entries:
        entry_authors = []
        for k, (surname, given, full_name) in enumerate(zip(getattr(entry, "author_surnames", []),
                                                             getattr(entry, "author_given_names", []),
                                                             getattr(entry, "author_full_names", []))):
            surname_key, given_key = _norm(surname), _norm(given)
            if surname_key in _PLACEHOLDERS and not given_key:
                continue
            if given and _is_initials(given):
                candidates = full_by_initial.get((surname_key, given_key[:1]), set())
                if len(candidates) == 1:
                    given_key = next(iter(candidates))
            entry_authors.append(((surname_key, given_key), full_name, given, k))
        result.append(entry_authors)
    return result


def find_prolific(entries, *, max_authors: int, min_papers: int) -> ProlificAuthors:
    """Find the prolific authors of `entries` (`dataset.sorted_entries`, their authors prepared by
    `raven.visualizer.search.prepare_authors`), and set each entry's `author_group`: the group number of its most
    prolific author among them, or `OTHERS`; and its `author_group_index`: that author's position among its authors,
    or `None`.

    `max_authors`: at most this many groups, the most prolific.
    `min_papers`: an author on fewer records than this is not a group, however few authors are.
    """
    authors = _authors(entries)
    counts = collections.Counter(key for entry_authors in authors for key in {key for key, *_ in entry_authors})
    spellings = collections.defaultdict(collections.Counter)  # key -> (full name, given names) -> how often written so
    for entry_authors in authors:
        for key, full_name, given, _k in entry_authors:
            spellings[key][(full_name, given)] += 1

    def display_name(key) -> str:
        # The commonest spelling with the given names written out, if any is; else the commonest.
        ranked = [spelling for spelling, _count in spellings[key].most_common()]
        written_out = [full_name for full_name, given in ranked if given and not _is_initials(given)]
        return written_out[0] if written_out else ranked[0][0]

    ranked_keys = sorted((key for key, count in counts.items() if count >= min_papers),
                         key=lambda key: (-counts[key], key))[:max_authors]
    group_of = {key: group for group, key in enumerate(ranked_keys)}
    papers = [[] for _ in ranked_keys]
    for k, entry_authors in enumerate(authors):
        for group in {group_of[key] for key, *_ in entry_authors if key in group_of}:
            papers[group].append(k)
    for entry, entry_authors in zip(entries, authors):
        in_groups = [(group_of[key], k) for key, _, _, k in entry_authors if key in group_of]
        entry.author_group, entry.author_group_index = min(in_groups) if in_groups else (OTHERS, None)
    return ProlificAuthors(names=[display_name(key) for key in ranked_keys],
                           counts=[counts[key] for key in ranked_keys],
                           surnames=[key[0] for key in ranked_keys],
                           by_name=sorted(range(len(ranked_keys)), key=lambda group: ranked_keys[group]),
                           papers=papers)


def focus(prolific: ProlificAuthors, vectors) -> list[float | None]:
    """How focused each prolific author's work is, in [-1, 1]: the mean cosine similarity between the embeddings of
    every two of their papers. Near 1, papers on one topic; lower, papers spread across the map. `None` for an author
    with fewer than two papers.

    `vectors`: the records' embeddings, a row per entry in the order `find_prolific` was given them.
    """
    # Two alternatives were measured and set aside (`investigations/author-colouring/`):
    #
    # - The share of an author's papers in their commonest cluster needs no embeddings, but with a few papers per
    #   author it takes only a handful of distinct values, and a large part of the authors tie at 1, so it ranks
    #   few of them.
    # - Each paper against the author's mean embedding ranks authors much as this does, but the mean is made of the
    #   papers it is compared with, so it sits closer to each of them the fewer there are, and the score rises as the
    #   paper count falls. Between every two papers, no paper is compared with itself, and the score barely depends
    #   on the count.
    result = []
    for idxs in prolific.papers:
        if len(idxs) < 2:
            result.append(None)
            continue
        v = np.asarray(vectors[idxs], dtype=np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        n = len(idxs)
        similarity_sum = float(np.sum(v @ v.T)) - n  # every ordered pair, less each paper with itself
        result.append(similarity_sum / (n * (n - 1)))
    return result


Concentration = collections.namedtuple("Concentration", ["authors", "single_share", "gini"])

#: What `format_concentration`'s readout means, for its tooltip.
CONCENTRATION_EXPLANATION = (
    "Authors: how many different people wrote the dataset's papers, counting every author of a paper.\n"
    "With one paper: the share of them who are on only one paper of the dataset.\n"
    "Gini: how unevenly the papers are spread over the authors, from 0, every author on as many papers, towards 1,\n"
    "a few authors on most of them. The Gini coefficient (Corrado Gini, 1912), best known for income inequality.\n"
    "\n"
    "All three depend on the dataset's size: in a small dataset nearly everyone has one paper. Compare datasets of\n"
    "similar size, or read them as a description of this one.")


def concentration(entries) -> Concentration | None:
    """How concentrated the authorship of `entries` is: how many authors there are, the share of them on only one of
    the records, and the Gini coefficient of the papers per author. `None` where no record has an author to read.

    An author is a person as `find_prolific` identifies them, counting every author of a record. The Gini coefficient
    is in [0, 1): 0 where every author is on as many papers, towards 1 where a few are on most of them.
    """
    papers = collections.Counter(key for entry_authors in _authors(entries) for key in {a[0] for a in entry_authors})
    if not papers:
        return None
    counts = np.sort(np.fromiter(papers.values(), dtype=np.float64))
    n = len(counts)
    # The mean absolute difference over every pair, halved and divided by the mean, from the sorted counts:
    # G = sum_i (2i - n - 1) x_i / (n sum_i x_i), with i from 1.
    gini = float(np.dot(2 * np.arange(1, n + 1) - n - 1, counts) / (n * counts.sum()))
    return Concentration(authors=n, single_share=float(np.mean(counts == 1)), gini=gini)


def format_concentration(maybe_concentration: Concentration | None, *, short: bool = False) -> str | None:
    """`maybe_concentration` as a readout, "3,767 authors, 89% with one paper, Gini 0.12", or `None`.

    `short`: "w/" for "with", for a row with little room.
    """
    if maybe_concentration is None:
        return None
    c = maybe_concentration
    return (f"{c.authors:,} author{'s' if c.authors != 1 else ''}, {c.single_share:.0%} {'w/' if short else 'with'}"
            f" one paper, Gini {c.gini:.2f}")
