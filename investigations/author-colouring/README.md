# Colouring the map by author

Whether colouring the Visualizer's map by first author can work, and where the cutoff for the "Others" group falls,
measured on the six current datasets (2026-12-01).

## Scripts

- `author_keys.py` — for each dataset given, how much of it the K most prolific authors cover (K = 8, 12, 16), counting
  first authors only and counting every author position, with the record going to its most prolific author. Prints
  the top authors too, so the identity key can be checked by eye.
  `python investigations/author-colouring/author_keys.py investigations/cluster-keywords/data/*-evidence.pickle`

## Findings

**Author identity needs a key of its own.** Surname plus first initial merges different people wholesale: in two of
the corpora every one of the five most frequent keys was a common Chinese surname with an initial, standing for many
researchers at once. Surname plus full first name splits one person whose records carry both "I." and the full name.
What works on these data is the full first name, with an initials-only form attached to the one full name in the
corpus it can be, and left as its own key where several fit. A placeholder such as "Unknown" turns up as a prolific
author in one corpus and has to be excluded.

**The coloured share is small whichever way it is counted.** With that key:

| corpus size | top 12 first authors cover | top 12 in any position cover |
|---|---|---|
| ~12k | 1.5% | 6.4% |
| ~2.5k | 2.1% | 5.1% |
| ~2k | 2.0% | 3.3% |
| ~1.3k | 2.8% | 9.5% |
| ~160 | 11.7% | 8.0% |
| ~130 | 15.8% | 14.3% |

In the two small corpora the twelfth first author has one record, so a colour there marks one paper and says nothing
about who writes a lot. So colouring by author picks out a handful of people on a map that stays almost entirely
"Others": a highlight rather than a partition of the corpus, as clusters and years are.
