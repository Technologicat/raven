# Clustering the map in high-D instead of in 2D

Whether the Visualizer's clusters should be found in the embedding space rather than in the 2D
projection, what that costs, and which algorithm to use once the fit moves there.

Measured 2026-08-31, against five corpora — of which **four count**; see the next section. No Visualizer
code was changed; this is the measurement that says what to change.

The question comes from `briefs/11_visualizer-importer-rework-brief.md` item 5, which
argued on principle that clustering the projection measures the projection. It does, and by how much is
now a number. Two of the same brief's other items — 2 (PCA preprocessing) and 3 (cosine-to-medoid
outlier assignment) — do **not** survive contact with the data, which is the part worth reading before
scheduling either.

## The corpora, and which of them count

Five corpora, but they do not carry equal weight. **AOKK, hydrogen, arXiv AI and ECCOMAS are
representative of what gets fed into Raven; banichuk is not** (Juha, 2026-08-31) — it is an old
hand-built bibliography, titles only, and pathological rather than merely small.

That is measured, not just asserted. Abstract coverage counted from the `.bib` files, and the geometry
from the embedding caches (1500-point sample for the pairwise figures):

| corpus | n | with abstract | ‖mean vector‖ | pairwise cosine mean | p1 – p99 | median distance |
|---|---|---|---|---|---|---|
| AOKK multisource | 5007 | 83% | 0.701 | 0.488 | 0.304 – 0.868 | **0.516** |
| hydrogen production | 21378 | 100% | 0.668 | 0.449 | 0.277 – 0.643 | 0.558 |
| arXiv AI | 958 | 100% | 0.657 | 0.431 | 0.234 – 0.620 | 0.568 |
| ECCOMAS 2024 | 2519 | 100% | 0.634 | 0.401 | 0.254 – 0.576 | **0.602** |
| banichuk | 531 | **0.4%** (2 of 541) | **0.900** | **0.810** | 0.626 – 0.927 | **0.184** |

**The last column connects this to `investigations/retrieval/`,** which found that *topical crowding*
costs retrieval independently of corpus size, and reported hydrogen's corpus median vector distance as
**0.574**. Measured here on the Visualizer's own embeddings it is 0.558 — near enough to be the same
quantity, though that study measured over RAG chunks and this one over `title + abstract`, so read the
two as consistent rather than as one number checked twice.

What the column adds is the ordering, and it is not the one the anisotropy column suggests: **AOKK is
more crowded than hydrogen**, not less (0.516 against 0.558). Both are searches aimed at one topic, which
is the shape that produces crowding, and AOKK is the tighter aim of the two (Juha's expectation,
2026-08-31, confirmed here). Two consequences worth carrying into the rework:

- The ~19%-of-corpus mega-cluster that every method finds on AOKK and on hydrogen is what a crowded
  corpus looks like from the clustering side, the same property that study saw from the retrieval side.
  **ECCOMAS is the control that makes this more than a story**: it is the least crowded corpus here
  (median distance 0.602) and its largest cluster is **6%** of the corpus against their 19%, with the
  most even size distribution of the five. A conference covering many subfields against two searches
  aimed at one topic — the mega-cluster tracks the crowding, and it was not put there by the algorithm.
- **The map and the retrieval index have a shared failure mode**, so a corpus that reads as crowded here
  is one to expect retrieval trouble on too — and AOKK is the first corpus to look crowded by this
  measure without having been examined for it. Its known search false positives are a separate matter
  and would sit at the *edges* of that mass rather than in it.

The four representative corpora agree closely on geometry. Banichuk is the outlier on every column:
almost no abstracts, and a mean vector of norm 0.900 — nearly all of every embedding pointing one way,
with all pairwise similarities crushed into a narrow high cone. So its margins between methods are tiny
by construction, and finding 5 shows them landing inside the arithmetic noise. **Read it as a
corroborating case at best, and never as a tie-breaker.**

Brief 11 designates banichuk as the evaluation instrument for the map, and that is not in conflict with
this: it is the instrument because Juha can judge its literature, which is about *ground truth being
available*, a different axis from being representative. The brief already anticipated the split — "test
both and label which is which" — and this section is that labelling.

### A precision trap in the caches, found here

**The importer caches embeddings in whatever dtype the embedding device was configured with**, so dtype
varies per cache with no flag saying so: AOKK's and ECCOMAS's are `float64`, and banichuk's, arXiv AI's
and hydrogen's are all `float16`. Sixteen-bit floats carry about three decimal digits, which is exactly
the precision these similarities are quoted to. (ECCOMAS was imported on 2026-08-31 through the same
pipeline that had produced some of the `float16` caches, so the dtype is not even stable over time on
one machine — it follows whatever the embedding device was configured with that day.)

It mattered. Normalizing at the cache's own dtype moved banichuk's k-means gap from +0.011 to **+0.019**,
which flips its ordering against HDBSCAN (+0.017) — a conclusion reversed by rounding. `clusterlab.normalize`
now upcasts to `float64` before doing anything, and every number in this write-up is post-fix. AOKK is
unaffected, being `float64` already, so findings 1–4 and 7 (all AOKK-only) never depended on it.

## What ships today

`importer.py` fits HDBSCAN twice, and the run that produces the visible answer is the wrong one.
`_cluster_highdim_semantic_vectors` fits with `metric="cosine"` on the 1024-dimensional embeddings and
then **discards its labels**, keeping only a stratified sample of points to train t-SNE on.
`_cluster_lowdim_data` fits again with `metric="euclidean"` on the 2D output, and *those* labels become
`entry.cluster_id` — what the app colours, labels and builds word clouds from.

## The metric, and why it needs a control

Cluster quality is a judgement, so the numbers here only narrow the field; the titles decide. The single
number used throughout is the **gap**:

    compactness   mean cosine of a clustered point to its own cluster's mean direction   (higher better)
    nearest       mean cosine between a cluster's mean direction and its nearest other   (lower better)
    gap           compactness - nearest

Positive means clusters are more like themselves than like each other, which is the whole claim a
cluster makes. **Everything is scored in the raw normalized embedding space**, whatever space the fit
ran in, or configurations fitted in different subspaces would not be comparable.

The gap alone is not enough, and reading it alone would have produced the wrong recommendation here.
It moves with both **coverage** (a method that clusters only the dense quarter of a corpus is scored
only on the easy points) and **cluster count** (cutting a corpus into more pieces can only bring the
pieces closer together). `matched_control.py` exists for that reason: it re-runs the competing methods
on *exactly* the subset HDBSCAN clustered, at *exactly* the cluster count HDBSCAN chose, and adds a
random labelling as a floor. Without it, HDBSCAN looked far better than it is — see finding 5.

## Findings

**1. The defect is real, and it is worth about 2.3× in headroom.** Every labelling is scored against a
random labelling matched to its own coverage and cluster count, since floors differ:

| labelling | clusters | coverage | gap | its own random floor | above floor |
|---|---|---|---|---|---|
| HDBSCAN in 2D — *what ships today* | 183 | 74% | −0.143 | −0.248 | +0.105 |
| HDBSCAN in high-D, `mcs=5 ms=1 eom` | 37 | 26% | +0.069 | −0.173 | +0.242 |
| agglomerative, matched coverage and k | 37 | 26% | +0.102 | −0.173 | +0.275 |

**It replicates on a second corpus in an unrelated domain.** ECCOMAS 2024 (computational mechanics,
2519 records) was imported through the shipped pipeline for exactly this check: its 2D labelling scores
**−0.155 against a floor of −0.282**, the same shape as AOKK's −0.143 against −0.248. Two corpora with
nothing in common but the pipeline, both landing a little above their floor with a negative gap.

The shipped map is not noise — it sits meaningfully above its floor. But its gap is **negative**: its
183 clusters are closer to each other, in the embedding space, than their own members are to their
centres. Inspection shows why — clusters 96 (LLMs in education), 143 (AI in higher education) and 181
(chatbots for learning) are near-duplicates of one another, split across the plane. That is exactly the
failure brief 11 predicted from t-SNE's crowding.

*Caveat on "above floor": the three rows have different coverage and cluster counts, so their floors are
not the same quantity. The column is a sanity check on direction, not a calibrated ratio.*

**2. The high-D clusters are topically coherent.** This is the judgement the numbers cannot make.
`clusters_raw_eom_5_1.txt` holds all 37 with their titles; every one is about one thing — AI in higher
education, self-regulated learning, LLMs in education, human-AI decision-making and XAI, medical
education, inclusive and special education, learning assistants, pedagogical agents, GenAI in language
learning. `clusters_centered_eom_5_1.txt` (78 clusters) is finer-grained and holds up at that
granularity too, down to six-entry clusters on clinical decision support and on social robots in
education.

**3. Brief item 2's premise is false for these corpora.** The brief proposed PCA 768→50 on the
hypothesis that "if first 50 components capture >95% variance, downstream quality should be nearly
identical". Measured: **50 components capture 53%**, 100 capture 67%, and even 300 reach only 90%. The
corpus is not low-dimensional in the variance sense.

More to the point, PCA makes the clustering *worse* where it counts. It lowers the noise fraction only
by splitting, and the resulting clusters are less separated in the real space:

| fit space | clusters | noise | gap |
|---|---|---|---|
| raw 1024-D | 37 | 74.4% | **+0.069** |
| PCA-100 | 92 | 63.8% | +0.029 |
| PCA-50 | 105 | 60.9% | +0.011 |
| PCA-10 | 133 | 54.5% | **−0.037** |

So brief 11's speculation that a middle space is "arguably the right home" does not hold here. PCA may
still be worth having as a *speed* measure for the t-SNE/UMAP step, which is a separate question this
did not test.

**4. Brief item 3, as stated, destroys what moving to high-D buys.** Assigning every HDBSCAN noise point
to its nearest medoid by cosine takes coverage to 100% and the gap from **+0.069 to −0.147** — back to
the shipped 2D map's quality. The reason is visible in the assignment itself: the median outlier sits at
**0.64** similarity to its winning medoid, against ~0.90 within clusters. Those points genuinely do not
belong to any cluster. If outlier assignment is wanted, it needs a similarity floor, and the floor is
doing all the work.

**5. k-means is consistently last. Agglomerative leads on the headline number, but that lead is
partly an artifact and survives on only one corpus.** At matched coverage and matched cluster count:

| corpus | n | k | coverage | | HDBSCAN | k-means | agglomerative | random |
|---|---|---|---|---|---|---|---|---|
| AOKK multisource | 5007 | 37 | 26% | gap | +0.069 | +0.034 | **+0.102** | −0.173 |
| | | | | size-weighted | +0.113 | −0.038 | **+0.120** | −0.173 |
| | | | | drop clusters <5 | +0.069 | +0.031 | **+0.101** | −0.173 |
| hydrogen production | 21378 | 536 | 21% | gap | +0.033 | +0.026 | **+0.076** | −0.194 |
| | | | | size-weighted | +0.027 | +0.012 | **+0.036** | −0.201 |
| | | | | drop clusters <5 | +0.033 | +0.020 | **+0.042** | −0.203 |
| arXiv AI | 958 | 20 | 19% | gap | +0.031 | +0.019 | **+0.067** | −0.199 |
| | | | | size-weighted | +0.018 | +0.005 | **+0.023** | −0.203 |
| | | | | drop clusters <5 | **+0.031** | +0.020 | +0.022 | −0.199 |
| ECCOMAS 2024 | 2519 | 59 | 22% | gap | +0.015 | +0.017 | **+0.049** | −0.204 |
| | | | | size-weighted | +0.003 | +0.002 | **+0.019** | −0.214 |
| | | | | drop clusters <5 | +0.015 | +0.008 | **+0.019** | −0.214 |
| *banichuk — not representative* | 531 | 24 | 51% | gap | *+0.017* | *+0.019* | *+0.025* | *−0.065* |

**The plain gap has a weighting hole, and agglomerative is the method that exploits it.** Compactness
averages over *points*; separation averages over *clusters*. So a two-member cluster gets the same vote
on separation as an 800-member one, and a singleton gets the best deal available — its compactness is
exactly 1.0 against its own mean, and alone in a sparse region it is far from every other centre.
Average linkage chains, so it leaves exactly that tail. Sliver counts (clusters of ≤2 members), where
HDBSCAN produced **none on any corpus**:

| corpus | k | agglomerative slivers | k left after dropping <5 |
|---|---|---|---|
| AOKK | 37 | 7 (3 singletons) | 27 |
| hydrogen | 536 | **140** | 330 |
| arXiv AI | 20 | 3 | 14 |
| ECCOMAS | 59 | 7 | 41 |

Two checks close the hole — weighting separation by cluster size, and discarding clusters under 5
members before scoring. Under them:

- **AOKK**: agglomerative's lead holds under both (+0.120 vs +0.113; +0.101 vs +0.069). Real.
- **hydrogen**: holds, but narrowly (+0.036 vs +0.027; +0.042 vs +0.033) and at the cost of 140 slivers.
- **ECCOMAS**: holds under both, and by the widest relative margin of the five — +0.019 against +0.003
  size-weighted, where HDBSCAN is all but indistinguishable from having found nothing.
- **arXiv AI**: collapses. +0.067 becomes +0.023 size-weighted — a 0.005 lead — and **+0.022 against
  HDBSCAN's +0.031** once slivers go, so HDBSCAN wins. The apparent factor-of-two was the slivers.

So the honest reading: **k-means is last under both robust checks on every representative corpus**, which
is the sturdiest result here and the part that speaks to Clust-Splitter. **Agglomerative leads on three
of four representative corpora under those checks and loses the fourth**, by margins a quarter the size
of the headline number.

**That comparison did not decide the method, and on reflection could not have.** The gap is computed over
clustered points only, so it says nothing about the 74–81% of papers HDBSCAN declines to place — and
declining to place them is what earns it a good score. Coverage decides it instead; see "What this
suggests for the rework". Worth noting as a pattern rather than a one-off: on this question the metric
was close, unstable under three different controls, and pointed the wrong way, while the quantity that
settled it was sitting in the coverage column the whole time.

An earlier version of this write-up claimed "three for three, ahead by roughly a factor of two". That
was the unweighted number believed too readily, and it is precisely the artifact the `≤2` column exists
to expose. In the *unmatched* comparison
(`method_comparison.tsv`) agglomerative looks poor and HDBSCAN looks dominant — because there
agglomerative is made to cover 100% of the corpus while HDBSCAN answers for a quarter of it. Most of
HDBSCAN's apparent advantage was coverage, not partition quality.

The two larger corpora are run with `leaf` selection here, not `eom`, because `eom` **collapses** on both
(finding 6) and a two-cluster split of 21378 records — 21367 in one, 6 in the other — tests nothing about
map quality whatever gap it posts. That is worth stating plainly rather than leaving in the table: an
earlier version of this write-up carried the `eom` numbers for hydrogen (HDBSCAN +0.101, agglomerative
+0.296) and they were an artifact of a fixture that could not discriminate.

**k-means standing in for MSSC is the relevant reading for Clust-Splitter** (brief 13). A real MSSC
solver would find a better optimum of the k-means objective, so the k-means row is a floor on the
centroid model rather than its ceiling — but it is last on all four representative corpora under both
robust checks, which is the sturdiest result in this table. It is also the only method that goes *below
the random floor's neighbourhood* on any check: −0.038 size-weighted on AOKK, where the random labelling
scores −0.173 and both rivals are positive. That is evidence against the centroid model fitting
literature embeddings, and it is worth having before anyone f2py-wraps 9k lines of Fortran.

Stated exactly, because "last everywhere" would be an overstatement by two hundredths: on the *plain*
gap it edges HDBSCAN on ECCOMAS (+0.017 against +0.015) and on banichuk (+0.019 against +0.017). Both
margins are 0.002, which is the noise, and both vanish under either robust check — but they are why the
claim above is about the robust checks rather than about all three.

The caveat that keeps this from being decisive: Lloyd's algorithm is a weak solver, and "the objective is
wrong for this data" and "this solver finds bad optima of it" predict the same table. Distinguishing them
needs the real solver, which is the wrapping job itself.

**6. HDBSCAN's cluster count is unstable across corpora at fixed hyperparameters, to the point of
collapsing.** The same `mcs=5, ms=1, eom` gives:

| corpus | n | clusters | coverage |
|---|---|---|---|
| AOKK multisource | 5007 | 37 | 26% |
| arXiv AI | 958 | **2** | 87% |
| hydrogen production | 21378 | **2** | 100% |
| ECCOMAS 2024 | 2519 | **2** | 79% |
| *banichuk — not representative* | 531 | *24* | *51%* |

**On three of the four representative corpora, `eom` collapses**, and hydrogen's two clusters hold 21367
records and 6. That is not a map. For a tool that imports whatever bibliography a user hands it, this is
a serious drawback independent of partition quality: there is no setting that is right for the next
corpus, and the failure is silent — the importer would log "2 clusters detected" and carry on to build a
word cloud out of it.

ECCOMAS made this worse rather than better, which is the useful direction for a fifth corpus to move a
finding. Before it, AOKK and banichuk were two corpora out of four where `eom` behaved, and it was
possible to read the collapses as the odd cases; at three out of four, behaving is the odd case. Note
also which way discounting banichuk cuts — it is now one of only *two* corpora where `eom` works at all,
and the other is not representative either way, so leaning on it would have made HDBSCAN look far more
dependable than it is. Agglomerative cut at a target count or a distance threshold is predictable in a
way this is not. `sweep_hydrogen.tsv` has the `eom`/`leaf` comparison at that size.

**7. The embeddings are strongly anisotropic, and centering helps.** The corpus mean vector has norm
**0.70** — most of every embedding points in one shared direction — which compresses pairwise cosines
into a narrow band (mean 0.49, sd 0.10). Removing the mean direction widens that band (mean 0.00,
sd 0.16). Fitting on centered vectors moves AOKK from 37 clusters / 74.4% noise to **78 clusters /
68.5% noise**, at a small separation cost (gap +0.069 → +0.060), and the extra clusters are coherent
(finding 2). *The link between the anisotropy measurement and the clustering improvement is inference,
not something measured — both facts are solid, the arrow between them is not tested.*

**8. No method reaches high coverage and positive separation together.** Across HDBSCAN, k-means,
agglomerative at fixed k, and agglomerative cut by distance threshold, the gap goes negative once
coverage passes roughly 50%. This looks like a property of the corpora rather than of any algorithm:
literature embeddings are a dense continuum with a few dense knots in it, and a labelling that assigns
every paper to a cluster is drawing boundaries through the continuum. **The honest map has outliers.**
That is a product decision as much as a technical one, since the current map shows 74% coverage and the
high-D fit would show less.

**9. The outliers are mostly between clusters, not apart from them — and mostly an artifact of the size
threshold.** Asked by Juha on 2026-09-01: are unplaced records genuinely unlike everything, or is the
clustering failing to place them? `outlier_anatomy.py` separates those, and the two possibilities want
different responses.

Run on all five corpora, medians throughout, clustered → outlier:

| corpus | n | outliers | nearest center | **margin** | local density | singletons |
|---|---|---|---|---|---|---|
| hydrogen | 21378 | 28 (0.1%) | 0.753 → 0.674 | 0.042 → **0.010** | 0.728 → 0.618 | **0** |
| AOKK | 5007 | 57 (1.1%) | 0.776 → 0.687 | 0.048 → **0.010** | 0.706 → 0.638 | 1 |
| ECCOMAS | 2519 | 49 (1.9%) | 0.731 → 0.637 | 0.064 → **0.012** | 0.617 → 0.551 | 1 |
| arXiv AI | 958 | 98 (10.2%) | 0.773 → 0.655 | 0.090 → **0.016** | 0.625 → 0.579 | 9 |
| *banichuk* | 531 | 145 (27.3%) | 0.957 → 0.903 | 0.039 → **0.008** | 0.930 → 0.892 | 30 |

**The margin collapses four- to sixfold on every corpus while local density barely moves.** Local density
is the measure that does not depend on the clustering at all, so it carries the conclusion: the outliers
are not in sparse regions. They sit in normally-populated ones, near-equidistant between two clusters —
which is a *[spork](https://github.com/Technologicat/substrate-independent/blob/main/glossary.md#spork)* in the exact sense, a case satisfying
two branches that were assumed exclusive, and evidence about the taxonomy rather than about the paper.
Here the taxonomy is the cut level: a pile of records sitting between A and B says A and B are one
cluster at this resolution.

*Read the margin with one caveat: a point further from everything compresses all its similarities, so
margin and distance are not independent. Local density is the clean measurement.*

**Almost none are alone.** Hydrogen has **no** singletons among its 28 outliers, AOKK and ECCOMAS one
each; the rest arrive in groups of 2 to 4 that failed `min_cluster_size=5`. So the threshold
manufactures most of what the map calls an outlier. Only banichuk, whose geometry is pathological
throughout, has a real population of isolated records — 30, and it is the corpus this write-up otherwise
discounts.

**10. Cohesion is a better filter for small clusters than size, and it calibrates itself.** Lowering the
size threshold to 3 recovers 69 of arXiv's 98 outliers, but it buys real topics and junk drawers
together. Three of the recovered clusters, with their mean pairwise cosine:

| cluster | size | cohesion | what is in it |
|---|---|---|---|
| 73 | 3 | **0.644** | *Distilling the Knowledge in a Neural Network*, a distillation survey, *Distillation Scaling Laws* |
| 39 | 4 | **0.524** | the original diffusion paper, discrete diffusion, creativity in diffusion models |
| 60 | 4 | **0.307** | mind uploading, river-crossing algebra, protected attributes, crash data — grouped by exclusion |

Cluster 60's is the **lowest cohesion of any small cluster** in the corpus, and its contents are visibly
unrelated: average linkage merges what is left over, so a small cluster can be a residue rather than a
topic. Cohesion tells the two apart where size cannot.

**Small clusters are not worse than big ones on any corpus**, and on two they are better:

| corpus | median cohesion, clusters ≥5 | median cohesion, clusters <5 | small clusters kept | outliers recovered |
|---|---|---|---|---|
| hydrogen | 0.567 | 0.548 | 10 of 12 | 23 of 28 |
| AOKK | 0.543 | **0.568** | 14 of 16 | 48 of 57 |
| ECCOMAS | 0.513 | **0.525** | 14 of 15 | 45 of 49 |
| arXiv AI | 0.572 | 0.572 | 25 of 30 | 71 of 98 |
| *banichuk* | 0.908 | 0.903 | 32 of 42 | 88 of 145 |

Only the tail is residue. Keeping a small cluster when its cohesion clears the established clusters'
10th percentile recovers **more records than lowering the size threshold does, and leaves the residue
out** — on arXiv, 71 against the size rule's 69.

**And the criterion needs no size knob at all.** The calibration above splits clusters at
`min_cluster_size` to decide which are "established", which would smuggle the knob back in. It does not
have to: weighting every cluster's cohesion by its membership and taking the 10th percentile of *that*
gives the same threshold, because the big clusters dominate the weight anyway.

| corpus | p10 over clusters ≥5 | p10 size-weighted over all | difference |
|---|---|---|---|
| arXiv AI | 0.516 | 0.516 | **+0.000** |
| AOKK | 0.489 | 0.510 | +0.020 |
| ECCOMAS | 0.461 | 0.474 | +0.013 |

So the rule is: **a cluster survives when it is at least as coherent as this corpus's clusters
generally are.** No size threshold, and nothing for a user to have an opinion about — a size cut asks
"how small is too small?", which nobody can answer without seeing the corpus, where this asks a question
the corpus answers itself. What remains is a structural floor of two, since a singleton has no pairs to
be coherent over, which yields a definition worth having: **an outlier is a record that is alone, or one
in a group less coherent than the corpus's real clusters.**

## What this suggests for the rework

Not yet decided — this is the measurement, and the shape of the change is Juha's call. What the numbers
support:

- **Move the authoritative fit to high-D and make the 2D map presentation only.** Finding 1. The high-D
  fit is already being computed and thrown away.
- **Fit on centered vectors.** Finding 7. Cheap, and it buys granularity.
- **Use agglomerative average-linkage, with undersized clusters kept as outliers.** *Decided
  2026-08-31 (Juha): the outlier count settles it on its own, in agglomerative's favour. Not
  disqualified on 2026-09-01 by reading the keyword-labelled clusters, which was the remaining way it
  could have lost.* The gap
  comparison in finding 5 is genuinely close and was never going to decide this. Coverage is not close:

  | corpus | agglomerative, cut at 100, min size 5 | HDBSCAN, best non-degenerate |
  |---|---|---|
  | AOKK | 83 clusters, **99%** coverage | 37 clusters, 26% |
  | hydrogen | 88 clusters, **100%** coverage | 536 clusters, 21% |
  | ECCOMAS | 84 clusters, **98%** coverage | 59 clusters, 22% |
  | arXiv AI | 61 clusters, **90%** coverage | 20 clusters, 19% |
  | banichuk | 28 clusters, 73% coverage | 24 clusters, 51% |

  On these corpora HDBSCAN has only two settings available: label a fifth of the corpus, or collapse to
  two clusters (finding 6). Neither is a map. The shipped 2D map places 74% of papers, so adopting
  HDBSCAN in high-D would take coverage from 74% to ~20% — a regression a reader would notice
  immediately and a metric would not, since the gap *rewards* declining to answer.

  The outlier concept survives, which is what makes this different from brief item 3's unconditional
  assignment: the min-size filter still reports 1–10% of papers as outliers, and those are the ones in
  genuinely thin regions, rather than every paper HDBSCAN's density estimate could not place.
  - **A single cut level, k=100, works on every corpus we have** — 73% to 100% coverage, against the
    shipped map's 74% — so it is the default to ship (Juha, 2026-08-31: "if it works for all the corpora
    we have, let's ship it"). Note what that number is and is not: the tree is cut at 100, and how many
    clusters *survive* the min-size filter is the corpus's answer, not ours — 28 on banichuk, 88 on a
    corpus forty times its size. **The cut is a resolution, not a cluster count.**
  - **Which matters, because "how many clusters does this corpus have" has no answer.** On hydrogen, the
    same 21378 records yield:

    | method | clusters |
    |---|---|
    | HDBSCAN `eom` | 2 |
    | classical k-means, k chosen the usual way | ~4 — *Juha's recollection, not re-measured here* |
    | **agglomerative, cut at 100, min size 5** | **88** |
    | HDBSCAN `leaf` | 536 |

    Two orders of magnitude across methods on one corpus. Nothing in the data picks a number, so a tool
    that tries to discover one is really exposing its own criterion — and the two extremes are both
    useless, a 2-cluster map saying nothing and a 536-cluster one being no easier to read than the
    bibliography. Fixing the resolution and letting the corpus decide how many clusters clear it is the
    move that avoids the question.
  - **It also cuts cluster counts against what ships today, which was the hope going in.** AOKK: 183
    clusters in the shipped 2D map, 83 here, with coverage up from 74% to 99%.
  - **Keep a small cluster on its cohesion, not on its size, and expose no knob for it** (Juha,
    2026-09-01: "the fewer single outlier points we leave, the better, as long as those points are not
    in sparsely populated regions that really don't have anything else" — and, once the measurements
    were in, "if cohesion wins, we might not need a cluster size knob for the user"). Finding 10 says a
    small cluster is worth keeping when its members are actually similar to each other; that recovers
    more records than lowering a size threshold does, leaves the residue clusters out, and calibrates
    itself against the corpus. Only the floor of two survives, and it is structural rather than a
    setting.
  - **Cost at 21378 records: 1 min 44 s and 3.9 GB peak**, so the development machine's 32 GB is not
    troubled at this size. The n² distance matrix still governs, and ~50k would need about 20 GB, so the existing
    `max_n` sampling does not go away — it moves further out.
  - Average linkage chains, so AOKK's largest cluster holds 944 of 5007 papers and hydrogen's 4016 of
    21378 — **19% of the corpus in both cases**. That is not the method: HDBSCAN found the same AOKK mass
    at 818, and the crowding measurement above says both corpora genuinely have one. Worth watching, not
    a reason to reconsider.
- **Do not adopt brief item 3 unconditionally**, and treat brief item 2 as a speed measure rather than
  a quality one. Findings 3 and 4.
- **Expect fewer clusters and more outliers than the current map shows**, and decide deliberately how to
  present that. Finding 8.

## Small corpora: the cut at 100 does not transfer

Measured 2026-10-23 on two education corpora of 161 and 128 records (biology and geography teacher
education), each with a human-checked grouping published in a paper: two levels, six or seven clusters
of 10–45 records, each split into named items. `small_corpora.py` sweeps the cut and scores it against
that grouping. Agreement is the adjusted Rand index at the top level, a predicted outlier counting as a
cluster of its own.

| | biology | geography |
|---|---|---|
| shipped 2D labels the human grouping was made from | 0.84 | 0.85 |
| shipped 2D pipeline, re-imported today | 0.65 | 0.47 |
| high-D agglomerative, best cut (18–20 and 7–11) | 0.32 | 0.27 |
| coverage at cut 100, cohesion floor applied | 56% | 30.5% |

- **The cut at 100 fails outright below a few hundred records.** At 1.5 or fewer records per cut most
  clusters are singletons, and the cohesion floor then calibrates against clusters of two or three.
- **No cut reaches the human grouping**, and at the human's own count of six it is not the linkage:
  average, complete and Ward linkage and k-means, raw or centered, all land between 0.00 and 0.36 on
  biology. On geography the high-D tree gets nearer the *items* (0.40 at a cut of 40, against 0.57 for
  the 2D labels) than the clusters.
- **The yardstick is not independent of the method being replaced.** Both groupings were made by
  checking and editing the 2D clusterer's output (the maintainer, 2026-10-23), so the 2D rows are
  inflated by construction. A low high-D score means either a worse grouping at this size or merely a
  different one that would also have been accepted, and only reading the clusters tells those apart.
- **The membership-weighted cohesion floor, applied to every cluster, always discards up to a tenth of
  the records**: the clusters holding the least cohesive tenth sit below their own 10th percentile by
  construction. AOKK at cut 100 goes from 99% coverage to 90%. Finding 10 applied it to small clusters
  only, which needs a size to say what small is. The floor itself reproduces the 0.516 and 0.510 above
  (`clusterlab.cohesion_floor`).

### Looking for a size-free cohesion rule

`cohesion_rules.py`, 2026-10-23, at cut 100 (18 on the two small corpora). Coverage under three rules:

| corpus | p10 on clusters under 5 | p10 on every cluster | cohesion above the corpus background |
|---|---|---|---|
| arXiv AI | 97.2% | 91.0% | 95.7% |
| AOKK | 99.7% | 90.4% | 94.7% |
| ECCOMAS | 99.6% | 90.0% | 99.6% |
| hydrogen, savedrecs 1–3 | 99.9% | 90.7% | 98.1% |
| *banichuk* | 88.9% | 85.1% | 94.0% |
| biology | 99.4% | 92.5% | 92.5% |
| geography | 98.5% | 89.4% | 89.4% |

The background is the mean pairwise cosine of the corpus: a cluster passes when its members are more
alike than two records picked at random, which needs no size and no percentile. On the crowded corpora
it sits close to the p10 floor and drops about as much.

**What both size-free rules drop is large clusters looser than the background, and they are a kind of
group of their own.** arXiv AI's 28 (cohesion 0.37) is a junk drawer of records an AI corpus should not
hold: wormholes, the Oort cloud, category theory. Hydrogen's 226 (0.43) is the search's false positives:
hydrogen *peroxide* production in biology at its core, hydrogen sulfide and hydrogen cyanamide at its
edge. Off-topic for the corpus in both cases. The size threshold kept them as clusters for being large;
the background rule turns them into outliers. Which is right is a presentation question: a block of false
positives is something a reviewer wants to select and exclude in one go.

### How many entries describe a large cluster

`sample_size_probe.py`, 2026-10-23, with Qwen 3.8 27B (Q4_K_XL): hydrogen's two largest clusters at cut 100
(1864 and 1855 records), keyworded from 60 and from 200 entries spread from the center outwards, three runs
each. The importer sends 60 (`max_prompt_entries`).

| cluster | 60 vs 60 | 200 vs 200 | 60 vs 200 |
|---|---|---|---|
| photocatalysis | 0.81 | 0.46 | 0.63 |
| biohydrogen | 0.50 | 0.81 | 0.44 |

Mean Jaccard of keyword sets, case-folded. **The label's core is the same at both sizes** (photocatalytic
hydrogen production, water splitting, heterojunction; biohydrogen production, dark fermentation), and runs
at different sizes disagree no more than runs at the same size do. At 200 the last one or two keywords
came out more concrete in three of six runs (TiO₂, graphitic carbon nitride, *Clostridium*, volatile fatty
acids, where 60 gave *operating parameters*, *hydrogen yield*), which three runs cannot separate from
chance. **A larger number of runs is wanted before relying on that**, when this part of the importer is next
built. The cost of 200 is about 3.5 times the prefill: 42–50 s against 12–14 s on the first run of each.
Later runs of the same prompt hit the backend's cache, so only the first is what an import pays.

**The long thinking traces were the model walking the whole list.** The two longest (1555 and 2220 thinking
tokens, against about 500) were both at 60 entries, where the model went through every entry one by one;
at 200 it did not. On the way it named a misclustered record unprompted: a glioma cell-culture paper,
there for "hydrogen ion", in the biohydrogen cluster. So thinking length measures whether the model chose
to enumerate as much as whether it was confused. **The misfit was named in two of the three 60-entry runs of
that cluster and in none of the 200-entry ones**, though the sample includes it at both sizes. Unasked, the
flag comes and goes, so a prompt that wants it must ask for it. The runs are kept, gitignored, in
`sample_size_runs/`.

## Open, and deliberately not answered here

- **The 32 GB constraint.** The development machine has 32 GB and must keep working. HDBSCAN with `metric="cosine"` and
  agglomerative with `metric="cosine"` both materialize a full pairwise distance matrix — one such
  matrix is 3.7 GB at 21378 records and would be ~20 GB at 50k, which is what forces `importer.py`'s
  current `max_n=10000` sample. **Measured**: `matched_control.py` on the 21378-record hydrogen corpus
  peaked at **9.1 GB RSS** in 2 min 51 s, but that run holds several such matrices at once (it fits
  HDBSCAN, k-means and agglomerative in one process), so it is an upper bound on any single method
  rather than a per-method figure. The n² scaling is the part that matters, and it says 50k does not
  fit in 32 GB by this route.
  - Since the cached vectors are L2-normalized, euclidean and cosine are monotonically related and give
    an identical HDBSCAN hierarchy under `leaf` selection, which may open a tree-based path — **untested,
    and the equivalence argument does not extend to `eom`**, whose stability sums are not invariant under
    a monotone change of metric. Note also that a `ball_tree` in 1024 dimensions degenerates toward brute
    force, so the saving would be in memory rather than in time.
- ~~**A domain reader's verdict — the one thing that would actually settle the algorithm choice.**~~
  **Answered 2026-09-01, and the shape of the answer is worth stating exactly.** Coverage had already
  decided this: agglomerative places the hard datapoints that HDBSCAN declines, and that is not a close
  call. So the reading of the keyword-labelled clusters was **a disqualification test, not a second
  vote** — the one thing that could still have ruled agglomerative out was its cluster quality, and it
  did not (Juha's framing, and the correct one). Two lines of evidence *agreeing* would overstate it;
  one decided, and the other declined to veto.
- **Fulltext.** The arXiv corpus is the only one with fulltext PDFs on disk
  (`~/.config/raven/librarian/documents_arxiv_fulltext`, noted by Juha 2026-08-31). Everything here
  embeds `title + abstract`, which is what the importer does. Whether clustering on fulltext-derived
  embeddings changes any of this is untested and is a separate question from the one asked here — but
  arXiv AI is now the corpus that could answer it, since it is the only one holding both.
- **Clust-Splitter itself.** Finding 5 tests the *model* via k-means, not the solver. Wrapping it stays
  a separate job (brief 13).
- **Whether the cached `float16` costs anything in the importer itself.** It cost a reversed ordering
  *here* before the upcast, and the importer clusters straight off those same arrays. Whether HDBSCAN's
  own fit is sensitive to it was not tested — sklearn may upcast internally — but it is cheap to check
  and worth checking before the rework, since the answer would apply to the shipped pipeline rather
  than only to this apparatus.

## The 2D map: how much of the clustering it keeps (2026-11-11)

**Question:** with the clusters found in the embedding space (agglomerative), does the importer's map keep them
together? In the Visualizer, one such cluster was spread over the whole map. `map_layout.py` scores a layout by
neighbour agreement: for each clustered record, the share of its 10 nearest neighbours on the map in its own cluster.

AOKK's kept and held records after screening, 2,032 records in 74 agglomerative clusters with 77 outliers:

| layout | agreement |
|---|---|
| floor: random points | 0.041 |
| **the importer's map**: t-SNE fitted on a sample of high-D HDBSCAN seeds, the rest placed by `transform` | **0.313** |
| openTSNE fitted on every record (FFT), exaggeration 1 | 0.534 |
| the same, exaggeration 4 | 0.322 |
| openTSNE fitted on every record, **centered vectors**, exaggeration 1 | **0.582** |
| the same, exaggeration 4 | 0.329 |
| ceiling-ish: the same measure in the centered embedding space itself | 0.570 |

- **The sample is what loses the structure.** Fitting on every record nearly doubles the agreement, and on centered
  vectors, the space the clusters were found in, it reaches the embedding space's own figure. On this corpus the
  importer's seed pass found 22 clusters and 1,794 outliers, so the training sample was thin. A full fit took about
  10 s here with FFT gradients.
- **Exaggeration 4 is worse by this measure**, despite Böhm, Berens and Kobak (2022) placing it nearest UMAP: it pulls
  the map into one continuum, which on a corpus this crowded (one search on one topic) merges neighbouring clusters.
- **The importer's own settings (Gove et al. 2022: learning rate 10, 500 iterations, perplexity max(16, n/100)) do as
  well as openTSNE's defaults** when fitted on every record: 0.580 against 0.582, in half the time (4.9 s against
  9.8 s). The importer keeps them, and since 2026-11-11 fits on every record, centered.
- **Time for a full fit**, those settings, FFT gradients, 8 threads, on the hydrogen-production corpus's 1024-dimensional
  vectors (embedding time not included):

  | records | perplexity | time |
  |---|---|---|
  | 12,000 | 120 | 12 s |
  | 91,500 | 100 | 107 s |
  | 91,500 | 300 | 184 s |

  The Visualizer's GUI becomes unusable well before 100k points, so no sample path is kept for large datasets.
- Not yet tried: PaCMAP, which is a new dependency. The plots colour by cluster with 20 colours, so colours repeat
  across clusters; read the numbers, and the plots only for shape.

## Cluster purity: is there a natural line between tight and loose clusters? (2026-11-11)

**Question:** can the importer tell a loose agglomerative cluster from a tight one, and show the loose ones as
outliers? `cluster_purity.py` clusters each corpus as the importer does and measures each cluster's purity: the
share of each member's `k` nearest neighbours in the centered space that are members too, `k` being the cluster's
size minus one, capped at 10. A random group of the same size would score about `k / N`, well under 0.01 here.

| corpus | records | clusters | purity, 10 / 50 / 90 % |
|---|---|---|---|
| AOKK, all records | 5,007 | 83 | 0.14 / 0.27 / 0.66 |
| AOKK, kept and held after screening | 2,032 | 74 | 0.20 / 0.35 / 0.70 |
| ECCOMAS 2024 | 2,519 | 84 | 0.24 / 0.47 / 0.73 |
| hydrogen production | 4,794 | 79 | 0.26 / 0.52 / 0.79 |
| hydrogen cars | 3,750 | 64 | 0.24 / 0.51 / 0.82 |
| AI papers | 947 | 59 | 0.28 / 0.45 / 0.75 |
| arXiv test | 686 | 38 | 0.30 / 0.49 / 0.78 |
| AOKK, Springer export | 999 | 51 | 0.20 / 0.45 / 0.70 |
| banichuk references | 531 | 28 | 0.38 / 0.74 / 0.97 |
| health education | 117 | 0 | (every record an outlier) |

- **No corpus shows a gap.** Purities spread broadly in each, with no separate tight and loose groups, so there is
  no threshold to derive; any fixed one would be a preference.
- **The level is a property of the corpus.** A search on one topic (AOKK) gives soft clusters throughout, and
  a broad reference list (banichuk) tight ones. The AOKK cluster that prompted this, five records spread over the
  map in three blobs, sits at its corpus's median: typical, not an exception. Purity measures how crowded the
  corpus is as much as how good a cluster is, which makes the median a usable dataset-level signal.
- **The fixed cut breaks small corpora.** At 100 clusters with a minimum of 5, a corpus of a few hundred records
  is cut into fragments under the minimum: health education (117) had no cluster at all, biology (165) 4 with 142
  outliers, geography (128) 2 with 113.

## Where to cut the tree: clusters worth reading (2026-12-03)

**Question:** is there a cut that leaves the most clusters worth reading, and could the importer choose it? Worth
reading follows the maintainer's manual recipe for the AOKK study: purity at least 0.5 and at least 20 records, which
on the kept-and-held set gave 11 clusters holding 598 of 1,177 records at the shipped cut of 100. `cut_sweep.py`
cuts each corpus's tree at every multiple of 5 up to a third of its size (at most 400), and counts those clusters
under three size rules, made to agree at 20 records on that set: a fixed 20, a share of the corpus (1.7%), and
0.58 × √N. Both of the script's checks passed on every corpus: the tree cuts exactly as the importer clusters
(ARI 1.0000), and the purity equals the importer's. Tables: `cut_sweep_<corpus>.tsv`.

| corpus | records | most clusters worth reading: fixed / share / sqrt (at cut) |
|---|---|---|
| AOKK v3, kept and held | 1,177 | 11 / 11 / 11 (100), on a plateau of 9–11 from 40 to 140 |
| AOKK v3, kept | 682 | 7 (45) / 8 (65) / 7 (45), a plateau of 6–8 from 15 to 140 |
| AOKK, all kept and held | 2,032 | 16 (140) / 13 (120) / 14 (225) |
| arXiv AI | 1,274 | 16 / 16 / 16 (70–80), falling after |
| ECCOMAS 2024 | 2,519 | 32 (125) / 19 (55) / 26 (115) |
| hydrogen production | 11,974 | 87 (395) / 16 (195) / 48 (325), still rising under fixed and sqrt at the last cut |
| biology education | 163 | 2 (5) / 9 (40) / 5 (45) |
| geography education | 133 | 3 (5) / 6 (35) / 5 (30) |

- **For the AOKK article, the shipped cut stands.** On the kept-and-held set the count of clusters worth reading
  peaks at the cut of 100, and nearby cuts give nearly the same, so the choice is not fragile.
- **The records those clusters hold is no objective**: on every corpus it is largest at the coarsest cut, five
  clusters each holding a large share of the corpus and pure for that reason. Only the count has an interior peak.
- **The count has a peak on the medium corpora, under every rule, and none on the largest.** On hydrogen it keeps
  rising to the last cut under the fixed and square-root rules; only the share rule flattens, at about 14. So an
  autoselector cannot maximize the count alone: a large corpus also needs a bound, such as how many clusters a reader
  can take in, or a floor on coverage. That is a design decision, not a number to fit here.
- **A fixed size threshold does not carry across corpus sizes.** On the two small corpora it leaves one to three
  clusters at most; the share and square-root rules leave four to nine. The square-root rule falls between the other
  two on every corpus, which makes it the candidate, unverified against a reader's judgement.

## Scripts

| script | what it answers |
|---|---|
| `clusterlab.py` | shared loading, normalization, centering, PCA and the scoring metrics. Not a script |
| `sweep.py` | which HDBSCAN hyperparameters give what, in a chosen space. `--center`, `--pca N`, `--metric` |
| `cluster_purity.py` | how tight the importer's agglomerative clusters are: purity per cluster across corpora, with a histogram per corpus |
| `cut_sweep.py` | where to cut the agglomerative tree: per cut, how many clusters clear a purity and a size threshold, under three size rules; checks the tree and the purity against the importer's first |
| `map_layout.py` | how much of a dataset's high-D clustering a 2D layout keeps: neighbour agreement for the importer's map and for openTSNE variants, against a random floor and the embedding space itself, with a plot of each |
| `show_clusters.py` | one configuration's clusters with their titles, nearest-the-centre first, for judging coherence. `--algorithm agglomerative` fits the recommended method; `--llm-keywords` labels each cluster with the LLM (see below); `--assign-outliers` tests brief item 3 |
| `compare_methods.py` | HDBSCAN vs k-means vs agglomerative vs the shipped 2D labelling, on one yardstick. **Unmatched — read with `matched_control.py`, not alone** |
| `matched_control.py` | the negative control: the same comparison at matched coverage and matched cluster count, against a random floor. This is the one that settled finding 5 |
| `outlier_anatomy.py` | whether the unplaced records are apart from every cluster or merely between two, and whether a small cluster is a topic or a residue. Finding 9 and finding 10 |
| `keyword_count_probe.py` | how many keywords the model gives when asked for N, and whether what it adds last is real. `--counts twelve fifteen` compares any pair. Settled the extraction count |
| `canonicalize_and_remeasure.py` | how much of the high-IDF tail is spelling variants, by running the *shipped* canonicalization over keyword files already produced and re-measuring. Reuses `importer._parse_canonicalization_mapping`, so it measures what the importer does rather than a second implementation |
| `sample_size_probe.py` | whether describing a large cluster by 60 of its entries, as the importer does, loses anything 200 would find. Saves every turn whole, traces included |
| `cohesion_rules.py` | which small-cluster rule to ship: the cohesion floor with a size threshold, on every cluster, or against the corpus background |
| `small_corpora.py` | how the tree's cut levels compare with a human grouping at both of its levels, and with the shipped 2D labels it was made from. Reads a Visualizer cluster export (matched by title) or a citation table (matched by surname and year) |
| `judge_singletons.py` | of the keywords occurring in exactly one cluster, how many are real topics. Also holds `unify_case`, the deterministic case-folding that belongs in the importer's canonicalization as a pre-step. The weakest instrument here — one model grading another's output — but it caught the malformed reply without being told it existed |

## Data

The two AOKK title dumps are **gitignored on purpose** — they list records from a corpus that lives
under `00_stuff/`, which is gitignored research data rather than repo content, and this repository is
public. The arXiv dumps are committed, those titles being public on arxiv.org already. Everything else
here is aggregate numbers. Regenerate the missing two with the commands under "Reproducing".

| file | what it holds |
|---|---|
| `sweep_cosine_full.tsv` | the full HDBSCAN grid in raw 1024-D (AOKK) |
| `sweep_centered.tsv` | the same grid on centered vectors |
| `sweep_pca{10,20,50,100}.tsv` | the same grid in PCA subspaces |
| `sweep_hydrogen.tsv` | `eom` against `leaf` at 21378 records, where `eom` collapses to two clusters |
| `method_comparison.tsv` | the unmatched cross-method table |
| `clusters_raw_eom_5_1.txt` | AOKK, 37 clusters with titles, raw space. **Local, not committed** |
| `clusters_centered_eom_5_1.txt` | AOKK, 78 clusters with titles, centered space. **Local, not committed** |
| `arxiv_hdbscan_centered_leaf.txt` | arXiv AI, HDBSCAN: 40 clusters, 40% coverage, gap +0.007 |
| `arxiv_agglomerative_centered_k100.txt` | arXiv AI, agglomerative cut at 100 then filtered: 61 clusters, **90% coverage**, gap −0.067 |

### Keywords, because 500 titles is not a thing anyone reads

`--llm-keywords` labels each cluster with six keywords from the local model, and that is what makes the
comparison actually reviewable — a wall of titles is evidence nobody gets through, so the judgement it
was collected for never happens (Juha, 2026-08-31).

It reuses the Visualizer's own `config.clusters_llm_keyword_extraction_prompt` and the same one-shot
`agent.turn` call the importer's `clusters_keyword_method = "llm"` mode makes, deliberately rather than
asking the question a better way: the point is to read what the app would show. Every member of a cluster
goes into the prompt, not the handful of titles printed under it — keywords describing eight of 52 papers
would describe the sample. Requires an LLM backend; `--backend-url` points it elsewhere.

**And the keywords answer the coherence question quantitatively, which the titles could not.** The test
Juha set is whether the clusters are *different enough from each other that having them as separate
clusters makes sense* — if every cluster came back saying "LLMs", the clustering would be nonsense.
Measured over the 61 agglomerative clusters of the arXiv AI corpus:

| | |
|---|---|
| distinct keywords | **292** of 355 slots |
| pairwise Jaccard over keyword sets | mean 0.033, **median 0.000** |
| cluster pairs sharing **no** keyword | **1223 of 1830 (67%)** |
| pairs sharing more than half their keywords | **0** |
| most repeated keyword | `large language models`, 34 times; the next is 5 |

So one term is near-ubiquitous, as it must be in a corpus about language models, and **almost nothing
else repeats at all**. The median pair of clusters has no keyword in common even counting that term.

The inference is stronger than it looks, because **the model labels each cluster in isolation** and is
never asked to tell them apart: it has no way to make them distinct and no incentive to. Independent
descriptions coming out this separate is evidence about the inputs rather than about the labeller. Note
what it does *not* establish — that each cluster is about one thing, which is still a reader's call, and
what the title samples under each keyword line are for.

**Run against HDBSCAN's clustering of the same corpus, the measure does not overturn the choice, and the
way it declines to is the whole argument in miniature:**

| | clusters | coverage | Jaccard mean | pairs sharing no keyword | pairs sharing >half |
|---|---|---|---|---|---|
| agglomerative, cut at 100 | 61 | **90%** | 0.033 | 67% | 0 |
| HDBSCAN, `leaf` | 40 | 40% | **0.022** | **78%** | 0 |

HDBSCAN's clusters are *marginally* more distinct — and should be, since it labels only the dense
two-fifths of the corpus and leaves the hard points out, which is the same thing that flattered it on
every quality metric in finding 5. Buying that margin costs half the corpus its place on the map. Both
are comfortably distinct in absolute terms: neither has a single pair of clusters sharing half its
keywords, and in both the median pair shares none.

**The last two files are the pair to read against each other**, and they are the reason the algorithm
choice is being left to a reader. They are the two ends of finding 8's trade — HDBSCAN answering for 40% of the
corpus with a (barely) positive gap, agglomerative answering for 90% of it with a negative one — and the
metric prefers the first while the second is plainly the better map: 61 balanced clusters (median 12,
max 52) on LLM alignment surveys, diffusion models, chain-of-thought, RLHF, jailbreaking, RL for
reasoning, and the AI-limits critique literature, each recognisably one topic.

That is worth stating as a limit on everything above: **the gap penalises coverage structurally**, so it
ranks a cautious labelling over a useful one, and at 90% coverage it stops tracking what a reader means
by a good map. It was the right instrument for the question this investigation opened with — *is 2D
clustering worse than high-D clustering, all else equal* — and it is the wrong one for choosing an
operating point.

## Reproducing

The scripts read the importer's own embedding caches, so nothing is re-embedded and every configuration
sees byte-identical input. Corpora used (all gitignored local research data):

```bash
V=00_stuff/rawdata/AOKK/multisource/tekoalyagentti_tutkimus_deduped_embeddings_cache.npz
D=00_stuff/datasets/AOKK/multisource.pickle

python investigations/highdim-clustering/sweep.py --vectors $V
python investigations/highdim-clustering/matched_control.py --vectors $V --dataset $D
python investigations/highdim-clustering/show_clusters.py --vectors $V --dataset $D --center
```

**Two datasets were imported on 2026-09-01 so that their embedding caches had matching titles**, and
both are on disk rather than needing to be made again: `00_stuff/datasets/banichuk.pickle` (531 — that
corpus had never been imported as a Visualizer dataset, despite brief 11 naming it the evaluation
instrument for the map) and `00_stuff/datasets/eccomas2024.pickle` (2519, replacing a 2518-record one
built on the other machine from a differently-named file). Both match their caches exactly. For hydrogen
use `00_stuff/datasets/savedrecs1-3.pickle`, which aligns with the concatenated `savedrecs`,
`savedrecs-2` and `savedrecs-3` caches at 11973 records — no import needed, and the 1–5 set has no
matching dataset.

The other corpora are `00_stuff/rawdata/banichuk_references_embeddings_cache.npz`,
`00_stuff/rawdata/ai_papers_202510_embeddings_cache.npz`, the hydrogen set, whose five per-file caches
under `00_stuff/rawdata/100000_most_relevant_refs_of_hydrogen_productionzip/` concatenate to 21378
records, and ECCOMAS 2024 under `00_stuff/datasets/ECCOMAS2024/`.

**ECCOMAS had no cache and had to be imported to get one**, which is worth knowing before repeating it:
`raven-importer` writes the embedding cache beside its input `.bib` as a side effect, and also produces
the shipped-2D labelling that finding 1 needs, so one run yields both. That import is also what exposed
the dehyphenation crash fixed in `1d43323f` — the corpus could not be imported at all until then, which
is the sense in which adding a fifth corpus paid for itself twice.
