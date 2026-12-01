# Brief 13 (draft): corpus scopes and the unified document DB

**Status: rough draft, 2026-08-03.** Not a design. This exists to give the material a home with a number on
it, so that the design session has somewhere to start and the decisions already made do not have to be
re-derived. The design itself is expected to come back from a claude.ai session as a filled-in version of
this brief.

**Status, 2026-09-30:** unscheduled, but needed this year (maintainer). **Scope it before starting**: this
is the kind of item that expands to fill whatever schedule it is given, so the design session should fix
what v1 is and what waits (maintainer's worry, 2026-09-30).

**Status, 2026-10-19:** may slip into 2027, which is accepted (maintainer). The per-document pass, the
corpus filter and the MCP client come first; `briefs/roadmap.md` has the order.

**Status, 2026-10-01 — a drydock build** (maintainer). It replaces the data model wholesale, so it is
expected to take several weeks during which Raven is not in an operable state. **A release is cut just
before it starts**, containing whatever is done at that moment. **The multimodal embedder goes in during
it** (the Nomic migration, v1.5 per brief 11 item 1), which unlocks storing image documents in the DB and
clustering images in the Visualizer; the unified DB itself unlocks the Librarian↔Visualizer integration.
Whether it comes before or after the lab installation (`briefs/design/lab-assistant-hci-sketch.md`) is open.

**It precedes
`visualizer-keyword-pools-brief.md`'s corpus-level display** (2026-09-10): §2 keeps the corpus frequency
stats that window reads.

**Priority raised 2026-08-07 (Juha): "the symlink dance is becoming unbearable."** Switching corpora means
repointing `documents` and `rag_index` by hand, and the retrieval work has been doing it several times a day
across five collections. Brief 12 then added a third directory to the dance (`document_sidecars`), and every
new capability that is per-corpus adds a fourth. So the cost of not having scopes now grows with the feature
set rather than staying flat, which is what moved this up the queue.

Three things now wait on it explicitly, and each is queued rather than designed around:

- **Cross-corpus sidecar GC** (brief 12). Content-addressed derived text would dedup across corpora, but
  then "is this file orphaned?" is a union query over every index that exists. A scope-aware index supplies
  that answer instead of reconstructing it.
- **Retiring the automatic search.** Once a scope publishes a topic TOC to the model, the model can decide
  for itself when to search, and the plan is to remove the automatic search (§4a). Until then it cannot: a
  model cannot sensibly decide to search a corpus it knows nothing about. A middle setting for the
  Documents toggle ("autosearch off, tools still on") is at most a transition step, if §4a's measurement
  asks for one.
- **Large-corpus retrieval.** Adaptive `k` was measured to pay below ~1.3k documents and to be dead at
  ~12k, where a broad question's relevant set outruns any conversational `k`. The answer there is stratified
  sampling, which needs the clustering this brief covers.

**And one motivating use of the generalization to other inputs**, not waiting on it but wanting it (Juha,
2026-09-30): **Raven's own TODO lists as a Visualizer dataset.** The backlog has outgrown reading — several
hundred items across `TODO.md`, `TODO_DEFERRED.md` and the briefs — and seeing its clusters would help
prioritize. Probably best built once the unified DB takes inputs other than BibTeX, rather than as a
one-off converter. Until then a hierarchical list stands in for it, `briefs/done/roadmap-overview-2026-10.md`
(queued in `briefs/done/yrityspaiva/README.md`).

**Provenance markers** are carried over from the 2026-08-01 design session and are load-bearing — the point
of this document is that a later reader can tell what is settled from what is merely proposed:

- **[D]** — decided.
- **[N]** — from Juha's notes, carried as-is.
- **[P]** — Claude's proposal, **not agreed**. Argue with these before building on them.
- **[X]** — proposed and **retracted**, kept with the reason so it is not re-proposed.

**Timing.** 04, 05, 06 and 09 to implement, then v0.2.8, then demo polish through Researchers' Night
(25 September 2026). The design session lands after that unless something slips forward.

**What this gates.** [D] Scopes and the unified DB are the prerequisite for the corpus TOC (§4 below) and for
most of what the corpus-interrogation sketch wants. Brief 12 (derived artifact store) deliberately does *not*
depend on this and can be built in parallel — it says so itself, and confines itself to keying, storage,
regeneration and GC.

---

## 1. What a scope is

What scopes are for, from `TODO.md`'s original item (moved here 2026-09-30): keeping one context's documents
out of another's — work and hobby corpora, say — where today a demo means switching the documents directory
by hand; and long-term memory needs the same separation.

- **[D] Scopes want to be tags, not directories.** Agreed 2026-08-01, from the same pet peeve as photo and
  music collections: there are multiple valid categorizations, a directory tree can represent only one, and
  multi-category membership otherwise needs symlinks. Directory-drop stays the low-friction **constructor** —
  a folder generates a tag, nested folders generate nested tags — but the tag is the thing. Saved Visualizer
  selections live in the same namespace as peers rather than in a separate concept.
  - Supersedes the tentative "scope key = the dataset's file path", which assumed a Visualizer dataset is one
    monolithic `.bib`.
  - **A hand-marked in/out on a record is a tag in this sense** (2026-10-23): a reviewer excluding a record
    from a cluster, or keeping one the importer marked as a weak fit, persisted with the dataset. Wanted by
    the maintainer for eyeballing a dataset in the Visualizer; the GUI half and the weak-fit flag that
    drives it are in `TODO_DEFERRED.md`, *Visualizer: quality flags*. Persisting it waits on the dataset
    format leaving `.pickle` (`TODO.md`, *Data file format*), since a mark kept in a pickle is lost with
    the dataset at a Python upgrade.
  - **A review's own grouping is a tag tree in this sense** (2026-10-23). The groupings published in the
    biology and geography teacher-education papers were the clusterer's output, checked and edited by
    hand, in two levels: theme, then named items within it. Theme/item is parent/child tag. Four things
    follow, all wanted by the maintainer:
    - **Shown over the map**, in colour, with every record staying where the embedding puts it. A record
      the reviewer files under a theme whose region it is not in is visible as such. This is also the
      better yardstick for comparing a clustering with a human grouping, region by region rather than one
      agreement score.
    - **Exported as plain text**, theme, item, then the records, in the shape of the hand-made
      `geography_clusters.txt` that a review currently assembles by hand.
    - **Exported as the paper's table**: theme, items with counts, citations, as both papers printed it.
    - And **importable**, so that an existing grouping can be brought in as tags.
- **[P] Hierarchical scopes: the fit belongs to the scope you opened; children are a filter or a highlight
  over it, never their own fit.** Open `arxiv_ai` and `2026_07_new_studies` is a colour on the parent map.
  Fit two scopes independently and you need Procrustes to compare them — a problem you can decline to create.
  "View together" is union, "what's new since June" is difference, and neither needs a new fit.
  - **Consequence: Procrustes gets less urgent.** Still wanted for deliberate refit-and-realign, but no longer
    load-bearing for the add-new-papers workflow that motivated it (brief 11 item 4).

### The attachment scope: membership computed, not configured

Worked out 2026-08-05, from the other end — asking how the AI could search a chat's own attachments the way a
human hits Ctrl+F in a long document. It lands here rather than beside here, because what it needs is an
ordinary scope whose membership happens to be *computed*, and that is a shape this machinery should have
anyway (a saved Visualizer selection is the same idea with a different generator).

- **[N] Content-addressing removes the hard question before it is asked.** A sidecar filename is a content
  hash, so it already *is* a stable document ID. Index each attachment **once, globally**. There is then no
  per-chat index, and "what even is a chat in a multiverse" — the question that makes this look intractable —
  never arises at index time.
- **[P] "This chat's attachments" is a query-time filter, not an index.** It is the set of sidecar filenames
  reachable from HEAD: exactly `chattree.linearize_up(HEAD)` walked for `text_file` parts, which is the walk
  `llmclient.count_branch_tokens` already does and the mark phase `textfilestore.sidecar_refs_in_payload`
  already implements (union it with `imagestore`'s, as the datastore's `sidecar_extractor` does).
  - Branch-correct by construction: an attachment on a sibling branch is simply not in the reachable set.
  - Nothing to reindex on branch, reroll, or delete.
  - One page fetched twice on two branches is *one* index entry, because the hashes match.
- **[D] The retriever already supports it.** `hybridir.HybridIR.query` takes
  `include_documents: Optional[List[str]]` — "search only in the specified documents". Verified 2026-08-05.
  It was put there in 2025 against exactly this class of need, and searching across a Visualizer *selection*
  once the unified DB lands is the same mechanism with a different filter set. So this costs a filter
  computation, not a retriever change.
- **[D] This and the offset-reader are a pair, not alternatives.** They do different jobs, in the order a
  person does them: search locates a match and reports where in the document it sits, and the reader then
  fetches the surrounding span — the same gesture as clicking a search result and reading around it. That is
  already the contract between `search_documents` and `fetch_document`, whose docstring states it outright,
  so applying it to attachments adds no new concept.
  - **Consequence, and it is the strongest argument for one `read_document` rather than two tools:** once
    attachments are a searchable scope, an attachment and a knowledge-base document are the *same kind of
    thing* at query time. Two tool pairs would then be two spellings of one operation, differing only in
    which handle they accept.
  - The reader half is scoped in `TODO_DEFERRED.md`, "Let the model read part of an attachment, and search a
    chat's attachments".
- **Open:** whether an attachment scope is *visible* as a scope in the UI or only reachable by the AI; and
  whether indexing every attachment globally wants a retention policy, since the index then outlives the
  chats whose attachments produced it.

### The Visualizer's search, for Librarian too

Added 2026-12-01, at the maintainer's request: **Librarian will want the Visualizer's search tools once the
databases are one.** As built that day, in `raven.visualizer.search`:

- **Fielded terms, all of which must match:** `@` or `author:`, `^` or `title:`, `abstract:`, `#` or `cluster:`, `~`
  or `year:`, and plain terms over the title, the abstract and the authors. So `#1 ~2023 @smith hydrogen`.
- **Phrases in quotes, groups in parentheses** (`^(Fe Mo Cu)`), and author groups that match one person, with
  initials matched from the first and, in quotes, exactly (`@"Y. Wang"`): the way to find one person's papers.
- **Author identity across records** (`raven.visualizer.authors`): full given names, with initials resolved where
  only one full name fits them.

What Librarian would do with it, the details to be thought out later: the model names a set of records itself, in
the course of a conversation (the maintainer's example: "Please recommend papers on topic X" … "Who's the most
prolific author on that topic? Could you show me their papers?"); and it can name one ("cluster 7's papers since 2020 by
this group") and to search within it, which is the `include_documents` filter above with a query language in front
of it; and let the person scope a chat to such a set. Which suggests where the code goes at unification, not yet decided: out of
`raven.visualizer` into a layer both apps import, with the Visualizer's GUI-side parts (the highlight patterns for
its views) staying behind.

## 2. When to cluster, and what a map is

**[N] Visualizer: a dataset is a document scope, or several.** Clustering is expensive, so the question is
when it runs. Everything in this section is [P] and wants arguing with.

- **[P] Stratify by invalidation domain.** *Tier 0*, per-document: extraction, embedding, per-document NLP,
  per-document summary — shared across scopes, so a delete costs nothing and an add costs one unit. *Tier 1*,
  per-scope and global: the dimension-reduction fit, the HDBSCAN fit, cluster labels, corpus frequency stats.
  - Brief 12's derived-artifact store *is* the tier-0 cache. That is why the two briefs meet.
  - **The corpus frequency stats have a reader waiting**: `visualizer-keyword-pools-brief.md` wants a
    window showing what a dataset is about, and leaves open whether it shows the low-IDF terms, the raw
    frequency head, or both — *"a judgement that wants a GUI in front of it rather than a table in a
    brief"*. That is the same data this tier stores, so keeping it is what makes the window cheap. Linked
    2026-09-10, the two halves having been written independently and neither mentioning the other.
    - **Which orders the two: this brief first** (Juha, 2026-09-10, on seeing them linked), it being the
      foundation the window reads from.
- **[P] The map is a materialized view with an as-of time, not a build target.** Procrustes exists because
  spatial memory is worth protecting, and a map that silently refits destroys exactly what Procrustes was
  added to preserve. So show staleness rather than fixing it: *"map built 3 days ago; 47 placed since, 2
  removed"*.
- **[P] Three visible per-document states**: **fitted**, **placed** (arrived later, projected through the
  existing fit), **pending**. Placement is out-of-sample `transform` plus cosine-to-medoid — which is brief 11
  item 3, already planned, doing double duty.
- **[P] Refit trigger: mean cosine-to-nearest-medoid over the placed points.** The same number as the planned
  novelty detection, aggregated. Crossing the threshold starts a background refit, Procrustes-aligns it, and
  *offers* the swap. Never swap without consent.
- **[P] One rule applied twice**: auto-build when there is nothing to lose (cold start — also the case the
  time-to-competence metric cares about), place when there is something to lose, refit on request or on
  measured drift.
- **[P] Label clusters from the medoid-nearest-k documents, not from all members.** Stabilises tier-1 labels
  under membership churn that does not move the medoid. Costs some accuracy; worth testing.
- **[P] A scope needs a readiness ladder, not an `is_indexing` boolean**: embedded → a map is possible; NLP
  done → labels are possible; summaries done → interrogation is possible.

### Clustering implementation, if it becomes the bottleneck

- **[N] GPU-accelerated clusterers?**
  - **[P] Do PCA preprocessing first** — brief 11 item 2, free, and 768→50 before UMAP is a large enough
    constant factor that the CPU path may stop being the bottleneck. Measure after that, not before.
  - **[P] cuML** has GPU HDBSCAN and UMAP, sklearn-compatible, with UMAP the bigger win — but it drags in
    RAPIDS, is CUDA-version-pinned, and collides with the "easy install with a chosen CUDA version" deferred
    item. Take the dependency only if measurement demands it.
- **[X] ~~Test UTU's Clust-Splitter.~~ Measured 2026-09-01 without wrapping it, and the answer is no —
  not for clustering quality.** The question this item existed to settle was whether MSSC loses to
  density- and linkage-based methods because the *objective* is wrong for literature embeddings, or
  because Lloyd's algorithm finds bad optima of a fine objective. Those predict the same table, so
  k-means's poor showing could not distinguish them.

  **Ward linkage settles it, and costs ten minutes rather than an f2py wrap of 8975 lines of Fortran.**
  Ward minimizes within-cluster sum of squares agglomeratively — the same objective Clust-Splitter
  solves, reached by a better search than Lloyd's. Scored on the matched control of
  `investigations/highdim-clustering/`:

  | | arXiv | AOKK |
  |---|---|---|
  | average-linkage (the method chosen) | **+0.067** | **+0.089** |
  | Ward — MSSC objective, greedy search | +0.048 | +0.049 |
  | k-means — MSSC objective, Lloyd's | +0.019 | +0.042 |

  So **part of k-means's weakness really was the solver** — Ward beats it, by 2.5× on arXiv, which is
  the point that was in Clust-Splitter's favour and it is real. But **the objective still loses when
  solved better**: Ward lands between k-means and average-linkage on both corpora. Overtaking
  average-linkage would need another 40–80% over Ward on an objective Ward already optimizes
  competently, which is a great deal to ask of a solver.

  *Two caveats, so nobody re-opens this on a technicality: sklearn's Ward requires euclidean, so it is
  not a cosine-MSSC — on unit vectors the two are closely related (`‖a−b‖² = 2−2cos`) but not identical
  — and Ward is greedy, so it is a lower bound on what a real MSSC solver reaches. Neither gap looks
  like 40–80%.*

  **What stays open is the other reason to want it**, and it is not about cluster quality: MSSC yields
  *optimized* centroids, so placing a new document on an existing map is an exact `argmin` over k.
  Agglomerative gives centroids computed after the fact, which were never optimized for that. If the
  incremental-map work (brief 11 item 4, Procrustes) needs exact placement and post-hoc centroids prove
  inadequate, revisit **on that ground**. The `subgrad_help_b` bug report to the authors stands
  regardless.

- **[N] ~~Test UTU's Clust-Splitter.~~** *Original note, kept for the references and the March 2026
  context.* Turku group (Lampainen, Karmitsa, Joki,
  Mäkelä), MSSC via LMBM, 8975 lines of Fortran, incremental in k. Conclusion then: **f2py-wrap it as-is
  first** to test fit before considering a PyTorch port — the objective/subgradient is O(n·k·d) and dominates
  roughly 1000:1, but internal callbacks make that layer awkward to reach through f2py. A suspected bug at
  `subgrad_help_b` line 1308 (`a(j,i)` for the value, `b(j,i)` for the gradient) is still to be raised with
  the authors.
  - **[D] References**, supplied 2026-08-05 — until then this note carried authors and method from a March
    2026 conversation with no way to reach the source, which blocked both the f2py-wrap test and the
    `subgrad_help_b` bug report:
    - Code: [github.com/jmlamp/Clust-Splitter](https://github.com/jmlamp/Clust-Splitter)
    - Paper: [arXiv:2505.04389](https://arxiv.org/abs/2505.04389)
  - **[P] Its incrementality is in k, not in data** — easy to conflate under a "when to cluster" heading.
  - **[P] But centroid-based fits the placed/fitted model better than density-based.** MSSC gives real
    centers, so placing a new point is an exact `argmin` over k rather than `approximate_predict`, and brief
    11 item 3 is already retrofitting a centroid model onto HDBSCAN output. Against: HDBSCAN's variable
    density and its *noise* concept model something real — literature embeddings are not spherical, and
    forcing every document into a cluster is a lie you then have to look at on the map. Plus MSSC needs k.
  - **[P] Brief 11 item 5 (added 2026-08-05) adds a practical argument to that modelling one.** The
    authoritative clustering should move into the high-dimensional space, where HDBSCAN's memory is what
    forces the current 10k sample — so an algorithm that fits the whole corpus in that space wins something
    the present 2D arrangement never made visible. Keep the two choices separate: *which space* is brief
    11's, *which algorithm* is this one. The first changes the constraints on the second.

## 3. What a document is — settled enough to stop re-litigating

- **[D] "A document is a file" stands.** Clean and simple in a way the alternatives are not.
- **[X] ~~Ingest `.bib` as a container: N documents at `foo.bib#entry-key`, with locators into the original
  file.~~** Retracted 2026-08-01 (Juha's objection, accepted):
  - The DB indexes **chunks** and the RAG tool surface handles **documents**; containers make it three levels.
  - Record-boundary documents sharing one file need offsets and lengths — a **new mechanism**.
  - The user *will* insert an entry in the middle.
  - The only win was removing a CLI step, which does not pay for the above.
- **[D] `raven-burstbib` was only ever an import tool**, and a monolithic `.bib` is more common than
  single-entry files. If the items are already loaded, export from *that*, not from the tool.
- **[D] Fix the burst-step friction without the container mechanism**: burst on ingest into a **visible**
  sibling directory (`foo.bib.d/`), original untouched, shown in the UI, one-click undo. Addresses the "too
  much magic" objection at a fraction of the machinery, and keeps a document a file.
- **[D] Updating a `.bib` must regenerate `.bib.d/` selectively.** Hash each record's normalized text at burst
  time, rewrite only what changed. This hashing is **internal to the burst step** and never leaks downstream,
  which is what keeps it compatible with having retracted the container idea.
  - **Not rewriting unchanged files is load-bearing, not an optimization.** If the burst touches every file,
    mtimes bump and the entire downstream per-file cache invalidates — the hash comparison would have been
    built and then thrown away one layer down.
  - **Deleted records leave orphans in `.bib.d/`**, with the same recover-or-delete affordances the sidecar
    orphan problem needs. Another argument for brief 12's unification.
- **[D] `.bib.d/` files are named by BibTeX slug, not by hash.** Slugs are unique within a `.bib`, so
  per-directory uniqueness holds, and a slug is legible in a file manager. Needs light filename sanitization.
- **[X] ~~Content-hash *document IDs*.~~** Withdrawn 2026-08-01 after being weakened twice. The reorg case is
  fair (the same reorganization invalidates an rsync backup), and **dedup across scopes is solved by tags,
  not by hashing** — one file with three tags is one document with one embedding. Content hashing survives as
  a *dedup check*; it is the **identity scheme** that died.
- **[X] ~~Do the ID scheme inside the Nomic window because it is the cheapest moment.~~** Retracted: one 12k
  pile plus a couple of small ones is hours, not weeks, and the cost is the same whenever it happens.

## 4. Corpus TOC for the model — blocked on the above

- **[P] Use cluster keywords as the scope description.** The Visualizer already computes them per scope, so
  the TOC is derived rather than hand-written and stays fresh at the same cadence as the map — the drift
  metric governs both. Scope names alone are much weaker: they say a topic exists but nothing about extent or
  granularity, which is most of what the model needs in order to decide whether looking is worth a turn.
- **[P] Size split**: names plus document counts always (~10 tokens each, and the counts do real work — "3
  docs" and "12,431 docs" warrant different behaviour), with cluster-level detail behind a `describe_scope`
  tool. Makes hierarchical scopes fall out: top-level names always, expand on demand.
- **[P] Placement**: system prompt, stable across a session, cached once. The opposite of the tool-loadout
  churn problem that motivated the tool-budget fix.
- **[P] Wording trap**: a TOC invites reasoning about absence ("no scope about X, therefore nothing about X"),
  but a paper about X may sit inside `hydrogen_papers` without being prominent enough to surface as a cluster
  label. Frame it as **what is prominent, not what is present** — one sentence, cheap now, expensive later as
  a confabulated "we have nothing on that".
- **[P] Autodetect the retrieval mode from the scores, with an optional model-set hint.** The score
  distribution tells you about the corpus; the utterance tells you about the task. "What do these papers say
  about X" and "find me the paper about X" can produce near-identical distributions and want different k, and
  autodetect cannot see that difference because it is not in the data. Hint optional and usually absent, not a
  required parameter the model reasons about on every call.
- **[N] The TOC is the Visualizer link, once the DBs are unified** (Juha, 2026-09-29, on the first bullet
  above: "perfect after we unify the DBs"). So the cluster-keyword TOC is the agreed direction, gated on
  unification rather than a proposal still to be argued.
- **[P] An interim TOC that needs neither unification nor an LLM** (raised 2026-10-05, with the
  model-written search query): document counts and file types, rebuilt at `commit` — the one moment the
  database is known to have changed — globally now and per scope once scopes exist. That much is cheap and
  says how much there is. **What the documents are about is not available this way**: distinctive terms by
  frequency analysis, spaCy or similar classical means come out poor, as the Visualizer's classical keyword
  mode shows (maintainer, 2026-10-07). Describing content is what the cluster-keyword TOC above is for, so
  the interim reports extent only, and is worth building only if extent alone measurably helps the model.

### 4a. With a TOC, the automatic search goes away

Worked out 2026-09-29, from the display side (Yrityspäivä sprint). This replaces the "autosearch off, tools
still on" middle setting as the plan, and leaves that setting as a possible transition step.

**[?] Reopened 2026-10-01** (maintainer): agent memory, wanted this autumn, is the same problem in another
suit. A user who expects a vaguely human-shaped entity expects memory recall to be automatic — what has been
discussed on the same topic before should come back without a nudge, and anthropomorphisms that hold up
well enough take load off the user's mental model. So automatic search has to be good enough, and the user
may want to see which memories were retrieved. If memory keeps an automatic search, the documents may too,
and retiring it is no longer settled.
- `briefs/librarian-extension/06_hindsight-standup-brief.md` §2 already plans memory as *two-track recall*,
  automatic and agentic, and its *Provenance storage* and *GUI inspection affordance* sections plan a record
  of what each turn's automatic search injected. That record may be what makes the automatic document search
  openable too, without storing its results as a call-and-result pair — a reader's inference, not yet
  checked against the rejected option below.

- **[N] Why the automatic search exists at all** (Juha): classical RAG searched automatically because models
  could not call tools. Raven searches automatically for a different reason — without it, the model does not
  know what the database covers, so it cannot decide to look. **Once the scope is published to the model,
  Qwen is likely smart enough to reach for the document tools when appropriate, and the automatic search
  can go.**
- **[N] The display argument, found the same day.** A `search_documents` *tool* result is stored, so the chat
  log can show it — and as of 2026-09-29 it shows each match under a handle that opens the document. The
  automatic search's results are injected for one turn and not stored, so none of them can be opened. With
  every search a tool call, every search result is openable.
- **[X] Storing the automatic search as a real call-and-result pair**, which would make its results openable
  without depending on the model to search. Rejected (Juha): at `k` = 50 the chunk is huge against a 128k
  window, and attention dilution; the per-turn inject was built to avoid exactly that.
- **[P] Step zero is a measurement**: with the TOC injected and the automatic search off, how often does the
  model search when the answer is in the documents, and how often when it is not? `raven.librarian.agent`
  and the `investigations/context-injects/` apparatus are the instruments. The answer decides whether the
  automatic search can be removed outright or wants the middle setting for a while.
- **[P] What else rests on the automatic search**, to revisit when it goes: the *Grounded* badge and
  speculation-off mode read its result (`generation_metadata["grounded"]`); `list_consulted_documents` and
  the consulted-documents inject exist to make up for its results not being stored; and one tool round per
  document question is added latency the automatic search does not have.

## 5. Test corpora

- **[N] The Friendship is Optimal add-on stories**, which ship as HTML. Genuinely useful beyond the joke: it
  is mode 2 in the corpus-interrogation sketch (a corpus the reader already knows), "which add-on is which" is
  a known-item retrieval task, and it is **out-of-domain in three ways the current eval set cannot test** —
  the stopword list is tuned for scientific text, `format_entry_for_keyword_extraction` assumes bibliographic
  fields, and the embedding model is trained on question-answer pairs rather than narrative prose. (The
  third reason was originally "the MiniLM reranker is MS MARCO-trained"; there is no reranker — it was
  measured and rejected on 2026-08-06, see `investigations/retrieval/REPORT.md` §2. The out-of-domain
  argument survives the substitution, and in fact this corpus already demonstrated it: on fiction,
  retrieval fails exactly when the query describes what the prose *dramatizes* rather than states.)
- The **axially-moving-materials bibliography** is the in-domain counterpart, and brief 11 records its
  measured shape and what kind of verdict it can give. Between them they cover in-domain and out-of-domain.

---

## Where the database lives

**[N] Once the databases are unified, the natural home for the DB lock is Raven-server** (Juha, 2026-09-28).
Every app would then reach the DB through the server, and several apps could use it at once without
clobbering it. Today `raven.common.datastorelock` is advisory between apps, and all it can do is make the
second one refuse to start.

**This is a plumbing change, not only a new home for a lock** (Juha's point). If only the server touches the
DB, `HybridIR` has to be reached through it, the way `MaybeRemoteService` reaches the ML models — a remote
path for the index where there is currently only the in-process one.

**The open question is server-optional mode.** The Visualizer runs without Raven-server by design, and
autostart (`briefs/server-autostart-brief.md`) is meant to make the server easy to have, not mandatory. How
an app in local mode shares the DB with a server-mode app, without breaking in whatever mix of the two a user
ends up running, needs designing rather than assuming. **Dropping server-optional mode is a valid answer**
(Juha, 2026-09-28), if autostart makes it obsolete — then there is only one way to reach the DB, and the
question goes away.

**The evidence keeps pointing at the server** (maintainer, 2026-10-01). Several independent pieces of design
now each want the DB behind Raven-server:
- the DB lock, so several apps can share it (above);
- offline processing at import, which needs something that outlives the apps (below);
- the web status panel for long jobs (`TODO_DEFERRED.md`, "Web status panel"), whose natural home is the
  server, since that is where the jobs would run — and the server already serves HTML to a browser: `GET /`
  renders its README as the index page;
- a launcher that starts Raven-server alone for background import processing
  (`briefs/design/install-and-first-run-sketch.md`).

**Its companion is offline processing at import** (maintainer, 2026-10-01): once the server owns the DB, it
can own the expensive per-document jobs that fill it, and no app has to stay open for them.
`briefs/design/offline-and-remote-processing-sketch.md` carries that, along with remote processing for the
public part of a corpus and a privacy tag on every record, which would live in this DB.

## What the design session has to settle

Collected so the session has an agenda rather than a pile:

1. **The tag data model.** Nesting, the directory-drop constructor, how a saved Visualizer selection becomes a
   tag, and what happens to a tag when its constructing directory changes.
2. **Which of §2's [P] items survive.** They form a coherent story — materialized view, three states, drift
   trigger, readiness ladder — but the story has not been argued against, and it is the expensive part to
   build.
3. **Where the scope↔document relation lives**, given that brief 12 owns derived artifacts and hybridir owns
   the index. Three stores currently believe different things about who is authoritative.
4. **Whether the TOC (§4) is one mechanism or two** — the always-on names-and-counts, and `describe_scope`.
   And, with it, **retiring the automatic search** (§4a): the measurement first, then what rests on it.
5. **Migration.** Existing hybridir datastores and existing Visualizer datasets both predate all of this.
6. **Whether the DB moves behind the server**, and what local mode does then. See *Where the database
   lives*.
7. **How big the build is, before it is scheduled** (maintainer, 2026-10-01). This is the drydock, 0.3.0,
   and by the maintainer's recollection at least L and fairly monolithic. If it sizes XL, stretch goals
   split off it.

## The release this lands in has a name waiting for it

**Antennae Galaxies**, reserved 2026-09-21. Two galaxies mid-collision, their contents flowing into one
another — for the release where Librarian and Visualizer stop being separate apps that happen to share a
disk and start reaching into each other.

Raven's releases are named after objects in the night sky as of 0.2.9 (*"Pleiades"*); the `release` skill
has the well and why it is the whole sky rather than Corvus alone. The rule there is that the name must pun
on what the release *did* rather than merely fit the theme, and this one does, which is why it is being held
rather than spent on the next release that happens to need a name.
