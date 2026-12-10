# Investigations

Things we measured, profiled or reproduced, each as one self-contained directory: the write-up, the scripts
that produced it, and the data they emitted, together.

The reason for the layout is that a measurement whose apparatus lives elsewhere is not reproducible in
practice, however carefully it was written. Splitting a write-up from its scripts also loses the link both
ways — several of ours were only recoverable by asking git what landed in the same commit, because nobody
had written down which probe produced which table.

**So each bundle carries a `README.md` naming its own scripts and what each one answers.** That is the part
that stops the link decaying again, and it is worth keeping up even when the connection feels obvious today.

## Current datasets

Not an investigation, but the list everybody reaches for, so it lives at the top of the pile rather than
inside any one bundle. Paths are from the repository root.

The Visualizer datasets to use for anything that should be measured on more than one corpus — a keyworder,
a clustering change. Update the list when a newer version of one arrives, and replace the old
path rather than adding beside it. All gitignored, so on the maintainer's machines only.

All but the last are the imports of 2026-12-03 from `investigations/cluster-keywords/run_final_imports.sh`,
which also names each one's BibTeX sources, made with the importer of 0.2.11: agglomerative clustering, LLM
cluster keywords given the phrase evidence and the 30 phrases per cluster stored beside them (so the word
cloud's phrase mode works), the year keywords, the records' embeddings (so *author (focus)* and the table
export's example titles work), and each record's DOI or URL where its BibTeX has one.

| corpus | path | size |
|---|---|---|
| hydrogen production | `investigations/cluster-keywords/data/hydrogen-evidence-2026-12-03.pickle` | ~12k records, 87 clusters |
| AOKK, the full scope run | `investigations/cluster-keywords/data/aokk-evidence-2026-12-03.pickle` | ~2k, 74 |
| AOKK v3, kept and held (the study set) | `investigations/cluster-keywords/data/aokk-v3-kept-and-held-evidence-2026-12-03.pickle` | ~1.2k, 60 |
| AOKK v3, kept | `investigations/cluster-keywords/data/aokk-v3-kept-evidence-2026-12-03.pickle` | ~680, 38 |
| ECCOMAS 2024 | `investigations/cluster-keywords/data/eccomas-evidence-2026-12-03.pickle` | ~2.5k, 84 |
| arXiv, AI papers | `investigations/cluster-keywords/data/arxiv-evidence-2026-12-03.pickle` | ~1.3k, 67 |
| biology education, final | `investigations/cluster-keywords/data/biology-evidence-2026-12-03.pickle` | ~160, 10 |
| geography education, final | `investigations/cluster-keywords/data/geography-evidence-2026-12-03.pickle` | ~130, 9 |
| health education, as in the manuscript | `00_stuff/rawdata/biology_geography_health_education/202610/scopebib-2026-10-29e/visualizer-llm-topic.pickle` | 40, 7 LLM themes |

## What's here

| Directory | What it investigated |
|---|---|
| `author-colouring/` | Whether colouring the map by first author can work: author identity needs full first names with initials resolved where unambiguous, and the twelve most prolific authors cover a few percent of a corpus, first-author or any position, so the map stays almost all "Others" (2026-12-01) |
| `client-import-weight/` | Which entry points load the ML stack while talking to a remote Raven-server, and through what: before, all the client-using ones, at about 0.9 GiB each, through `raven.client.api` and `mayberemote`; after the cleanup, the CLIs and the indexer drop to about 0.1–0.2 GiB, and minichat and Librarian by about 0.8 GiB to the size of their RAG index (2026-11-30) |
| `cluster-keywords/` | Whether a classical keyworder labels the Visualizer's clusters well without an LLM: noun phrases scored by class-based TF-IDF, with abbreviations merged, against the stored frequency keywords on four corpora — clearly better labels, more distinctive and covering more of each cluster; the KL-weighted variant rejected (2026-11-20) |
| `health-education-review/` | How the health-education review's data got from the Scopus search to the 40 studies and their seven themes: each stage with its counts, tools and decisions, for the methods section, and what is still open |
| `llm-thematic-grouping/` | Whether an LLM, given a review's research questions and every accepted study's abstract in one prompt, groups the studies into themes and sub-themes as the earlier studies' hand-made tables do, and how stable that is across shuffled runs; writes each run as a table and as a Visualizer dataset laid out by hand (2026-10-30) |
| `context-injects/` | What shape Librarian's temporary context injects should take, measured across four local models; and where the grounding instruction goes (2026-10-05) |
| `retrieval/` | Retrieval quality against a known corpus — the evaluation set behind brief 09 |
| `tool_budget/` | Whether the tool-call round cap causes empty replies, and whether telling the model its budget is spent prevents them |
| `tool_refusal/` | Past that cap, whether refusing a call ends the turn or whether it takes withdrawing the tools — a follow-on to `tool_budget/` |
| `vram/` | The avatar's VRAM footprint, module by module |
| `tha3-performance/` | Where THA3 inference time goes, and whether the pipeline halves can overlap on the GPU |
| `anime4k-performance/` | Where the Anime4K upscaler's time goes |
| `dpg-focus/` | Which DPG predicate means "this text field holds the caret", and what `focus_item` does to a child window |
| `dpg-overlays/` | Why a floating overlay window must be sized to its content: it eats the mouse across its whole rect, and autosize has a silent 100 px floor |
| `dpg-dnd/` | Whether OS-level file drag-and-drop is reachable without writing a shim per platform (it is — via the GLFW DPG already links), and the render-thread constraint that comes with it |
| `dpg-keyboard-chords/` | Which chords a global key handler still receives while a text field holds the caret, and whether modals stack — the groundwork for `FileDialog`'s keyboard operation |
| `dpg-input-text/` | What an `InputText(on_enter=True)` reports and when — that an item-edited handler still fires per keystroke, and that a global key handler sees Enter first and sees the field already deactivated, so no predicate can tell it whose Enter that was |
| `dpg-autosize/` | Why an autosize window renders one frame at the wrong size when its content changes, and which escapes are real. Mostly a lesson about instruments: the reported size is stale in every case, including the ones that never show it, so only screenshots answer the question |
| `lorebook-lemmas/` | Inflection for the lorebook. What spaCy's lemmatizer and Voikko make of a glossary's coinages (spaCy wrong only as misses, Voikko blind to anything outside its dictionary), and how many unrelated words the LLM-generated stems catch, English and Finnish (the bad catches are all four- and five-letter stems). Holds Kotus's Finnish word list, CC BY 4.0 |
| `tokenizer-migration/` | How long re-tokenizing a RAG index for the v0.2.10 keyword tokenizer takes, per index and per chunk, and why batching across documents made it four times faster |
| `dpg-texture-filtering/` | How DPG samples a texture drawn at another size: bilinearly, without mipmaps, on both `add_image` and `draw_image`. Enlarging is smooth at any factor; shrinking by much more than 2× aliases. Behind the avatar's client-side scaling, and the likeliest source of an old impression that DPG scales by nearest neighbour |
| `dpg-exit-callback/` | When DPG runs the exit callback: during `destroy_context`, the same for a window close, `stop_dearpygui` and a quit signal — so it cannot say why an app is closing, and it fires after the app's own teardown |
| `librarian-startup/` | Where Librarian's startup time went: a GGUF tokenizer build on a background thread (8.6 s, nearly all in the `gguf` reader) slowing the RAG index load and the documents rescan beside it, plus the cycle collector during the index load. Now cached and paused; boot to the render loop about 10 s sooner |
| `dpg-polygon-closing/` | How to close a stroked polygon outline: `draw_polygon` strokes an open path, appending the first point closes the outline but leaves its seam unjoined, and `draw_polyline(closed=True)` is the one that mitres. Why the resulting notch only shows once something is zoomed in |
| `dpg-markdown-decorations/` | Why an inline-code background vanishes on a help card: the decoration is sized from a laid-out read, a hidden widget has no metrics, so the quad is built with zero area. Nesting and `prose_columns` turn out to be irrelevant — a coincidence that cost two wrong hypotheses. Also why building Markdown before the first frame used to hang the process |
| `filedialog-performance/` | Where FileDialog's open and close time goes. Building the listing was never the expensive part; the close path rebuilt it two or three times for nothing, and a table submits every row each frame unless it clips |
| `prompt-size-cache-relative/` | Whether a backend's reported `prompt_tokens` counts the whole prompt. On LM Studio 0.3.x it sometimes came back an order of magnitude short for the same content, for a reason still unidentified (the cache-relative reading was the first guess, and the re-measurement overturned it), while the served model's own tokenizer, read out of the GGUF, gives the true count offline |
| `prefill-by-model/` | How fast each model processes a prompt, cold and with the prefix cached, on LM Studio: the A3B MoE about 2.5 times the dense 27Bs, and batch size no lever. Also: `usage.prompt_tokens` is the whole prompt on a cache hit, on both endpoints, and Qwen 3.8 at low reasoning effort answers the circle prompt in 61 reasoning tokens |
| `agent-batch-classification/` | Driving `librarian.agent` over ~1600 real papers to sort them by field. Mostly about what goes wrong at that scale — chiefly that the model answered *most* confidently about the filenames carrying the least information, which is the case an escalation rule based on its own confidence would never re-examine |
| `follow-tail-drift/` | Three episodes of the chat view's scrolling: why it intermittently stops following a streaming reply (diagnosed from an ordinary run's log rather than reproduced — the refusal reports its own numbers), why it opened part-way down its own content, and the 2026-07-30 work that made it follow at all |
| `absent-tool-behaviour/` | What a model does when asked the time with no clock tool — mostly it refuses; and what naming a tool that is not there does to it, which is send a third of the samples into a reasoning loop until the budget runs out |
| `thinking-toggle-cache/` | What flipping a toggle mid-conversation costs the KV cache. The thinking one is free on Qwen and the whole cache on Gemma, decided by where each template puts its thinking marker — which the two models together prove and either alone would not. The **tool** toggles (Internet, Documents) cost a re-prefill of the whole conversation on any model, the declarations sitting in the system turn, though a backend holding two prefixes makes the second flip each way cheaper |
| `aria-register/` | **Step 1 run, provisional:** with a three-form rubric whose precision is about one half, the user card raises the rate (47% against 27% and 31%), mostly through directness; Aria's card adds nothing over a one-liner. **Step 2, provisional:** within the user card, the tone paragraph carries most of it (48% to 25% without it); the candour sentence and the interaction paragraph add nothing measurable. What in Librarian's configuration gives Aria her dry, candid, shown-not-told voice, so that the prompt rewrite keeps it. The October examples ran with a user card whose register paragraphs are the leading suspect; ablation by sweep, with a judge calibrated against blind human ratings (2026-10-20) |
| `skills-erisian-forecast/` | Does a prose agent skill change what a model does? Yes for a local 9B, across a five-tool procedure: order and format were followed in every run, and the arithmetic step in two of three. |
| `thinking-retention/` | Which chat templates keep earlier turns' thinking on LM Studio, and whether the backend's prompt size lets Librarian tell. It does, on the three Qwens tried, and Qwen 3.6 keeps it only because the runtime turns its `preserve_thinking` on by default. Also the local estimate's error against the exact count (2026-10-20) |
| `thinking-toggle/` | How a thinking model's reasoning is switched on and off through LM Studio, and what a template does with prior reasoning. `reasoning_effort: "none"` is the working off switch on every model tried; `chat_template_kwargs` is ignored; Qwen 3.6's `preserve_thinking` is unreachable over HTTP; Gemma re-sends every stored trace. A record without apparatus of its own, moved from `TODO.md` |
| `chat-template-think-prefill/` | Whether a thinking model's chat template already opens the `<think>` block before generation starts, leaving only the close on the wire. Every Qwen we run does — so a backend that parses reasoning server-side is the only thing standing between Raven and that path |
| `todo-sweep-2026-08-10/` | Which `TODO_DEFERRED.md` items still hold against the code. Report only, and **complete** — all 130 carry a verdict (112 confirmed, 9 stale, 6 moved, 2 superseded, 1 left unchecked on purpose). Part C of `briefs/todo-sweep-2026-08-10/` |
| `abort-inflight-request/` | How to abandon a backend request from another thread. `Response.close()` — the obvious route — neither wakes the blocked reader nor returns to its caller, blocking it for the whole read timeout; only `socket.shutdown` does both. The expensive prompt-processing wait falls after the headers, so there is a socket to reach, and the backend does drop the abandoned work. For our own Raven-server under waitress: a streamed response reaches the client at once, and the server can see the client go only with `channel_request_lookahead` on |
| `backend-fault-injection/` | Two instruments for making a server misbehave on cue. `faultproxy.py` fails an LLM turn on demand, so what Librarian does when the backend errors *while the user is elsewhere* is testable rather than waited for — it found a streaming message widget left on screen after its turn ended away from the view, visible for a second or two, below what a driven screenshot catches. `tcprelay.py` makes a server *vanish* instead: kill it and Raven-server is gone, run it again and it is back, with the real server and its models untouched. That one found Librarian stuck at full frame rate for the rest of a session after the server went down |
| `bibliography-dedup/` | What each of `raven-deduplicate`'s rules actually did to a given `.bib`, listed and grouped rather than totalled. The instrument that found both of its false merges, neither of which a cluster count could show — so it is re-run whenever a rule changes, not once. Also where `config.doi_title_floor` comes from, and why the guard it serves takes two conditions and not one |
| `highdim-clustering/` | Whether the Visualizer's clusters should be found in the embedding space rather than in the 2D map — yes, measurably, and that part is settled on two corpora in unrelated domains. Which algorithm, was decided by coverage rather than by any quality metric: HDBSCAN either labels a fifth of a corpus or silently collapses to two clusters (three representative corpora of four), so agglomerative average-linkage cut at a fixed resolution ships. Mostly a lesson about the yardstick — every interesting difference here was an artifact of coverage, cluster count, sliver clusters, or `float16` caches until a control removed it. Also kills two items of brief 11 on the data: PCA preprocessing hurts separation, and unconditional outlier assignment undoes the whole gain. And where to cut the tree (2026-12-03): the count of clusters worth reading peaks at the shipped cut on the AOKK set, and has no peak on the largest corpus |
| `graph-font-atlas/` | Whether the chat graph's four-face font ladder is something DPG's font atlas minds. It is not: every rung measures, and a face loads in a tenth of a millisecond at any size up to 1024 px — so rasterization follows what gets drawn rather than the font's whole range, which retires an estimate made by assuming otherwise. Also what the probes cannot say, measuring not being rendering, and which of Raven's two font problems this is not about |
| `chatgraph-rebuild-cost/` | What one rebuild of the chat graph view costs, and what it scales with — the number of boxes drawn rather than the size of the forest, so the sibling window is bounded by legibility rather than by time. Also the reason the depth window can hide the very level the sibling window exists for, what wrapping labels by measured width costs, and how a figure recorded here went ten times stale in six days |
| `aokk-corpus-scope/` | Flagging the records a boolean literature search pulled in that are not about its topic, so they can be reviewed out. Chiefly a lesson about which way to ask: every record has already passed the search, so a model asked to re-confirm it reads every silence as a rejection — *"AI focus, but educational level unstated"* dropping real studies at medium confidence. Asked instead for evidence of being *off* topic, the same records come back kept. Also the counter-example to `agent-batch-classification/`: on this corpus the model is honest about thin input rather than confident about it |
| `tool-round-shape/` | How many result nodes a tool round actually folds, which decides whether the chat graph's folding of them buys anything. On Qwen 3.6, 85% fold exactly one — a box to hide a box — so a designed way to unfold them was measured and deferred rather than built. Written as a script because the answer is a property of the *model's* habits, and "models are becoming more agentic" is a prediction where this is a measurement: re-run it when the model changes |
| `stray-role-header/` | Why some Librarian replies open with a bare `assistant`. One send starts two AI turns milliseconds apart, and the second's request ends on the first's empty assistant node, so the model writes its own role header. Identified from logs and the datastore; not yet reproduced on purpose or fixed. Also holds a probe that keeps every request, whole turn record and live stream |
| `bib-abstract-fill/` | How many of a `.bib`'s missing and truncated abstracts Crossref can supply, and whether "replace only when ours is a prefix of theirs" is safe unattended. Truncated ones nearly all, once structured-abstract headings, copyright tails and SAGE's plain language summaries are normalized; missing ones about a fifth, decided entirely by publisher. Also what markup Crossref's JATS abstracts carry |
| `chat-search-highlight/` | What re-rendering chat paragraphs with search highlights costs, and how to swap one in without the view moving. A highlight changes the layout in colour as much as in bold, since each split run is measured separately; a hidden build keeps its decorations only if shown before the renderer's worker runs; and a scroll correction has to be set one frame *before* the swap to land with it — which the height change, predicted exactly from the renderer's own line breaks, makes possible |

## Shared instruments are pointed at, not copied

Some probes serve several investigations, or belong to a brief rather than to a study. Those stay where they
are — currently `briefs/librarian-extension/manual_tests/` — and the investigation names the path.
`tool_budget/README.md` does this with `rag_live_corpus.py`, whose phase F produced its samples. Copying a
shared instrument into every bundle that used it would trade one kind of drift for a worse one.

## Not investigations

Reference material — external requirements, lookup tables, archived snapshots — lives in `briefs/reference/`.
The first test is whether we ran something to find out.

Where a document is genuinely both, **file it by how it is read.** `briefs/reference/dpg-keycodes.md` was
produced by probing DPG and carries its own reproduction script, so the first test calls it an investigation;
but it is consulted as a lookup table several times a month and cited that way from `CLAUDE.md`, so it is
shelved where a reader will reach for it.
