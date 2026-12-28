# Deferred TODOs

New items go at the **top**, directly below the `<!-- New items go below this line. -->` marker that ends
this introduction. (Both ends were in use up to 2026-07-27, which is how the two halves of the same
Librarian session ended up ~1000 lines apart.)

**Last triaged 2026-09-30 – 10-01**, in five passes (done items removed, duplicates merged, every gate
re-set), recorded in `briefs/done/yrityspaiva/README.md`. Gates that name a release are guesses when written,
so the next triage should start with them.

**Finished items are deleted, not archived** — git is the history. `## Declined` at the bottom is for
something else: work *considered and rejected*, kept so the decision stays made. Putting shipped work there
hides a decision that was never taken, which is how four entries ended up mis-filed before 2026-08-12.

**When this file stops being readable, that is a trigger.** Bump *Visualizer's importer should read the
document database* — a semantic map of this backlog is a convergence-detection tool, and it needs the
importer first. Recorded here rather than in that item because a trigger nobody meets is not a trigger, and
the tool for finding things in the backlog cannot be gated on someone remembering to look for it *in* the
backlog. The recurring moment to ask is the triage step in the release procedure.

**An item superseded by a brief stays, as a pointer to it.** A scan of this file is how open briefs get found:
outside `briefs/done/`, anything in `briefs/` is open and effectively unscheduled, so the brief alone is not
enough (maintainer, 2026-09-30).

**Before a triage pass, read `briefs/reference/backlog-triage-notes.md`**: how to read an old priority label,
and why hygiene items rank higher than they used to.

<!-- New items go below this line. -->

## Websearch's Chrome launch times out on the AI server, and the fallback hides why

*Cluster: websearch · Cost: S for the logging, ? for the cause · Gate: none · Filed: 2026-12-29*

On the local AI server, `webcommon._make_driver` failed to start Chrome at 7 of 8 Raven-server starts under
m97 between 2026-12-19 and 12-28, each time after 78–112 s, then fell back to Firefox, which works. Chrome is
there: Mint's native Chromium at `/usr/bin/chromium`, with `/usr/bin/chromedriver`. Selenium Manager resolves
both in 0.7 s, and the same headless launch with Raven's flags succeeds in 0.4 s from a shell, as a
`systemd-run --user` unit, and with the running server's environment.

**Suspected cause, not verified:** m97 starts gufo in the same second, and gufo begins loading its model
(tens of GB) at once. Chromium's startup under that I/O and memory load may overrun chromedriver's session
timeout. The one success, 2026-12-21, took 67 s, which fits a launch that was slow and barely made it.

Two parts:

- **Log the exception the Chrome branch catches** (it is swallowed now), and reword "Chrome not found", since
  here Chrome was found and failed to start. This is the S part, and it is also the instrument for the second part.
- **Then the cause.** If it is contention, options include starting the driver lazily at the first websearch
  rather than at startup, or m97 starting Raven-server once gufo has loaded. Until then the cost is 1.5–2
  minutes before raven-mcp comes up, and a Firefox driver where Chrome was meant.

Discovered while checking raven-mcp's tools in Open WebUI (2026-12-29).

## Lipsync phonemes for Finnish, German and Japanese

*Cluster: tts · Cost: S · Gate: January 2027, as Raven moves to Kokkoro 1.1 · Filed: 2026-12-21*

Kokkoro 1.1.0 gives word tokens, with phonemes and timestamps, in Finnish, German and Japanese as well as English,
so Raven's lipsync can follow those languages. But `phoneme_to_morph` (`raven/client/tts.py`) knows only English's
phonemes, and `label_phoneme_stream` drops the rest by default (`drop_unknown=True`), so during any of them the mouth
keeps its previous shape. Each wants an entry: the nearest of the five mouth shapes, with an example word, as the
table's other entries have.

Missing, from one sample sentence per language (so a start, not the full list):

- **Finnish:** `r`, `y`, `ø` — the rounded front vowels are frequent (*yö*, *kylmä*, *pöytä*).
- **German:** `r`, `x`, `ç`, `y`, `ø`, `ɐ`, `ʦ`; and `I` and `W`, misaki's diphthong letters, unless the expansion in
  `ttsoutput.py` (`W` → `aʊ`) runs before the lookup — not checked.
- **Japanese:** `ɯ`, `ɨ`, `ɕ`, `ʨ`, `ʥ`, `ɲ`, `ɴ`, `ɸ`, `β`, `ʔ`, and the palatalization mark `ʲ` (likely `!keep`).

For the full list, take each language's phoneme inventory from its G2P rather than from samples: espeak-ng's Finnish
and German, and misaki's Japanese (`cutlet.py`'s kana table).

## `maybe_install_models` downloads whole repositories

*Cluster: ? · Cost: S · Gate: before Raven's TTS points at Kokkoro's Hugging Face repository · Filed: 2026-12-20*

`raven.common.hfutil.maybe_install_models` is a bare `snapshot_download`, so it fetches every file in the
repository it is given. That is harmless for a repository holding only what the caller loads, and wasteful for one
holding more. The case that will hit it: Kokkoro, the Finnish-speaking Kokoro, is to publish one Hugging Face
repository, `Technologicat/Kokkoro-82M`, with the Finnish weights, mirrors of Kokoro's English and kikiri-tts's German
weights, the voicepacks, and full training checkpoints in `train/`. About 4 GB in all, of which Finnish inference
needs about 0.7 GB. `load_tts_pipeline` (`raven/common/audio/speech/tts.py`) calls `maybe_install_models(model_name)`
before handing the repository to Kokoro, so pointed at that repository it would download all of it, `train/`
included.

The likely shape: an `allow_patterns` (and perhaps `ignore_patterns`) parameter passed through to
`snapshot_download`, and for the TTS, either the patterns Kokoro needs or no pre-install at all, since Kokoro fetches
the files it loads itself (`hf_hub_download`, one file at a time). Check the other callers (STT, embeddings,
translation, the avatar's models) for the same over-download while there.

Discovered while planning Kokkoro's Hugging Face layout (2026-12-20).

## raven-visualizer for photo collections, with slide photos read for their text

*Cluster: ? · Cost: ? · Gate: a vision-capable embedder in Raven · Filed: 2026-12-18*

Once Raven has an embedder that takes images, photo collections go into raven-visualizer the way abstracts do (the
maintainer, 2026-12-18). Photos of slides, taken at conferences, need a path of their own, since they were taken for
their text and not as pictures (the maintainer's observation, the same day). An image embedder would place every one
of them by what they have in common, a screen in a dim room, which is what nobody is looking for.

So route by what a photo was taken for, not by what it shows:

- **Detect a slide**: a screen or projection filling most of the frame, mostly text. A vision model can answer that
  as a yes or no.
- **Read it**: correct the perspective (slides are usually shot at an angle), then OCR, or a vision LLM's
  transcription, which may cope better with equations and diagrams. A candidate for the OCR: OpenOCRv2
  ([arXiv 2612.19433](https://arxiv.org/abs/2612.19433), 2026-12; spotted by the maintainer), under 50M parameters per
  pipeline, returning text with its location. Its abstract's case against vision-language models is that they "can
  hallucinate text, struggle with text localization", which here would put a slide in the wrong place silently.
  OpenOCRv2 itself has no formula task (its paper's body, read 2026-12-18). Its toolkit, OpenOCR
  ([github.com/Topdu/OpenOCR](https://github.com/Topdu/OpenOCR), Apache 2.0), has: its README lists UniRec-0.1B
  ([arXiv 2512.21095](https://arxiv.org/abs/2512.21095), ECCV 2026) for "plain text (words, lines, paragraphs),
  formulas (single-line, multi-line), and mixed text-and-formulas content", and OpenDoc-0.1B, rebuilt from it, adding
  tables. Not yet read beyond the README; measure on slides with formulas, which numerics slides are full of.
- **Embed the text**, so that a slide lands beside the abstracts on its subject rather than beside other slide
  photos. The image is kept for display.

Document scans and screenshots are the same case. Test data on hand: the ECCOMAS 2026 photos (see *Preload cache:
16MP image optimization*).

## Watch spaCy's maintenance; have a way off it

*Cluster: dependencies · Cost: ? · Gate: Python 3.16's release (October 2027 by the usual cadence) · Filed: 2026-12-14 · See also: `briefs/design/voice-and-avatar-outlook-sketch.md`, *Speech synthesis**

Raven follows the officially supported Python versions for as long as the maintainer develops it, so it cannot
depend on components that fall behind them (the maintainer, 2026-12-14). spaCy is in maintenance mode, carried by
one person: checked 2026-12-14, twelve 3.8.x patch releases since November 2025 (3.8.21 on 2026-12-09, Python 3.14
wheels a month after 3.14 itself), 87 of 94 commits since June 2025 by Matthew Honnibal, no feature development
(spaCy 4 stopped at pre-releases in 2024), and its models last trained for 3.8.0 in September 2024. Raven loads it
through one place, `raven.common.nlptools.load_spacy_pipeline`; the voice work depends on it too (Finnish number
expansion picks the grammatical case from `fi_core_news_sm`'s parse, which Kokkoro will need).

- **The canary**: when Python 3.16 is out, do spaCy wheels for it follow within a month or two? If not, move.
- **Already gone: spaCy's transformer models** (`en_core_web_trf`), treated as dead (the maintainer, 2026-12-14):
  they need `spacy-curated-transformers <1.0`, whose 0.3.1 declares `requires-python <3.14` and whose compiled
  `curated-tokenizers` 0.0.x has wheels to cp312 only; the plug-in's newer lines target the abandoned spaCy 4.
  Raven does not use them today (`raven/librarian/config.py` defaults to `en_core_web_sm`). If transformer-grade
  parsing is ever wanted: spaCy's large non-transformer pipeline (`*_lg`, pure data, installs anywhere), or a
  transformer from elsewhere for the task at hand.
- **Ways off spaCy** (checked 2026-12-14):
  - **Stanford's Stanza is actively maintained**: releases 1.14.0 (2026-07), 1.15.0 (2026-10) and 1.15.1 (2026-11-14),
    commits to the day of checking, Apache-2.0. A pure-Python wheel resting on torch, so no per-Python wheels to wait
    for. Its Finnish pipeline is complete — tokenizer, lemmatizer, morphological tagging (the grammatical case
    number expansion needs is a UD feature), dependency parser, and named entities trained on Turku's NER data.
    The first candidate.
    - **A test case its Finnish should pass** (2026-12-22): *Säiliö vuosi 1000 litraa viikossa* ("the tank leaked
      1000 litres a week"), whose *vuosi* is the past tense of *vuotaa*, to leak, and not the noun "year".
      `fi_core_news_sm` tags it as the noun, as it does every *vuosi*, so Kokkoro's Finnish reads the number after
      it as a year, its thousand at a secondary stress. Whether a larger or newer model gets it, or whether it needs
      LLM-level understanding, is open.
  - **Turku-NLP**, whose Finnish work is generally good, is active as a group (repositories pushed the same month),
    but on LLMs and corpus work: its Finnish dependency parser pipeline was last pushed in May 2024, and FinBERT
    in 2021. A source of Finnish data and models more than a maintained parser to depend on.

## A hotkey for the figure windows' background button

*Cluster: visualizer · Cost: S · Gate: none · Filed: 2026-12-10*

The word cloud's and the histogram's sun/moon button (`colorscale.add_figure_background_button`) has no hotkey.
Adding one means a free key in both windows' `handle_key`, a row on the help card (the `helpcard` skill applies),
and the button's tooltip naming it. Decided 2026-12-10, to be done in the next session.

## Rename `bgtask`'s submission-side `wait` to `debounce`

*Cluster: bgtask · Cost: M · Gate: none · Filed: 2026-12-10*

A task submitted with `wait=True` (`envcls(wait=...)` in the task env, `update(..., wait=...)` in the Visualizer's
modules) does not wait for anything to finish: it waits for further input before *starting*, which is a debounce,
and `pending_wait_duration` is the debounce interval. The name misled a scripted session into saving a word cloud
before it was rendered (2026-12-10, recorded in the `visualizer-paper-figures` skill). Raven is under 1.0, so the
rename needs no deprecation path.

The cost is in telling the two meanings apart, not in the typing: `TaskManager.clear(wait=...)` genuinely waits,
blocking until the tasks exit, and keeps its name. Counted on 2026-12-10, about 110 `wait=` sites across 22 files
outside the tests, so each needs reading. Update the skill's paragraph when it lands.

The name was chosen before the maintainer met the word "debounce" (2026-12-10).

## A headless word cloud CLI for Visualizer datasets

*Cluster: visualizer · Cost: M · Gate: none · Filed: 2026-12-10*

A paper's word clouds are currently made by launching the Visualizer on a dataset and driving
`raven.visualizer.word_cloud` (`set_mode`, `set_export_size`, `update`, `save_to_file`) from the GUI or through
`--repl`. A console script taking a dataset, a mode, a size and an output path would make them without a window, so
a figure could be regenerated from a script. The moderate part is separating the computation of the cloud from the
DPG texture it currently renders into. Until then, the `visualizer-paper-figures` skill (planned) carries the
`--repl` recipe.

Discovered while planning the health-education review's figures (2026-12-10).

## A thumbnail design for the Visualizer's histogram

*Cluster: ? · Cost: ? · Gate: a design session · Filed: 2026-12-04*

Raised while comparing the histogram's save presets (2026-12-04): a figure about 768 px tall at 16:9 would be a useful
thumbnail size, but the print design does not survive the scale. Its text is set in points, so at that size the trend's
second line no longer fits, and the selection rings crowd the plot below the bars. A thumbnail wants its own
information design rather than a smaller print figure: which of the labels, the annotation and the lower plot it keeps
at all. Tentative: the maintainer's observation, not yet a decision to build one.

## A citation network: from a paper, how the field grew around it

*Cluster: ? · Cost: L · Gate: a design session · Filed: 2026-12-03*

Raised in a meeting on 2026-12-03, for later: a citation network built from the records' reference-list metadata, or
from citations extracted from their fulltexts, to browse and search. Two questions it was wanted for: pick a famous
paper and watch the network expand from it; or trace a given paper's lineage back in time. Neither source exists in
a dataset today: Raven's records carry no reference lists, and fulltext citation extraction is a project of its own.
Tentative, so not priced past its size.

## The xdot viewer's search could highlight the matched text in a label

*Cluster: search highlighting · Cost: M · Gate: none · Filed: 2026-12-01 · See also: `raven.common.utils.search_highlight_spans`*

Today a search colours a matching node or edge as a whole. Librarian's chat graph highlights the matched fragments
inside a label, but it can because it builds its labels itself; the xdot viewer draws GraphViz's text shapes as given,
one per label line. So the renderer would split a line into runs at draw time, measuring each run's width in the
label's font to place the next, and the match colour (and bold face, if it fits) would go on the matched runs. The
text compaction that shortens labels when zoomed out has to be followed, so a match cut by it is not painted past the
ellipsis.

Discovered while auditing the codebase for the overlapping-match highlight bug (2026-12-01).

## Memory-tune the RAG index: a frontend holds about a gigabyte of it

*Cluster: ? · Cost: ? · Gate: none · Filed: 2026-11-30 · See also: `investigations/client-import-weight/`*

`hybridir` was built for simplicity, and a frontend that opens the RAG index holds all of it in memory. With the
ML libraries gone from the client stack, that is most of what is left: `raven-minichat`, talking to Raven-server,
peaks at about 1.5 GiB against about 0.2 GiB for `raven-indexer` run on a small corpus.

Measured on the maintainer's own index: loading `fulldocs/data.json` (145 MB on disk) costs about 440 MiB on its
own, the chunks and their metadata as Python objects; the embeddings are in `embeddings.npz` beside it. The
chromadb index (279 MB on disk) and the BM25 index (57 MB) make up the rest, by inference from their size on disk,
not measured separately. So the first step is to measure each store's share, then decide what to keep out of
memory: the full texts, the second copy of the embeddings, or the chunk texts duplicated into chromadb's metadata,
which a `TODO` in `HybridIR._add_document_to_vector_collection` already notes is unused.

Discovered while measuring the client stack's import weight (2026-11-30).

## Port SAVU's `pool_opening.m`, an ensemble uncertainty analysis of a pool opening shot, as a test and as a JS toy

*Cluster: hdr-plotting · Cost: M · Gate: none · Filed: 2026-11-27 · See also: the SAVU HDR plotting item below*

A 2D event-driven simulation of the opening shot in pool: elastic collisions, reflecting edges, a medium with uniform
resistance, no spin and no pockets, each next collision predicted rather than stepped to. Run as an ensemble over
perturbed initial conditions, the balls' positions form the smoke-cloud densities SAVU was named for, which is what the
HDR plotting is for. So it is both a test of the tone-mapping port and a demonstration of it.

- **Check the algorithms while porting.** The collision prediction, the ball-ball collision with its velocity fix-up
  for simultaneous contacts (`kelmhax`), and the event ordering were written carefully, but in 2010; treat them as
  needing review, not as known-good.
- **It would make an interactive JS toy**, an artifact: aim the cue ball, set the spread of the ensemble, watch the
  cloud spread over the table, switch the tone mapping. Which makes a JS port of the HDR methods the toy uses part of
  the same job; the Python port and the JS one can share their tests' expected values.

The source is `savu/codes/pool_opening.m`, beside `hdrplot.m`.

## Port the rest of SAVU's HDR plotting: the other tone-mapping methods, and a tone-mapping colour-sheet plotter

*Cluster: hdr-plotting · Cost: M · Gate: none · Filed: 2026-11-27 · See also: `raven.common.numutils.histogram_adjustment`, `decade_ticks`*

`hdrplot.m`, from the maintainer's SAVU project (Sample-based Analysis and Visualization of Uncertainty, 2010), plots
functions with a high dynamic range on an ordinary display. Raven has ported its best method, the histogram
adjustment of Ward Larson, Rushmeier and Piatko (1997), and its colour bar labelling, for the Visualizer's printable
histogram. The rest is worth having too:

- **The other methods**, for comparison and for data the histogram adjustment does not suit: linear, full scale and
  clipped to a fraction of the data mass; plain histogram equalization; linear in the logarithm, full scale and over a
  given display range; the Nth root; Fattal et al. (2002) in 1D, in the log-amplitude domain; and linear diffusion in
  the log-amplitude domain.
- **A colour-sheet plotter that tone-maps**: a 2D field as an image (MATLAB's `imagesc`) on any of the methods, with
  the colour bar labelled by `decade_ticks`. `hdrplot.m` offers two styles: a linear gradient labelled nonlinearly,
  and a nonlinear gradient labelled linearly.

The source is in `savu/codes/` in the maintainer's code directory on the personal and the work machine: `hdrplot.m`,
with usage examples in `hdrplot_comparison.m` and the data preparation in `hdrprepare.m`.

## Raise the `unpythonic` floor to 2.6.0 once it is released

*Cluster: dependencies · Cost: S · Gate: the `unpythonic` 2.6.0 release · Filed: 2026-11-27*

Decided in a session working on `unpythonic` (2026-11-27): once 2.6.0 is out, `pyproject.toml`'s floor goes to
`unpythonic>=2.6.0`. As for any floor, through the dependency loop in `CLAUDE.md`: CI's pin first, then a re-lock and a
green local run, then the floor.

## The lorebook does not fire a term in running Japanese or Chinese text

*Cluster: lorebook · Cost: M · Gate: none · Filed: 2026-11-26 · See also: `raven/librarian/lorebook-porting.md` ("What a word is")*

The matcher takes a word to be a run of word characters, so a script written without spaces between words is one long word to it. `積ん読` fires in `「積ん読」`, between spaces, or by a romanized alias, but not in `私の積ん読が増えた`, which is how it is written. Chinese is the same, and so would any language written that way be.

Two directions, neither decided:

- **Match terms in those scripts as substrings**, where a run of CJK characters is concerned. Cheap, and the cost is false positives, a short term inside a longer word that means something else; how often that happens wants measuring on real text.
- **Segment the text into words first**, as a Japanese tokenizer does. Accurate, but there is nothing for it in the standard library, which the core is held to, so a host would have to supply the segmenter.

Either changes the core, so the conformance cases and every port follow. Found while adding Unicode cases for grimoire's TypeScript port (2026-11-26).

## How do other web-fetch tools handle Reddit, now that it needs a login?

*Cluster: ? · Cost: ? · Gate: none; low priority (maintainer, 2026-11-25) · Filed: 2026-11-25*

Raven-server's `webfetch` used to rewrite Reddit addresses to `old.reddit.com`, which a logged-out visitor
could read. Checked 2026-11-25, that now answers with a 403 and a login page, the `.json` endpoint is refused
the same way, and `www.reddit.com` rendered in the headless browser gives too little text to extract; the
rewrite was removed. Look at npacker's web tools in the LM Studio marketplace: if they have been updated since,
they may show a route that still works, or confirm that Reddit cannot be read anonymously any more.

## Autotune: pick CPU or GPU per module by timing both

*Cluster: devices · Cost: M · Gate: none; reuses `raven-bench-devices` (raven/tools/bench_devices.py) for the timing · Filed: 2026-11-25 · See also: README, "Choose which GPU to use (optional)"*

Which device is faster for a model is not obvious from the hardware. Measured 2026-11-25 on the local AI
server (Strix Halo APU, Radeon 8060S under ROCm): Kokoro TTS runs at 6.1× real time on the GPU and 18.6× on
the CPU, because MIOpen's kernels are slow for Kokoro, while classify, embeddings, translation and
dehyphenation are 1.7–4.3× faster on the GPU, and so is Whisper STT, 3×. CPU TTS on the fleet's laptops runs
at 5.8× (i7-13850HX) and 3.2× (i7-12700H), so on a machine without an APU the CPU may well be the slow side.
So a fixed default is wrong somewhere. `raven-bench-devices` is the manual version of this.

The idea: at startup, for a module whose device is set to a new alias, time a short representative call on
each available device and use the faster. Points settled in discussion (2026-11-25):

- **A new alias, `"auto"`, rather than changing `"gpu"`.** `"gpu"` means "a GPU if there is one" and should
  keep meaning it.
- **Startup cost**: a few seconds per module, or a result cached per machine, keyed by the hardware and the
  Torch version — which then needs invalidation rules.
- **Noise**: a busy machine skews the timing. On the local AI server, the LLM backend decoding at the same
  time would. A cached result measured on an idle machine is one answer.

## Can the lorebook's definitions round keep the model from looking a term up?

*Cluster: lorebook · Cost: M · Gate: none; gufo running on the LAN · Filed: 2026-11-24 · See also: `raven/librarian/lorebook-porting.md` ("Where the definitions go"), `investigations/context-injects/`, grimoire's `briefs/ports-brief.md` (Open WebUI, "Observed in a live test")*

Seen once in grimoire's Open WebUI port, which inserts definitions in Raven's shape: a round of `lorebook_lookup` calls nobody made, answered by the entries, just before the user's message. In a chat that had just discussed AI ethnographies, "Use your lorebook to look up 'aria-worthy'" went to the model with the *AI ethnography* round just before it. The model made no call, and answered "I don't have a lorebook entry for "aria-worthy" — nothing came back", as if that round had been its own lookup of the term it was asked about. In a fresh chat, the same request made the call, and the lookup found *Aria-worthy design*. `flash-next` on gufo, one trial each way: the two chats differ only in that round and the exchange before it, so the cause is inferred.

Raven stores the same round in the same place, so the question is Raven's, and its answer would change the porting guide and every port together. The shape was chosen by measurement, the tool round before the question being the only one that worked across the local models tested, so a change wants measuring first, with the context-inject harness:

- **Reproduce it**: a request to look up a term, with an unrelated definitions round before it, against one without, over enough trials to tell a tendency from chance, and on more than one model.
- **Then the candidate fixes**, against the same baseline:
  - the round says it was given: a line in the assistant message, such as "Definitions for terms in the conversation:", or a line opening each answer;
  - the round placed elsewhere, before the stretch of conversation it was scanned from.
- **And whether a fix costs what the shape was chosen for**: the definitions still used, on the models where the shape was measured.

## Stock-take of the backend-specific features, for strata and gufo

*Cluster: llmclient · Cost: M · Gate: none; strata and gufo both running on the LAN · Filed: 2026-11-18 · See also: "Upgrade oobabooga and re-check Raven's ooba support", "GPU-accelerated install on any OS and GPU, without editing `pyproject.toml`"*

Raven now talks to two more OpenAI-compatible backends, [strata](https://github.com/Niko1221/Strata) and [gufo](https://github.com/gufo-org/gufo), and `detect_backend_flavor` files both under "generic", so they get none of the backend-specific handling. That handling lives in four places in `llmclient`, each currently for LM Studio or oobabooga only:

- **Model info** (`resolve_model_info`): the loaded model's id, context length and load settings, and whether several are loaded. LM Studio answers from `/api/v1/models`, oobabooga from `/v1/internal/model/info`.
- **LM Studio's parallel-slot warning** (`_warn_if_lmstudio_parallel`).
- **The `continue` flag**, oobabooga only (`backend_supports_continue`).
- **Exact token counts** from the backend: oobabooga's token-count endpoint. Everything else uses a local tokenizer (`llm_tokenizer_path`) or a character-ratio estimate.

What each new backend offers, as far as checked (gufo 0.34.0, 2026-11-18):

- **gufo** implements llama-server's status endpoints: `/tokenize` (exact counts, raw text without the chat template), `/props` (model alias, `total_slots`, per-session `n_ctx`, default sampling), `/slots` (per-session processing state), and Prometheus `/metrics`. `/v1/models` also reports `context_length` and `input_modalities`, i.e. whether images are accepted. Thinking per request is `reasoning_effort` (`none` to turn it off).
- **strata**: not checked yet. It serves OpenAI- and Anthropic-compatible APIs; what else it exposes is the first question.

So the likely shape is a llama-server flavor (detected by `/props`), which would cover gufo and plain llama.cpp servers alike, and a strata flavor if strata turns out to have its own endpoints. The parallel-slot warning has an analogue in gufo's `total_slots`, and image support could come from `input_modalities` instead of staying unknown.

**strata is to be tested too** (the maintainer, 2026-11-19): it is more widely used than gufo, which is specific to Strix Halo. Where to run it is not decided yet: install it on the local AI server, or use the copy on the work machine, where it takes nearly all of the RAM and leaves little for anything beside it.

**The llama-server flavor is wanted anyway**, for the emotion-vectors test, and is built and tested on the local AI server, where gufo runs (the maintainer, 2026-11-19).

**Sending a reasoning effort** (added 2026-11-19). Raven sends none while thinking is on, because LM Studio honours neither a request's `reasoning_effort` nor its own setting; on LM Studio the effort lives in a customized chat template (`raven.librarian.llmclient.thinking_request_fields`). Some other OpenAI-compatible backends accept it, which matters once gufo is the usual backend.
- **Where it goes**: a top-level `reasoning_effort`, which the check above found gufo takes, and/or `chat_template_kwargs`, which some backends accept (the maintainer's recollection). What gufo actually honours is to be measured, and the measurement wins over either recollection. A `chat_template_kwargs` value reaches the model's template, whose variable name depends on the model family.
- **A setting, and a GUI selector for it in Librarian**, enabled only when the backend can honour it. So the flavor has to answer that question, which LM Studio's would answer with no.

## Per-call approval for MCP tools

*Cluster: librarian-mcp · Cost: M, and the UX is the work · Gate: UX design; wanted soon after the MCP client · Filed: 2026-11-10 · See also: `briefs/librarian-extension/done/04_librarian-mcp-client-brief.md`*

**The MCP feature is not complete without this** (maintainer, 2026-11-10). A server is third-party code that
acts on the model's say-so, and the text a model reads can come from a page it fetched, so with the Internet
switch on a shell server can be steered by whoever wrote that page. LM Studio confirms each call. Raven so far
has `allowed_tools` and `disabled`, which say what may run at all and nothing about this particular call.

**An inline button beside the tool call, not a modal** (maintainer, 2026-11-10), similar to what web access
offers for a denied host (`webfetch_denied_host`, `generation_metadata`). That existing flow refuses first and
lets the user approve and reroll, which would run a shell command only on a second generation, so whether
the shape carries over as it is, or the turn should wait at the button, is the first design question.

What it touches: the wait has to pass through `perform_tool_calls` to the frontends, `minichat` needs a prompt
of its own, and a headless `agent` script has no one to ask, so it denies by default. Until this exists, the
shell and Playwright servers stay out of the configuration; the December lab demo needs neither.

## A `@tool` registry for the built-in tools

*Cluster: librarian-mcp · Cost: M · Gate: none, after the MCP client · Filed: 2026-11-10 · See also: `briefs/librarian-extension/done/04_librarian-mcp-client-brief.md` §0*

§0 of the MCP brief: declare a built-in tool's schema once, on the function, with `Annotated[T, Param(...)]`,
and generate the spec and the entrypoint table from that. Deferred from the MCP build (maintainer,
2026-11-10), which turned out not to need it. The brief was written when `llmclient.setup` hardcoded one tool;
the built-ins are hand-written tables in `llmtools` now, so its design needs updating when this is picked up.

**A spec's text is part of a sweep's identity**: `sweep.fingerprint` hashes the offered specifications in full,
so regenerating them, even to add `additionalProperties: false`, orphans the ledger of any sweep that offers
those tools. One-shot runs offer none and are not affected.

## Avatar face cels from an image edit model, by difference

*Cluster: avatar-assets · Cost: ? · Gate: try one cel first; a licence check before anything is committed · Filed: 2026-11-10*

The face cels (blush, data eyes, face shadow, sweatdrops, tears, the eye waver) are per-character, so only one character has a full set. Splitting face, hair and clothing to share face parts across characters is not ruled out, but it leans towards a Live2D clone, which is not the point of THA3, and it makes the system much less "bring your own character": each age and gender combination would need its own set (maintainer, 2026-11-10). So lowering the cost of making them per character comes first.

**The idea: edit the character's image to show the effect, and take the cel from the difference.** That needs no RGBA from the model. The compositor is alpha-over with strength scaling alpha, so per pixel and channel, with B the base, R the edit, and (α, F) the cel, R − B = α(F − B) and the composite at strength s is B + s·α(F − B) = B + s(R − B). The split into α and F drops out: every pair that reproduces the edit composites identically over this base at every strength, so the colour does not need to be known. Pick the smallest α keeping F in [0, 1] per pixel, as GIMP's "colour to alpha" does (checked numerically; not yet tried on an image).

- **Noise is the open question.** Edit models pass the image through a VAE, so untouched pixels drift, and all of it becomes faint alpha. It needs a mask (the base's alpha removes everything outside the silhouette), a threshold or light smoothing. The cels only have to work when composited, and need not look clean on their own.
- **Outside the silhouette there is no B**, so a sweatdrop hanging off the face is not covered. Rendering on two backgrounds would give α there, if the edit came out the same twice.
- **Several cels active at once.** Each is made over the clean base, and at run time one may land on another's pixels, where the identity is no longer exact. The smallest α limits it.

**Models, as of 2026-11:** Qwen-Image 2.1 has RGBA and an edit mode, and a non-commercial licence. Flux.2 Klein 9B has an edit mode and no RGBA, which this idea would not need. [Anima-RGBA](https://huggingface.co/localai0301/Anima-RGBA) has RGBA and no edit mode. A layered Qwen-Image was a research prototype with no later checkpoints.

**Licence:** the repository has to run as cloned, so committed character assets must be publishable. Read the terms of whichever model is used, on what they say about outputs, before committing any cel.

## Take pytest past 9.2.0 once its monkeypatch regression is fixed

*Cluster: dependency-holds · Cost: S · Gate: pytest 9.2.1, which reverts the regression · Filed: 2026-11-03*

pytest 9.2.0's `monkeypatch.setattr` takes the old value from the instance `__dict__`, while `unpythonic.env`
keeps its bindings in `_env`, so undo deletes the binding instead of restoring it. A finalized env raises at
teardown, a name patched twice raises, and a binding on an unfinalized env silently disappears. An exception
stops `undo` partway, which leaks the remaining patches into later tests: 5 failures and 25 errors in
`raven/visualizer/tests/`, reproduced locally.

Held back in two places: `pytest>=9.1.1,!=9.2.0` in `pyproject.toml`, and the pin in
`.github/workflows/requirements-ci.txt`. Dependabot's #51 is still open for 9.2.0.

Upstream's plan is pytest-dev/pytest#15402. For 9.2.1 they revert the cause, #14969, outright, which
restores 9.1.1's behaviour; the revert is merged on the `9.2.x` branch (#15403, 2026-11-16) and the release
is pending (checked 2026-12-07). A rework of the `#10644` fix follows on `main`, with tests pinned to "never
worse than 9.1.1" for `__getattr__` containers. When 9.2.1 is out, try it on Dependabot's PR — it should
behave as 9.1.1 does — then drop the exclusion and the comment at the pin. The later release carrying
the rework from `main` wants the same check, since that is the one that will touch `__dict__` handling again.

If upstream goes another way, the fallback is `monkeypatch.setitem` on an `env`, which round-trips correctly
under both versions (probed 2026-11-02). It means reviewing up to 77 candidate call sites in 12 test files.

## Port to dehyphen 0.6 if upstream gets fast enough

*Cluster: dehyphenation · Cost: S–M, mostly deciding what `device_string` means · Gate: upstream speed, or a decision that CPU is fast enough · Filed: 2026-11-03 · See also: "Dehyphenate a word broken mid-line, where the line break was already lost"*

`dehyphen` is capped below 0.4 in `pyproject.toml`, and nothing automatic will say when that should change:
Dependabot watches the CI list, and `dehyphen` is not on it. So check upstream (<https://github.com/pd3f/dehyphen>)
at each dependency pass. It went dormant in 2020 and came back on 2026-10-26 with four releases in two days.

What 0.6.0 changes for us:

- **It breaks the import as Raven stands.** It no longer depends on `pd3f-flair`, the only thing supplying the
  `flair` module that `raven.common.nlptools` imports directly, to set `flair.device`.
- **It runs on numpy, on the CPU only**, so `FlairScorer` has no device and `device_string` would mean nothing for
  this subsystem. This is what is holding the port back: `visualizer.importer` and `papers.pdf2bib` dehyphenate
  abstracts in bulk. Measured on 12 paragraphs of README prose, through `nlptools.dehyphenate`: 0.2 s for 0.3.4 on
  the GPU, 4.1 s for 0.3.4 on the CPU, 3.4 s for 0.6.0. The maintainer's call on 2026-11-02: 17x is not acceptable.
- **In its favour**: checkpoints go through an allowlisting unpickler, so `load_dehyphenator`'s temporary
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` could go, and `pd3f-flair` and `clean-text` leave the tree. On that one sample
  it also kept the `→` characters 0.3.4 drops (1 word-level difference from the original against 6).

Not checked: whether 0.5.0's line-end handling affects the item named in *See also*. The release looks like the
real author's (same account and repo as 2020), but there is no signature or PyPI provenance to confirm it; I read
the loader rather than auditing all of it, so review the diff before adopting it.

## Report the DPG bugs we know of upstream, together

*Cluster: dpg · Cost: M? · Gate: none · Filed: 2026-10-30 · See also: `dpg-notes.md`; `investigations/dpg-focus/focus_after_move_item_probe.py`*

`focus_item` is refused into a child window moved in front of a sibling that the first frame drew before it,
and nothing done afterwards undoes it (`dpg-notes.md`, "`focus_item` cannot focus a child window — and does
harm when asked to"). The probe reproduces it in a few dozen lines of DPG with no Raven code, which is most
of what an upstream issue needs. The maintainer considers it a bug, and chose to report it later rather than
now (2026-10-30).

Before reporting, scan `dpg-notes.md` for the other behaviours it records that are bugs rather than design —
candidates include the stale `mvKey_*` constants, the alias that does not rebind after a delete by alias, and
the segfault on context recreation — and report what we know of in one pass, each with its reproduction.
Some may be fixed upstream already, or reported by someone else; check the tracker first. The Visualizer's
workaround (its first frames draw the plot column first, at zero alpha) is the thing to retire if a fix
lands.

## A CLI message a person must see should say so to an AI agent relaying it

*Cluster: papers · Cost: S–M? · Gate: none · Filed: 2026-10-29*

Raven's CLI tools are often run by an AI agent on someone's behalf, and then what reaches the person is
whatever the agent chooses to report. A printed backstop, a warning that exists so a person notices
something, only works if it survives that relay. `raven-scopebib`'s count of earlier decisions a new run
contradicts now ends "If you are an AI agent running this for someone, tell them" (2026-10-29), at the
maintainer's suggestion.

Audit the other tools for messages of the same kind — a person's attention needed, as opposed to progress
or a count — and give each the same line, worded the same way so it reads as a convention. Likely places:
`raven-deduplicate`'s records needing a look by hand, `raven-fixbib`'s records it could not repair,
`raven-checkrefs`'s proposals to check, `raven-fillbib`'s failed lookups. A helper beside the tools'
shared printing would keep the wording in one place.

Raised during the `--decisions` work (2026-10-29).

## The bib tools write LF whatever line endings the input had

*Cluster: papers · Cost: S–M? · Gate: none · Filed: 2026-10-29*

A bibliography with CRLF line endings, as a Windows-side export or editor leaves it, comes out of
`raven-fixbib` with LF: `read_text` translates line endings on the way in, and nothing restores them on
the way out. The maintainer wants every tool that rewrites a `.bib` to keep the input's line ending type.
Nothing in `raven/papers/` passes `newline=` anywhere, so the same holds wherever a bib is read and
written back. The tools that write one: `raven-fixbib`, `raven-fillbib`, `raven-siftbib`,
`raven-deduplicate`, `raven-burstbib`, `raven-scopebib` (its stage bibs and `finish`). The converters
that write a new file (`arxiv2bib`, `pdf2bib`, `wos2bib`, `csv2bib`) have no input bib to follow, so
they keep the platform's convention.

A shared helper beside `bibtex.parse_file` (read, noting the ending; write, restoring it) would serve all
of them, and the one place this is already handled by hand, `bibtex._line_break` in the DOI and
swallowed-field repairs, would then use it too. Mixed endings in one file: pick the majority, and say so.

To go in with the next round of bib-tool polish (maintainer, 2026-10-29). Raised the morning of
2026-10-29, on the geography bib.

## Preparing a `raven-scopebib` definition file, as a manual section

*Cluster: scopebib · Cost: ? · Gate: more studies to generalize from · Filed: 2026-10-28*

The papers manual says what each part of a definition file means (*Writing a definition file*), and not how
a researcher or a team arrives at one: given a research topic and perhaps a handful of spot checks on the
corpus, what goes in it. A section, perhaps *Preparing the rules file*, should say.

Two studies so far, which reached a definition from different starting points:

- **The AOKK study** anchored on its search query, which was extensive enough to name most of what the
  search meant and so most of what it did not.
- **A health education study** (2026-10-28) anchored on a manual pass over the corpus as the Visualizer
  clustered it: someone read every record, cluster by cluster, and marked the out-of-scope ones with a
  reason. The reasons grouped into four exclusions, which became the tests. That does not scale much past
  150 records.

**In both, the researchers did not write the file.** They handed over their observations, and an LLM
agent (Claude, in a Claude Code session) extracted what they implied and wrote the definition from them,
which the researchers then reviewed. So the section may be less about writing a definition by hand than
about what observations to collect, and in what form, for one to be drafted from them.

**And the drafting step could be a tool feature**: something like `raven-scopebib draft`, taking the
researchers' notes and writing a definition for them to review. The section and the feature would answer
the same question, so they want deciding together.

Things learned along the way that the section would draw on: `run --pilot` exists to calibrate a definition
on a sample before the whole corpus; what belongs goes in `scope_notes`, where the reviewer reads it, and
how to read evidence in `hints`; and on the health education study, the first full run's check-by-hand
list is what showed where the definition said too little — 17 of its 42 rows were removals the reviewer
argued back in, against an exclusion it had not been told.

## Dehyphenate a word broken mid-line, where the line break was already lost

*Cluster: dehyphenation · Cost: M · Gate: none · Filed: 2026-10-28*

An abstract from a database export can carry `consid-erations` and `oppor-tunities` in running text: the
hyphen from a typeset line break survived and the break itself did not. `nlptools.dehyphenate` never sees
these, because the `dehyphen` package it calls only considers a hyphen that ends a line (the last word of
each line, `dehyphen/dehyphen.py`).

A pass for them would find in-line `word-word` candidates and ask the same Flair scorer whether the joined
form reads better than the hyphenated one. Getting that to work reliably is the hard part: real compounds
(`self-efficacy`, `e-learning`, `well-being`, `long-term`) must survive, so the decision cannot be tuned
against a handful of examples. Gather the candidates from every corpus on hand and check them by hand,
rather than calibrating on hand-made examples.

Seen in a SCOPUS export during the health-education clustering pass (2026-10-28), and again in the same
corpus the next day: `how-ever`, mid-line, in a third abstract.

## Stratified samples for `raven-scopebib` replicates

*Cluster: scopebib · Cost: M · Gate: a full run whose verdicts can define the strata · Filed: 2026-10-28*

A replicate's `--sample N` is a simple random draw of keys (`pipeline.load_corpus`), and `compare` reports
agreement and Cohen's kappa over it. Disagreement between runs concentrates where the judge is unsure, and
a simple random sample holds few such records, so the test-retest figure a methods section wants rests on
its smallest group.

Stratify instead on a first run's verdict × confidence (`judge.final_answers` over its ledgers; a full run
supplies them for free), oversampling the uncertain strata. `compare` then reports agreement per stratum,
and an overall figure reweighted by each stratum's share of the corpus. Kappa only overall: within a
stratum nearly every record has one verdict, and kappa there is unstable. `review.draw_control` is the
existing stratified draw in the package, proportional rather than oversampled.

Raised by Juha (2026-10-28), asking whether replicates were stratified.

## The Markdown renderer has no sub- or superscript

*Cluster: markdown-renderer · Cost: ? · Gate: the renderer overhaul, after the MCP client (2026-10-09) · Filed: 2026-10-27*

`raven/vendor/DearPyGui_Markdown/parser.py` maps inline HTML tags to text attributes in `handle_starttag`,
and has cases for `b`/`strong`, `i`/`em`, `u`, `s`/`del` and the rest, but none for `sub` or `sup`, so a
`<sub>` passed through by mistletoe shows as the raw tag. Sub- and superscripts matter for chemistry and
mathematics in abstracts (H₂O, ¹³C, x²).

Until then the import pipeline writes them as Unicode characters where every character of the script has
one, and in LaTeX's notation otherwise (`M_{age}`), which reads acceptably as plain text; see
`raven.common.utils.unicodize_basic_markup`. With the renderer able to draw them, the fallback could become
`<sub>`/`<sup>` instead. Drawing one needs a smaller face and a baseline offset, which is why the cost is
not obviously small.

Raised during the `raven-fillbib` work (2026-10-27).

## Visualizer: quality flags, "[offtopic?]" and "[incoherent?]" on a cluster, "weak fit" on a record

*Cluster: visualizer-highdim-labels · Cost: S importer, ? GUI · Gate: the high-D labels; possibly built with them (see that brief's scope guard) · Filed: 2026-10-23 · See also: `investigations/highdim-clustering/README.md`, *Looking for a size-free cohesion rule**

Two warning labels beside a cluster's label in the GUI, from two kinds of evidence, sharing the GUI side.

**"[offtopic?]"**, from cohesion.

A cluster whose cohesion (mean pairwise cosine among its members) is below the corpus's mean pairwise
cosine has members less alike than two records picked at random. At cut 100, the large clusters of that
kind turned out to be off-topic groups: arXiv AI's junk drawer (wormholes, the Oort cloud, category theory)
and hydrogen's search false positives (hydrogen *peroxide* production in biology). As a discard rule this
lost, since such a group is better kept as one cluster a reviewer can select and exclude in one go. As a
*flag* it needs no knob: the importer computes it per cluster and records it in the dataset, and the GUI
shows *"[offtopic?]"* beside the cluster's label.

**A second source: the LLM that keywords the cluster** (maintainer, 2026-11-26). It reads every cluster
already, so the same call could say whether the cluster fits the corpus. The example: ECCOMAS's cluster 52,
six medical papers (anaesthesia, pulmonary fibrosis, cataract surgery) in an engineering conference's corpus.
This changes the keyword prompt and the stored dataset, so it is a design step of its own.

- **Check it across all corpora before relying on it.** Only two flagged clusters have been read. On the
  crowded corpora (AOKK, the education pair) the background sits close to the cohesion floor and flags more,
  so it may need a margin there.

**And report the number itself, per cluster, not only the flag** (maintainer, 2026-10-28). On the health
education corpus the 2D map showed one cluster as by far the most scattered, which read as "no real theme";
in the embedding space it was the most distinct of them all — the widest margin between its cohesion and
that of its nearest neighbouring cluster, the highest silhouette, and four in five of each member's nearest
neighbours inside it, though not the highest cohesion outright — and what bound it was
the umbrella topic with the subject missing. The map cannot show this: the projection does not keep cluster
sizes or densities. So the import summary, and the info panel's cluster header, should give each cluster's
cohesion beside the corpus's own (its mean pairwise cosine), with the margin to the nearest other cluster
if that is cheap. The numbers are computed per cluster already for the flag, so this is presentation.
- **Same territory: view filters for outliers.** The Visualizer can select all outliers, but has no view
  filter for them; showing or hiding a flagged cluster is the same kind of control.

**"[incoherent?]"**, from the LLM. Cohesion is about geometry, and it passed a cluster a reader calls
mixed: in biology at cut 18, cluster #0 (8 records) holds sustainability and research gaps together, at a
cohesion exactly on the floor (`investigations/highdim-clustering/small_corpora.py`'s dump). An LLM reading
the titles can say what the number cannot. Two ways to ask, and the choice is a measurement:

- **In the keyword-extraction prompt**: no extra calls, which matters on import time, but it changes a prompt
  whose output was tuned, so keyword quality must be re-checked against the current prompt
  (`keyword_count_probe.py` is the instrument for that).
- **As a second call per cluster**, if the first costs too much keyword quality: about a hundred more calls
  on a large corpus, batched like the keyword pass.

Prefer the first if it holds up (maintainer, 2026-10-23). The maintainer expects it to, from reading
Qwen's thinking traces: the current prompt implicitly assumes one overarching topic, and a low-cohesion
cluster confuses the model, so a prompt that explicitly allows a cluster with more than one main topic
should cut the overthinking as well as yield the flag. That makes **thinking length on the low-cohesion
clusters** a second thing to measure besides keyword quality: shorter there, unchanged on the coherent
ones, is the prediction. Read a few of the traces as well as counting them; `raven.librarian.agent`
returns them with each turn. **Caveat, measured 2026-10-23**: thinking length also rises when the model
chooses to walk the list entry by entry, which it did on two of six 60-entry runs on hydrogen
(`investigations/highdim-clustering/README.md`, *How many entries describe a large cluster*), so it is not
a clean confusion signal.

**"Weak fit" on a record**, from its mean cosine to the other members of its cluster. Wanted for
eyeballing a dataset in the Visualizer (maintainer, 2026-10-23). Reading biology's clusters at cut 18, the
records the maintainer doubted from their titles were their cluster's weakest member by this measure in
#5, #8 and #9, and the second weakest in #14. Of those four, one was misplaced (#5's bioenergy summer
institute among biomimicry papers), and three were loose fits whose link only the abstract shows. So the
marker points at records worth opening rather than at records that are wrong.

- **The LLM notices misfits, sometimes**: it named a glioma cell-culture paper in hydrogen's biohydrogen
  cluster as misclustered in two of three 60-entry runs, unprompted, and in none of three 200-entry runs
  (2026-10-23). **So the prompt must ask for misfits explicitly** (maintainer): an unrequested flag cannot be
  relied on, and Qwen thinks longer when what it sees does not match what the task led it to expect. That
  gives a semantic second opinion beside the cosine, for the sampled entries.
- **Relative within the cluster, not an absolute threshold**: the values ran 0.57–0.70 across clusters,
  so a fixed cut would mark whole clusters. The lowest member, or a margin below the cluster's own
  median, are the first two candidates; neither has been measured.
- **Records come in loose pairs too**: #14's two weakest were the two papers on evaluating ESD
  activities, a second thread in a curriculum cluster.
- **And an affordance to act on it** (maintainer, 2026-10-23): exclude the weak fits, and hand-mark
  individual records in or out, persisted with the dataset. The marks are record tags in brief 13's sense
  (`briefs/13_corpus-scopes-and-unified-db-brief.md` §1), and persisting them waits on the dataset format
  leaving `.pickle`.
  - **This wants a UX design, not just a mark** (maintainer, 2026-10-23), because "out" means two things.
    A record that is noise, like arXiv AI's junk drawer, should be dropped, and a mark does that. A record
    that belongs to another theme should be moved, and a mark loses it from the review instead.
  - **An idea for the second case, not yet a decision**: what the reviewer moves is the record's place in
    the review, not on the map. The review's themes as tags (brief 13 §1), shown in colour over the map,
    with the record staying where the embedding puts it. The published biology and geography groupings
    are exactly such a layer: the clusterer's output, checked and edited by hand. A record tagged with a
    theme whose region it is not in is then visible as such, which is information in itself (biology's
    cluster #1, where four papers about SDGs were grouped by teaching method).
  - **Declined: moving a record to the cluster the user thinks it belongs in.** The map is a map, and a
    cluster is a region of it; reassigning by hand would be deciding that Switzerland belongs to Asia
    (maintainer, 2026-10-23). The record stays where the embedding puts it.

Raised while settling the cohesion floor's size question, and while reading the biology clusters
(2026-10-23).

## Drop the held records the AOKK team's manual check rejected

*Cluster: papers · Cost: ? · Gate: the team's marked sheet, expected the week of 2026-10-19 · Filed: 2026-10-09*

The AOKK team is checking the `held-for-review` records by hand, marking up the `.xlsx` we sent them
(`held-for-review_tarkastetut.xlsx` in the shared folder; still in progress on 2026-10-09). Once it is in,
the records they rejected come out of the `.bib` — and so may any other held records we have reason to drop
(maintainer, 2026-10-09).

To spec before building: whether it takes the marked spreadsheet, a list of IDs, or a mix of the two.
`tabular.read_table` already reads the sheet. A promising starting point (maintainer): one more criterion
for `raven-siftbib`, which already removes records on named criteria with an audit TSV, rather than a new
tool. How well its structure takes a criterion read from a file is not yet checked.

## Librarian's window vanished mid-session at Yrityspäivä, with no request to close

*Cluster: abnormal-exit · Cost: ? · Gate: the next occurrence, with `--log` on · Filed: 2026-10-09 · See also: `investigations/dpg-exit-callback/`*

On 2026-10-08, at the event, Librarian's window disappeared while the maintainer was using it; nobody asked it
to close. Logging was off, so the evidence is a few lines copied from the terminal: an AI turn's `on_done`
raising in `restore_scroll_after_swap`, because `split_frame` found no render loop, followed a millisecond
later by `stop_tts: clearing TTS playback queue`.

- **The render loop had ended by the normal path, not by a crash.** No core dump on the machine, and the
  app was running its own teardown: that `stop_tts` came from the loop's `finally`. (Not from the exit
  callback, as first read: DPG runs that only at the start of `destroy_context`, measured 2026-10-09.)
- **So what ended it was one of** an exception escaping the render loop (logged as `Unhandled exception in
  render loop`, above the captured lines), a quit signal (logged by `quitsignal`), or a close request from the
  window manager. Every GUI app now logs the last case too (`guiutils.log_render_loop_stopped`), so with
  `--log` the next occurrence names its path.
- **The `on_done` traceback is a consequence, not the cause**: the turn finished as the app was going away.
  It is still an ERROR with a traceback at an ordinary shutdown that happens mid-reply. `required=False` on
  that wait would make it a warning, and is kept as `required=True` for now: it may cause scroll glitches
  in normal use, so it wants testing before it changes (maintainer, 2026-10-09).

The machine was rebooted afterwards, so the terminal's scrollback is gone. The same day brought another
sighting of the subtitle glyph drop, recorded in "The Markdown renderer drops text".

## Shutdown: what the shared two-phase helper does not yet reach

*Cluster: abnormal-exit · Cost: S–M · Gate: none · Filed: 2026-06-04 · See also: `guiutils.shutdown`, `investigations/dpg-exit-callback/`*

**`abnormal-exit` still wants writing up as a brief** (agreed 2026-09-03): nothing between "the app decided to
exit" and "the process is gone" was anybody's responsibility, so each way of dying was found and filed
separately.

Since 2026-10-09 every GUI app shuts down through `guiutils.shutdown(cancel_tasks=..., release=...)`, called
from the render loop's `finally`: it sets `guiutils.is_shutting_down()`, runs the app's cancel phase (signal,
never wait) and release phase (wait, destroy file dialogs, clear the animator), then `guiutils.teardown()`.
No app uses a DPG exit callback: DPG runs one only at the start of `destroy_context`, after all of that. The
file dialog's ticker and `filedrop`'s worker check the flag instead of `dpg.is_dearpygui_running()`, which
segfaults once the context is gone (a Cherrypick core dump on 2026-08-21 put the crash there).

What is still open: **an audit of each app's DPG-touching threads against its cancel phase.** The
conversion moved the shapes, not the contents: each app cancels what it cancelled before. The pose editor's one
`split_frame` site was never audited. (`filedrop`'s worker and the Markdown workers are stopped and joined by
`guiutils.teardown`; the chat view's build checks `gui_updates_safe` per message.)

Rules for any thread that calls DPG, learned in Librarian's 2026-06-04 conversion: check the flag (or
`gui_updates_safe`) at the GUI-mutating operation itself, not only when the task starts, since a debounced
task can be submitted after the cancel phase ran; and skip `split_frame` once cancelled, which is unsafe
after the loop has stopped (`DPGAvatarRenderer._split_frame_unless_stopping`).

## A search for a document's ID or filename finds nothing

*Cluster: librarian-rag · Cost: M, then M–L · Gate: none; scheduled for Friday 2026-10-09 · Filed: 2026-10-07*

Seen live (maintainer, 2026-10-07): asked to retrieve a whole document by its ID — one of the filenames in
the documents folder — the 9B Qwen passed the ID to `search_documents` rather than to `fetch_document`. The
search matched nothing, and the model was left with an empty result and no hint why. Arguably a bug
whatever the model: a document's name is something a search should find.

**The 27B does the same** (retested the same evening, `qwen3.8-27b@q4_k_xl`, on the arXiv fulltext
corpus): two `search_documents` calls, for `1504.06320` and `1504.06320v4`, and no `fetch_document`. Each
returned **50 matches**, the semantic half always finding something nearby, so the model got fifty
unrelated chunks with nothing to say the paper it named was not among them. Worse than an empty result.

**The files carry the arXiv version in their names**, `1504.06320v4.pdf`, which the fix below has to allow
for. `resolve_document_id` matches a name with or without its extension, so `1504.06320v4` resolves and the
bare `1504.06320` — the form the model tried first — does not. Whether a trailing version becomes a general
rule of the matching or something the papers side supplies is a design question: `hybridir` is generic,
and the version suffix is an arXiv convention (`raven.papers.identifiers.strip_version` already parses it).

Two callers query the retriever — `llmtools.search_documents` and `scaffold`'s automatic search, whose query
the model also writes now — so a fix in one of them alone would leave the other asymmetric. Decided
(maintainer, 2026-10-07), in this order:

1. **Short term: `HybridIR.query` puts a document named by the query first.** If the whole query resolves to
   a document ID, loosely as `fetch_document` resolves one (the extension or the leading directories may be
   dropped), that document's opening span is the top result. The matching moves from
   `llmtools.resolve_document_id` into `hybridir` as a retriever method, documents being the retriever's
   concept; `fetch_document` and both search paths then share it. Foundation code, so held to its bar.
2. **Long term: filenames are indexed as searchable text**, so that `smith 2024` finds `smith_2024.pdf` by
   its keywords partway through a longer query. A change to what is indexed, and a `TOKENIZER_VERSION` bump,
   which re-tokenizes every store on its next commit.

A third option was weighed and not taken: a shared helper in `llmtools` wrapping the retriever for both
callers. Cheaper than 1, but it leaves the capability outside the class that owns documents.

**The matching, proposed** (2026-10-07; the maintainer agreed the order and asked for it written here). The
filenames are the user's, so the rules have to be general — the arXiv version suffix is one case of them,
not a special case. In order:

1. **Exact** — the ID as stored.
2. **Without the extension** — what `resolve_document_id` already does, along with dropping leading
   directories.
3. **A prefix at a boundary** — the name *starts with* the query, and the character after it differs in
   kind from the one before: digit then letter, or a separator (`_`, `-`, `.`, space). So `1504.06320`
   matches `1504.06320v4.pdf` and `smith_2024` matches `smith_2024_revised.pdf`, but `1504.06320` does
   **not** match `1504.063201.pdf`. Several matches are reported as ambiguous, as now.
4. **Fuzzy similarity: suggestions only, never a resolution.** Edit distance cannot tell a version suffix
   from a different identifier — `1504.06320` and `1504.06321` are one character apart and two papers — so
   it resolves confidently to the wrong document. As a suggestion it costs nothing when wrong, the model
   still having to choose.

**Where each rule applies — one search tool, not a name-search tool.** The bug *is* a model choosing the
wrong tool, and a third document tool adds a choice of the same kind.

- **`fetch_document` resolves by rules 1–3**, and on failure offers rule 4's suggestions: a fetch is
  unambiguously a request by name, so suggestions there can only help. *Agreed* (maintainer).
- **The search puts a document first only when the *whole* query resolves by rules 1–3**, labelled as a name
  match with a pointer to `fetch_document`; the content results follow. A query that is a filename is a
  lookup, so leading with it is safe. *Agreed in principle* (maintainer): it may be what the model needs,
  and there may be complications nobody has thought of yet, so watch for them while building it.
- **Rule 4 never enters a search.** A fuzzy name hit says nothing about whether the user wanted that file,
  and ranked against content matches it is noise. *Agreed* (maintainer).
- **Open for Friday, with no candidate answer yet**: rule 3 on a generic word — `survey` against
  `survey_2023.pdf` and `survey_methods.pdf`. Whether such a query leads with name matches, or only when
  exactly one name matches, or something else, is a call to make against the file names of a real corpus.

## Bring `prompts/interaction.md` up to date

*Cluster: prompts · Cost: S · Gate: the maintainer's wording · Filed: 2026-10-07*

The card's standing text is now where the grounding and conversational reminders live (0.2.10), but they
sit among bullets carried over unrevised from the 2024 system prompt (maintainer, 2026-10-07). The most
visibly dated is the knowledge-cutoff line, which says the cutoff is "most likely within the year 2024".
Read it through as a whole: which bullets still describe the system, which a current model needs, and
whether the order still makes sense with the reminders in it.

## Retest DOCUMENTS' stages on the model's own document search

*Cluster: librarian-indicators · Cost: S · Gate: a live session with the maintainer · Filed: 2026-10-07 · See also: `briefs/done/yrityspaiva/README.md`, 2026-10-05*

DOCUMENTS' progress stages were checked live on 2026-10-05, each stage slowed to 1.5 s through `--repl`,
and the automatic search stepped through them and ended on *Done*. The model's own `search_documents` call
was never reached, the automatic search having answered first. Auto-search can now be switched off
(`Alt+A`), so the same check can reach the tool path. The loose document-ID match (an ID missing its
extension) has not met a live case yet either; watch for it on the same occasion.

## Run the query request's tool call as the turn's first round

*Cluster: librarian-rag · Cost: M · Gate: tentative · Filed: 2026-10-07*

The automatic search asks the model for a query by offering `search_documents`. When the model reaches for
another tool instead — `fetch_document` on a follow-up naming a paper already listed — that means no
search, and the call is discarded. Running it as the reply's first round instead would save a model call.
Only worth it with Thinking off, where the reply's first round is just as unthought and would repeat the
same call; with Thinking on, re-asking lets that round think (maintainer, 2026-10-05).

## What `system.md` should say for the batch tools

*Cluster: prompts · Cost: S · Gate: a decision by the maintainer, tentative · Filed: 2026-10-07*

`raven-pdf2bib` and the Visualizer's importer get `prompts/system.md` and nothing else: no character card,
so no `interaction.md` and none of its grounding instruction. That instruction might help them. A separate
decision from the one that moved it into `interaction.md` (maintainer, 2026-10-05).

## Rounds within a turn may miss the backend's cache

*Cluster: prefill · Cost: ? · Gate: a measurement · Filed: 2026-10-07 · See also: `investigations/prefill-by-model/`*

Between turns the cache now holds (fixed 2026-10-05: the prefill ends at the last user message). Within a
turn, one live round after a tool call looked like it reprocessed more than it should. Not measured; the
candidate and the probe to measure it with are in `investigations/prefill-by-model/`.

## What Qwen 3.8's chat template does with the last turn

*Cluster: prefill · Cost: ? · Gate: none · Filed: 2026-10-07 · See also: "Rounds within a turn may miss the backend's cache"*

The 2026-10-05 cache fix works because the backend's cache stays warm when the prompt ends on a user
message and is lost completely otherwise; the template renders the AI's last reply differently once
something follows it. Read the template to see exactly what its special handling of the last turn does,
so that the fix rests on the mechanism rather than on the observation (maintainer, 2026-10-06). Likely the
same reading answers the item on rounds within a turn.

## Reconnect a client to its avatar after the server forgot it

*Cluster: avatar-sessions · Cost: ? · Gate: tentative · Filed: 2026-10-07*

The avatar heartbeat (0.2.10) unloads an avatar whose client stopped checking in, keyed on instance IDs.
The heartbeat's reply carries an `unknown` list, the instance IDs the server no longer holds, which is the
hook for a client to reload its avatar and carry on instead of failing. Not built.

## Move the torch trio to CUDA 13 (`cu130`), and with it to torch 2.14

*Cluster: dependencies · Cost: M · Gate: before the lab installation, after 0.2.10 · Filed: 2026-10-01 · See also: "GPU-accelerated install on any OS and GPU, without editing `pyproject.toml`", "Replace `torchaudio.functional.resample`, and drop torchaudio", `briefs/design/lab-assistant-hci-sketch.md`*

**The trigger is the lab installation planned for later this autumn**, after 0.2.10 and gated on features rather than a date (maintainer, 2026-10-01; what it needs is in `briefs/design/lab-assistant-hci-sketch.md`). That machine
is built from zero and will have CUDA 13 at least, so doing this first means it installs on the stack it
will stay on, instead of starting on `cu128` and being migrated afterwards.

The `torch==2.11.0` pin has had no reason since torchaudio turned out to be forward-compatible (measured
2026-10-01, see that item), but **a torch bump is a CUDA bump**: PyTorch's `cu128` index stops at torch 2.11,
with nothing for 2.12–2.14. Checked 2026-10-01 for the trio torch 2.14.1 / torchvision 0.29.1 / torchaudio
2.11.0: all three exist on `cu126` and `cu130`; `cu132` lacks torchaudio 2.11; `cu128` and `cu129` lack torch.

**Decided: `cu130`** (maintainer, 2026-10-01). `cu126` would be the cheap route — no change to the `[cuda]`
extra or the driver floor — but it steps back down the CUDA 12 line to buy one torch version, and CUDA 12.6
builds very likely lack Blackwell (`sm_120`) kernels, which would drop RTX 50-series users (unverified; check
with `torch.cuda.get_arch_list()` if the question ever reopens).

What the move involves:
- **The trio**: the three pins in `pyproject.toml`, and the `pytorch-gpu` source pointed at
  `cu130`. Its comment and the pins' comment both describe the CUDA 12.8 build set.
- **The `[cuda]` extra**, which is CUDA 12 throughout: `cupy-cuda12x` → `cupy-cuda13x`, every `nvidia-*-cu12`
  to its `-cu13` counterpart, and a check that the `tensorrt` it pulls in matches. The header comment says
  "configured for CUDA 12.x".
- **The README's CUDA section**: the wheels-run-on-both-stacks paragraph, and the driver floor rising from
  about R570 to R580+. Plus a CHANGELOG entry, since this is the line users will hit.
- **Re-lock, the full local suite, and `env.sh`** — which adds the nvidia `lib/` directories by glob, so it
  should follow, but confirm that spaCy's `require_gpu()` still finds cupy.
- **Both development machines, on GPU.** Both already run driver 580 and report CUDA 13.0 (checked
  2026-10-01), so neither needs a driver upgrade first.

Much of this is what "GPU-accelerated install on any OS and GPU, without editing `pyproject.toml`" wants anyway; doing it may settle that item's CUDA half, on Linux and Windows.

## `huggingface-hub` 2.x: waiting on upstream caps, our side already audited

*Cluster: dependencies · Cost: S · Gate: transformers, sentence-transformers and tokenizers allowing hub 2.x · Filed: 2026-09-30*

`huggingface-hub` 2.0.0 is out (2026-09-24), and the lock stays on 1.x because three packages in the tree
cap it `<2.0` in their latest releases, checked 2026-09-30: `transformers` 5.17.0, `sentence-transformers`
6.1.0, `tokenizers` 0.23.2. `transformers`' `main` already says `<3.0`, so it lifts with their next release;
the other two have to follow.

**Raven's own exposure was checked against the v2.0.0 release notes, and is nil.** Our only direct use is
`raven/common/hfutil.py` — `snapshot_download` and four exception classes from `huggingface_hub.errors`. What
2.0 breaks is the HTTP stack (`httpx` → `httpx2`, which matters to code catching transport exceptions or
installing a client factory) and the APIs deprecated in 1.x, none of which we touch; the removed
`huggingface-cli` appears nowhere in the repo. So the bump should be the ordinary dependency loop, with no
porting — re-check `hfutil.py` against the migration guide if it has grown since.

**Nothing will announce it.** Dependabot watches only `requirements-ci.txt`, where `huggingface-hub` is not
pinned, so the first sign will be a `pdm update` resolving to 2.x and `scripts/check_dependency_versions.py`
then reporting the floor behind. **Delete this item in the same change that takes the bump.**

## Help cards: say what each app accepts by drag-and-drop

*Cluster: discoverability · Cost: S, and a look at each card, which is fixed-height · Gate: none · Filed: 2026-08-13, reshaped 2026-09-30*

OS file drag-and-drop works in all six GUI apps and the manuals document it (the root `README.md`'s
*Dragging files in*), but nothing in the apps says so. **A line on each app's help card is the cue**
(maintainer, 2026-09-30), accurate per app: each `filedrop.install` carries its own `DropRule` list, so a
generic "drop files here" would be wrong about most of them.

**An overlay would be nicer and is blocked**: the whole window tinting to a glowing shade with "drop files
here" (or "drop a folder here"), worded for what the app accepts. `filedrop` rides on GLFW's
`glfwSetDropCallback`, which fires only on release — no drag-enter, drag-over or drag-leave — so nothing
can react while a drag hovers. Going under GLFW means each platform's own protocol (XDND on X11,
`IDropTarget` on Windows, `draggingEntered:` on macOS), which is the per-platform code `filedrop` exists to
avoid. Not checked: whether upstream GLFW has gained drag-enter events, which would make it cheap.

## Brief: block-level Markdown in the chat view

*Cluster: markdown-renderer · Cost: ~M · Gate: the renderer overhaul, after the MCP client (2026-10-09) · Filed: 2026-09-30 · See also: `briefs/markdown-block-rendering-brief.md`*

Fenced code, multi-line lists, paragraph gaps and later tables, by removing the per-line splitter. Steps 1,
5 and 6 done. The rest of the `markdown-renderer` cluster in this file wants folding into it, or into a
second brief — the cluster was asked to become one on 2026-08-20, and this brief covers only part of it.

## Brief: ligature repair

*Cluster: document-ingestion · Cost: ~S for the recommended half · Gate: none · Filed: 2026-09-30 · See also: `briefs/ligature-repair-brief.md`*

Rebuild the `fi`/`fl`/`ff` ligatures PDF extraction lost. The recommendation is the `raven-fixbib` half
only; its details are also under "Ligature mojibake in PDF-extracted text" below.

## Brief: spreadsheets in the docs DB and attachments

*Cluster: document-ingestion · Cost: ~S–M · Gate: none · Filed: 2026-09-30 · See also: `briefs/spreadsheet-ingestion-brief.md`*

`.xlsx` and `.ods` as Markdown tables, one per detected region. Designed, not started; also listed as
"Spreadsheets in the docs DB and attachments" below.

## Sketch to write: containing the OpenAI wire shape

*Cluster: llm-backends · Cost: ~S to write · Gate: none · Filed: 2026-08-27, moved here from `TODO.md` 2026-09-30*

`llmclient` both speaks the protocol and defines the shape everything else stores, so the wire format has
become Raven's internal format by default rather than by decision. Wanted *before* the autumn work rather
than during it (Juha, 2026-08-27, "written or forgotten"); `briefs/design/` is its home.

## Brief: the corpus filter

*Cluster: corpus-pipeline · Cost: ~L, plus a day or two of unattended GPU time · Gate: none — `next`; the per-document pass it is built on landed 2026-10-21 · Filed: 2026-09-30 · See also: `briefs/corpus-filter-brief.md`*

Generalize the AOKK scope-classification prototype into a `raven.papers` tool that flags a `.bib`'s
off-topic records, with reasons, for human review. Seven questions to settle, some decided 2026-09-30.
**The AOKK methodology numbers wait on this.**

## Brief 11: the Visualizer importer rework

*Cluster: corpus-pipeline · Cost: item 5 is 1–2 days; the whole ~L · Gate: none for item 5; item 1 waits on checking the Nomic lineup · Filed: 2026-09-30 · See also: `briefs/11_visualizer-importer-rework-brief.md`*

After Yrityspäivä, and near-term. **Item 5 first**: cluster once, in high-D, specified and measured in
`investigations/highdim-clustering/`, with the clustering stage's tests. Then item 1, the Nomic migration
(v1.5, decided 2026-09-30, unless something now offers both), and item 4, Procrustes alignment.

## Brief 12: the derived artifact store

*Cluster: corpus-pipeline · Cost: ~L · Gate: the brief-13 drydock, its open questions O1–O6 settled in the drydock's design session · Filed: 2026-09-30 · Updated: 2026-10-06 · See also: `briefs/12_derived-artifact-store-brief.md`*

One key shape and one regeneration mechanism for everything computed from a source — extracted text, OCR,
thumbnails, embeddings — in a chat store and a document-DB store. Goes with the brief-13 drydock, as the
handling of what goes into the unified database (maintainer, 2026-10-06); an architecture cleanup that keeps
Raven maintainable and extensible. Several items here are waiting on it, the synchronous
HEAD-change extraction among them.

## Brief 13: corpus scopes and the unified document DB

*Cluster: corpus-pipeline · Cost: ~L, and it expands to fill its schedule · Gate: a design session to scope v1 · Filed: 2026-09-30 · See also: `briefs/13_corpus-scopes-and-unified-db-brief.md`*

Scopes as tags, one document DB behind both apps, a corpus table of contents for the model, retiring the
automatic search. A rough draft; needed this year. Gates the keyword pools' dataset dialog and the
Visualizer importer reading the document DB.

## Brief: surviving Raven-server going away, or not being there yet

*Cluster: server-availability · Cost: ~M–L · Gate: none · Filed: 2026-09-30 · See also: `briefs/raven-server-availability-brief.md`*

Error handling at the 37 unguarded server call sites; Librarian booting before the server is up; the
Visualizer surviving the server going mid-session. Groundwork landed 2026-09-07. Item 2 gates server
autostart.

## Brief: server autostart

*Cluster: server-availability · Cost: ~M · Gate: server availability's item 2 · Filed: 2026-09-30 · See also: `briefs/server-autostart-brief.md`*

An app starts Raven-server when none answers, and a server so started exits when idle. Direction and
policies decided 2026-09-28; not before Yrityspäivä. Reads together with brief 13's *Where the database
lives*.

## Brief: the librarian-extension sprint — MCP client, lorebook, Hindsight

*Cluster: librarian-extension · Cost: ~L as a set · Gate: 06's steps 1–3 before 04; 05 before 06's ranking · Filed: 2026-09-30 · See also: `briefs/librarian-extension/README.md`*

Briefs 04 (external MCP tools beside the built-ins), 05 (a lorebook, on a new context assembler) and 06
(stand up Hindsight, then integrate it). To be scheduled this autumn. 06's first three steps touch no Raven
code, which is what breaks the gate between 04 and 06.

## Brief: FileDialog navigation history

*Cluster: filedialog · Cost: ~M · Gate: a one-minute probe of whether mouse X1/X2 reach DPG · Filed: 2026-09-30 · See also: `briefs/filedialog-navigation-history-brief.md`*

Back and Forward through where the dialog has been, remembered per dialog, and a toolbar for up, back,
forward and the default path. Designed, not started; `raven.common.navhistory` already exists.

## Brief: keyword pools and a dataset keyword dialog

*Cluster: visualizer · Cost: ~S per piece for the first three; the dialog ~M · Gate: brief 13, for the dialog only · Filed: 2026-09-30 · See also: `briefs/visualizer-keyword-pools-brief.md`*

Rank each cluster's keywords by how distinctive they are, guard the keyword parser against prose replies,
extract 15, and add a dialog for the corpus-common keywords. The first three need nothing from brief 13 — a
reading of the brief, whose own gate names only the dialog.

## Brief: image shapes in the xdot widget

*Cluster: xdot · Cost: ~M; the image store about half a day, the parser branch S · Gate: none · Filed: 2026-09-30 · See also: `briefs/xdot-image-shapes-brief.md`*

GraphViz `image=` nodes drawn by `XDotWidget`. Mip selection landed 2026-09-07; the widget's image store
and the parser's `I` branch remain.

## Sketch: interrogating a selection

*Cluster: corpus-pipeline · Cost: ~L · Gate: a design session; builds on brief 13 and on `raven.librarian.sweep` · Filed: 2026-09-30 · See also: `briefs/design/corpus-interrogation-sketch.md`*

What Raven is for: map a large corpus, select, run a first-pass reviewer over the selection, and get
keywords back onto the map. A discussion sketch, which also holds lifting the importer's `summarize` onto
`raven.librarian.sweep` as its map stage.

## Sketch: how Raven's parts talk to each other

*Cluster: constellation · Cost: ? · Gate: a design session · Filed: 2026-09-30 · See also: `briefs/design/constellation-architecture-sketch.md`*

The server as a switchboard for uploads and messages between apps, with clients pulling. Five open
questions; brief 13's *Where the database lives* and brief 04's §6 bear on two of them. Gates phone upload.

## Sketch: the avatar as the interface

*Cluster: constellation · Cost: ~L · Gate: a design session; the constellation sketch, for upload · Filed: 2026-09-30 · See also: `briefs/design/lab-assistant-hci-sketch.md`*

An avatar-only mode for someone across the room: ambient notifications, QR codes for upload, speakable
errors. A discussion sketch with five open questions. The lab installation (after 0.2.10) waits on its
avatar-only toggle and file-object polish; the sketch's status line lists what else it needs.

## Sketch: what an ingestible document is

*Cluster: document-ingestion · Cost: ? · Gate: none for its briefs 1–3; see the sketch for the rest · Filed: 2026-10-01 · See also: `briefs/design/document-ingestion-sketch.md`*

The `document-ingestion` cluster as one picture — spreadsheets, SVG, self-contained HTML, page-anchored text,
page images, text out of images, images as DB documents — split into seven briefs sized to close.

## Sketch: installing and starting Raven without a terminal ritual

*Cluster: dependencies · Cost: ? · Gate: three probes first (uv's torch backend choice, `lms` headless, LM Studio at login) · Filed: 2026-10-01 · See also: `briefs/design/install-and-first-run-sketch.md`, `briefs/server-autostart-brief.md`*

One install command, then launchers — one per app, and one for Raven-server alone in a terminal, for
background import processing — with the server and the LLM backend starting themselves. Gathers the
autostart brief, the PyPI items and the GPU install item into one picture.

## Sketch: offline and remote processing at import

*Cluster: corpus-pipeline · Cost: ~L · Gate: a design session; lands with brief 13 · Filed: 2026-10-01 · See also: `briefs/design/offline-and-remote-processing-sketch.md`*

Expensive per-document work (the summary mipmap chain first) at import time, offline on Raven-server or
remotely on cloud services and batch queues; several backends at once; public and private import
directories, with a router that keeps anything private local. Four open questions.

## Report `bibtexparser`'s writer dropping split names, with a patch

*Cluster: papers · Cost: S to report, ? to land · Gate: none · Filed: 2026-08-28, moved here 2026-09-30 · See also: `briefs/done/bibliography-dedup-brief.md`*

`bibtexparser.write_string` renders a value it does not recognize with `repr()`, so a library read through
the name-splitting middleware comes back out carrying `author = {[NameParts(first=['Jane'], ...)]}` — valid
BibTeX with every author gone, and nothing logged. `raven.papers.bibtex.write_string` works around it and
a test pins the workaround.

The maintainers are responsive (Juha's read), so this wants a minimal reproduction and a PR rather than a
permanent local workaround. Two fixes to offer: raise on a value the writer cannot serialize, or apply the
inverse middleware automatically. The first is the smaller ask and fixes the silence, which is the actual
harm. Once it lands upstream, the local workaround can go.

## A `discard()` hook, so a dropped animation cannot orphan its registry entry

*Cluster: ? · Cost: S · Gate: none — belt-and-braces, revisit if the shape recurs · Filed: 2026-09-10 · See also: the root cause, fixed the same day, in `Animator.render_frame`*

`WidgetFlash` keeps a class-level registry of which flash owns which widget, written when a flash reifies
and cleared **only** by `finish`. So any path that removes an animation from the animator without finishing
it leaves an entry behind — and for a flash that is not a lost animation but a permanent, visible fault: the
widget keeps the colour it was mid-fade on, and every later flash on it takes the de-duplication branch and
declines to run, so the affordance never works again.

The way that happened is fixed — `Animator.render_frame` walked its live list while `cancel` mutated it, so
whichever animation sat after the removed one was skipped. What is not fixed is the *asymmetry* that made a
skip so expensive: the registry outlives the registration, and nothing reconciles them.

Proposal: a `discard()` on `Animation`, no-op by default, called wherever the animator drops an animation
without finishing it. `WidgetFlash` overrides it to clear its `instances` entry and its `reified` flag and
**touch no widgets** — which is what makes it safe on exactly the path that exists because `finish` is the
method most likely to touch widgets that have just turned out to be gone. A future drop would then cost one
missed flash rather than a dead widget.

Low priority: the cause is gone, and the root `conftest.py` now fails any test module that finishes with a
registry entry the animator is not rendering, so a reintroduction is caught in tests rather than in the GUI.

Discovered while diagnosing four permanently-highlighted chat messages (2026-09-10).

## A better emotion classifier for the avatar, judged at reading speed

*Cluster: avatar · Cost: M · Gate: none · Filed: 2026-09-15 · See also: `raven.server.config.classification_model`*

The avatar's expression comes from `joeddav/distilbert-base-uncased-go-emotions-student`, which is several
years old, and it misreads things a reader would not: a reply discussing capability *lag* put the avatar in
`disappointment`, with other odd picks in the same reply. Now that the expression follows speech sentence by
sentence, each misreading is on screen for as long as its sentence takes to say, so they are more visible
than when the face followed the streamed text.

**The test case is that reply**: node `gensym#forest-node:805a7010-f9d4-4e53-8277-f3ffd95396ee`, in the
maintainer's datastore (2026-09-15). Candidate models get run against it, and against whatever else looks
jarring in the meantime.

**Judge at reading speed, without TTS in the loop** (Juha): a person reads far faster than the voice speaks,
so waiting for speech to show each sentence's expression is the slow way to compare models. Instead, split
the reply into sentences the way the TTS preprocessor does, classify each with the candidate model through
`text.EmotionWindow` as the spoken path uses it, and step through the results in
`raven-avatar-settings-editor` by driving its emotion picker over `--repl` (`on_send_emotion`, with
`emotion_choice` set) — the sentence and its expression side by side, at whatever pace the reader likes.

**Showing the sentence needs two things the settings editor lacks**, though it already runs the same
`DPGAvatarController` as Librarian — it constructs it with `subtitles_enabled=False` and no subtitle widget.

- **A subtitle widget of its own**, created and passed in with its position as Librarian does. Wiring.
- **A caption that can be shown without speaking.** The subtitle is set and shown only inside `speak_task`'s
  start-of-sentence handler, so text appears on screen only while a sentence is being spoken. Pulling that
  out as a public `show_subtitle` / `hide_subtitle` on the controller, used by the speech path as well,
  lets the judging tool put each sentence up as a closed caption with no audio at all.

Until then, an emotion that keeps looking wrong can be switched off in `emotion_blacklist`, in
`raven.librarian.config`.

## Edit an AI reply's thinking trace, to unwedge a model stuck in a loop

*Cluster: message-editing · Cost: ? · Gate: Continue resuming an incomplete thinking trace · Filed: 2026-09-28 · See also: `briefs/done/yrityspaiva/README.md`, message editing v1*

Message editing v1 (2026-09-28) edits a message's text only; an AI reply's thinking trace carries over
untouched. The maintainer's use case for editing the trace too: a model stuck in a loop while thinking can
sometimes be unwedged by cutting the loop out of its trace and continuing.

The editing half is small — a second field, and `chatutil.revise_message_text` replacing `reasoning_content`
as well. **The gate is the other half**: Continue has to resume the *thinking*, which is probably not
supported yet (maintainer's recollection). Checked only this far: on a backend that continues by prefill,
`llmclient.invoke` seeds the old `reasoning_content` into the stored result, but whether the trace reaches
the model on the wire, so that the model picks up mid-thought, is unchecked. Find that out first; the editor
is worth building only once Continue can use what it produces.

## Documented command lines are unchecked

*Cluster: doc-checkers · Cost: M · Gate: none · Filed: 2026-09-21 · See also: `scripts/check_usage_paths.py`, `briefs/done/researchers-night/README.md` → "Documented command lines are unchecked"*

`check_usage_paths.py` verifies that every `python -m raven...` names a real module, and nothing checks the
*options* in a documented command line. A `raven-pdf2bib` line in the Visualizer manual had gone stale — a
positional backend URL that became `--backend-url`, and two now-required options missing — and a check that
the script exists would have passed it. Worth building (maintainer, 2026-09-21).

**Run each tool with `--help` in a subprocess; do not import them** (maintainer, 2026-09-23). Importing an
`app.py` runs the app. From the help text, check that every documented option exists and every required one
is present. That is looser than consulting the parser and much safer, and needs no import whitelist.

Cost, measured 2026-09-23: all 26 console scripts take 36.5 s in total, median 0.40 s — nearly all of it
three CLI tools that parsed argv below their heavy imports. Those three were fixed on 2026-09-30, and
re-measured then: every console script now answers `--help` in under 0.5 s.

## The dev-facing file dialog manual

*Cluster: docs · Cost: M · Gate: none · Filed: 2026-09-21 · See also: `raven/vendor/file_dialog/file-dialog-manual.md`*

The file dialog wants two manuals (maintainer, 2026-09-21). The user-facing one landed 2026-09-22 and is
linked from the main README. The dev-facing one is not written: how to embed the dialog in an app, its
constructor parameters (`themes_and_fonts` among them), its callbacks. The vendored
`raven/vendor/file_dialog/README.md` is upstream's, 51 lines about installing the widget, and may be what
it grows from.

## A full README pass, reading for stale claims

*Cluster: docs · Cost: M · Gate: none · Filed: 2026-09-22 · See also: "The main README is becoming a god document"*

Decided while fixing three status claims that had gone stale in place: Raven advertised on PyPI where it is
not published, Librarian marked `:construction:` after it was ready, the Visualizer "in beta" in its own
manual while the main README called it operational. Those three are fixed. The pass is for the rest of that
kind, which only a person reading finds: nothing checks a claim about a feature's status. Covers the main
README and the per-app manuals.

## The main README is becoming a god document

*Cluster: docs · Cost: L · Gate: none · Filed: 2026-09-23 · See also: "A full README pass, reading for stale claims"*

It carries seven app summaries, three shared-behaviour sections, a five-part command-line index, a
per-platform install guide, configuration, privacy and the rest (maintainer, 2026-09-23 — *"or given how
disorganized it's also becoming, perhaps a goddess document"*). The material is right and the container is
wrong. Deferred until the manuals stopped being written, so nothing moves twice; they have now stopped.

## Screenshots and clips left over from the 0.2.9 pass

*Cluster: docs · Cost: M · Gate: a session where taking the keyboard is expected · Filed: 2026-09-24 · See also: the `live-gui-testing` skill, *Capturing motion**

The pass of 2026-09-24 refreshed Librarian, the Visualizer, Raven-cherrypick and the XDot viewer. Left:

- **The avatar shots want retaking for a proper manual version.** The CRT look does not scale well in them
  (maintainer); likely with a postprocessor chain suited to screenshots.
- **Skipped for 0.2.9**: the conference timer, the two avatar editors and the server. Their screenshots are
  from 0.2.4–0.2.7, the oldest in the tree.
- **Motion not yet captured**: the keyboard mark's breathing, smooth scrolling and the end-of-list arrows.
- **Librarian's layout changed in 0.2.10**: the status indicators moved off the avatar to the panel under the
  mode toggles, and the folder and cleanup buttons from labelled rows there to the bottom toolbar. Every
  Librarian shot showing the lower right of the window predates that. One caption also says so in words and
  wants rewording with its picture: `raven/librarian/README.md`, the chat graph standing in for a sleeping
  avatar, which places INTERNET "at the top left" of the panel.
- **And again on 2026-10-05**: the toggle row changed (Auto-search took Chat graph's slot) and the Chat graph
  checkbox moved to the right end of the row above the panel. Retake for 0.2.12, including at least one of
  the animated ones (maintainer).

## An override cannot set a setting to `None` unless it ships as `None`

*Cluster: configoverrides · Cost: M · Gate: none · Filed: 2026-09-25*

`raven.configoverrides._coerce` checks an override against the type of the shipped default, so a JSON `null`
is refused for any setting whose default is not already `None`. Several settings document `None` as their off
switch while shipping a number: `avatar_config.idle_off_timeout` ("seconds, or `None` to disable") and
`emotion_autoreset_interval` in `raven.librarian.config`, at least. Setting either to `null` in
`overrides.json` logs a `_coerce` warning and leaves the shipped default in force. For now, the workaround
is a very large number (`1e9`), which works only because both settings are compared as `elapsed > timeout`.

Decided: accept `null` **only where the setting declares that it may be `None`**, rather than accepting `null`
everywhere — accepting it everywhere would let a setting that cannot take `None` fail later, far from the
file that set it. There is no way to declare this yet, and designing one is most of the work. It has to
reach into `env`s and nested containers, which is where these settings live, so a module-level registry of
dotted names is one candidate, and a marker on the value itself is another.

Found 2026-09-25, when disabling idle-off for a live event.

## The pose editor sometimes opens at its creation size, clipping the right-hand panel

*Cluster: ? · Cost: ? · Gate: a specimen · Filed: 2026-09-22*

`raven-avatar-pose-editor` computes its window size from the model's image size, in `tune_viewport`, on a
frame-10 callback: `3.6 * image_size + 40` by `image_size + gui_extra_height + 16`, which is 1883x998 for
THA3's 512 px. Seen once on 2026-09-22 at **1600x1032** instead — `create_viewport`'s hard-coded 1600x1000
plus the title bar, i.e. with `tune_viewport`'s effect absent. The fourth panel (*Output index*, the save
buttons, the FPS counter) is then clipped off the right edge.

**Not reproduced.** The next launch, minutes later and on the same code, came up 1883x998 with DPG and the
X server agreeing. So it is intermittent and settled per launch.

**The diagnostic to run on the next bad instance**, which is why this item exists: launch with `--repl`
(as everything should be anyway), and compare what DPG believes against what X shows.

```
printf 'import dearpygui.dearpygui as dpg\nprint(dpg.get_viewport_width())\n' | python -m unpythonic.net.client localhost
xwininfo -id $(xdotool search --onlyvisible --name "pose editor" | head -1) | grep Width
```

- **Both 1600** — `tune_viewport` never ran, and the question is about the frame callback.
- **DPG 1883, X 1600** — it ran and the resize did not land, and the question is about the window manager,
  or about `set_viewport_resizable(False)` immediately after.

Those are different bugs, and one launch tells them apart. Without the REPL a bad instance can only be
closed, which destroys the only specimen there will be for an unknown number of launches.

**Already ruled out, so nobody re-does it:**

- *The float argument.* `3.6 * image_size + 40` is 1883.2, and `set_viewport_width` is documented `int` —
  but `configure_viewport(width=1883.2)` is accepted and sets 1883, measured directly against dearpygui
  2.3.1. Passing an int would be tidier and is not the bug.
- *A colliding frame callback.* Only one `set_frame_callback(10, ...)` exists in the app, so DPG pitfall #3
  does not apply here.
- *Startup ordering.* `setup_dearpygui` -> `show_viewport` -> `set_frame_callback(10, ...)` -> render loop
  is character-for-character the order the Visualizer, cherrypick and the xdot viewer use, and theirs work.
- *The theme change the same day.* `setup_themes` sets roundings and two colours and touches neither
  padding nor item spacing, so the 40 px chrome budget the formula depends on is unchanged.

Worth knowing that the budget is exact, and **exact on purpose** (Juha, 2026-09-22): the window is not
meaningfully resizable, so it is meant to fit its contents and nothing more. The four panels are
`512 + 0.8*512 + 0.8*512 + 512` = 1843.2, and the `+ 40` is precisely two window paddings plus three item
spacings.

So the zero slack is not the defect and must not be "fixed" by padding the formula.

**And the tight fit is not what went wrong here**, which the observed number settles rather than merely
suggests. Something nudging a panel width, the window padding or the item spacing would clip the
right-hand panel *inside an 1883 px window* — `tune_viewport` would still have set that width. The window
measured 1600, which is `create_viewport`'s figure untouched, so the size was never applied at all and
nothing about the contents can explain it. (Juha, 2026-09-22: nothing is nudging those sizes either.)

Reported by Juha (2026-09-22), from a launch to check an unrelated theme change.

## Is `fdialog` one logical unit, or is there a split hidden in it?

*Cluster: file-dialog · Cost: ? · Gate: none · Filed: 2026-09-22*

`raven/vendor/file_dialog/fdialog.py` is 3444 lines, ~2198 SLOC, and one class with 112 methods. For the
comparison the project already uses: `chat_controller.py` is 5090 lines but 2046 SLOC, so this is slightly
*larger* in real code than the module Raven's `CLAUDE.md` calls tolerated rather than endorsed.

`Cost: ?` on purpose. The answer may be that there is no split worth making, and there is nothing to price
until somebody decides they want one.

What a first look found, clustering the methods by concern:

| cluster | methods | ~lines |
|---|---|---|
| the shortcuts/places panel | 10 | 185 |
| type filters | 10 | 126 |
| the help card | 4 | 127 |
| grid view | 11 | 207 |
| row painting and the cursor | 16 | 393 |
| core dialog | 41 | ~1588 |

- **The places panel and the type-filter machinery look most separable**, both being cohesive and having a
  narrow interface to the rest — a panel that reports *go here*, a filter that reports *show these*.
- **The core is 1588 lines across 41 methods, and clustering by name cannot cut it.** That is weak evidence
  the seam is not obvious; a real answer wants coupling analysis — which methods touch which instance
  state — rather than names.
- **The two easiest extractions have arguably already happened.** `common.gui.filegrid` and
  `common.gui.helpcard` came out of this file, as did `thumbnailgrid`, `tablecursor` and `keyboardmark`. So
  the file is large partly because it is where shared widgets get discovered, and what is left is the
  residue after the separable parts already left.

Raised by Juha (2026-09-22), reading the file after the annotation sweep: "is that a logical unit, or is
there a split hidden somewhere?" — explicitly not for that day.

## Tests for the rest of the `scripts/` checkers

*Cluster: testing · Cost: M overall; the first two are S · Gate: none · Filed: 2026-09-20 · See also: `tests/test_links.py` in `spiritlevel`*

Six checkers have no tests yet. Four others do, in `scripts/tests/` (`check_dotted_names`,
`check_option_lists`, `check_server_docs`, `check_todo_structure`), and the link checker took its tests
along when it moved to `spiritlevel`. Those are the pattern: every case feeds the checker input broken on
purpose, plus a control proving the checker can still see a fault it is meant to catch.
`check_lint_canary.py` needs none, being a control itself: its fixture is its test.

The reason this is worth doing rather than filed for tidiness: an untested checker fails *silently and
in the reassuring direction*. It reports nothing, which is indistinguishable from a clean repository,
and nobody investigates a passing check. `check_doc_links` shipped a first draft whose slug function
reported two working links as broken — the loud direction, and caught within the minute. Its second
draft had the quiet one, reading quoted example links as real references, and that was found only by
running it over 148 documents rather than the README it was written against. A checker with no
adversarial input has had neither test performed on it.

They are not uniformly cheap, which is the thing to know before picking one up:

- **Mostly pure, so mostly fixtures-free:** `check_exports.py` (six functions, one touching the repo)
  and `check_dependency_versions.py` (nine, three). Start here.
- **Repo-walkers throughout,** so they need a fixture tree or a `tmp_path` sandbox before anything can
  be asserted: `check_ci_imports.py` (seven of seven) and `check_usage_paths.py` (four of four).
  - `check_usage_paths.py` is a candidate to move to `spiritlevel`, generalized from `python -m raven...`
    to any package. If it moves, its tests are written there, as the link checker's were.
- **In between:** `check_module_maps.py` and `check_hotkey_tooltips.py`.

The tests run locally rather than in CI, which scopes `pytest` to `raven/`. That is deliberate — these
are development helpers, and the local suite runs before a push anyway — so this item wants no workflow
change.

Raised by Juha (2026-09-20) on noticing that `scripts/` had no tests at all.

## Cite a retrieved passage by the page number printed on the page

*Cluster: document-ingestion · Cost: M — the PDF half is S, the rest is `extract_text`'s return shape and the chunker · Gate: a decision on what `extract_text` returns · Filed: 2026-09-20 · See also: `briefs/design/document-ingestion-sketch.md`, brief 4*

A PDF carries a `/PageLabels` tree mapping each physical page index to the number *printed* on that page, with
a style (arabic, upper or lower roman, upper or lower letters), an optional prefix and a start value. Front
matter is `i`–`viii` where the indices are 0–7; a journal article paginated continuously within its volume
starts at index 0 and prints `447`. `pypdf` exposes the whole mapping as `reader.page_labels`, a `list[str]`
parallel to `reader.pages`.

That printed number is the one a reader can act on — it matches the paper's own table of contents, the
citation they would write, and what they see when they open the file. The physical index matches nothing.
So when Librarian grounds an answer in a retrieved chunk, the page label is the locator worth showing, and
index 0 for a paper that starts on page 447 is worth showing to nobody.

Nothing carries a locator today. `_extract_pdf` joins every page's text into one string, and the only page
number in the module is the 0-based `enumerate` index inside the warning logged for an unreadable page.

Three things make this larger than the one-line `pypdf` call:

- **`extract_text` returns `str`**, so locators mean either changing that or carrying an offset→label map
  beside it.
- **It is the shared chokepoint** for RAG ingestion and chat attachments both, so whatever shape it grows
  lands on both surfaces at once — the same property that makes adding a *format* there cheap makes changing
  its *contract* expensive.
- **The retrieval chunker slides a window that does not respect page boundaries**, so a chunk can span a page
  break and the association has to survive that.

A locator is also PDF-specific. The other backends have no stable page numbering — pagination in `.docx` and
`.odt` is decided at layout time and `python-docx` does not report it — so whatever the shape is, it has to
degrade to "no locator" without the callers special-casing by format.

**Where there is no page number, cite a text anchor instead** — a short snippet, a section heading, or both —
so the reader can find the passage with Ctrl+F in the original. That works for every format, which turns the
shape around: the anchor is the mechanism and the page label is an enrichment on top of it, rather than the
anchor being a degraded mode for the formats that lack pagination.

Three properties of the stored text decide whether such an anchor actually matches, and all three are
already true today:

- **`extract_text` applies `common_text.normalize`**, which strips invisible-injection glyphs and control
  characters and applies Unicode NFC. A PDF text layer holding decomposed forms is stored composed, and
  viewers differ on whether their search normalizes, so an accented word can fail to match.
- **A soft hyphen or zero-width space inside a word is gone** from our copy for the same reason, while the
  viewer is searching the raw layer that still has it.
- **PDF text is line-broken by layout**, and most viewers will not match a search string across a line
  break. So an anchor wants to be a short run that sits *within* one line, and the matching wants to be
  approximate rather than exact.

The librarian indexer does not dehyphenate (`raven.client.api.sanitize_dehyphenate` is reached by
`visualizer.importer`, `papers.pdf2bib` and `tools.dehyphenate`, not by the RAG path), so a hyphenated
line break survives into the stored text as-is. Worth keeping that way if anchors are built on it.

Raised by Juha while reviewing a pypdf bump whose security fix turned out to be in the page-label code
(2026-09-20); the text-anchor fallback is his (2026-09-20).

## The chat graph shows a couple of blank frames before its first picture

*Cluster: chat-graph · Cost: S? · Gate: none; only if it starts to bother · Filed: 2026-09-16*

At Librarian startup the chat graph panel appears, then shows a couple of empty frames before the first
frame with the graph in it. Judged good enough for now (Juha). Hypothesis, not checked: `DPGChatGraphPanel.show`
refreshes before `show_item`, so the widget has its graph by then, and the gap is between `set_graph` and
the widget's first redraw — which happens in `XDotWidget.update`, driven by the animator on the next frame(s).
The first place to look is that `update` after `set_graph`, and whether the panel's container is laid out by
the frame the drawlist first draws into it.

Noticed right after startup began handing the panel to the graph before the chat view build (2026-09-16).

## Is Librarian's `target_fps = 20` still needed, now that it upscales with bicubic?

*Cluster: avatar · Cost: S — a measurement and a one-line change, or a one-line comment saying why not · Gate: none · Filed: 2026-09-11*

The constellation ships `target_fps = 25` — `server/config.py`, `animator.json`, the two preset settings
files and the settings editor all agree — and `librarian.config.avatar_config` alone overrides it to **20**.

**The override was set for Anime4K on a 3070 Ti, where 25 did not hold** (Juha, 2026-09-11). Librarian
upscales with `bicubic` now, which the cost table in `raven/avatar/README.md` puts far below Anime4K, so the
reason may simply have expired. If it has, dropping the override gets Librarian's avatar a fifth more frames
for nothing; if it has not, the comment saying so is worth as much, because the next person to notice the
discrepancy will otherwise ask this question again.

Measure on the one-GPU configuration rather than at the desk — with the external card attached, the avatar
has a GPU to itself, which is exactly the case that hides a frame-rate ceiling.

Discovered while chasing a stale `~25 Hz` in an unrelated comment (2026-09-11), which turned out to be right
about the server and wrong about Librarian.

## A multiline text control of our own

*Cluster: text-input · Cost: L — two weeks (Juha, 2026-09-10), by Kolmogorov taming · Gate: none, and nothing waits on it · Filed: 2026-09-10 · See also: "Make the Librarian chat composer text field resizable"*

DPG's multiline `InputText` is ImGui's, and it carries limitations Raven works around rather than uses.
Two are known and neither is a bug we could report:

- **No dynamic wrap.** Text does not reflow to the width of the box, which is the one thing a chat composer
  most wants. Librarian's message editor (2026-09-28) is a second user with the same limit, and a worse
  case of it: an AI reply's paragraph is one long line, where a composed message is usually short.
- **Escape's meaning is not ours to choose.** ImGui's Escape does not *commit* a multiline field the way it
  commits a single-line one, so making the key mean anything at all takes `escape_clears_all` — which
  splits the gesture: a press on a field with text clears it and leaves it active, and only a press on an
  empty field leaves the field. Librarian's composer therefore clears first and exits second. That order is
  forced, and it has already cost something elsewhere: the Visualizer's search field is **single-line**,
  where ImGui's Escape does cancel and deactivate, so a second Escape there would naturally have meant
  *clear* — exits first, clears second, the opposite order. One key, two sequences, and the difference
  visible to nobody. So the Visualizer took `Ctrl+Shift+F` instead (2026-09-10), and paid a focus dance for
  it that the Escape spelling would not have needed.

`dpg-notes.md` → *Keyboard input* holds what is measured about the widget, most of it learned by regression:
which chord commits which kind of field, that the commit is switchable via `ctrl_enter_for_new_line`, that a
write to a field holding the caret is reverted, and that releasing the caret takes two frames. A control of
our own would retire most of that section rather than adding to it.

**Two weeks, and the estimate is domain rather than scope** (Juha, 2026-09-10). This is text editing in an
immediate-mode toolkit: caret, selection, wrapping, scrolling, clipboard, undo, IME, and every interaction
between them — many independent details, none derivable from the others, each becoming visible only once the
one before it is right. Not a fortnight of typing; a fortnight of finding out what is still wrong.

**Much later.** Nothing is blocked on it, the workarounds hold, and it would subsume *"Make the Librarian
chat composer text field resizable"* — so if that one is ever built standalone, note here that it was.

## Nothing owns "which pane has the keyboard", so each new claimant must remember all the others

*Cluster: librarian-keyboard · Cost: ? — no clear design yet · Gate: needs a design that beats what DPG allows · Filed: 2026-09-09*

Librarian's keyboard home is **derived, not stored**, and deliberately so: the composer can be entered by
clicking it or with `Ctrl+Space`, neither of which goes through the cycler, so a stored answer would be
wrong whenever it was not the last thing to have set it. `_cycle_keyboard_home` therefore reads ImGui's
caret (`is_item_active("chat_field")`) and *one* stored bit — `chat_graph_panel.has_keyboard` — which is
the part DPG cannot answer, the chat log having no widget to hold a caret.

**That works for three panes and breaks at the fourth.** Anything else that takes the keyboard has to
clear the graph's bit by hand, because nothing else will. The audio input panel is the first such thing,
and it did not: opening it left the graph lit and claiming keys that were going to the panel, until the
next click landing outside the graph corrected it by accident — which could be the click that closed the
panel again, making the close look like it did something to the focus. Fixed 2026-09-09 in
`_toggle_audio_input_panel`, one claimant at a time.

**The general fix is not obvious, and DPG is the reason** (Juha, 2026-09-09). A single owner would have to
be authoritative over things DPG owns and does not report — ImGui's caret moves on a click nobody told us
about — so "store who has it" reintroduces exactly the staleness the derived design avoids. **Do not start
building until there is a design that beats what is there**, since the current one is right about the hard
part.

**The lead worth trying first: make "nobody" representable** (from Juha's question, 2026-09-09, whether
the flag belongs on the chat log rather than on the graph). Moving it does not help — ImGui answers
exactly one of the three questions, *is the composer active*, and the remaining bit distinguishes log from
graph, so storing it either way round is the same bit with the sign flipped and goes stale identically.
Note also that the graph cannot be derived even in principle as things stand: `_give_keyboard_to_graph`
parks ImGui's focus on `chat_send_button` to deactivate the composer, so while the graph holds the keys
ImGui's answer is "a button in the main window".

What the question does expose is that `_cycle_keyboard_home` ends in `else: current = "log"` and therefore
*always* names one of the three. "None of these has the keyboard" cannot be said — and that is exactly the
app's state while the audio input panel is up. The stale flag is a symptom of the missing state rather than
of the bit sitting on the wrong pane. If "none" were expressible, a window taking the keys would set it,
every mark would go out honestly, and no claimant would need to know about any other — which is the
property `_release_manual_keyboard_claims` currently buys by enumeration.

What is cheap and worth doing meanwhile is what has been done: a marker at each site that participates, so
the next person adding a claimant meets the obligation rather than discovering it. See the `TODO` comments
at `_give_keyboard_to_graph`, `_toggle_audio_input_panel` and `_cycle_keyboard_home`.

Note the modal windows are safe here by accident rather than by design: the help card and `FileDialog`
block through `input_blocked`, so the graph's handler returns early and its stale bit does no harm. The
non-modals have no such shield, which is why the audio panel is where this surfaced.

**Librarian only — surveyed 2026-09-09, so it need not be surveyed again.** `chatgraph_panel._has_keyboard`
is the constellation's only hand-kept "this pane has the keys" flag. Every other app can ask ImGui, because
every pane of theirs that can hold the keyboard has a widget that can hold a caret; Librarian's chat log
does not, which is the whole reason the flag exists. Two things that look like the same shape and are not:

- `audio_input_panel.has_keyboard` is a *method* deriving from `dpg.get_focused_item()`, not stored state,
  which is why the panel was this bug's victim rather than a second instance of it.
- `FileDialog._caret_home` is stored, and is immune because the dialog is modal and every Raven call site
  takes the `modal=True` default — nothing else can take the keyboard while it is up, so only its own
  navigation writes it.

**What a non-modal `FileDialog` would actually cost, checked 2026-09-09** rather than left as a worry, the
`modal` flag being a parameter somebody may flip years from now:

- **Occlusion: already fixed.** Its clicks would have been claimed by whatever it covered; `is_item_hovered`
  closed that for every window, modal or not.
- **The app's hotkey gate: already safe, though its name says otherwise.**
  `is_any_modal_window_visible` performs no modality test — it names four windows and asks each whether it
  is *visible*. So flipping the flag would not break it. Its docstring now says so, since the name is the
  part that would mislead whoever adds the fifth window.
- **The dialog's own keyboard mark: fixed 2026-09-09.** Non-modal, a click into the app behind used to
  leave `_caret_home` saying the caret was in the dialog, so its mark went on pulsing blue and claiming
  `Enter` would act on its listing. `has_keyboard` now asks `is_item_focused` of the window,
  `_repaint_home_mark` lights nothing while that is false, and a per-frame watch reconciles the two for
  as long as the dialog is up. Done rather than filed because `modal` is a *documented parameter*: a mode
  the dialog advertises has to work, and no call site using it today is luck rather than a reason.

## Switch the AI character and the user profile at runtime

*Cluster: ? · Cost: M · Gate: pairs with the "server suddenly went down" robustness work · Filed: 2026-09-09*

Both are now selected by a name — `llm_char_name` picks a character that brings its card, voice, face and
glyph, and `llm_user_name` picks a user profile that brings its card and glyph. Each is one setting, and
each takes effect at app start. **Being switchable at all is what makes switching them at runtime worth
asking for** (Juha, 2026-09-09): before 0.2.9 there was nothing to select, so a selector would have had
nothing to offer.

What it needs, and why it is not a combo box:

- **A character switch reloads the avatar.** The image goes to Raven-server (`api.avatar_load`), the
  voice goes to the TTS, and both are set up once at start today. So the app has to be able to tear that
  down and bring it back with the current session still running.
- **The card is stored, not just configured.** A new chat is rooted at a system prompt node matched by
  its *text* (`appstate.refresh_system_prompt`), so switching character mid-session raises the question
  of which root the next message belongs under — an existing conversation cannot retroactively have been
  held with somebody else.
- **The user profile is the easier half**: its card is text and its glyph is a texture, with nothing on
  the server to reload. It may be worth doing on its own first for that reason.

**Why it pairs with the robustness work** (Juha's suggestion): reloading the avatar mid-session is the
same capability as recovering from the server going away and coming back — tear down a live avatar
instance, build another, and keep the chat intact across it. Whichever is built first should leave that
seam usable by the other.

Note the *scan* side is already there and needs nothing: `raven.avatar.characters` and
`raven.librarian.userprofile` both offer `rescan`, so a selector can list what is on disk now rather than
what was there at start.

## Let the scaffolding be hidden: the system prompt, tool rounds, lorebook definitions

*Cluster: chat-graph · Cost: M · Gate: none · Filed: 2026-09-09 · See also: `briefs/librarian-extension/done/05_librarian-lorebook-brief.md`*

Librarian shows the system prompt, on purpose — it is a teaching tool as much as a chat client, and seeing
what the model was actually set up with is a large part of what there is to learn. But it is not always
what a reader wants on screen: it is long, it is the same on every branch, and someone using Raven to get
work done is looking at the conversation rather than at its scaffolding.

So: **a way to hide it.** Either a configuration option or a runtime toggle; the toggle is the better one
if the cost is close, since the reason to look at it is occasional rather than permanent.

**The chat log is the easy half.** The system prompt is a node like any other, drawn by the same code path
with its own colours (`gui_config.chat_color_system_front`), so not drawing it is a filter.

**The chat graph is what makes this more than a filter**, and is why this is not a quick change:

- **The system node is the root**, and the root is where every branch meets. Hidden, the tree loses the
  vertex that explains why those branches are one conversation — a forest of unrelated spines rather than
  one chat with alternatives in it.
- **`chatgraph` already draws *other* roots as a gap box**, deliberately: "the alternative is a root that
  looks like the only one there has ever been". Hiding the current root would reintroduce exactly the
  confusion that gap exists to prevent, one level down.
- So the graph needs an answer of its own — draw the root as an unlabelled joint, collapse it into the
  first real message, or keep showing it while the log hides it. That is a design question about what the
  picture is *for*, not a flag.

**Note the interaction with what the AI is told**, which is the other reason it is filed rather than done:
`chatutil.SETUP_FRAMING_NOTICE` says the setup is the model's own ground, to be spoken from rather than
pointed at. That stays true whether or not the user can see it — it was rewritten in 0.2.9 precisely so it
would not claim invisibility — so hiding the prompt needs no change there. Worth stating, since the
obvious guess is that the two are coupled.

**The same question for tool rounds, and for the lorebook's definitions** (maintainer, 2026-11-20). A tool
round — the assistant message asking for calls, and the results — is scaffolding of the same kind: what
the model worked from, worth seeing while learning, in the way while working. The lorebook stores its
definitions as a tool round of `lorebook_lookup` calls nobody made, ahead of the user's message, so they
come under the same switch, unless they turn out to want one of their own: a long discussion of defined
terms can carry several thousand tokens of them.

- **The graph half is partly solved for these**: `chatgraph` already folds a round's results into a gap
  box once there are enough of them (`_MIN_HIDDEN_FOR_GAP`). What is left there is whether a hidden round
  also folds its asking message, and the rounds below the fold threshold.
- **The chat log half is a filter**, as for the system prompt.

Raised while rewriting that notice (2026-09-09).

## Only the configured character wears its own icon in the chat log and graph

*Cluster: chat-graph · Cost: S · Gate: none · Filed: 2026-09-08 · Narrowed: 2026-09-25*

A stored message's glyph comes from `chattextures.SpeakerGlyphs.icon_texture_for(role, persona)`, which
both views ask with the persona stored on the message. It returns a character's own icon only when that persona is the
*configured* character; every other character gets the generic AI glyph (the HAL 9000 eye). So after
switching `llm_char_name` from Aria to Juha, Aria's earlier messages lose her icon. That is the intended
fallback — never somebody else's face — but it is plain, and the reason for it is gone.

**The mapping this was waiting for now exists.** `raven.avatar.characters` (0.2.9) maps a name to a
`Character`, and `Character.icon_path` is its chat glyph. `SpeakerGlyphs.__init__` uses it, but for the
configured character only, so that is the one icon loaded.

**The fix:** at construction, load one texture per declared character that has an `icon_path`, into a
`{name: texture}` table; `icon_texture_for` then looks the persona up in it, falling back to the generic
glyph. The cast is small (two declared today), so loading all of it eagerly is cheap. That avoids the lazy load-and-cache on a worker this item used to call
for, which assumed the characters would be found by scanning the datastore. A character declared *while the
app runs* would not get its icon until restart. That seems acceptable, since `characters()` caches its own
scan anyway.

**Do the user side at the same time.** It has the same shape: `userprofile.find` maps a name to a profile
with an `icon_path`, and only the configured user's icon is loaded. A chat written under another user name
falls back to the generic glyph in the same way.

Narrowed 2026-09-25, while fixing the character override.

## A metrics readout for the chat graph, and a placement bug in the avatar's

*Cluster: chat-graph · Cost: M · Gate: none · Filed: 2026-09-08*

**The readout.** The chat graph has no numbers on it, so judging a design choice against it means computing
one by hand offline — which is how `attachment_native_size` came to be set to a value that ran out at a zoom
readers actually reach: nothing on screen said what the zoom was. Wanted, following the avatar's own
counter: zoom level, node and edge counts, texture count, frame time, and mean rebuild time, the last two as
sliding averages as the avatar does them.

**It goes at the top left of the graph area, not over the toolbar** (Juha, 2026-09-08). Reached the same way
as the avatar's, `Ctrl+Shift+M` being already spent on exactly this question — "Mr. T Lite", the hidden debug
group in `librarian/app.py`.

**The avatar counter half is fixed** (2026-09-08): everything the avatar renderer draws in a `front=True`
viewport drawlist now shares one suppression switch, and Librarian drives it from "is anything covering the
avatar". So what is left here is the readout itself.

### Spec

**Where.** Top left of the graph area, not over the toolbar: the toolbar is a row of button edges and
icons already competing for attention, and the graph usually has empty space at the top — or the reader can
make some by panning (Juha, 2026-09-08).

**Drawn as a `front=True` viewport drawlist**, like the avatar's counter. An earlier draft of this spec said
the opposite on the grounds that nothing forces the big hammer here; that argument was aimed at the wrong
primitive. The graph's own images are `draw_image` inside its drawlist rather than `add_image` widgets, so
the hazard is not the documented one — but an in-window overlay would still have to be either a sibling
drawlist whose ordering against the graph's content has to be got right, or drawn into the shared widget's
own drawlist, which the panel has no business reaching into. A viewport drawlist sidesteps both, and the
suppression plumbing it needs already exists as of 2026-09-08. **Its trigger is the complement of the
avatar's**: the graph is showing exactly when the avatar is not, so suppress this one when the avatar is up
and, like everything in a `front=True` drawlist, whenever a modal is.

**How it is reached.** `Ctrl+Shift+M`, with the avatar's counter. **One state, "show me the numbers"**,
showing whichever numbers belong to the view that is up — not a toggle per overlay. Same wanted-versus-drawn
split the avatar counter grew, so the key still answers while the graph is hidden.

**What it shows, chosen by what is free rather than by what would be nice.** Everything below except one
item is already in the panel's hands, and none of it makes the shared widget know it is in a chat:

- **Zoom** — the widget's viewport has it.
- **Node and edge counts** — from the `ChatGraph` the panel just built.
- **Textures in the drawn picture** — count the distinct textures across the built graph's `ImageShape`s.
  Deliberately *not* the size of the controller's thumbnail cache, which the panel cannot see and should
  not: the panel takes a `thumbnail_for` callback precisely so it does not know a controller exists. The
  count over the drawn graph is also the more useful number — what this picture costs, rather than what the
  session has accumulated.
- **Mean rebuild time** — `DPGChatGraphPanel.refresh` timing itself. This is the expensive path and the one
  worth watching.
- **Not app frame time** — DPG's own Metrics window already reports it, and is on this very chord for
  that reason (Juha, 2026-09-08). Measuring it again here would be a second answer to a settled question.
  Checked against the window itself the same day: it carries the application average and per-frame plots,
  and nothing about any particular view — so neither of the two times above is a duplicate of it.
- **The widget's own render time** is the one item that is not free, and is worth its small cost: let
  `XDotWidget` time its `_render` and expose the last figure read-only. That is a thing a widget may
  legitimately know about itself, so it stays a property of the widget rather than a hole cut for this
  overlay — and it separates "the picture was rebuilt" from "the picture was drawn", which is the
  distinction a reader chasing a slow graph actually needs.

Sliding averages for the two times, as `DPGAvatarRenderer` does for its FPS: a per-frame number is
unreadable. Format with `unpythonic.si_prefix`, which is what the avatar's overlay uses.

**Why it is wanted, which is worth keeping so a later pass does not trim it as decoration.** Judging a
design choice against the graph currently means computing a number offline: `attachment_native_size` was
set to a value that ran out at a zoom readers reach, and the reason nobody noticed is that nothing on
screen says what the zoom is. A readout is what makes that judgeable while looking at the thing.

**Cost: M**, a few hours — an overlay, a sampler with sliding averages on two paths, a toggle, and one
small addition to the widget. Wants a fresh session: it is a new GUI surface rather than a change to an
existing one.

## Tell a wedged reply from a hard one, instead of capping both

*Cluster: agent-scripting · Cost: M · Gate: none, but see the last paragraph — this may retire itself, and watching the field is how that gets noticed · Filed: 2026-09-03*

`agent.ask` caps a reply at `DEFAULT_MAX_REPLY_TOKENS`, which exists because an unattended batch run met a
model that fell into a repetition loop and generated until it filled the context — half an hour to produce
a reply that could not parse. The cap converts that into a failed batch quickly, and it is the right blunt
instrument, but it is blunt: it cannot tell a model thinking hard from a model looping, so it is set by
what a legitimate reply was *measured* to need and anything above that dies whatever it was doing.

The sharper version is to read the reasoning trace and ask whether it was still making progress near the
end — a judgement the trace supports and a token count does not. That is system-2 prompting, an idea
originally floated by Seth Herd on LessWrong; raised here by Juha (2026-09-03) as the v2 of the cap.

**The v1 policy is settled** (2026-10-20): the cap plus a flag for a reply cut off at it, so that a wedged
item of a batch run becomes a failed one; see `briefs/done/per-document-llm-pass-brief.md`. This item is the v2.

**Check before building that the failure still happens.** Executive function has improved markedly in
recent model releases and looks likely to keep improving, so this may retire itself — which is also why it
is not on the critical path.

**Watching the field is enough evidence to retire this**, and is the trigger that will actually fire.
Reproducing it on purpose means a multi-hour batch run with the cap lifted, which may well not reproduce —
a test that expensive and that unreliable is one nobody performs, so an item gated on it would sit here
forever regardless of whether the problem still exists.

## An option to hold the avatar's video off until the answer is complete

*Cluster: avatar-during-generation · Cost: S · Gate: none, but the condition has to be manufactured to see it at all · Filed: 2026-09-02 · See also: "Start synthesizing speech while the reply is still streaming"*

Today the avatar wakes as soon as the user's message is sent: `DPGLinearizedChatView.build` calls
`avatar_controller.ping`, and `scaffold.ai_turn` then wraps the whole turn in `idle_override`, so the video
runs for the entire generation. **That is the right behavior and stays the default** — it acknowledges
receipt, which is what a user needs from those seconds, and on a machine with headroom there is nothing to
fix.

It is wrong on a **single-GPU, low-VRAM setup**, where the avatar and the LLM contend for the same cores
and the acknowledgement is bought with generation speed. Wanted: an option that defers the wake to the
point the full answer completes.

**It has never bitten anyone, and that is a fact about the development environment rather than about the
item** (Juha, 2026-08-26): the eGPU is attached at the desk whenever work happens, so the configuration
this is *for* is the one nobody develops in. Untried rather than unimportant — whoever builds it has to
manufacture the condition to see it, by hiding the eGPU from the process and letting the avatar and the LLM
land on one card.

**The road configuration is supported, not exceptional** (Juha, 2026-08-26): the laptop away from the desk,
wherever there is a power outlet. Within it, the occasion to design for is the **unplanned demo** — *"I have
my laptop with me, want to see it?"* — which is the least forgiving use of the mode: the audience is
standing there, the attention lasts about a minute, and a sluggish avatar spends it. It is also unplanned by
definition, so the item cannot be built when it is needed.

Cut from the Researchers' Night sprint on 2026-08-26 because the exhibit runs the full rig: the 24 GB card
is dedicated to the LLM and everything else runs on the internal dGPU, so the contention this relieves is
not present there.

Raised by Juha (2026-08-26) as one of three items about what the avatar, the emotion detector and the TTS
each do *during* a reply. The third — the avatar's expression following the spoken words rather than the
streaming ones — was scheduled instead, as the sprint's band-2 item 11. Filed here 2026-09-02, the write-up
in `briefs/done/researchers-night/README.md` ("Raised 2026-08-26 — what the avatar does while a reply is being
generated") having been its only record, and that file moves to `briefs/done/` when the sprint closes.

## Start synthesizing speech while the reply is still streaming

*Cluster: avatar-during-generation · Cost: L · Gate: a decision about what a batch means once a reply is split across several · Filed: 2026-09-02 · See also: "An option to hold the avatar's video off until the answer is complete"*

`on_done` submits the finished reply to TTS as one batch, so nothing can start until the last token has
landed. The preprocessor already precomputes audio per sentence as early as it can — its docstring says
`on_audio_ready` "may trigger long before the sentence is actually spoken out loud" — so the machinery is
there; what blocks it is *when the work is handed over*. Submitting each sentence as it completes would let
synthesis overlap generation, cutting time-to-first-spoken-word.

**This matters most when TTS runs on the CPU, and there it is specifically the first sentence that is the
whole latency.** Kokoro on CPU is slightly faster than realtime (Juha, 2026-08-26), so once speech has
started, every later sentence renders comfortably within the time the previous ones take to speak. The
pipeline only ever stalls at its head.

**That bounds the work**, and suggests a variant worth weighing rather than a decided design: getting the
first sentence submitted the moment it completes captures nearly all of the win, so the rest of the reply
could still go over as one batch. That is a smaller change than "submit each sentence as it arrives", and
leaves one extra batch boundary per reply rather than one per sentence — but it buys that by making the
reply's first sentence a special case, which per-sentence submission does not. Which of the two is cleaner
is for whoever builds it.

**It ends the assumption that nothing is spoken until the reply is whole**, which something else relies on.
On a backend that leaves reasoning-tag parsing to us, a thinking model whose template opened the block
streams its reasoning indistinguishably from an answer until the closing tag lands; Raven corrects that when
it lands (`reasoning_retcon`) by moving the text into the thought bubble. That correction is safe today only
because the TTS batch is submitted after the whole reply, so whatever was mis-shown was never spoken. Hand a
sentence over as it completes, and a correction arriving afterwards means the avatar has already said a
"sentence" that was reasoning, with nothing able to unsay it.

**Decided (Juha, 2026-08-26): hold the first submission until the text is known to be the answer.** Speech
is the one output that cannot be taken back, so it is the one that has to wait for certainty.

**"Known" has an exact meaning here**, and it is worth taking from the parser rather than re-deriving: a
retcon fires at most once per stream and only while `StreamParser._may_retcon` is set, which it clears as
soon as reasoning has been identified by any other route — a native `reasoning_content` channel, a properly
opened block, or a retcon already spent. So the condition is "that flag is clear", and the natural
implementation is for the parser to say when the window shuts rather than for a consumer to infer it.

**The case it costs is worth knowing before building:** a model that does not reason at all, on a backend
that does not split the reasoning channel. Nothing ever closes the window there, because nothing ever proves
a close tag is not still coming — so that combination gets no speedup. It is also the combination this whole
hazard is confined to; where reasoning arrives on its own channel, the window shuts on the first thinking
token and long before any sentence completes.

**The division of concerns is what needs deciding**, and it is the reason this is not simply a smaller
`send_text_to_tts` call. The batch is currently the unit that `on_start_speaking` / `on_stop_speaking`
describe, and ordering across batches is preserved by queueing each one whole. A reply split into many
batches keeps its order but changes what those events mean, and anything keyed on "the reply started being
spoken" has to be found and re-anchored. Check what subtitling and the recording hooks assume before costing
this.

Cut from the Researchers' Night sprint on 2026-08-26: the exhibit runs TTS on the internal dGPU rather than
the CPU, so there is no first-sentence latency to hide. The measurement stands either way.

Raised by Juha (2026-08-26), in the same batch as "An option to hold the avatar's video off until the answer
is complete"; see that item for where the batch was written up and why both were filed here.

## Import warnings should be visible in the GUI, and stored in the dataset

*Cluster: importer reporting · Cost: M · Gate: belongs with the import keyword report GUI, designed 2026-09-01 · Filed: 2026-09-02*

The importer reports what it did to the log and nowhere else — records skipped for a missing author,
records imported under `[Title not specified]`, records the parser refused and the ones `fixbib`'s repair
recovered. **Most users import through the GUI**, where the log is not in front of them, so a run that
quietly dropped a tenth of a bibliography looks exactly like one that did not.

Two halves, and the second is what makes the first worth doing:

- **Show them.** The natural home is the import keyword report GUI whose design was sketched on
  2026-09-01 — same audience, same moment, and a reader looking at "what did this import produce"
  is the one who wants "what did it decline to produce".
- **Store them in the dataset file.** A warning that lives only in a running app's window is gone by
  the time anyone asks. Kept in the `.pickle`, the question "what came out of this dataset, and what
  never got in" is answerable months later, by someone who did not run the import — which is what a
  method section needs and what a second machine cannot otherwise reconstruct.

Note the corpus-level version of this question is now `raven-siftbib`'s audit TSV, which accounts for
records removed *before* import. This is the same accounting one stage later, for records the importer
itself declined or altered, and the two should read alike.

Raised by Juha (2026-09-02), while reviewing an AOKK record the importer had skipped for having no title.

## VU meters occasionally blank for a frame or two

*Cluster: DPG drawing · Cost: S · Gate: not reproduced on demand — see the check below, which settles it from a recording · Filed: 2026-08-31*

Librarian's VU meters have been seen to go blank for a frame or two, showing nothing but flat grey, but
not reliably enough to reproduce (Juha, 2026-08-31 — "I could swear I've seen them").

**A mechanism that would produce exactly this is visible in the code, and it is not yet confirmed to be
the one.** `DPGVUMeter.render` (`raven/common/gui/vumeter.py:213`) clears and rebuilds in place:

    dpg.delete_item(self.drawlist, children_only=True)   # clear old content
    dpg.draw_rectangle(...)                              # background, then the bars

`render` runs on the **capture thread** — `audio_input_panel._on_vu_update` says so in its own docstring
— while the DPG render loop draws concurrently. The `self._render_lock` around the rebuild serializes
redraws against *each other*; the render loop does not take it and has no reason to, so a frame landing
between the delete and the first `draw_rectangle` finds an empty drawlist and draws nothing.

**The check that would confirm it needs no reproduction, only a recording**, and it is worth doing before
any fix: an empty drawlist shows DPG's own window background, **(45, 45, 48)**, where the meter's
background is **(64, 64, 64)** — the code says as much in a comment at `vumeter.py:186`. So the blank
frames are *darker* than the meter's normal background under this hypothesis, and the same shade under
any hypothesis where the meter draws its own background and stops there. Sample a pixel from a captured
frame and the question is answered.

If it is this, the fix is the double-buffering Raven already uses elsewhere — build the new content in a
second drawlist and swap — rather than clearing in place. The toolbar meter is fed separately by the app
and would be affected identically, so check both.

## Sliders have no keyboard story anywhere in Raven

*Cluster: keyboard access · Cost: M · Gate: a design decision, not a measurement · Filed: 2026-08-28*

Every slider in the constellation is mouse-only. Librarian's audio input panel made this visible because
everything *else* in it can now be reached from the keyboard — the microphone chooser, the two checkboxes,
both buttons — so the three sliders are the hole left in an otherwise complete surface.

DPG offers Ctrl+click to type a value into a slider, which is a keyboard path only for someone who already
knows it is there and can reach the widget with a mouse first. What is missing is stepping a focused slider
with the arrow keys, and a convention for a coarse step against a fine one.

It wants deciding once for the constellation rather than per panel: `raven-avatar-settings-editor` has
seven, the postprocessor editor has one per filter parameter, and the audio input panel has three. A rule
invented in whichever came first would become the constellation's rule by accident.

Discovered while adding keyboard access to the audio input panel (Juha, 2026-08-28).

## `fetch_document` inlines up to eleven times what `webfetch` would move out of the log

*Cluster: librarian-context · Cost: M — the design is the work · Gate: none · Filed: 2026-08-25 · See also: `briefs/librarian-extension/done/04_librarian-mcp-client-brief.md` → "A second test target: ComfyUI", which needs the same addressing for images sent to a tool*

`scaffold` moves a long tool result into a content-addressed attachment when the tool declares
`fetched_document` in its metadata and the text passes `config.tool_result_attachment_threshold` (4000
characters). The mechanism is generic over tools. `webfetch` declares it. **`fetch_document` does not**, so
its output is inlined into the branch and stays there — and its own ceiling is
`docs_fetch_max_fraction_of_context` = 0.10, about 13000 tokens or very roughly 46000 characters on a
131072-token window. One call can therefore inline eleven times the size at which a fetched *web page*
would have been moved out.

**The asymmetry is half-deliberate, which is why the fix is not just declaring the key.** A web page has no
local copy, so content-addressing it is a gain in itself — the stored text survives the page going away. A
document from the local database *is already a file*; copying it into a sidecar duplicates bytes to buy
nothing but the budgeting.

So the interesting shape is a `text_file` part *referencing the document that already exists*, which would
let `fit_attachments_to_context` re-size it at every wire build instead of freezing one fitted excerpt into
the branch forever. What blocks that today is addressing: `sidecar:` URLs name a copy inside the datastore,
and there is no scheme for "a document in the local database". That is the design work, and it is the whole
item.

Note what the current code does buy, so it is not lost in a rewrite: `fetch_document` fits its answer to the
*remaining* context before returning (`budget_for_fetched_text` / `fit_text_to_token_budget`), so it cannot
run away. The cost is that the fit happens once, against the conversation as it was at fetch time, and the
result then competes with everything that comes after it.

**A related question, answered and closed** (Juha, 2026-08-25): should `chatutil.format_docs_matches` return
content parts rather than one text blob, now that content parts are useful? For search *results*,
no — the structure parts would carry is already carried by metadata, twice: `document_ids` drives the GUI's
document chips through `chat_controller._render_document_reference`, and `fetched_document` drives the
sidecar path above. A third channel for the same information buys nothing, and the model sees identical text
either way once the wire build joins the parts. What parts would uniquely enable is a *non-text* result — a
figure from a paper as an `image_url` part on a VLM — which is a feature worth wanting on its own merits
rather than a tidy-up. The whole-document tool above is where parts would earn their place.

## The context-fill meter reads ~1% on the first visit to a branch whose attachments are not extracted yet

*Cluster: librarian-responsiveness · Cost: S · Gate: none · Filed: 2026-08-22 · Re-measured 2026-08-24, and narrowed against the running app 2026-08-25 · See also: `investigations/prompt-size-cache-relative/`*

On a branch with three attached PDFs, the *first* look at it in a fresh session reads **~1%** for a chat that
is two-thirds full — `1411 tokens` against a true ~88500. The immediate count skips attachments whose text is
not extracted yet, which is what keeps pypdf off the DPG callback thread and is the right trade; but no `~`
covers a factor of sixty.

**It heals itself within seconds, untouched.** Measured 2026-08-25 by screenshotting the readout every two
seconds for 32 seconds while nobody used the app: `~1%` for the first four frames, `68%` for the remaining
twelve. The idle prefill submits the real prompt and its `prompt_tokens` replaces the estimate outright, so
the *automatic* sequence has two states and not three.

**The `~67%` in between is a different path, reached only by changing HEAD.** Switching siblings recomputes
the immediate estimate — and by then the prefill has extracted the attachments, which
`textfilestore.sidecar_to_text` memoizes on the content-addressed filename, so this time the count includes
them. What the estimate *would* say depends on when it is asked, because `invoke` sets
`settings.tokens_per_character` from each call's real usage and the ratio learns the corpus:

| the estimate, recomputed... | ratio | reads |
|---|---|---|
| in a fresh process, nothing sent yet | 0.27 (the default) | ~62% |
| after one prefill on this branch | 0.29353, learned from `88524 / 301589` | ~67% |
| (the backend's own figure, for comparison) | — | 68% |

So the two-stage design works, and the *only* window where the readout misleads is the few seconds between
landing on such a branch and the prefill returning. That is worth closing, but it is a much smaller thing
than "the meter is wrong".

Two directions, cheapest first:

- **Estimate an un-extracted attachment from its sidecar's byte size** rather than counting it as nothing.
  Anything in the right order of magnitude beats 1%, and it keeps extraction off the hot path, which is the
  constraint that started this. Note the ratio is content-dependent — measured across slices of one corpus it
  ran 4.28 down to 3.45 characters per token as prose gave way to reference lists — so this is an order of
  magnitude, not a number to dress up as exact.
- **Extract in the background as soon as a branch becomes current**, so the honest number arrives a moment
  later without blocking anything. Overlaps with brief 12, which persists extracted text and makes the
  question go away.

**Three things earlier revisions of this item said are false**, recorded so they are not re-derived. The
branch was never "43% full", and the estimate does not run 44% high — both came from treating a backend
figure as ground truth, and the investigation has how that happened. Nor does the estimate run 8% low as a
standing property: that was the *cold* ratio, measured in a fresh process before anything had been sent, and
a running app calibrates it away. Each of the three was measured; what was wrong each time was the *scope* —
one process, one moment, one branch — quietly generalized into a claim about the feature.

## Scrolling up with the wheel does not always release the chat view's end-latch

*Cluster: librarian-keyboard · Cost: ? · Gate: none · Filed: 2026-08-27*

Once the chat view is pinned to the end, wheeling up does not reliably unpin it — the view snaps back to
the bottom. The Up arrow key releases it every time, so the latch itself can be let go of; it is the wheel
path that does not always do so.

Worth knowing which way round that is, because it narrows the search: whatever reads "the reader has
scrolled away" sees the keyboard's movement and does not always see the wheel's. `follow_tail` /
`sample_tail_follow` and the pill's own "content arrived while unpinned" tracking are where that decision
lives (`DPGLinearizedChatView`), and `investigations/follow-tail-drift/` is the standing write-up of this
area. Note also that DPG surfaces the three ways a scroll position can move differently — see `dpg-notes.md`,
"Three input paths move a scroll position".

Reported by Juha while live-testing the in-progress-reply-as-a-node work (2026-08-27).

## Ctrl+Left / Ctrl+Right cannot flick between siblings, because each switch re-picks its own target

*Cluster: librarian-keyboard · Cost: S to build, the design is the work · Gate: a UX design, to discuss; not for 0.2.10 (maintainer, 2026-09-30) · Filed: 2026-08-21 · Updated: 2026-09-30*

**Less urgent since the chat graph, where flicking to preview a sibling is easier — but still partly
important** (maintainer, 2026-09-30). It is about where the chat log positions the view and which message the
blue mark attaches to, and the visible case is **Ctrl+T pressed twice often hitting two different messages**
rather than opening and then closing *the same* thinking trace. No good design yet; one to discuss.

**When this lands, re-check the branch-switch glitch's ceiling** (Juha, 2026-08-25). The glitch extends on
each switch and is capped from the first one — 1.5 s at present — so what the cap is *for* is a sustained
run of switches. That run is exactly what cannot be produced today, which means the number was chosen
against a case nobody can currently perform. `DPGAvatarController.glitch` takes `ceiling` as an argument,
so this is a tuning pass and not a rebuild.

Flicking back and forth between two siblings to compare them does not work. Ctrl+Left switches, and then
Ctrl+Right acts on **whatever message the new layout happens to put under the rule** — the branch you land
on decides how tall things are, which decides which message is bottommost-with-a-visible-button-row, which
decides what the next press switches. So the pair is not each other's inverse, and you cannot sit at one
point in the tree and compare its alternatives, which is the whole point of having siblings.

**A consequence of the routing added 2026-08-21**, and the price of making the target follow the eye: the
rule is stateless and recomputed per press, which is exactly right for *starting* an action and wrong for
*repeating* one. Before that change the target was always the last message, which cannot drift — it was
simply the wrong message.

**The shape of the fix is an anchor, and the design is deciding when it clears.** Remember the node a
sibling flick is operating on, and keep flicking that node rather than re-deriving; the questions are what
sets it (the first switch of a run), what clears it (scrolling away? a different hotkey? a new message
arriving? a rebuild that no longer contains it?), and whether the mark should show the anchored node rather
than the derived one while a run is in progress — it would have to, or the screen would disagree with the
keys.

**Read the Visualizer's info panel first** (Juha, 2026-08-21): it has an extensive anchoring system that
does the right thing ~99.9% of the time, and it has already answered the hard half of these questions —
`info_panel._update_info_panel`'s `scroll_anchor_data`, the build-number-stripped tags that let an anchor
survive a rebuild, and `_find_next_or_prev_item` for choosing one. Borrow the shape rather than inventing a
second one; a chat message and an info panel entry are the same problem wearing different clothes.

**Ctrl+T has the same fault, and wants the same anchor** (Juha, 2026-08-26). Toggling a message's thinking
trace changes its height, which changes which message is bottommost-with-a-visible-button-row, which is what
the rule picks — so the mark can move off the message that was just toggled, and the second press acts on a
different one. Flicking a trace open and shut to glance at it is therefore no more possible than flicking
between siblings, and for exactly the same reason. Any anchor built for the sibling case should cover this
one: the set of hotkeys that *repeat* an action on a message is the set that needs it.

Both are instances of a standard that is now written down for the whole project — `raven-style-guide.md`,
"Never lose the reader's scroll position" (Juha, 2026-08-26): no GUI action may cost the user their place
where the corresponding new position is computable. So this item is not really about hotkeys; it is the
chat view's share of that, and the Visualizer's info panel is the implementation to borrow.

Worth settling alongside the stall item below: a rebuild that takes seconds makes a flick feel worse than a
drift, so the two are noticed together even though they are independent faults.

## Switching a chat sibling rebuilds the view on the callback thread, so it eats every key pressed meanwhile

*Cluster: librarian-responsiveness · Cost: M · Gate: none — **wanted mid-term** (Juha, 2026-08-21) · Filed: 2026-08-21 · See also: `briefs/12_derived-artifact-store-brief.md`, on what made the rebuild slowest*

Reported by Juha while live-testing the keyboard mark: switching siblings near the top of a long chat leaves
the scroll hotkeys dead, and the log stays where it was. Neither is what it looks like. The sibling callback
runs `DPGLinearizedChatView.build()` synchronously, DPG dispatches callbacks one at a time, so every key
pressed during the rebuild is **queued behind it** — and the scroll to the switched message only happens at
the end. It is slow, not stuck, and everything arrives at once when the rebuild finishes.

The tell that settles it: the **mouse wheel stays responsive throughout**, because ImGui applies wheel
scrolling inside the frame and it never enters the callback queue. See `dpg-notes.md`, "Hotkeys dead while
the mouse wheel still scrolls".

**This predates the keyboard mark and was always reachable with the mouse** — clicking a sibling arrow did
exactly the same. What changed on 2026-08-21 is that the per-message hotkeys now act on the message you are
looking at, so switching siblings of an *early* message became possible from the keyboard, and early
messages are where the rebuild has the most to redo. Juha's reading, which fits: the switcher was not
stress-tested after PDF attachment support landed.

**The fix is not "make the rebuild faster"** — the slowest part was extracting attached documents, which
no longer happens on this path, and persisting their text is brief 12's.
This one is that a slow rebuild must not silently swallow input: either build off the callback thread, or
say that a rebuild is in progress. The Visualizer already has the second in its info panel dimmer. The same
fault is recorded from the other end in `fdialog.py`'s `_forget_listing`, where a rebuild on close left the
*opening* button looking dead.

## The test suite hung once on Windows CI, in `cherrypick/tests/test_grid.py`

*Cluster: ? · Cost: ? · Gate: a second occurrence — there is nothing to debug from one · Filed: 2026-08-21*

CI run 32485490406, `test (windows-latest, 3.12)`, 2026-08-21: the `Run tests` step sat for fifteen minutes
while ubuntu ×2 and macOS finished in about three, and was cancelled by hand. The `-v` log ends at
`raven/cherrypick/tests/test_grid.py::test_entries_and_navigation_work_through_the_subclass` — its `PASSED`
line carries the cancellation's timestamp, eleven minutes after the line before it, so the stall is in that
test's teardown (`TriageGrid.destroy`, then the window delete) or in the next module's collection.

**The same commit passed on all four runners when re-run**, and no other run has done this. So this is one
observation, not a reproduction, and the code it points at is untouched by that day's work.

**What makes it worth a line at all** is that the neighbourhood has a shape that could produce exactly this.
`ThumbnailGrid.destroy` takes the grid's lock and then reaches the animator (`stop_cursor_pulse` →
`animator.cancel`), while `_CursorPulse.render_frame` runs *under* the animator's lock and calls back into
`paint_cursor`, which takes the grid's lock. That is a lock-order inversion, and it needs two threads to
bite — which a test that never runs the animator should not have, so the theory does not fit the evidence
without something else being true as well. Note it, do not act on it: a fix aimed at an unreproduced hang
is a change nobody can check.

`keyboardmark` had an inversion of the same shape between its pulse lock and the animator's, found while
reading for this one and fixed on the spot (see `join_pulse`). That fix is unrelated to this stall.

**A recurrence will now be loud rather than long**: the CI test job has a 20-minute timeout as of the same
day, so the next one fails with a log instead of running to GitHub's six-hour default.

## The main keyboard offers no zoom, on any layout

*Cluster: keyboard-accessibility · Cost: S, once the keys are chosen · Gate: needs a decision on which keys carry zoom · Filed: 2026-08-21 · See also: `dpg-notes.md` → "A punctuation `mvKey_*` is a US-layout assumption"*

**The misbehaviour is fixed (2026-09-02); the hole is what is left.** `raven-cherrypick` and
`raven-xdot-viewer` used to zoom in on `(mvKey_Plus, mvKey_Add)` and out on `(mvKey_Minus, mvKey_Subtract)`.
Measured on a Finnish layout: **both main-row keys report `mvKey_Minus` (598)**, so `+` and `-` alike zoomed
out. `mvKey_Plus` is 61, a stale pre-2.0 code that cannot fire on any layout, so that half was dead
everywhere. Confirmed twice — by a keycode probe and by Juha's own use of both apps.

Both bindings are now numpad-only, and Librarian's chat graph was written that way from the start, so the
three agree. A key that does the opposite of what it says is worse than one that does nothing.

What remains is the original ask: **layout-stable aliases**, so the main keyboard can zoom at all. The
numpad works and so does the mouse, which is why nobody reported it, but a laptop has no numpad.

**Why this needs a decision rather than a patch:** 598 cannot be reassigned, because on a US layout it is
genuinely the `-` key and must keep meaning zoom out. The same code means opposite things on the two
layouts, and DPG exposes nothing to tell them apart — GLFW's `glfwGetKeyName` would, and DPG does not wrap
it. So the fix is to add layout-stable aliases (letters, function keys) and treat main-row `+`/`-` as a
US-only convenience. Which keys is the open question; both apps already use many letters.

`raven-xdot-viewer` carries a comment saying regular `+`/`-` are unreliable on non-US layouts, three lines
above the binding. It never reached these notes or the other app with the same bug.

Discovered while measuring what a Nordic `/` reports, for the places-panel type-ahead design (2026-08-21).

## Anonymous lambdas where a named callable exists

*Cluster: hygiene-sweep · Cost: S · Gate: none · Filed: 2026-08-18*

`operator.attrgetter` / `itemgetter` for `key=` and similar, `unpythonic.namelambda` where a lambda is
genuinely the right shape but wants a name in a traceback. Found one in `librarian/cleanup.py` while
renaming a getter — `key=lambda entry: entry.sort_key` where `attrgetter("sort_key")` says it exactly —
and there are likely more of the same shape across the tree.

Worth a grep for `lambda` in `key=`, `sort`, `sorted`, `min`, `max` and callback arguments, then judging
each: an anonymous lambda is not wrong, it is just usually not the clearest thing available. The other
cost is a `<lambda>` in a stack trace, where a name would have said which one; an earlier filing (2026-03-30,
from Cherrypick's compare-mode review) suggested starting with Cherrypick and the XDot viewer.

Discovered during the getter/property sweep (2026-08-18).

## FileDialog: a recursive search mode

*Cluster: filedialog · Cost: ? · Gate: a UX design decision · Filed: 2026-09-30*

The find field searches the folder being browsed. A mode that also searches its subfolders would find a
file whose folder the user does not remember — the case that prompted it being the XDot viewer's test graphs,
opened from the repository root without recalling that they live in `raven/xdot_viewer/testdata/`. Raised by
the maintainer during the Yrityspäivä sprint's live testing (2026-09-30); nothing about the design is settled
yet.

## Docstrings that describe a previous version, or argue a design choice at the caller

*Cluster: hygiene-sweep · Cost: L · Gate: none; wants the `agent.py` triage first · Filed: 2026-08-18*

Two related lapses against the rule that a docstring describes the code as it is now and serves the
*caller*, while a design rationale serves the maintainer and belongs in a comment at the code: docstrings
that say what an earlier implementation did, and docstrings whose middle paragraphs argue why a shape was
chosen over the obvious alternative. Both were found in `fdialog.py` on 2026-08-18, in text written the
same day, which is what suggests the habit rather than the instance is the problem.

A grep for history markers (`used to`, `previously`, `no longer`, `formerly`, …) in docstrings finds **121
across 64 files**, and that is a **lower** bound: it only catches the phrasings that name themselves, while
"this was extracted from", "a previous attempt", and plain past-tense narration all pass it. The rationale
half — a design argument sitting in the caller's way — has no grep at all.

Nor can the hits be swept blindly, because the rule has a real exception: history that is load-bearing for
present behaviour, such as a file-format auto-migration that must know the old schema, or a workaround whose
shape only makes sense once the upstream bug is named. Those must survive.

**So the triage wants a reader, and we have one.** `raven.librarian.agent` is a scripting surface over the
agent loop — `turn()` in, a `TurnRecord` out — so a script can walk every docstring in the tree past a local
model and ask the two questions this item is about: does this describe a version that no longer exists, and
is any of it an argument aimed at a maintainer rather than a caller? The output is a work list for a human,
not an edit: the exception above is a judgement call, and so is whether a rationale is worth keeping in a
comment. That turns "read 64 files" into "review a ranked list", which is the difference between an item
that gets done and one that does not.

Worth doing as a deliberate pass rather than opportunistically, because the cost is not the edits: it is
that a codebase carrying many instances *teaches* the pattern to whoever reads it next, agents included,
so the examples in context pull against the rule in CLAUDE.md. That is the argument for fixing it in one
sweep and the reason it will not fix itself.

**A second legitimate exception, for later rather than for this pass: the versioned-note convention.**
`unpythonic` marks a changed contract with *"Changed in vX.Y.Z: …"* and a new one with *"Added in vX.Y.Z."*,
which is history in a docstring that earns its place — a caller may be running a different version than the
docstring describes, so the note tells them which behaviour they have.

That condition does not hold for an app. Raven's users run one version, the one in front of them, and the
CHANGELOG is what serves them; version notes there would be maintenance for a reader who cannot exist. It
*does* hold for the parts of Raven that are library surface — `raven.librarian.agent` (built as a scripting
surface for outside callers), `raven.client.api`, and `raven.common` once it is extracted.

So the decision has a natural trigger and should be taken at it, not now: adopt the convention for the
extracted library when *Extract `raven.common` into an upstream library ("corvid")* happens, and consider it
for `agent` and `client.api` at the same time. Adopting earlier means maintaining notes for callers who do
not yet exist; adopting never means the extracted library ships without the one form of docstring history
its audience actually needs.

Discovered during the FileDialog keyboard work (2026-08-18).

## String quotes: sweep the tree onto double quotes

*Cluster: hygiene-sweep · Cost: mechanical · Gate: none · Filed: 2026-08-17*

The style guide now states the preference (double quotes, single ones only where the value itself contains
a double quote). The tree does not follow it: measured 2026-08-17, `add_argument` alone has 46 single-quoted
flags against 83 double-quoted, so this is a repo-wide inconsistency rather than a few slips.

Mechanical and checkable, which is what makes it safe to do in one pass rather than opportunistically:
`ruff format` normalizes quotes, and the invariant — nothing changed but quote characters — is provable by
comparing the parsed AST before and after, or by `ruff check` staying green on an otherwise untouched diff.
Reading the diff would not verify it; the check would.

Worth doing when nothing else is in flight, since it touches many files and would collide with any open
branch. Discovered while auditing which entry points offer `--log` (2026-08-17): a grep for `"--log"` missed
`raven-cherrypick`, which declares `'--log'`.

## Should `raven/common/__init__.py` re-export its submodules?

*Cluster: hygiene-sweep · Cost: ? · Gate: needs a measurement · Filed: 2026-08-16*

`raven/common/__init__.py` is empty, so none of the 17 submodules under it are re-exported. Juha's read is
that this is an oversight (2026-08-16); the fleet convention is a star-import re-export per submodule, and
`pyproject.toml`'s per-file-ignores already allow `F401`/`F403` in `__init__.py` for exactly that.

**Two things have to be settled before changing it, and the first may dissolve the item.**

- **It may not be an oversight.** `CLAUDE.md:414` prefers dotted imports — `import module` +
  `module.func()`, with an alias where the name is ambiguous. Under that convention nothing ever writes
  `from raven.common import X`, so a re-export buys only REPL star-import convenience, which `CLAUDE.md:413`
  already provides at the *module* level via `__all__`. If the dotted-import rule is the real intent, the
  empty `__init__.py` is consistent with it and should stay, with a comment saying so.
- **The import cost is real and unmeasured.** `common/deviceinfo.py:14` imports `torch` at module level, and
  `nlptools` pulls the NLP stack. An eager star-import makes every `import raven.common` pay for all of it,
  including on CLI startup paths that currently touch only the light modules. Measure `python -X importtime`
  on `import raven.common` as-is versus with the re-exports in, and check which entry points import the
  package at all, before deciding.

A middle option if the measurement bites: re-export only the dependency-light modules and leave the heavy
ones to dotted imports. That is a defensible split, but it is an asymmetry a future reader will trip over,
so it needs the reason written at the site.

## Rename the distribution to `raven-lab` — before the first PyPI upload, not after

*Cluster: ? · Cost: S · Gate: 0.2.12, and hard-blocking the first PyPI upload · Filed: 2026-08-14*

`pyproject.toml` still says `name = "raven-visualizer"`. The name was **settled on 2026-08-12** — the
distribution is `raven-lab`, the import package stays `raven` — but that decision was recorded in
`## Declined` and no item was ever filed to carry it out. `Declined` is the anti-re-litigation section, so
a decision parked there reads as closed work; this is what that looks like when it goes wrong. (That entry
has since been folded into this one, its user-facing half already living in the repo-root `README.md`,
under "The Raven constellation".)

**Why the qualified form**, kept here so the choice is not re-argued while the work is still open: `raven`
on PyPI is Sentry's legacy client — 187 releases, none yanked, still installable, and its wheel ships a
top-level `raven/` — so the index name is squatted by a tombstone and cannot be had. `raven-lab` → `raven`
is a qualified form of the same name rather than an opaque mapping like `cv2` from `opencv-python`; the
qualifier exists only because the index forced it. *lab* because Raven is one, a reading that survives a
change of application area where the "lab computer" framing in
`briefs/design/product-identity-sketch.md` explicitly may not. The import collision is real but confined to
shared environments, and the venv requirement is the mitigation — already stated in the repo-root
`README.md` under "The Raven constellation", which is where a user meets this and why nothing more is
needed in the docs.

**The gate is hard, and it is also not imminent.** A distribution name cannot be corrected after publishing
— the old name stays on the index forever, and anyone who installed it keeps a package that is no longer
the one being developed. So this must land before the first upload, and it is cheap only while that is
still true.

**But whether there is ever a PyPI upload is now itself an open question** (Juha, 2026-09-08): it is a nice
ideal, and it is not clear that it makes sense for a constellation carrying this much of an ML stack, where
the install is the hard part and an index entry solves none of it. Packaging does want looking at — several
other items ahead of it first. So the version on the gate is a placeholder for "before we publish, if we
publish", and this item should not be read as blocking a release.

Raised in priority by Juha, 2026-08-14, on noticing the name had begun leaking into runtime code: the
`--qr` overlay reads `importlib.metadata.metadata("raven-visualizer")`, and every such call is another site
that has to be found later. **That one is no longer hypothetical** — it shipped 2026-08-25 as
`raven.common.gui.qroverlay._DISTRIBUTION`, which is at least a single named constant rather than a literal
at the call site.

**The trap: `raven-visualizer` is also the console script, and that must not change.** The app is *called*
Raven-visualizer, and the name appears throughout `README.md`, `raven/common/logsetup.py`,
`raven/visualizer/config.py` and `raven/visualizer/importer.py` in exactly that sense. Checked 2026-08-14:
**only `pyproject.toml` line 2 is the distribution name.** A find-replace across the tree is the wrong
move and would rename the app.

Do at the same time, since they are the same decision: the sibling item recording that the *fleet* name
`corvid` is likewise taken, and the distribution there is `corvid-lab`.

## Find a UI font that renders subscripts *and* has symbol coverage

*Cluster: markdown-renderer · Cost: M · Gate: ? · Filed: 2026-08-14 · See also: `briefs/reference/font-glyph-coverage.md`*

**Aimed at 0.2.13** (decided 2026-12-01; moved on a release 2026-12-03). Candidates to run through the two checks below, none of them checked yet:
Noto Sans (OFL; covering every script is that project's stated goal), DejaVu Sans (Bitstream Vera license, very broad
coverage), Source Sans 3 and IBM Plex Sans (both OFL). The hydrogen corpus shows the cost of waiting: chemistry
writes subscript `x` (U+2093) often, and every one renders as a missing-glyph box.

Neither shipped font is satisfactory, and the measurements make the tradeoff exact (2026-08-14, tables and
script in the reference doc):

- **OpenSans**, the default, renders subscripts correctly — below the baseline, distinct from superscripts
  — and has **no dingbats whatsoever**: no arrows in any direction, no triangles, no check mark, no cross,
  no warning sign, in 1010 glyphs. It also lacks subscript `x` (U+2093), which chemical formulae want.
- **InterTight** has all those symbols, and 28/29 of the subscript block against OpenSans's 22/29 — and
  **draws subscripts at superscript height**, `two.subs` and `two.sups` being identical outlines in
  identical positions. H2O renders as H²O. Disqualifying for a research tool.

So a UI label wanting an arrow currently gets `»` instead (`filelisting.format_kind`), and anything wanting
a check mark or a warning sign has to go through the FontAwesome icon font — which, since binding a font
applies to the whole widget, cannot mix a glyph with prose.

**What a candidate has to pass**, both mechanical, both scripted in the reference doc:

1. Subscript and superscript glyphs at *different* vertical positions. Compare the bounding boxes of
   U+2082 and U+00B2; identical bounds is an immediate reject, and is the check that would have caught
   InterTight before it shipped.
2. The subscript block U+2080–209C including U+2093, the superscripts, and the symbols in the coverage
   table — arrows at least.

Licensing has to allow redistribution, since Raven ships its fonts. Worth checking whether a *pair* is the
answer instead: a text font that renders correctly, plus a symbol font bound to the widgets that need one,
which is what the FontAwesome path already is in miniature.

**This is a font-coverage problem, not a renderer one** (from an earlier filing, 2026-06-03, merged here):
`raven.common.gui.fontsetup` serves both plain DPG text and the vendored Markdown renderer, so a glyph is in
the atlas for everything or for nothing — and the Visualizer wants these in labels and tooltips, which never
go through the renderer. Nor is the Unicode range the gap: DPG builds atlas ranges automatically, so a
loaded font offers whatever its TTF carries.

## A file-type icon set of our own, covering the formats Raven actually opens

*Cluster: filedialog · Cost: M · Gate: **soon** — a possible licence violation in what the wheel redistributes (maintainer, 2026-09-30) · Filed: 2026-08-14 · See also: `briefs/done/researchers-night/done/filedialog-thumbnails-brief.md`*

**Updated 2026-09-30 (maintainer).** Resolve this soon, for the licence reason below. The set should also
gain separate icons for the document formats Raven supports — PDF, DOCX, PPTX and the OpenDocument ones —
which now share generic icons. Two routes: **generate** the set (Qwen-Image 2.1 7B can produce RGBA), or
find a **permissively licensed set** that may be redistributed. Either way it needs a fairly high source
resolution, since the thumbnail grid zooms icons to 128 px, with GPU Lanczos doing the best a resampler can.
Generating from scratch is the "new set" route below, not an upscale of the icons8 art.

`raven/vendor/file_dialog/images/` is the upstream set, and it has no icon for a **presentation**
(`.pptx`, `.odp`) or a **spreadsheet** (`.xlsx`, `.ods` — support planned, see "Spreadsheets in the docs DB
and attachments"). Both currently fall back to the generic document, which is not wrong so much as
uninformative: Raven's document database reads presentations today, so they are a format a user picks here
rather than an exotic one.

Since `file_dialog` is a fork in all but name (see `raven/vendor/README.md`), there is no upstream to stay
compatible with, and drawing our own set is open.

**And the current set is not ours to redraw from.** Checked 2026-08-14: `raven/vendor/file_dialog/README.md`
credits them to **icons8, "3D Fluency"** (https://icons8.it/icons/3d-fluency). The upstream repo's MIT
licence covers its *code*; the icons carry that separate credit, so they are third-party assets under
whatever icons8's terms are, and "the repo is MIT" does not reach them. Raven ships them in the wheel.

That decides between the two ways of getting a 512×512 set (weighed with Juha, 2026-08-14):

- **Upscaling the existing icons with a generative model** would keep the look, and is the *legally* worse
  option: an AI upscale is a derivative work of an icons8 asset, so it inherits whatever the original
  permits rather than escaping it. Anyone taking that route has to read icons8's terms first, not after.
- **Drawing a new set from scratch** costs the same day or two, covers the missing formats by construction,
  and removes a third-party asset dependency from the wheel instead of deepening it.

So: **new set**, and the licensing is a second reason on top of the missing formats. Neither is v1.

**Do it once, for both sizes.** `filedialog-thumbnails-brief.md` already asks for a 512×512 tileset so the
grid view can show non-image files as tiles; the row icons are the same concepts at 16×16. One design pass
producing both is a great deal less work than two, and is the only way they end up looking like one set.

What the set has to cover is not a fresh decision: it is the `_ext_icons` table in `fdialog.py`, which now
runs to ~110 extensions in sixteen groups, plus the two missing ones above. Worth reviewing whether some of
those groups should split while drawing them — model weights currently share the shared-library icon, which
was a judgement call rather than an obvious grouping.

**Generate at 512 and downscale.** DPG does not average when it draws a texture smaller (bilinear, no
mipmaps: `investigations/dpg-texture-filtering/`), so every size below the source has to be resampled with
Lanczos rather than handed to DPG; the brief covers the mechanics.

**The grid view makes the size gap visible right now** (Juha, 2026-08-14, from a folder of mixed documents).
Only three of the 34 assets are 94×94 — `folder`, `document`, `big_picture` — and the rest are 16×16, so at
a 128 px tile the first group is a 1.4× enlargement and looks deliberate while the second is 8× and looks
like a mistake. The tell in a real folder: a PDF falls through to `document` (94 px, crisp) while a `.txt`
or `.md` gets `note` (16 px, mush), so the same listing shows both, side by side, in the same size tile.

A cheap partial fix exists and was **not** taken: mapping `note` to the large `document` for tiles only
would remove the commonest blurry case, at the cost of a text file and a PDF becoming indistinguishable.
That is trading one visible wrongness for another, in a feature whose whole point is telling files apart by
looking, and the real set is close enough that it is not worth spending the distinction.

## The semantic map's mouse interaction deserves a UX pass

*Cluster: ? · Cost: ? · Gate: none · Filed: 2026-08-20 · See also: "Annotation tooltip build makes the selection pulsation choppy on a large dataset"*

Raised by Juha (2026-08-20) as worth revisiting later, not now. The plotter's own help panel lists the
bindings — pan on middle-drag, zoom-region on right-drag, reset on double-click, select on LMB-hold, and
Shift/Ctrl+LMB to add and subtract — so the vocabulary is there; the question is whether it is the one a
person reaches for. Juha's own note is that he *thinks* there was a middle-mouse mode he ended up not
using, which is worth taking as a symptom rather than as a fact about the bindings: a mode nobody reaches
for is either the wrong mode or an undiscoverable one.

One concrete datum from driving it: **LMB-hold selection did not respond to a synthetic press-move-release**
and only took with a deliberate pause after the press. That may be a `xdotool` timing artifact and may be a
real dwell threshold; it was not chased. If it is real, it is felt by a person as a drag that sometimes does
nothing.

Not a blocker for anything: `F9` (and the full-frame toolbutton) selects all visible datapoints, which is
what a demo or a test wants anyway.

## Annotation tooltip build makes the selection pulsation choppy on a large dataset

*Cluster: ? · Cost: ? · Gate: ? · Filed: 2026-08-14*

Observed by Juha on a ~12k-entry dataset (`out.pickle`, hydrogen abstracts), live: moving the mouse over
the plot builds the hover annotation tooltip, and while that runs the selection-pulsating animation
visibly stutters. Small datasets do not show it.

**It is already on a background thread** — checked rather than assumed, because that is the first thing
anyone will want to rule out. `annotation.update` submits `_render_worker` as a `bgtask.ManagedTask`
through the module's own `TaskManager`; nothing about the build runs on the GUI event thread. So the
obvious fix is not available, and re-checking this costs nothing to skip.

What is left is a *contention* explanation rather than a *scheduling* one: the worker builds DPG widgets
in a loop, which is Python-side work holding the GIL in small bites, while the render loop needs the GIL
every frame to advance the pulsation. That is plausible and **unmeasured** — do not write it down as the
cause without checking.

What would settle it: `py-spy top --pid <visualizer>` while hovering over a dense region, to see where the
render thread is actually waiting. Note that needs `kernel.yama.ptrace_scope=0`, which needs a password,
so the user has to run the sysctl. If it is GIL contention, the lever is making the tooltip build cheaper
rather than moving it — the existing item *Annotation tooltip help section rebuilt every time (could be
static with show/hide)* is the obvious first cut, since the help section is identical on every rebuild.

## Replace `torchaudio.functional.resample`, and drop torchaudio

*Cluster: dependencies · Cost: S · Gate: none; low priority since 2026-10-01 · Filed: 2026-08-10 · See also: "GPU-accelerated install on any OS and GPU, without editing `pyproject.toml`"*

**torchaudio no longer holds torch back — measured 2026-10-01.** In a scratch venv with CPU torch 2.14.1
beside torchaudio 2.11.0, `raven/common/audio/tests/test_resample.py` passed 16 of 16 with none skipped (the
module `importorskip`s torchaudio, so a skip would have hidden an import failure). The compiled extension
loaded too — the wheels are `abi3` builds against torch's stable ABI — and `forced_align`, a compiled op, ran.
That matches upstream's README since the 2.11 release: it "works with `torch` 2.11 and with every future
`torch` release", and the project is now in a maintenance phase, one release meant to outlive torch versions
rather than a paired release per torch. Our own call would not have depended on it anyway: `resample` and its
two kernel helpers are pure torch ops.

**So what is left is a maintenance-mode dependency carrying one function.** Worth replacing when convenient,
on the grounds that a dependency in maintenance mode may stop shipping wheels for some future platform or
Python, but nothing currently forces it.

**The exposure is one function.** Production use is `raven/common/audio/resample.py`, a thin wrapper over
`torchaudio.functional.resample`, called from `stt.py` for Whisper input. Everything else is two tests behind
`pytest.importorskip`.

**The replacement is already installed.** `scipy` is a dependency (for Visualizer's KDTree), and
`scipy.signal.resample_poly` is polyphase resampling of the same family. If its quality is not enough,
`soxr` is the dedicated alternative — small wheel, no torch — but try scipy first since it is free.

**The one property that would be lost** is device-agnosticism: the wrapper's docstring says it follows the
tensor's device, and scipy is CPU-only. Almost certainly not load-bearing — speech-length audio resamples in
milliseconds on CPU, and the call sites are Whisper input at 16 kHz and TTS output around 24 kHz — but
measure rather than assume. `raven/common/audio/tests/test_resample.py` already works to a tolerance (±2
samples of rounding slack), so a backend swap is testable against what is there.

**What it buys: the `[cuda]` extra's version-alignment problem goes from three packages to two.** It no longer
buys newer torch: the `torch==2.11.0` pin in `pyproject.toml` was added on 2026-08-10 because of torchaudio,
and with torchaudio forward-compatible that reason is gone, so moving torch is now its own decision whether
or not this item is done.

**The cost to state honestly**: nothing touches lipsync today, but the escape route from Kokoro would have
used `torchaudio.functional.forced_align`. `TODO.md` re-scopes that to an acoustic model from `transformers`
plus an in-house alignment step. Since `forced_align` still runs under current torch, keeping torchaudio
until that bridge is designed is a legitimate option rather than a risk.

## `chat_controller` is not importable without the ML stack

*Cluster: dependency-hygiene · Cost: M, possibly L · Gate: after the MCP client (deferred 2026-10-09; moved off 0.2.10 once measured, 2026-10-01) · Filed: 2026-08-12*

**Measured 2026-10-01, and spaCy is one link of many.** Importing `chat_controller` with every package CI
lacks replaced by a stand-in module recorded which Raven modules import each one at module level:

| Raven module | packages CI does not install |
|---|---|
| `librarian/hybridir.py` | `bm25s`, `chromadb`, `watchdog` |
| `common/nlptools.py` | `spacy`, `flair`, `transformers`, `sentence_transformers`, `emoji` |
| `client/api.py` | `spacy` (one return annotation; `nlptools` for `deserialize_spacy_docs`) |
| `common/audio/speech/tts.py` | `kokoro` |
| `common/audio/codec.py` | `av` |
| `common/audio/player.py` | `pygame` |
| `common/hfutil.py` | `huggingface_hub` |
| `vendor/tha3/util.py` | `matplotlib` |

**A lower bound**: the probe stopped at an annotation its stand-ins could not evaluate, so links further
down are unseen. Without stand-ins the first failure is `hybridir`'s `watchdog`. Each fix is an import moved
behind the function that uses it, and each such move risks breaking something that relied on the import
having happened, which is what makes this a sweep rather than one change. The gain is CI coverage for
`test_chat_controller.py`; nothing user-visible.

Same anti-pattern as the just-completed *Lazy `api.initialize` in `llmclient` and `hybridir`*, one layer up:
`chat_controller` reaches the full ML stack through the avatar client, so `test_chat_controller.py` has to
skip on the module under test and its pure datastore helpers can only run on a dev machine.

**Now that the GUI tests run in CI, this is the only thing keeping the controller out of it** — and those
helpers are exactly the code the chat graph view and the open-a-datastore work will build on. Same fix
shape: move the side-effecting import behind the seam that already exists.

## Audit what the built wheel actually contains

*Cluster: ? · Cost: S · Gate: 0.2.12, with the first PyPI upload · Filed: 2026-08-12*

**The 83% case is fixed** (2026-08-12): `**/00_workfiles` is excluded, taking the wheel from **107 MB to
14.4 MB**, 7.5× smaller. Those were editing masters — GIMP `.xcf`, source SVG, camera originals — which
belong in git and have no business in an installed wheel. What follows is what has *not* been checked, plus
the standing question.

**The audit of the remainder, same day.** Of 14.4 MB: `raven/avatar/assets` 8.1 MB (over half),
`raven/vendor/anime4k` 3.24 MB, fonts 2.17 MB, Python 3.78 MB. Of the anime4k share, 2.18 MB is `.glsl`
kernel source the PyTorch port extracts from — load-bearing. Fonts and Python are fine.

**Two candidates remain, ~4 MB together, and they are different kinds of decision.**

- **`raven/vendor/anime4k/images/6486130.png`, 1.04 MB — a rule, like the workfiles.** Checked 2026-08-12:
  the only reference is inside the module's `__main__` demo block, next to a `wget` comment giving the URL
  it came from. No Raven code path loads it. **The confirmation step belongs in the audit**: check nobody
  uses that demo block as a manual benchmark before excluding — a demo whose own comment says how to
  re-download the input is otherwise a clear cut.
- **Backdrops, 5.3 MB for three — settled: ship them at full size** (Juha, 2026-08-12). Measured:
  `cyberspace.png` 1920×1080 at 2.89 MB; `anime-plains.png` and `study.png` 1344×768 at 1.46 and 1.20 MB.

  *An earlier draft argued these were oversized, reasoning that the avatar canvas is 512×512 so the pixels
  are discarded at load. That was backwards.* The 512×512 is THA3's *character* input; the backdrop fills
  the **window**, which is 1080p or larger, and the pipeline upscales after posing. So 1920×1080 is
  correctly sized. The two 1344×768 backdrops are technically under-sized for a 1080p display and get
  upscaled, but they look fine in practice — that resolution is simply what the generator produced.

  **And full resolution is required, not merely harmless**: the backdrop blur is a *user toggle*. Were it
  always on, these could ship pre-blurred and much smaller. The optionality is what forces shipping the
  source at full fidelity, since a user who turns blur off gets whatever detail is actually there.
  Generalizes: **any optional downstream transform means shipping the untransformed source.**

**One dangling reference created by the fix**, worth knowing rather than fixing: `raven/avatar/README.md`
points at `animefx.svg` under `00_workfiles` as a drawing guide. It is a link for a repo reader rather than
a file the package opens, so it works where it is actually read and dangles only for someone reading that
README out of `site-packages`.

**A standing check is the real output here.** The failure is silent: a build that quietly grew by 100 MB
looks exactly like one that did not, which is the linter-canary problem again. The release procedure could
compare wheel size against the previous release and flag a large jump.

## Librarian: open a chat datastore other than the configured default

*Cluster: ? · Cost: ? · Gate: with subagents, `briefs/roadmap.md` · Filed: 2026-08-11*

**A second use, 2026-10-01** (maintainer): examining a subagent's log, which would naturally come back as a
chat datastore, beside the agent's final reply as a message part.

Librarian loads one datastore, fixed at `librarian_config.llm_datastore_file`. There is no way to open
another from inside the app.

**The motivation is the scripting surface.** A scripted run can generate a datastore on a specific topic —
scripted questions, the model's replies, in Raven's native format. Librarian already reads that format, so
opening one turns it into the **results browser for scripted experiments**: branching, thinking traces and
tool calls all rendered by the UI that already knows how, instead of read by squinting at JSON. That is a
capability rather than a convenience, and it is the reason to do this rather than the general-purpose "open
a file" argument.

**Scripted datastores are self-contained, and the existing type distinction is what makes them so** (settled
by Juha, 2026-08-11). A plain `Forest` carries *in-memory* sidecars, so attachments work identically within
a run and only their lifetime differs — nothing dangles, because nothing outlives the process and there is
no artifact to open later. Persistence is opted into by handing the scripting layer a `PersistentForest`,
which already carries a sidecar directory. So the sidecar concept is uniform across both and the attachment
path does not branch on forest type.

*Interaction to keep in mind*: a per-document pass over a large corpus would hold every document's bytes for
the life of the run under in-memory sidecars. Two exits, and the second is the better default — persist to a
`PersistentForest` when the run is worth keeping and resumable, or **reset between documents**, which is the
shape `pdf2bib` already had. The reset is not only a memory fix: a map stage processes documents
independently, so a fresh forest per item also gives isolation, with bounded memory falling out of the
correct semantics rather than being arranged for.

**Sidecars are a cache, not the record.** Repeatability rests on the user's own files plus the script: an
in-memory run reproduces by supplying the same files again, at the cost of reprocessing them. The
content-hashed sidecar naming means materialization is deterministic, so re-running writes identical
sidecars rather than a second copy.

**The datastore claim is per-datastore, and read-only opens do not take one** (settled 2026-08-12). The
interprocess claim added that day is keyed to the datastore rather than to the app, so two Librarians on
*different* datastores coexist — which is what makes this item workable at all. A read-only open writes
nothing and therefore claims nothing: inspecting a generated run must not lock out the process still writing
it, which is exactly the case a scripted experiment plus a Librarian window creates.

**It is not just swapping a path.** The sidecars directory is derived from the datastore's name, so
attachments move with it; HEAD, the chat view and any open graph view all need rebuilding; and the current
datastore has to be persisted before the swap.

**Both modes wanted** (Juha, 2026-08-11) — they have different uses. A generated datastore is a research
artifact, and opening it read-write means a stray keystroke mutates a measurement, which is the concern
`investigations/README.md` states about apparatus staying as it was run. But opening one to continue a
scripted conversation by hand is a real use too. So the questions are how the mode is chosen and how it is
enforced:

- **Enforce at the datastore layer, not the GUI.** Disabling the send button is not read-only — autosave,
  HEAD moves, sidecar writes and the cleanup flow all have their own paths. One gate low down in
  `PersistentForest` is what holds; disabled controls are the affordance on top of it.
- **Let the artifact carry its own default.** A flag in the datastore, set when a scripted run generates
  one, means it opens safe regardless of who opens it or whether they remember — overridable at open time
  for a deliberate edit. Better than an open-time-only choice, where the protection depends on recalling
  what kind of file this is. **A requirement on the producer side**, to be picked up when this is built:
  `raven.librarian.agent` sets the read-only flag on the datastores it writes, with the caller able to
  choose and **`True` as the default** — scripted output is a measurement unless someone says otherwise.
- **The mode must be visible while open**, not confirmed once at open time. An invisible read-only either
  gives false confidence, or makes one hesitate to type in a datastore that is in fact writable.

Read-only is also the cheaper path — no autosave, no persisted HEAD moves, no attachment writes — so the
safer default is the smaller implementation, which is not usually how that goes.

**Interacts with autosave.** Periodic autosave (`appstate.start_autosave`, since 2026-09-15) writes to
whatever is open, so it has to know whether the current datastore is writable.

**A new use site for `FileDialog`**, so it inherits whatever comes of *FileDialog: reduce per-use-site
boilerplate*. A recent-datastores list follows naturally once swapping works, and both the graph view and
*browse all attachments* are scoped to "the datastore" — they inherit whichever is open, with no extra work
if the swap rebuilds cleanly.

## Reconcile a bibliography against the papers actually on disk

*Cluster: papers · Cost: L · Gate: ? · Filed: 2026-08-13*

A researcher accumulates two things that never quite line up: a bibliography file, and a directory of the
documents themselves. Nothing connects them. Which `.bib` entries do I actually have? Which files on disk are
not in any bibliography? For a given entry, where is the paper?

**The interesting half is the part no lookup service can do.** A working researcher's older references are
substantially works that are *not on the public internet* — out of print, institutional reports, conference
proceedings that predate the web, material behind a library rather than a DOI. For those, no arXiv or
Crossref query resolves anything, and the only source of metadata is the document in the directory. The same
material is disproportionately **scanned rather than born-digital**, so it has no text layer either, which
puts OCR on the path (see the ingestion cluster's "Text out of images").

So the shape is: match entries to files, then use the matched file to fill in what the bibliography lacks —
**abstracts above all**, since an abstract is what makes an entry findable by anything other than its title,
and it is exactly the field that hand-made `.bib` entries omit. A corpus whose entries carry abstracts is a
corpus Librarian's retrieval can actually reach.

**Most of the parts exist**: `docextract` reads the documents, `papers.pdf2bib` already derives BibTeX from a
PDF, `hybridir` indexes and retrieves, and `papers` has the arXiv path for the subset that *is* online.
Missing are the matching itself (fuzzy title/author against filenames and extracted text, which will be
imperfect and must say so), OCR for the scans, and a review surface — a match proposed from a scan of a 1970s
report should be confirmed by a human before it rewrites a bibliography.

**The match runs both ways, and both directions have content.** Entries with no document on disk (a
19th-century paper cited from a later source, never obtained) and documents in no bibliography are each a real
finding, and neither is a superset of the other.

**But "entry without a document" is not automatically a gap to fill**, which is the wrinkle that stops this
being a simple set difference. A bibliography accumulates entries that were never read: references added on a
reviewer's suggestion, cited because the review asked for them rather than because they bear on the argument.
A report that lists those beside genuinely missing sources — the ones the author looked for and could not get
— buries the second kind in the first. Worth a distinction in the output even if the tool cannot always tell
which is which; "cited but never held" is at least a category the user can sort into.

Worth deciding early: whether this writes back into the user's `.bib` at all, or only ever emits a *proposed*
merge for them to apply. Rewriting a bibliography in place is the kind of operation that has to be right the
first time.

## Librarian: a builtin tool that runs a sub-task as a sub-agent

*Cluster: ? · Cost: ? · Gate: the prioritization session · Filed: 2026-10-01 · See also: `briefs/design/corpus-interrogation-sketch.md` (the multi-agent passage), "Agent skills for Librarian", "Librarian: open a chat datastore other than the configured default"*

Let the model hand a sub-task to a sub-agent: a fresh chat with a scoped prompt, driven by
`raven.librarian.agent`, which may run several turns — the main agent can ask follow-up questions once the
first answer is back. The result comes back to the main chat, and the sub-agent's transcript is kept.

Decided in the corpus-interrogation sketch (2026-08-11), recorded there and nowhere the TODO lists reach:

- **A builtin tool, not only the scripting surface.** Scripting-only means the user decides to decompose a
  task; a tool means the model can.
- **One at a time, never in parallel** (maintainer, 2026-10-01), Raven being a local tool.
- **The transcript is kept**, probably as a `PersistentForest` with its own sidecar directory, since the
  follow-up questions are where the reasoning is. Opening another chat datastore is how it would be read.
- **One tool call costs many turns**, so it meets the tool-call budget work.

## Agent skills for Librarian (natural-language workflows over the document database)

*Cluster: ? · Cost: ? · Gate: none; built with the MCP client (brief 04) · Filed: 2026-08-11 · See also: `briefs/roadmap.md`, *Agent skills**

**Part of the MCP build** (maintainer, 2026-10-19), where it was wanted shortly after it (2026-10-01): MCP
gives the tools, and skills tell Librarian how to use them — the material that does not belong in a tool's
docstring. The lab's MCP demo needs both.

**Drafted as `briefs/agent-skills-brief.md`** (2026-11-10). **v1 is prose-only** (maintainer, 2026-11-10).
What stays here beyond that brief is **bundled scripts**, which wait until per-call approval exists, since a
script is code the model runs on your machine (see stage three below).

The Agent Skills open standard (https://agentskills.io) — originally Anthropic's, now adopted across a range
of agent products. A skill is a folder with a `SKILL.md` carrying metadata (`name`, `description`) plus
instructions, optionally bundling scripts, references and templates.

**Why it belongs in a librarian, given that Librarian is deliberately not a generic agent harness**: MCP and
skills solve different problems, and the hype conflates them. **MCP is capability supply** — a plugin
surface giving the agent tools. **Skills are procedure over whatever tools exist** — natural-language
scripting on top of the building blocks. For a digital librarian that means the user can describe custom
workflows over their own document database, without either party writing code.

The standard loads skills by progressive disclosure: *discovery* keeps only names and descriptions resident,
*activation* pulls the full `SKILL.md` when the model judges that a task matches, *execution* follows the
instructions. That is a different mechanism from the lorebook's keyword triggers (brief 05); see the brief.

**Stage three is where the line falls.** Executing a skill's bundled scripts is third-party code running
in-process. The position: **instructions-only by default, scripts behind an explicit opt-in**, treated like
the trust decision that MCP servers and `tools_enabled` already are. What is genuinely ruled out is a *GUI*
plugin surface, which the standard does not ask for. (An earlier draft of this note said instructions-only
with no scripts at all, resting on brief 15's "no plugin system, no workflow DSL, no orchestration layer" —
a line whose three prohibitions are unpicked in `briefs/design/corpus-interrogation-sketch.md`, "The scope
boundary this sits against, restated". This item was the first thing to test them.)

**A worked example to design against** (2026-08-13). "Go through my paper pile, say which field of science
each one belongs to, and give me something I can move the strays out with." That is a real request, made of a
real pile, and it is squarely the shape this item is about: a procedure over the documents the user already
has, described in a sentence, that no fixed feature would have anticipated.

It was carried out by hand as a script, which is what makes it useful here — the script is the thing a skill
would have to stand in for. See `investigations/agent-batch-classification/`, and note what the script does
that a naive "let the agent loop over the files" would not: batching for cost, index-keyed answers so a short
reply is detected rather than silently misaligning, resumability across an hour-long run, and an escalation
path computed in Python rather than delegated to the model's own confidence — that last because the model's
confidence was highest exactly where its input was emptiest.

The lesson for the design is not that skills need those four features. It is that a skill which merely
*describes* the workflow will produce the naive version, and the naive version fails in ways the user cannot
see. Whether the difference belongs in the skill's instructions, in bundled scripts (stage three, hence the
trust question above), or in richer building blocks for skills to call, is exactly what the design session
has to settle.

## Give the assertions that could pass vacuously a negative control

*Cluster: testing · Cost: L · Gate: none — needs a judgement per test, not a pattern match · Filed: 2026-08-24 · See also: `raven/common/gui/tests/test_utils.py::test_a_park_has_to_be_renewed_every_frame_to_hold`*

A test whose expected outcome is also the *default* outcome passes whether or not the mechanism it names
ever engaged, and looks identical either way. The fleet rule already says to run a new test against the
old behaviour and confirm it fails — but that is a check performed once, and a fixture can stop
discriminating afterwards without anything reporting it.

**The pattern to spread** is in `test_a_park_has_to_be_renewed_every_frame_to_hold`: assert that the
*control* condition produces the opposite outcome, before asserting the treatment produces the expected
one.

```python
assert min(parked_once[1:]) < edge, ("nothing was clamped, so this fixture cannot tell a renewed "
                                     "park from an abandoned one")
```

It earned itself on 2026-08-24 — the test had inherited a viewport built for tests that never map one,
nothing was ever clamped, and the guard named its own fixture rather than letting the next assertion pass
for the wrong reason.

**Scope, measured 2026-08-24:** 2766 test functions across 51 modules. Grep signals about 288 assertions
of the "unchanged / still / stays / == 0 / is None" shape and about 217 single-element fixtures — the two
overlap, and both over-report, but the order of magnitude is a few hundred candidates.

**This cannot be swept mechanically**, which is the whole reason it is filed rather than done. A control
belongs where a passing assertion could be explained by "the mechanism never engaged" — boundary
comparisons, clamping, ordering, filtering, cache hits, timeouts, retries. It is noise on an assertion
whose failure mode is a wrong *value*. Adding one everywhere would produce guards that are themselves
vacuous, which is worse than none: it spends the reader's attention and buys nothing.

**Suggested method**, so this is startable cold: go module by module rather than by grep hit, since the
question is about what each fixture can distinguish and that is a property of the module's setup. Start
where fixtures are shared across many tests — `test_fdialog.py`, `test_tablecursor.py`,
`test_thumbnailgrid.py`, `test_chattree.py` — because one under-sized fixture there silently weakens
every test using it, which is exactly what happened in `test_utils.py`. The control's message should
accuse the fixture, not the code.

## `systemd-coredump` truncates a core from the heavier test runs

*Cluster: testing · Cost: S · Gate: needs root, and is machine setup rather than a repository change · Filed: 2026-08-13 · Updated: 2026-08-24*

**Whether the core is readable depends on which command produced it**, and the margin is not large.
`systemd-coredump` defaults to `ProcessSizeMax=2G` / `ExternalSizeMax=2G`. Peak RSS, measured 2026-08-24
with `/usr/bin/time -v`:

| run | peak RSS |
|---|---|
| `pytest -m "not ml"` | 2.43 GiB |
| `pytest` (the `ml` group included) | 5.63 GiB |

The `ml` tests load their models **in-process** — all four modules import `raven.common.audio.speech.stt`,
`...tts` or `raven.common.nlptools` directly, none of them goes to Raven-server — so Whisper, Kokoro,
spaCy, Flair, transformers and sentence-transformers are all resident at once, and that is the ~3.2 GiB
difference. A full `--run-gui` dumps *truncated*: 1.2 GB in which all 155 frames resolve to `??`. The
readable trace below came from `pytest -m "not ml" --run-gui`, so the documented repro is also the one
that yields a usable core.

Note that RSS is not what the cap measures — a core omits file-backed pages, which is most of the 2.43 GiB
(torch, cupy, spaCy's compiled pipeline, DPG are all shared objects). Weights loaded through `torch.load`
are anonymous and *are* dumped, which is why the narrower run stays under and the full one does not.

Raising both limits in `/etc/systemd/coredump.conf` removes the question, and the headroom above is thin
enough to be worth doing rather than relying on:

```
[Coredump]
ProcessSizeMax=8G
ExternalSizeMax=8G
```

Needs root, and is machine setup rather than a repository change — noted here because this item is where
somebody will next reach for `coredumpctl` and find it hands back nothing.

**The cores themselves outlive a weekend**: `systemd-coredump` writes them to `/var/lib/systemd/coredump/`
on disk, and the tmpfiles rule keeps that directory for two weeks — so re-reading one with
`coredumpctl --debugger-arguments=... gdb <PID>` is available for a while, not only on the day.

The segfault these measurements were taken during is fixed (2026-08-24, one session-scoped mapped context;
see `dpg-notes.md`, "Context recreation is not reliably safe once real widgets have rendered"). What
remains is the limit itself, which applies to any core a full run produces.

## The data eyes are nearly invisible after the postprocessor

*Cluster: avatar · Cost: ? · Gate: none · Filed: 2026-09-24 · See also: `llmtools.EXTERNAL_SOURCE_TOOL_NAMES`, which decides when the eyes light*

The effect — green, scrolling terminal-text lines in the character's eyes while a tool runs — is there in a
recording of a web-search turn, but the postprocessor all but hides it: noticeable at full size only when
you know where to look, and Juha did not notice it live (2026-09-24, Aria).
A signal nobody sees is not a signal. Brighter cels, or exempting the eyes from whichever filter washes them
out, are the obvious directions; which filter does it is the first thing to find out.

## Attachment state is carried by colour and hover alone

*Cluster: librarian-attachments · Cost: ? · Gate: ? · Filed: 2026-08-13*

The staged-attachment chips built on 2026-08-13 say what they are doing three ways, and every one of them
excludes somebody: **pulsating** while the document is being read, **calm** when ready, **red** when it has no
extractable text — with the reason available only on hover. Colour alone distinguishes success from failure,
and a tooltip is not reachable without a pointer.

This was left out of that work deliberately, to keep it from blocking, and it should be specced on its own
terms rather than bolted on. It is not only the chips: the send button's disabled state has the same shape (a
greyed button plus a tooltip), and the composer as a whole is being made keyboard-navigable under "FileDialog:
keyboard accessibility", which is the natural companion.

Worth deciding together: whether a shape or glyph should carry the state alongside colour, whether the failure
reason belongs somewhere a keyboard user reaches, and whether the blocked send should announce itself as more
than a flash.

## Indexing pays two server round trips per document: batch across documents

*Cluster: ? · Cost: M · Gate: after the MCP client (deferred 2026-10-09) · Filed: 2026-10-01 · See also: "The ingest pool's concurrency is nominal: pypdf is pure Python"*

`HybridIR.commit` prepares one document at a time, and `_prepare_document_for_indexing` sends one tokenizer
request and one embedding request per document. For a corpus of short documents — a BibTeX record or an
abstract each, a few chunks long — the round trip then dominates. The same shape in the upgrade's re-tokenizing pass measured 31 ms per
chunk batched per document, against 6.8 ms batched across documents, on a 7k-chunk index of single BibTeX
records (2026-10-01), `investigations/tokenizer-migration/`. So first-time indexing of such a corpus should speed up several-fold.

M rather than the migration's few lines, because `commit` handles cancellation, progress reporting and
errors per document, and takes `datastore_lock` per document so that queries can interleave. Batching across
documents has to keep all four. Scheduled for 0.2.12 (maintainer, 2026-10-01; moved on a release 2026-12-03).

## The ingest pool's concurrency is nominal: pypdf is pure Python

*Cluster: ? · Cost: M · Gate: the offline-processing sketch: import-time work runs offline · Filed: 2026-08-12 (measured 2026-08-06)*

Split out 2026-08-12 from "Indexing a large corpus is silent for minutes", whose titular half shipped. This
half did not, and it is the larger one.

`hybridir.setup` builds a bare `concurrent.futures.ThreadPoolExecutor()` when the caller passes none, so the
width is Python's default `min(cpu_count + 4, 32)` — 32 on this machine. `py-spy dump` during a corpus
ingest shows every one of those workers inside `pypdf.extract_text`.

**`pypdf` is pure Python — zero compiled extensions (6.14.2, checked).** So it holds the GIL for the whole
extraction, and 32 workers are 32 threads taking turns. Measured on the 1268-PDF corpus: **109% CPU across
148 threads**, i.e. one core's worth on a 28-core machine, and about 33 minutes to extract what ~1.5 s per
document predicts serially. The pool buys nothing.

This also retires the concern that prompted the measurement — that 32 concurrent reads would thrash a
spinning disk. They cannot: the GIL serializes them long before they reach the disk together. The defect is
the opposite of the one suspected.

The fix is a `ProcessPoolExecutor` for the extraction step specifically, which is what a pure-Python
CPU-bound stage needs. Two things to weigh first: the extracted text has to cross a process boundary (cheap
— it is a string, and the alternative is 30 minutes), and `hybridir` currently takes one executor for
everything, so the ingest stage would need its own rather than sharing. Measure the achievable speedup on a
subset before committing to the restructuring; 28 cores suggests a lot of headroom, but pypdf's per-document
cost varies enormously with the PDF.

Raised by Juha (2026-08-06), asking why the indexer was still on its first document after half an hour.

## System prompt templating: the user should choose where the per-turn facts go

*Cluster: ? · Cost: M · Gate: after the MCP client; the rest of the trio is in 0.2.12 (2026-10-09) · Filed: 2026-08-12 · See also: "Make the canned AI greeting optional", "Modernize the Librarian system prompt / character card"*

Filed 2026-08-12 to make good on a condition set when the multi-root work landed: today's advice — **do not
use `{model}` or `{context_length}` in a card** — is documented at the `# TODO:` block in
`raven/librarian/config.py`, and was accepted as good enough *if* an item existed to reopen it. It did not.
This is that item; the config comment is the fuller statement and stays authoritative on mechanism.

**The problem.** `_setup_system_prompt` and friends resolve `template_vars` with f-strings **at startup**, so
`model` and `context_length` are baked into the stored card text. Two consequences, and the second is the
one that shows:

- The text goes stale the moment a different model is loaded.
- `appstate.refresh_system_prompt` matches stored roots by content equality, so **a card naming the model
  produces a separate stored root — and a separate tree of chats — for every model ever loaded.** That is
  the honest outcome rather than a fault, since the text really is different each time, but it is unlikely
  to be what anyone wanted.

Both facts are already stated in the system message every turn regardless (`chatutil.format_loaded_model`),
which is why the advice above costs nothing today.

**Where it should end up.** The injects are appended to the leading system block, so *Raven* chooses where
they go; the user should choose, by writing a placeholder into the prose and having it resolved **per turn**
rather than at startup. The stored text then holds the template, and nothing in it can go stale.

**What has to be settled first, and it is a real trap.** `user` and `char` are resolved here at startup with
f-strings, so a per-turn placeholder has to survive that pass as literal text — which in an f-string means
writing `{{model}}`, a trap of exactly the family this arrangement exists to avoid. Two passes over one
string need either different delimiters or a non-f-string first pass.

**Part of a set with the greeting and the card rewrite.** All three are about how much the frontend asserts
into the prompt and where: the greeting item is *whether* to assert an opening line, the card item is
*what* the standing text should say, and this one is *when* the changing facts get substituted. Deciding
them separately risks three answers to one question.

## The vendored Markdown renderer has no way to say it has finished

*Cluster: markdown-renderer · Cost: S · Gate: 0.2.12, ahead of the renderer overhaul (2026-10-09) · Filed: 2026-08-12*

`raven/vendor/DearPyGui_Markdown` lays a message out in pieces from its own worker thread
(`CallInNextFrame._worker`), and nothing tells a caller when the last piece has landed. Anything that needs
the finished geometry therefore has to guess.

Raven guesses in one place today and it cost a visible bug. `chat_controller.scroll_view` waits for
`dpg.get_y_scroll_max` to stop changing, which is not the same question — the maximum stands *still* between
layout pieces, so a lull reads as the end. Measured at startup on a real chat: 3051 for a frame, then 3497,
then 4147. The scroll went to 3051 and left the reader 1096 px short of the message they had come back to.
Fixed 2026-08-12 by requiring three consecutive unchanged frames and allowing sixty for a full rebuild
(`_SCROLL_SETTLE_FRAMES`, `_BUILD_SCROLL_WAIT_FRAMES`) — headroom over the lull that was actually observed,
which is all a frame count can ever be.

**The renderer is adopted code, so the honest signal is available rather than absent** (Juha, 2026-08-12).
Give `CallInNextFrame` a way to report that its queue is drained — a callback, an event, or a counter a
caller can poll — and `scroll_view` waits on that instead of counting frames. The constants and the comment
explaining why they are guesses both go away.

Two things to settle when building it:

- **The unit is a caller-supplied group ID, not the whole queue** (Juha, 2026-08-12). "The queue is empty"
  is a weaker statement than "the thing I asked for is laid out", and the worker serves the whole app —
  the chat log is one caller of `dpg_markdown.add_text` among several, so a global signal can be delayed
  by, or satisfied by, work that has nothing to do with the waiter. So the signal wants to be per call,
  grouped: the caller passes an ID, and the event fires when no writes remain pending under it. A chat
  message is then one group, and `scroll_view` waits for that group rather than for the app to fall quiet.
- **It must not resurrect the shutdown hazard.** That worker calls DPG, so `dpg_markdown.shutdown()` stops it
  with a flag and joins it before `destroy_context`. A completion signal is a second thing a caller can block
  on, so it needs the same stop-flag discipline, or a wait at shutdown never returns.

Raised while fixing the short scroll (2026-08-12, Juha — "that's the solution; it's adopted code, we could
add a finish event").

## Holding the chat view's scrollbar does not hold your place while a reply streams

*Cluster: ? · Cost: ? · Gate: later; not serious (2026-10-09) · Filed: 2026-08-03*

`raven/librarian/chat_controller.py` plus a new per-frame hook, probably in
`raven/common/gui/animation.py`. Grab the scrollbar mid-reply and hold it: the view creeps downward, roughly
two-thirds of a line per generated line. A quick drag is fine; a long hold is not.

**Not Raven's doing, and worth knowing that before reaching for the follow-tail logic.** ImGui derives the
scroll position from where the thumb sits in its track, which is a *fraction* of the content, so holding the
thumb holds the fraction while `scroll_max` grows underneath it. Measured over 288 consecutive samples of a
real session: `y/max` flat at 0.668 → 0.665 while both endpoints grew by hundreds of pixels, with the app
issuing **no** scroll command of any kind and `should_follow_tail` correctly answering `False` throughout.
Full numbers in `investigations/dpg-focus/README.md`.

A fix is available. `investigations/dpg-focus/scrollbar_drag_probe.py` establishes the detector:
`is_mouse_button_down(mvMouseButton_Left) and is_item_focused(<panel>)` is true for exactly the duration of
the press, while `is_item_active` on the panel — the obvious candidate — is False throughout. A per-frame
compensator keyed on that could hold the *absolute* offset across a change in `max_y_scroll` rather than
letting the fraction stand.

Two reasons it is deferred rather than done. It means writing scroll positions every frame in opposition to
ImGui, which owns the drag, and the visible cost is the thumb drifting from the cursor — small in thumb
pixels, but it wants looking at rather than reasoning about. And it needs a per-frame render-thread hook
that does not exist yet, which would be a new component in `animation.py` — the same file the entry below
wants to restructure. **Do these two together**, and the new component then gets built on the shape we want
rather than the one we have.

Severity is low: it creeps rather than latching, and releasing the mouse ends it. Discovered by Juha during
the chat-view scrolling live test (2026-08-03).

**"Chat view scroll position jumps back down while the model is writing" is merged in here** (2026-08-12).
That item's three app-side faults were fixed on 2026-07-30 and its remainder is this drift — same mechanism,
same fraction-vs-absolute cause — so keeping both invited a reader to fix the same thing twice. It is also
distinct from the 2026-08-11 clamp-timeout fix, which does not settle it. Its write-up moved to
`investigations/follow-tail-drift/README.md`, "Prior episode", where the rest of the follow-tail apparatus
already lives; two design constraints from that work are recorded there and still bind — the at-the-bottom
test must be sampled *before* new content lands, and `ScrollEndFlasher` shares the predicate's form but not
its timing, so the two must not be folded into one helper.

## Does `CLAUDE.md`'s DPG pitfall index still earn its place?

*Cluster: ? · Cost: ? · Gate: ? · Filed: 2026-08-13*

The `dpg` skill shipped 2026-08-13 (`.claude/skills/dpg/`), closing "Make the DPG reference a skill". One
question from that item was deliberately left open, because it cannot be answered before the skill has been
used: `CLAUDE.md` carries a numbered index of the eight worst DPG pitfalls, and that index is either a safety
net for when the skill does not fire, or duplicated attention cost in an always-loaded file.

**Decide from observation, not from argument.** The evidence to collect is simply whether the skill fires on
DPG tasks without being asked for. If it does, cut the index to a single pointer. If it does not, the index is
carrying the load and the skill's description needs widening instead.

**First observation, 2026-08-13 (one data point, with a caveat).** The skill fired unasked at the start of the
session that followed its creation: the request was "let's continue with the FileDialog open/close performance
and the image thumbnail preview", which names no skill, and the skill was invoked before any code was read.
Over the session it routed to `Threading` → callback dispatch, `Testing DPG code`, and `Window sizing`, and
gained three new sections of its own.

**`CLAUDE.md`'s numbered index was not consulted once** in that session, on a day spent almost entirely in DPG
code. That is the first evidence that it is duplicated cost rather than a safety net.

The caveat that stops this from settling it: **the session was primed.** The skill had been built the day
before, by the same agent, and its description sat in the available-skills list. The clean test is a session
with no such history — a fresh context arriving at DPG work cold. Worth one more observation before cutting
the index, since cutting it is the irreversible direction.

**A distinction worth applying to the result, 2026-08-16.** Skills split by where their trigger lives, and
the two kinds cannot be judged by the same evidence:

- **Domain-keyed** — the subject matter appears in what Juha asks for. `dpg` is one: "FileDialog",
  "thumbnail preview" *are* DPG vocabulary, so the request carries the trigger and description matching
  can do the work.
- **Method-keyed** — the trigger is a technique the agent chooses, and no request will ever name it. The
  `code-exploration` skill is one: a session opens with "let's continue with the FileDialog work", never with
  "explore the codebase", so exploration is a means, not the ask. Its description already carries the
  right vocabulary and it still does not fire. No wording fixes that; a method-keyed skill needs an
  always-loaded trigger, which `~/.claude/CLAUDE.md` now carries under "The codebase is bigger than what
  you have read".

So a `code-exploration` pointer earning its place in an always-loaded file says nothing about whether the DPG
index does. The question here stays exactly as posed — it just should not be settled by generalizing from
the other case.

## The 8/3 pass: bare DPG margins should name themselves

*Cluster: hygiene-sweep · Cost: ? · Gate: hygiene-sweep · Filed: 2026-07-31*

`raven.common.gui.utils` now carries `DPG_WINDOW_PADDING = 8` and `DPG_FRAME_PADDING_Y = 3`, named after the
style variable each mirrors. The constants exist; the sweep that puts them everywhere they belong does not.
Any bare `8` or `3` in layout arithmetic that is *actually* one of these should say so — the number alone is
unreadable, and worse, unfixable, since a future theme change has no way to find it. 22 use sites currently
reference the named constants; the audit is to find the ones that do not. Raised by Juha, 2026-07-31.

Two things to keep straight while sweeping:

- **Not every 8 is a padding.** The constants' own comment makes the point in the other direction — several
  DPG style values coincide in the default theme (`WindowPadding.x` and `ItemSpacing.x` are both 8), so
  replacing a coincidental 8 asserts an identity that is not there. The test is what the number *means* at
  that site, not what it equals. A literal that is genuinely a chosen gap stays a literal.
- **Three per-app copies predate the shared home, and go away in this pass** (decided with Juha, 2026-07-31 —
  the shared definitions are the ones that stay). `raven/xdot_viewer/config.py` and
  `raven/cherrypick/config.py` each define `DPG_WINDOW_PADDING_Y`, `DPG_FRAME_PADDING_Y`,
  `DPG_ITEM_SPACING_Y` and `DPG_SCROLLBAR_SIZE`; `raven/conference_timer/config.py` defines
  `DPG_WINDOW_PADDING` and `DPG_SCROLLBAR_SIZE`. (Cherrypick's set was missed when this item was written —
  found 2026-08-03. All three agree on 8/3/4/14, so the fold is a redirect, not a reconciliation.) These
  named theirs first and the shared block credits them, but the argument in that block — these are facts
  about DPG, not choices an app made — applies to them too. Watch the name change while moving
  xdot_viewer's and cherrypick's: their `DPG_WINDOW_PADDING_Y` is the shared `DPG_WINDOW_PADDING` (both
  components are 8, so the shared copy dropped the axis suffix, and *that* is the `_Y`-on-a-symmetric-value
  wart, not the one in guiutils).

- **`guiutils` is the wrong destination, and finding that out is what stalled the fold** (2026-08-03).
  `raven.common.gui.utils` imports `dearpygui` at module level, so pointing an app's `config.py` at it hands
  that config a hard GUI-toolkit dependency. `raven/cherrypick/config.py` has none today, and CI installs no
  toolkit — the same trap `librarian/cleanup.py` is split in half to avoid, where a stray `dpg` import made
  a whole module uncollectable.

  So the pass needs a **DPG-free home** first: these are four integers and a citation each, with no reason
  to sit behind an import of the toolkit they describe. Somewhere like `raven/common/gui/dpgstyle.py`,
  importing nothing, with `guiutils` re-exporting for its existing 22 use sites. Only then redirect the app
  configs. Doing it in the other order is what would break CI.

  Note that `guiutils.DPG_SCROLLBAR_SIZE` was added 2026-08-03 (the jump-to-latest pill needed it), so the
  shared block now has three of the four; `ItemSpacing` is the one still missing.

Note that xdot_viewer's derived sizes carry empirical fudge terms (`-13`, "+2 empirical (ImGui internal
leading/rounding)"). Those are not margins misnamed, they are unexplained residue — worth a separate look at
whether the model behind them is wrong, but not part of this pass.

## Smooth pan and zoom in Cherrypick's image view — a call to make by trying it

*Cluster: ? · Cost: L · Gate: ? · Filed: 2026-08-03*

**The grid half of this shipped 2026-08-14**, in `raven.common.gui.thumbnailgrid` rather than in Cherrypick,
so the file dialog's coming grid view inherits it. What is left is the image view, which was always a
separate decision — on cost, not on principle.

`imageview.pan_by` and the zoom methods assign `_pan_cx` / `_pan_cy` / `_zoom` directly. Smoothing them is
the *XDot* shape rather than the grid's: `raven.common.smoothvalue.SmoothValue` targets on the view state,
as `xdotwidget.viewport.Viewport` does, with an `animate=` parameter choosing `.target` over
`.set_immediate`. That is a rework of the view-state model rather than a port of anything. Done right it
would deliver the same feel — XDot's pan and zoom are proof the shape works — so this is not an argument
that the motive fails to carry. The price is much higher here, and the payoff is genuinely uncertain:

- **Cherrypick is a triage tool, where the point is speed.** An animation the user routinely outruns is a tax
  rather than a polish. The grid has no such tension because scrolling there follows selection; the image view
  is where the rapid keying actually happens, so it is precisely where a smoothed transition could make the app
  feel worse rather than better.
- **Nothing about that is decidable on paper.** It depends on the step parameter, the size of the pan steps,
  and how it sits under sustained keying — i.e. on trying it.

So: prototype it and feel it in the actual triage workflow before committing, and be willing to throw the
prototype away — the rework is large enough that "it turned out to feel worse" is a real outcome worth being
ready for.

## `replace_last_paragraph`'s `dpg.mutex()` is disabled because it hangs the app

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-07-30*

`chat_controller.DPGChatMessage.replace_last_paragraph` swaps the in-progress paragraph by deleting its widget
and re-rendering. The `with dpg.mutex():` that would confine both halves to a single frame is commented out,
with an in-place TODO: *"Grabbing the mutex here causes the app to randomly hang during `on_llm_progress`.
Debug why. Just disabling this for now."* The comment cites DearPyGui discussion #1002 for what the mutex is
*for*.

**Consequence, and why it is not urgent.** Without the mutex the swap is non-atomic, so the render loop can
observe the interval where the paragraph is gone and the content is shorter. That window is real and reachable,
and it is worked around where it was found to matter: `DPGLinearizedChatView.scroll_view` re-issues its scroll
each round, so a command clamped to a momentarily smaller content height is corrected. The remaining exposure
is anything *else* that reads panel geometry while a paragraph is mid-swap, which is why this is worth keeping
on the list rather than closing.

**A lead for the investigation, explicitly not an explanation** (2026-07-30): DearPyGui issue #2366,
*"Deadlock when holding dpg.mutex() a long time in a frame callback"*, concerns the same primitive held across
slow work — and `_render_text()` inside the mutex is Markdown rendering, which is exactly a long hold. So it is
worth reading first. But the contexts differ: #2366 documents the hang inside a **frame callback**, and its
reporter states the same operation did *not* deadlock from keyboard or mouse handlers, whereas
`on_llm_progress` runs on the LLM task thread. So #2366 is where to start, not the answer. Do not write it into
the code comment as the cause without reproducing it.

(Distinct from the misattribution corrected the same day, where #2366 had been cited for `dpg.get_frame_count()`
needing the render thread mutex — a claim about a different function entirely, and simply wrong.)

Noticed while auditing `split_frame` hazards (2026-07-30); flagged for tracking by Juha.

## The subtitle translator silently drops `=` (and probably other symbols)

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-07-30*

The AI answered "2 + 2 = 4." and the subtitle read "2 + 2  4." — two spaces where the `=` had been
(screenshot, 2026-07-30). The chat panel rendered the same string correctly, so nothing is wrong with the text
the model produced.

**Not the Markdown or emoji stripper**, which is where suspicion naturally falls since both run over this text
in `avatar_controller.preprocess_task`. Tested both directly: `strip_markdown.strip_markdown` passes `=`
through in every form tried (`2 + 2 = 4.`, `a = b`, `x == y`, `E = mc^2`, `set x=1`), and
`emoji.replace_emoji` removes only the emoji, leaving `=` alone.

**The pipeline's own logs localize it exactly**, and no new instrumentation was needed — `process_item` already
logs both forms per sentence:

    original: 2 + 2 = 4.
    subtitle: 2 + 2  4.

The only step between those two values is `_translate_sentence`; the no-translation branch assigns
`subtitle = sentence` verbatim and cannot lose a character. Librarian ships `translator_source_lang="en"` /
`translator_target_lang="fi"`, so the translator is in the path by default, and the server-side NMT model drops
the `=`. Presumably it is out of vocabulary or normalized away — that part is not verified, and it would decide
whether other symbols go the same way (`<`, `>`, `%`, `→` are the obvious ones to test).

**Speech is unaffected**: `self.tts.synthesize` receives `sentence`, not `subtitle`, so the spoken form still
has the `=`. Only the written line loses it, which is the reverse of the usual concern and worth remembering —
subtitles are the accessibility path, so a maths answer degrading only there is the bad direction.

**Why it hid for so long, which also says what to test with:** a symbol-heavy sentence is often identical in
both languages — "2 + 2 = 4." is all digits and operators, so the subtitle carries no evidence that a
translator was involved, and the damage looks like a rendering glitch instead. Exactly the sentences where
symbol loss matters are the ones where the translation is invisible, so they are the test cases.

Fix directions, none tried: mask symbols with placeholders around the translation call and restore them
afterwards; or verify that non-alphabetic tokens survive and fall back to the untranslated sentence when they
do not; or (cheapest, weakest) special-case the handful of symbols that matter. The masking approach is the
only one that generalizes, since the failure is a property of the model rather than of `=`.

Related: [TTS reads arXiv IDs digit by digit] — same function, and the same observation that the spoken and
written forms are already separate locals and can legitimately differ.

Discovered by Juha (2026-07-30), during the chat-view scrolling live tests.

## Revisit `recenter_window`'s degrade-instead-of-raise policy

*Cluster: ? · Cost: ? · Gate: later · Filed: 2026-07-30*

`guiutils.recenter_window` passes `required=False` for its offscreen-measure wait, so calling it from the
render loop thread warns and centers using whatever size the window reports pre-autosize. Provisional, kept
2026-07-30 pending evidence rather than settled.

The doubt (Juha): a window placed from a too-small size read lands too far right and down, and a
quarter-visible help window is a *critical* UX bug, not a cosmetic one — arguably worse than a crash, since a
crash gets fixed and a mispositioned window gets shipped.

**Two questions that look like one and are not**, which is the reason this is worth revisiting rather than
just flipping:

- Is off-center output acceptable? Probably not, at the extreme.
- Is *crashing the app* the right way to tell the developer? That is what `required=True` actually buys, and
  it is a separate call — the cost lands on users if the bad thread is only reached on some platform or
  timing.

A third option neither of us named: clamp the computed position so the window's top-left stays inside the
reference window, using the reference size we already have. That bounds the damage without a crash, and is
independent of whether the size read was stale. It does not *guarantee* full visibility (a window genuinely
larger than the reference still overflows), and it is untested — but it dominates the current unclamped
degrade, so it is the first thing to try if this bites.

Cheap to settle empirically: the warning names the call site, so if it never fires in practice the question is
moot.

## Migrate the remaining `dpg.split_frame()` sites to the guarded `guiutils.split_frame`

*Cluster: hygiene-sweep · Cost: ? · Gate: ? · Filed: 2026-07-30*

`raven.common.gui.utils.split_frame` now converts a render-loop-thread wait from a silent hang into either a
`RuntimeError` or a warning-and-degrade, and the reusable library functions (`wait_for_resize`,
`recenter_window`, `messagebox.modal_dialog`) plus Librarian's `scroll_view` go through it. The remaining ~40
bare `dpg.split_frame()` calls in app-level code do not:

    8  raven/cherrypick/imageview.py        3  raven/visualizer/annotation.py
    5  raven/librarian/chat_controller.py   3  raven/librarian/cleanup_dialog.py
    4  raven/visualizer/info_panel.py       3  raven/librarian/app.py
    2  raven/visualizer/app.py              2  raven/client/avatar_renderer.py
    2  raven/vendor/file_dialog/fdialog.py  2  raven/client/avatar_controller.py
    2  raven/vendor/DearPyGui_Markdown/     1  each: cherrypick/{grid,app}.py,
                                              common/gui/messagebox.py (one left),
                                              avatar/pose_editor/app.py

Each needs one judgment call — is this wait load-bearing (`required=True`) or merely an improvement
(`required=False`)? — so it is a real review pass, not a find-replace. Expect `required=True` to be the answer
almost everywhere: most of these are double-buffered content swaps and texture uploads, which produce visibly
wrong output without the frame.

Worth doing because these are exactly the sites a future refactor moves between threads. The library functions
were done first because an unknown future caller is the live risk there; app code has a known call graph today,
and the classification is the slow part.

## GUI: hardcoded stand-ins for values DPG has no getter for

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-07-30*

DPG exposes very few getters for theme state, so code that wants to *restore* a value ends up guessing a
literal instead. Found while widening `ButtonFlash` into `WidgetFlash`, where the theme-restore case turned
out to be exactly this bug: `finish` rebound a fixed theme rather than the one the widget actually had, so
flashing a widget that had no theme silently left one on it.

**Narrower than filed, as of 2026-08-21: a theme's own contents *are* readable.** A theme is made of items
like everything else, so walking `get_item_theme` → its components → their children reports which colour
slot or style variable each one sets and what it sets it to (`dpg-notes.md`, "Themes";
`raven/common/gui/tests/test_keyboardmark.py` reads a theme that way). What remains missing is the
*resolved* value — "what colour will this widget actually draw with" — which needs the parent chain plus
DPG's built-in default theme, and there is no getter for that default. Every item in the list below is of
that second kind, so the list stands; the *reason* is now "the default theme cannot be asked", not "themes
cannot be read".

**The tell is intent, not syntax.** A literal is an instance of this whenever the code's *intent* is "be
whatever the theme is" and the literal is standing in for a question it cannot ask. That covers cases which
look at first like ordinary configuration — `plotter_background_color=(37, 37, 38)  # measured from DPG
default theme using GIMP` is not a color someone chose, it is a getter call performed with GIMP. Sorting by
"is it in config.py" gets this wrong; sorting by "would this value have to change if the theme changed" gets
it right.

By that test the scan finds, in Raven's own code:

- `raven/common/gui/animation.py` — `WidgetFlash`'s button path fades to `45, 45, 48` because it cannot ask
  what the background was. Its text path escapes this: `get_item_configuration` *does* report a widget's own
  color, so it fades back to the real value. Where a per-widget getter exists, use it — the gap is theme
  state specifically, not everything.
- `raven/common/gui/utils.py` (≈ line 293) — `disablable_widget_theme`'s disabled colors, with the TODO right
  above them.
- `raven/visualizer/info_panel.py` (≈ line 849) — "the info panel content background color in the default
  theme".
- `raven/visualizer/config.py` — `plotter_background_color` and `plotter_grid_color`, both annotated
  "measured from DPG default theme using GIMP".
- `raven/librarian/config.py` — the four `chat_color_*_back`, all `(45, 45, 48)`: the chat backgrounds want to
  be the app background.
- `raven/librarian/config.py` — `margin=8  # the DPG default theme uses 8 elsewhere`. Worth noting because it
  is a **spacing**, not a color: the missing getters are not only about color, so an audit that greps for RGB
  triples will miss half of it.

Genuinely *not* an instance, for contrast: `vumeter.py`'s `bgcolor = (64, 64, 64)  # cf. DPG default gray:
(45, 45, 48)`. That one deliberately differs from the default and cites it only to say so — its value would
not change if the theme did.

**A naming convention already exists, in two of the smaller apps** (found 2026-07-30 while scanning for the
spacing literals). `raven/xdot_viewer/config.py` and `raven/conference_timer/config.py` name each constant
after the DPG style variable it mirrors:

```python
DPG_WINDOW_PADDING_Y = 8    # mvStyleVar_WindowPadding[1]
DPG_FRAME_PADDING_Y  = 3    # mvStyleVar_FramePadding[1]
DPG_ITEM_SPACING_Y   = 4    # mvStyleVar_ItemSpacing[1]
```

**Adopt that fleet-wide, in preference to naming the constant after its use.** Librarian and Visualizer now
have `margin` / `panel_inner_padding`, which say what the value is *for* rather than what it *is* — a weaker
choice, and demonstrably so: `raven/avatar/settings_editor/app.py:490` computes `2 * 8 + 2 * 8` because
`WindowPadding.x` and `ItemSpacing.x` are **two distinct quantities that both happen to be 8 today**. One
`margin` constant would assert they are the same thing, and the day DPG changes one of them, every use site
has to be re-derived from scratch. Note too that xdot_viewer calls the 3 `FRAME_PADDING`, which suggests
`panel_inner_padding` is misnaming something DPG already has a name for — worth confirming by measurement
(compare `get_item_rect_min` of a child window against that of its first child) rather than by assumption.

Sites found by the scan:

- `raven/visualizer/info_panel.py:248` — `_get_content_area_start_pos`, now `margin + panel_inner_padding`.
- `raven/visualizer/info_panel.py:639` — the same `8 + 3` pair again, computing the content area's *bottom*
  edge (`y0_content + h_content - 8 - 3`). Still literal.
- `raven/librarian/chat_controller.py` — `scroll_view`, now `margin + panel_inner_padding`.
- `raven/avatar/settings_editor/app.py:490, 516, 530` — `2 * 8 + 2 * 8`, a `-16`, and a `pos=(8, 32)`.
- `raven/avatar/pose_editor/app.py` — several `image_size - 16` (i.e. 2×8) plus an `add_spacer(height=8)`.

**Both avatar editors have no `gui_config` at all**, so adopting the convention there means introducing one
(or importing the shared constants from wherever they end up living — arguably `raven.common.gui`, since
these are DPG facts rather than per-app choices).

Two separable pieces of work, and the cheap one is worth doing even if the other never is:

- **Collapse the duplication**, on the convention above. Costs nothing, and makes the blast radius visible —
  right now, "what breaks if the DPG default theme changes?" can only be answered by grepping for magic
  numbers across six modules in five apps.
- **Restore rather than guess, wherever DPG allows it.** Per-widget getters exist for some properties and not
  others; the audit is to find which sites can be converted (as the `WidgetFlash` text path was) and which
  are genuinely stuck until upstream grows a getter. Those that are stuck should at least say so, so the next
  reader knows it is a workaround rather than a choice.

### The general pattern, if this is ever taken up: shadow state

Stated generally (Juha, 2026-08-11), because it is not a DPG quirk. **When a stateful third-party API accepts
writes but exposes no reads, state cannot be recovered by asking — so become the sole writer and record what
went in.** A registry, and all writes funnelled through it.

Raven already has a worked example, including the failure mode. `commanded_y_scroll` is exactly this: a box
recording every scroll position written, because DPG's reported position cannot distinguish "we moved it"
from "the reader moved it". And the 2026-08-11 follow-tail bug was that shadow drifting from reality — the
record held a value the panel never took, because DPG clamped the write and the animation waited for an
equality that could never hold.

Three properties it carries:

- **Record what was observed, not what was requested**, wherever the result is observable. That is what the
  follow-tail fix changed, and it is the difference between a shadow that tracks reality and one that tracks
  intent.
- **It requires sole writership.** Anything else mutating the state drifts the shadow — and a drifted shadow
  is worse than none, since confidently wrong beats honestly unknown and this gives the former. So a direct
  call to the underlying setter becomes a bug.
- **Measured defaults are version-fragile.** Initial state is not observable either, so it comes from
  measurement, and a measured default can go silently wrong on a library upgrade with nothing reporting it.
  Same shape as the linter-canary item, and it wants the same answer: assert the measured value still holds.

Raised by Juha (2026-07-30), while reviewing the `WidgetFlash` theme-restore fix.

## Web status panel: check on a long job without being at the machine

*Cluster: ? · Cost: ? · Gate: the offline-processing sketch, open question 3; served by Raven-server · Filed: 2026-07-30*

The motivating case is concrete: a ~12k-abstract hydrogen indexing run, and no way to see how it is doing
except the Librarian window and the terminal that launched it. From a phone, from another room, there is
nothing. "Is it still going, and should I wait?" is the question, and it currently has no remote answer.

**The server half is nearly built.** `raven.server.app` already serves `/` (rendered HTML, from Markdown),
`/health`, and `/api/modules` (which modules are enabled). So "which modules are up" is already there, and
mostly wants a nicer presentation.

**VRAM is the part that is not already solved.** `raven.common.deviceinfo` records what each *load step*
consumes, which is load-time accounting, not live usage — and the two diverge badly for exactly the module
one would most want to watch: the avatar allocates most of its memory when it *starts*, not when it loads.
So a panel built on the load figures would confidently under-report. Live usage wants
`torch.cuda.memory_allocated` (and `mem_get_info` for the whole-device picture) sampled at request time,
plus a decision about attribution — torch reports per *device*, not per module, so per-module numbers are
inference from load-order bookkeeping rather than measurement. Worth deciding whether the panel promises
per-module attribution at all, or just shows the device total plus which modules are resident.

**The Librarian half is the real problem, and it is a process problem, not a data problem.**
`hybridir.get_indexing_progress_text()` already produces the string the GUI mirrors. It just lives in a
desktop GUI process with no listening socket, while the panel needs to be somewhere a phone can reach.

**Note this is the same missing piece that Librarian↔Visualizer talk needs**, which raises the value a lot:
the panel is one customer of an inter-app channel, not a one-off. Solve it once and "show me on the map what
you found" / "discuss *these* items" become wiring rather than architecture. Three shapes, and the middle one
looks best:

- *Librarian opens its own HTTP port.* A listening socket and a firewall hole per desktop app, plus a second
  web stack to maintain. Scales badly the moment Visualizer wants in.
- *Librarian pushes status up to raven-server, which serves the panel.* It is **already** a client of that
  server, so this rides a connection that exists, needs no new socket on the desktop side, and gives one
  address to point a phone at and one auth story to get right. Generalizes to any long-running job in any
  Raven app.
- *The panel queries both.* Requires the desktop app to be reachable, i.e. the first option wearing a hat.

**Push downward is possible, and the machinery is already in the building.** The worry with "the desktop app
has no listening socket" is that it can then only poll. It can do better: the app opens a long-lived GET to
the server and holds it, and the server writes events down that pipe as they happen. The connection is
client-initiated (so no inbound port, no firewall hole, NAT-friendly) while the *data* flows server→client,
which is exactly the shape selection-syncing wants. Both halves are proven here already — `raven.server.app`
serves a long-lived streaming response today (`/api/avatar/result_feed`, `multipart/x-mixed-replace`), and
`llmclient` already consumes SSE from the LLM backend, so neither end needs a new skill. Server-Sent Events
is the natural fit for the panel and for app-to-app events alike: text, one direction, auto-reconnecting.

Two constraints that will decide the design, though:

- **Each held connection costs a waitress thread.** The server runs `serve(app, ...)` at its default thread
  count, and the avatar feed already holds one of them. Three desktop apps plus a phone is fine; this is not
  a design that scales past a handful of subscribers, so bound it deliberately rather than discovering the
  ceiling.
- **It makes raven-server the broker for app-to-app talk**, which cuts against the documented server-optional
  story (Visualizer is deployable standalone by design, via `MaybeRemote`). Acceptable if inter-app sync is
  explicitly a server-present feature that degrades to "apps don't see each other" — but that is a decision to
  make on purpose, not to back into.

Polling is still the right first step for the *status panel alone*: a phone refreshing a page every few
seconds needs nothing built. The push channel earns its keep when selection-syncing arrives, where a
round-trip delay is felt directly.

**This does not have to wait for database unification.** Unification decides whether there is one importer or
several; a generic "job reports its progress" channel does not care either way, and Visualizer's importer can
push through the same channel whenever it is convenient. Worth decoupling so neither blocks the other.

**Status and control are not the same feature, and the difference is the threat model.** Raven-server is
documented as trusted-network-only, unencrypted and unauthenticated. A *read-only* status page on that
footing exposes nothing new. A *control* panel that loads and unloads modules is an unauthenticated "make
this machine allocate 20 GB of VRAM" button — and the phone use case means it is by definition no longer
LAN-only. So:

- **Decided (Juha, 2026-07-30): read-only for now.** Ship status; leave control out entirely.
- Control needs the auth and transport story decided *before* it exists, not patched on after. That is the
  honest answer to whether dynamic load/unload is YAGNI: not that it is too niche to want, but that it is the
  half that carries the whole cost.
- Note the overlap with the existing "Uniform load-on-demand for Raven-server modules" item. If that lands,
  loading and unloading become automatic and a manual control surface is mostly redundant — which is a good
  reason not to build the manual one first.

**Worth showing, beyond "is it indexing":**

- **An ETA and a progress bar, not just a progress string.** `get_indexing_progress_text` is prose for a GUI
  label. On a 12k-item job the question is not "is it running" but "should I wait", and that needs counts —
  which the string is *built from*, so they exist and are merely being formatted away before anyone outside
  can use them. Report the numbers and let the panel render the bar.
  `unpythonic.timeutil.ETAEstimator` is already a dependency.
- **Whether it died.** A page that says "still indexing" is useful; one that can say "stopped 40 minutes ago,
  here is the error" is what actually saves the trip to the machine.
- **The docs-DB pending-edit queue depth** (`hybridir._pending_edits`) — how much is still waiting, as
  distinct from what is being chewed now.
- **Datastore and sidecar directory sizes.** The attachment-browser item below already computes exactly this.

**Design constraints that fall out of "on a phone":** plain server-rendered HTML that reflows, no DPG, and no
dependence on a live socket to show anything — a meta-refresh or a small poll beats a JS app that renders
blank until a websocket connects, over a link that may be poor. And no CDN assets: Raven is local-first and
must work with no internet at all, so whatever CSS/JS there is ships in the repo.

**This is the first scope of something larger** (2026-08-11). If the engine is live, a JS frontend to the
whole stack follows: Librarian usable from a phone on the same LAN, Visualizer as a web interface. It is also
where the world is — desktop apps are the minority, and the mainstream expectation is browser-accessible or
it does not exist. Adjacent to the parked JS avatar client. The status panel is the right first scope
precisely because it is the smallest surface: read-only, no auth.

**One licensing consequence, and it is narrower than it first looks.** A web frontend does *not* inherit
`AGPL-3.0-only` by calling raven-server — a client talking to it at arm's length over HTTP is a separate
work, which is why Librarian, a Python client of the same server, does not inherit it today. What changes is
on the *server* side, and it is about users rather than scope: AGPL §13's source-offer obligation runs to
those interacting with the program remotely over a network. Today the server has one user, who has the
source, so the obligation is satisfied invisibly; exposed on a LAN for other people, those people become
remote users and the offer has to be made for real. That is a property of raven-server having been AGPL all
along, not of the frontend existing.

Not a gate on the work — remote users here are either the same person as the local user, or lab colleagues
who have repo access anyway, and nothing is served to the internet. Do it regardless: a visible source offer
from the server or the web UI, linking to the public repo. Cheap, correct, and good advertising.

Raised by Juha (2026-07-30), from wanting to check the hydrogen indexing run from a phone.

## Browse *all* attachments in the datastore, not just the orphaned ones

*Cluster: ? · Cost: ? · Gate: later; nice to have (2026-10-09) · Filed: 2026-07-29*

The cleanup dialog (`raven/librarian/cleanup_dialog.py`) turned out to be a decent attachment browser that
happens to be filtered to orphans. Point the same machinery at `list_sidecar_files()` instead of
`list_unreferenced_sidecars()` and it browses the whole sidecar directory. Two use cases, and the second is
the one that recurs:

- A human-readable view of `<datastore>.sidecars/`, which a file manager cannot give: the grid shows titles
  rather than SHA-256 filenames, and folds a downscaled image and its preserved original into one item.
- *"I'm sure I attached paper X at some point, but which chat was it?"* — which the file manager cannot
  answer at all.

A full dump of everything is likely not very helpful, so this wants some thinking first (maintainer,
2026-10-09). One thing that would help: the chat search matching inside attachment *content*, not only
filenames — though that does nothing for images.

**Most of it is already built.** `cleanup.describe_sidecar`, the companion fold that merges original with
downscaled, `SidecarEntry.archival_filename`, the thumbnail grid, and click-to-open-the-original all work off
a list of filenames and do not care where that list came from. What is genuinely new is one datastore method
and one labelling decision.

**The datastore side is one method.** `PersistentForest._referenced_sidecars` already walks every revision of
every node, calls the `sidecar_extractor`, and discards *which* node each hit came from. Collect it instead
and you have `sidecar_reference_map() -> dict[str, set[str]]`; the existing mark phase becomes a projection
of that map, and `excluding_nodes=` a filter on it. Orphans then fall out as the empty-set entries, so the
browser can show them inline, marked, with the same rescue/delete affordances the cleanup dialog gives them
— one code path, not a parallel one.

**Navigating to the message is likewise assembled from parts that exist.** A referencing node names its
place by walking up; `chat_controller.py:924`'s `descend` already picks a leaf below a given node
(it is what the branch switcher uses); `DPGLinearizedChatView.scroll_view(scroll_target_node_id=...)` already
scrolls to a message. Three wrinkles decide the UX, and only the first is obvious:

- **"Which chat" is not a well-formed question** — see the labelling paragraph below. What the picker is
  really choosing between is *labelled subtrees*, and two branches of one root can be two of them. Once the
  labels are right this collapses to one level of ambiguity rather than two; auto-descend then resolves only
  what is left *below* the chosen label.
- **A reference can live in an old revision.** Sidecar references are collected per revision, so an
  attachment may be referenced by a superseded revision of a node whose current revision no longer shows it.
  Scrolling there lands the user on a message that visibly does not contain the thing they searched for.
  Either scope the map to current revisions, or say so in the UI — but decide deliberately rather than
  discovering it in testing.
- **Orphans have no chat to open**, which is exactly why they get the delete button instead. The affordance
  set is per-item, not per-dialog.

**The labelling is the real work, and it is wanted elsewhere anyway.** Nothing in `chattree` or `chatutil`
labels a chat today — a picker listing three of them by node UUID is useless, so this item is gated on it.
But "give each chat a title" is the wrong shape, and the branching history is why: **a label on the root
labels the whole multiverse**, so every branch under it inherits one name — which is precisely the case the
picker exists to tell apart.

Git has the answer already, and it is worth taking wholesale: labels attach to **nodes**, sparsely, and
"where am I" is resolved by *reachability* rather than by a field on the thing you are in. Tags name commits;
branch names name tips; a commit with no name of its own is described by what it is reachable from. The chat
analogue: a label on any node applies to its subtree until a deeper label overrides it, so a node's
displayed name is its **nearest labelled ancestor** (plus the message itself, when that is the finer
distinction the user needs). The root carries an automatic label so there is always a fallback, and a branch
point is exactly where a user would want to add one by hand.

The tiering then has to change with it. `chatutil.document_label`'s *shape* still applies — use the good
source when there is one, fall back to something dug out of the content — but the tiers must be computed
**at the labelled node**, not at the root:

- Stored label, if a human set one. This is the one that matters; the rest exist so the list is usable before
  anyone has.
- Auto-generated from **what diverged at that node**, not from the opening turns. Two branches that split at
  message 20 share every one of those turns, so an opening-turns summary hands them identical names — worst
  exactly where the picker is needed. The divergent subtree is what distinguishes them, so that is what the
  generator has to read.
- The node's own message, truncated.

Store the label on the node, make it editable, and the chat tree browser gets the same field for free.

**One dialog or two** is open. The cleanup dialog's safety framing (dry run, then an explicit destructive
commit) does not belong on a browse-everything window, so the likely answer is two thin dialogs over one
shared grid widget rather than one dialog with a filter dropdown.

Raised by Juha (2026-07-29), right after the cleanup dialog landed.

## Move the avatar backdrop onto `image.utils.fit_cover`

*Cluster: ? · Cost: S for the port · Gate: 0.2.12 (re-gated 2026-10-05: rendering paths, not in the week of the demo) for the port; the speedup later · Filed: 2026-07-29 · See also: "Consolidate remaining numpy/tensor/DPG image conversions"*

**Decided 2026-10-01: do the port, for 0.2.10** (maintainer). One resampler fewer is a maintainability gain
in its own right, whatever the speed. The speedup half below stays open, for later.

`DPGAvatarRenderer.configure_backdrop` (`raven/client/avatar_renderer.py`) scales its backdrop with PIL —
`scale = max(...)`, resize, crop — which is exactly what `raven.common.image.utils.fit_cover` now does. Porting
it would leave one resampler in the constellation instead of two, and fold in the sibling `# TODO` already
sitting there ("if the backdrop image is small and/or has a wild aspect ratio, would be more efficient to cut
first, then scale").

**Straight port ≠ speedup, so decide which of the two jobs this is.** A local `fit_cover` would run CPU torch
against PIL's C implementation — a wash at best, because `configure_backdrop` is client-side and Librarian's
client does no local GPU work by design. Real acceleration means doing the resize *server-side*, in `imagefx`.

**That is more expensive than it first looks, because the blur round trip cannot carry the resize.** The two
jobs are separate endpoints of the `imagefx` module, not two filters in one chain:

- `/api/imagefx/process` runs the postprocessor chain, and is **resolution-preserving by construction** —
  `postprocessor.render_into(image_rgba)` writes into the tensor it was given. There is no chain entry that
  could change the output size, so a "resize filter" is not a thing that can be added to the blur call.
- `/api/imagefx/upscale` is where resolution changes live, and it is backed by Anime4K — an *upscaler*. A
  backdrop cover-fit is usually a **downscale** (a large wallpaper into a window), so this is likely the
  wrong tool for the job rather than merely a second call.

So server-side resize means either two round trips (send, resize, receive, send again, blur, receive) or a
new Lanczos resize endpoint alongside the two — and the blur is **conditional** (`if new_blur_state:`), so in
the unblurred case there is no server call today to piggyback on at all. Any of those is a real piece of
work, not a redirect of an existing one.

Then there is the byte cost, which points the same way. The resize currently runs **before** the blur, so it
is the already-downscaled image that goes over the wire; delegating inverts that — full-size pixels out,
small ones back.

None of this is urgent: the resize fires on a window resize, never in a hot loop.

**The third of this shape has now closed** — the avatar upscaler gained a Lanczos mode on 2026-09-08 — so
what is left is this and the numpy/tensor/DPG conversion item, which should go together if they fit. Both
are the same shape: the constellation grew a shared implementation and a call site predates it, so each is
a small port that leaves one fewer resampler or converter behind.

Noticed while extracting `fit_contain` / `fit_cover` for the cleanup preview's thumbnail grid (2026-07-29).

## TODO.md goes stale because nothing in the workflow makes anyone visit it

*Cluster: ? · Cost: ? · Gate: periodic · Filed: 2026-07-29*

The two lists have different failure rates and the reason is mechanical rather than a matter of discipline.
`TODO_DEFERRED.md` stays fresh because the workflow *writes to it as a side effect of doing other work*:
there is a trigger (notice something unrelated mid-task, append it), a closing ritual (resolved items are
deleted), and a reminder (mention new entries after committing). It is maintained by accident.

`TODO.md` has none of those. It is a plan rather than a byproduct, so nothing forces a visit, and items rot
quietly. Verified tonight: the BibTeX umlaut item had been fully implemented for some unknown length of
time and still sat there marked `[Verify]`, while the RAG-by-tool-call item on the same page was accurate —
because that one pointed at a brief, and closing the brief was a ritual that made someone read it.

That contrast suggests the fix rather than more diligence. **Briefs do not go stale, because closing one is
an event.** So candidate directions, in rough order of how much they change:

- Make TODO.md items *point at* briefs wherever a brief exists, so the brief's status line is the truth and
  TODO.md degrades to an index. Cheap, and already how the accurate items behave.
- Give the `[Verify]` marker a ritual — a periodic sweep that actually runs the checks. Tonight showed
  these markers work exactly when someone runs them and never otherwise.
- Reconcile TODO.md as part of closing a brief, explicitly, the way `CHANGELOG.md` is written alongside a
  fix rather than reconstructed at release time.

Worth thinking about before the list grows further; not worth a big refactor of the file itself.

**Half of this has now happened, and the half that is left is the recurring one.** The 2026-08-10 sweep and
the triage that followed it are the one-off reconciliation, and the deletion pass that ended it is the
closing ritual the file never had. Neither of those makes anyone visit the list *again*, which was the
complaint — so what survives is a periodic pass, and the natural hook for it is the release procedure, which
is already a ritual somebody performs.

Discovered while closing brief 10 and finding a stale item next to an accurate one (2026-07-29).

## Make the canned AI greeting optional

*Cluster: system-prompt-and-greeting · Cost: S–M, the largest blocker gone 2026-08-12 · Gate: 0.2.12 (2026-10-09) · Filed: 2026-07-28 · See also: "System prompt templating: the user should choose where the per-turn facts go", "Modernize the Librarian system prompt / character card"*

A new chat opens with a canned greeting from the AI (`raven.librarian.config`, "Names, AI's greeting"). That is a
2024-ism: as of mid-2026 the first message after the system prompt can just as well be the user's, and an opening
line the AI did not choose is one more thing asserting a personality at a model that does not need it.

Make it optional: blank in config means no greeting node at all, and starting a new chat then points HEAD at the
system prompt instead. The assumption is baked into several places, and one of them fails silently rather than
loudly:

- ~~`chat_controller._get_all_greeting_node_ids` classifies every first user message as a greeting.~~
  **Fixed 2026-08-12** — the one this item flagged as needing "a real fix, not a length tweak", and it was
  the largest blocker. Greeting detection now checks `role == "assistant"` as well as position, so a user
  message sitting where a greeting would be is no longer taken for one. It landed for its own reasons:
  multi-root system prompts made HEAD able to rest on a root, which forced the same distinction.
- `chat_controller`'s `assert k < len(...) - 3`, whose comment enumerates system prompt + greeting + first
  user message.
- `minichat`'s `len(node_id_history) < 4`, counting the greeting as one of four expected nodes.
- `chatutil.factory_reset_datastore` (creates the node) and `appstate._refresh_greeting` (rewrites it on load),
  which is also where "blank means omit" has to be honoured — and with no greeting, `_refresh_greeting` must
  point `new_chat_HEAD` at the system prompt node itself. **That state is supported now**: HEAD resting on a
  root stopped being an anomaly on 2026-08-12, which is what the role check and the one-step descent in
  `_descend_to_latest` were for.

**Two helpers are waiting on this item, deliberately — which makes it more urgent, not less** (2026-08-25,
Juha's point). Deferring a cleanup onto an item does not park the cost; it moves it here and adds to it. The
duplication below goes on being duplicated for as long as this is open, and every reader of either copy has
to work out which is authoritative. `chat_controller`'s
`_get_all_greeting_node_ids` and `_get_all_system_prompt_node_ids` encode two conventions — *a root is a
system prompt node*, and *a greeting is an assistant-role direct child of a root* — and `appstate` re-derives
the first independently (`get_all_root_nodes()`, then an error message about "system prompt nodes", then a
loop variable named `system_prompt_node_id`). That duplication is the usual argument for lifting them into
`chatutil`, and it was considered and declined: the second convention expires when this lands, so promoting
it into the shared layer would only mean un-promoting it. `descend_to_latest` went to `chatutil` the same day
because it is mechanical and outlives the change; these two follow once the answer here is known.

**Keep a greeting for the exhibit.** A visitor facing a blank chat has nothing telling them what this is or
that it is ready — so the night runs with either the current "How can I help you today?" or an explanatory
line. The philosophically correct version lands after.

**One of a set of three**, and they answer one question between them: how much the frontend asserts into the
prompt, and where. This item is *whether* to assert an opening line at all; [Modernize the Librarian system
prompt / character card] is *what* the standing text should say; [System prompt templating] is *when* the
changing facts get substituted, and it is the one that decides whether a card can name the model without
forking the datastore. Deciding them separately risks three answers to one question.

**One place assumes the greeting exists, and it is arithmetic rather than a lookup**: reroll's rewind used
to assert that at least three messages survive it — system prompt, greeting, first user message — which
held because reroll is never offered on the greeting, so the earliest rerollable message sits at index 3.
Without a greeting that becomes 2. The assertion is gone (it derived an index separately from the removal,
which was racy against a rebuild), and `DPGCompleteChatMessage.reroll_message_callback` carries a `TODO`
naming this item. What it protects is unchanged whatever the number is: a *reroll's* rewind must never
reach past the first user message, there being nothing to reroll an answer to below that. Rewinding in
general has no such rule — approve-and-retry aims at a tool node deeper in the branch.

Raised by Juha (2026-07-28).

## TTS reads arXiv IDs digit by digit

*Cluster: ? · Cost: ? · Gate: an investigation first: what to strip from the text, and how · Filed: 2026-07-28*

Qwen likes to cite arXiv papers by their full identifier, and the TTS then says
"twenty twenty six dot zero five ... v three" — long, and the least informative part of the sentence gets the most
speaking time. Detect arXiv IDs in the TTS input (`avatar_controller.preprocess_task`, alongside the existing
Markdown/emoji stripping) and either shorten them to something sayable or drop them from the spoken text while
keeping them in the subtitle, which is where a reader can actually use them.

The spoken and written forms can differ cheaply: `preprocess_task` already holds the sentence in one local and
feeds it to `self.tts.synthesize` and to the subtitler separately, so a second, spoken-form local splits them
without touching the surrounding structure. Prefer that over shortening in place — the ID is exactly the part a
reader wants in full and a listener does not want at all.

Discovered while fixing the zero-segment TTS crash (2026-07-28, reported by Juha).

## Modernize the Librarian system prompt / character card

*Cluster: ? · Cost: S · Gate: 0.2.12 (2026-10-09) · Filed: 2026-07-30 · See also: "Make the canned AI greeting optional", "System prompt templating: the user should choose where the per-turn facts go", `briefs/done/researchers-night/done/15_headless-agent-driver-brief.md` (final section)*

**Keep the Aria persona** (maintainer, 2026-10-01), and test how the model responds to the new card. **Her voice too**: the dry, candid register Qwen shows under the current configuration. What produces it, and how to keep it on purpose, is planned as `investigations/aria-register/` (2026-10-20).

The default system prompt (`raven.librarian.config`) reads as dated for current instruction-tuned models —
"take a deep breath and think step by step", "believe in your abilities and strive for excellence", "you are
NOT automatically updated with new data", an explicit context-window-size line, etc. Much of this is Bronze-Age
prompt-craft: modern models don't need the pep-talk hand-holding, and some of it is mildly counterproductive
(asserting the model's identity/limitations *to* the model). Revisit the whole prompt + character-card default:
keep the genuinely load-bearing behavioral constraints (cite only provided sources, metric units, admit
uncertainty), drop the motivational filler, and reconsider how much identity the frontend should assert at a
modern model at all. Noticed during brief-03 Half-2 image-attach testing (2026-07-17, Juha).

**While rewriting it, add the supported attachment formats.** A user with a file in hand and a doubt about it
should be able to just ask, and get an answer instead of a guess — which matters for the digital-colleague
track, where asking the colleague is the natural move and hunting for a file-type list in the docs is not.
Four things make this less obvious than it looks:

- **Generate the list; never write it down.** `docextract.supported_extensions()` derives from
  `_PLAINTEXT_EXTS + _EXTRACTORS` specifically so the advertised formats cannot drift from the dispatch
  table. A hand-typed list in the prompt reintroduces exactly that drift, and in its worst form: a stale
  prompt does not fail, it makes the model *confidently* tell the user the wrong thing. This is not a
  hypothetical: the attach tooltip drifted this way within days of the office formats landing, by spelling
  the list out instead of asking for it (fixed 2026-07-30 — `_ATTACH_DOC_EXTS_TEXT`, which is the shape the
  prompt should copy).
- **The image list has no `docextract` equivalent, and lives in the wrong place.** `_ATTACH_IMAGE_EXTS` is a
  hardcoded private tuple in `raven/librarian/app.py` — no derived source, and unreachable from anywhere
  `minichat` could share. Assembling the prompt from a single source therefore needs it moved somewhere
  common first (`imagestore` is the natural home, beside the rest of the image-attach knowledge). Its two
  current read sites are both inside `app.py`, which argues for nothing; what forces the move is that the
  next reader is *outside* it.
- **It is model-dependent, so it cannot be one static string.** Documents work on any model; images need a
  VLM. The prompt has to be assembled against the same capability check `app._attach_callback` already
  performs, or a text-only backend will cheerfully promise image support.
- **The system block, not a per-turn inject.** Brief 08 §4 settled the general rule by measurement — what is
  stable for the session lives in the leading system message and stays in the cached prefix; only what
  actually changes per turn is injected. A format list changes only when the model does. (This does not
  contradict that brief's §5 "no capability check in `_perform_injects`": the check above happens once, at
  system-block build time, not per turn.)
- **Say how to attach, not just what.** "Yes, `.docx` works" is a dead end if the model cannot then point at
  the paperclip. The prompt should name the affordance alongside the formats.

**Do not fold `_setup_interaction_style` into the system prompt as a unit**, which is the obvious move and is
wrong. Brief 15's final section works out why: it is three different kinds of thing wearing one name —
deployment facts, conversational manner, and two backend facts that have since moved to per-turn injects
because they change per turn. Each half wants a different home, so the rewrite has to take it apart first.
That analysis exists nowhere else.

Post-exhibit either way: a prompt change needs soak time, and there are more valuable things before the
night. **Decide it with the other two in the set** — "Make the canned AI greeting optional" (whether to
assert an opening line) and "System prompt templating" (when the changing facts get substituted). This item
is the *what*; between them they answer one question about how much identity the frontend asserts at a model
that does not need it told, and where.

Extension raised by Juha (2026-07-30).

## Audit fleet for dict constants that should be `frozendict`

*Cluster: hygiene-sweep · Cost: ? · Gate: ? · Filed: 2026-04-20*

Several modules across Raven hold module-level dict constants that are used as immutable defaults or lookup tables, relying on "don't mutate this" by convention. `unpythonic.frozendict` (already a Raven dep) enforces it with teeth and costs nothing extra; Python 3.15 will also ship a stdlib `frozendict`.

Worth a pass across the fleet to find these and convert them. Low-risk (any call site that was mutating a shared default was a bug anyway), non-urgent.

Discovered during avatar-client-crop brief review (2026-04-20).

## Split `raven.common.nlptools` per backend (reduce import weight)

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-04-21*

`raven.common.nlptools` is a hub module: it imports `torch`, `transformers`, `sentence_transformers`, `flair`, `dehyphen`, and `spacy`. All five ML-engine loaders (spaCy, classifier, dehyphenator, embedder, translator) live in it, so importing the module drags the entire ML stack into any process that touches it.

`raven.client.api` currently imports `nlptools` purely to reach `deserialize_spacy_docs` for the natlang response reconstruction. If a *lighter* client module ever wants to reconstruct spaCy Docs from wire data without pulling transformers/flair/dehyphen, a clean way to do it would be: extract each backend into its own module (e.g. `raven.common.spacy_wire` (planned) for the spaCy serialize/deserialize pair, parallel modules for each of classifier, dehyphenator, embedder, translator), and leave `nlptools` as a thin aggregator that re-exports them.

Why this is deferred: `api.py` already imports torch, qoi, spaCy, etc. for its other endpoints — so `nlptools` riding along costs `api.py` nothing extra *today*. The split pays off only when some caller wants a minimal "just reconstruct a Doc from JSON" importable, which no one currently needs.

The companion effort has since landed: `api.initialize` is lazy in `llmclient` and `hybridir`, so those are importable in minimal-deps CI without triggering the full chain. **That was the parent, and it did not need this** — which is the useful signal here. The next thing to ask for a minimal import is `chat_controller`, whose own item is open, and if that one also lands without needing the split, this item is answered rather than merely unscheduled.

For symmetry, if we ever start splitting, we should do all five backends, not just spaCy.

Discovered during natlang wire-format migration (2026-04-21). Original framing lived in the now-resolved "Language-neutral wire format for the natlang (spaCy) endpoint" item, superseded by this follow-up.

## Uniform load-on-demand for Raven-server modules

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-07-28*

Raven-server keeps every model resident. That is the right default when the server owns the GPU, and the
wrong one on a laptop dGPU where the VRAM budget is already spent on the LLM and the avatar — any new
model (a reranker is the live example) has to displace something or not run at all.

What this wants is not a one-off for whichever module needs it first, but *uniform* load-on-demand across
the server modules: a module declares itself loadable-on-demand, and the server loads on first request
and evicts under pressure. Bolting it onto one module invites each subsequent one to invent its own
policy, which is how the eviction bugs get interesting.

Unverified prior worth measuring before designing around it: on a laptop the PCIe link is narrow (x8 on
a dGPU, x4 over a Thunderbolt eGPU), so load time may make on-demand a non-starter for anything but the
smallest models. Nobody has timed it — and if it *is* slow, running the small model on CPU may beat
loading it to GPU per turn.

Raised while scoping RAG reranking (2026-07-28, Juha).

## Client-local avatar animator (licensing-bounded)

*Cluster: ? · Cost: ? · Gate: postponed indefinitely · Filed: 2026-04-17*

The avatar animator currently lives only in `raven.server.modules.avatar` under AGPL. THA3 upstream (the underlying ML model, vendored in `raven/vendor/tha3/`) is MIT — so the AGPL does not come from the model. It comes from the *detour*: the animator reached Raven through SillyTavern-Extras, which is AGPL, and `raven/avatar/README.md` says the licence exists to comply with that. Raven-side extensions are the one thing that is *not* the source of it.

A client-local animator would be valuable even though the server one stays:

- It extends the "server-optional" story (the goal behind the existing MaybeRemote pattern) to the avatar: a Raven app running standalone could still show the avatar, without requiring the server to be running.
- It enables a **fully-BSD Raven distribution** — simpler to configure for single-app users, and avoids the "license: it's complicated" friction that tends to drive people away from otherwise-perfectly-serviceable software. Note this is not a relicensing decision available unilaterally: it is a *rewrite* of the parts Juha did not author, which is what makes deprioritizing straightforwardly right rather than a judgement call. Everything unilaterally relicensable has already been relicensed — the postprocessor in particular. What remains derived is the **service skeleton**: the THA3 + distilBERT wiring and the `x-multipart-replace` video-streaming approach, built on and partly rewritten, but from ST-Extras. "Partly rewritten but derived" is the hardest of the three positions — wholly inherited is clear and wholly rewritten is clear, while a substantially reworked file has no bright line where derivation ends, so the rewrite's *endpoint* is unfalsifiable without someone qualified saying it is now a different program. A stronger reason to defer than the effort estimate is. (OSS licences bind on *distribution*, so private experimentation is unconstrained — though that is a lot of building for something that could not be pushed to GitHub.)
- It skips the QOI encode/decode + loopback-socket round-trip. This *may* be a meaningful latency contributor even on localhost setups — needs measuring before being used as justification. On a non-localhost server setup, the user has put the server elsewhere for a reason (shared GPU across machines, a specific box with the VRAM, etc.), so "skip the network" isn't really the escape for those cases — a client-local animator helps only standalone / localhost use.

**Per-module authorship provenance on the server side** (for scoping what can / can't be unilaterally relicensed):

- `raven.server.app` — the Flask application proper. Has external contributors from the SillyTavern-extras era (and possibly earlier). Shared authorship.
- `raven.server.modules.websearch` — ~90 % from SillyTavern-extras, then patched by porting later modifications from SillyTavern-selenium (JS) into Python. AGPL lineage; not the user's code to relicense.
- `raven.server.modules.avatar` — mostly user-authored *now*, but with a tangled lineage:
  - The very original avatar module (in SillyTavern-extras, pre-user) was based on example code from THA3 (MIT).
  - Just before the user's first commit on it, it had a `result_feed`, a rudimentary `Animator` class (including its Discordian class docstring, which was a keeper), and little else.
  - Everything that makes the current avatar actually work at 10+ FPS — the optimised animator, sway animation, breathing, blinking, the postprocessor, the addon cel machinery, animefx, morph overriding — is user-authored. Some of this landed already during the SillyTavern-extras era (inside the AGPL project, but authored by the user and therefore his to relicense), the rest was added during Raven's development.
  - Clean-room scoping therefore isn't just "Raven-era = clean": the user's authored contributions pre-date the ST-extras → Raven conversion. The actual scoping would be per-line `git blame` on the final post-deprecation ST-extras snapshot to identify user-authored lines there, combined with all of Raven-era avatar work. Non-user-authored lines from the ST-extras era are the only ones that must not be reused.
- `raven.server.modules.classify` — thin shim over `raven.common.nlptools`. User-authored.
- `raven.server.modules.embeddings` — thin shim over `raven.common.nlptools`. User-authored.
- `raven.server.modules.imagefx` — new in Raven, 100 % user-authored.
- `raven.server.modules.natlang` — new in Raven, 100 % user-authored.
- `raven.server.modules.sanitize` — new in Raven, 100 % user-authored.
- `raven.server.modules.translate` — new in Raven, 100 % user-authored.
- `raven.server.modules.tts`, `raven.server.modules.stt` — new in Raven; the ST-extras versions were discarded when the final ST-extras was converted into the first Raven-Server. 100 % user-authored.

So the AGPL tax on the server side is concentrated in three places: the Flask app scaffolding (`server.app`), `websearch`, and the pre-rewrite foundation of `avatar`. Everything else is user-authored and could in principle be relicensed BSD — but the server as a whole still ships AGPL because of those three.

**Licensing distinction the open question really hinges on:**

- **Web-API RPC between processes** (the current MaybeRemote pattern): two separate products, networked, already clearly fine. No combined-work question.
- **In-process linking** (importing the AGPL module from a BSD caller): analogous to linking object files. *This* is the real AGPL question — does the combined work inherit AGPL, and can AGPL make the BSD caller's effective requirements *stricter* than BSD's?
  - GPL-family consensus: yes, a combined work inherits the strictest applicable license, which is AGPL's intent (prevent embrace-and-extinguish).
  - BSD's permissive posture doesn't change that — BSD code can be used *in* a stricter work, it just can't be *stripped of* attribution.
  - Practical consequence: if a BSD client module imports AGPL server code into the same process, the resulting program is effectively AGPL for distribution purposes.
  - Takeaway: the server stays server-only (RPC boundary, clean); an in-process client-local animator has to be a separate implementation that doesn't import the AGPL module.

**What a client-local animator would require:**

- A clean-room implementation built on MIT-licensed THA3 plus the user's own BSD-licensable contributions (the bulk of the current animator — see authorship breakdown above).
- Per-line `git blame` on the final post-deprecation SillyTavern-extras avatar module to classify each line by author. User-authored lines (from either the ST-extras era or Raven) are reusable; non-user lines from the ST-extras era are the only ones that must not be copied. The Raven-era delta is entirely user-authored and reusable wholesale.
- No code copy-paste from the non-user-authored ST-era portions — even small fragments with shared authorship would re-infect.
- The server-side animator keeps its tangled lineage and stays AGPL; the BSD client-local animator lives in `raven.common.avatar` (planned) or similar, with a cleaner, from-scratch scaffolding around THA3.

The server animator is not going away — it remains indefinitely useful, especially once a JavaScript avatar client exists. A BSD client-local animator is purely additive.

`raven-avatar-pose-editor` should gain a mayberemote mode as well: it currently loads THA3 in-process, which collides with other local GPU consumers (observed 2026-04-24 — CUDA OOM on a 3070 Ti with Qwen + one THA3 instance already resident). Remote mode would let the pose editor run against a separate server process, or share a single THA3 instance with the live animator on the same box.

**This does *not* depend on the client-local animator, and is not licensing-gated** (corrected 2026-07-27 — the earlier wording sequenced it after the clean-room work, which was wrong). Both the server and the pose editor are already AGPL, so a remote mode is just an AGPL client calling an AGPL server over HTTP; no clean-room question arises. The actual blocker is technical: the avatar web API was designed for live animation and does not expose the primitives the pose editor needs. Scoping that gap is the first step.

No action until the user decides whether to pursue the clean-room path. Discovered during speech-extract-to-common discussion (2026-04-17).

## Modules worth testing that are not app entry points

*Cluster: test coverage · Cost: L overall; S–M per module · Gate: none · Filed: 2026-04-17, rescoped from measurement 2026-09-04, re-measured 2026-10-01*

**Measured 2026-09-04**, over the whole local suite — the `ml` and `gui` groups included, which CI cannot
run:

| run | coverage |
|---|---|
| CI's shape (`-m "not ml"`, no GUI) | 51% in CI, 54% locally |
| plus the `ml` group | 57% |
| plus the `gui` group | 57% |

Two things fall out of that and are worth keeping whatever happens to this item:

- **The `gui` group buys no coverage at all** — fourteen more tests, no measurable change. It asserts
  behaviour under a mapped window on code the headless tests already execute. So `--run-gui` is a
  correctness instrument, never a coverage lever.
- **The `ml` group is worth three points**, and the CI↔local gap is three more and separate: optional
  dependencies let locally-importable modules run at all rather than counting as zero.

12,931 statements are missed, and **two thirds sit in fourteen files**. The app entry points among them —
`avatar/settings_editor/app.py`, `cherrypick/app.py`, `avatar/pose_editor/app.py`, `server/app.py`,
`xdot_viewer/app.py`, `conference_timer/app.py`, all at 0% — **are deliberately out of scope** (Juha,
2026-09-04): an `app.py` parses its command line at module scope and cannot be imported under pytest, which
is right for an entry point and fatal for a test.

**Re-measured 2026-10-01**, CI's shape run locally: 59%, and **67% once the `app.py` entry modules left the
measurement** (`[tool.coverage.run] omit`, same day). Before that six of them counted as 0% while Librarian's
and the Visualizer's were missing from the data altogether, so the figure depended on which entry modules
coverage happened to find.

**Two of the low numbers in that run are artefacts.** `visualizer/importer.py` (14%) and `common/nlptools.py`
(17%) have `ml`-marked test modules, which a `-m "not ml"` run skips. With its own tests the importer is at
**76%**. `nlptools`' tests load real models and cover most of it; that it is low in CI is the cost of the
marker, which `raven/visualizer/CLAUDE.md` records as deliberate.

**Ranked by value for effort**, from a survey of the uncovered code that day (statement gains estimated):

1. **`papers/pdf2bib.py`** (0%): no split needed. The prompt closures call the module-global `extract` and
   read only `record.reply` and `record.messages`, so a scripted fake for `extract` drives them all,
   retry-exhausted branches included. S–M, about +300. Check `scripts/check_ci_imports.py` once written.
2. **`common/gui/widgetfinder.py`** (8%): `binary_search_widget` calls no DPG at all, the `is_*_target_y`
   predicates need two `guiutils` calls patched, and the depth-first search runs on an unmapped context.
   Runs in CI. S, about +130.
3. **`common/audio/recorder.py`** (29%): everything goes through `pvrecorder.PvRecorder`, imported inside
   `__init__`, so a stand-in module makes it testable — autostop through `silencegate`, monitor mode, a
   refused second start. S–M, about +160. **A stand-in is the move** (maintainer, 2026-10-01),
   which retires the note at the end of this item that had the recorder staying excluded as hardware-bound.
4. **Cherrypick**: `imageview.py`'s zoom and pan state through the `__new__` stand-in pattern (S, about +90);
   `grid.py`'s bookkeeping on the existing `triage_grid` fixture (S, about +75); `preload.py`'s
   `_preload_one` on a tiny PNG and its two schedulers (S, about +85). Leave `_render` and the `_bg_*` tasks.
5. **`importer.py`'s `_summarize`** now, faked as the keyword tests fake `llmclient`. `import_bibtex` and
   `_reduce_dimension` wait for brief 11's item 5, which reorders the stages they would pin. Otherwise the
   importer's coverage is fine as it is (maintainer, 2026-10-01).
6. **`chat_controller.py`**: a slice of about +100 through the existing stand-ins — `find_tool_call_origin`,
   `get_chatlog_as_markdown`, `refresh_system_injects_if_stale`, `delete_revision`, the prefill bail-outs.
   Local only until its import chain is cleared (its own item, 0.2.12). The rest is widget building, and
   `ai_turn`'s event dispatch is interleaved line by line with widget calls: L, and not worth it.

Skip: splitting `nlptools` (L, and its code is already tested), `ai_turn`, imageview's rendering.

The 2026-09-04 picture, for comparison — what is left is worth covering where reasonable, largest first:

| file | missed | covered |
|---|---|---|
| `librarian/chat_controller.py` | 1544 | 12% |
| `cherrypick/imageview.py` | 590 | 10% |
| `visualizer/info_panel.py` | 514 | 32% |
| `papers/pdf2bib.py` | 440 | 0% |
| `client/avatar_renderer.py` | 372 | 9% |
| `client/avatar_controller.py` | 303 | 21% |
| `librarian/hybridir.py` | 208 | 69% |
| `vendor/DearPyGui_Markdown/text_entities.py` | 206 | 33% |

**`pdf2bib` is the odd one out and the obvious first pick**: a headless CLI tool at 0%, with nothing
structural in the way — unlike the rest, it needs no DPG context and no widget.

**`chat_controller` is the largest by a distance** and is not an entry point, so its 12% is a real gap
rather than a structural one. It is also where the extract-then-test move keeps paying: every recent
addition there — `format_message_metadata_line`, `format_excerpt_notice`, `_clipboard_text`, `_export_text`
— was pulled out of a widget builder precisely so it could be asserted, and each is covered.

Still uncovered from this item's original 2026-04-17 list, which has otherwise been worked off (`bgtask`,
`layout_math`, `deviceinfo`, `messagebox`, `utils`, `fontsetup`, `helpcard`, `vumeter` all have tests now):

- `raven/common/hfutil.py` — HuggingFace model installer. The path computation and repo-name parsing are
  testable with a tmpdir and a monkeypatched `snapshot_download`.
- `raven/common/gui/widgetfinder.py`.
- `raven/common/audio/player.py` stays excluded: genuinely hardware-bound. The recorder no longer does; see the
  ranked list above.

**What to select for**, which is the durable half of this item: behaviour a human cannot reliably eyeball —
state machines, restore-what-you-borrowed contracts, teardown ordering, anything with a lock. What does not
pay is appearance; whether a layout looks right is a screenshot's job, not an assertion's. That DPG runs
headlessly enough to test is no longer news and is recorded in `dpg-notes.md`.

## MPS (Apple Silicon) device synchronization

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-03-30*

`torch.cuda.synchronize()` calls throughout the codebase (preload cache, imageview mip loading) only handle CUDA/ROCm. Apple MPS (`torch.device("mps")`) needs `torch.mps.synchronize()` instead. Audit all `torch.cuda.synchronize` call sites and add MPS equivalents. Consider a `deviceinfo.synchronize(device)` helper.

Discovered during raven-cherrypick compare mode review (2026-03-30).

## pillow-simd for faster PIL image processing

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-03-17*

`pillow-simd` is a drop-in Pillow replacement with SIMD-optimized processing (resize, convert, transpose, etc.). Doesn't accelerate format decoders (libjpeg, libpng), but Raven has real PIL `.resize()` calls that would benefit:

- `raven/client/avatar_renderer.py` — 4 resize calls (backdrop, frame resizing)
- `raven/vendor/tha3/util.py` — Lanczos resize for character images

Limitations: x86-only (no ARM/Mac M-series), may lag behind Pillow releases. Needs `pip uninstall pillow && pip install pillow-simd`.

Discovered during raven-cherrypick loader pipeline design.

## Consolidate remaining numpy/tensor/DPG image conversions

*Cluster: ? · Cost: ? · Gate: later (2026-10-09) · Filed: 2026-03-20 · See also: "Move the avatar backdrop onto `image.utils.fit_cover`"*

`raven/common/image/utils.py` provides canonical `np_to_tensor`, `tensor_to_np`, `tensor_to_dpg_flat`. The `imagefx.py` conversions have been migrated. Remaining sites have intentional differences that make direct replacement impractical:

- `raven/server/modules/avatarutil.py` — involves sRGB ↔ linear colorspace conversion (domain-specific preprocessing, not just axis reordering)
- `raven/avatar/pose_editor/app.py` — pure numpy `.ravel()` for DPG, too simple to benefit from abstraction
- `raven/client/avatar_renderer.py` — pure numpy `/ 255` + `.ravel()` for DPG (3 sites), same
- `raven/vendor/tha3/util.py` — vendored, with custom scale/offset normalization (THA3-specific)

The remaining gain would be single-source-of-truth, not code reduction. Revisit if the avatar pipeline is ever refactored.

Discovered during raven-cherrypick imageutil extraction.

## Adopt dotted import style in remaining modules

*Cluster: hygiene-sweep · Cost: ? · Gate: ? · Filed: 2026-03-20*

Raven style is `from ..common.gui import utils as guiutils` + `guiutils.func()`, not
`from ..common.gui.utils import func` + bare `func()`. The dotted style makes it clear
at the call site where a function comes from. Modules with ambiguous names get an alias
(e.g. `guiutils`, `server_config`, `client_config`).

Cherrypick and xdot_viewer migrated (session 6). The xdotwidget internal
sibling imports (Node, Edge, etc.) are fine as-is — tightly coupled types.

Remaining: audit other Raven apps (Librarian, Visualizer, Server) if desired.

Discovered during raven-cherrypick imageview review.

## Robust public API auditing tool

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-03-18*

A tool that checks all public symbols are listed in `__all__` (PEP 8 compliance). The simple AST approach works for straightforward modules but misses re-exports, macro-generated symbols, and barrel `__init__.py` patterns. See mcpyrate's troubleshooting docs for the full complexity: https://github.com/Technologicat/mcpyrate/blob/master/doc/troubleshooting.md#how-to-list-the-whole-public-api-and-only-the-public-api

Could be a useful addition to pyan3 (static call graph generator already understands Python module structure).

**Build the general tool or none** (Juha, 2026-08-11). Scoping it down to whatever one caller needs is
declined: the value is in handling the hard cases, and a tool that only manages the easy ones reports a
clean bill of health it did not earn. Note that `unpythonic` is the fleet's only macro-using project, so
mcpyrate's full difficulty lands on exactly one consumer.

Discovered during raven-cherrypick development.

## Faster PNG decoder

*Cluster: ? · Cost: ? · Gate: later, with Cherrypick's performance cluster · Filed: 2026-03-18*

PIL's PNG decode via libpng is slow (~59 ms for a 1 MP image). Unlike JPEG (where turbojpeg provides scaled decode), libpng has no equivalent fast path. Options to investigate:
- `cv2.imread` — uses libpng but OpenCV's memory handling may be faster
- `fpng` / `fpnge` — fast PNG codecs, but Python bindings may not exist
- `spng` — simpler PNG library, sometimes faster than libpng
- For thumbnails specifically, could decode at reduced bit depth or skip interlacing

Discovered during raven-cherrypick test drive.

## Preload cache: 16MP image optimization

*Cluster: ? · Cost: ? · Gate: later; Cherrypick works fine for now · Filed: 2026-03-19*

With 16MP images (4624×3472), each cached mipchain is ~342MB as flat arrays. The current 1500MB budget fits only ~4 images, causing most preloads to be dropped after doing the full GPU work (wasted ~530ms each, with GPU contention degrading frame times to ~90ms).

Three improvements needed:
1. **Cap preload mip resolution** — skip the full-res mip in preload (only needed at 1:1 zoom, rare during triage). At 0.5× max, per-image cost drops from 342MB to ~85MB → 17 images fit.
2. **Check budget before submitting** — currently the budget check is in `_on_task_done` (after all the work). Reject early in `schedule()` to avoid wasted GPU work and contention.
3. **Move decode to background thread** — `decode_image` (50-110ms) still runs on the main thread for cache misses. Add `set_image_path`/`set_image_bytes` to ImageView (sans-IO style), folding decode into the bg mip task.
4. **Profile ~300ms mipgen anomaly on non-sequential navigation** — `lanczos.mipchain` takes ~300ms wall-clock on click-after-scroll, but 0ms on End key. Both are cache misses, same image size, same allocator state, no thumbnail or preload contention (confirmed by cancelling all background work). The function contains only async CUDA kernel launches (F.pad, F.conv2d) — nothing that should block. Needs py-spy (GIL analysis) or nsight (CUDA timeline) to identify what's actually blocking. Might be cuDNN autotuning, CUDA memory allocator fragmentation, or something else entirely.
5. **Wait for preload CUDA completion on cancel** — `cancel_pending()` is cooperative (sets flag, doesn't wait). Cancelled preload tasks may still be mid-CUDA-operation (Lanczos mipchain, tensor transfers). The bg_mip_task's `cuda.synchronize` then blocks on both its own work AND the lingering preload ops. Observed: `mipgen=508ms` for 1024×1024 (should be ~1ms) after a far jump. Consider `cuda.synchronize` before starting the bg_mip_task, or use CUDA streams to isolate preload vs display work.

**There is now a concrete corpus to test against**: a large set of 16MP photos from ECCOMAS 2026. Measure on
those before doing the work, and let the measurement decide whether it lands in 0.2.10.

Discovered during raven-cherrypick preload performance session.

## raven-cherrypick: export image sequence (QOI→PNG batch conversion)

*Cluster: ? · Cost: ? · Gate: later · Filed: 2026-03-19*

raven-cherrypick is effectively an image viewer with QOI support, which is rare. This makes it ideal for previewing avatar recordings frame-by-frame. Integrate `raven-qoi2png` CLI functionality so that raven-cherrypick can export avatar recordings for external consumption (e.g. as a PNG image sequence for OpenShot or other video editors).

Discovered during raven-cherrypick preload performance session.

## raven-cherrypick: further reduce idle CPU/GPU load

*Cluster: ? · Cost: ? · Gate: later; Cherrypick works fine for now · Filed: 2026-03-19*

Idle throttle (2026-04-05) reduced CPU load from ~80% to ~20% of one core by sleeping ~80ms between frames when nothing needs updating. The remaining ~20% is the floor cost of `render_dearpygui_frame()` at ~12fps — ImGui resubmits the entire UI each call. Further reduction options: adaptive sleep ramp (80ms → 500ms over ~5s idle, snap back on input), or skipping `render_dearpygui_frame()` entirely (risky — event processing is tied to the render call).

**Take the ramp; it is small.** Skipping the render call stays out of scope for the reason above.

**And measure a second mechanism before assuming the ramp is the whole story** (Juha, 2026-08-11): all
thumbnails are currently kept in VRAM, so a directory with many images builds a very large texture atlas,
which may itself be slowing DPG down. That is unrelated to the idle-frame cost, may dominate on large
directories, and plausibly bears on "raven-cherrypick: low FPS with large images" too.

Originally discovered during raven-cherrypick session 5 (2026-03-19).

## The shared thumbnail grid materializes every tile, not just the visible ones

*Cluster: ? · Cost: M · Gate: ? · Filed: 2026-08-13*

`ThumbnailGrid._rebuild` (`raven.common.gui.thumbnailgrid`) creates a group, a drawlist, a label and a
tooltip for **every entry the filter admits** — "visible" there means "not filtered out", not "on screen" —
and holds a texture per thumbnail. That is why Cherrypick slows down in a huge folder.

**As of 2026-08-13 this is one bug in one place.** The grid was extracted out of Cherrypick that day and the
file dialog's forthcoming grid view will sit on the same widget, so a windowing fix serves both apps at once.
Before the extraction it would have had to be written twice, which is most of why it never was.

The file dialog's escape from the same shape — `clipper=True` on a table — has no counterpart here: the
clipper is a table feature and this is a grid of drawlists. Real windowing is what it takes: keep a pool of
tiles sized to the viewport and repopulate it as the user scrolls, rather than one tile per entry.

**Do not reach for the obvious shortcut.** One drawlist sized to the whole scroll extent renders the X
session unusable, recoverable only from a text terminal — measured 2026-08-13, see `dpg-notes.md`, "Never
size a drawlist to a scroll extent".

`visible_on_screen()` already exists on the widget and reports which tiles the last frame actually drew, so
the "which ones matter" half is solved; what is missing is not creating the rest.

Adjacent but distinct: "raven-cherrypick: low FPS with large images" is about the *image view*, not the grid.

## raven-cherrypick: low FPS with large images

*Cluster: ? · Cost: ? · Gate: later; Cherrypick works fine for now · Filed: 2026-03-28*

With large images (e.g. 4247×891, 5203×1313), steady-state FPS drops to 10–15 (66ms/frame) compared to ~30 FPS for 1MP images. DPG metrics show the bottleneck is in presentation/rendering, not input routing. Likely causes:

- Large `draw_image` textures are expensive to blit every frame.
- Texture pool growth — `_release_texture` accumulates pooled dynamic textures; DPG scans all registered textures O(n) per frame even when not drawn.
- The double `split_frame()` workaround (needed because DPG doesn't guarantee texture upload before rendering within a single frame) adds ~16ms latency per mip during loading, but shouldn't affect steady-state FPS.

Related: the existing "investigate GPU/CPU load at idle" item. Both may benefit from frame-skip when nothing changes, and/or pool trimming to reduce registered texture count.

Discovered during raven-cherrypick deadlock/flash fix session (2026-03-28).

## CLAUDE.md: rephrase DPG pitfall #5 to avoid Claude thinking loops

*Cluster: ? · Cost: ? · Gate: ? · Filed: 2026-03-28*

DPG pitfall #5 (callback thread deadlock pattern) was temporarily removed from CLAUDE.md because it causes Claude Opus and Sonnet to hang when analyzing cherrypick concurrency code. The model reads the complex three-way deadlock description, then enters an unproductive reasoning loop — consistently stalls at ~250–300 output tokens across multiple retries and effort levels.

The information is correct and important (confirmed by C++ source analysis — see `dpg-notes.md`). Needs rephrasing in a way that conveys the same constraints without the chain-of-reasoning structure that triggers the loop. The original text is recoverable from git history.

Discovered during raven-cherrypick debugging session (2026-03-28).

## Audit and slim down project CLAUDE.md

*Cluster: ? · Cost: ? · Gate: periodic · Filed: 2026-03-28*

Raven's CLAUDE.md is growing long, which increases token cost per conversation and may contribute to reasoning issues (see pitfall #5 incident above). Audit for:

- Material that could move to **project-specific skills** (e.g. "how to set up a new Raven DPG app" — the DPG app structure, startup sequence, and key patterns sections are reference material, not per-conversation instructions).
- Material already covered by **sub-project CLAUDE.md files** (Visualizer and Librarian have their own — check for redundancy).
- Material that belongs in the **global `~/.claude/CLAUDE.md`** (see existing deferred item "Triage CLAUDE.md style conventions").
- Sections that are **too detailed for instructions** and would be better as standalone reference docs (like `dpg-notes.md`).

Goal: CLAUDE.md should be concise instructions and constraints, not an encyclopedia. Reference material goes in separate files that can be read on demand.

Discovered during raven-cherrypick debugging session (2026-03-28). Reinforced 2026-04-06: instruction volume caused Claude to lint a .md file despite existing memory saying not to.

**A pass was done recently, so this is now the recurring check rather than an open job.** CLAUDE.md files
grow without bound; what the item is for is noticing that again, not the first noticing.

## Audit typing: abstract parameter types, concrete return types

*Cluster: hygiene-sweep · Cost: ? · Gate: hygiene-sweep · Filed: 2026-03-30*

Raven convention: parameters should use abstract types from `collections.abc` (`Mapping`, `Sequence`, `Iterable`) for widest-possible-accepted semantics. Return types should use concrete lowercase builtins (`tuple[int, int]`, `list[int]`, `dict[str, int]`) — PEP 585, Python 3.9+. The capitalized `typing` forms (`Dict`, `List`, `Tuple`) are deprecated aliases for the builtins and offer no extra width — avoid them. Audit existing type hints across the codebase for consistency.

Discovered during raven-cherrypick compare mode planning (2026-03-30).

## Audit toolbar buttons for WidgetFlash acknowledgment

*Cluster: hygiene-sweep · Cost: ? · Gate: hygiene-sweep · Filed: 2026-03-30*

Check existing toolbar buttons in raven-cherrypick and raven-xdot-viewer for whether their actions should flash green on activation (Raven's convention for acknowledging a click or hotkey press). Other Raven apps (Librarian, Visualizer) already use `WidgetFlash` (via `flash_button`) consistently — cherrypick and xdot-viewer may be missing it.

Discovered during raven-cherrypick compare mode planning (2026-03-30).

## Extract `raven.common` into an upstream library ("corvid")

*Cluster: ? · Cost: ? · Gate: later · Filed: 2026-04-03 · See also: "Rename the distribution to `raven-lab`" (same decision, applied to Raven; do the two together)*

Raven's `common/` package has grown into a general-purpose DPG toolkit: GUI widgets (file dialog, markdown, helpcard, xdot widget, animation framework, VU meter), video/audio processing, networking utils, bgtask infrastructure. This creates a gravitational well — new apps land in Raven because the batteries are there, even when they have nothing to do with NLP/ML.

Extracting `raven.common` (and the vendored DPG extensions) into a standalone library would:
- Let pyan-gui and other non-Raven DPG apps use the toolkit without vendoring
- Move the general DPG notes (`dpg-notes.md`) upstream with the code they document
- Reduce Raven to domain apps (Visualizer, Librarian, Server, Avatar) + ML-specific code
- Clarify the dependency direction: corvid → DPG, Raven → corvid + ML

Short-term: vendor the xdot widget into pyan for pyan-gui. Long-term: extract properly.

**Name settled 2026-08-12: the distribution is `corvid-lab`, matching `raven-lab`.** `corvid` is taken on
PyPI, and the qualified form keeps the family together rather than reaching for an unrelated word.

**Decide the versioned-docstring convention as part of this.** Extraction is the moment the audience changes
from "us, running one version" to "callers pinning a release", which is exactly when `unpythonic`'s *"Changed
in vX.Y.Z: …"* notes start earning their keep. Argued under *Docstrings that describe a previous version, or
argue a design choice at the caller*.

Discovered during tooltip feature session (2026-04-03).

## Avatar settings editor: custom postprocessor chain ordering

*Cluster: ? · Cost: L · Gate: later · Filed: 2026-04-09*

**This is a GUI limitation only** — the band-scheme comment above the first filter definition in
`raven/common/video/postprocessor.py` establishes that the backend has always
supported multiple instances at arbitrary positions: `render_into` applies the chain *positionally*, and
`_priority` is consumed only by `get_filters` to sort the settings-editor panels. The `name` parameter on every
caching filter exists precisely so multiple instances key their caches apart. So this item is "build the
add/remove/reorder GUI", not "make the engine support it".

**What the GUI unlocks, which is more than convenience.** The eventual intent is two raster filters coexisting —
the old, simple `scanlines` and the new `crt` — each usable at *either* diegetic layer: Scene band for a sci-fi
hologram projected into the character's world, Display band for the viewer's own CRT monitor. The filters stop
being "the hologram one" and "the monitor one" and become two looks placeable at either position, or both at
once. That is exactly the freedom the fixed-order, one-instance-per-filter GUI currently withholds, which makes
this item the prerequisite for the whole idea rather than a nicety alongside it.

Note it is **not** a Researchers' Night blocker: the demo needs `crt` working at its default Scene-band
position, which the existing autodiscovery gives it. The placement freedom is the follow-up.

**It is a defect and not only a missing feature, which was not known when this was filed** (2026-08-31).
A chain the editor loads is not merely *displayed* in `_priority` order — it is *rebuilt* in that order
and saved back that way, so opening a hand-ordered `animator.json` and saving it silently rewrites the
chain and changes the look, with nothing said. Two of the three shipped presets had already been bitten:
`redsepia.json` had `desaturate` after `translucent_display`, and `glitchyholo.json` had `noise` and
`digital_glitches` there too. Both were reordered to match what a round-trip produces, so the files are
now consistent with the editor — but the trap is still armed for anyone who hand-edits a chain, and it
disarms itself only when this item lands.

**`crt` shipping at 10.75 rather than the Scene band does not change the argument above, and sharpens
it.** The filter went to the Display band on measurement — everything upstream that resamples or blurs
erases the raster — so the Scene-band reading of it is now the one reachable *only* by hand-editing
`animator.json`, which is the operation this same limitation makes unsafe.

The settings editor currently presents filters in a fixed priority order, with at most one copy of each filter. With the desaturate/monochrome_display and noise/analog_vhs_noise splits, the signal pipeline model is becoming richer — users may want to reorder filters or have multiple instances. The GUI needs drag-and-drop chain building: add/remove filters, reorder freely, support multiple instances of the same filter (with independent `name` keys). Currently, `strip_postprocessor_chain_for_gui` enforces fixed ordering and single instances.

Discovered during postprocessor chain ordering redesign (2026-04-09).

## GPU-accelerated install on any OS and GPU, without editing `pyproject.toml`

*Cluster: dependencies · Cost: ? · Gate: the lab installation; re-scope against the `cu130` move first · Filed: 2026-04-29 · See also: "Move the torch trio to CUDA 13 (`cu130`), and with it to torch 2.14", "Replace `torchaudio.functional.resample`, and drop torchaudio", "`pdm.lock` is gitignored"*

**The aim** (maintainer, 2026-10-01): a user installs GPU-accelerated Raven **without editing `pyproject.toml`**,
whatever their OS and whichever brand of GPU they run. **A CPU build is the fallback for a machine with no
compatible GPU, and never what a machine that has one gets by default** — on CPU, Raven is uselessly slow.
This is the install-side half of the root `CLAUDE.md`'s *a supported platform needs no configuration*, which
`deviceinfo`'s `"gpu"` autodetection already keeps at run time. CUDA exists only on Linux and Windows;
macOS gets MPS from PyPI's own wheels, and today a Mac user must remove the `pytorch-gpu` source by hand.
An AMD user on Linux must point it at a ROCm index by hand (since 2026-11-25; README, "Install on Linux with an
AMD GPU (ROCm)").
Whether PDM can choose the torch index per platform is unknown and is the first thing to probe.

**The hand edit is a standing cost on the machine that carries it.** On the AI server (ROCm) the
`pytorch-gpu` URL lives as an uncommitted change to `pyproject.toml`, so every `git pull` needs
`--autostash` (three times on 2026-11-30), and an upstream commit touching that block would conflict.
A second thing to probe, untried: whether PDM's own configuration, which lives outside the repository, can
override a named source's URL for one machine. If it can, the AMD and Mac cases become a one-line setting
per machine, and the tree stays clean.

Raven's `[cuda]` extra currently pulls a torch / torchaudio / torchvision combo pinned to one CUDA toolchain (currently `+cu128`). The PyTorch project ships these via `--index-url https://download.pytorch.org/whl/cuXXX`, and the matching `nvidia-cuda-runtime-cuYY` runtime is also installable as a Python package — so a Raven install could in principle bundle a complete CUDA stack from PyPI without touching the host's toolchain.

Today, switching between machines on different CUDA versions (e.g. one at CUDA 12.8, another at CUDA 13) requires hand-editing `pyproject.toml` and re-running `pdm install`. Worse, a plain `pdm install` quietly upgraded `torchaudio` from `2.10.0+cu128` to `2.11.0` (the latter wants CUDA 13 and silently broke imports on the CUDA-12.8 machine). The fix: pin torch + torchaudio + torchvision together as a CUDA-version-matched group, expose `pdm install -G cuda12` / `-G cuda13` extras, and document the per-machine choice.

In particular, `torchaudio` should be part of the CUDA dep set, pinned to the matching CUDA version — not a free-floating dep that PDM resolves to whatever's latest.

CPU-only path: someone who just wants Raven-visualizer on a laptop without a GPU shouldn't have to learn about extra-dep groups. The default install (`pdm install` with no extras) should pull the CPU build of torch/torchaudio/torchvision; the `-G cudaXX` extras only add CUDA-build alternates. Today GPU support being opt-in is fine (it's the heavy/optional capability), but the CPU torch build still has to *appear*, otherwise `import torch` fails outright. Probably means listing the CPU-build versions in the base `[project] dependencies` (with PyTorch's CPU index URL) and having the `-G cudaXX` extras override the base pins via a higher-priority constraint.

Discovered during the logsetup smoke test (2026-04-29) when a routine `pdm install` (run to refresh a console-script entry point) bumped torchaudio and broke the visualizer's import path. Recurred 2026-06-03 on the CUDA 12.8 machine: adding `trafilatura` triggered a re-resolve that again bumped `torchaudio 2.10.0+cu128 → 2.11.0` (CUDA-13 build, `OSError: libcudart.so.13`); restored with `python -m pip install "torchaudio==2.10.0" --index-url https://download.pytorch.org/whl/cu128`. Second occurrence — this is a recurring tax on every dependency change, not a one-off.

**Absorbed 2026-08-12: "torch / torchaudio CUDA version alignment on fresh installs" was the same problem
filed twice**, from the fresh-install end rather than the switching-machines end. What it added: bare
`pip install torchaudio` against `torch==2.10.0+cu128` pulls the CUDA-13 build from PyPI, which fails to
load; torch, torchvision and torchaudio minor versions had to match (true of the paired releases up to
2.10 — torchaudio 2.11 is forward-compatible with later torch, measured 2026-10-01), and PyPI's default
wheels track the latest CUDA while most installed torch is older. Its follow-ups were to document the workaround in the
README, and to check whether PDM honours PyTorch's index-url convention via `[[tool.pdm.source]]`.

**Re-scope before doing any of it.** Every symptom recorded here and there is torchaudio's, so if
torchaudio goes (see "Replace `torchaudio.functional.resample`, and drop torchaudio"), the stated remedy —
pin torchaudio into the CUDA dep set rather than letting it float — becomes moot, and what survives is the
CPU path — now the fallback for a machine with no compatible GPU, per the aim above, rather than the default.

**Since 2026-10-01 torchaudio is no longer the obstacle** (it is forward-compatible with later torch), and
the `cu130` move rewrites the CUDA dep set anyway. Re-scope against that item: it may settle the
CUDA half outright, leaving the per-platform choice of index. Wanted before the lab installation, which installs a
machine from zero (maintainer, 2026-10-01).

## Convert startup `print()`s to `logger.info()` where appropriate

*Cluster: hygiene-sweep · Cost: ? · Gate: hygiene-sweep · Filed: 2026-04-30*

`raven/server/app.py:11` has had a standing `# TODO: convert prints to use logger where appropriate` for a while; the smoke tests for the new `--log` flag made it concrete. Server startup currently does much of its progress via `print()` ("Server config loaded from '…'", "No API key, accepting all requests", "Initializing avatar on device 'cuda:0' …", etc.) — all log-worthy, none captured by `--log` today. Same pattern in a few other apps where startup status got `print()` instead of `logger.info()` historically.

Pass: grep `print(` in each app's startup region, decide per-call whether it's user-facing tool output (keep as `print`, e.g. `raven-check-cuda`'s ✅/❌ markers) or app status (promote to `logger.info`). The pre-PR `--log` smoke-test diff (`stderr - logfile`) is the easiest way to find candidates.

Vendored prints (e.g. THA3's "Loading the eyebrow decomposer … DONE!!!" at `raven/vendor/tha3/poser/modes/load_poser.py`) are judgment calls — leave alone unless we're already touching the file.

Discovered during the logsetup smoke test (2026-04-30).

## Hybridir: BM25 backend migration for larger corpora

*Cluster: rag-index-concurrency · Cost: ? · Gate: — (value at current scale, not effort) · Filed: 2026-04-27 · Updated: 2026-09-09*

`bm25s` rebuilds the entire keyword index on every commit (full corpus → full reindex; IDF changes mean it can't be incremental in this design). Sub-second on ~1k small documents, so a non-issue today. Will start to pinch around the 10k–100k mark.

**There is a second, independent reason to want this, and it is not about scale** (2026-09-09). Rebuilding
from `self.documents` and saving wholesale is also what makes two processes writing the index destructive
rather than merely slow: the last writer persists an index built from its own in-memory view, and the
other's documents are gone. A segmented backend, whose on-disk state is the source of truth rather than a
projection of one process's memory, removes that failure at the root instead of locking around it. So do
not triage this item on "we are not at 10k documents yet" alone.

**It does not remove the whole problem, though.** `_save_datastore` writes the fulldocs JSON and the
embeddings the same whole-image way, from the same dict, and that store is ours rather than the library's.
Worth checking, before costing a swap on this motive: how much of `self.documents` exists *to serve the
rebuild*, and what of it survives a backend that does not need rebuilding.

The standard fix is the **segmented index** model: each batch of writes lands in a small immutable segment with deletes-as-tombstones, IDF is computed across segments at query time (or partial-pre-aggregated), and a background merge thread occasionally consolidates segments to keep the count bounded. Writes become O(batch); reindex cost is amortized through merges. This is what Lucene / Elasticsearch / Solr / Tantivy all do.

For Raven, the natural migration target is **Tantivy** via the `tantivy-py` Python bindings — a Rust port of the Lucene model, MIT-licensed, no JVM, decent Python ergonomics. Would replace `bm25s` end-to-end. The semantic side (ChromaDB) and the hybrid-fusion logic above stay the same.

Plan when this becomes necessary:

- Audit `_rebuild_keyword_search_index` and `_keyword_retriever` callsites to extract the BM25-specific surface from `HybridIR`.
- Introduce a thin keyword-index abstraction (add / delete / search) so the backend swap touches one module.
- Migrate index storage on first run; existing `bm25s` indices on disk get rebuilt into Tantivy form.

Approximate alternatives if we want to stay on `bm25s`: rebuild on a schedule (every Nth commit, or every M seconds of accumulated edits) rather than on every commit — relevance drifts a tiny bit between rebuilds in exchange for cheaper writes. Cheaper than a full backend swap; doesn't help asymptotically.

Discovered during cancellable-commit work (2026-04-27).

## webfetch: batch-approve several denied hosts at once

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-06-04*

The "approve denied host & retry" override creates a NEW branch per approval (correct, given the
chat store is a forest). But approving several denied fetches one at a time leaves all-but-the-last
branch as noise — each intermediate branch is a dead end the user doesn't want. For a v1 follow-up:
let the user approve a *set* of denied hosts in one action (e.g. multi-select the denied tool nodes,
or an "approve all denials in this turn" button), then re-run all of them on a single new branch.
`retry_tool_calls` currently re-runs exactly one call; the batch version would re-run the union of
approved calls and copy/share the rest — a natural generalization of the same branch-and-rebuild logic.

The approve button sits under the refused result since 2026-10-01 (`_render_denied_host_override`), so
that is where a batch version attaches.

Discovered during the brief-01 GUI override session (2026-06-04).

## scaffold: collect `ai_turn`'s callbacks into a single bundle object

*Cluster: ? · Cost: ? · Gate: ? · Filed: 2026-06-04*

`ai_turn` (and now `retry_tool_calls`) take ~12 individual `on_*` callback parameters, threaded
verbatim through the controller, the test helpers (`run_ai_turn` / `run_retry` rebuild the same dict),
and `retry_tool_calls` → `ai_turn`. The brief flags this as a later cleanup: replace the loose
parameters with one callback-bundle object (an `unpythonic.env` namespace or a small frozen dataclass
of optional callables), constructed once and passed as a unit. Shrinks every signature and call site,
and makes "the AI-turn callback set" a named thing. Do it as a focused refactor so the diff is
mechanical (one bundle type, update each producer/consumer), not entangled with feature work.

Discovered during the brief-01 GUI override session (2026-06-04).

## Fenced code block (```` ``` ````) support in the Markdown renderer

*Cluster: markdown-renderer · Cost: ? · Gate: superseded · Filed: 2026-07-17*

**Superseded by `briefs/markdown-block-rendering-brief.md`.** Same cause as the heading
item, plus the second barrier: `_render_text_paragraphs` splits on single newlines, so a construct spanning
lines cannot form at all. The brief's step 3 removes the split. The renderer has `MessageEntityPre` already,
which is the part the original diagnosis missed.

Discovered during brief-03 Half-2 error-message work (2026-07-17, flagged by Juha).

## The automatic RAG search reads to the model as a mistake it made

*Cluster: ? · Cost: ? · Gate: ? · Filed: 2026-08-04*

The pre-turn search `scaffold` runs on the user's behalf is injected such that the model takes it for **its
own tool call**, with the user's whole message as the query. So when the user asks for something the local
corpus obviously cannot answer, the model does not see "the harness looked and found nothing" — it sees
itself having called `search_documents` with a nonsense query, and stops to apologise for it.

Observed 2026-08-04, Qwen3.5's reasoning on a turn where the user asked for web news (`websearch(query='cosmology news 2026')` was the eventual call):

> The user is asking for "cosmology news from 2026".
> I need to search the web for this topic.
> I have just used the search_documents tool, but that search query was "Please search the web on cosmology news from 2026." which I made a mistake in passing (I should have used the websearch tool for web news, or the search_documents if I meant local docs, but the user explicitly said "search the web").
> Wait, I already used `search_documents` with the wrong query by mistake. Now I should correct this by using the `websearch` tool to find actual cosmology news from 2026.

It recovers, and the answer was fine. The costs are that it spends thinking tokens recovering from a fault
that is not there, and that it is being taught, every turn, that it makes clumsy tool calls — on a model
whose whole value here is judgement about which tool to reach for.

**The cause looks like deliberate silence resolving the wrong way.** The design is careful not to say who
consulted a document — `chatutil.format_consulted_documents` says "'Consulted' is deliberately silent about
*who* consulted" — and silence about the actor is exactly what a model fills in with *me*. Reasonable when
the point was that a pointer costs one line either way; the failure mode is that the model does not merely
fail to know who searched, it actively concludes it was itself, and then that it did so badly.

Direction, not yet a design: make the automatic search *legible as the harness's*. State the actor plainly
("Raven searched the knowledge base automatically, using the user's message as the query"), so the model
reads it as material it was handed rather than as an action it took. Note the query text is itself part of
the problem — a whole user message reads as a badly-chosen query no matter who is blamed for it, which ties
this to brief 09's query-side work.

Related: [Expose the docs-DB source files behind a reply's RAG citations], and the inject-shape measurements
in `investigations/context-injects/`, which is where a fix should be measured rather than assumed.

Found by Juha (2026-08-04), reading the reasoning trace on a websearch turn.

## Markdown tables don't render in the chat view

*Cluster: markdown-renderer · Cost: ? · Gate: superseded · Filed: 2026-08-04*

**Superseded by `briefs/markdown-block-rendering-brief.md`, step 7** — and it is the one
genuine renderer gap of the three: `table` is the only block construct with no `case`. That also makes it
the only one of the three that stays *optional* once the two barriers are removed, rather than falling out
of them.

The argument for doing it, which the brief carries: a table is *structure*. Prose that loses its heading is
still readable; a table that loses its columns is not. Two audiences want it — a model asked to compare
things reaches for a table almost every time, and `trafilatura` extracts a paper's results tables as pipe
tables, as will the docs DB once spreadsheets land. Confirmed live 2026-08-04 on a `webfetch` of a Wikipedia
article, whose lead infobox is a table.

Noticed 2026-08-04 while checking a fetched Wikipedia page's excerpt (flagged by Juha).

## Reasoning traces with indented bullets mis-render (Markdown indented-code-block collision)

*Cluster: markdown-renderer · Cost: ? · Gate: superseded · Filed: 2026-06-05*

A model's reasoning trace that indents its bullets — Gemma 4 emits `    *   Role: ...` with **four leading
spaces** — collides with standard Markdown semantics: 4+ leading spaces is an **indented code block**, so the
whole bullet list renders as verbatim/`Pre`, drawing a grey background box around it. Confirmed it is the
indentation, not stray markup: the stored `reasoning_content` has **zero backticks and zero font tags**
(grepped `chat.json`); the offending lines are literally `'\n    *   Role: Aria...'`.

Two visual manifestations of the same input:
- **On reload / completed message** (whole reasoning rendered as one Markdown block): the 4-space indent fires
  the code-block rule → a grey `Pre` box over the bullets, whose border doesn't match its fill — that mismatch
  is the *existing* stranded-`Pre`-box reflow bug (see the inline-code-box item below), here triggered by the
  indented-code block instead of an inline-code span.
- **While streaming** (reasoning built incrementally): the code-block rule doesn't fire consistently, so the
  `*` markers get mis-parsed as emphasis delimiters across lines — random words tinted pink/teal — and a raw
  `</font>` leaks at the end (the thought-blue color wrapping broken by the list parse).

Not a content-parts (brief 03) regression: the reasoning-bubble rendering is unchanged
(`add_paragraph(reasoning_content, is_thought=True)`); the model's indented output simply meets standard
Markdown. A reroll whose reasoning used `1.`/`2.` numbers at column 0 rendered cleanly.

**Superseded by `briefs/markdown-block-rendering-brief.md`, step 4**, which takes the
cause above as correct — this is the one item of the four whose diagnosis survived — and works out the fix:
step 1 removes the leaked `</font>` for free, and the indentation collision needs a dedent **by common
prefix, never per line**, so that a trace carrying real code keeps its relative indentation. Note that the
zero-backticks grep is a fact about the questions asked rather than about traces in general; ask a coding
question and the trace will contain fenced blocks whose leading whitespace is content. The list-marker
colour is step 5; the `Pre`-box position is the separate stranded-box item below.

Discovered during brief 03 §4 live validation, reported by Juha (2026-06-05).

## DearPyGui_Markdown block constructs need a block container: stranded code boxes, segmented blockquote bars

*Cluster: markdown-renderer · Cost: ? · Gate: ? · Filed: 2026-06-04 · Extended: 2026-08-26*

Inline-code spans (`` `like this` ``) render a grey rounded background box behind the text. The box position is
correct on first render, but when the layout above the span *reflows* — e.g. expanding/collapsing a message's
thinking trace, which pushes the whole answer down — the text moves but the background box stays put, leaving
empty grey rectangles stranded mid-paragraph (observed live: three stranded boxes after expanding a thought
bubble whose answer contained `` `code` `` spans).

Root cause in the vendored renderer: `DearPyGui_Markdown/text_attributes.py` `Code.render` captures the text
group's **absolute** screen position once via `dpg.get_item_pos(dpg_text_group)` and creates the background as
an absolutely-positioned `dpg.add_group(pos=pos)` + drawlist quad. Absolute position doesn't track normal-flow
reflow, so any layout change above the span leaves the box behind. (The thought-bubble show/hide toggle is the
easy repro now that §9/§10 made thinking traces prominent, but window-resize reflow and message edits would
trigger it too.)

Same class as the list markers, which had the identical fault and **is now fixed** (2026-08-26) — so there is
a worked example to copy rather than two directions to choose between. `line_attributes.List` used to reserve
the marker's width with a spacer and then draw the marker itself into `attributes_group` at coordinates read
from `dpg.get_item_pos`; it now puts a *slot* in the flow and fills it in place (`List._fill_marker_slot`),
which needs no position read, needs no layout to have happened, and reflows for free — window resize and
message edits as well as the thought-bubble toggle. `Code` wants the same move: the background box becomes a
sibling of the text in normal flow rather than an absolutely-positioned group.

**The other half, folded in 2026-08-26: a blockquote should have one bar for the whole quote, and today has
one per line.** Its stranding is fixed — `Blockquote.render` puts the bar in its line's row like the markers
— but the bars are separate segments with a gap between them, because the renderer is per-line and the gap
is DPG's vertical item spacing *between sibling rows*. The parent owns that spacing, so nothing inside
`Blockquote` can close it: a taller drawlist only makes its own row taller and the gap survives below it.
(The `extra_height` arithmetic that used to stretch each bar up to meet the previous one was attempting
exactly this, from two more position reads, and was visibly not achieving it.)

**So both halves want the same thing: a block construct needs a block container.** `text_entities.LineEntity.render`
makes one row group per line, all siblings; it would have to group consecutive lines sharing a construct's
`attribute_connector` and wrap them. Given that, a blockquote becomes a horizontal pair — one full-height bar
in a left column, the quoted lines in a right one (Juha's call, 2026-08-26, and the right shape) — and
`Pre`'s background becomes one box behind that container instead of a floating quad. Doing them separately
means two hacks where one structural change serves both, which is why they are now one item.

Cost is higher than the marker fix and lands in the core render loop everything draws through, so it wants
its own live pass. Nested quotes (`depth > 1`) multiply the columns and are the case to check.

One thing the list fix had to get right, which `Code` will meet too: the slot must fill the *whole* width it
reserved. Sizing the bullet's drawlist to the glyph rather than to a digit's cell shortened every unordered
row, so ordered and unordered lists stopped lining up with each other.

Discovered during brief 02 §9/§10 live validation (2026-06-04).

## Emoji support in the Markdown renderer (color emoji as inline images)

*Cluster: markdown-renderer · Cost: ? · Gate: ? · Filed: 2026-07-17*

`dpg_markdown` (vendored) can't show color emoji: DPG/ImGui rasterizes a font's glyphs into a single monochrome
atlas, so emoji code points render as blank boxes (and emoji in LLM replies come out as tofu/`?`, since the body
font has no emoji glyphs at all). This is why Librarian's system/error chat messages avoid symbols like `⚠`/`✓`
(see the error-message construction in `scaffold.py`'s `ai_turn`).

Precisely: full-color emoji would need Dear ImGui's FreeType backend with `LoadColor` (COLR/CPAL or CBDT/CBLC),
which DPG does not expose. That leaves two realistic routes, and they sit at different layers:

- **(a) A monochrome outline emoji font** with a permissive license (e.g. an OpenMoji-Black or Twemoji-mono
  build), added to the atlas. Cheap, but flat glyphs — decide whether that's acceptable before building it.
  This is an atlas-level fix, so it shares machinery with "Find a UI font that renders subscripts *and* has
  symbol coverage".
- **(b) Inline images**, i.e. the sketch below — richer, renderer-level, and the only route that gets actual
  color.

The renderer is the natural home for a fix: it already splits a text run into extents to apply styling, so it
could detect emoji code points and substitute an inline image per emoji instead of a text glyph, sized to the
surrounding text. Implementation sketch: bundle a permissively-licensed emoji set — candidates: Twemoji, Noto
Emoji, OpenMoji (confirm the exact license when picking) — and rasterize **lazily**: a cache (defaultdict-style)
keyed by emoji code point, populated on first encounter, so only emoji that actually appear get turned into
textures. This sidesteps rasterizing the whole set up front (cf. the font-atlas size limits in `dpg-notes.md`).
Emit the cached texture inline where the emoji appears. Enables emoji in chat messages, tooltips, and anywhere
`dpg_markdown` renders.

Discovered during brief-03 Half-2 error-message work (2026-07-17, flagged by Juha).

## The Markdown renderer drops text — one character, or most of a section

*Cluster: markdown-renderer · Cost: M (probe), then S (the DPG fix) · Gate: 0.2.12 (2026-10-09) · Filed: 2026-07-19 · Updated: 2026-10-05*

**Not scheduled before the exhibit, though not ruled out either** (Juha, 2026-09-09): two and a half weeks
left and a queue ahead of it, so it goes if there is time and not otherwise. The atlas hypothesis below predicts the outcome
is settled per *launch* — a run whose fonts packed correctly keeps drawing correctly — so the operator's
remedy is to restart until the card comes up clean, and that session then serves the whole evening. Every
sighting is consistent with that, though nothing has tested it directly: each one is a fresh run, and a help
card's prose is built once per launch, so no sighting has yet had the chance to disagree. Cheap to live with
for one night, and the fix starts at the font atlas, which is not the place to be on the day.

**On the demo path as of 2026-08-19** (Juha), where it had been explicitly kept off for want of anything to
test a fix against.

**The 2026-08-19 sighting is the one to work from: it is the same signature at a scale that shows its
shape.** Seen in `raven-xdot-viewer`, in a single app run that damaged both help cards it drew — the file
dialog's card lost its whole header line, and the app's own card lost most of the prose in the three
Markdown sections below its hotkey table. The next run of the same binary drew both correctly.

What is on the screen, which is worth having exactly because none of it is a guess:

- **The hotkey table above is perfect.** It is `dpg.add_text` in a DPG table, not Markdown.
- **The styled runs survived** — every bold word, every italic word, every red character.
- **The unstyled runs mostly did not**, but were not collapsed: the few surviving characters sit spread
  across each line with blank space where the rest belongs, so the line was laid out at full width.
- **The survivors are a small alphabet** — u, v, w, m, p, z, C, k, O, R, x — repeating across lines that
  otherwise share no words.

**This is what the 2026-08 triage predicted, and it predicted it in detail** (`briefs/todo-triage-output-2026-08.md`,
"start the investigation at the atlas"): a glyph that fails to rasterize draws blank while keeping its
advance width, `dpg_markdown` loads its own fonts at runtime per size and family, and atlas packing varies
between launches. Right-sized gaps, variant-specific, intermittent across runs, and — the part that sharpens
it — the *regular* face is the one that failed while bold and italic were fine, in a window whose plain DPG
text was drawn from a different font item and was unaffected.

So this is no longer "sometimes a letter goes missing" but "sometimes a whole face comes up mostly empty,
and a one-character loss is the small end of it". Start at the atlas.

**2026-09-09, and it narrows the atlas theory by one turn while correcting the bullet above.** Librarian's
help card, page three, drew *"To reach a di&nbsp;&nbsp;erent old chat"* — the word is *different*, in
italics, and **both** its `f`s were blank with their advance widths kept. Three earlier launches that
afternoon, of the same binary against the same string, drew it correctly.

- **An italic run lost glyphs**, where the 2026-08-19 sighting recorded that every styled run survived. So
  "the regular face is the one that fails" is not a property of the defect; it was true of that run.
- **Only the `f`s went, and every one of them in the affected run**, the rest of the word being intact. That
  is a *per-glyph* failure within a face rather than a face coming up empty — the small end of the same
  scale, and the cleanest instance of it yet: one glyph, one face, everything else on the page correct.
- **Not a ligature**, though it looks like one: ImGui does no glyph substitution, so `ff` is two `f`s in the
  atlas, and losing both is losing one glyph twice rather than one ligature once.

Worth having because it is the cheapest reproduction so far — one app, one page, a string that is in the
source rather than in a model's output. **It has no usable rate** (Juha, 2026-09-24): it can turn up on
consecutive launches and then stay away for tens or hundreds — none at all in September until the 24th.
An earlier version of this entry said "roughly one launch in four", which was one afternoon's cluster
rather than a rate.

**2026-09-24: the first sighting in an instance launched with `--repl`, and it overturns "settled per
launch".** Librarian, DPG 2.3.1, the system prompt in the chat view: lowercase `k` and capital `S` blank
with their advance widths kept (*"ma e sense"*, *"ilograms"*, *"[ ystem information"*, *"I O format"*),
in the regular face only — bold text in the same message kept both letters.

- **The text items held the right strings.** Read back over the REPL: every damaged line was a `mvText`
  bound to the regular face's font (id 26), with its `k`s and `S`s present. So nothing upstream of the
  draw dropped a character; the face drew them blank.
- **It healed inside the running instance, with no restart — at the moment a REPL probe ran.** Juha was
  watching the window and saw the damaged lines turn correct as it happened; screenshots bracket it at
  09:48:51.8 (damaged, 4.5 s after the render loop started) and 09:49:47 (correct). Two probes ran in that
  minute, and the heal was seen with the second: a window drawing the whole alphabet and the digits in each
  of the four body faces. The first only read the font items' configuration, and ran while the window was
  probably covered, so it is not strictly excluded — only unobserved. Nothing font-related is in the log.
- **So the atlas hypothesis survives, but not its corollary**, and "restart until it comes up clean" is not
  the only remedy. A glyph missing and then present is consistent with DPG 2.3's automatic character
  ranges — glyphs reach the atlas as text needs them, so drawing characters the atlas does not yet hold
  forces a rebuild, and a rebuild could pick up glyphs an earlier one missed. That mechanism is inferred,
  not read from DPG's source.
- **DPG 2.3.1 is built on ImGui 1.92.5** (the version string, `ImFontBaked` and `RendererHasTextures` are
  all in `_dearpygui.so`) — the release that made the atlas *dynamic*: glyphs are rasterized when first
  needed and reach the GPU as incremental texture updates. That fits the signature — metrics present
  (advance kept) while pixels are not (a missed or overwritten upload), healed by a later update — and
  Raven builds Markdown on background threads, which would race a first-use glyph against the render
  thread's upload. Inferred, not read from DPG's source; but it moves the place to look from "atlas
  packing" to DPG's texture-update path.
- **A second specimen on the very next launch, and a controlled heal** (10:23, same day, Librarian
  relaunched after a code change). Capital `O` blank in the regular face (*"You are N T automatically
  updated"*, *"in IS format"*). With REPL probes into that instance:
  - **A blank glyph stays blank.** Still damaged a minute later, after the chat graph had drawn plenty of
    ordinary new text in the same face — so new text as such does not heal it.
  - **A fresh item drawing it is blank too.** `"NOT|O|o0Q"` bound to the regular face drew as
    `"N T| |o0Q"`, two minutes into the run: the atlas holds a blank `O` for that face, independent of which
    item asks. Drawing the glyph does not repair it.
  - **A large batch of never-seen glyphs repairs it at once.** 249 characters from Latin Extended-A, Greek
    and Cyrillic, drawn in the regular face, and within a second every blank `O` — in the chat and in the
    probe — was drawn correctly. That fits "the atlas grew, and a grown atlas is uploaded whole", which
    would also explain the morning's heal (the alphabet in four faces). Still inferred, but now against a
    controlled before and after.
  - The probes are in the session log only; the shape is a DPG window in the app with `add_text` items bound
    to `font_attributes.Default._fonts[20]`, driven through `--repl`.
- **Not a sighting: underscores vanishing from the chat graph's labels below 1:1** (2026-09-24). Magnified,
  the stroke is there at very low coverage, and a batch of new glyphs did not change it — antialiasing, not
  a glyph missing from the atlas. See "Thin strokes in the chat graph's labels go faint at some zooms".
- **So a startup glyph warm-up would narrow the window without closing it**: printable ASCII and Latin-1
  loaded early would be safe, and any character first seen later (a Greek letter in an abstract) would
  still meet the race. It also has to genuinely draw — ImGui skips transparent and clipped text — and a
  defect with no usable rate cannot be shown fixed by its absence; the evidence for a fix has to come
  from understanding the mechanism.
- Built at the time: the four body faces at size 20 only (ids 26–29); `H1`–`H6` not yet built.

**2026-10-02: the first sighting outside the Markdown faces, and the documented repair did not repair it.**
Librarian, DPG 2.3.1, `--repl`. The avatar's subtitle font (font id 71, size 48, loaded through
`guiutils.load_extra_font` — not one of `dpg_markdown`'s faces) drew blanks with their advance widths kept.

- **What was blank**, read off a probe window drawing the alphabet in font 71: `A C E O`, `g q r`, `0 2 4`
  and the parentheses. A dozen glyphs at once, which is the large end of the scale.
- **`GlyphAtlasRefresh` never touched this font**: it draws its batch in the four Markdown faces only
  (`_faces()`, ids 26–29 in this run). So the startup repair could not have covered it either way.
- **A batch of never-seen glyphs did not heal it.** `_ATLAS_REFRESH_GLYPHS` (440 characters, through Latin
  Extended-A) drawn in font 71 rendered — the new glyphs, Latin-1 and Extended-A included, drew correctly —
  and the same dozen glyphs stayed blank inside the batch itself and in the probe. That is the opposite of
  2026-09-24's controlled heal, where such a batch repaired a blank `O` in face 26 within a second. So "a grown
  atlas is uploaded whole, and that heals it" is not the whole story: either the heal is not reliable, or
  this damage is a different kind — pixels never rasterized, say, rather than an upload missed. Unresolved.
- **The regular Markdown face was intact in the same instance** (face 26, size 20, the same alphabet): the
  damage was confined to one font.
- Probes in the session log only; the shape is the one above, `add_text` items in a DPG window bound to the
  font id, driven through `--repl`, screenshotted with `import -window` (no focus needed).

**2026-10-05: a mechanism, read from DPG's and ImGui's source, that fits every sighting.** Not yet
reproduced, so a hypothesis; but a specific one, and testable.

- **The race.** DPG 2.3.1 on Linux (`src/mvViewport_linux.cpp`, `mvRenderFrame`) takes its context mutex
  for `NewFrame` and for rendering the items, and releases it before `present()`
  (`src/mvGraphics_linux.cpp`), which calls `ImGui::Render()` and `ImGui_ImplOpenGL3_RenderDrawData` with no
  lock. The backend's `UpdateTexture` is where pending glyphs are uploaded: it walks `tex->Updates`, uploads
  each rect, then sets the texture's status to OK.
- **What a background measurement does meanwhile.** `dpg.get_text_size` holds the mutex, which excludes
  nothing in `present()`. In ImGui 1.92 (DPG 2.3.1 pins 1.92.5, docking branch), `CalcTextSize` bakes a
  glyph it has not seen, writing its pixels into the CPU-side atlas and queuing the rect
  (`ImFontAtlasTextureBlockQueueUpload`: status to `WantUpdates`, rect appended to `tex->Updates`).
- **The loss.** A rect queued after the backend's loop and before its `SetStatus(OK)` is left in a list now
  marked done, and the next `NewFrame` (`ImFontAtlasUpdateNewFrame`) clears the list of any texture whose
  status is OK. The glyph has its metrics, so it keeps its advance width, and never reaches the GPU: blank,
  for the rest of the run.
- **Why it fits.**
  - Drawing the glyph again does not repair it: it is already baked, so nothing queues it again.
  - A batch of new glyphs repairs it only when the batch makes the atlas *grow*: a grown atlas is a new
    texture, created whole from the CPU pixels, lost glyph included. 2026-09-24's batch healed and
    2026-10-02's did not, which fits a batch that grew the atlas and one that fit inside it.
    `GlyphAtlasRefresh`'s repair is that accident.
  - No usable rate: the window is microseconds per frame, and is hit only while a background thread is
    measuring a glyph never seen at that size.
  - Who measures off the render thread: `dpg_markdown`'s layout, from its worker thread (about twenty
    `get_text_size` sites in the vendored renderer), and since 2026-10-01 the subtitle card cutter
    (`avatar_controller`, `width_of`), which measures in the subtitle font as each sentence starts speaking
    — the font of 2026-10-02's specimen, the first sighting outside the Markdown faces.
- **A second hazard in the same window, unverified**: an append that reallocates `tex->Updates` while the
  backend iterates it is a use-after-free rather than a blank glyph, which may bear on this cluster's
  segfaults.
- **Ruled out on the way**: GL pixel-store state left by other code (ImGui #8802) — 1.92.5's backend sets
  `GL_UNPACK_ROW_LENGTH` and `GL_UNPACK_ALIGNMENT` itself before each upload, and DPG uses the stock
  backend on Linux (FreeType only on Windows). No ImGui fix after 1.92.5 addresses this; the missing lock is
  DPG's, so a newer ImGui would not help.
- **Same signature elsewhere**: egui lost glyph-atlas deltas the same way, CPU-cached and never uploaded
  ([rigstats #199](https://github.com/dvalfrid/rigstats/issues/199)); its workaround is a periodic forced
  rebuild.

**Decided** (Juha, 2026-10-05): **fix it in DPG, not around it in Raven.** A Raven-side lock around
`render_dearpygui_frame()` plus a measuring wrapper would make every measurement wait for the frame to end,
and the Markdown renderer is slow enough already; a lock in `present()` costs nothing comparable. Report
upstream once we can reproduce it, fix it, and show the fix working. So:

1. **A reproduction probe**: a background thread measuring text at sizes never used before (a new size bakes
   every glyph anew) while the render loop runs, then the glyphs drawn and captured with
   `dpg.output_frame_buffer` and blank cells counted. The negative control is the same run without the
   thread. That gives the rate this bug has never had, which every fix needs to be measured against.
2. **The fix**: the mutex taken in `present()` around the backend's render, built locally and run through
   the probe.
3. **Upstream**: an issue and a PR, with the probe's numbers before and after.

Extending `GlyphAtlasRefresh` to every font an app loads (raised 2026-10-02) was dropped: it does not reach
this mechanism, and heals only when its batch happens to grow the atlas.

**Sighting, 2026-10-05, after startup: so a clean start does not mean a clean run.** Raven-cherrypick, help
card page 2, opened for the first time minutes after launch and well after `GlyphAtlasRefresh` had logged
done. Blank were exactly the glyphs that page was the first to need: bold `c`, `S`, `f`, `+`, `1`, `–`, `9`
(**Esc** drawn `Es`, **Shift+1–9** drawn `hi t`) and the regular face's `:`. Bold `E`, `s`, `h`, `i`, `t`,
already used elsewhere, drew fine. Two faces in one batch fits the mechanism above, the whole page's new
glyphs being measured by the renderer's worker at once. Two things tried through `--repl`, neither
conclusive:

- `GlyphAtlasRefresh` run again repaired nothing, which says nothing: its batch was already in the atlas, so
  it could not grow it.
- 95 glyphs at a fresh 200 px size, drawn nearly transparent in a new window, repaired nothing either. But
  whether that grew the atlas was not checked (DPG exposes no atlas size), nor that the text was drawn at
  all, so this is a negative from an instrument that never produced a positive. The probe in step 1 wants an
  atlas-size reading for exactly this reason.

So the operator's remedy at the top of this item, restart until the card comes up clean, covers only what
was drawn at startup: a card page or a message drawn later can still come out damaged.

**Sighting, 2026-10-08, at the Yrityspäivä event: the subtitles again** (maintainer). Logging was off, so no details were captured.

**Where to start looking, and how to look at a *live* bad instance** (2026-09-09). Every Raven app now takes
`--repl`, which opens an in-process REPL (`raven.common.replserver`); so a launch that comes up damaged can
be interrogated instead of killed, which is what this bug most needed and never had — it is not
reproducible on demand, and the evidence dies with the process.

What to ask it: `dpg_markdown`'s faces are `FontAttribute` subclasses (`Default`, `Bold`, `Italic`,
`BoldItalic`, `H1`…`H6`) in `raven/vendor/DearPyGui_Markdown/attribute_types.py`, and each keeps its own
`_fonts` dict mapping *size* to the DPG font id built lazily by `add_font` at that size. So a session can
enumerate which (face, size) pairs a damaged run actually built, and compare against a good one — the first
question being whether a face that renders blank is even in there, or is there and empty.

**Absorbs "`dpg_markdown` intermittently drops a single letter from rendered text"** (merged 2026-08-12).
That was the same defect reported from the renderer's end rather than the chat view's, and its sighting is
the most informative of the three — see the third one below.

Observed 2026-07-18 in Librarian's chat view: an assistant greeting displayed as
"Hello! I'm here and ready to help.    hat can I do for you?" — the `W` missing, with a visible
run of extra whitespace where it should be.

The data is fine and the markdown stage is fine; both were checked:

- Stored verbatim in the datastore: `"Aria: Hello! I'm here and ready to help. What can I do for you?"`.
- `mistletoe.markdown()` on the scrubbed text returns `<p>...What can I do for you?</p>` intact.
- `chatutil.scrub` only does thought-block surgery plus a final `strip()` — nothing that removes a
  mid-string character.

So the loss happens after markdown, in the rendering stage. The streaming path is ruled out: the
observation was of a *stored* message re-rendered on load, in a later session than the one that
generated it.

**Second sighting 2026-07-30** (Juha), twelve days after the first, so it is a real recurring defect
rather than a one-off — but still rare enough that there is nothing to test a fix against on demand.
This time the AI's **greeting** rendered as "ow can I help you today", losing the leading `H`. It did
not recur after restarting Librarian on the same data.

That occurrence exonerates the two stages that had not yet been checked, both verified against the
actual stored bytes:

- The datastore holds `"Aria: How can I help you today?"` — correct, `H` present.
- `chatutil.remove_persona_from_start_of_line` returns `"How can I help you today?"` — correct. (Worth
  checking, because it had been modified hours earlier; it was not the cause.)
- `chat_controller._render_text_paragraphs` writes each split line verbatim; there is no off-by-one in it.

**What the two sightings have in common, which one alone could not show:** the character lost is the
*first* of the text that follows something the pipeline consumed — the `W` of "What" after a run of
whitespace, the `H` of "How" after the stripped `"Aria: "` prefix. Whatever drops it does so at a
boundary, one character too far.

Also new: the second occurrence was a **freshly created** greeting node (written that session by
`appstate`'s system-prompt repair), not an aged one — so it is not a property of old stored data.

If it reappears, capture the node ID and whether the window had just been resized.

**It is intermittent.** Restarting Librarian re-rendered the same stored node correctly, and it had
never been seen before that one occurrence. So this is not a deterministic function of the input —
feeding the stored string to the renderer in isolation may well render it correctly and prove
nothing. Budget for a race, not for a parsing bug: the vendored `DearPyGui_Markdown` renders from a
persistent worker thread (`CallInNextFrame._worker`), which is already known to be the shaky part of
that module (see the shutdown-segfault note in the vendored-dependencies section of `CLAUDE.md`, and
the untracked URL-highlight bug). A dropped character is consistent with a widget being built from
partially-updated state.

The shape of the loss is still worth recording, since it may fingerprint the race: a capital letter
starting a word after a sentence-ending period, replaced by whitespace rather than deleted outright.

Reproduction is the hard part and the first task — without it, any fix is unfalsifiable. Rendering
the same long-ish message repeatedly (reload the chat in a loop, or rebuild the view many times) and
diffing rendered text against stored text would be the way in.

One lead worth checking first, on the grounds that it is new in this same release cycle: the
Librarian **idle throttle** drops the render loop to ~12 fps when nothing needs updating, and the
vendored renderer hands work back to the main thread via `CallInNextFrame` — so frame cadence is part
of that handoff's timing, and throttling changes the width of any race window in it. A message
rendered on chat load, with the app otherwise idle, is precisely the case the throttle governs. This
is a hypothesis from timing coincidence, not from reading the interaction; if it doesn't pan out
quickly, drop it rather than building on it. (It is also why the observation is treated as a genuine
first occurrence rather than a long-standing bug finally noticed: a dropped letter is the kind of
thing this project's author does reliably catch.)

**Third sighting, 2026-08-04, and the one that points at a layer nobody had checked.** In Librarian's `F1`
card, the letter **m** was missing from *every italic run* in the render — `/home/jje/...` came out
`/ho e/jje/...`, `search_documents` as `search_docu ents` — while non-italic text in the same paragraph kept
its `m`s, and the gap left behind was about one character wide. It did not reproduce on the next launch;
screenshots of both renders were taken. The obvious explanations were checked and eliminated: the font files
do carry the glyph (`fontTools`: `m` present in `OpenSans-Italic.ttf` and `OpenSans-BoldItalic.ttf`), and
Raven's font callback is a bare `dpg.add_font` with no ranges, on DPG 2.3.1 where `add_font_range` is a no-op
anyway. So it is neither missing coverage nor the font-range removal of the same day.

**Start the investigation at the font atlas.** All three sightings eliminated *text-layer* explanations
rigorously — datastore verbatim, `mistletoe` output intact, glyph present in the TTF — and none of them
checked the layer below. *Present in the TTF* is not *present in the rasterized atlas*. `dpg_markdown` loads
fonts at runtime via `markdown_add_font_callback`, per size and per family, italic being a separate font;
a glyph that fails to rasterize renders blank while keeping its advance width, which predicts the observed
signature exactly — a right-sized gap, variant-specific, intermittent across launches as atlas packing
varies. That does not rule out the render-thread race below; it is the cheaper hypothesis to test first, and
it is the one that explains why the italic sighting hit *every* `m` in one variant and no `m` in another.

That the three sightings disagree on the letter *and* on the emphasis is also the strongest available
evidence that this is not about italics. Probably the same bug as the untracked "DearPyGui_Markdown URL
highlight bug (threading-related)" in `CLAUDE.md`'s known-issues list — and note Juha's observation that
that highlight sat **one character off** from its correct position, which matches the boundary signature
above.

Discovered while committing the chat-template fix (2026-07-19).

## Thin strokes in the chat graph's labels go faint at some zooms

*Cluster: chat-graph · Cost: S? · Gate: none · Filed: 2026-09-24*

At some zoom levels the chat graph's labels draw one-pixel strokes so faintly they read as missing: after
`B` framed a branch, `/wiki/Main_Page` looked like `/wiki/Main Page`. Magnified, the underscore is there —
one pale row of low coverage (Juha's crop). During an animated zoom its brightness rises and falls with the
scale, and at 1:1 it draws normally. So it is antialiasing: a stroke about a pixel thick, landing across
two pixel rows at a fractional position, splits its coverage between them.

Ruled out on the live instance at that zoom (labels at 17.53 px, captions at 12.27 px):

- **The text**: the label holds the underscore.
- **The atlas glyph drop**: the whole glyph batch drawn at 17.53 px on every rung left it as it was.
- **Scaling between ladder rungs**: the ladder was then 4, 8, 16, 32, 64, so 17.53 px came from the 16
  rung magnified 1.1×; with an 18 rung added and the label confirmed bound to it, nothing changed.

The direction to try is snapping the label's origin to whole pixels — the renderer places text at
`sy - font_size_px * 0.8`, which is fractional at nearly every zoom — so the stroke lands on one row
instead of straddling two. Whether ImGui then snaps the glyph quads itself is worth reading first.

## The font atlas refresh flashes briefly at startup

*Cluster: markdown-renderer · Cost: S–M · Gate: none · Filed: 2026-09-24 · See also: "The Markdown renderer drops text"*

`animation.GlyphAtlasRefresh`, which every app runs about three seconds after its first frame, shows as a
brief flash of its own window at the viewport's top-left (Juha, 2026-09-24, on Librarian). The window is
meant to be invisible — no title bar, no background, and its text themed to alpha 1/255 — so something in
it is drawn anyway. Not established which: the window's border (ImGui draws one even with no background),
or the text theme not taking effect and the batch drawing at full alpha. One frame-rate screen capture
across the refresh tells the two apart.

Two directions:

- **Hide what shows**, once it is known which it is — a zero border size in the window's theme, say.
- **Load the glyphs without drawing them**, which would make the window unnecessary. ImGui 1.92 loads a
  glyph when it is first looked up, and measuring text looks it up too, so `dpg.get_text_size(batch,
  font=face)` might load the batch with nothing drawn at all. **Probably not**: `investigations/graph-font-atlas/`
  measured Greek and Cyrillic correctly at 1024 px in a process that had never drawn either, which says
  measuring answers from the font's metrics without rasterizing — and only rasterizing would force the
  upload. ImGui's source would settle it; until then, hiding what shows is the likelier fix.

## A wrapped line in the Markdown renderer sometimes keeps the space it wrapped at

*Cluster: markdown-renderer · Cost: ? · Gate: none · Filed: 2026-09-09*

Where a wrapped paragraph breaks at a space, the continuation line occasionally begins with that space, so
its first character sits one space-width right of the lines above and below it. Purely cosmetic — no text
is lost, and the line is otherwise correct — but it is visible wherever a column of prose is narrow enough
to wrap often.

Seen in Librarian's help card, page three, on the *"Nothing is ever discarded…"* and *"The path and the
accepted file types…"* paragraphs, among others. It is not specific to the card: any `dpg_markdown.add_text`
with a `wrap` can show it, and the same ragged left edge is visible in the chat log.

Whether it belongs with the segmentation faults already in this cluster is unknown. It shares their shape —
something going wrong at a run boundary — but it keeps a character where those lose one, so it may be a
separate fault in how a run is split at the wrap point rather than another face of the same one.

Noticed while polishing the help card's two-column prose (2026-09-09).

## webfetch local (client-side) mode

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-06-03*

`websearch` and `webfetch` currently live server-side only. `webfetch` is a candidate for running
client-side too (e.g. to fetch from the client's network vantage — VPN-internal sites the server
can't reach; the SSRF `allow_private_networks` opt-out would come into play there). Two constraints
shape how, and they say "defer", not "do now":

- **Licensing splits the two.** `websearch` is AGPL (a Python port of the SillyTavern-Selenium
  extension) and MUST stay server-side — pulling it into a client process would infect Raven's
  otherwise-BSD client. `webfetch` is Raven's own and could be BSD'd — EXCEPT its Tier-2 fallback
  currently borrows websearch's Selenium driver (`_fetch_tier2` → `websearch.get_driver()`), which is
  in the AGPL module. So a prerequisite is a **clean-room BSD Selenium driver factory** (e.g.
  `raven.common.webdriver` (planned)) that both webfetch and websearch use.

- **Not a `MaybeRemoteService` — the imagefx pattern.** webfetch is *stateless* (no cache, like
  nlp/stt/embeddings), so the 4-layer transparent-dispatch machinery (which earns its keep only when
  there's cache/shape state to hide, as in tts) is overkill. If local mode is built, do it
  imagefx-style: a clean `raven.common.webfetch` (planned) impl the client can call explicitly, with the server
  module delegating to it. No mayberemote class.

- **Low urgency.** Librarian already hard-depends on the server for websearch and RAG embeddings, so
  client-local webfetch does not unlock a standalone Librarian. Build only when a concrete
  client-vantage need appears.

Discovered while wrapping up brief 01 webfetch (2026-06-03).

## Context-window budgeting and conversation compaction (Librarian)

*Cluster: ? · Cost: ? · Gate: mid-term; the prioritization session places it · Filed: 2026-06-04 · See also: `TODO.md`, Librarian → "Context compaction", which holds the compaction design; this item is the budgeting half*

Librarian does not yet budget the prompt against the model's context window, nor compact long
conversations. After brief 02 (LM Studio compat), the loaded context-window figure captured per
backend in `llmclient.setup` (§5) feeds only two consumers: the identity/context line in the
character card (what Librarian *tells the model*) and the context-fill GUI indicator (§7). There
is no enforcement — nothing trims or summarizes history as the prompt approaches the window.

This will start to matter as the tool set grows and a direct file-upload affordance lands (a
scientific fulltext can push the user against the ceiling). When built: budget against the
*loaded* context length (never the model's theoretical max), prefer real `usage.prompt_tokens`
where the backend reports it, and add a compaction strategy (summarize-older-turns or
sliding-window) gated on the fill fraction. The §7 token-counting tiers (local tokenizer /
usage-calibration / idle-prefill) are the measurement substrate this would build on.

Discovered during brief 02 (LM Studio compat) kickoff (2026-06-04).

## Idle prefill fires even when the HEAD's token count is already exact

*Cluster: ? · Cost: ? · Gate: sizing the prompt-identity half below · Filed: 2026-06-04*

`DPGChatController._context_prefill_entrypoint` schedules an idle prefill after a HEAD change to get an exact
`usage.prompt_tokens` count and warm the backend KV cache. It doesn't check whether the current count is
*already exact* — after a normal chat turn, the just-completed `invoke` already returned real `usage` for this
HEAD's prompt, so the indicator is already `X%` and the cache is already warm. The idle prefill fires anyway,
which is a second full prompt-processing pass for nothing.

Fix: no-op when the current HEAD's count is already known-exact — track whether the last count for this HEAD
came from real `usage` or from the calibrated estimate, and prefill only in the second case (or when the
HEAD's prompt has changed since the last exact reading). The exact/estimate bit already drives the `X%` vs
`~X%` typography, so that half of the signal is in hand.

**The parenthesis is the expensive half.** "The HEAD's prompt has changed since the last exact reading" is not
a HEAD comparison: the same HEAD builds a different prompt from one minute to the next, because the injects
carry a datetime and the RAG matches move as the corpus does. So it means tracking *prompt* identity, and the
cheap-looking clause is where the work is. Size that before scheduling this.

**The contention half is fixed (2026-08-26) and was the urgent one.** A superseded or redundant prefill no
longer holds the backend against the user's next turn: it is abandoned outright, `raven.common.netutil.Abort`
shutting the socket down so the read returns at once (`investigations/abort-inflight-request/`). What is left
here is the waste itself — a prefill that need never have run still runs, and still spends the backend's time
— rather than anything the user waits on.

Discovered during brief 02 PR-B work, reported by Juha from live LM Studio use (2026-06-04).

## Streaming thinking is shown as the answer until the closing `</think>` arrives, for models that pre-fill the opening tag

*Cluster: ? · Cost: M · Gate: a per-model "this template pre-fills the open tag" signal, and oobabooga to exercise any of it · Filed: 2026-06-05 · See also: "Upgrade oobabooga and re-check Raven's ooba support"*

**Mostly fixed 2026-08-26, and the remainder is narrower than the original title.** The correction now
happens live rather than at message completion: `StreamParser` emits `reasoning_retcon` on the orphan close,
`invoke` forwards it, and the GUI moves the paragraphs it has already drawn into the thought bubble
(`DPGChatMessage.reclassify_all_paragraphs_as_thought`), undoing the talking animation and re-anchoring the
thinking clock to the first token. minichat, which cannot unprint, marks the boundary retroactively instead.

**What is left is the interval before the close tag**, during which the reasoning is still shown as the
answer, the cloud does not pulsate and the live "Thinking… 12.4s" count does not run. Nothing in the stream
distinguishes that interval from an answer, so closing it needs the parser to *start* inside the block —
which is the speculative fix below, and still gated.

**Do not cost that as a one-line change.** An earlier revision of this item said the *Enable thinking*
toggle was the missing signal and that this became one line once it existed. The toggle shipped on
2026-08-26 and it is not: starting in `_PS_THINK` needs three facts, and the toggle supplies one of them —
thinking is on; the backend does not split reasoning into its own channel; **and this model's template
pre-fills the open tag**. Without the third, a model that has thinking enabled and simply does not reason
this turn puts its entire answer in the thought bubble, with no close ever arriving to end it. That is a
worse failure than the one being fixed, and it is why the retcon went in first: it needs no signal at all
and cannot swallow an answer.

**Every Qwen in the local model archive pre-fills `<think>\n`** — 3.5-4B, 3.5-9B, 3.6-27B, 3.6-35B-A3B and
3.8-27B, measured 2026-08-26 by reading `tokenizer.chat_template` out of each `.gguf` and rendering it with
`add_generation_prompt=True, enable_thinking=True`. Every one ends
`<|im_start|>assistant\n<think>\n`. So this is not a property of unusual models: it is what the models we
actually run do, current generation included, and **the only thing keeping Raven out of this path is the
backend parsing reasoning server-side** and handing it over as `reasoning_content`. LM Studio does that. It
is therefore load-bearing for the demo in a way this item originally did not credit — it was filed as being
about QwQ-32B and Qwen3-2507-as-served-by-ooba, which read as a curiosity.

The mechanism, on any backend that does *not* do that parsing: the model is trained to begin thinking
immediately, so the generated stream starts already inside the think block and emits only the **closing**
`</think>`. The `StreamParser` (`llmclient.py`) starts in
`_PS_TEXT` and only transitions to `_PS_THINK` on seeing an *opening* `<think>` — which never arrives — so the
entire thinking phase streams as `content` events and renders gray (visible answer), not blue (thought). The
*completed* message renders correctly: `chatutil.scrub` already recovers the orphan close (detects a `</think>`
with no matching open and prepends the opening tag — the long-standing QwQ-32B note at `chatutil.py:815-827`),
so the thinking consolidates into its bubble on finalize. Net effect: thinking is gray while streaming, then
"snaps" blue/into-a-bubble on completion. Stopping *mid-thinking* leaves it gray (the close never arrived).

**Not a brief-02 regression** — the pre-PR-B `on_llm_progress` had the identical limitation (its
`inside_think_block` flag also only flipped on a literal `<think>`, so a pre-filled open never registered live);
confirmed by diffing `09a88a7`. Models that emit the opening tag inline (e.g. ooba's Qwen3-VL-30B) are
unaffected — they stream blue correctly both before and after PR-B.

The hard part is that the opening tag's *absence is the correct, expected output* for these models, so there is
no in-stream signal until `</think>` lands — by which point the thinking has already been shown as the answer.
Two fixes were identified, and **(b) is the one that landed**:

- **(a) Start the parser in `_PS_THINK`** when we know the model pre-fills the tag. Still open, and still
  missing its signal: the rendered prompt tail would show the open `<think>`, but ooba renders server-side,
  so reading it needs an `/v1/internal/...` prompt-render probe. See the warning above about what it costs
  to guess instead.
- **(b) On the first orphan `</think>`, re-tint what has already been shown.** Filed as "correct but
  invasive in the streaming renderer", which was true when filed and stopped being true on 2026-08-25:
  the hidden-thinking work made the renderer keep paragraphs as a list of dicts each carrying its own
  `is_thought`, and `_render_text` reads that flag *per paragraph* to choose between the thought bubble and
  the answer group. So the fix became "flip the flag on every paragraph and re-render", which is what
  `replace_last_paragraph` was already doing for one. Landed 2026-08-26.

Related to the "bubble from the first token" item above, but distinct: there the thinking is *already*
detected (blue, just inline); here it is *not detected at all* until the close. This is the
`chatutil.py:827` TODO ("add the opening `<think>` while streaming, or to the prompt?") surfacing in the
typed-event parser.

**Which case you are in is decided by the backend, not by the model.** Three, not two: a backend that sends
`reasoning_content` as its own channel (LM Studio, the demo backend) never exercises tag inference at all;
single-channel with both tags present works; single-channel with a template-prefilled open tag is this bug —
and by the measurement above, that third case is *every model we own*, on any backend that leaves the
parsing to us. Still not exhibit-relevant, but for a narrower reason than first recorded: not because our
models are unaffected, but because the one backend the exhibit uses does the parsing.

**Nothing here has ever been observed running**, and that has not changed. Every claim about the live
behaviour — the old one and the fix — is reasoned from the parser and the renderer, because the only
backend on hand splits reasoning into its own channel and therefore cannot produce the event. The unit
tests pin the parser's output and the event's ordering; they cannot pin what a person sees. So the ooba
upgrade is a gate on *verification* as much as on the remaining feature, and it is the cheaper half to
schedule: it needs a backend, not a design.

Discovered during the brief-02 ooba cross-backend regression test (2026-06-05).

## Parse Gemma's inline tool-call spelling if a raw-passthrough backend needs it

*Cluster: ? · Cost: ? · Gate: — (on hold) · Filed: 2026-06-05 · Blocked by: "Upgrade oobabooga and re-check Raven's ooba support"*

The `StreamParser` (`raven/librarian/llmclient.py`) parses the generic / Qwen inline tool-call form
(`<tool_call>{json}</tool_call>`) but not Gemma's: `<|tool_call>call:NAME{...}<tool_call|>` (inner pipes, a
`call:` prefix, and a non-JSON argument body using Gemma's `<|"|>`-quoted values). On LM Studio — the
live-verified Gemma 4 backend — tool calls arrive structured in the OpenAI `tool_calls` field, so there is
nothing to parse inline. The open question is whether a raw-passthrough backend (oobabooga, or a generic
OpenAI-compat server) serving Gemma emits the tool call inline in `content` instead — exactly the way it does
for the reasoning channel, which is why we added inline `<|channel>thought` parsing. If one does, Gemma
tool-calling on that backend would silently break: the call renders as text and never invokes the tool.

Deferred rather than built speculatively, because (a) the need is unverified — we don't yet know that any
backend we use passes Gemma tool calls inline-raw; and (b) the argument body is not JSON, so a correct parser
must be written against *real captured output*, not guessed. Resolve by: load Gemma 4 on ooba (currently on
Qwen3-2507; ooba is also overdue an update), enable tools, and capture the raw streamed `content` of a
tool-calling turn. If it carries `<|tool_call>call:...` inline, write a parser for that syntax (+ tests)
anchored on the capture. If ooba delivers the call structured instead, close this item — there is nothing to do.

Discovered during the brief-02 Gemma 4 reasoning-channel work (2026-06-05).

## The `calculate` tool takes one expression, and some arithmetic does not fit in one

*Cluster: ? · Cost: M · Gate: none · Filed: 2026-08-25*

`calculate` evaluates a single expression, which is the whole of its safety story — statements are rejected
by parsing in `eval` mode. That is the right v1, and it has a ceiling: a calculation with intermediate
quantities has to be folded into one expression, repeating subexpressions, until it is unreadable to the
model writing it and to the user reading the transcript.

Two routes to multi-step arithmetic, and they differ in what the model has to be taught rather than in what
they compute (Juha raised the first, 2026-08-25):

- **`unpythonic.syntax.do[]`, with `local[]` and `delete[]`.** Exactly the construct for imperative steps in
  expression position, and it is reachable: `mcpyrate`'s expander runs on an AST, and `simpleeval.eval`
  takes `previously_parsed`, so the call site in `llmtools.calculate` is already the one line where an
  expansion pass would go. See the comment there.
- **A sequence of plain assignments**, evaluated in order against an accumulating names dict — `x = 3`,
  then `y = 4`, then `sqrt(x**2 + y**2)`.

**The deciding question is which syntax a language model writes without being argued into it**, and it does
not obviously favour the more interesting route. No model writes `do[local[x := 3], ...]` unprompted, so the
tool description would have to teach it, and a tool whose schema needs a syntax tutorial is one the model
gets wrong under pressure. Plain assignment is syntax every model already writes. Against that, `do[]` keeps
the "one expression" contract literally true, where assignments mean re-admitting statements and re-deciding
what that lets in.

**Both widen the sandbox, and by more than they look.** The allowed-names tables are the whole of what
`calculate` can reach; expanded `do[]` is no longer arithmetic but calls into unpythonic's runtime, so those
helpers would have to be admitted, and assignment needs `simpleeval`'s assignment support switched on.
Whichever is chosen, the "what is not on the list is unreachable" property has to be re-established rather
than assumed — it is the reason the tool is safe to offer at all.

Worth knowing where the idea came from, since it is a pattern rather than a one-off: **a project shipping
macros as its *plugin authors'* interface while its own code stays macro-free** — Salvador E. Tropea's
[KiBot](https://github.com/INTI-CMNB/KiBot), which is `mcpyrate`'s one known downstream user. Raven has no
plugin surface today, so this tool is the only concrete case in sight.

## Reconsider the webfetch allowlist default: ship deny-by-default?

*Cluster: ? · Cost: ? · Gate: none — **allow-all ships for now**, demo included (maintainer, 2026-09-30); revisit if the exposure changes · Filed: 2026-06-05*

`librarian_config.webfetch_allowlist` defaults to `None`, which means **allow-all**: the allowlist gate in
`webfetch_wrapper` (`raven/librarian/llmclient.py`) is skipped entirely (`if allowlist is not None:`), so the
model may fetch any public URL — subject only to the server-side SSRF / private-network / scheme blocks. In
effect the webfetch "constrain the AI's initiative" power switch is **off by default**. This is arguably a
larger exposure than the opt-in `webfetch_trust_search_results` flag (which only does anything once an
allowlist is set): with allow-all, the model can already follow any link a poisoned search result or fetched
page feeds it — the prompt-injection→exfiltration vector the allowlist exists to bound — with no opt-in needed.

A curated, safe baseline already exists in the same config (`webfetch_default_allowlist`: DOI, arXiv, major
publishers, GitHub, Wikipedia, …); it's just not the default — the user opts in by assigning it. The question
is whether to flip the shipped default to deny-by-default, e.g. `webfetch_allowlist = webfetch_default_allowlist`,
so a fresh install is safe out of the box and the user *extends* rather than *enables* the list. Tradeoff:
convenience (allow-all "just works" for any site) vs. safety (the model can't reach an arbitrary host until the
user adds it — but user-typed URLs are already auto-allowed per turn, so the common "read this link I pasted"
flow is unaffected). Server-side network checks remain regardless; this is purely about bounding the model's
*initiative*.

Posture decision for Juha (security vs. convenience for the median scientific user). Noticed during brief-03
review (2026-06-05); pre-existing since the webfetch brief (brief 01) shipped, not introduced by the
content-parts refactor.

**These are two decisions and only one is on a clock.** For exhibit night, set an explicit allowlist in the
demo config — one line, and a machine running unattended in front of strangers is exactly the case the gate
exists for. The *shipped* default is the open question, and it has been open since June; the exhibit is
merely the forcing function that made it visible again.

## Keyboard-layout-aware positional hotkeys across the fleet

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-06-07*

Some Raven apps bind hotkeys *positionally* — keys chosen for their physical location rather than the letter they produce. The first case is `raven-cherrypick`'s WASD navigation (an alias for the arrow keys, plus `Q`/`E` for page up/down, for one-handed triage). On AZERTY (French) that cluster sits at ZQSD; on QWERTZ (German/Swiss) `Z` and `Y` are swapped — so positional bindings land under the wrong fingers for those users.

Offer a `config.py` option to remap the positional cluster per keyboard layout (at minimum WASD↔ZQSD), and ideally autodetect the active layout on the three OS families we support (Linux: `setxkbmap -query` / XKB, or the Wayland compositor; Windows: `GetKeyboardLayout`; macOS: `TISCopyCurrentKeyboardInputSource`). Same problem class as games that assume `[ ] \ '` exist as single keys and won't accept the AltGr'd equivalents on Nordic layouts — don't impose that UX pain on others.

When implementing, sweep the fleet for *every* positional binding, not just cherrypick's WASD. Until then, positional keys stay as aliases beside the layout-independent originals (see `raven-style-guide.md`, "Hotkey discoverability").

Detection mechanics for all three OS families are researched in `briefs/reference/keyboard-layout-detection.md` — including the key finding that DPG reports *layout-translated* keys and hides scancodes (so physical binding isn't reachable, since Raven won't vendor/patch DPG), the two recommended strategies (config override, then OS position→char query for an auto-default), and the Wayland gap. Start there.

Discovered during cherrypick WASD navigation work (2026-06-07).

## Cherrypick: zoom-in doesn't upgrade already-cached preload neighbors

*Cluster: ? · Cost: ? · Gate: later; Cherrypick works fine for now · Filed: 2026-06-09*

The preload cap is adaptive to the current zoom (`raven.common.image.lanczos.mip_scale_for_zoom`): `schedule_neighbors` prefetches each neighbor at the smallest mip that displays crisply at the zoom in effect when it runs. But an already-cached neighbor is skipped (`if idx in self._cache: continue`), so if the user zooms *in* after a neighbor was cached at a smaller scale, that entry keeps its now-too-small mips. The first navigation to it then triggers the on-arrival augment (a one-time re-sharpen); take/donate cycles heal it thereafter.

Correctness is fine (augment fallback covers it); only the instant-crisp guarantee lapses for that one step, in the non-primary zoom-in-mid-browse workflow. If it ever feels worth closing: have `schedule_neighbors` re-issue a neighbor whose cached largest scale (`entry.mips[0][0]`) is below the current `mip_scale_for_zoom`, mirroring the capped-entry eviction `schedule_compare` already does for full-chain upgrades.

Discovered during cherrypick preload adaptive-cap work (2026-06-09).

## Remove the dead inline-`<think>` handling in the chat renderer

*Cluster: markdown-renderer · Cost: ? · Gate: superseded · Filed: 2026-07-16*

**Superseded by `briefs/markdown-block-rendering-brief.md`, step 2**, which absorbs it
because step 3 depends on it: this dead path is the *only* reason `_render_text_paragraphs` splits on single
newlines at all, and that split is the second barrier in front of every multi-line Markdown construct. So
removing it is not tidying alongside that work — it is the thing that unblocks it.

`DPGChatMessage._render_text_paragraphs` (`chat_controller.py`) still splits inline `<think>...</think>` out of a text content-part into a collapsible thought paragraph. That path is dead: since the June 2026 `reasoning_content` migration, thinking is separated before render — at load by `chatutil.upgrade_datastore`, live by the stream parser — so a text part never contains inline `<think>`. It's leftover from last autumn's demo code, not dismantled when the June 2026 thinking-block handling landed.

Remove the `inside_think_block` / `<think>`-detection machinery from `_render_text_paragraphs` (and check whether the `<think>` → "**>>>Thinking>>>**" cosmetic replacement in `_render_text` and the `is_thought` plumbing it feeds become simplifiable too). Verify unreachability first (grep for any message-construction path that could inject raw `<think>` into a content text part, bypassing both migration and the parser). Small, but it's a behavior-adjacent change, so give it its own commit + a quick live check.

Discovered during brief-03 Half-2 doc pass (2026-07-16); the renderer comments already flag the path as dead.

## Upgrade oobabooga and re-check Raven's ooba support

*Cluster: ooba · Cost: ? · Gate: not worth doing at the moment; can safely wait (maintainer, 2026-09-30) · Filed: 2026-07-16*

**This heads the `ooba` cluster**, and a recognized cluster wants a brief when it is scheduled: the
upgrade gates re-testing ooba's `continue_` (the seed is excluded there by `backend_supports_continue`),
the streaming-thinking remainder, Gemma's inline tool-call spelling, and whether anything still reaches
`chatutil.scrub`'s `<think>` repair on ooba — a backstop that may still be reached on LM Studio too (`TODO.md`). Write the brief when the upgrade is picked up, not before.

text-generation-webui (oobabooga) hasn't been pulled in a long time; its OpenAI-compat API may have drifted from what Raven's `llmclient` assumes. Upgrade the local ooba install, then re-validate the ooba code paths against the current version: backend-flavor detection (`detect_backend_flavor`), model-info resolution (`resolve_model_info` — the `/v1/internal/model/info` shape, and whether ooba now exposes a VLM-capability field so `model_is_vlm` can be better than `None`), the `mode: "instruct"` request field, the explicit `continue_` flag, the reasoning/tool-call streaming shape, and the exact token-count endpoint. Live-test a real generation + a tool call + (if supported) an image attach through ooba.

**The `continue_` flag now carries a specific question, and answering it lifts a gate rather than fixing a
bug.** As of 2026-08-28 `invoke` seeds its accumulators from the message being continued, because a backend
that continues by *prefill* — LM Studio, and any generic OpenAI-compatible server — answers with the
continuation alone, and the earlier text was being lost. **ooba is deliberately excluded**, gated on
`settings.backend_supports_continue`, because it continues through a request field of its own and
continuing **worked** there before the seed existed (Juha). Leaving a previously-tested-working shape in
place beats an assumed one when the measurement is months away.

So the check is: **does ooba's `continue_` return the whole message or only the continuation?**

- **Only the continuation** → drop the gate; the seed is right for both, and one mechanism serves everything.
- **The whole message** → the gate is right and should stay, with the answer written beside it so nobody
  re-opens it.

The gate is one clause in `llmclient.invoke`, beside the seed; the join is one expression in its
`build_message`. `test_a_backend_with_a_continue_flag_of_its_own_is_left_alone` pins the current behaviour
and is the test to change.

**This gave `settings.backend_supports_continue` its first use site**, having been set at `configure` time
since the LM Studio compat work and read by nothing — the GUI gating designed for it there was scoped out
and never built, which is why Continue is pressable on LM Studio at all, and therefore why the bug above
was reachable. **Its docstring was wrong and is fixed**: it does not mean "can this backend continue",
which is true of all of them, but "does this backend have a continue field of its own" — i.e. *which
mechanism*, which is what `invoke` needs. The GUI gating still should not simply be built: `TODO.md`'s
*Enable `continue_` on LM Studio* records the belief behind it as **probed wrong**.

**The name still says the old thing.** `backend_supports_continue` reads as a capability question whose
answer is now always yes; `backend_has_continue_flag` would say what it means. Not renamed unilaterally
because the old name appears in the LM Studio compat brief's specified-but-unbuilt GUI gating and in the
`TODO.md` item above, and a rename would leave both arguing about a name that no longer exists.

**New backend variables are the last thing wanted in September**, and 0.2.9 is already carrying a lot. But
note this item **unblocks two others**: the gray-thinking bug and the Gemma inline tool-call item are both
ooba-only and currently untestable, since the install is stale and absent from the 16 GB machine.

Discovered 2026-07-16 (noted by Juha during brief-03 Half-2 pause).

## Make the Librarian chat composer text field resizable

*Cluster: text-input · Cost: ? · Gate: — · Filed: 2026-07-17 · See also: "A multiline text control of our own", which would subsume this*

The composer's multiline text field (`chat_field`, `app.py`) is a fixed height (`gui_config.chat_field_h`, ~5 rows). For essay-length prompts — common in scientific use — a fixed box is a toilet-paper-roll view of the input. Add a drag-to-resize affordance (or a fixed/expand toggle) so the user can grow the field when composing long messages. The composer's outer height is currently fixed on purpose (so the chat/avatar panels don't jump when the staged-image strip appears), so a resize handle would need to grow the whole composer and re-run the panel layout — reuse `_resize_panels`.

Discovered during brief-03 Half-2 composer rework (2026-07-17, flagged by Juha).

## Datastore scaling: a single `chat.json` (+ flat sidecar dir) won't hold years of chats

*Cluster: ? · Cost: ? · Gate: when it becomes unusably slow · Filed: 2026-07-17 · See also: "Version the chat datastore file …"*

Librarian stores *every* chat — all nodes, all payload revisions, across the whole forest — in one
`chat.json` (`chattree.PersistentForest`), and every attachment as a file in one flat
`<datastore>.sidecars/` directory. Both are fine now and for a long while, but neither scales to months/years of daily use:

- **The JSON**: `PersistentForest.save` serializes and rewrites the *entire* file every time it runs. As the
  forest grows to thousands of nodes with revision history, load-at-startup and each save get linearly slower,
  and a corrupted write risks the whole history at once. Since 2026-09-15 Librarian autosaves every
  `llm_autosave_interval` seconds (60 by default, `appstate.start_autosave`), skipping the write when nothing
  changed — so a crash costs at most a minute, and the whole-file rewrite is paid about once a minute while
  a chat is active rather than once at exit.
- **The sidecar dir**: a single flat directory of content-addressed images degrades on some filesystems once it
  holds many thousands of entries (directory-scan and lookup costs); `list_sidecar_files` (used by GC) reads the
  whole directory each time.
- **Finding the roots is still O(n), just less often.** `Forest.get_all_root_nodes` remembers its answer
  against `Forest.generation` since 2026-10-01, so the full-forest scan runs once per change rather than once
  per call. But any change re-arms it, a new revision included, and the chat graph and `get_siblings` on a
  card both ask, so during a streaming reply each write still costs one scan. Good enough at today's sizes
  (maintainer). If it shows up in a profile, the true O(1) answer is an index of roots kept by the mutating
  methods; the cost there is keeping it correct across create, delete, copy, reparent, prune and load, and
  in the scan's order.

Directions to weigh when it matters (don't pre-build): shard the sidecar dir by hash prefix (`ab/cd/<sha>.png`);
move the forest to an on-disk store with incremental writes (SQLite, or append-only revisions) instead of
whole-file JSON rewrites; and/or split/rollover the datastore (per-chat files, or archive old chats out of the
hot store). Any change needs a migration from the current single-file format (`chattree._upgrade` is the hook).

Discovered during brief-03 Half-2 checkpoint C (2026-07-17, flagged by Juha — surfaced by the global "Open chat
data folder" button making the single-store design visible).

## Colorblind-safe status signaling (ok/error flashes distinguished by color alone)

*Cluster: ? · Cost: ? · Gate: later (2026-10-09) · Filed: 2026-07-17*

`animation.flash_button(ok=...)` (and, more broadly, Raven's flash/highlight vocabulary) conveys success vs.
failure by *color alone* — green for ok, red for error. That's invisible to the ~8% of men with red–green
colorblindness. Add a redundant, non-color channel so the distinction survives without color: an icon glyph
(e.g. check vs. cross) folded into the flash message text, a brief symbol overlay, or a shape/position cue. The
flash message string is already shown during the animation, so prefixing the ok/error message with a
distinguishing glyph is the cheapest first step. Audit the other color-only signals too (the "search green"
found-indicator, the VU meter's green/yellow/red — the latter has position redundancy already).

Discovered during brief-03 Half-2 (2026-07-17, flagged by Juha).

## Consolidate the flash palette into named constants

*Cluster: hygiene-sweep · Cost: ? · Gate: hygiene-sweep, first · Filed: 2026-07-30*

A cleanup in `raven.common.gui.animation`, fleet-wide (touching multiple apps), so deferred out of the
checkpoint that surfaced it.

The flash colors are magic tuples repeated across the codebase: the ok-green `(96, 128, 96)` /
`(180, 255, 180)` is *literally* `WidgetFlash`'s own default, re-hardcoded in `flash_button`; the text-green
`(180, 255, 180)` ("search green") recurs in ~7 places (`vumeter`, `visualizer/app`, `visualizer/annotation`,
`xdot_viewer/app`, …); the error-red `(150, 96, 96)` / `(255, 180, 180)` is newer. Extract a small named
palette (success/failure flash background + text) and have `WidgetFlash`'s defaults, `flash_button`, and the
scattered literals reference it.

**Take this one first in the hygiene sweep.** It is the clearest *visible* instance of drift in the file:
the duplication is already present rather than predicted, and `WidgetFlash`'s own default being re-hardcoded
in `flash_button` is the whole phenomenon in one line.

Discovered during brief-03 Half-2 checkpoint C (2026-07-17, flagged by Juha while reviewing `flash_button`).

## The RAG index's document store is written whole, at the end, and not atomically

*Cluster: rag-index-concurrency · Cost: S–M · Gate: none · Filed: 2026-09-09 · See also: "Hybridir: BM25 backend migration for larger corpora"*

Two gaps in how `_save_datastore` and the commit tail persist the fulldocs store, both about surviving an
*uncontrolled* stop — a power cut or a `SIGKILL`, not a Ctrl+C, which is handled.

**It is not an atomic swap.** `_save_datastore` opens the JSON with `"w"` — truncating in place — and hands
`np.savez_compressed` the destination path directly. A crash partway through leaves a fragment where the
whole document store used to be. `chattree.PersistentForest.save` was fixed for exactly this and is the
pattern to copy: a `tempfile.NamedTemporaryFile` in the *destination directory* (`os.replace` is atomic only
within a filesystem) and a rename over the top, with the failure path unlinking the stray temp file.

Note the wrinkle that copying the pattern does not by itself solve: there are **two** files, written in
sequence, so even with each made atomic they can disagree — a new JSON beside old embeddings. That wants
either one file, or a stamp that lets a load detect the mismatch and fall back.

**And it saves only at the end.** A commit applies every pending edit and then writes the keyword index and
the document store once, at the tail, while ChromaDB is written *inside* the loop, per document. So an
uncontrolled stop mid-commit leaves the vector index holding chunks for documents the store has never heard
of, and loses the whole batch's embedding work — on a bulk import, an hour of it. Checkpointing every so
often would bound both.

**The interval is the design question, and it has a ceiling.** Both tail operations are O(the whole corpus)
rather than O(the batch): the keyword index is rebuilt from scratch and the store is dumped in full. So
checkpointing every N documents multiplies that cost by the number of checkpoints. Sub-second on ~1k small
documents and therefore free today; at 10k it is the same wall the backend migration predicts, which argues
for a time-based interval rather than a count.

**Unlike the other two items in this cluster, this one is not dissolved by that migration** (Juha,
2026-09-09). A segmented keyword backend would own its own on-disk state, but the fulldocs store is ours
either way, so it needs atomicity and checkpointing whichever backend wins. Worth doing independently.

## Librarian should keep reading the document index while a separate indexer writes it

*Cluster: rag-index-concurrency · Cost: M · Gate: check ChromaDB's multi-process story first · Filed: 2026-09-09 · See also: "Hybridir: BM25 backend migration for larger corpora"*

**Both items in this cluster may be dissolved rather than built** (Juha, 2026-09-09). The acute failure is
substantially an artifact of `bm25s` having no incremental update, so a segmented backend whose disk state
is authoritative could remove the need for a read-only mode and a handover alike. Decide the backend
question before building either of these; what is worth having in the meantime is the cheap lock, which is
small enough to throw away.

**The defect underneath this, which the two items here are the ambitious answers to.** Nothing guards
`llm_database_dir`. `datastorelock` covers the chat datastore and only that, at two call sites, so
`raven-indexer` and Librarian will happily write the index at the same time — and Librarian writes at
*startup*, not only when a file appears, since `hybridir.setup` reconciles the index against the directory
on construction.

What that costs is not a torn file but a silent loss, the same shape the chat datastore's lock exists for.
`_rebuild_keyword_search_index` rebuilds the whole BM25 index from `self.documents`, the process's own
in-memory dict, and saves it wholesale; the fulldocs JSON is written the same way. So two writers do not
interleave badly — whoever saves last writes an index built only from *its own* view, and everything the
other ingested is gone, with nothing to say so.

**What this item wants:** with an indexer running, Librarian keeps working and the AI keeps reading the
documents, rather than being refused. That needs a genuinely read-only mode in `hybridir` — skip the
reconcile on construction, never start the watcher, never commit. Foundation-layer work, held to that bar.

**The stale-reader question has a simple answer, checked 2026-09-09.** The reader watchdogs the index and
reloads when it changes (Juha's suggestion), and the two things that would make that expensive turn out not
to hold:

- **It does not need to merge.** A strictly read-only reader holds no state of its own that is not on
  disk, so it replaces its in-memory copy wholesale. Merging is only needed by a reader that is *also*
  ahead of disk — which the lock invariant already forbids: only the lock holder may be ahead, and it
  flushes before releasing. Order the handover and there is nothing to merge, in this item or the next.
- **It need not reload often — but only if it watches the right file.** A commit is a loop over the whole
  batch of pending edits, and the two halves of the index persist on different schedules:
  - **ChromaDB is written inside the loop, per document.** Its directory therefore changes continuously
    during a commit, and most of those states are mid-batch.
  - **The bm25s index and the fulldocs JSON are written once, at the tail** (`_rebuild_keyword_search_index`
    then `_save_datastore`, under the "Saving…" progress text).

  So the reader should watch a file from the second group. That gives one event per commit rather than one
  per document, and — the part that makes it the right choice rather than merely the cheap one — the event
  arrives *after* the tail save, which is the point at which the whole index is consistent. Watching the
  Chroma directory would wake the reader repeatedly on states no reader should load.

What is left is the cost of a reload itself, which is O(corpus) — the whole fulldocs JSON, the embeddings,
and the bm25s index — so it wants debouncing if the change signal ever does get chattier.

**The reload itself is cheap, and that is checked**: `_load_datastore` is already a method returning the
documents, and the other two loads are short inline blocks in `__init__` — the `bm25s.BM25.load` plus
`_build_full_id_to_record_index`, and the Chroma `get_collection`. Extracting those two into methods and
calling all three under `datastore_lock` is on the order of thirty lines, most of it moving code.

**What has to be established first, and is not**: whether ChromaDB's `PersistentClient` tolerates a second
process reading a directory another is writing. Believed not to be supported — unverified, and it decides
whether this item is thirty lines or a storage-layer change, so check it before costing anything on the
strength of the paragraph above.

## Hand the index lock over between Librarian and a running indexer

*Cluster: rag-index-concurrency · Cost: L · Gate: the read-only mode above comes first · Filed: 2026-09-09 · See also: "Librarian should keep reading the document index while a separate indexer writes it"*

The behaviour a user would expect if they thought about it: start `raven-indexer` on a folder of several
hundred documents, then open Librarian and work while it runs; when the indexer finishes, Librarian picks
up the writing role, so closing Librarian later does not abandon the batch. And if an indexer is started
afterwards, Librarian hands the role back.

Needs a lock that can be watched and surrendered mid-session rather than held from startup to exit, the
index reopened on each transition, and an answer for what happens to a commit already in flight when the
lock is recalled. The interesting states are all transitions, which is what makes this the hardest of the
three to test rather than merely the largest.

## Expose the docs-DB source files behind a reply's RAG citations

*Cluster: ? · Cost: ? · Gate: wanted this year; with inline citations, and back on the table since automatic search may stay · Filed: 2026-07-18*

**Back on the table, 2026-10-01** (maintainer): retiring the automatic search, which would have made the
missing half moot, is reopened — see brief 13 §4a. Agent memory has the same need to show what was
retrieved, so the two may share a mechanism.

When the AI composes a reply using the document database, it sees a set of retrieved snippets, and that
provenance is already tracked per turn (the payload's `retrieval` field records the query and the snippets the
AI saw). But none of it is surfaced in the GUI — the user can't see *which* documents fed a given answer, nor
open the originals. Expose it: for each stored reply that used RAG, offer a way to view the source snippets and
open the original files they came from (each indexed doc carries its `path`, so "open file" / "open folder"
reuses the `common_utils.open_file` / `open_in_file_manager` provenance-button machinery already built for image
attachments). Design questions when we get to it: where the affordance lives (per-message expander? a side
panel?), and how much of the snippet vs. the whole document to show.

**A piece exists as of 2026-09-29**: a `search_documents` tool result shows each match under a handle on its
document (title, open, folder), from `docs_match_spans` in the tool node's metadata — `_render_document_reference`
in `chat_controller`. What is still missing is the reply side: the automatic search's matches, recorded in the
reply's `retrieval` field, have no handles. Brief 13 §4a would make that moot by retiring the automatic search.

Discovered during the plain-text/PDF interlude (2026-07-18, requested by Juha).

## VLM reranking of mixed-modality search results (post-Nomic)

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-07-18 · See also: "RAG: rerank retrieved chunks and inject only the best few" (Declined — this item is **not** struck by that result; see the note below)*

> **Note (2026-08-06): text cross-encoder reranking was measured and rejected** — see "RAG: rerank
> retrieved chunks…" above. This item is *not* refuted by that, and the distinction is worth stating so
> nobody strikes it by association.
>
> **A VLM is a different kind of thing from a cross-encoder, for text as much as for images.** A
> cross-encoder emits a *similarity score* — the same kind of judgment the two retrieval arms already
> make, which is exactly why collapsing them into it lost: one opinion replacing two independent ones. A
> VLM (or any LLM) **reads and reasons**: it can say whether a passage actually answers the question,
> which is a different kind of evidence rather than a better-scored version of the same kind. On the
> day's own logic that makes it a *more* independent signal than a cross-encoder, not a less one — a
> cross-encoder is trained against much the same relevance objective as the retrievers, and an LLM's
> judgment is not.
>
> The image case is then the extra reach on top: a VLM can look at hits whose only current representation
> is an embedding. But the argument does not depend on images.
>
> What the text result *does* transfer is the placement warning: whatever the model produces should be
> **fused with** the existing evidence rather than replacing the ranking, since reranking the fused list
> was the worst of the three placements tested, on all three corpora.

Once the search feature encodes both text and images (the Nomic plan, autumn 2026 — this supersedes the
CLIP/`clip-ViT-L-14` note still sitting in `hybridir.py`'s image-support TODO comment), a single result set can
mix text snippets and images. Idea: feed the candidate result set to the VLM and ask it to re-prioritize —
neural reranking that can actually *look at* the image hits, not just their embeddings. Composes naturally with
the "hand PDF pages to the VLM as ~1MP images" v2 idea from the attachment work: once images are first-class
search hits, VLM reranking over them is a small step.

Orthogonal sub-question that also needs answering at that time: what should *keyword* (BM25) search do for
images, which have no text? One option: ask the VLM to describe each image and store the description as a
BM25-able text representation. This is the same "the ingestor needs an embeddable/searchable representation of
each file" generalization that the PDF-extraction callback foreshadows — for text it's the extracted plaintext,
for an image it's a caption plus the image embedding.

**Re-test after the Nomic switch.** The rejection above is an empirical result about Raven's *current*
hybridir, where reranking was worse than useless; a new embedder changes the conditions under which it was
obtained.

Discovered during the plain-text/PDF interlude (2026-07-18, raised by Juha).

## Same file formats in the docs DB and in chat attachments

*Cluster: document-ingestion · Cost: ? · Gate: `briefs/design/document-ingestion-sketch.md` — office formats done; images are its brief 7 · Filed: 2026-07-29*

The docs database and chat attachments should accept the *same* set of formats. A user who can attach a file
to a message reasonably expects to be able to drop it in the documents folder, and vice versa; a split between
the two is arbitrary from outside.

**This item heads the `document-ingestion` cluster**: it, "Spreadsheets", "Text out of images", "Vector
figures (`.svg`)" and "Read documents as page images" are faces of one question — what an ingestible
document *is* — and the answers constrain each other. `briefs/design/document-ingestion-sketch.md` holds the
whole picture and splits it into briefs small enough to close (2026-10-01). Page images
is the one that bites on this project's own terms: figure- and equation-heavy literature extracts to prose
that omits the argument, in exactly the corpus Raven exists to read.

This is cheap to hold to, because `raven.common.docextract` is already the single chokepoint for both — the RAG
ingester and the attachment path both call `extract_text`. Adding a format there serves both surfaces at once,
so the symmetry costs nothing extra as long as new formats are added *there* rather than at one call site.

Two halves, gated differently:

- **Office documents** (`.docx`, `.odt`, `.pptx`, `.odp`): no blocker; done for 0.2.8.
- **Images**: the asymmetry runs the other way. Attachments have supported images since brief 03 — it is the
  docs DB that lacks them, so this is the database catching up to a capability that already exists, not a new
  one. Blocked on the Nomic embedder (text and vision in one aligned space): until then there is no way to
  retrieve an image by a text query except captioning at ingest time. Tracked as part of the multimodal search
  plan in `TODO.md` ("RAG PDF ingestion — polish", and the Nomic multimodal-search item).
  - **Visualizer needs images too, and that is the expensive half.** Once the docs DB accepts images, a
    constellation where the Librarian can hold an image but the Visualizer cannot show one is incomplete in the
    same arbitrary way this item is about. Placing images *on the map* is the easy part — a shared text/vision
    embedding space means an image gets a position exactly the way an abstract does, with no new machinery. The
    cost is on the presentation side: the tooltip and the info panel are built around a record that is title +
    abstract + keywords, and neither has any notion of showing a picture. Expect real UX design work there
    (what a hovered image looks like at tooltip size, how a mixed text/image cluster reads, what the info panel
    does with a record whose content *is* the image), not just a rendering branch.

Raised during the 0.2.8 release scoping (2026-07-29, Juha).

## Spreadsheets in the docs DB and attachments (`.xlsx`, `.ods`)

*Cluster: document-ingestion · Cost: ? · Gate: `briefs/design/document-ingestion-sketch.md`, brief 1 · Filed: 2026-07-29 · See also: `briefs/spreadsheet-ingestion-brief.md`*

**Probably M** (maintainer, 2026-10-01): a reasonable extraction from most spreadsheets looks within reach.

Left out of the office-formats work deliberately: a spreadsheet is a different problem class wearing the same
file picker. Its content is tabular, so "the text of this file" is not well defined — reading a sheet row-major
into a paragraph produces something that chunks badly for retrieval and reads poorly when folded into a chat
message. Getting it right means deciding how a table becomes prose (or whether it should become Markdown table
syntax instead, which the model can actually read), and how a multi-sheet workbook maps onto one document.

Worth doing eventually — research data does arrive as spreadsheets — but as its own design question, not as
three more lines in the extractor's dispatch.

Raised while scoping office-format support (2026-07-29, Juha).

## Text out of images, so figures work without a vision model (OCR, and SVG `<text>`)

*Cluster: document-ingestion · Cost: ? · Gate: `briefs/design/document-ingestion-sketch.md`: the SVG half is brief 2, the raster half brief 6 · Filed: 2026-07-30*

The image → text cell of the 2×2 in the SVG item below: given an image, produce its plain text. Wanted for
three distinct reasons, which is what makes it worth building rather than a nice-to-have:

- **A non-vision model can then use an attached figure at all.** Today an image attachment requires a VLM; on a
  text-only model it is dead weight. Text extraction degrades that to "the labels and captions, at least",
  which for a schematic or a plot is often most of the information.
- **RAG can index image attachments.** They are currently opaque to retrieval — a figure in the datastore
  cannot be found by searching for what it says.
- **It makes "where was that figure?" answerable**, which is the same use case as the attachment-browser item.

**Do the SVG half first, and separately.** An SVG carries its labels as `<text>` elements, so extracting them
is XML parsing: no OCR engine, no model, no GPU, deterministic output. That is a small self-contained piece of
work with immediate value, and it is not blocked on any of the decisions the raster half needs.

**The raster half needs a choice that is not obvious, and plain OCR is weaker here than it first looks.** In a
figure or an infographic much of the information is carried by the *layout* — what is next to what, what points
at what, how the panels are ordered — so extracting the text alone discards most of the content (Juha's
estimate: ~90%) and returns a bag of labels with the relationships stripped out. That is enough for "find the
figure that mentions X", and not enough for a model to reason about the figure. Worth stating plainly, because
the first motivation above ("a non-vision model can use the figure") is only partly deliverable by plain OCR,
and an item that promised otherwise would be setting up a disappointment.

That splits the raster half by image kind rather than giving it one answer:

- **Text-bearing images** — scanned pages, screenshots, photographed slides. Classic OCR (Tesseract and
  friends) is genuinely adequate: the content *is* the text, and reading order is mostly linear.
- **Figures and infographics** — the case that motivated the SVG work. Needs layout-aware extraction, which
  means either a VLM transcription pass, or one of the newer document-understanding models that emit structure
  rather than a flat string.

**"It needs a big model" is a weak objection now**, and that reshapes the choice (Juha, 2026-07-30). Current
VLMs are small — the 4B we run for chat handles images, and ~9B covers semi-serious use on a laptop. So a
specialized document-layout model is *not* obviously the economical middle option: if a VLM is already loaded
for chat attachments, adding a second specialized model **increases** total footprint rather than saving it.
The middle option only pays off where no VLM would otherwise be resident at all.

Which shifts the justification, for the better. The strongest reason for this feature is not "so a text-only
model can cope" — that was the weakest of the three, and it is the one small VLMs erode. It is **RAG indexing**,
and specifically the *keyword* half of it. The economics are favourable too: extraction runs once per image at
ingest rather than per query, so a VLM pass is affordable exactly where it is wanted.

**Which half of hybrid retrieval needs this, after Nomic** (Juha, 2026-07-30 — and worth stating precisely,
because the loose version of this claim does not survive the embedder upgrade):

- **Semantic search will not need it.** Nomic embeds images directly into the shared space, so a figure becomes
  retrievable by meaning with no text anywhere in the pipeline. Any argument of the form "RAG needs text" is
  wrong once that lands.
- **BM25 still will.** Keyword search is over tokens; an image contributes none, so a figure stays invisible to
  the keyword half however good the embedder gets. Extracting its text and feeding it to the existing
  tokenization path puts it back in — no new machinery, just a new source of text.

  **But it must be the *fixed* tokenizer, or this actively backfires.** Today's path lowercases and lemmatizes
  indiscriminately, which mangles proper nouns — brief 09 records "Elsevier" being tagged `ADJ` and lemmatized
  to `elsevi` (spaCy 3.8.14 / en_core_web_sm 3.8.0), and its fix is to keep `PROPN` tokens, and tokens with
  internal capitals or digits, verbatim. Figure text is *disproportionately* made of exactly those: instrument
  names, software names, gene and material symbols, axis labels with units and digits. So running OCR output
  through the current tokenizer would destroy precisely the tokens that motivated extracting it, and the
  feature would look implemented while delivering little. **Depends on brief 09's tokenization fix**; do not
  build it before that lands.

That division is not a consolation prize; the halves are complementary here in a principled way. A figure's
text is largely rare, specific tokens — variable names, symbols, proper nouns, instrument labels — which is
exactly the material BM25 is good at and exactly what dense embeddings blur. So the embedder gets the gestalt
of the figure and BM25 gets the precise strings on it, which is the same reason the retrieval is hybrid in the
first place.

So the likely shape is: transcribe with the VLM at ingest, store the result as searchable text alongside the
image, and let the chat path keep sending pixels to whatever model is loaded.

*Unverified pointer, kept in case no VLM is resident:* IBM released document-understanding work in this space
recently (Docling, and a Granite-family vision model for document conversion). Name, capabilities and model
size all need checking before anything is built on it — a lead, not a recommendation.

If any of this lands it is ML-bearing and belongs in the three-layer `common` / `server.modules` /
`mayberemote` shape like the other inference subsystems.

Per the naming discussion in the SVG item: grow this as "give me the text of this file" alongside `docextract`,
rather than as an `imageextract` module that would cement a document-versus-image split the page-images work
breaks anyway.

Raised by Juha (2026-07-30), from the `imageextract` question.

## Vector figures in the docs DB and attachments (`.svg`)

*Cluster: document-ingestion · Cost: ? · Gate: `briefs/design/document-ingestion-sketch.md`, brief 2 · Filed: 2026-07-30*

Hand-authored figures — problem setups, schematics, diagrams — are commonly SVG, because that is what you get
when you draw them yourself for a manuscript rather than exporting them from a plotting library. So this is not
an exotic format for this audience; it is the native form of exactly the figures an author would most want to
discuss with the assistant.

**Rasterize, and route it through the image path rather than `docextract`** (Juha's instinct, 2026-07-30, and
it is the right one). Unlike the office and spreadsheet formats, an SVG's *content is a picture*: what the user
wants the model to see is the rendered figure, not the markup. So it belongs with `imagestore` and needs a
vision model, in the same way an attached PNG does.

The shape already exists. Today's `.qoi` support does transcode-at-ingest — decode a format the pipeline does
not speak, re-encode to one it does — and SVG is the same move with one extra decision:

- **Resolution is ours to choose**, since the source is resolution-independent. The image-storage megapixel cap
  is the natural target: rasterize to fill it rather than picking a DPI. A figure rendered too small is
  illegible to the model in exactly the cases (dense schematics, small annotations) where it matters most.
- **Keep the original SVG as the archival sidecar.** `imagestore` already preserves the original bytes when a
  raster is downscaled, and the same reasoning applies with more force here: the vector source is the
  higher-fidelity artifact, and re-rasterizing later at a different size is only possible if it was kept.

**The `<text>` elements are a free bonus worth taking eventually.** An SVG carries its labels as machine-readable
text, so axis labels, annotations and captions can be extracted without OCR — which would let a *non-vision*
model use the figure's content, and give retrieval something to index. Not a blocker for the rasterize path;
worth noting because raster figures cannot offer this and it is the one respect in which SVG is easier than PNG
rather than harder.

**Security constraint, and it is not boilerplate here.** SVG is XML: it can reference external entities and
remote resources, and a rasterizer that resolves them will fetch them. In an application whose headline promise
is that it runs entirely locally, attaching a figure must not cause a network request. Whatever backend is
chosen has to have external entity resolution and remote fetching disabled, and that should be tested rather
than assumed.

Backend options, none evaluated: `cairosvg` (needs the cairo library), `svglib` + `reportlab` (pure Python),
`rsvg-convert` or the Inkscape CLI (external binaries — fine on a dev box, not acceptable as a runtime
dependency for a distributable app). Prefer an importable library over a subprocess for the usual reasons.

**Where the code goes: `raven.common.image.codec`, not a new module** (decided 2026-07-30, in answer to
"do we need an `imageextract` to go with `docextract`?"). `codec` is already the format-agnostic decoder — it
sniffs magic bytes and reads QOI natively alongside everything Pillow handles — so SVG is one more branch in
`_sniff_format`/`decode` plus an entry in `IMAGE_EXTENSIONS`. Put it there and `imagestore` needs no SVG case at
all, while every other consumer of `codec` gains SVG for free.

- **Render at the SVG's own declared size** (`width`/`height`, or the `viewBox`), so `decode` keeps its
  signature and does not grow a size parameter that only one format honours. The existing downscale-to-cap in
  `imagestore` then applies unchanged. A "render at least N megapixels" policy, if a tiny declared size ever
  makes a figure illegible, is a storage-layer decision and belongs with the cap rather than in the decoder.
- **The wire-format re-encode stays in `imagestore`.** The existing QOI branch there is *not* about decoding —
  `codec` can already read QOI — it is about the stored sidecar having to be a format a `data:` URL can carry
  to the model. SVG needs the same, so that branch generalizes from "QOI → PNG" to "anything the wire cannot
  carry → PNG", which is a small cleanup worth doing at the same time.

**On `imageextract` as a name — split by output, not by source** (revised 2026-07-30, after Juha pointed at the
page-images case). The first answer here was that `imageextract` should be the image-side parallel of
`docextract`, doing bytes → plain text via OCR and SVG `<text>`. That is a real job, but naming it that way
splits along the wrong axis, and the format work already on this list is what breaks it: once PDF and docx
pages are rendered as images, one file feeds both paths at once.

|              | → text                   | → pixels                          |
|--------------|--------------------------|-----------------------------------|
| **document** | `docextract` (exists)    | PDF/docx page images (wanted)     |
| **image**    | OCR; SVG `<text>`        | `image.codec` (exists)            |

`docextract` / `imageextract` names the **rows**, but the two cells in a row have nothing in common — one
parses, the other renders — while the two cells in a *column* are the same job over different inputs, and the
column is what callers actually ask for: RAG wants text regardless of what the file was, the VLM wants pixels
regardless of what the file was. SVG makes the point in miniature, being a document that is a picture and
populating both of its cells; PDF makes it at scale.

The failure to expect, if the row split is kept, is not that some file is awkward — it is that the *bins* stop
being answerable. A PDF rendered to page images has to go in both, so every caller ends up asking "is this a
document or an image?", which is a question about our module names rather than about the file, and which has no
right answer. Sorting by what the caller wants out keeps the question answerable for every input.

So the modules to grow toward are **"give me the text of this file"** (dispatching to pypdf, plain-text, or OCR)
and **"give me pixels for this file"** (dispatching to `codec`, an SVG rasterizer, or a PDF page renderer) —
which is what `docextract` already is for its half of the first column, and what `codec` already is for its half
of the second. Neither needs renaming today; the point is to grow them along the column rather than to add an
`imageextract` that cements the row split.

Cross-reference: [Read documents as page images, for figure- and math-heavy sources] is the item that fills the
top-right cell, and is therefore the one that would force this decision.

Related: [Same file formats in the docs DB and in chat attachments], and the spreadsheet item above — three
formats, three genuinely different problem classes behind one file picker.

Raised by Juha (2026-07-30).

## Read documents as page images, for figure- and math-heavy sources

*Cluster: document-ingestion · Cost: ? · Gate: `briefs/design/document-ingestion-sketch.md`, brief 5, after brief 4 · Filed: 2026-07-29*

Current extraction is **text-layer only**, for PDFs and (as of 0.2.8) office formats alike. That loses exactly
what matters in the sources this project exists to read: equations, plots, diagrams, tables-as-figures. A paper
whose argument lives in its figures extracts to prose that omits the argument.

The other route is to render each page to an image and hand it to a vision model — which Raven can already do
for an *attached* image, so the missing piece is the rendering and the decision of when to use it. Design
questions: when to choose images over text (always for the figure pages? a heuristic? user's choice per file?),
the token cost (a page image is expensive next to a page of text — interacts with the attachment budget in
`llmclient.fit_attachments_to_context`), what to store in the sidecar (the original file, the rendered pages,
or both), and how a page image participates in RAG retrieval at all (this is the same wall the images item
hits — it wants the Nomic aligned space, or captioning).

**Answering "when": never eagerly — give the model a tool to ask for the pages it wants** (Juha, 2026-07-30).
Even conservatively, a page image runs a few thousand tokens; at 3k, a 20-page paper is 60k, about half of a
128k context, for one document. So rendering every page is not a strategy, and neither is a heuristic that
guesses which pages matter before anything has read them. Text extraction stays the default, and a tool —
`read_pdf_page(document, pages)` in the shape of the existing built-ins — lets the model request a page or
range *after* it has read the text and knows where the figure it needs actually is. Raven need not guess the
cost either: `llmclient.image_token_cost` already prices an image per model family, so the budget check can be
exact.

It also makes the capability user-addressable with no new UI: "look at page 32" becomes a tool call.

What that shape requires, none of it free:

- **Page-anchored text.** The model can only ask for page 32 if it knows what is on page 32, so extraction has
  to keep page boundaries rather than concatenating to one blob. `pypdf` already yields text per page; the work
  is not discarding that when the message is built.
- **Deciding which page number is meant.** A paper's printed page 32 is rarely the PDF's 32nd page. The user
  means whichever their reader shows them; the model will parrot whichever the text is labelled with. Pick one
  as canonical — a silently off-by-front-matter page is a confusing failure, because the model will confidently
  discuss the wrong figure.

  Researchers have already solved this socially, so borrow the convention rather than inventing one: say
  *"p. 32 (PDF 5)"*. Have the page-anchored text carry both numbers where the printed one is detectable, and
  have the tool echo both when it answers. Then a mismatch is visible in the transcript instead of silent, the
  model can accept either from the user, and its replies are quotable back to a colleague unchanged.
- **A per-call budget guard.** A model that asks for pages 1–50 must be refused or clamped, not obeyed; one
  call would otherwise consume the context it was meant to conserve.
- **A retention policy, and this is the sharp one.** An injected page image becomes a content part of a chat
  message, so it persists in the linearized history and costs its tokens on *every subsequent turn*, not once.
  That is unlike a tool result, which can later be summarized away. Without a policy, three page requests over
  a long conversation quietly become a permanent 9k tax. Interacts directly with
  [Context-window budgeting and conversation compaction (Librarian)].
- **Caching, which is nearly free given what exists.** A rendered page is a pure function of (document, page,
  render size), so it can live in the content-addressed sidecar store like any other image and be rendered once
  across all chats.

Same shape as [Store large tool results as attachments instead of dumping them into the chat log]: the fix for
"too much material" is to make it *fetchable* rather than to make it smaller.

Distinct from OCR for scanned documents (`TODO.md`, "RAG PDF ingestion — polish"): OCR recovers text that was
always meant to be text. This is about content that is *not* text and never was.

Raised while scoping office-format support (2026-07-29, Juha).

## Librarian's error-reporting sweep: failures should reach the user, not only the log

*Cluster: ? · Cost: L · Gate: none · Filed: 2026-07-29 · Renamed 2026-09-30, from "Librarian doesn't check that the LLM backend has a model loaded", which shipped as the status pill*

**Un-gated from RN2026 on 2026-08-13**, acting on the re-reading this item asked for below. What the
gate was set against — Librarian starting silently against a model-less backend — shipped on 2026-08-12
as the status pill. What remains is the general error-reporting sweep, which is a larger piece of work
than the ruling was sized for and does not belong on a demo deadline.

**The titular case shipped 2026-08-12**, which is what makes the rest of this item the live part.
`llmclient.connect` reports three states — reachable with a model, reachable with none, unreachable — and
`describe_backend_status` centralizes the wording for all four frontends. Librarian shows a status pill above
the composer instead of failing on the first turn, and the two batch tools stop at startup rather than
extracting nothing from several hundred documents. **So the `RN2026` gate was ruled against a half that is
now done, and wants re-reading against what remains**: the general error-reporting sweep below, which is a
larger piece of work than the ruling was sized for.

Starting Librarian against a backend with no model loaded produces no warning; the first turn fails with a raw
`HTTP 400 Bad Request` and the backend's own error text ("No models loaded. Please load a model in the developer
page or use the `lms load` command."). This surfaces as an assistant error message — the failure is visible, but
only after the user has composed and sent something, and the wording is the backend's rather than a Raven-side
"no model is loaded; load one in your backend and reroll."

The connection-time query in `llmclient.setup` already talks to the backend, so it is the natural place to notice
the empty-model case and say so up front — either at startup, or by disabling send with an explanatory tooltip
the way the paperclip does on a text-only model.

Discovered during brief 07 (2026-07-29, raised by Juha).

**This is one instance of a general gap: Librarian's error handling is a standing TODO**, deferred in favour of
prototyping. Beyond the LLM-failure path — which does surface properly, as a spoken and rerollable message
since 2026-07-27 — most failures are not reported to the user at all: no model loaded, an unreadable document,
the server going away mid-session. It has been survivable because the person running Librarian has so far been
the person who can read its log.

Two things change that, and both are on the design track rather than hypothetical. An **avatar-first mode**
(`briefs/design/lab-assistant-hci-sketch.md`) has no console to be sitting at and no log to fall back on, so an
unreported failure is indistinguishable from an assistant ignoring you. And anything **served to a phone**
(`briefs/design/corpus-interrogation-sketch.md`) reports to a device with no access to the log at all.

So the sweep is worth doing as its own pass rather than one dialog at a time — and worth doing before either of
those tracks, which will otherwise each build half of it differently.

## No way for the user to attach a document from a URL

*Cluster: document-ingestion · Cost: ? · Gate: after the MCP client (deferred 2026-10-09) · Filed: 2026-07-29*

The attach button takes a local file. There is no affordance for "attach *this URL* as a document to my
message", even though the storage layer was designed expecting one: `sidecarstore.base_provenance` names
`"paste_url"` as a `provenance_source`, and nothing in the tree emits it.

**Images are the same affordance and are absorbed here** (merged 2026-08-12, from "Attach an image from a
web URL (paste-URL path)"). `imagestore.store_image_as_sidecar` already accepts
`provenance_source="paste_url"`, records an `https://` provenance URL, and the inline-image "Open source"
action already opens one — but nothing in the tree *produces* such an image, so that branch is unreachable
in normal use. The fetched bytes go through the same `store_image_as_sidecar`, which downsamples and keeps
the original under the existing cap policy, so a saved chat still reloads offline and only the provenance
URL points at the web. One absent affordance; what differs between the two is only what comes back.

What exists today is not a substitute. A user who pastes a URL into the chat is relying on the *model* to
decide to call `webfetch` — which needs tools enabled, needs the model to actually make that call, fetches
again on every reroll, stores nothing locally (so the chat does not reload offline the way an attachment
does), and contributes nothing to the context-fill estimate before it happens. An attachment is a different
thing: pinned content, materialized once, owned by the message.

The work splits in two, and the halves are not the same size:

- **An article page.** Nearly free — `client.api.webfetch_fetch(url)` already returns `{"content": markdown,
  "url", "title", "spaSuspected"}` with the server doing the two-tier fetch, SSRF and scheme checks, and URL
  rewriting. Store `content` as a `.md` sidecar, `provenance_url=url`, `provenance_source="paste_url"`, and it
  arrives as a document chip like any other. Most of the cost is GUI: where the URL is entered, and what the
  chip shows while the fetch is in flight.
- **A file behind a link** — an arXiv PDF, a `.docx` on a course page. This one has no plumbing at all.
  `webfetch` is built to return *extracted text*, so there is no path that hands back raw bytes, and pointing
  it at a PDF gets a readability pass over binary rather than a stored document. Doing it properly means a new
  server endpoint that returns bytes plus content type, under the same SSRF and scheme checks, with a size cap
  (a fetch the user initiated is still a fetch of something unseen) and dispatch on the returned content type
  rather than on the URL's apparent extension. Worth noting that for an academic user this is probably the
  more valuable half — a paper is usually a PDF behind a link, not an article page.

Doing only the first half is defensible and would close most of the everyday gap, but it should be a deliberate
choice rather than an accident of which one was easier — the button says "attach from URL" either way, and a
user whose arXiv link silently produces a readability pass over PDF bytes has been misled by their own tool.

**The button has to DWIM, and that is the hard part rather than the fetching.** One URL, and the user's intent
is not recoverable from it. The canonical case is an arXiv abstract page, which is simultaneously:

- an article page whose abstract is exactly what someone might want attached, cheaply, without pulling down a
  40-page PDF;
- a page carrying a link to the full text, where what the user wanted was the *paper*, and the abstract page is
  merely how they navigated to it;
- and a page whose full text may also exist as HTML (`arxiv.org/html/...`), which `webfetch` already rewrites
  toward — so even "fetch the full text" has two answers with different fidelity.

No amount of content sniffing settles that, because the ambiguity is about intent, not about bytes. So the
design question is what the UI does with it: fetch one and say which, offer the choice when a page advertises a
full-text link, or attach the page and let the model follow the link with `webfetch`. Whatever is chosen, the
user has to be able to see which reading they got — silently picking one and being right half the time is the
outcome to avoid.

**Targeted at 0.2.10**, deliberately out of 0.2.8's scope: the second half is not small, and the DWIM question
above wants deciding rather than guessing. Until then the workaround is the obvious one and worth stating in
the docs if users ask — download the document, then attach the file.

The backend was built anticipating this, during brief 03; what is missing is the fetch machinery and the whole
UX side.

Raised during the 0.2.8 format work (2026-07-29, Juha).

## Version the chat datastore file, so migrations can be skipped once applied

*Cluster: ? · Cost: ? · Gate: 0.2.12, early; moved off 0.2.10 as a format change to the file the demo runs on (2026-10-01) · Filed: 2026-07-29 · See also: "Datastore scaling: a single `chat.json` …"*

Raised 2026-07-29 (Juha), from noticing that `appstate.backfill_sidecar_metadata` walks every revision of every
node at every load. Nothing today tells a loaded datastore apart from one that has already been through each
migration, so all of them run unconditionally and their cost is paid on every startup forever.

**The version belongs to the file, not to a node.** The first instinct is a lone root node holding it, and that
runs straight into two problems: `prune_unreachable_nodes` would collect it, and `_get_system_prompt_node_id`
takes root nodes to be system prompts, so it would be misread as one. Both are symptoms of the same thing —
metadata about the file is not data in the forest, and putting it there means every consumer of the forest has
to learn to ignore it.

So: an **envelope**. `PersistentForest._save` currently writes the bare nodes dict
(`json.dump(self.nodes, ...)`), so the change is to write `{"format_version": N, "nodes": {...}}` and have
`_load` detect which shape it is holding. Detection is unambiguous rather than heuristic: node IDs are gensym
strings (`gensym#forest-node:...`), so a top-level key named `nodes` or `format_version` cannot be one.

Preferred here over a companion `<datastore>.meta.json`, which can be separated from the data it describes — by
a partial copy, a backup that catches one file, a manual move. The envelope travels with the thing it versions.

Note this is not an argument against companion metadata files in general, and specifically not against the
per-sidecar `<filename>.meta.json` descriptions: those *want* to be separate files, because their whole point
is to be readable without the datastore, and a sidecar that loses its description degrades to a hash rather
than becoming dangerous. A format version is the opposite case — useless on its own and actively harmful when
it disagrees with the file it claims to describe.

Three migrations would be gated by it, and the version has to cover all of them: `chattree._upgrade` (forest
structure), `chatutil.upgrade_datastore` (payload schema), and `appstate.backfill_sidecar_metadata`. One
integer, each landed migration a step from N to N+1.

**Handle the too-new case from the start**, because it is the one that corrupts rather than merely wastes time.
A datastore written by a newer Raven and opened by an older one is the dangerous direction: the old build has
no way to know it is looking at a format it does not understand, and will happily write back a version of the
data with the newer fields dropped. Refusing to open — or opening read-only with a clear message — is the whole
reason to have a version number rather than just a migration marker.

## A no-avatar mode, with the chat tree in the panel the avatar vacates

*Cluster: panel occupancy · Cost: L · Gate: how the setup of Librarian as a virtual coworker in the lab proceeds — that is the actual use case (maintainer, 2026-09-30) · Filed: 2026-07-29 · See also: `briefs/done/researchers-night/done/16_chat-graph-view-brief.md`*

**Timing, stated so this is not read as near-term work** (Juha, 2026-09-04): everything here is post-
Researchers' Night, and the realistic slot is autumn 2026 or spring 2027 — an academic year has no
working season between the two. The gate names the triage rather than a release, because which release
this lands in is exactly what that pass decides, and a version number here would be a guess wearing a
label.

Raised 2026-07-29 (Juha), and the opposite end of the same axis as the avatar-first mode sketched in
`briefs/design/lab-assistant-hci-sketch.md`. On the road, on a laptop, with no power outlet in sight, the avatar is
the most expensive thing on screen — it holds VRAM that the LLM would rather have, and it renders continuously,
which is exactly what a battery objects to. So: a mode that does not load it at all.

**The natural occupant of the vacated panel is a visualization of the chat tree.** Librarian's history is a
branching forest and always has been, but the GUI only ever shows the linearized path from HEAD to root — so
the structure the datastore is built around is invisible in the app built on it. A laptop-sized window is also
exactly where knowing "where am I in this conversation" pays most.

Which suggests a framing worth adopting before building any of the three: **the right-hand panel is what the
mode actually varies.** Avatar-first fills the window with the character; the standard mode shows avatar plus
toggles; road mode shows the tree. That is one mechanism with a swappable panel, not three layouts — and
deciding it now is much cheaper than discovering it after the second one is hardcoded.

The classic mode makes that concrete rather than merely tidy: there the chat tree is **toggleable, overlaying
the avatar panel exactly** when open. So the same rect has alternative occupants at runtime, and the no-avatar
mode is the degenerate case where one of them is never constructed at all. Which also means the classic mode
gets a slice of this item's benefit for free, if the avatar is *paused* while covered rather than left
rendering frames nobody can see.

**Avatar-first is a control model, not just a layout** (Juha, 2026-09-04). It has no chat log at all, and
the system is **driven by speech alone** — which makes it the one mode with no keyboard and no pointer in
the loop, and therefore the one whose requirements do not follow from the other two:

- **Spoken triggers are needed for anything the GUI would have offered.** Starting a new chat and
  cancelling a generation are the two named so far, and there will be more — every control that matters
  needs a spoken form, or it does not exist in this mode.
- **Telling a command from content is the first question**, not the wiring. Everything said to a
  speech-driven kiosk is either an instruction to Raven or a message for the AI, and nothing in the
  current path separates them; STT hands over text either way.
  - **Two wake words answers it, and matches what the user already sees** (Juha, 2026-09-04): *"Raven,
    …"* addresses the app and the character's own name addresses the AI. The app and the character are
    separate things in the interface already, so the split needs no teaching. The AI's wake word comes
    from the card's persona, which is a line of code — and the worry that a card might name the
    character something STT mishears is not a real constraint, since nobody does (Juha). Names that are
    also ordinary words — Iris, Echo, Sage — are the mild residue, largely defused by the wake word
    sitting at the start of an utterance rather than being listened for continuously.
  - **And commands are a canned list of whole utterances, which composes with the above rather than
    replacing it** (Juha, 2026-09-04). *"Raven, …"* tries that list first and **falls through to the AI**
    when nothing matches, so "Raven, new chat" is a command while "Raven, new chat about foxes" is a
    message. Which is what lets someone begin a sentence that is genuinely *about* ravens without it
    being eaten (Juha) — the app's wake word doubles as an AI address, muddy conceptually and safe in the
    only direction that matters: an unmatched utterance reaches the AI, which can ask, rather than a
    misheard one silently wiping the conversation.
    - **So the list wants natural synonyms**, since whole-utterance matching means "Raven, start a new
      chat" misses unless it is listed too. Cheap for a small set, and the alternative — matching a
      prefix — is exactly what brings the corvid problem back.
    - **And it is user-facing vocabulary**, which at an event makes it *signage* rather than a help card.
      Nobody at a kiosk presses F1 to find out what they may say.
- **The genuinely hard part is barge-in on cancel, and it is a requirement rather than a preference.**
  Cancel has to work *while the AI is talking*, so the microphone is live with the AI's own voice coming
  through the venue's speakers — and "say it again, louder" cannot be the answer, because the thing being
  cancelled is what is drowning the speaker out.
  - **A physical fallback is not available here** (Juha, 2026-09-04), which is what makes this load-
    bearing. Cancel has to be invokable from across the room, precisely when the AI has visibly wedged;
    an answer that requires standing up and walking to the console defeats the mode that this item is
    about. So the speech path has to work, and cannot be routed around.
  - **Acoustic echo cancellation** is the principled answer, and the reference signal it needs is *the
    AI's own speech* — what the speakers are emitting — which Raven synthesised and therefore holds
    exactly, before it is played. The user's voice is what is being recovered, not the reference. Worth
    stating that way round: the compressed version of this sentence reads as though the *user* were
    synthesised, which is a misreading it invites.
    - **Cheapest route first, and it may be configuration rather than code**: PipeWire ships a WebRTC
      canceller and `libpipewire-module-echo-cancel.so` is installed on the development machine (PipeWire
      1.0.5, module not loaded). If loading it and taking the microphone from the cancelled source is
      enough, Raven needs no DSP at all. Unverified — installed is not the same as adequate, and the
      alignment between playback and capture is where these usually disappoint.
    - **A neural canceller is the fallback and has a real argument** (Juha): classical AEC assumes a
      roughly linear echo path, and a cheap speaker at event volume clips and distorts, which is exactly
      the case the learned models handle better.
  - **Listening in the gaps** is the cheap structural alternative: the controller already splits speech
    into sentences and plays them as separate segments, so silences exist by construction, at a cost of
    at most one sentence of latency.
  - **Text-level echo rejection** — discarding transcriptions that match what was just spoken — is
    cheapest and solves only half the problem. It stops the AI triggering itself and does nothing to help
    the microphone hear a human over it.
- **The chat log must stay toggleable**, so whoever is at the console can bring the ordinary GUI up
  mid-event without restarting into another mode.
- **With no chat log, the AI needs to show what it is doing** (Juha, 2026-09-04) — and this is not
  decoration, it is what makes the spoken cancel usable at all. *Is it working or has it wedged* is the
  judgement the cancel rests on, and in this mode there is no streaming text to read it from.
  - **Mostly the indicators that already exist**, and there are two channels, which divide by what the
    character can express. The "data eyes" effect marks LLM tool access *on the character*. The floating
    INDEXING / DOCS / READING / SYSTEM / WEB stack carries everything the character cannot readily show
    (Juha) — and it needs no moving, since it is already anchored inside the avatar panel at (16, 16).
  - **But in this mode the indicators have an audience, not an operator**, and that changes what they
    should be. "READING" is developer vocabulary: legible to whoever built the app, opaque to a passer-by
    at a science event, and nobody is going to explain it to them. Juha's suggestion is the shape of the
    fix — READING as a floating book, or a sheet of paper carrying the document's filename. What
    generalizes is the test: an indicator here has to be readable by someone who has never seen the app
    and will not be told anything about it.
    - **Floating rather than held, because the character has no hands to pose** (Juha). THA3's entire
      pose space is eyebrows, eyes, iris morph and rotation, mouth, head rotation, two body-rotation
      axes and breathing — `vendor/tha3/poser/modes/pose_parameters.py` is the list. No arms, no hands,
      no shoulders: "now the body too" is the headline over THA1 and THA2 and it amounts to a couple of
      morphs. The arms are whatever the source image was drawn with, carried along by a slight torso
      rotation, so there is nothing to put an object *into*.
      - Compositing one on anyway would fail for a second reason, which is not the reason: cels blend in
        *frame* space while THA3 moves the character within that frame, so a "held" book drifts off the
        arm as she moves. Worth knowing only because it closes the obvious workaround.
      - **And a newer engine does not help**, which is already written up in `raven/avatar/README.md` —
        THA4's full model is not realtime, and its distiller wants dozens of hours of GPU time *per
        character*. Not restated here; the point is that "use a better model" has been asked and
        answered.
    - Worth noting the three arguments agree, which is unusual enough to say: it is immediately legible
      to a stranger, it is what the compositor can actually do, and a holographic document beside the
      character is squarely the aesthetic the project is already in. No trade to negotiate here.
  - **The signals are already there too**, so this is a rendering question rather than a plumbing one:
    `scaffold` emits `on_docs_start`/`done`, `on_prompt_ready`, `on_llm_start`/`progress`/`done` and
    `on_tools_start`/`done`, which is most of what a viewer would want to see.
  - **What is genuinely new is the two that only speech needs**: *I am listening* and *I heard you*. A
    GUI never needed either, because typed text appears as you type it — with speech there is no echo, so
    "not heard" and "heard and ignored" look identical from across the room, and the second is the one
    that makes a person repeat themselves into a system that is already working.
- **Which means this mode varies the *left* panel as well**, and the framing above does not yet cover
  that: "one mechanism with a swappable panel" is about the right-hand rect. The chat log's presence is a
  second axis, and avatar-first is the mode that moves both at once.

**The view itself is not tracked here** — it is `TODO.md`'s "Multiversal chat view / chat graph editor",
which shipped in 2026-09 and now carries only what is left of it (finding things: jump-to-node, search).
This item is only about the *mode*, and about the observation that the two want designing together: the view
needs a panel, and the mode is what frees one.

What the mode adds on top of that view: not loading the avatar at all. That is where the VRAM and the battery
saving come from, and it is a startup-path decision rather than a hide/show toggle — worth being explicit
about, since a mode that merely hides the avatar panel saves nothing that matters here.

## The thumbnail grid's textures are dynamic, and probably need not be

*Cluster: performance · Cost: S · Gate: 0.2.12 (re-gated 2026-10-05: rendering paths, not in the week of the demo) if it investigates as S and breaks nothing; else later · Filed: 2026-08-14*

`ThumbnailGrid.set_thumbnail` creates a **dynamic** DPG texture per thumbnail, so a Cherrypick folder of a
few hundred images registers a few hundred of them. `raven.cherrypick.preload`'s own docstring records the
reason that matters, measured when that cache was written:

> DPG has O(n) cost per registered dynamic texture, even if they're not drawn.

Which makes the whole folder's thumbnails a per-frame cost whether or not any of them is on screen.
Cherrypick measures ~25 fps with 133 images loaded (Juha, 2026-08-14, from the metrics window), and this is
a candidate for a good part of that — alongside the missing clipper, which is the other item.

**A thumbnail is written once and never changes**, which is exactly when a static texture is the right kind,
and is why `raven.common.gui.filegrid`'s cache already uses static ones. The obstacle is that `set_thumbnail`
*can* be called again for the same index, and answers that with `dpg.set_value` — which a static texture
does not support. Replacing the texture instead, as the file grid's cache does, costs one delete and one
create on a path that is rare.

**Measure before and after**, on the same folder: this is a claim about DPG's per-frame accounting, taken
from a note rather than from a profile of *this* code, and "probably" is doing real work in the title until
someone checks. The tile size matters to the answer too — the cost may scale with texture count, with total
texture memory, or with both.

## Visualizer's importer should read the document database, not just `.bib` files

*Cluster: ? · Cost: ? · Gate: brief 13 · Filed: 2026-07-29*

Visualizer ingests BibTeX databases. That is where it started — scientific abstracts, one entry per paper — and
it is now the wrong boundary. What the importer actually wants as its source is **the same document database
Librarian searches**, with scope support, so that the two apps are two views of one corpus rather than two
corpora that happen to live on the same machine.

The payoff is the plain-language version: someone drops a pile of Word documents into the documents folder and
gets a semantic map of them. No conversion step, no separate import, no BibTeX in sight. That is a different
product from "a tool for visualizing bibliographies", and a much easier one to explain.

Several things that already exist turn out to be pointing here:

- **The document database already accepts far more than abstracts** — plain text, PDF, office formats, saved
  web pages (2026-07-29). Every one of those is a document with text; nothing about mapping them semantically
  is specific to a BibTeX entry.
- **Scoping is already planned for the docs DB** (subdirectories as umbrella topics — see the Librarian
  README's note that all documents currently share one search namespace). The same scope concept is what a map
  needs: map this topic, not the entire library.
- **`raven-burstbib` exists to bridge the gap in the other direction**, splitting a `.bib` into per-entry files
  so Librarian can read them. If the importer read the docs DB directly, that tool becomes a convenience rather
  than a required step, and BibTeX becomes one input format among several rather than the privileged one.

Gated on the Nomic migration, which is where the shared embedding space comes from — today the two apps embed
separately and there is no single space to place both in. Also interacts with the image-support and
cleanup-view items above: once both apps read one corpus in one space, "show me the map", "search my documents"
and "show me what cleanup is about to delete" are the same machinery pointed at different subsets.

Substantial enough to deserve a brief rather than an incremental change — it revisits what the importer's input
*is*, and the importer is already flagged for a stage-separation refactor.

Raised during the 0.2.8 format work (2026-07-29, Juha).

### Second use: mapping the backlog itself, for convergence detection

`TODO_DEFERRED.md` items, `TODO.md` entries and the briefs together are ~160 documents of roughly abstract
length — a corpus Visualizer is sized for, and one where the answers are already known well enough to check
the map against.

**The purpose is not scheduling.** A semantic map gives proximity, and the axis that decides scheduling is
operational — which component, which session, what blocks what — which correlates with topic only loosely.
The purpose is finding items that have **converged without anyone noticing**.

That failure is well evidenced. The 2026-08-10 sweep and the triage after it found the scriptable-scaffold
design filed in two files under different names, with the poorer copy driving decisions; three Markdown
items sharing one cause that none of them named; six independent pointers at an unwritten brief; and the
ingest-crash and mid-run-recovery items arriving separately at the same missing primitive. Every one was
found by a human noticing, several after two days of reading.

**Two prerequisites**: brief 11's double-clustering bugfix, since the 2D labels are what colour the map; and
this item, since the importer wants `.bib` and a fake bibliography is the alternative.

**One technical caveat if it is built**: a 400-line brief and a 15-line item embed very differently — the
brief's vector is a topic average that will not sit near any specific item, so cross-file convergence, the
thing most worth finding, is what gets washed out. **Embed briefs per section rather than whole.** That also
gives finer hits: "this item is about brief 16 §4" rather than "about brief 16". t-SNE (Visualizer's current
projection) suits this better than UMAP would, since local neighbourhoods are the whole question and
inter-cluster distance is not; perplexity does real work at n≈160.

**Trigger**: bump this item's priority when the backlog becomes unmanageable by reading. That is recorded in
`TODO_DEFERRED.md`'s own header rather than here, because the tool for finding things in the backlog cannot
be gated on someone remembering to look for it *in* the backlog.

### The operational map is a different route to the same goal, and it needs no GUI work

Raised 2026-08-12. Recorded so it is not re-derived; not scheduled.

A semantic map does not capture the operational axis. With the agent-scripting layer
(`raven.librarian.agent`) that axis is now **derivable**: a per-item pass could extract component,
dependency and blocking relations from the item text, and the result is a **graph** rather than a
projection. Two things that makes it, both of which the semantic map cannot be — a dependency graph, which
is what scheduling actually needs, and a use case for the per-document LLM pass on a corpus already in the
repository.

**No GUI work.** The pass emits DOT, GraphViz lays it out, `raven-xdot-viewer` opens the result. So where
the semantic map is gated on brief 11, this item and a fake bibliography, this route needs the pass and a
prompt.

**DOT is also diffable**, which the projection is not: regenerate after a triage session and the diff shows
what changed in the dependency structure. That is precisely the drift the two-file duplication kept
producing, and a t-SNE layout cannot show it — the coordinates move for reasons unrelated to content.

**The prompt is the hard part, not the plumbing.** "What does this item depend on" is a judgement across 120+
items where the answer is usually another item's *heading*, and the model has to resolve references like
"the sibling item above" or "brief 03" into actual node names. Which argues for doing it **after** a triage
pass: the metadata line then carries `Cluster:` and `See also:`, both of which are edges a human has already
drawn, giving the pass a scaffold rather than a blank page.

## Let the AI drive the constellation's own views (tools, and then voice)

*Cluster: ? · Cost: ? · Gate: after brief 13's unified DB · Filed: 2026-07-29*

Falls out of the item above, and is easy to miss because it looks like prose: *"show me the map"*, *"search my
documents"*, *"show me what cleanup is about to delete"* are not descriptions of features, they are things a
person would **say**. Once the apps share one corpus in one embedding space, each is a plausible tool call.

What makes this cheap rather than speculative is that the hard parts already exist and are load-bearing
elsewhere. Librarian has tool-calling with validation and dispatch (`websearch`, `webfetch` are the working
examples). It has Whisper STT on the mic button, and an avatar the user is already addressing. What is missing
is not the interface — it is that there is currently nothing for such a tool to *point at*, because the map and
the chat do not share a corpus. That is exactly what the importer item above changes.

The shape, roughly: a small family of view-control tools the model can call — open a map of a named scope,
show the retrieval hits for a query as a map rather than a list, show the cleanup preview. Each is a thin call
onto machinery that would already exist; the tool layer is what turns it from a button someone has to find into
something they can ask for.

Worth noting *why* this is more than a gimmick, since "voice control" usually is one. The scope names are the
user's own folder names, the queries are their own words, and the objects are their own documents — so the
utterance is short, unambiguous, and about material the model already has in context from the conversation that
prompted it. That is the narrow case where speech beats a mouse, rather than the broad case where it loses.

Sequenced after the importer/corpus work, not before: without the shared corpus there is nothing to point at,
and a tool that opens an empty map is worse than no tool.

Raised during the 0.2.8 format work (2026-07-29, Juha's observation, from noticing that the phrases were
commands).

## Semantic grouping in the sidecar cleanup preview (once Nomic lands)

*Cluster: ? · Cost: ? · Gate: — (gated on Nomic) · Filed: 2026-07-29*

The "Clean up & save" preview lists the orphaned sidecars it is about to delete. There is no grouping, because
today there is nothing to group *by*: sidecars are content-addressed, so the set is globally unordered, the
filenames are hashes, and the only other handle is a per-file provenance URL that may be absent. The preview
therefore shows an arbitrary wall of tiles, and the recovery decision is per-file.

The Nomic embedder (text and vision in one aligned space — see the format-symmetry item) changes what is
possible here, because it gives *every* orphan a vector regardless of kind. An image and a PDF land in the same
space, so the orphan set becomes clusterable as one collection rather than two.

The payoff is not prettier tiles, it is a better decision. Laid out by cluster with a label per group, the view
says "these nine are the plot figures from the thesis discussion, these three are the conference slides"
instead of showing twelve unlabelled squares — and recovery moves to *per cluster*, which is the granularity a
person actually thinks at when deciding what to keep.

**But this belongs in Visualizer, not in a Librarian dialog** (decided 2026-07-29). Visualizer already *is* a
semantic map: clustering, cluster labelling by keyword extraction, selection, tooltips, an info panel. A
cluster view built into Librarian's cleanup dialog would be a second, worse copy of an app we already ship,
maintained separately and diverging. The right shape is for the orphan set to become something Visualizer can
open — the cleanup dialog stays a plain list for the everyday "delete 40 MB of nothing" case, and the "I need
to actually look at these" case hands off to the tool built for looking.

That makes this dependent on Librarian↔Visualizer integration as well as on Nomic, and worth *not* starting
until both are in place. Note the overlap with the Visualizer image-support item above: showing an orphaned
attachment on the map needs the same tooltip and info-panel work, so the two land together or not at all.

One consequence to plan for rather than discover: a GC view is not a *reading* view, it is a *choosing* view —
the user has to mark items for deletion or rescue. Visualizer's selection model was built for inspecting a map,
not for accumulating a working set across clusters and acting on it. Expect the selection UX to want a revisit
at that point, and treat that as part of the cost of this item rather than as a surprise inside it.

Raised while implementing brief 03 D (2026-07-29, Juha's idea, and Juha's placement call).

## HTML pages whose content is produced by running them

*Cluster: document-ingestion · Cost: ? · Gate: `briefs/design/document-ingestion-sketch.md`, brief 3 · Filed: 2026-07-29*

`raven.common.docextract` reads HTML through `trafilatura`'s readability extraction, which looks at markup. A
page that has no text in its markup — because a script writes it at load — therefore extracts as empty, and the
attachment path folds in `[no extractable text]` while the docs DB skips the file.

Two rather different situations share that symptom, and only the second is worth solving:

- **The bare shell of a JS-rendered site.** The content is genuinely absent from the file; it lives on a server
  the page would have fetched. Nothing local can recover it, and the honest recourse is to fetch the URL with
  the `webfetch` tool instead of attaching the saved file. Not a gap — a correct refusal.
- **A self-contained single-file app.** The data *is* in the file, as a literal inside a `<script>` element,
  and the DOM is built from it at load. Here the extractor is leaving real, present content on the floor. The
  motivating example is a mod-listing table built with claude.ai (`diva_modules.html`), which renders exactly
  the sort of table a reader would want indexed.

  **Expect this to stop being a corner case.** Chat assistants now emit self-contained HTML artifacts as a
  routine output format, so a growing share of the documents a user has worth keeping will arrive in precisely
  this shape — and unlike a scanned PDF, there is no lossy origin to blame, the content is right there. That
  makes this the highest-value of the reading gaps on this list, and a fair candidate for its own brief rather
  than an incremental fix.

  Partly mitigated today: the `<title>` is recovered separately from the body, so such a file indexes under its
  own name instead of vanishing. That is enough to find the document, and not nearly enough to search it.

The hard part of the second case is telling inline *data* from inline *code*. Dumping every `<script>` body into
the index would work beautifully for a hand-built page carrying a JSON array, and catastrophically for a page
carrying a minified React bundle — hundreds of kilobytes of unreadable tokens poisoning retrieval for everything
else in the database. Some possible shapes, none yet chosen:

- Read only *declared* data: `<script type="application/json">` and `application/ld+json`. Unambiguous and
  cheap, but does not catch the motivating case, which uses a plain `<script>` with a JS array.
- Fall back to script text only when readability found nothing *and* the inline script volume is under some
  budget. Heuristic, but degrades in the right direction: it fires exactly when there is nothing to lose.
- Render the page in a headless browser and read the resulting DOM. Solves it completely, and is the one option
  that also handles a shell page with a reachable server. **Ruled out for the automatic paths**, and this is a
  settled decision rather than an open trade-off: dropping a file into a watched folder must never be enough to
  start executing that file's scripts. Webfetch's Tier 2 is a different posture — a URL someone explicitly
  asked to fetch — and the SSRF and sandboxing care taken there is the measure of what automatic rendering
  would have to earn. If it is ever built, it belongs behind a per-file action the user takes deliberately,
  never behind the ingester or the attach dialog.

**A licensing constraint to carry into the cluster brief**, since it decides *where* the feature can live
rather than being a detail: the only browser driver in the tree is `websearch`'s Selenium driver, which is
AGPL. So a rendering route has to be server-side — exactly what the *webfetch local mode* item records for
`_fetch_tier2`.

Raised while adding HTML support (2026-07-29, Juha's example).

## Rendering LaTeX equations in the chat log

*Cluster: markdown-renderer · Cost: ? · Gate: the Markdown renderer overhaul, after the MCP client (2026-10-09) · Filed: 2026-07-29 · See also: `briefs/markdown-block-rendering-brief.md`*

**Important for discussing scientific topics** (maintainer, 2026-10-01): Qwen often writes numbers in scientific
notation as inline dollar-sign LaTeX, so this is not only about equations. **Single-dollar inline math is
therefore a requirement**, not an option to weigh against `\(...\)`.

The delimiter rule to use is Pandoc's `tex_math_dollars`, verified in its manual: the opening `$` has a
non-space character immediately to its right, the closing `$` has one immediately to its left and is not
followed by a digit — which is what keeps `$20,000 and $30,000` from parsing as math. A backslash-escaped `$`
is literal. As a regex, checked against those cases plus `$a$ and $b$`, `$ a + b $` and `$$...$$` (a greedy
middle swallows `a$ and $b`, so the `+?` is load-bearing):

```python
INLINE_MATH = re.compile(r"(?<![\\$])\$(?=[^\s$])(.+?)(?<=[^\s\\])\$(?![\d$])")
```

It knows nothing about code spans, so it has to run where the parser has already set those aside.

Models emit LaTeX — `$...$`, `$$...$$`, `\begin{equation}` — whenever the subject is mathematical, and Librarian
currently shows it as source. For a research assistant aimed at scientific work this is the wrong way round: the
notation exists because it is easier to *read* than the prose it replaces, and we are showing the half that is
harder.

This is the *output* side, and distinct from the two document-reading items it sounds like:

- Different from "Read documents as page images": that is about getting math *in* from a source whose equations
  are pictures. This is about getting math *out* to the screen, from source we already have in the best possible
  form.
- Different from `.tex` ingestion, which already works — the file is read as text, and the model handles it fine.

**The spoken half rides along and is not a separate item** (Juha, 2026-08-27). The avatar currently reads
`$$2 \frac{p}{2q^2}$$` aloud as "two frac p two q squared", the speakable-text path having stripped the
backslashes and braces from notation it does not recognize — so the same source is wrong on the screen and
in the ear. Whatever teaches the renderer what an equation *is* gives the speakable path the same handle,
which is why this is filed here rather than beside it: fixing the two separately would mean writing the
parser twice.

The work is in the renderer. `DearPyGui_Markdown` (vendored, and already substantially ours) knows nothing about
math, so something has to turn a LaTeX fragment into pixels and splice it into the flow of a message: a
typesetting pass producing a texture per equation, at the right baseline and the right size for the surrounding
font. Streaming makes it sharper — an equation is only renderable once its closing delimiter has arrived, so the
renderer needs to hold an incomplete fragment as source and swap in the rendered form when it completes, without
reflowing everything above it.

Not tracked before now because it was too large to take on solo; that calculus has changed.

**Upgraded from `next` on 2026-08-12**, because the renderer work it rides with turned out far smaller than
assumed — tables are close to the only genuinely missing feature, and syntax highlighting is off the
roadmap. Wanted this year; can wait until after the exhibit.

Raised during the 0.2.8 format work (2026-07-29, Juha).

## `pdm.lock` is gitignored, against the fleet policy for applications

*Cluster: dependencies · Cost: M — the lock cannot be committed as-is; what remains is choosing between lock targets, a documented re-lock step, or leaving it · Gate: next; measured 2026-09-20 and it does not resolve cleanly · Filed: 2026-08-04 · See also: "GPU-accelerated install on any OS and GPU, without editing `pyproject.toml`", "Move the torch trio to CUDA 13 (`cu130`), and with it to torch 2.14"*

**Wanted before the lab installation** (after 0.2.10, see the `cu130` item; maintainer, 2026-10-01): moving
what has been tested over to the lab beats a resolve lottery at install time, and a lock also saves the
resolve itself — about 8 minutes on Linux, longer on Windows.

Fleet policy is that libraries don't commit `pdm.lock` and applications do — a lockfile is what makes a
deployment reproducible, and Raven is an application. Raven's `.gitignore` has ignored it since early on
and nobody decided to; it is an inconsistency, not a documented exception.

**A live instance of the hazard, 2026-08-14.** Raising the `unpythonic` floor to `>=2.3.0` in
`pyproject.toml` is not enough on its own: the lock still pinned 2.2.0, so a plain `pdm install` would have
*downgraded* the package and broken the code that had just been written against the new version. The
correct move is `pdm update unpythonic`, which refreshes the lock entry. This is not an argument for
committing the lockfile — it would bite the same way if committed — but it is the concrete shape of "the
lock is a second source of truth that nobody looks at", and worth having in hand when the question is
settled. The invisibility is the part that bites: an ignored file is not in `git status`, so nothing
prompts anyone to notice it disagreeing with `pyproject.toml`.

**What blocks simply committing it: the CUDA wheels.** Raven resolves `torch`/`torchvision`/`torchaudio`
from a dedicated `pytorch-gpu` index as a matched `+cu128` set, and it is not established what a lock
generated on a CUDA machine does to an installer who is on macOS or CPU-only. The possibilities differ
enough to matter — a cross-platform lock that resolves per-marker and is simply fine, versus one that
pins a CUDA-only set nobody else can install, versus needing separate lock targets — and picking wrong
turns "reproducible install" into "install is now broken for everyone unlike me".

Juha (2026-08-04): recent trouble with some ML libraries on macOS makes the middle possibility the one to
check first.

**Measured 2026-09-20, and it is the middle one.** Read straight out of a freshly generated lock: the file
carries one target, `requires_python = ">=3.11,<3.13"`, and 418 `macosx`/`win_amd64` wheel entries, so it
*is* cross-platform in general. `torch` is the exception and the only one that matters — the recorded
wheels are `manylinux_2_28_{x86_64,aarch64}` and `win_amd64`, all `+cu128`, with no macOS build at all,
because the `cu128` index publishes none.

**But that restriction is inherited, not introduced, which is the part that decides the item.** macOS has
had no CUDA since 2018 and Apple Silicon never did — the M series runs torch on MPS over unified memory —
so the index carrying no macOS wheels is what it should carry, rather than a finding. Removing the source
is not a downgrade for those users either: it resolves torch from PyPI, whose wheels are the ones with MPS
in them, and Raven speaks MPS (`common.deviceinfo`, the `"mps"` device string in `server.config`, and the
float64 avoidance in `common.image.utils` that exists because MPS has no float64). `include_packages`
already makes that index *exclusive* for the torch trio, so a macOS `pdm install` fails today against
`pyproject.toml` alone, with no lock in sight — and the README says so in bold, instructing macOS users to
delete the `[[tool.pdm.source]]` block before installing. Anyone off CUDA 12.8 is in the same position, by
the same paragraph.

So a committed lock takes nothing away from them. It mirrors a configuration that is already CUDA-12.8-only
by design and carries a documented escape hatch; it does not narrow what anyone can install. The one real
increment is that editing `pyproject.toml` changes the content hash, so those users run `pdm lock`
explicitly where today the resolution simply happens — one command, already implied by the instruction to
edit the file.

**Which leaves the fleet-policy argument standing rather than blocked.** The August framing assumed the
CUDA set might make the lock unshippable; measured, it does not. So the choice is the ordinary one — commit
it and get reproducible installs for the default audience, or keep it ignored and keep
`scripts/check_dependency_versions.py` as the thing that catches the drift — with no platform veto either
way.

Raised again by Juha on 2026-09-20, asking whether the 0.2.9 release was the moment. The measurement clears
the blocker rather than confirming it, so the timing question is a real one again and not foreclosed.

**A caution for whoever picks this up**, since it was nearly written into this file as a conclusion: "the
lock has no macOS torch wheels" is true and proves nothing on its own. The comparison that matters is
against what a macOS install requires *without* a lock, which is the same source edit either way.

So this is a **measurement**, not a judgement call: generate the lock here, then try `pdm install` against
it on a non-CUDA target. **CI is the only such target available** (Juha, 2026-08-04 — no non-CUDA machine
on hand; a coworker's Mac is possible but not soon). The matrix already runs `macos-latest` and
`windows-latest`, so the runners exist — but they install a hand-picked subset with `--no-deps` precisely
to avoid resolving the full tree, so **they do not exercise the lock at all** and none of them would go
red today no matter what the lock said.

Checking it therefore means a separate job that really does `pdm install` on macOS, whose whole point is
to be slow — and that cost is part of what is being deferred, not a detail of carrying it out. Cheapest
honest version: run it once by hand via `workflow_dispatch` and read the result. There is no need for a
standing check; the question is asked once and answered once.

**Keep the job rather than deleting it** (Juha, 2026-08-04): retire it from `.github/workflows/` once it
has answered, but save the workflow file into an `investigations/` bundle with what it measured. The
question recurs on its own schedule — every time the torch pin moves, or a dependency changes its
platform markers — and a `workflow_dispatch`-only job that already works is most of the cost of asking
again. This is the same reason the probes live there: the apparatus is the reproducible part.

Commit the lock if it resolves; if it doesn't, the outcome is a decided-and-written-down exception in the
`.gitignore` and in `project-setup`'s fleet classification, which is worth as much as the lock would have
been.

**Re-lock cadence, decided 2026-10-26 and unchanged by committing the lock:** every pass of the
upgrade loop in `CLAUDE.md` ("Dependency versions: CI moves first…") does a full `pdm lock`, not a
targeted `pdm update` of whatever Dependabot moved — small and frequent, so a break arrives in a batch of
about a week of upstream releases rather than months of them. The local run that step needs is paid on
every Dependabot batch anyway, so moving the whole tree there costs no extra rounds. A committed lock
improves it: the lock's diff becomes both the review and the bisection list. While the lock stays
ignored, the full re-lock is also what keeps the local run testing the tree a fresh clone resolves.

**Do it in one session with "GPU-accelerated install on any OS and GPU, without editing `pyproject.toml`"** — same blocker, the lock/index
interaction, asked from two directions. Dropping torchaudio simplifies both. **And do not let it become a
large must-resolve item inside 0.2.10**: if the interaction turns out thorny, move it to `next` rather than
expanding the cycle around it.

Do it for 0.2.8 if the check is quick, otherwise 0.2.10 — it is a packaging defect with no user-visible
symptom today, so it does not gate a release.

Noticed 2026-08-04 while bumping the `dearpygui` floor and finding `pdm lock` produced no diff to review.

## The docs DB stores each document's full text *and* its chunks, both in the JSON

*Cluster: ? · Cost: ? · Gate: brief 12 and the DB work · Filed: 2026-08-04 · See also: "Version the chat datastore file …", "Datastore scaling …"*

`HybridIR`'s `fulldocs/data.json` holds, per document, a `"text"` field (`# copy of original text as-is`,
`hybridir.py`) and a `"chunks"` list whose entries each carry their own `"text"`. The chunks are slices of the
full text with overlap, so they alone come to more than 100% of it, and the full copy is stored beside them.
Measured on this machine: **48 MB of source documents produce a 124 MB `fulldocs/data.json`**, about 2.6×. Load and save
both pay for all of it, and the file is rewritten whole.

Two separable reductions, and they are not equally safe:

- **The chunk texts are derivable** from the full text plus each chunk's `offset` and length, which are already
  stored. Dropping them is arithmetic, not a policy decision. (There is already a `# TODO` in `_commit` saying
  the *vector* store does not need its copy either, for the same reason.)
- **The full text is a cache of the original file**, and dropping *it* is the one that needs thought rather
  than just work. Re-reading on demand means re-running extraction — cheap for `.txt`, not for a large PDF —
  and it means a document whose source file has since been deleted or moved stops being readable at all,
  where today the index still has it. Whether that is a loss or a correct behaviour is the actual question;
  `document_text` (used by `fetch_document`) and result reconstruction are the readers to check.

**Measured again at the size that matters (2026-08-06), and the ratio holds while the absolute number stops
being ignorable.** The arXiv fulltext corpus — 1268 papers, built for `investigations/retrieval/` — produces
a **587 MB `fulldocs/data.json`**, inside a 2.6 GB index (`chromadb` 1.5 GB, `bm25s` 257 MB). Against the
same 1268 documents indexed as *abstracts*, every component is 53–62× larger, so nothing is behaving
unexpectedly; what changed is that a whole-file JSON rewrite per commit now moves half a gigabyte, and a
load parses it.

The reason this is worth acting on rather than noting: **1268 papers is a small collection for the use case
Librarian is pitched at** — a researcher dropping their PDF folder in. The abstract corpora that every
earlier measurement used are the unrepresentative case, not this one.

### Where the bytes actually are, and why that dissolves the item

Measured over 200 documents of that corpus, as a share of serialized JSON:

| field | share |
|---|---|
| `chunks` | 40.2% |
| `tokens` | 30.8% |
| `text` | 29.0% |
| `path`, `document_id`, `mtime`, `filesize` | 0.0% (four scalars per document) |

Three fields are **100.0%** of the file, and they do not want the same fix — each belongs somewhere that is
already its own item. So this is not a project; it is the consequence of three others landing:

- **`text` → the content-addressed extraction store** described under *"A crash during ingest loses the
  whole run, however long it was"*. That item motivates the store from crash-safety and from
  `fetch_document` re-parsing every PDF per process; storing it there *also* removes 29% of this file, and
  removes the objection raised above ("a document whose source file has moved stops being readable"), since
  the store keeps the text keyed by content hash rather than by the file still being where it was. **This
  is the one to build first** — it is the only one of the three with three independent payoffs.
- **`chunks` → derivable, or one sidecar per document.** Already established above: slices of the text at
  known offsets. Once `text` lives in the extraction store, recomputing them is a slice, not a parse.
- **`tokens` → belongs with the BM25 backend**, not here. This is the lemmatized token list the keyword arm
  searches, and it is the one field that is *expensive* to recompute (the spaCy pipeline — the step whose
  per-call overhead is its own item). It should move with the backend migration rather than be dropped;
  keeping a search backend's working data in the document store is what makes both of them awkward.

**What is left afterwards is ~190 KB for 1268 documents** — four scalars each. Which answers the question
this raises ("is anything actually left in there?") and settles the follow-on one: a monolithic JSON is a
perfectly reasonable home for a per-document metadata table of that size, and stops being the thing that
makes the store unsuitable for large corpora. The monolith is not the problem; what was put in it is.

Related and to be sequenced together: the BM25 backend migration item above (`bm25s` is rebuilt whole at the
end of every commit — the same shape of cost, and where `tokens` should go), and the autosave/durability
item, which named this coupling first. Second measurement and the field breakdown taken from
`investigations/retrieval/README.md`, under the arXiv fulltext corpus state.

**Check what actually consumes `"text"` before removing it.** The fix looks like one field, which is exactly
when it is not — and the corpora are no longer hypothetical: ~12k hydrogen abstracts, ~2500 one-page ECCOMAS
2024 abstracts, and the 1268-paper arXiv fulltext set are all ingested today.

Raised by Juha (2026-08-04); the measurement was taken while filing it. Cross-referenced from
`investigations/retrieval/README.md`, under the arXiv fulltext corpus state, which is where the second
measurement was taken.

## Let the model read part of an attachment, and search a chat's attachments

*Cluster: ? · Cost: ? · Gate: brief 13, with the addressing scheme for attachments and DB items · Filed: 2026-08-04*

What is left of *"A fetched web page is budgeted as a user attachment"*, whose v1 shipped in 0.2.8 (verified
2026-10-01): every `text_file` part carries a `source`, the datastore upgrade fills it in from the sidecar
metadata, `llmclient.attachment_budget_kind` is the one classifier, and `fit_attachments_to_context` applies
the per-fetch ceiling to a fetched page. This was its deferred v2. **Gated on brief 13** (maintainer,
2026-10-01): once the unified DB exists, an attachment and a document in the DB are read the same way.

**Let the model read *part* of an attachment**, so truncation stops
being the mechanism. `fetch_document` takes `offset`/`length` for a docs-DB document; there is no equivalent
for an attachment, which is a hole for user-attached documents as much as for fetched pages. Notes toward it:

- One tool, not two. A `read_document` that accepts either handle beats a second tool the model has to
  choose between; the sidecar (`sidecar:<hash>.<ext>`) and docs-DB namespaces are distinguishable by prefix.
  Whether it also wants a `scope` parameter is open.
- Truncation-with-a-marker stays underneath it regardless. It is the floor that needs no model cooperation,
  and `truncate_middle` already writes the `[... N characters omitted ...]` marker that *is* the affordance
  a read-more tool pattern-matches onto.
- **What to measure first**, in the shape of `investigations/tool_refusal/`: does the model read-more
  reflexively-always, or only when what it needs is missing? Two documents — answer in the head, answer in
  the omitted middle — and compare the read counts. Equal counts mean reflexive.
- **Its other half is making a chat's attachments searchable**, and the two are a pair rather than competing
  designs: search locates a match and says where it sits, the reader fetches the span around it — which is
  exactly the contract `search_documents` and `fetch_document` already have. Humans Ctrl+F, then read around
  the hit. Design sketch in `briefs/13_corpus-scopes-and-unified-db-brief.md`,
  which also notes the consequence for the tool surface: once attachments are searchable, an attachment and a
  knowledge-base document are the same kind of thing at query time, so one `read_document` covers both.

**This interacts with extraction quality, and the interaction runs the wrong way.** `truncate_middle` keeps
the head and the tail. When the head is a navigation infobox — the Wikipedia case already recorded under
[Markdown tables don't render in the chat view] — truncation *preserves* the least useful part of the
document and spends the omission on the prose. So better extraction improves the truncated case more than it
improves the untruncated one, which is an argument for doing extraction work before leaning harder on
truncation.

Raised by Juha (2026-08-04), reviewing the webfetch attachment work.

## A crash during ingest loses the whole run, however long it was

*Cluster: ? · Cost: ? · Gate: brief 12, whose derived-text sidecar is this cache · Filed: 2026-08-06 · See also: `briefs/12_derived-artifact-store-brief.md`*

The delayed-commit coalescer defers a commit for one second after each finished document read, so on a
large corpus it never fires until the reads stop arriving. Measured on the 1268-PDF fulltext corpus
(2026-08-06): **~40 minutes** in which every extracted document sat in memory as a pending edit with
nothing written to disk. A crash, a kill, or a power loss anywhere in that window discards all of it and
the next run starts from zero.

The design is right for the case it was written for — an interactive session where documents arrive one
at a time and committing per document would rebuild the index constantly. It has no bound on the other
end.

**Agreed fix (Juha, 2026-08-06): cache the extracted text, do not commit more often.** Committing more
often is the obvious move and the wrong one, because `commit` ends in
`_rebuild_keyword_search_index()`, which rebuilds from the whole of `self.documents` — bm25s cannot add
documents incrementally, which is already why there is a separate TODO to replace that backend. So
committing every N documents makes the rebuild cost roughly quadratic in corpus size, and can easily
cost more than the crash it protects against.

What a crash actually destroys is the **extraction**: ~40 minutes of pure-Python pypdf parsing, against
indexing work that is cheaper and already lands in ChromaDB per document. So persist the extracted text
as each document is read, and let a restart re-read text instead of re-parsing PDFs. This touches
neither the coalescer, nor commit frequency, nor the rebuild cost.

**There are two extraction paths, and neither persists. They want one store** (Juha, 2026-08-06):

- **RAG ingest** — `HybridIRFileSystemEventHandler._read` → `docextract`. No caching at all; every
  re-index re-parses every PDF.
- **Chat attachments** — `textfilestore.sidecar_to_text` → `docextract`, memoized in
  `_extracted_text_cache`, an in-memory dict keyed by sidecar filename. So an attachment is parsed once
  per *process*: every app restart re-extracts every document the conversation touches.

`docextract` is already the single extraction backend for both (see the project CLAUDE.md), which makes
it the natural home — a content-addressed on-disk memo there serves both callers without either knowing,
and without a third store to keep in sync.

Sketch, revised:

- **Key on the content hash, not size+mtime.** The first version of this note dismissed hashing as
  "a full read of 6 GB, which is what this is trying to avoid" — wrong, and worth correcting: what is
  being avoided is ~40 minutes of pypdf *parsing*, against ~30 s to read 6 GB from NVMe. Hashing is
  affordable at that ratio, invalidates exactly when the content changes with no mtime heuristics, and
  matches how sidecars are already keyed. It also means a PDF that is both attached to a chat and
  present in the documents directory is extracted once and shared.
- Atomic writes (temp + rename), so a crash mid-write cannot leave a half-file that reads as valid.
- Eviction: the same problem the sidecar store already solved with mark-and-sweep. A content-addressed
  cache has no natural owner, so it needs either a size cap with LRU, or a sweep against the union of
  live documents and live sidecars.

Second payoff, and it may matter more than the crash safety: **re-indexing the same corpus under
different chunk settings becomes cheap**, because extraction is the part that is not repeated. That is
exactly what the "chunk vs merged span" experiment in `investigations/retrieval/` needs, and it is
currently a ~70-minute round trip per configuration.

The same missing bound is what makes the progress display read as a hang (see the entry below): the
visible counter is the last *commit*, so it sits at whatever the first accidental commit indexed until
the entire ingest phase drains.

Note the exposure is specific to ingest. Once committing starts, chunks land in ChromaDB per document,
so a crash there costs one document rather than a thousand.

Discovered while indexing the arXiv AI fulltext corpus. Raised by Juha (2026-08-06), on realizing what
"the count will jump from 42 to the full corpus in one step" implies for durability.

## Ligature mojibake in PDF-extracted text, and why `normalize` must not be wired into `docextract`

*Cluster: ? · Cost: ? · Gate: ? · Filed: 2026-08-07 · See also: `briefs/ligature-repair-brief.md`*

A PDF extractor can emit a font's ligature glyphs as raw control codes, so `finite` arrives as ␜`nite`.
Repair is designed and scheduled in `briefs/ligature-repair-brief.md`, which carries the defect, the
measurements, and the reason `normalize` must not be wired into `docextract` — stripping the codes looks
like hygiene and silently deletes a letter from every affected word.

Recorded here only so the defect has an entry outside the brief. **The brief is the live tracker**; close
this item when the `raven-fixbib` half lands.

## Source code in the document database wants its own tokenizer, not just a new file extension

*Cluster: ? · Cost: ? · Gate: — · Filed: 2026-08-07*

`.py` is plain text, LLMs read code well, and writing code is part of doing numerical science — so adding
it to `llm_docs_exts` looks like a one-line change. It is not, and the reason is worth having measured
rather than argued, because the failure it would ship is the quiet kind.

**What the keyword index would actually hold.** `HybridIR._tokenize` lowercases, lemmatizes and drops
English stopwords, keeping only tokens where `token.is_alpha`. Run over a function:

```python
def compute_flux_residual(self, mesh_nodes, dt=0.01):
    """Compute the residual of the flux term."""
    for i in range(len(mesh_nodes)):
        if not self._converged:
            residual += np.float32(dt) * self.jacobian_matrix[i]
    return residual
```

it indexes exactly this:

```
['def', 'compute', 'residual', 'flux', 'term', 'residual', 'return', 'residual']
```

**Every content token in that list came from the docstring.** Not one identifier survives: `is_alpha`
rejects any token carrying an underscore or a digit, so `compute_flux_residual`, `mesh_nodes`,
`jacobian_matrix`, `_converged` and `np.float32` are all absent. Checked in isolation, in case the
signature contributed anything at all:

```
def compute_flux_residual(self, mesh_nodes):    ->  ['def']
compute_flux_residual                           ->  []
mesh_nodes jacobian_matrix                      ->  []
Compute the residual of the flux term.          ->  ['compute', 'residual', 'flux', 'term']
```

So the whole signature reduces to the keyword `def`, and `compute`/`residual`/`flux`/`term` are the
docstring's words rather than the function's name. The control flow goes the same way — `if`, `for`, `in`,
`not`, `while`, `from`, `and`, `or` are English stopwords that happen to be Python keywords.

**So the feature would be docstring search wearing code search's clothes.** Ask about "the flux residual"
and the file comes back, which reads as working. Search for a function by name and the keyword arm has
never heard of it. The vector arm does not rescue this: it is a prose embedder, so it handles the
docstrings passably and the code poorly.

**Syntax highlighting is the least of it**, which is worth stating because it is the objection that comes
to mind first. The RAG path never renders source to the user — chunks go into the model's context. The one
place code would surface is a `fetch_document` result in the chat view, and there the problem is not
missing colour but Markdown *mangling*: `**kwargs` turns bold, `_private` italic, `# comment` into a
heading. That is already true of the `.tex` and `.bib` files the database accepts today.

**What doing it properly needs**, none of which is a file-extension change: no stopword stripping and no
lemmatization for code; identifiers split on underscore and camelCase boundaries so `jacobian_matrix` is
findable as either word or as itself; chunking at definition boundaries rather than 1000-character windows,
so a chunk keeps the signature its body belongs to. That is per-format ingestion behaviour, which is what
brief 13's scopes would give a home — a corpus of code is a different *kind* of corpus, not a corpus with
different extensions.

**A footgun that arrives with the feature rather than after it:** enabling `.py` invites pointing Raven at
a repository, and there is no `.gitignore` awareness. With `llm_docs_dir_recursive` off the user gets only
top-level files and wonders why most of the project is missing; with it on they get `.venv/`.

Meanwhile a one-off already works — attach the file to a message, or rename it `.txt`. Both feed the model
the same text; only the search is affected. The README now says all this in user-facing terms, on the
grounds that an honest "code is not supported" beats a feature that half-works without saying so.

Raised by Juha (2026-08-07), reviewing the supported-format list.

## Markdown decorations stay where their text was when the layout above them moves (the hidden-page fault is fixed)

*Cluster: markdown-renderer · Cost: ? · Gate: with the Markdown renderer work · Filed: 2026-08-27 · Updated: 2026-10-05 · See also: `raven/vendor/DearPyGui_Markdown/text_attributes.py`*

**2026-10-05: a deterministic reproduction, and it is not a timing race.** Librarian, `--repl`: a reply whose
list of document IDs carries a code span per line, below a thinking trace. Opening the trace drew the reply's
grey code backgrounds over the trace text, and the reply's own IDs bare; closing the trace put them back. It
recurs every time on that message (toggled three times, Juha).

- **Every decoration was exactly 1018 px above its text**, the height of the opened trace. Recorded y 7055
  against the text's 8073, the same difference for all 23 spans; the sizes all matched. So the measurement
  was right when it was taken, and the layout moved afterwards.
- **The mechanism is the positioning.** `Code.render` creates its group at `pos=dpg.get_item_pos(text_group)`,
  an absolute position in the window, recorded once. Content inserted above the paragraph moves the text and
  not the group. Underline, strikethrough and the two block variants position themselves the same way, so
  they presumably share it; only the code spans were seen.
- **Why it is rare**: it takes decorated text below something that changes height after the text was laid
  out — opening a thinking trace is the one found, and code spans in a reply are uncommon.
- **It also fits the 2026-08-27 discriminator below**, which was read as timing: re-rendering a message
  measures again, so it puts the box right whichever the cause was. Whether that sighting was this, or a real
  race, is not known; the horizontal offset it showed would need a change of width rather than of height.
- **Apparatus**: `investigations/dpg-markdown-decorations/probe_live_offsets.py`, run in the app through its
  REPL, prints each visible decoration's recorded position and size against its text group's now.
- **What a fix has to do** is follow the text rather than measure it better: re-run the decorations when the
  layout above them changes, or the third candidate further down, a span drawn as one inline item carrying
  quad and text together so that DPG lays out both.

**Bump to 0.2.10 if it does not fall quickly** (Juha, 2026-08-27). It rides with the renderer work because
that is when this code is open anyway; it is not worth hunting a timing fault on its own account with the
exhibit close. A stray grey box is cosmetic, and visitors will not know it was not meant to be there.

Every decoration the renderer draws — underline, strikethrough, the inline-code background, and the two
block variants — is a **drawlist positioned from a measurement** of the text widget it decorates:

```python
pos = dpg.get_item_pos(dpg_text_group)
width, height = dpg.get_item_rect_size(dpg_text_group)
drawlist = ...   # placed at pos, sized to the measurement
```

Six sites do this (`text_attributes.py`, around lines 94, 116, 141, 168 and 193). None of them asks whether
the layout has settled, so all five decorations share one failure: measure before the text has been placed,
and the decoration lands somewhere the text is not.

**Observed 2026-08-27** in a chat reply, screenshot in hand: an inline-code background for `SL-CAI` drawn as
an empty grey box a couple of words to the right of the text, on the same line — while `RL-CAI` one line
below was decorated correctly. So it is intermittent rather than systematic, which is what a settling race
looks like from outside. (Or a layout change after measuring: see 2026-10-05 above.)

**The discriminator has been run, and it is a timing fault.** Re-rendering the same message put the box in
its right place (Juha, 2026-08-27), so the measurement is premature rather than aimed at the wrong widget —
which is the half of the search space that needed eliminating before any of this is worth chasing.

So the work is to make the measurement wait for a settled layout: a frame callback, or `guiutils.split_frame`
before measuring. The constraint that makes it interesting is that this code can run **on the render thread**,
where nothing can wait for a frame — so a decoration cannot simply block until the text is placed, and the
answer is more likely "draw it, then correct it on a later frame" than "measure later".

**There are two faults here, not one, and only this item's original subject is a timing race.** Measured
2026-09-14; apparatus and the full table in `investigations/dpg-markdown-decorations/`.

**The second fault is fixed (2026-09-17)**: decorations now wait while their text is hidden
(`DearPyGui_Markdown.WaitUntilShown`; measurements in `investigations/dpg-markdown-decorations/`). What follows
is kept for the first fault, which is still open and may share a remedy. When that one is fixed, this item goes.

**The second fault: a decoration on a hidden widget is built with zero area.** `Code.render` sizes its quad
from `dpg.get_item_rect_size` of the text group, a widget DPG has not laid out has no metrics, and the read
comes back `[0, 0]`. The quad is created — three items per span — and covers no pixels. Revealing the widget
afterwards does not repair it: nothing re-runs the decoration, so the frame the worker happened to wake on was
the only chance to measure.

Visibility is the *whole* of it. The probe varied nesting and visibility independently: flat and nested both
measure `[211, 26]` when shown and `[0, 0]` when hidden. So this is not `prose_columns`, not `wrap`, not
`color`, and not the `get_item_pos`-versus-`rect_min` confusion — `get_widget_pos` answers `(0, 0)` there too,
there being no position to get.

Where it shows: **a card of two or more pages builds every page and hides all but the current one**, so any
code span past page one is decorated while hidden. Raven-avatar-pose-editor's card decorated correctly while it
was a single page and stopped the day it gained a second one, which is the clean before-and-after.

Candidate fixes, none measured: don't decorate a hidden widget and arrange for something to notice when it is
shown; size from `dpg_markdown.get_text_size`, which answers from the font rather than the layout; or drop the
positioning altogether and draw the span as an inline drawlist carrying quad and text together, laid out by DPG
like any other item — the shape the URL secondary-action icon in the same file already uses.

**Do not pick one from that list without measuring and raising it**, and read
`investigations/dpg-markdown-decorations/` before starting: it says what each candidate turns on, and flags
that the third **changes behaviour** — a drawlist is atomic, so a code span drawn as one stops wrapping across
lines, which is a maintainer's call rather than an implementation detail. The write-up's preference for that
third option is explicitly a judgement from reading, with nothing tried.

**Probably not the same as the URL colour being one character off** — the note about that lived in
`CLAUDE.md` and pointed here. `Url.render` calls `dpg.configure_item(dpg_text, color=...)`: it recolours the
widget it was given and positions nothing, so a colour landing on the wrong character means the *text* was
split into the wrong widgets, which is a segmentation problem and a different fault. Worth re-checking
whether that one still reproduces at all, the colour path having been reworked since (Juha, 2026-08-27).
**A segmentation fault of exactly that shape was found and fixed on 2026-09-17**: the parser's entity offsets
counted UTF-16 code units, so every styled span — links included — sat one character to the right per emoji
before it. Juha's reading is that this was the observed case — it shows only when an emoji precedes the link,
which would look intermittent. If the URL colour is not seen off again, drop this paragraph.
The URL *underline*, on the other hand, is one of the six sites above and belongs to this item.

## Nothing remembers which sibling the reader was on

*Cluster: chat-navigation · Cost: M · Gate: after the MCP client (deferred 2026-10-09); wants a live-tested prototype · Filed: 2026-08-27*

**A design to try first, 2026-10-01** (maintainer): the chat graph already keeps a Back/Forward history of
*views* (`navhistory`, Alt+Left / Alt+Right), which deliberately never moves HEAD. Record HEAD moves in that
same stack, as entries of their own interleaved with the view moves, so there is still one pair of history
buttons — two separate undo histories felt over-engineered, while "where was I previously?" is a button the
maintainer keeps reaching for and does not have. Probably what a user wants, but it needs a live-tested
prototype to be sure.

HEAD is the whole of the app's memory of where it is in the chat tree, and it names a *node*, not a path
taken to it. So any operation that has to put the reader back somewhere can only guess, and guesses by
taking the newest child — which is right when the reader was on the newest branch and wrong otherwise.

Where it shows today: **cancelling a reroll launched from a sibling that is not the newest one.** The turn's
empty node is taken back and HEAD steps one level down from the parent, landing on the newest surviving
sibling. Reroll from 3 of 5, cancel, and the reader is left on 5 rather than back on 3 (Juha, 2026-08-27).
Nothing is lost — every sibling is still there, one flick away — and the reader has simply been moved.

This is a consequence of the near-stateless design rather than a bug in the cancel path, which is why it is
filed on its own: the same absence will surface in anything else that has to restore a position.

**The shape to build is an undo history for HEAD** (Juha, 2026-08-27), rather than the narrower "remember
the last visited child per parent". It answers every restore-a-position case at once instead of one of them,
and it is a feature in its own right — a chat tree is easy to get lost in, and *go back to where I was* is
the thing a reader actually wants.

**The design question is which navigations count as intentional**, and it is the whole difficulty. A sibling
flick and a jump to a continuation are moves the reader made and should be undoable. A HEAD move the *app*
made — a turn advancing it onto the reply it is writing, this item's cancel path putting it back — is not a
place the reader ever chose to be, and an undo stack full of those is one the reader cannot navigate.

**A live entry has to follow its own conversation** (Juha, 2026-08-27, and the subtle part). Continuing a
conversation should move that entry's HEAD *within* the stack, wherever it sits, rather than pushing a new
one — otherwise ten replies in one branch bury the alternative branch the reader wanted to get back to
under ten entries that are all the same place. Which makes an entry a *branch* being followed rather than a
position visited, and the stack a list of conversations rather than of coordinates.

Where the state lives is open too. It is view state rather than chat content, so it arguably does not belong
in the datastore — but it is also the kind of thing a reader would expect to survive a restart.

Discovered while fixing the cancelled-reroll case (2026-08-27).

## A transient postprocessor effect cannot ease in or out

*Cluster: avatar-effects · Cost: ? · Gate: a design decision about where the envelope lives · Filed: 2026-08-26*

`DPGAvatarController.mark_discontinuity` overlays a chain fragment on the avatar's postprocessor chain, waits,
and takes it off again. The parameters hold the same values throughout, so the effect appears at full strength
and vanishes at full strength. A filter can animate *itself* — `digital_glitches` does, via `hold_min`/
`hold_max` — but nothing can ramp a filter's parameters over the lifetime of the overlay, so a fade-in or
fade-out is not expressible. Noticed by Juha (2026-08-26) reading a changelog entry that offered
"a soft fade" as an alternative look, which is exactly what this cannot do.

**What makes it a design question rather than an afternoon.** The obvious implementation — tick the parameters
from the client and re-send the settings each step — is an HTTP round trip per frame for a cosmetic effect,
against a server that reloads animator settings on each one. That is the wrong place for it. The two candidates
that are not:

- **An envelope in the postprocessor engine.** The chain grows a per-entry notion of "ramp this parameter from
  A to B over N frames", alongside the `enabled` switch that landed 2026-08-26. The engine already maintains
  `frame_no` for exactly this — a float off the monotonic clock, normalized to a 25 FPS reference
  (`CALIBRATION_FPS`), so anything driven from it is framerate-independent for free and nothing has to be
  sent per frame. The cost is a real addition to the chain format, which is published and round-tripped by
  the settings editor.
- **A `strength` convention on the filters themselves.** Several already have one. A generic "scale this
  filter's effect by *s*" would let the caller ramp one number rather than the engine ramping arbitrary
  parameters — smaller, but it only works for filters where a single scalar means the right thing, and it is
  not obvious that it does for e.g. `analog_vhstracking`.

Worth settling before more effects are built on `mark_discontinuity`, since both candidates change what an
effect *is*, and the second one would want the filters audited for whether they have an honest `strength`.

## Bookmarks in the chat graph

*Cluster: chat-graph · Cost: M · Gate: none · Filed: 2026-09-04 · See also: briefs/done/researchers-night/done/16_chat-graph-view-brief.md*

Mark chat nodes worth coming back to, drawn with the pill mechanism the graph already has for pointers, in
a colour of their own. Design first — what a bookmark *is* (a per-node flag in the datastore, or view
state that dies with the session) is the part that decides everything else.

It wants answering together with **auxiliary buttons drawn near a node**, which is still open in brief 16:
both are about giving this view verbs, and the answer to "where do a node's own controls live" should not
be given twice.

Moved out of brief 16 on 2026-09-04 (Juha): nice to have in the mid-term, not needed for Researchers'
Night, and the brief should list only what the demo requires.

## `raven-xdot-viewer` has no actual-size button, where the chat graph does

*Cluster: chat-graph · Cost: S · Gate: a decision, not work · Filed: 2026-09-04*

The two show the same widget, and their toolbars were deliberately kept glyph-for-glyph identical so that a
reader who has learnt one knows the other. The chat graph then gained *Actual size (1:1)*, which the viewer
does not have — so the consistency now runs the other way, and the question is whether the viewer should
gain it or whether 1:1 is a chat-graph idea (its node font is sized for exactly that zoom, which the viewer
has no equivalent of).

Moved out of brief 16 on 2026-09-04, where it sat as an unnumbered open question. Small either way; it is
listed because deciding it is what makes the two toolbars a rule rather than a coincidence.

## Whether a short chat graph should sit at the top of the panel rather than centred

*Cluster: chat-graph · Cost: S · Gate: none · Filed: 2026-09-04*

Where the tree is shorter than the panel at 1:1, the pan clamp centres it vertically, there being nothing
to pan to. Looked at 2026-09-02 and left alone — Juha: *"I think it looks good now. Let's revisit later if
needed."* So top-alignment is **not rejected**, merely not needed yet, and this exists so that "we looked
and chose centring" is recoverable rather than being rediscovered as an oversight.

Moved out of brief 16 on 2026-09-04, where it sat as an unnumbered settled-by-looking note.

## What the app entry modules hold beyond wiring

*Cluster: app-structure · Cost: M overall; S–M per finding · Gate: after 0.2.10 · Filed: 2026-10-01 · See also: "Modules worth testing that are not app entry points"*

An `app.py` is meant to hold wiring and nothing else: command line, GUI build, callbacks, render loop. Since
2026-10-01 coverage leaves them out of the measurement on exactly that understanding, so logic left in one
is untested *and* uncounted. Audited the same day, one reader per file, source only. No file was pure wiring.
**Read each finding against the code before moving it**: some are probably there for a reason nobody has
written down (maintainer), and a reason found belongs in a comment at the code so the next audit does not
flag it again. Line ranges are from 2026-10-01.

**A category that may belong at the app level after all** (maintainer): which pane has the keyboard, Tab
cycling, and key dispatch for the main window. Each app has its own panes, so these may be legitimately
per-app; decide per case.

- **Librarian** (`raven/librarian/app.py`):
  - The attachment-staging state machine and send gate, 531–547 and 902–1210: EXTRACTING → READY/FAILED,
    and whether a send is allowed and what the refusal says. To a new `staging` module (not `composer`, which names the text field),
    widgets staying in the app. M.
  - `_request_send`, 1162–1208: drops a second send within one frame of the first finishing. Has been wrong
    once and is untested. A pure predicate beside the staging logic. S.
  - Layout arithmetic nested inside the GUI build, 1304–1358 (`_split_extra_width`, `_get_*_panel_size`), and
    the avatar sizing, 354–389. Pure maths. S–M.
  - Backend and server status, 596–874: two `_describe_*_status` functions and two edge-triggered poll
    tasks, carrying **two identical `keep_waiting` closures**, which is an asymmetry to remove in any case. M.
  - `_apply_panel_occupancy`, 3738–3812: the graph-or-avatar decision as a pure function, the DPG swap
    staying. S.
  - Smaller: attachment routing (1210–1282), `_decode_staged_thumbnail`'s scale-and-flatten (555–585),
    `switch_to_chat_node` (1816–1840, wants to be a controller method), `_load_initial_animator_settings`'s
    load-and-overlay (3659–3704), `_apply_stored_audio_capture_settings`' device fallback (467–497).
  - The keyboard-home model, 2862–3025, is the category above.
- **Visualizer** (`raven/visualizer/app.py`):
  - **The arrow-key scrolling goes** (maintainer): `hotkeys_callback` (~1383–1395) computes ±10% of the
    panel height inline, where `info_panel.page_up`/`page_down` do the same with 0.7 in `info_panel`. To
    `info_panel`, beside its siblings. S.
  - The right-click jump target in `mouse_click_callback` (~1115–1145), reaching into `annotation`'s and
    `info_panel`'s internals under two locks. M.
  - `PlotterPulsatingGlow` (405–442) and its highlight themes, to `plotter`, which already holds the tested
    `compute_highlight_alpha`. S–M.
  - `_handled_by_a_subwindow` (1220–1240), the subwindow key-dispatch order, is the category above.
- **Server** (`raven/server/app.py`):
  - The API-key file handling (1735–1747). Where it belongs is open (maintainer). Found with it: a bare
    `except Exception` that would turn a permissions error into silently overwriting the key file, and
    `server_userdata_dir` computed and never used.
  - **API keys should be per client, not per server** (maintainer, 2026-10-01): when one Raven-server
    serves several clients, an individual key can then be revoked. Mostly a localhost question, but it
    matters in a lab. Decides the shape of the module the key handling moves to.
  - Borderline: the allowed-value lists duplicated from `websearch` and `webfetch`, and the
    string-or-list validation repeated in four handlers.
- **Avatar editors** — meaningful extractable pieces (maintainer):
  - Pose editor: the emotion-template file format spread over four places (`load_json` 1003–1040,
    `save_numpy_image` 1275–1316, `save_all_emotions` 1213–1273, and the factory reset copied twice at
    1489–1513), to `raven/server/modules/avatarutil.py` beside `load_emotion_presets`. M. `_render`
    (1071–1102), the THA3 pipeline as a pure tensor function. S–M. The pose↔slider mapping and the
    active-morph rule (426–717). M.
  - Settings editor: the postprocessor-chain transforms (1056–1146), pure apart from one attribute. S–M.
    The animator-settings dict, **built by hand three times** (1283–1325, 1327–1411, 1923–1943) with no
    single definition. M. `AvatarVideoRecorder` (411–453) and the timing-report writer, DPG-free. S–M.
- **Cherrypick** — these move (maintainer): the triage command layer and its undo bookkeeping (510–651) to
  `history`/`triage` with the GUI refresh as a callback, M; `_load_current_image`'s loading policy
  (363–450) to `preload`, which already took `donate_outgoing_image` for this reason, M;
  `_approx_aspect_ratio` and `_detect_preload_budget`, pure, S; `_update_status`'s formatting, S–M.
- **XDot viewer** — these move (maintainer): `_run_graphviz` and `_load_file` (148–215) to `dot_utils`,
  raising or returning in place of `_show_error`, M; `_format_load_status` and the engine choice duplicated
  in `_apply_filter`, S.
- **Conference timer**: `_parse_duration` (83–98) and the colour-threshold rule in the render loop
  (~465–482). Splitting an app this small is more Bach than it is worth, **except that it is the minimal
  style example**, and an example has to be right (maintainer). Lean towards moving both. S.
- **Across apps, to `raven.common.gui`** (maintainer): keyboard browsing of a combo box, written three
  times — `xdot_viewer._browse_combo` (499–533), the pose editor (1390–1408), the settings editor
  (1703–1720) — and already drifting apart. S–M. Also noticed: the Librarian and Visualizer `_is_busy` idle
  predicates may want one helper.

## Declined

Items closed without doing. A reason is recorded so the decision stays made — an undocumented discard gets
re-added by the next person who has the same thought.

**This is the anti-re-litigation section, not the finished-work one.** Something that *shipped* is simply
deleted, git being the history; only something *considered and rejected* belongs here. Two entries were
filed here on 2026-08-10 under the looser reading and removed on 2026-08-12 with the rest of the finished
work.

**An entry that settles a question by *choosing* something must name where the doing was filed.** Rejecting
an idea closes it outright; choosing one closes only the argument, and leaves work behind. Everything in
this section reads as closed, so a chosen-not-rejected entry hides its own follow-through — which is exactly
what the naming entry did for two days while `pyproject.toml` kept the old distribution name. If an entry
has no live item to point at, it does not belong here yet.

- **torch.compile for the postprocessor** — measured and answered: ~6% on THA3 for 37s of compilation, and it
  hung in the server. A finding rather than a task; the write-up is
  `investigations/tha3-performance/tha3-performance-audit.md`, with `debug_torch_compile.py` beside it.
  (Declined 2026-08-10.)
- **Support Intel Macs on macOS 10.x** — the platform is dropped rather than supported; the one Mac user is
  on Apple Silicon. Its README install section, a torch 2.2 workaround, went on 2026-10-01. (Declined
  2026-08-10.)
- **RAG: rerank retrieved chunks and inject only the best few** — measured and rejected 2026-08-06, and the
  textbook case for this section: two cross-encoders, three placements, three corpora, and no configuration
  beat plain fusion. Reranking the *fused* list is the worst option on all three, which generalizes. The
  design that was worked out but never built, the caveat that the offered mechanism is post-hoc, and the
  better lead (the ranks got *worse*, which evidence-diversity does not predict — domain mismatch is the
  candidate) are all in `investigations/retrieval/REPORT.md` §2, with the tables. Its motivation weakened
  independently too: `k=50` shipped on measurement and is most of what the reranker was wanted for.
  **Does not strike "VLM reranking of mixed-modality search results"**, which that item argues on its own
  grounds. (Declined 2026-08-12.)
- **Updating the vendored FontAwesome means both files, not just the header** — filed against a belief the
  measurement refuted, so there is nothing to fix. Header and shipped fonts are **exactly in sync**:
  `fa-solid-900.ttf` carries 1969 codepoints over 1395 distinct glyph names, the header names all 1395, and
  no glyph lacks a constant. The 574-codepoint surplus is pure aliasing (461 names have two codepoints, e.g.
  `angle-down` at U+2304 and U+F107), not icons waiting to be exposed. **Two things it established, kept
  because a future update needs them**: an update means fetching newer `fa-solid-900.ttf` /
  `fa-regular-400.ttf` **and** regenerating the header from the matching `icons.yml` as one change, then
  checking the font atlas still fits (`dpg-notes.md`, "Font atlas limits"); and the one concrete motivation
  is that `arrow-down-to-bracket` does not exist in this version, which is why the tool-call navigation uses
  the symmetric `ARROW_UP_LONG` / `ARROW_DOWN_LONG` pair — a two-line change in `add_tool_call_invocation`
  and `build_buttons` if it is ever revisited. (Declined 2026-08-12.)
- **Strip author lists from arXiv API responses in `webfetch`** — proposed by a model using `raven-mcp`,
  after a big-collaboration paper's ~90 authors outweighed its abstract in an Atom feed. Declined as asked:
  it special-cases one API's payload, and the API's own `max_results` already bounds it. The general form, a
  field filter for XML or JSON that the model supplies (an XPath or a jq-style expression), is a sizable
  feature of its own, not worth building yet; reconsider if models keep fetching data they then have to
  wade through. (Declined 2026-11-25.)

## Waiting on upstream

Not tasks. There is no action available on our side; what is recorded is the trigger to look again.

- **pygame `pkg_resources` deprecation warning** — pygame 2.6.1 imports `pkg_resources` in its `pkgdata.py`;
  silencing it our side would mean pinning `Setuptools<81`, which costs more than the warning. Last checked
  2026-05-06: still 2.6.1 on PyPI, and `pkgdata.py` unchanged on pygame's `main`, so a fix is not merely
  unreleased — but it is queued: three open PRs replace `pkg_resources` with `importlib.resources` (#4792,
  #4583, #4511), and the repository is not archived, only slow to merge (last commit on `main` 2025-10-05, the
  v2.6.1 merge). Re-check on the next pygame release. Catalogued with the other upstream warning noise in
  `CLAUDE.md`, "Upstream warning noise in `pytest raven/`".

- **The chat composer scrolls sideways instead of wrapping** — typing past the field's width pushes the line
  onwards, so a long sentence disappears off the left edge as it is written. `add_input_text` has **no `wrap`
  parameter** (verified against the signature; `add_text` has one, the input does not), and the
  `no_horizontal_scroll` it *does* have is not the fix — it suppresses the scrolling without introducing
  wrapping, so a long line would run off the edge and stay there, which is worse than the present behaviour.
  ImGui's multiline `InputText` has no word-wrap at all, which is upstream's long-standing position *as
  recalled* — that part has not been checked against a current ImGui.

  The two directions available on our side were both rejected as the immediate fix: inserting real newlines as
  the user types changes the text being composed, breaks re-editing and sends hard line breaks to the model;
  replacing the widget means reimplementing selection, the caret and the clipboard, everything ImGui gives for
  free. **The second is acceptable as the long-term fix** — see "A multiline text control of our own" — since
  limits like this one have tended to persist from version to version (maintainer, 2026-09-30). The re-check
  below still stands: if upstream does add wrapping, that is the cheaper fix.

  **The trigger to look again: has a current ImGui grown word-wrap, with DPG merely not exposing it yet?**
  Last checked the week of 2026-08-11 against **DPG 2.3.1** — still not there. So this is a re-check when DPG
  moves past 2.3.1 (or when ImGui does and DPG catches up) rather than an open question, and it is not urgent
  either way: most messages are a sentence or two, and the ones that are not tend to be pasted rather than
  typed. Carried an `RN2026` gate until 2026-08-13, which it should never have had: a deadline on
  work outside our control can only be missed. Noticed by Juha (2026-08-04) while testing the send-key change.

## Swap the thought-bubble retcon in, as a streaming paragraph now is

*Cluster: ? · Cost: S–M · Gate: a model that triggers it, to verify against · Filed: 2026-10-05 · See also: `DPGChatMessage.reclassify_all_paragraphs_as_thought`*

When reasoning arrives with no opening tag — the chat template opened the thinking block itself, so only
`</think>` comes through — `reclassify_all_paragraphs_as_thought` moves everything shown so far into the
thought bubble by deleting each paragraph's widget and rendering them all afresh into the bubble. Any frame
drawn between the deletions and the re-render has the reply missing, which is the jump `replace_last_paragraph`
had until 2026-10-05, when it moved to building the replacement hidden and handing it to `WidgetSwap`.

The same cure applies, but it is not a reuse: this is a many-to-one move (several paragraphs in the reply
container become one bubble holding them all), and `WidgetSwap` replaces one widget with one. So it wants
either a many-to-one form of `WidgetSwap` or a bubble built hidden with its paragraphs and swapped in as one
unit. The move itself still changes the layout a lot, by design; what a swap removes is the frame in between.

Expected to fire fairly often on the 4B and 9B size tiers, and on other backends such as text-generation-webui
(Juha, 2026-10-05), so it is not the once-in-a-while path it looks like from Qwen 3.8, which separates its
channels and never reaches it. That is also the gate: verifying it needs one of those running.

Discovered while fixing the streaming paragraph's jump (2026-10-05).

## Use LM Studio's reasoning and tool-use capability flags

*Cluster: llm-backends · Cost: S · Gate: none — an idea, to weigh before building · Filed: 2026-10-05*

Librarian reads LM Studio's `/api/v1/models` for the loaded model (since 2026-10-19), and so far takes
identity, quantization, context length, vision support and the loaded instance's `config` from it. The
listing carries two more capability flags per model that nothing reads yet:

- **`capabilities.reasoning`**, with `allowed_options` (`["off", "on"]` on the Qwens) and a `default`. With it
  the *Thinking* toggle could be greyed out for a model that cannot think, where today it does nothing.
- **`capabilities.trained_for_tool_use`**, which could back a warning when tools are on and the model was not
  trained for them.

LM Studio only; other backends report neither.

Raised while adding the max-concurrency warning (2026-10-05).

## Librarian: a `gui` subpackage, separating the DearPyGui modules from the data model

*Cluster: librarian-structure · Cost: M (mechanical move; the review surface is the cost) · Gate: 0.2.12 · Filed: 2026-10-05*

`raven/librarian/` holds its DearPyGui modules beside the data model and the backend: `chatmessage` next to
`chatutil`, `chatgraph_panel` next to `chatgraph`. The rest of Raven splits on GUI against non-GUI, so the
shape to try first is a `raven/librarian/gui/` subpackage holding `app`, `chat_controller`, `chatmessage`,
`chatgraph_panel`, `chattextures`, `chatlog_search`, `audio_input_panel`, `revision_panel` and
`cleanup_dialog`. Everything else is free of DPG.

- **The move is mechanical** (files, imports, the console-script entry point in `pyproject.toml`), and the
  repository checks catch stragglers in the docs. Verify it the way the `chatmessage` split was verified
  (2026-10-05): definitions' ASTs identical before and after, comment lines all accounted for.
- **One pair resists the split**: `chatgraph` is pure layout, `chatgraph_panel` its GUI, and the two read as
  one feature. Worth asking whether a grouping by feature serves Librarian better than GUI/non-GUI, before
  choosing.
- **Naming, while files are moving anyway**: the package mixes `chat_controller`, `chatgraph_panel`,
  `chatlog_search` with `chatutil`, `chatmessage`, `chattree`. The underscore placement was not designed
  (Juha): run together, two short words or an abbreviation read fine, three words or long ones do not. That
  is a reasonable reader's rule and a hard one for a programmer to remember, so a rename here would want one
  rule that can be applied without judgement.

Raised during the `chatmessage` split (2026-10-05, Juha).

## Help cards: search inside the card

*Cluster: helpcard · Cost: ? · Gate: none · Filed: 2026-10-06*

A search field in the card's toolbar, for finding a hotkey or a phrase without paging through the card.

**A paged card needs two more things** (Juha, 2026-10-06):

- **Some way to show that other pages have matches**, since the reader sees one page at a time. The
  toolbar's page buttons are the obvious place for it.
- **Hopping between matches across pages**, so stepping past the last match on a page turns to the next
  page holding one.

**It needs the card's highlight colour changed first.** `HelpWindow`'s `highlight_color` defaults to
`(255, 0, 0)`, the same red as `guiutils.SEARCH_HIGHLIGHT_COLOR`, so a search match would be
indistinguishable from the card's own emphasis. The new colour goes to the cards' emphasis, and the red
stays with search, which is what it means everywhere else in Raven.

Raised by Juha during the 0.2.10 release-day live testing (2026-10-06).

## Librarian's chat search: match attachment and database-item filenames

*Cluster: librarian-search · Cost: M (matching alone S) · Gate: after the MCP client (deferred 2026-10-09) · Filed: 2026-10-06*

The search reads a message's text parts only: `chatutil.content_to_text` skips attachment parts, so a
filename never reaches `chatsearch._counts_for`, and searching for a PDF's name finds nothing unless a
reply happened to mention it.

- **Matching**: attachment filenames as a third searchable text beside the message and its thinking trace,
  with a count of their own in `MatchCounts`. Small, and enough for the chat graph.
- **The chat log**: the counts are promised to be the hits the renderer paints, so a filename match needs a
  highlight on the attachment chip, and stepping through matches has to be able to land on a chip, where it
  now lands only in Markdown text (`chatlog_search`'s match containers). This is the M.
- **Database items** (the per-match handles of a `search_documents` result, `fetch_document`'s): not
  checked whether the text the model gets carries the path. If it does, these may already match and only
  the handle's highlight is missing.

**The two halves go together** (Juha): matching without painting would light graph boxes that the log then
cannot step to.

Raised by Juha while looking for a chat by its attachment, during 0.2.10's release-day testing (2026-10-06).
