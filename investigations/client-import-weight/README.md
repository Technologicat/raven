# What Raven's client API costs a process that only talks to Raven-server

**Question:** with Raven-server up, so that every client takes its remote path, which entry points load the ML
stack (torch, spaCy, transformers, kokoro, …), and through what? If the client stack were light, would they
shed it, or does something else of theirs import it anyway?

Measured 2026-11-30, on the personal development machine, before cleaning up the client and after each of its two stages, with Raven-server running locally with all its modules.
Came out of making `raven-mcp` light (it was holding 1.1 GiB on the local AI server for two HTTP calls),
which moved the web calls to `raven.client.web` and showed the question was wider.

## Scripts

- **`probe.py`** runs one entry point in a fresh interpreter and reports, as JSON: the peak RSS, which heavy
  packages got loaded, the Raven frames on the stack when each was first imported, and every loaded Raven
  module that imports each at module level (`direct_importers`) — the first importer hides the rest, the
  package being cached by then. `--stop` ends the run at a function, which is how a GUI app is measured with
  everything built and no window mapped (`dearpygui.dearpygui:show_viewport`), so nothing takes the keyboard.
  The docstring has the details.
- **`run_all.sh`** runs `probe.py` over every entry point that uses the client API, plus the other GUI apps,
  on small inputs it makes itself, and writes one report per entry point to `data/NAME/`. It measures the tree
  it lives in, through `PYTHONPATH`: without that, the probe would import `raven` through the editable install,
  which may be another checkout.

Controls: `-c "import raven.common.deviceinfo"` must report torch, with `deviceinfo.py:24` as its importer
and `raven.common.deviceinfo` in `direct_importers`, and `raven.client.web` must not appear there. Both
held. The three runs that end at exit (dehyphenate, indexer, importer) were checked to exit 0.

**A first sweep measured the wrong tree** and is not kept: run from a worktree without `PYTHONPATH`, it
imported the main checkout. Caught when its line numbers turned out to be from before the day's edits.

## Result

`data/summary.txt`. Three runs: `data/before/` is commit `353b04b5`; `data/after-client/` the client cleanup that
followed it; `data/after-wire/` after the RAG index's tokenizing moved off spaCy, against a Raven-server
restarted on the same code.

| entry point | before | after-client | after-wire | heavy packages, after-wire |
|---|---|---|---|---|
| dehyphenate | 926 MiB | 82 MiB | 85 MiB | none |
| pdf2bib (to its client setup) | 952 MiB | 114 MiB | 115 MiB | none |
| scopebib (`--on-server`'s NLP) | 923 MiB | 84 MiB | 84 MiB | none |
| indexer | 986 MiB | 937 MiB | 181 MiB | none |
| minichat | 2338 MiB | 2289 MiB | 1539 MiB | none |
| Librarian | 2355 MiB | 2318 MiB | 1569 MiB | pygame |
| settings editor | 945 MiB | 683 MiB | 683 MiB | torch, pygame |
| Visualizer, importer | 950–1000 MiB | 900–960 MiB | 900–950 MiB | all but kokoro and pygame |
| cherrypick | 1150 MiB | 1150 MiB | 1150 MiB | torch |
| pose editor | 1188 MiB | 1091 MiB | 613 MiB | torch |
| xdot viewer, conference timer | 83, 50 MiB | 84, 50 MiB | 83, 49 MiB | none |

**Before, the first importer of each heavy package in every client-using process was `raven.client.api`**:
torch and spaCy at its own top, transformers, sentence-transformers and flair through `common.nlptools`,
kokoro and pygame through `client.tts`. `client.mayberemote` added the rest through its local-mode imports
(`video.postprocessor`, `video.upscaler`, `speech.stt`), and `api.initialize` loaded torch to validate the
device settings.

**The client cleanup** made each of those load where it is used: the spaCy document serializers in
`common.spacydocs`, the cel scan in `avatar.cels`, the TTS output handling in `speech.ttsoutput`, pygame and
PyAV in the functions that play and send audio, and `mayberemote`'s local mode, device resolution included,
in its local branches.

**The indexer, minichat and Librarian kept the stack after it, through `librarian.hybridir`.** It imported
`common.nlptools` for `default_stopwords`, spaCy's English list, which even `spacy.lang.en.stop_words` cannot
give without importing spaCy and so torch. And copying the list would only have moved the cost: every
tokenization, of a document or a query, went through `NLP.analyze`, which in remote mode rebuilds the
server's answer as spaCy documents.
  - **The static reading before the cleanup predicted these three would shed the stack, and it was wrong.**
    `direct_importers` lists Raven modules importing a heavy *third-party* package, and `nlptools` was
    counted as part of the client stack, so a Raven module importing `nlptools` was never flagged. Only the
    run after the change showed it.

**The second stage** made that path spaCy-free: the stopword list copied into `common.text.english_stopwords`,
the server sending spaCy's rule-based lexical flags with each token, and the client reading tokens from the
JSON (`spacydocs.tokens_from_json`, `NLP.tokens`). Librarian keeps pygame, as it plays speech.

**What still loads torch, and why:**

- **`visualizer.importer`** imports torch itself, for vectors in its local embedding path, and validates its
  device records at import; and `nlptools` too. So the Visualizer and `raven-importer` keep the stack.
- **The settings editor** imports `video.upscaler` for the list of upscale qualities it offers.
- **Cherrypick and the pose editor** do their own image work on the GPU, and need torch.

**What minichat and Librarian still hold is mostly the RAG index, by the evidence so far.** On the maintainer's
index, loading `fulldocs/data.json` alone costs about 440 MiB, and the chromadb and BM25 indexes come on top;
their share is inferred from size on disk, not measured. A deferred item covers tuning it.

**Not explained here:** the pose editor's 1188, 1091 and 613 MiB across three runs, the last two without a
change that touches it, and 613 MiB again in a discarded first sweep. Something in it varies run to run.
