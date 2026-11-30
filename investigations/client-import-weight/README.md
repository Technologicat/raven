# What Raven's client API costs a process that only talks to Raven-server

**Question:** with Raven-server up, so that every client takes its remote path, which entry points load the ML
stack (torch, spaCy, transformers, kokoro, …), and through what? If the client stack were light, would they
shed it, or does something else of theirs import it anyway?

Measured 2026-11-30, on the personal development machine, before and after cleaning up the client, with Raven-server running locally with all its modules.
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

`data/summary.txt`; `data/before/` is commit `353b04b5`, `data/after/` the cleanup that followed it.

| entry point | before | after | heavy packages after |
|---|---|---|---|
| dehyphenate | 926 MiB | 82 MiB | none |
| pdf2bib (to its client setup) | 952 MiB | 114 MiB | none |
| scopebib (`--on-server`'s NLP) | 923 MiB | 84 MiB | none |
| settings editor | 945 MiB | 683 MiB | torch, pygame |
| indexer | 986 MiB | 937 MiB | all but kokoro and pygame |
| minichat, Librarian | ~2.3 GiB | ~2.3 GiB | all but kokoro |
| Visualizer, importer | 950–1000 MiB | 900–960 MiB | all but kokoro and pygame |
| cherrypick, pose editor | 1150, 1190 MiB | 1150, 1090 MiB | torch |
| xdot viewer, conference timer | 83, 50 MiB | 84, 50 MiB | none |

**Before, the first importer of each heavy package in every client-using process was `raven.client.api`**:
torch and spaCy at its own top, transformers, sentence-transformers and flair through `common.nlptools`,
kokoro and pygame through `client.tts`. `client.mayberemote` added the rest through its local-mode imports
(`video.postprocessor`, `video.upscaler`, `speech.stt`), and `api.initialize` loaded torch to validate the
device settings.

**The cleanup** made each of those load where it is used: the spaCy document serializers in
`common.spacydocs`, the cel scan in `avatar.cels`, the TTS output handling in `speech.ttsoutput`, pygame and
PyAV in the functions that play and send audio, and `mayberemote`'s local mode, device resolution included,
in its local branches.

**What still loads the stack, after:**

- **`librarian.hybridir` imports `common.nlptools` at module level**, for `default_stopwords`, and that is
  the whole of it for the indexer, minichat and Librarian. The list is spaCy's English stopwords, and even
  `spacy.lang.en.stop_words` imports spaCy's package, which loads torch.
  - **The static reading before the cleanup predicted these three would shed the stack, and it was wrong.**
    `direct_importers` lists Raven modules importing a heavy *third-party* package, and `nlptools` was
    counted as part of the client stack, so a Raven module importing `nlptools` was never flagged. Only the
    run after the change showed it.
- **`visualizer.importer`** imports torch itself, for vectors in its local embedding path, and validates its
  device records at import; and `nlptools` too. So the Visualizer and `raven-importer` keep the stack.
- **The settings editor** imports `video.upscaler` for the list of upscale qualities it offers, which loads
  torch, and the avatar controller imports the audio player (pygame), the app playing speech.
- **Cherrypick and the pose editor** do their own image work on the GPU, and need torch.

**Not explained here:** minichat and Librarian sit about 1.4 GiB above the other client-using processes,
before and after alike, which the client stack does not account for. This probe does not attribute it. The
pose editor measured 613 MiB in the discarded first sweep and about 1.1 GiB in both kept ones, also
unexamined.
