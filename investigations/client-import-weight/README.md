# What Raven's client API costs a process that only talks to Raven-server

**Question:** with Raven-server up, so that every client takes its remote path, which entry points load the ML
stack (torch, spaCy, transformers, kokoro, …), and through what? If the client stack were light, would they
shed it, or does something else of theirs import it anyway?

Measured 2026-11-30, on the personal development machine, with Raven-server running locally with all its modules.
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
  on small inputs it makes itself, and writes one report per entry point to `data/`.

Controls: `-c "import raven.common.deviceinfo"` must report torch, with `deviceinfo.py:24` as its importer
and `raven.common.deviceinfo` in `direct_importers`, and `raven.client.web` must not appear there. Both
held. The three runs that end at exit (dehyphenate, indexer, importer) were checked to exit 0.

## Result

`data/summary.txt`:

| entry point | peak RSS | heavy packages loaded |
|---|---|---|
| dehyphenate, indexer, importer, pdf2bib, scopebib (`--on-server`'s NLP) | 920–990 MiB | all nine |
| minichat, librarian | ~2.3 GiB | all nine |
| visualizer, settings editor | 940–1000 MiB | all nine |
| cherrypick, pose editor | 1150, 610 MiB | torch |
| xdot viewer, conference timer | 84, 50 MiB | none |

**In every client-using process, the first importer of each heavy package is `raven.client.api`**: torch and
spaCy at its own top, transformers, sentence-transformers and flair through `common.nlptools`, kokoro and
pygame through `client.tts`.

**Outside the client stack, the module-level importers are themselves reached through it.** Each process
also lists `audio.resample`, `audio.codec`, `image.colorspace`, `image.lanczos`, `video.postprocessor` and
`video.upscaler`; by their importers' source, those come from `client.mayberemote`'s local-mode imports
(`postprocessor`, `upscaler`, `speech.stt` → `resample`) and from `speech.tts` (→ `codec`). Excepting:

- **`raven.visualizer.importer`** imports torch itself (for vectors in its local embedding path) and runs
  `deviceinfo.validate` at module level. So the Visualizer and `raven-importer` keep torch until it does not.
- **The settings editor** imports `video.upscaler` for the list of upscale qualities it offers.
- **Cherrypick and the pose editor** do their own image work on the GPU. They need torch, and are listed for
  completeness.

**So for the five CLIs, minichat and Librarian, nothing found here imports torch except through the client
stack.** This is a static reading of module-level imports in the modules a run loaded; an import inside a
function costs only when that code runs, and is not counted. Whether they actually shed it is for a
measurement after the change, with these scripts.

**Not explained here:** minichat and Librarian sit about 1.4 GiB above the other client-using processes. That
is beyond what the client stack accounts for in the others, so something of their own — the RAG index and
its stores would be the first place to look — and this probe does not attribute it.
