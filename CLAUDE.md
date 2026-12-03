# Raven - CLAUDE.md

## Project Overview
Local research assistant constellation. Privacy-first, 100% local.

**Components:**
- **Visualizer** (`raven/visualizer/`): BibTeX topic analysis, semantic clustering, keyword extraction. The original app. See `raven/visualizer/CLAUDE.md` for architecture.
- **Librarian** (`raven/librarian/`): LLM chat frontend with tree-structured branching history, hybrid RAG, tool-calling, message attachments (images on a VLM + text/PDF documents on any model, stored as content-addressed sidecars), avatar integration. See `raven/librarian/CLAUDE.md` for architecture.
- **Server** (`raven/server/`): Web API for GPU-bound ML models. Primary inference endpoint.
- **Client** (`raven/client/`): Python bindings for Server API.
- **Avatar** (`raven/avatar/`): AI-animated anime character (THA3 engine, lipsync, cel animations). Some avatar-related code (video postprocessor, colorspace) lives in Common for licensing reasons.
- **Common** (`raven/common/`): Shared utilities (video processing, audio, GUI widgets, networking, document text extraction — `docextract`: plain text + PDF via pypdf, the single extraction backend for both RAG ingestion and chat attachments). Mostly BSD, but **not uniformly** — `common/gui/xdotwidget` is LGPL-3.0-or-later (derived from xdottir, and through it from Jose Fonseca's `xdot.py`) and `common/video/upscaler` is MIT (matching Anime4K), as is `common/text/english_stopwords` (a copy of spaCy's list). Server and Avatar pose editor are AGPL-3.0. The full picture is in `README.md` → *License*; `raven/vendor/README.md` covers the adopted tree.
- **Papers** (`raven/papers/`): Academic paper tools — arXiv search/download, bibliography converters (WoS, CSV, PDF, BibTeX burst).
- **Tools** (`raven/tools/`): Miscellaneous CLI utilities (CUDA check, audio device listing, image format conversion, dehyphenation).

## Who develops Raven

Raven is what agentic development lets one researcher build. The maintainer directs and reviews; Claude
writes a large share of the code, the tests and the notes. Several conventions in this file look arbitrary
until you know that, so they are worth stating together:

- **Review is the binding constraint, not implementation.** Code arrives faster than it can be read, so a
  change that never renders as a diff has skipped the only review there is. Hence commits kept small and
  separately reviewable, and edits made so that they show up as diffs rather than as in-place rewrites
  nobody sees.
- **Sessions are bounded; the repository is not.** A decision that exists only in conversation is lost at
  the next context boundary — hence `briefs/`, `investigations/`, and writing findings to a file *before*
  a session ends rather than after.
- **Every reader is an outside reader**, the next session included. Documentation that assumes shared
  context has none.

## Where the non-source material lives

Four trees, sorted by what a document *is* rather than what it is about. Each has its own README; this is the
index.

- **`briefs/`** — prose. `design/` for sketches (direction clear, mechanism not), **one folder per sprint**,
  named for its scope (currently `librarian-extension/`), `done/` for closed briefs
  and closed sprints, `reference/` for **durable knowledge** — documents that describe how something *is*
  rather than what to build, and so are consulted rather than finished (the EU AI Act summary, the DPG keycode
  table, an archived style snapshot). Who wrote them is not the test: **every document in
  `reference/` is ours**, written or compiled here. Our *measurements* go to `investigations/`, with the
  apparatus that produced them. A sprint folder is a working set: it holds its own `README.md`
  and `done/`, and unnumbered briefs alongside any numbered ones. **Numbering is discontinued** — the 01–16
  run is historical, and new briefs are named for what they are. `briefs/README.md` is authoritative, and
  explains why a single `active/` folder was tried and rejected on 2026-08-07.
  **`briefs/roadmap.md` is the order of the large pieces of work**, kept as a graph: read it when choosing
  what to start next.
- **`investigations/`** — things we measured, profiled or reproduced. **One directory per investigation, holding
  its write-up, its scripts and its data together**, because a measurement whose apparatus lives in another tree
  is not reproducible in practice however carefully it was written. **`investigations/README.md` lists what is
  there, one line each saying which question it answers** — read that rather than an enumeration here, which
  went stale at ten of seventeen before anyone noticed.
  - **The trigger: you are about to write a script to find out how something behaves. Read
    `investigations/README.md` first, and then the bundle's own README if one looks close.** Same shape as
    checking for an existing helper before writing one, and it fails the same way — the cost is not the
    wasted hour but a *second* answer to a settled question, which the next reader has to reconcile with
    the first. The list is one line per bundle; reading all of it is cheaper than one probe run.
  - **A close bundle is usually the right home for the new probe, rather than a new directory.** These
    accumulate — `dpg-focus/` has gathered probes over months, because each new question about focus and
    keyboard dispatch belonged beside the table it was extending. A bundle per probe would scatter one
    subject across the index and lose exactly the adjacency that makes the earlier answers findable.
  - **A probe that runs LLM turns saves each whole turn, and streams it to a file as it runs.**
    `json.dumps(record.to_dict())` and `on_progress=agent.stream_log(file)`, both in `raven.librarian.agent`.
    A probe that picks which fields to keep drops the ones that did not seem relevant yet, and the thinking
    traces are what gets lost — more than once, the one time they would have explained the result (2026-09-15:
    a turn ran past 50k tokens, and the probe was keeping only the visible reply). The stream is for the
    turn that never returns: it has no record until the token cap stops it.
  - **The scripts are co-authored, like the rest of the tree** (Juha, 2026-09-29): written by the maintainer
    and Claude together, so not the maintainer's own work to be left alone. A stale docstring or comment in
    one is handled as it would be in `raven/` — which includes raising a docstring that disagrees with its
    code rather than resolving it in passing. (Live case, the same day: `aokk-corpus-scope/judge_scope.py`'s
    module docstring had fallen two changes behind its functions, and was reported as left alone *because*
    the script was taken to be Juha's.)
- **`TODO.md`** for planned work, **`TODO_DEFERRED.md`** for things noticed mid-task and set aside.
- **`scripts/`** — repository-maintenance tooling: scripts that check *this repo*, run by a maintainer and
  not shipped in the wheel. Distinct from `raven/tools/`, which holds user-facing console scripts. Each is
  indexed in `scripts/README.md` with the question it answers.
- **`dpg-notes.md`**, **`raven-style-guide.md`** — at the root because they are consulted constantly.

A fourth kind of non-source material sits *inside* the package tree rather than beside it, because it belongs
with what it produced:

- **`00_workfiles/` holds originals, never runtime assets.** Wherever shipped art lives, the sources it was
  exported *from* live in a `00_workfiles/` subdirectory next to it — GIMP `.xcf`, Inkscape `.svg`, camera
  originals, intermediate crops. Currently `raven/icons/00_workfiles/` and
  `raven/avatar/assets/characters/00_workfiles/`.
  - **Nothing at runtime may read from one.** The name is the contract: an editable original is not an asset,
    and code that loads one is a bug, not a shortcut. What ships is the export beside the directory.
  - **They are excluded from the wheel** (`[tool.pdm.build].excludes` in `pyproject.toml`). Measured
    2026-08-12: they were 92.8 MB of a 107 MB wheel, which is now 14.4 MB. The exclusion is safe *because*
    of the rule above, so a new `00_workfiles/` anywhere in the tree is covered automatically by the
    `**/00_workfiles` glob.

Two conventions worth knowing before adding to any of them:

- **Keep an artifact with what produced it.** This is why `investigations/` exists, and it applies wherever the
  artifact lives — a completed brief with apparatus becomes a directory too (`briefs/done/dpg-markdown-bullet/`
  is a write-up plus its reproduction script). A **shared** instrument is pointed at by path, not copied into
  every bundle that used it.
- **Record the link in the bundle's README**, naming each script and what it answers. The doc↔script connection
  was not recorded consistently in the past, and recovering it meant asking git what landed in the same commit
  as each script. Writing it down is what stops that recurring.

## Build and Development

**The supported platforms are Linux, macOS, and Windows.** Development happens on Linux, so the other two
are reached only through CI and through the people running them — which makes a platform-specific CI
failure a report from a real user's environment rather than a curiosity to be waived. The test matrix
covers all three for that reason. (A Windows-only crash on 2026-08-11 turned out to be a latent mistake
that Linux and macOS had simply tolerated, which is the usual shape of these.)

**A single GPU with modest VRAM is a supported configuration, not a degraded one.** The maintainer's
development machine has an external GPU attached at the desk, so the LLM gets a card to itself and
everything else — avatar, TTS, and the rest of the server's models — gets another. Away from the desk there
is one card for all of it, and that is an ordinary way to run Raven rather than an edge case.

Worth knowing because **the desk setup hides a whole class of problem**: anything where two subsystems
contend for the same GPU simply does not happen where the work is done. So a contention issue will not
surface on its own, will not reproduce when reported, and has to be sought deliberately by hiding the
external GPU from the process. Treat "it is fine here" as saying nothing about the one-card case.

Uses PDM with `pdm-backend`. **Python 3.11–3.12** (see `pyproject.toml`: `requires-python = "<3.13,>=3.11"`). Optional CUDA extras via `pdm install -G cuda`.

### Why the 3.12 upper cap

The cap comes from `kokoro` (Kokoro TTS) and its phonemizer `misaki`, which currently require `<3.13`. Raven's own code and every other dependency (`mcpyrate`, `unpythonic`, `torch`, `Pillow`, `numpy`, …) already support Python 3.13 and 3.14. The plan to lift the cap has two branches:

- **(a)** Kokoro/Misaki upstream expand their supported Python range — in which case we just bump `requires-python` and widen the CI matrix.
- **(b)** If those projects look dead after a reasonable wait, we vendor both. Kokoro is the TTS engine, Misaki is its English phonemizer; together they're self-contained enough to be absorbed into `raven/vendor/` alongside `tha3/`, `DearPyGui_Markdown/`, etc.

**(c)** was added 2026-08-10, and is the branch to reach for if the synthesizers move on: replace Kokoro. The
constraint that pins us to it is *lipsync* — the avatar needs timestamped words plus per-word phonemes, from
which timestamped phonemes interpolate linearly, and few engines expose that. There is an audio-analysis route
to the same data from plain synthesized speech, which would make the engine choice free. So: (a) upstream
widens, (b) we vendor, (c) we pivot the engine once something is materially better and the analysis route is
built.

**The deadline is October 2028, when Python 3.12 goes EOL.** Kokoro caps the Python version outright.
Decision 2026-08-10: **keep it and re-check later.** Two years is enough time to build an alternative from
whatever parts exist then, and charting the risk in advance is what keeps it a plan rather than an emergency.
What would make it urgent is the project going visibly dead, or a synthesizer worth switching to arriving
first.

`torchaudio` was a second item on that clock, thought to cap the *torch* version, and is not: its 2.11.0
release is forward-compatible with later torch by design, and measured so against torch 2.14.1 on 2026-10-01.
It is in maintenance mode with `raven.common.audio.resample` as its only user, so replacing it is a
low-priority item in `TODO_DEFERRED.md` rather than a deadline.

Until one of those branches lands, **don't add `3.13`/`3.14` to the CI matrix** — it would fail at dependency resolution time. The test CI currently works around this by using `pip install -e . --no-deps` and hand-picking a minimal dependency subset for the test suite, which avoids pulling in kokoro/misaki at all. That's how the test matrix can stay lightweight even though kokoro lives in the full `[project] dependencies`.

### `source env.sh` too, not just the venv

Raven's CUDA libraries are the pip-installed ones under `.venv/.../site-packages/nvidia/`, and nothing
puts those on the loader path by default. `env.sh` does it — it appends every nvidia `lib/` directory to
`LD_LIBRARY_PATH` and adds `ptxas` to `PATH` — and the `~/.bashrc` wrappers for `raven-server` and the
other entry points source it before running the real command. So the *apps* always have it.

**A shell that only activated the venv does not.** In that shell `import cupy` succeeds while
`import cupy.cublas` raises `ImportError: libcublas.so.12`, so `thinc.compat.has_cupy` is False and
`spacy.require_gpu()` fails. Everything looks like a broken GPU installation, and none of it is true of
the processes that matter.

The failure this prevents is not a crash but a *wrong conclusion*: an environment-dependent probe run in
the wrong environment reads exactly like a bug report, and gets written up as one. (Live case,
2026-08-06 — a deferred TODO claiming "spaCy silently runs on CPU" was raised, argued and committed
before checking `/proc/<server-pid>/environ`, which showed sixteen nvidia directories on the path and
cupy mapped into the process.)

So when setting up a session that will touch CUDA, GPU device selection, or anything asking *which
device is this running on*, source it alongside the venv activation:

```bash
source env.sh          # after $(pdm venv activate)
```

To check the answer for a *running* process rather than for your shell, read its environment directly —
`tr '\0' '\n' < /proc/<pid>/environ | grep LD_LIBRARY_PATH` — or look for the library in
`/proc/<pid>/maps`. That is authoritative where your own shell is merely suggestive.

### Machine-local settings live outside the repository

`~/.config/raven/overrides.json`, keyed by config module, applied by `raven.configoverrides` as the last
statement of every config module. Shipped defaults stay in the tracked `config.py` files and the override
file wins. The README's *Configuration* section has the format.

**So a tracked `config.py` is an ordinary source file, and the tree is expected to be clean.** Until
2026-09-11 it was not: the three configs carried machine-local overrides as their steady state, and a long
section here forbade every bulk `git add` form in an attempt to keep them out of commits. It failed three
times anyway, because the failure needs a file somebody is *legitimately* editing, and a rule that caught
that would have blocked the feature work. A file boundary is what fixed it. The deny rules on `git add -A`,
`-u`, `.` and `raven/` stay in the agent's permission settings; they cost nothing and guard other things.

### `git stash` is a mutation of the working tree in service of a read

Independent of the above, and it survived the fix because it was never really about `config.py`.

- **`git stash push <paths>` can fail and leave you believing it worked.** An intent-to-add file elsewhere in the tree (`git add -N`, which is what a newly written and not-yet-committed script looks like) makes it abort with "Entry ... not uptodate. Cannot merge." A script that pushes, runs something, and pops then runs its check against the *unstashed* tree — measuring exactly what it meant to revert.
- **Prefer not stashing at all.** To see how the tree behaved before an edit, read it out of git instead: `git show HEAD:path/to/file`, or `git stash create` (which makes a commit and touches nothing).
- **Never `git stash pop` or `git stash apply` without naming the entry and reading it first** — `git stash show --name-only stash@{N}`, then decide. `pop` with no argument means `stash@{0}`, whatever was stashed most recently by anyone, not what this session pushed.

(Live case 2026-08-31: a `git stash push` on four named paths aborted for exactly that reason; the check that followed silently measured the already-fixed tree, and concluded the opposite of the truth.)

### Two sessions at once: a worktree each, and run the worktree's code by module

When two sessions work on Raven at the same time, each works in a git worktree of its own under
`.claude/worktrees/` (gitignored), on a branch of its own. The stash stack is shared between them, which is
one more reason for the section above.

**There is one venv, the main tree's, and its editable install points at the main tree.** What that means
for which code runs (checked 2026-11-16):

- **`python` and `pytest`, run from the worktree's root, import the worktree's code**, since the current
  directory comes first on `sys.path`.
- **The console scripts — `raven-librarian`, `raven-server` and the rest — import the main tree's**,
  whichever directory they are started from: a script's `sys.path` starts at its own `bin/`, so `raven`
  resolves through the editable install. A live test of worktree code launched that way tests `main`
  instead, and nothing says so.
- **So does a script kept outside the worktree** — a probe in the scratchpad, say — its `sys.path` starting
  at its own directory. Run it as `PYTHONPATH=<worktree> python <script>`. (Seen 2026-11-19: a scratchpad
  probe failed on a function the worktree had and `main` did not yet.)

So launch from the worktree's root by module: `python -m raven.librarian.app`, `python -m raven.server.app`,
and so on (`[project.scripts]` in `pyproject.toml` names each entry point's module). Those modules run the
app in their body, so `-m` starts it, the `main` they define being an empty stub for the console script.
Two apps running at once still need separate `--repl` ports; see *`--repl`* below.

To land a worktree's commits, rebase the branch onto `origin/main` and push it there: `git push origin
HEAD:main`, keeping `main` linear.

Version is defined in `raven/__init__.py` (`__version__`), read by PDM via `[tool.pdm.version]` in `pyproject.toml`. Tag format: `vX.Y.Z`.

```bash
pdm install              # creates .venv/ and installs deps
pdm use --venv in-project
```

Prefix commands with `pdm run` if the venv is not active.

### Entry points: reach for the CLI before writing a script

All defined in `pyproject.toml` under `[project.scripts]`, which is authoritative — this table is an index
so the tools are *findable*, and its failure mode is a one-off script doing badly what a shipped tool does
well. (Live case: an ad-hoc `HybridIR(...).add(...).commit()` script written to re-ingest three documents
that `raven-indexer` indexes as a matter of course.) Before scripting against `raven.*` internals for an
operational task, check here.

**GUI apps** — `raven-visualizer` (the main app), `raven-librarian`, `raven-avatar-pose-editor`,
`raven-avatar-settings-editor`, `raven-xdot-viewer`, `raven-cherrypick`, `raven-conference-timer`.

**Servers and terminal frontends** — `raven-server` (the ML inference API), `raven-minichat` (readline REPL
on the Librarian backend).

**Headless pipeline tools**, the ones worth knowing before writing anything:

| tool | what it does |
|---|---|
| `raven-indexer` | build or refresh Librarian's RAG index over a documents directory. Takes `-d/--db-dir`, so it indexes any corpus into any index without touching config |
| `raven-importer` | Visualizer's BibTeX → dataset import pipeline |
| `raven-arxiv-search` | arXiv boolean search → identifiers |
| `raven-arxiv2id` | parse arXiv identifiers out of filenames or BibTeX; `--strip-versions` discards the pinned version, which is how a collection gets refreshed to latest |
| `raven-arxiv2bib` | arXiv identifiers → BibTeX (records the version arXiv *returned*) |
| `raven-arxiv-download` | fetch fulltext PDFs for identifiers; `--save-bib` writes the BibTeX from metadata it already fetched, so the two runs cost one set of politeness delays |
| `raven-deduplicate` | merge the duplicate records a multi-database literature search leaves. Matches on DOI and on normalized title, writes an audit TSV of every merge, and reads through `fixbib`'s repair so the count is honest. `--judge` adds an opt-in LLM pass over the near-misses |
| `raven-fillbib` | fill missing and truncated abstracts from Crossref, by DOI. Replaces an abstract only where ours is a prefix of Crossref's (compared on letters and digits), writes LaTeX, and audits every change and every record it could not help. `--cache` keeps Crossref's answers |
| `raven-siftbib` | remove the records a review cannot screen — no abstract, or a truncated one — on criteria the caller names (`--require FIELD`, `--min-chars FIELD=N`, `--where 'year>=2022'`), with an audit TSV of what went and why. Deterministic and offline; *unusable* is its question, where relevance is a judgement for something else |
| `raven-scopebib` | which records of a literature search are about what it searched for: an LLM judge on tests a definition file names, a reviewer over its drops, fields extracted from the keeps and rules over them, stage-numbered reports, `finish` to apply a person's decisions, and `compare` for how far two runs agree (test-retest, or one model against another). Every run writes `run.toml`, which passed back with `--run-file` repeats it — with no backend when every answer is saved |
| `raven-checkrefs` | check a `.bib` against a reference list written from it (a manuscript's, a coauthor's; `.odt`/`.docx`/`.pdf`/`.txt`): records the document leaves out, entries with no record, and near-miss titles *proposed* with a runner-up score to read the margin by. Changes nothing; writes an audit |
| `raven-burstbib` | split a multi-entry BibTeX file into one file per entry |
| `raven-wos2bib`, `raven-csv2bib`, `raven-pdf2bib` | bibliography converters from Web of Science exports, CSV, and PDF metadata |
| `raven-dehyphenate` | undo line-break hyphenation in extracted text |
| `raven-qoi2png` | image format conversion |
| `raven-check-cuda`, `raven-check-audio-devices` | environment diagnostics |
| `raven-bench-devices` | time the speech models on GPU and CPU, and print the overrides that run each on the faster one |
| `raven-mcp` | an MCP server for other LLM frontends: web search and fetch through Raven-server, and the lorebook lookup, as the Librarian's own tools |

**Two instruments are not console scripts and are easy to miss**, because they live inside the package
tree rather than in `scripts/`: `python -m raven.common.video.tests.bench_postprocessor` costs each
postprocessor filter on the GPU, and `...preview_postprocessor <filter> --crop` renders a still through
one at several settings side by side. The second exists because the postprocessor's tests are contract
tests and cannot see whether a filter *looks* right — which is where its defects have actually lived.
`raven/common/video/tests/README.md` indexes both.

**To see what an app is doing, use its own flags: `--log-level DEBUG` and `--log PATH`.** Every app with a
frontend takes both — the GUI apps (pose editor, settings editor, cherrypick, conference timer, librarian,
visualizer, xdot viewer), `raven-minichat` (a terminal REPL, not a GUI), the visualizer's importer CLI, and
the server. `--log` writes the log where you ask instead of leaving you to redirect a stream you also want
to watch.

- **`--debug` is not a logging flag.** In `raven-cherrypick` it turns on debug *overlays* — pan/zoom
  coordinates, click positions — and does nothing to the log level. Reaching for it and finding an empty
  log is a two-minute detour that has been taken at least once.
- **Twelve of the twenty-five console scripts still lack them**, all of them the smaller CLI tools:
  `raven-indexer`, the arXiv four, `raven-burstbib`, `raven-fixbib`, `raven-dehyphenate`, `raven-qoi2png`,
  the two `raven-check-*`, and `raven-pdf2bib` (which has `--log-level` but not `--log`). Audited
  2026-08-17; `raven-deduplicate` arrived 2026-08-28 with both, so the gap is not growing. That is a gap
  to close rather than a convention with exceptions.

**To point an app at a different endpoint — or at nothing — use `--backend-url` and `--server-url`**
(2026-08-20). `raven-librarian` and `raven-visualizer` both take both — the Visualizer reaches an LLM
backend through its importer, when the import settings ask for cluster keywords or summaries. Each logs
the override against the configured value it replaced.

This is how a *degraded* state gets exercised on purpose, which is otherwise awkward. Aim `--backend-url`
at a port nothing is listening on and Librarian's backend-status pill appears and stays, while the
Visualizer's importer falls back to phrase keywords and no summaries and says so above its status line;
aim `--server-url` likewise and that importer loads its NLP and embedding models locally instead. The
alternative was editing configuration and putting it back exactly afterwards, which is worth a flag on its
own — machine-local settings now live outside the repository, but they are still somebody's settings and a
test has no business rewriting them.

**`raven-importer`, the same pipeline from the command line, stops instead by default**: when its
configuration needs an LLM and none answers, it exits before the first expensive stage. `--llm optional`
makes it fall back as the GUI does, and `--no-llm` skips those stages without trying a backend — the one
to use for getting an embedding cache, or a dataset, with no LLM involved.

**Every console script that talks to Raven-server takes `--server-url`, and every one that talks to an LLM
backend takes `--backend-url`** — same spelling everywhere, no exceptions to look up. `raven-minichat` and
`raven-pdf2bib` took the backend as a positional `url` until 2026-08-20; it is a flag on both now.

### `--repl`: ask a running instance what it thinks

**Every GUI app, `raven-minichat` and `raven-server` take `--repl`** (added 2026-09-09,
`raven.common.replserver`). It opens an in-process REPL — Swank for Python, via `unpythonic.net` — and
`python -m unpythonic.net.client localhost` connects to it. The app's own namespace is in scope, so the
session can reach every widget, controller and panel it has, plus `dpg` itself.

**The client is pipe-scriptable**, which is what makes this more than an interactive aid: each line of
`printf '…\n' | python -m unpythonic.net.client localhost` runs in the app's namespace, so a state that is
expensive to reach through the UI can be set up directly. Driving an import in the Visualizer this way
costs one window mapping and no synthetic keystrokes, against two file dialogs otherwise. The one trap is
that the session echoes the *value* of an expression and a statement has none, so a pipe of pure
assignments prints nothing and looks identical whether it ran or not — have the check `print` something.
The `live-gui-testing` skill carries the recipe.

**Reach for it when an instance came up *wrong* and is still running**, which is the case nothing else
covers: `py-spy dump` says where the threads are, a log says what was logged, and neither can be asked a
new question about an object. Restarting to investigate destroys the evidence, and for an intermittent
fault the next launch will not reproduce it.

**The standing example is the intermittent Markdown-renderer glyph drop** (`TODO_DEFERRED.md`, "The
Markdown renderer drops text"). It persists for the run until something repairs it (since 2026-09-24 every
app runs a repair a few seconds after startup), and there is no usable rate: it can turn up on
consecutive runs and then stay away for a hundred launches (Juha, 2026-09-15), so a damaged instance is the
only specimen there will be until the next one happens.

**So until it has been caught, launch every GUI app with `--repl`** — every launch, whatever it is for
(Juha, 2026-09-15). A specimen cannot be scheduled, and an instance launched without the REPL is one that
has to be closed to be examined. Every app with a help card renders Markdown, so this is every GUI app, not
only Librarian. When two run at once, give the second its own port (`--repl 1339`): a busy port costs that
app its REPL with a logged error, and the app starts regardless, so the collision is easy to miss.

What to ask a damaged instance: `dpg_markdown`'s faces are
`FontAttribute` subclasses in `raven/vendor/DearPyGui_Markdown/attribute_types.py`, each keeping its own
`_fonts` dict of size → DPG font id, so a session can enumerate which (face, size) pairs a bad run actually
built and compare against a good one.

Two practical notes. `--repl` with no port is `1337` with its control channel on `8128`, which is what the
client defaults to, so both ends need telling nothing; `--repl PORT` takes PORT and PORT+1, and the client
then wants `localhost PORT PORT+1` as *separate arguments* rather than `host:port`. And it is
unauthenticated, unencrypted arbitrary code execution bound to localhost — a debugging aid, never something
to leave running at an exhibit.

### Running Tests

```bash
pytest                   # everything except the GUI and live-backend groups
pytest --run-gui         # ...including the GUI group. Takes keyboard focus — warn the user first
pytest --run-llm         # ...including the live-backend group, against the configured backend
pytest --backend-url URL # ...the same, against a backend elsewhere (implies --run-llm)
pytest -m "not ml"       # what CI runs; the ML stack isn't installed there
```

Three markers divide the suite, and every default is chosen so that the command a person types by
reflex is the safe one:

- **`gui`** — maps a real window. Focus is a single-holder resource on a shared desktop, so these
  **steal the keyboard** from whatever the user is typing into (see "Live GUI testing on a shared
  desktop" below). Skipped unless `--run-gui` is passed, and **tell the user before passing it.**
  Note that most tests touching DPG are *not* in this group: a DPG context with an unmapped viewport
  takes no focus, so only tests that genuinely need rendered frames — focus semantics, layout
  geometry — need the marker.
- **`ml`** — needs the real ML stack (spaCy, Flair, torch model weights). Runs locally by default and
  is skipped in CI, which installs a hand-picked dependency subset rather than the multi-gigabyte
  tree (see the `ci-setup` skill).
- **`llm`** — talks to a live OpenAI-compatible LLM backend, and so **opens a connection to it**. Skipped
  unless `--run-llm` (the configured `llm_backend_url`) or `--backend-url URL` (anywhere else) is passed.
  Opt-in for the connection rather than the cost: on by default, a CI runner would open a socket to
  whatever the committed URL names, on a machine nobody here controls — which a test suite has no business
  doing unasked, whatever is or is not listening. Having opted in, they still skip when nothing answers,
  and **every skip names the URL it tried**, a silent skip being indistinguishable from a pass.
  - These are the assertions a mock cannot make. Everything else in the suite mocks the backend, so a
    tool-calling regression in the inference engine — a changed chat template, a reworked tool parser —
    breaks Librarian at runtime with nothing going red. `raven/librarian/tests/test_live_backend.py` is
    the group; `get_current_time` is the one tool needing nothing outside the process, which is what lets
    it exercise the whole tool loop hermetically.

A test that needs none of the three takes no marker, which is the overwhelmingly common case.

**Neither opt-in group is a coverage lever, and one of them is not one at all.** Measured 2026-09-04
across the whole suite:

| run | coverage |
|---|---|
| CI's shape (`-m "not ml"`, no GUI) | 51% in CI, 54% locally |
| plus `ml` | 57% |
| plus `gui` | 57% |

- **`--run-gui` buys no coverage whatsoever** — fourteen more tests and no measurable change, because the
  group asserts behaviour *under a mapped window* on code the headless tests already execute. It is a
  correctness instrument. Reaching for it to move a coverage number spends the user's keyboard for nothing.
- **`ml` is worth about three points**, and the CI-to-local gap is three more and *separate*: locally the
  optional dependencies let modules import and run at all, where in CI they count as zero. So a local
  number is not comparable to CI's, and neither is wrong.

Where the rest of the gap sits, and which parts of it are structural rather than neglected, is in
`TODO_DEFERRED.md` under *"Modules worth testing that are not app entry points"*.

### A test that fakes a home directory must set `USERPROFILE` as well as `HOME`

`expanduser` reads `HOME` through `posixpath` and `USERPROFILE` through `ntpath`, and **never consults
`HOME` on Windows** (`ntpath.expanduser` checks `USERPROFILE`, then `HOMEDRIVE`/`HOMEPATH`). So a fixture
that points `HOME` at a `tmp_path` redirects the suite on Linux and macOS while leaving the Windows runner
resolving `~` to the real profile of whoever is running it.

The failure is partial, which is what makes it confusing: `expandvars` *is* plain environment substitution
on every platform, so anything going through it — expanding the `$HOME` inside an XDG value, say — works
from `HOME` alone. Only the assertions that expand `~` themselves fail, and only on Windows.

Set both. (Live case 2026-08-18: `TestUserDirectory` went green on ubuntu and macOS and took 7 failures on
windows-latest.)

### Don't sleep through a duration to sample partway into it — wind the clock instead

A test that starts a timed animation, sleeps most of its duration and then takes one sample is betting that
everything in between fits in the remainder. On a dev machine it always does. **The macOS runner is where
that bet is lost**, repeatedly and across unrelated tests (Juha's observation; the Linux and Windows runners
in the same matrix pass the same test).

The correct form is already in the suite: set the animation's `t0` back by the fraction you want to sample
at, then render one frame. Deterministic, needs no sleep, and reads more clearly about what is being
sampled. `test_animation.py`'s `sample_at` helper is the worked example.

**The reason to care is not the flake, it is what the flake says.** These failures name the wrong cause.
When `test_a_widget_with_no_colour_of_its_own_fades_back_to_the_default` lost this bet (2026-08-20), the
flash had already finished and handed the widget back with no colour declared — and DPG reports an
undeclared colour as a sentinel whose red channel is the very colour the fade started from, so the assertion
fired with "the fade is heading for the default text colour, not for black" about a fade that had ended
perfectly. Half an investigation goes into the mechanism the message points at before anyone checks the
clock.

So a macOS-only failure in a test that *waits* for something is a report about the test rather than about
macOS. It is the runner that keeps the suite honest about its timing assumptions, which is worth having.

**That is this failure mode, not a rule about macOS.** A dependency can simply be broken there, and reading
every platform-specific red as "our test is optimistic" walks past a real bug. The two are usually cheap to
tell apart: a lost timing bet is intermittent and fails in the assertion that samples, while a broken
dependency fails deterministically and somewhere structural — an import, a backend selection, a numerical
result that differs rather than arrives late. Ask which shape it has before assuming either.

### Naming and placing a test module

**Before writing a new test module, or a test in a module you have not read, read `raven-style-guide.md` →
*Testing*.** It is short, and it sets the shape: fixtures for common setups, tests grouped in classes by feature
area, the public API rather than internal state. It does not load itself — the task arrives as "add a test for
X", which reads as test plumbing rather than as style — so the trigger is creating the file. Eight of the
Visualizer's eleven test modules were written as module-level functions without it (found 2026-09-17).

**`test_X.py` tests the module `X.py`, and lives in the `tests/` directory of X's own package.** So
`raven/common/text/normalize.py` is tested by `raven/common/text/tests/test_normalize.py`. Every subpackage
carries its own `tests/` (`audio/`, `gui/`, `image/`, `text/`, `video/`, …); `raven/common/tests/` is for the
modules sitting directly under `raven/common/`.

Where one module's tests are split by aspect, **every part still names the module** — `test_download.py` and
`test_download_metadata.py`, not `test_metadata.py`.

Two kinds of test have no single module to name, and take a descriptive name instead. Both must say what they
cover in the docstring's first line, since the filename no longer does:

- **Spanning several modules** — `test_tts_stt_roundtrip.py` (TTS → resample → STT).
- **Pinning a third-party library's behaviour**, where there is no Raven module in the picture at all —
  `test_focus_semantics.py`, which characterizes DearPyGui's focus model.

There is deliberately **no `integration` keyword** in the naming scheme. Two files out of 74 are in these
categories, and they are not the same kind of thing — one crosses Raven modules, the other tests no Raven
code whatsoever — so a shared keyword would assert a similarity that is not there.

**The failure this prevents:** a test named after a module that no longer exists. `layout_math.py` was once
`viewport_math.py` and its test kept the old name; a coverage audit on 2026-08-10 read that as "layout_math
is untested", which was wrong, and would have been filed as a real gap had the file not been opened. A stale
test name costs a re-investigation every time somebody checks, and nothing ever fails to make it visible.

### Linting

```bash
ruff check <changed .py files>   # primary linter (config in pyproject.toml)
```

CI also runs `pycodestyle` for continuation-line indentation (E12), which ruff does not implement, with the
codes the house keeps; the exact command is in `.github/workflows/ci.yml`. `python scripts/check_lint_canary.py`
checks that both linters, run as CI runs them, still report what we rely on.

Legacy `flake8rc` also present (used by Emacs flycheck, not by CI or CC).

### Workflow Rules

**CI runs every stdlib-only checker in `scripts/` in its lint job** (since 2026-10-01), so it backs up the
rules below rather than replacing them — running one locally still saves a red push. Several read Markdown, so **a
docs-only push to Raven can fail CI: watch it like a code push.** `check_dependency_versions.py` is the one
left out, as it reads the uncommitted `pdm.lock`.

**A plain local `pytest` runs the same checks** (since 2026-10-01, `scripts/tests/test_repository_checks.py`,
about 9 s), reading the list from the workflow so the two cannot drift. So a push preceded by a full test run
has passed them. CI's own test job runs `pytest raven/`, which leaves them to the lint job.

**And every push runs them, through a `pre-push` hook** (since 2026-10-05, `scripts/pre-push`), together with
ruff and pycodestyle as the lint job runs them — so there is no need to run any of it by hand before pushing,
and no point running it twice. It was the step
most often skipped, three times in one day, each time a module map caught a minute later in CI. Git reaches
the script through a global `pre-push` dispatcher in the maintainer's git configuration, which runs a
repository's `scripts/pre-push` when it has one; on a machine without that dispatcher the hook does not run,
and the old habit is the fallback. `git push --no-verify` skips it.

1. **Lint after every code change**: `ruff check <changed .py files>`. Do this before review, testing, or committing. Catches unused imports and dead names early.
2. **Run `python scripts/check_ci_imports.py` before pushing anything that adds an import or removes an `importorskip`.** CI installs a hand-picked dependency subset rather than the full tree, so a module-level import of something outside that list passes locally and fails only on push — as `sseclient` did, turning main red on a docs-only commit from a change two commits back. The script answers, in a second, which test modules would fail to *collect* in CI. A green local `pytest` cannot tell you this. Note it asks whether each `importorskip` would actually *fire* there: a guard naming something CI installs protects nothing, and treating one as a guard is how this script itself once returned green on a push that went red.
3. **Run `python scripts/check_dependency_versions.py` after touching any dependency list.** Same shape as the above, one level up: it asks whether `pyproject.toml`, `pdm.lock` and `requirements-ci.txt` still agree about *versions*. See the next section for the loop it belongs to.
4. **Run `python scripts/check_exports.py <the files you touched>` before committing a new public symbol** — a function, class or constant added to an `__all__`. The trigger is *adding a name to `__all__`*, which is the moment the list can stop mirroring the file: a name appended where it was convenient rather than where its definition sits makes the list predict nothing, and it is invisible in the diff of the change that caused it. The other half it catches is a public symbol that never reached `__all__` at all, so `import *` quietly does not bring it — which is how `guiutils.DEFAULT_BUTTON_BG_COLOR` sat outside its list while `animation.py` imported it by name. **Raven follows the plain convention here — no leading underscore means public** — so that is a failure rather than a matter of taste. What it cannot decide is which names *should* be public: an unexported one is either a missing export or a name that wanted an underscore. **It reports and never rewrites**: those lists carry comments whose prose is positional, and a sort would scramble the commentary while making the names right.
5. **Run `python scripts/check_module_maps.py` after adding or removing a module** in a package that has a `CLAUDE.md` module map (`raven/librarian/`, `raven/visualizer/`). A new module is simply absent from the map, and absence is the one error nobody spots: the table looks complete either way, and the next session reads it as the list of what exists. `indexer.py` was unlisted from the day it landed. The same run reports sizes that have drifted more than the rounding allows.
6. **Run `python scripts/check_usage_paths.py` when preparing a release**, and after moving or renaming any module that a usage line names. It checks that every `python -m raven...` in the repository — docstrings, READMEs, shell scripts — still names a module that exists. These are instructions a reader is meant to *type*, and nothing else in the toolchain looks at them: no import, no lint, no test. Nobody on this side runs them either, the console scripts being right there, so a wrong one is discovered by a user following the README literally. Release time is the trigger because that is when the documentation goes out. Four were wrong when it was written, in three different ways.

7. **Run `python scripts/check_option_lists.py` after adding a value to a list of options that prose also enumerates** — an upscaler `quality`, a hotkey. Those copies are hand-maintained, because a README and a config comment cannot import anything, so the toolchain has no other opinion about them: a value added to the code and not to the documentation is invisible to every reader who learns the options from the docs. It also **notes** the reverse — keys a README documents that the app's F1 card does not offer — which does not fail the run: a card is a fixed-height window and is knowingly the smaller document, so that note is the standing list of what is waiting for a card redesign.

8. **Run `python scripts/check_doc_links.py` after renaming a heading or adding an anchor link**, in any tracked Markdown — and **when preparing a release**, alongside rule 6, for the same reason: release is when the documentation goes out, and a link that lands nowhere is found by the reader who clicks it rather than by anyone here. A hand-maintained table of contents drifts the moment a heading changes, and nothing about editing a heading prompts anyone to revisit the TOC — so the link keeps rendering and simply lands nowhere, which only a reader who clicks it discovers. Same rot as rule 6's usage paths, and the same reason nothing else catches it. Note that whether a TOC is meant to list *every* heading is per-document, recorded in the script: the component READMEs index their top-level sections deliberately, and only the main `README.md` is checked for completeness. It is also, as of 2026-09-20, the only `scripts/` checker with tests of its own (`scripts/tests/`), which is where the others' should go.

9. **Run `python scripts/check_dotted_names.py` after renaming, moving or removing a function, class or module**, and before writing a fully qualified `raven.…` name into prose. It resolves every backquoted one in docs and comments against the source tree; nothing else reads them, so a rename leaves the old name behind looking current. A name that is absent on purpose takes `(planned)` or `(stale)` right after its closing backtick.

10. **When you edit a postprocessor filter's docstring, run `python scripts/gen_postprocessor_manual.py`** to regenerate `raven/common/video/postprocessor-filters.md`. It is *generated* from those docstrings, so it goes stale the moment one is edited, and **a generated file that is checked in looks exactly like a hand-written one** to everybody who reads it.
   - **CI catches it if you forget**, on one matrix entry of the `test` job (`--check`, which exits 1 and names the file). One entry is enough, the input being docstrings rather than anything that varies by platform; it lives in `test` rather than `lint` because it needs torch.
   - Worth knowing that torch *is* available in CI, since the requirements file suggests otherwise: `requirements-ci.txt` has none, and the workflows install the trio from PyTorch's CPU wheel index in a line of their own. This rule spent an evening saying the check could not run in CI on exactly that misreading.
   - **A second generated document is the signal to stop and reconsider the approach**, rather than to write a third generator. Juha's observation on the day this landed (2026-09-22): we are essentially hand-rolling a partial Sphinx. That is fair, and the differences are currently load-bearing — the generator reads *runtime* metadata (`get_filters()`'s defaults and ranges, which come from `with_metadata` and appear in no docstring), it emits Markdown that GitHub renders with no build step, theme or hosting, and this project's style guide says outright that docstrings use plain backticks because "the codebase is read as raw code, not via Sphinx". Each of those reasons holds for one generator and gets weaker with every one added.

### Dependency versions: CI moves first, the floors follow a green local run

Three lists say what Raven depends on, and each answers a different question:

- **`.github/workflows/requirements-ci.txt`** — exact pins, what CI actually tests.
- **`pyproject.toml`** — floors, what an installer is permitted to resolve.
- **`pdm.lock`** — one resolved version per package, what a developer gets. Gitignored here, so it is
  invisible in `git status` and drifts unnoticed.

**The loop between them, in order:**

1. **Dependabot bumps the CI pins.** That is what it is for, and the PR arriving red is the point: an
   upstream release that breaks us shows up as its own reviewable failure rather than as a mystery
   attached to somebody's unrelated commit.
2. **Merge the ones that pass.** Green on the full matrix is the evidence.
3. **Re-lock and run the suite locally** — `pdm lock && pdm install`, then `pytest --run-llm`, with
   `raven-server` and an LLM backend up so the server- and LLM-dependent tests are not skipped (the `llm`
   group is opt-in: without the flag it is skipped even with a backend up). **Then `pytest --run-gui`**, as
   its own invocation. Both groups exist because CI cannot run them: `ml` needs the multi-gigabyte model
   stack, `gui` needs a display and a window that takes focus. A local run that skips them covers no
   more than the matrix already did.
   - **A full `pdm lock`, deliberately.** This loop is the upgrade pass in the fleet's "a lock moves for
     one reason at a time" (the `project-setup` skill), so the whole tree moves here and nowhere else —
     a dependency edit outside this loop relocks with `--update-reuse`. With Dependabot weekly, a break
     arrives in a batch of about a week of upstream releases, and the old and new locks' diff is the list
     to bisect. Keep a copy of the old lock before re-locking (it is gitignored, so git has none).
   - **`--run-gui` takes the keyboard**, so warn before starting it and run it *after* the main suite, as
     its own invocation.
   - **A `dearpygui` bump is not green without it.** The GUI group is where a toolkit change actually
     lands: focus semantics, layout geometry, the file dialog's keyboard. The rest of the suite drives
     DPG with an unmapped viewport and would not notice.
4. **Only then raise the floors in `pyproject.toml`**, to the versions that run just passed.

**Do not raise a floor to a version nothing has tested.** The floor is a claim about the oldest version
that works, and the only evidence for it is a run. This is also why step 4 is last rather than bundled
into step 2: Dependabot's PR proves the *new* version works, not that the *old* floor is wrong.

**A floor is raised to the oldest version we exercise, not the newest.** CI's pin and the lockfile
routinely differ by a patch — whichever was refreshed most recently — and the floor belongs at the lower
of the two. Going higher declares a minimum that the other list then falls below, which the checker
correctly reports as a violation.

**Keep the reason when the number moves.** Several floors record *why* they are where they are —
`dearpygui>=2.3` for automatic font atlas ranges, `python-docx>=1.1` for `iter_inner_content`. When the
floor is raised for the unrelated reason above, the fact survives in the comment: `python-docx>=1.2.0,
# … `iter_inner_content` … arrived in 1.1`. The declared floor answers "what do we test"; the comment
answers "what do we actually need", and those stop being the same number the first time this loop runs.

**Two dependencies sit outside the loop deliberately.** The torch trio is pinned exactly, from its own
index, and is bumped by hand as a set. `PyTurboJPEG` is capped `<2` because 2.x needs a *system*
libjpeg-turbo 3.0+ that current distributions do not ship — a constraint pip cannot see, so the version
bound is the only place it can live.

### CHANGELOG layout: group by component

Raven ships many separate user-facing apps, so within each of **Added** / **Changed** / **Fixed**, entries are
grouped by component and the per-entry `*Raven-<app>*:` prefix is dropped — the heading carries it. Versions
are `##`, the three sections `###`, the components `####`, and the file opens with a contents listing the
releases and stopping there.

**Every item starts with a capital**, at whatever nesting depth: the start of an item is a start position as
much as the start of a sentence is (Juha, 2026-09-21). They used to start lowercase, on the reading that an
entry continues its header; that reading lost. The exceptions are spellings whose lowercase initial *is* the
name — `arXiv`, `spaCy` — an item opening with an identifier in backticks, and an item that is sample data
rather than prose, as the BibTeX name-format examples are.

Component order is fixed, so a reader learns where to look: *Raven-librarian*, *Raven-visualizer*, *Raven-server*, *Raven-avatar*, *Raven-cherrypick*, *Raven-arxiv-download*, *Raven-pdf2bib*, then *Constellation-wide* for anything cross-cutting (install, device strings, CLI options shared by every app, client-side HTTP behavior). Omit a component that has no entries in that section. An entry spanning two tools goes under the primary one and names the other inline ("with `raven-wos2bib`: …").

**This file is long enough that its entries are titled**: the bold lead on a line of its own, the prose
starting on the next one, and one line per bullet throughout. The rules and the measure they come from — a
section is as good as it is scannable — are in the `changelog` skill. What is Raven-local is only that we
crossed the size where titling starts to pay, at 139 top-level entries in 0.2.9 alone.

**File a new entry into its group when you write it.** The failure this prevents: 0.2.8 accumulated 58 flat entries — 24 of them opening with `*Raven-librarian*:` — before anyone noticed the prefix was a heading doing prose duty, and regrouping after the fact is a large, error-prone reshuffle that has to be verified entry by entry.

**Measurements from a particular corpus stay out** — see *Name the shape, not the dataset* below, of which this is the changelog's case. The entry says the *kind* of effect ("this can account for a large share of a file", "publisher names largely gone from the word cloud"); the figures go to a brief or an investigation report, and nowhere else.

The pull toward including them is strong and worth naming, because it is not laziness — a measured number is the most honest thing in the room, and it feels like the strongest sentence available. It is, for the audience that shares the corpus. The changelog's audience does not. (Caught twice in one session, 2026-08-28, in entries for `raven-fixbib` and the abstract boilerplate stripper — both written immediately after the measuring, which is exactly when the numbers are most vivid and least transferable.)

This is Raven-local, not fleet-wide: elsewhere in the fleet a project *is* the component, so a header would be noise. Wording rules (density, nesting, users-not-commits, "was it broken in the last tagged release?") are fleet-wide and live in the `changelog` skill.

### Name the shape, not the dataset

**Comments, docstrings, `README.md` and `CHANGELOG.md` describe what the code does for *any* corpus. They
do not name the one it was developed against, and they carry no counts drawn from it.** Write the shape
instead: *"conference proceedings arrive without authors"*, not *"ECCOMAS 2024's authors"*; *"a bare
four-digit number on essentially every record"*, not *"5166 of 5167"*.

**The test is one question: would this sentence still be true, and still useful, for a reader whose corpus
is not ours?** A shape survives that. A dataset name becomes a reference the reader cannot follow, and a
count becomes a fact about somebody else's disk.

Two separate reasons, and they bite in different places:

- **Transferability.** A number measured here is the most honest thing in the room and feels like the
  strongest sentence available — which it is, for an audience that shares the corpus. A reader of a
  docstring does not. The measurement is evidence *for* the change, not a description *of* it.
- **Privacy.** Some of these corpora are a researcher's own and cannot be shared, while this repository is
  public. Naming one in shipped source publishes its existence and its shape even when the data stays out.

**Two places may carry the specifics, and no others: a brief, or an investigation report.** There the
corpus is the subject rather than the decoration, and a reader arrives already asking about it — a bundle
under `investigations/` is usually *about* a particular corpus, which is what makes it a measurement
rather than an opinion, so naming it with its counts is the point. The data itself still stays out of git
(a `.gitignore` per bundle, as `highdim-clustering/` has); what is committed is the analysis.

**A commit message is not one of the two**, which is the one that surprises. It is as public and as
permanent as the source, and its reader is looking at the code rather than at the corpus — the same
audience a docstring has. A commit resting on a measurement points at the bundle holding it
(`investigations/<name>/`) instead of restating the numbers.

**The absolute rule, which is narrower than the default and admits nothing**: private corpus *files* are
never committed, uploaded, or sent anywhere. That is about the data, and no exception applies to it.

**This recurs, so it is a default rather than a reminder.** The pull is strongest immediately after
measuring something, which is exactly when the numbers are most vivid and least transferable — and the
sentence being written at that moment is usually a docstring for the code that did the measuring. Three
corrections in one session (2026-09-02) plus two in another (2026-08-28) are what promoted it from the
changelog rule above to this one.

### Name the capability, not the model

The same rule with a different instance, and it ages faster than any dataset does. **A model named in
user-facing guidance reads as a recommendation however it was framed** — a reader will go and download it —
so a docs sentence says what a model has to be *able to do*, and leaves which one to the single place that
carries the current recommendations, `README.md`'s Librarian section. Repeating them per app is how three
manuals came to recommend a generation nobody runs.

**The harm is not staleness but misdirection** (Juha, 2026-09-21). An observation a year old is useless in
this field, and worse than useless when somebody picks a model on the strength of it. *"Qwen3 30B A3B
Thinking 2507 is pretty good at noticing spurious retrievals, and as of 12/2025 anything smaller generally
is not"* was correctly scoped, correctly dated, and still sent a reader after a model that had been
superseded twice over by the time they read it. What survives the rewrite is the durable half: a capable
model says so, a small one does not, and where the line falls moves every generation.

**Two places may name a model, and both are records rather than guidance.** A *sample of stored data* — an
exported chat whose `model:` field says what produced a reply — is correct precisely because it names what
was there. And a *measurement* in an investigation bundle or a testing history names its subject, since
a figure without the model it was measured on means nothing; say outright that the number belongs to that
model, as `raven/papers/README.md`'s converter history does.

### Live GUI testing on a shared desktop

Raven's apps are DPG, so verifying GUI work means running them — and the agent and the human are on the *same X session*. Keyboard focus is therefore a shared, single-holder resource: a window that maps or gets activated takes focus away from wherever the human is typing, and their next keystrokes land in the app instead of their editor or terminal. (Observed the obvious way: a launched Librarian window swallowed a half-typed message and its Enter, which sent an empty chat turn.)

**The recipes are in the `live-gui-testing` skill** (fleet-wide): finding the window, aiming a click at a widget, sending synthetic keys that behave like real ones, confirming an action landed, closing the app again, driving one from inside its own process, and putting a TCP relay in front of a dependency so its appearance is an event you time.

**Load it before the session's first launch, and treat having launched without it as the error** — not as a missed optimisation. The list below is what must fire *earlier* than a skill can load; it is not a summary of the skill, and acting on it is not a substitute for loading one.

The reason it needs saying is that nothing will feel missing. The recipes in there are the ones whose absence is silent: a fixed `sleep` in place of the skill's wait-on-the-ready-line loop appears to work every time. So the moment that would prompt you to go and look never arrives, and the seven bullets below — which *are* here in full — read as the whole of what the job needs.

**What it costs is a stall, every launch.** The guessed number comes out at 15 to 30 seconds against an app that is up in under ten (Juha, across sessions; and 12 s and 14 s on 2026-09-09, against Librarian's measured 6.8–7.1 s). Not a race, in practice — the guess overshoots rather than undershoots, which is precisely why it never announces itself. (Live case 2026-09-09: an afternoon of launches on `sleep`, with the loop sitting unread in the skill the entire time.)

What stays here is the short list that has to fire **before** the decision to launch — which is earlier than a skill can load, because the decision is usually incidental ("let me just check this renders"):

- **Announce a launch, and any input injection, before it happens — in the message *and* as a desktop toast.** The mapping window steals focus by itself, so this is owed even for a look-and-see run. Send both, because they fail in opposite directions and neither covers the other's case:
  - **The message line lands where the eyes already are.** The composer sits directly below the newest output, so a short, loud line there is in view while the user is typing. But it only reaches them if *this* session's window is the one on screen.
    - **Claude Code strips ANSI escapes from assistant text** (tested 2026-08-21 — an SGR orange-bold sequence arrived as plain text). So the only emphasis available is Markdown's, which on this project's terminal is barely brighter than body text. That is what the toast is compensating for; don't spend another round rediscovering that colour is unavailable.
  - **The toast reaches a session the user cannot see** — `cc-toast "taking keyboard focus"`, which also makes a sound. That is the dangerous case: a window mapping out of a backgrounded session steals focus from whatever they are actually doing, and there is no output for them to be reading. Its cost is position — it appears in the far corner of the display, about as far from the composer as the screen allows.
    - **Put `cc-toast` in the same command as the launch, as its first line — never in a call before it.** What the toast tells the user is not "a launch is coming" but "the command cleared the permission check and is running *now*", and that is the instant they know to take their hands off the keyboard. Sent from an earlier call it says that too early: the launch may still be waiting to be approved, so the warning burns their attention on a window that is not yet mapping, and the useful signal arrives with nothing to mark it. (Juha, 2026-09-04, on what he actually reads it as.)
    - **Use the script, not a bare `notify-send`.** The toast is deliberately critical-urgency, and a critical notification never expires — so a bare `notify-send` per launch leaves one on the screen per launch. A dozen were waiting after one lunch break. `cc-toast` replaces the previous toast instead of adding to it, so there is at most one; `cc-toast --clear` takes it away. It lives in `~/.claude/scripts/` and its header records what was measured about the notification server, including why dropping to normal urgency is not the fix.
  - **The announcement does not protect someone who is already typing**, which is the case it most needs to. They are watching their own words, not the scrollback, so the window maps under their hands and the rest of the sentence goes into the app. Whatever those letters mean there, happens. (Live case 2026-08-19: a launched `raven-cherrypick` took the keyboard mid-message and a `g` in the sentence reached it, which is *cycle filter*; the grid emptied and the status line read `0 / 79`. It was investigated as a rendering bug, then misattributed to the agent's own `xdotool` — which had in fact hung before injecting anything.) **So prefer a check that needs no focus at all**: a screenshot of an unfocused window is never intrusive, and `--run-gui` tests exist for the rest.
- **When the maintainer will judge a change by using the app, launch it yourself and hand over the
  keyboard** — with `--log` into your scratchpad and `--repl`, and without restoring focus. They drive with
  real input and you read the log as they go; don't ask which of you should launch. Recipe: the
  `live-gui-testing` skill, *Testing together*.
- **The whole drive sequence goes in ONE Bash call.** Activate → click → type → send → restore focus, and any waiting in between, must be a single command. Two reasons, of which only the first is permanent:
  - **Shell state does not survive between calls.** `WID`, `PREV` and the launched app's job are locals of the shell that made them, so a split sequence has no window to drive and nothing to hand focus back to.
  - **Where each call raises its own permission prompt, the prompt itself steals focus** back to the Claude Code window; acknowledging it re-focuses CC, and the `xdotool` in the next call then drives the terminal rather than the app — silently, since `xdotool` reports success either way. This was the original reason for the rule and it does not apply while prompts are switched off, so don't reason from it when explaining the rule; reason from the line above, which always holds.
- **Restore focus afterwards** — capture `PREV=$(xdotool getactivewindow)` *before* launching or activating, and `xdotool windowactivate --sync "$PREV"` when done.
  - **But restoring also *raises* that window, burying the app under test.** `xdotool windowactivate` focuses and raises together, so the tidy last step puts Claude Code on top of the app just launched — which reads as the app having closed. Cost a false crash investigation once (process alive, window present, simply behind). Either say where the window went, or skip the restore when the human is about to drive the app themselves, which is the common case after a restart.
- **Never `pkill -f raven-<app>`.** The pattern matches the agent's own shell command line, so it kills the invoking shell (exit 144) and usually leaves the app running. Select real PIDs instead — `pgrep -af raven-librarian | awk '$2 ~ /python/ {print $1}' | xargs -r kill` — or better, close it through the window manager, as below.
- **Close with `wmctrl -i -c <window-id>`, and never with `xdotool windowclose`.** The recipe is here rather than in the skill because deferring it is what fails: "close it through the window manager" is exactly what `windowclose` sounds like, and by the time the app is up and wants closing, nothing has prompted the skill to load. `windowclose` calls `XDestroyWindow` — it takes the window away without asking, the toolkit's connection breaks, and the process either dies with no `atexit` and no shutdown log, or goes on running against a destroyed window, ignoring SIGTERM (the skill has the case). `wmctrl -i -c` sends `_NET_CLOSE_WINDOW` and lets the app close itself, which is what leaves a log you can check. **Data loss is no longer the reason**, so do not cite it: Librarian autosaves once a minute when anything changed (since 2026-09-15), so an abrupt exit costs at most that minute. Before then it saved only at exit, and `windowclose` cost a session's messages twice (2026-08-26 and 2026-09-03) — which is why `xdotool windowclose` and `windowkill` are denied in the permission settings, and the rule is here rather than only in the skill.
  - **Check that it worked**, since the failure is silent: the log should end with the app's own shutdown lines (`app_shutdown: done` for Librarian), not simply stop. A `PersistentForest.save: All done` appears there only if the chat changed since the last periodic save — an unchanged datastore is skipped at DEBUG level — so its absence is not a lost save; compare `chat.json`'s mtime with the last change instead (found 2026-09-17).
- **A screen coordinate is `xwininfo`'s *Absolute upper-left* plus the coordinate read off the screenshot. Never `xdotool getwindowgeometry`**, whose `Position` adds the client's offset inside its frame a second time — so every click lands one decoration-height too low and silently hits nothing. Verified again 2026-09-07: `xwininfo` said the window was at `(0, 100)`, `getwindowgeometry` said `(10, 140)`.
  - **And a click needs to be held across a frame.** `xdotool ... click 1` presses and releases in about 12 ms; ImGui samples the button per frame, and an idle-throttled app renders at ~12 fps, so the whole click falls between two frames and is never seen. Move, `sleep 0.4` so the app has the new pointer position, then `mousedown` / `sleep 0.3` / `mouseup`. Same mechanism as the synthetic-key rules in the skill, on the other device.
  - **Hover is the free instrument for both**, and worth using before believing any negative: DPG highlights a widget under the pointer, so a screenshot after a bare `mousemove` says whether the arithmetic is right, with the click question still untouched.

**Why these seven stay and the recipes go.** The costs are asymmetric: forgetting most recipes wastes a run of your own, while forgetting to announce spends the human's keystrokes on whatever the app makes of them. A rule that protects *someone else* cannot be demand-loaded, because the moment it is needed is the moment before the task has been recognised as the kind that needs it.

That is also why the *closing* recipe is here while the rest went to the skill: getting it wrong destroys the human's data rather than your afternoon, which puts it on this side of the line by the same argument. The test for a recipe is not how detailed it is but who pays when it is forgotten.

**The coordinate rule is here on a different test: how often it is forgotten.** It costs an afternoon rather than anyone's data, so by the rule above it belongs in the skill — where it has been documented the whole time, and where it keeps being read too late. The trigger fires when the arithmetic is written, which is *after* the decision to launch, and a task that presents as "take a screenshot to check this rendered" never reads as driving a GUI at all. Juha, 2026-09-07, after watching it happen again: *"the trigger for the skill isn't obvious enough — we keep running into that offset double-counting every time."* Frequency is its own argument for the always-loaded file.

**Launch with something to look at, given on the command line, so no file dialog has to be driven first.**
`raven-visualizer investigations/cluster-keywords/data/hydrogen-evidence-2026-12-03.pickle` is the standard test dataset, about
12k records (gitignored, so it exists only on the maintainer's machines; it is to be replaced once the dataset
format is upgraded). `raven-xdot-viewer raven/xdot_viewer/testdata/test_callgraph.dot` for the XDot viewer, whose
`testdata/` holds the rest of its test graphs.

**The current Visualizer datasets, for anything that should be measured on more than one corpus** — a
keyworder, a clustering change. Update the list when a newer version of one arrives, and replace the old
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

**A per-message hotkey needs the blue dot on the right message first — press End.** In Librarian the
per-message keys (Ctrl+T, Ctrl+R, Ctrl+U, Ctrl+S) act on *the message the keyboard mark is on*, which is
the bottommost message whose whole button row is on screen. A driven test that scrolls to look at something
and then presses one of these aims it wherever it happens to have stopped, and `End` is the one-key way to
put the mark on the last message. `raven/librarian/README.md` → *Chat message actions* states the rule for
users; this is the operational half.

The failure is silent in a way worth naming, because it looks like a bug in the feature: the key is
delivered, the handler runs, it acts on a message that is off screen or is the *user's* rather than the
AI's, and the visible result is nothing at all. (Live case 2026-08-28: Ctrl+T twice reported as "the trace
will not expand", with the app behaving correctly both times — the mark was on the user message, because
the previous step had scrolled up to read.) So before concluding that a hotkey does not work, check where
the mark is; a screenshot shows it, and costs no focus.

### DPG Pitfalls

**Before editing any DPG code, invoke the `dpg` skill** (`.claude/skills/dpg/`), which indexes the reference by
the question you arrived with and carries the one standing instruction: *measure a DPG claim before writing it
down*. The reference itself is **`dpg-notes.md`** (project root) — read the section the skill routes you to. The full DPG reference: threading model, callback dispatch, `split_frame` mechanics, texture upload ordering, keyboard input / keycode traps, window sizing gotchas, diagnosing background-task races. "DPG code" = anything importing `dearpygui`, the render loop, key/mouse handlers, or texture / `split_frame` work. The pitfalls listed below are an index, not a substitute for the full notes. **When you discover a new DPG gotcha, record it in `dpg-notes.md`** (and add a one-line pointer below if it's pitfall-grade).

1. **DPG threading — push work to background threads aggressively.** Unlike most GUI toolkits, DPG allows all operations from background threads: creating/deleting items, setting values, creating OpenGL textures. Resist the "standard GUI toolkit" instinct to marshal everything to the main thread — doing work on background threads simplifies code and reduces GUI stutter, especially when the heavy lifting is non-Python (C/CUDA) and can release the GIL.
2. **`dpg.split_frame()` — not in the render loop thread.** `split_frame()` waits for the render loop to complete one frame. Safe to call from background threads, DPG event callbacks, and frame callbacks (DPG dispatches these on a separate thread). **Deadlocks** if called from code that runs synchronously in the render loop — i.e. anything in the `while dpg.is_dearpygui_running(): dpg.render_dearpygui_frame()` loop body (e.g. animation frame updaters), or before the render loop starts (startup code). Common use: call from a background thread after creating textures, to ensure DPG processes them before the next render.
   - **The restriction is enforced, not lifted.** Use `raven.common.gui.utils.split_frame(operation=..., required=...)` in preference to the bare `dpg` call wherever the calling thread isn't obvious from two lines of context. It cannot wait in the render loop either — nothing can — but it *detects* that it was called there and reports it instead of hanging: `RuntimeError` when waiting is load-bearing (`required=True`, the default), or a warning and a stale-geometry fallback when the wait only improves the result (`required=False`). The trade is a silent hang for a named failure, not a lifted constraint. One predicate (`guiutils.is_render_thread`) covers both this pitfall and pitfall 4, since startup runs on the main thread too. Rationale and per-site policy in `dpg-notes.md`.
3. **`dpg.set_frame_callback(N, cb)` — one callback per frame number.** Only one callback can be registered for any given frame N. A second `set_frame_callback(N, ...)` silently overwrites the first. If you need multiple actions at the same frame, combine them into a single callback, or use different frame numbers.
4. **Defer startup work that may show error dialogs to a frame callback.** The modal messagebox uses `split_frame`, which deadlocks before the render loop is running. If startup code (e.g. loading a file from a CLI argument) may need to show an error dialog, defer it to `dpg.set_frame_callback(N, ...)` so the render loop is active. This is a standard Raven pattern — see `raven.avatar.settings_editor.app` and `raven.xdot_viewer.app`.
5. **DPG widget IDs must be unique — violating this crashes the process, not raises an exception.** Combined with Python's lazy garbage collection, explicit `dpg.delete_item(...)` does not guarantee the ID is free for reuse: the old widget may still be in DPG's registry for some unbounded time after the delete call. Raven's defensive pattern for any widget that gets dynamically recreated (tooltip groups, info-panel content, per-entry groups, etc.) is **version-counted tags**: every rebuild increments a monotonic counter, and every tag created during that rebuild embeds the counter (e.g. `f"cluster_{cid}_item_{data_idx}_annotation_title_build{build_number}"`). Even if the old widgets aren't collected yet, the new tags won't collide. The counter increments on *every* build attempt, including cancelled ones, so a cancelled build's partial widgets can't collide with the next build either. For the top-level "current vs. previous" swap (where the slot itself has a stable identity), track the current widget *ID* in a module-level Python variable rather than relying on an alias rebind — `dpg.set_item_alias(new_item, existing_alias)` does not reliably rebind after the aliased item is deleted.
6. **When rebinding an alias across a swap, delete the old item by widget ID, not by alias string.** The working pattern is: hold the current widget ID in a Python variable, call `dpg.delete_item(old_id)`, then `dpg.set_item_alias(new_id, alias_str)`. Calling `dpg.delete_item(alias_str)` instead appears to leave the alias→id mapping partially dirty, so the subsequent `set_item_alias` lands in an inconsistent state and later lookups by that alias return `0` (→ `configure_item(0, ...)` raises `SystemError: Item not found: 0`). This is observable even on DPG versions that fixed the older manual-alias-cleanup bug (hoffstadt/DearPyGui#1350). See `raven.visualizer.info_panel`'s content swap (app.py `_update_info_panel`) and `raven.visualizer.annotation`'s `_current_group` handling for the working pattern.
7. **Focus is not the caret, and `focus_item` cannot focus a child window.** ImGui auto-focuses the first navigable item of a window, so a text field reports `is_item_focused` True within a few frames of startup with nobody having touched it — a global hotkey handler gated on that silently swallows every key it delegates to the field. Gate on `dpg.is_item_active` instead, which is True only while the field owns the caret.
   - **Except for the chord that *commits the edit*, which needs `is_item_focused`.** Committing deactivates the field, so a handler gated on `is_item_active` can never fire — by the time it runs the state it tests is already cleared, and the hotkey dies silently. Which chord commits varies: bare Enter on a *single-line* `InputText`, and **Ctrl+Enter on a multiline one** (bare Enter there inserts a newline and leaves the field active). So `raven-visualizer` (single-line search) and `raven-librarian` (multiline composer, Ctrl+Enter to send) legitimately gate their send handlers on `is_item_focused` while both gate their bare-key branches on `is_item_active`. Ask which kind a chord is rather than reasoning from the field's kind; both variants shipped broken and were caught only in live testing.
   - Separately, `dpg.focus_item` on a *child window* does not focus it: focus lands on the enclosing window's first navigable item and is **activated**, so "park focus on the scroll panel" hands the caret to the composer instead. Park on a real widget; a focused button is safe (DPG leaves ImGui's keyboard-nav activation off, so it ignores Space/Enter). A child window is not unfocusable in general — a *click* focuses one; it is `focus_item` that has no working spelling for it.

   See `dpg-notes.md` "Keyboard input", and `investigations/dpg-focus/` for the probes.
8. **Keyboard input has two non-obvious traps.** (a) *Stale key constants*: some `dpg.mvKey_*` values are pre-2.0 codes that no longer match what a handler receives in `app_data` — Page Up arrives as `517` not `mvKey_Prior` (266), Page Down `518` not `mvKey_Next` (267), plus LWin/RWin and Quote/Colon/Plus/Tilde. Comparing against the constant silently never matches; compare against the literal code. (b) *Same-frame dispatch is by keycode, not press order*: a keyless key-press handler fires once per key pressed that frame in ascending keycode order, so two near-simultaneous keys — where one handler mutates state another reads — interact as if the lower-keycode key came first (e.g. cherrypick's fast `C`+`Right` tagged the *next* image until navigation was deferred a frame). See `dpg-notes.md` "Keyboard input"; full table + reproduction in `briefs/reference/dpg-keycodes.md`.
9. **Writing `dpg.create_context()` is the trigger to stop and check — the token, because the tasks that reach it never present as DPG work.** "Give this test its own context" reads as test plumbing. The measured hazard is recreation *once real widgets have rendered*: two contexts per process with a `FileDialog` built in each died with `SIGSEGV` in **3/8 to 8/8 of runs**, nondeterministically, mechanism unidentified — and the cost is not ordering-dependent, so run early such a test takes down the next context created anywhere in the process (including unmapped ones, in an unrelated module) and run late it dies in its own `setup_dearpygui`. What keeps the default suite clear is that it never renders a frame; about half its DPG modules do hold a *function*-scoped context and are green. So the rule is not "one context per process" but: **a module takes its context from its own fixture, and nothing creates a second one beside it.** Anything that maps a viewport and renders shares the session-scoped `mapped_gui_context` in the root `conftest.py`; `test_filedrop.py`'s lifecycle tests are skipped whenever a shared-context test is collected, because they cannot coexist with one. A green run proves nothing either way, the crash being nondeterministic and landing elsewhere. **And check what the context was for**: reaching for one to escape a tag collision is the common false lead, where version-counted tags (pitfall 5) or simply not colliding is the real fix. `dpg-notes.md` → "Context recreation is not reliably safe once real widgets have rendered" has the measurements, and the eleven days the `--run-gui` group spent broken by one function-scoped mapped fixture.

### Interface design

**When designing or changing a GUI, check it against `raven-style-guide.md` → *Interface design***: Nielsen's
heuristics and Shneiderman's golden rules, each mapped to what Raven already does, with the open ones marked. The
trigger is proposing a control, a layout or a behaviour, which is earlier than any code. Two of its rules have come
up as corrections in live testing (2026-11-16 and 2026-11-20): a control that cannot act is disabled rather than
hidden, so nothing jumps; and undoing one setting must never mean resetting everything and redoing the rest from
memory.

### Help cards

**Before editing any `hotkey_info`, `HelpWindow` call or card prose, invoke the `helpcard` skill**
(`.claude/skills/helpcard/`), which indexes the reference by the question you arrived with. The reference
itself is **`raven-style-guide.md` → *User-facing text*** — a card's rules are rules about user-facing
prose, and that is the file a person reads.

One instruction is repeated here because it cannot be recovered by being careful, and because the moment it
is needed comes before a skill would load: **a card cannot be checked by reading its source.** Whether a
cell wraps depends on column widths the table computes at run time, and a card has no scrollbar, so
anything past the bottom edge is cut off in silence. Raven-cherrypick's card omitted its own `F1` row for
as long as it existed, and every reading of the source said otherwise. Launch it and look.

### Hotkeys: one meaning per key, per set of scopes that can be on screen together

A collision between two scopes is a defect by default, and the exception is narrow.

- **Two non-modal windows that can be displayed simultaneously must not share a mapping.** The handler is a
  priority chain, so whichever branch is tested first wins and the other's key is silently dead — the user
  presses it, something else happens or nothing does, and the window they were looking at is not the one
  that answered. A modal is exempt: it owns the keyboard, so it may bind anything.
- **The exception is a key whose conventional meaning both scopes share.** `Ctrl+S` for save is the standing
  example: a reader reaching for it expects saving and does not care which thing gets saved, so the same
  key doing "save what is in front of me" in several places reads as one verb rather than as a collision.
  `Ctrl+O` for open is the same argument one step weaker, the object being less obvious than the verb.
- **A non-modal window wants a hotkey that closes it, and preferably the one that opened it.** `Esc` is
  ambiguous while several things are open, where a toggle is not: `F10` for the Visualizer's word cloud and
  `Ctrl+I` for its importer both close what they opened, which is the shape to copy.

**How to dispatch, which is the part that makes the exception safe.** Each non-modal window exposes
`handle_key(key, ctrl_pressed, shift_pressed) -> bool` in *its own module*, beside what the keys do, and
reports whether it acted. The app then offers the key to every open one, **focused first**, and stops at
the first that takes it. Three properties follow, and each is a defect that has actually occurred:

- **Every open window is asked**, so a key one of them does not bind reaches whoever does. Testing
  visibility in an `elif` chain gives the whole keyboard to whichever branch is written first.
- **The focused one is asked first**, so a shared key goes to the window the reader is looking at.
  `is_item_focused` answers for a top-level window, and clicking one is what sets it (measured 2026-09-08).
- **A window that declines must not act**, since another is about to be offered the same key. That is worth
  a test of its own; the two in `raven/visualizer/tests/` are the pattern.

Visible-but-unfocused windows are still asked, after the focused one: a window just opened may not have
taken focus yet, and its keys should work from the moment it is on screen. Raven-librarian reaches the same
place from the other end — its non-modal panes answer `has_keyboard()` before `handle_key()`.

**The rest of the constellation was audited on 2026-09-08 and needs nothing**, which is worth recording so
the sweep is not repeated: the Visualizer was the only app with two non-modal key-binding windows able to
be on screen together. Librarian already asks the right question — its non-modal panes answer
`has_keyboard()` before `handle_key()`, and focus is exclusive, so its `elif` chain is sound. Every other
app has one main window, and the other windows in the constellation are either modal (the cleanup dialog,
the help card) or bind no keys (the annotation tooltip, the jump-to-latest overlay).

**The live instance this came from** (fixed 2026-09-08): the Visualizer's word cloud and importer windows
are both non-modal, neither hides the other, and the word cloud was tested first — so with both open, the
importer's `Ctrl+S`, `Ctrl+O` and `Ctrl+Enter` were shadowed. Note also that a cross-*app* collision is a different and
milder thing: `Ctrl+S` is save in the Visualizer and speak in Librarian, which holds only because Librarian
has nothing to save, its datastore being autosaved. That is a deliberate vacancy rather than an oversight,
and it ends the day Librarian grows something saveable.

### A debug overlay reports on the thing it is drawn on

Not on the app. The avatar's counter says what the avatar's video is doing; the chat graph's says what the
graph costs to rebuild and draw.

**And do not duplicate what DPG's own Metrics window already shows** — it is on the same `Ctrl+Shift+M` for
exactly that reason, so a second reading of the same quantity is a second answer that will eventually
disagree with the first. What it carries, looked at 2026-09-08 on DPG 2.3.1: the DearPyGui and ImGui
versions; application average ms/frame with the FPS; vertex, index and triangle counts; the number of
active and visible windows; and two plots over a settable history window — frame and presentation time
against 60/30/low-FPS bands, and a breakdown of input routing, rendering and tool rendering. Plus an Input
tab. The list is DPG's, so look rather than trust this paragraph if the answer matters.

The practical test when choosing what to show: **would this number differ if the overlay were on a
different view?** If not, it is the app's rather than this view's, and is where Metrics would look.

`Ctrl+Shift+M` is therefore one state — *show me the numbers* — rather than a toggle per overlay: it turns
on whatever is relevant to what is currently on screen.

## Architecture

### Server/Client Split
All ML inference in `raven/server/modules/` when Server is running:
- `tts.py` - Kokoro TTS with phoneme timestamps (needed for lipsync)
- `stt.py` - Whisper speech recognition
- `embeddings.py` - Sentence embeddings (currently snowflake-arctic; Nomic-embed-text v1.5 + vision v1.5 migration pending, bundled with Visualizer importer rework)
- `translate.py` - Neural machine translation
- `classify.py` - Sentiment/emotion classification, to control avatar's facial expression
- `sanitize.py` - Text cleanup (dehyphenation etc.)
- `natlang.py` - spaCy NLP analysis
- `websearch.py` - Web search tool for LLM
- `avatar.py`, `avatarutil.py`, `imagefx.py` - Avatar rendering pipeline

Client apps call Server via `raven/client/api.py`. Server can run on a different machine (trusted network only — no encryption). When Server isn't running, Visualizer's importer uses the `MaybeRemoteService` pattern to load models in-process, making the Visualizer deployable standalone.

**Server and client are version-matched, so the HTTP API between them is internal** (maintainer, 2026-09-29). A change to an endpoint changes both ends in the same commit — the server handler, `raven.client.api`, and the callers — with no compatibility shim for an older peer, and a client may read a new field strictly rather than defaulting it. The README tells users running the two on separate machines to install the same version on both.

- **What does need migrating between versions is user data.** Librarian's chat datastore has a migrator at two levels (`chattree.PersistentForest._upgrade` for the file format, `chatutil.upgrade_datastore` for payloads), and its app state renames and retires flags through `appstate._RENAMED_FLAGS` / `_RETIRED_FLAGS`. A change to what is stored needs a step there; a change to what is sent needs none.
  - **Visualizer's datasets have no migrator.** They are pickles, which are not portable across Python or app versions — the prototype's first choice, never revisited — and the format is due a redesign (`TODO.md`, "Data file format").
- **The exception is the SillyTavern-compatible endpoints** (`raven/server/README.md` → *SillyTavern compatibility*), whose shape is SillyTavern's rather than ours. They are effectively frozen: SillyTavern-Extras, which they stand in for, has been retired.

### The Raven Way: three-layer module organization for ML-bearing subsystems

Each subsystem that has both a local (in-process) and remote (HTTP) mode follows the same three-layer pattern:

1. **`raven.common.<subsystem>`** — the actual implementation, pure library code, runs on whichever machine calls it. Framed as "explicit local mode", but the framing is incidental: this is where the work happens regardless of which process is doing it.
2. **`raven.server.modules.<subsystem>`** — the server-side subsystem module, delegating to `raven.common.<subsystem>`. Defines request handlers but not the routes themselves — routes and Flask plumbing live in `raven.server.app`, which wires each `modules.<subsystem>` handler onto its `/api/<subsystem>/...` URL. On the server, "local" means "server-side" — the server loads the same common-layer module the client would have loaded.
3. **`raven.client.api.<subsystem>`** — explicit remote mode. Client functions that make HTTP calls to the server. Mirrors the server's API surface one-for-one. In practice most subsystems are *inlined* directly into `raven.client.api` (they're small — a handful of request-sending functions). Only `tts` got large enough to warrant its own `raven.client.tts` module, re-exported through `raven.client.api`. Whether we should split the others out for symmetry with `raven.server.modules.*` is an open design question; inlined is the current reality.
4. **`raven.client.mayberemote.<Subsystem>`** — transparent remote/local mode. A class per subsystem; in remote mode it delegates to `raven.client.api.*`, in local mode it delegates to `raven.common.<subsystem>.*`. Callers don't need to know which mode is active.

Concrete example — `speech.tts`:

| Layer | Module | Role |
|---|---|---|
| Common (impl) | `raven.common.audio.speech.tts` | `prepare` / `prepare_cached` (TTSResult), `prepare_encoded_cached` (EncodedTTSResult); `encode`, `decode`, `synthesize`, `finalize_metadata` |
| Server module | `raven.server.modules.tts` | request handlers; uses common `synthesize_iter`, `audio_codec.encode` |
| Server app | `raven.server.app` | registers `/api/tts/...` routes onto the handlers |
| Client remote | `raven.client.tts`, re-exported via `raven.client.api` | `tts_prepare` / `tts_prepare_cached` (EncodedTTSResult), `tts_prepare_decoded_cached` (TTSResult), `tts_list_voices`, `tts_speak`, … → HTTP |
| Client mayberemote | `raven.client.mayberemote.TTS` | pure 2×2 dispatch, no cache state of its own; delegates to the cached bottom functions per (location, shape) |

**Caching strategy** (used if a subsystem needs it — currently only `tts`; other subsystems like `nlp`, `stt`, `embeddings` don't cache because their inputs are essentially never repeated in a session). When a subsystem has two natural output shapes (e.g. raw vs. encoded for TTS), caching lives in the bottom layers, not in mayberemote. Each of `common` and `client.remote` exposes:

- The "natural" cached shape for that side — `TTSResult` in common (local synthesizes float natively), `EncodedTTSResult` in client.remote (server returns encoded over the wire).
- The other shape, composed on top via `encode` / `decode`, also cached.

Mayberemote's `synthesize(format=...)` is then pure 2×2 dispatch — it picks one of the four cached bottom functions by `(location, shape)`. No cache state in the mayberemote class itself. This keeps the cache next to the engine (natural single-source-of-truth) while still giving the mayberemote caller the same "call it twice, second one is free" guarantee regardless of mode.

Same shape applies to `nlp` (`nlptools` ↔ `natlang`), `stt`, `embeddings`, `sanitize`, etc. — cross-check `raven.client.mayberemote` for the current set.

**Implications:**
- New ML work goes in `raven.common.<subsystem>` first. The server module and mayberemote wrapper come after and are thin shims.
- Playback / audio output stays in `raven.client.*` even when synthesis is local — the user is on the client machine, audio hardware is local by definition.
- `raven.client.tts.tts_prepare` and friends are **not** obsolete when `MaybeRemote.TTS` exists. They remain the explicit-remote path, used by `MaybeRemote` itself and by any app that wants to force remote mode.
- Data conversion at the boundary: in-process uses dataclasses (`TTSResult`, `WordTiming`), HTTP wire uses JSON-friendly dicts. Converter functions (`decode`/`encode`, `finalize_metadata`) live in the common layer — neither "local" nor "remote", they're shape conversions.
- Engine-agnostic data shapes live in their own module, separate from the engine wrapper. For TTS, `WordTiming`, `TTSSegment`, `TTSResult`, `EncodedTTSResult` are in `raven.common.audio.speech.datatypes`; only `TTSPipeline` (which holds a `kokoro.KPipeline`) stays in `raven.common.audio.speech.tts`. This lets consumers that only need the shapes (e.g. `lipsync`) import them without dragging in Kokoro/PyAV/huggingface_hub.

### Common Subsystems
- `raven/common/video/` - Postprocessor, upscaler (PyTorch Anime4K), cel compositor
- `raven/common/image/` - Codec, Lanczos resampling, thumbnails, and `colorspace` (RGB/YUV, luminance, sRGB↔linear on tensors)
- `raven/common/color.py` - Operations on a single colour value, stdlib only: parsing, mixing, luminance and contrast, HLS adjustments. `image.colorspace` takes its constants from here; keep it free of Torch, so a config can build its colours without importing it
- `raven/common/audio/` - Player, recorder, codec (PyAV streaming)
- `raven/common/gui/` - Custom DearPyGui widgets and the shared GUI vocabulary. Widgets: VU meter, messagebox, self-sizing tooltip (`tooltip.Tooltip` — for a caption whose text *changes* after it is built; one written once and never touched wants `dpg.add_tooltip`, and inside a modal that is the only option that works), thumbnail grid and table cursor (one keyboard cursor, two views), help card, status pill (`pill.Pill`: an icon and a clickable label, coloured *ok*, *alert* or *notice*), xdot canvas. Frameworks and vocabulary: the GUI animation framework, `filedrop` (OS file drag-and-drop, installed with one call per app), `keyboardmark` (the colour and pulse that say where the keyboard is, so every widget drawing that mark agrees), `layout_math`, `fontsetup`. `api-inventory raven/common/gui/` is the current list; this one is a sample.

**"Every app does X" belongs in `raven/common/gui/`, as a component each app opts into with one call.** Not
a base class to inherit and not a copy per app: `filedrop.install(...)` in all six GUI apps and
`ThumbnailGrid` under Cherrypick's `TriageGrid` are the worked examples, and the planned `--qr` overlay
follows them. Extension is by subclass hooks or callbacks, and *policy stays with the app* — the grid takes
a list of visible indices and knows nothing about what admitted them, which is what lets both a triage tool
and a file dialog drive it.

Two things this buys, both observed rather than predicted: **one fix serves every consumer** (the grid's
windowing problem is now one bug in one place), and **the second consumer finds the API gaps the first one
hid** — wiring the grid into a second app surfaced three missing pieces in `raven.common.gui.animation`
within an hour, none of them grid-specific.

**The bar tracks how deep the code sits, not which package it is in.** `raven/common/` is the clearest
case, but the lower layers inside an app package are held to it too — Librarian's `chattree` and `hybridir`
are the worked examples. These are the parts worth reusing even if Raven itself turns out to have been the
wrong idea, so they are written to outlive it.

An awkward shape down there is not paid once. It is paid by every future caller, possibly in another
project and possibly years from now, and by the time anyone minds it is load-bearing and expensive to move.
An app can carry an oddity that its own code works around; a foundation cannot, because the workaround has
to be written again at each call site by someone who no longer remembers why.

So things that are ordinarily fine to defer are worth settling here while the code is in front of you: an
asymmetry between two paths through the same class, a parameter that means two things, a documented
contract one branch honours and another does not. The test is not whether it bites today — no live caller
may reach it — but whether a caller arriving later would have to learn the exception before they could use
the thing.

**App-level code is judged differently, and that is not a grudging allowance.** For the frontends, GUI code
especially, the criteria are that it works and that it stays reasonably maintainable. Holding a DPG
callback to the foundation's bar spends review on the wrong thing: it has one consumer, it is greppable,
and it can be rewritten the day the app changes shape.

### Vendored / adopted dependencies (`raven/vendor/`)

**`raven/vendor/` is *adopted* code — effectively ours to fix and extend, not pristine upstream snapshots.**
Each of these has already diverged from upstream with Raven-specific robustifications and features (see notes
below). So when you hit a bug *in* vendored code, fix it like any other Raven code (with the usual care for a
foreign-API layer — match the wrapped library's conventions). We may upstream a given change later, or not;
either way, treat the in-tree copy as the source of truth. Don't reach for "it's vendored, leave it alone."

- `tha3/` - Talking Head Anime 3 neural network (avatar animation). Switched `no_grad` → `inference_mode` in the
  hot paths for a few-percent speedup.
- `DearPyGui_Markdown/` - MD renderer, substantially robustified for Raven's background-threaded rendering
  (most call sites guarded with `guiutils.nonexistent_ok` / `does_item_exist` against DPG's lazy GC). Its two
  persistent worker threads call DPG, so they are stopped and joined at app exit by `dpg_markdown.shutdown()`,
  which `guiutils.teardown()` calls as the last step of `guiutils.shutdown`.
- `file_dialog/` - File dialog, extended (sortable, animated OK button, click twice when overwriting).
- `anime4k/` - PyTorch port of Anime4K upscaler (extracts kernels from GLSL), slightly cleaned up.
- `kokoro_fastapi/` - Streaming audio writer for TTS over network.
- `IconsFontAwesome6.py` - Icon font codepoint table. Not the newest FontAwesome release, but **in sync with
  the fonts we ship**: measured 2026-07-30, every glyph in `fa-solid-900.ttf` has a constant and vice versa,
  so regenerating the header alone would gain nothing. Updating means new webfonts *and* a header
  regenerated from the matching `icons.yml`, as one change.

## Code Style
All new and modified code must follow `raven-style-guide.md` (in the project root). **Read the full guide before implementing a new app.** The summary below covers the most commonly needed conventions.

- Impure functional, Lispy (closures, `unpythonic` patterns)
- `unpythonic` pure-Python features are fair game. Currently used: `env` (namespace), `Timer` (benchmarking), `@call` (scoping), `box`/`unbox`, `sym`, `dyn`. Other features welcome where they improve clarity. **Do not** use the macro layer (`unpythonic.syntax`) or features that primarily serve as macro backends (e.g. `let` bindings — these exist mainly as a code-generation target for the macros. They *are* usable by hand, since the machinery runs on `env`, but clumsily: the body has to be a callable taking an `env` parameter, so the bindings read as `env.x` rather than as plain names).
- OOP where appropriate (GUI components, stateful objects)
- Config via Python modules (`config.py` files, not YAML/JSON)
- **Writing a TOML file: `raven.common.utils.toml_string` quotes the strings.** The standard library reads TOML
  (`tomllib`) and has no writer, so a file a tool writes for a person to read back — scopebib's `run.toml`,
  `deduplicate`'s `<output>_run.toml` — is assembled by hand, and the quoting is the part that goes wrong.
  Reach for it rather than for a new dependency or a second hand-rolled escape.
- Type hints on all new and modified functions (public and internal). Existing untyped code can be left as-is unless you're already editing it. Use the modern spelling — `X | None` (not `Optional[X]`), `list[X]`/`dict[K, V]` (not `typing.List`/`Dict`); the codebase is mid-migration. Full guidance in `raven-style-guide.md` under "Type hints".
- `__all__`: all public symbols must be listed in `__all__` (PEP 8). Whether locally defined or re-exported, doesn't matter. This allows star-importing a module in a REPL to bring in its public API only.
- Imports: prefer `import module` + `module.func()` (dotted style) over `from module import func`. Makes it clear at the call site where a function comes from. For modules with ambiguous names, use an alias: `from ..common.gui import utils as guiutils`, `from ..server import config as server_config`.
- Naming: don't repeat the module name in function names. With dotted imports, `lanczos.resize()` reads better than `lanczos.lanczos_resize()`. The module provides the namespace.
- Docstrings: use raw backtick names (`` `func_name` ``), not RST cross-reference markup (`:meth:`, `:func:`). The codebase is read as raw code, not via Sphinx. Single space after sentence-ending period (European convention), not double.
- Log messages: prefix with the function name (or `ClassName.method_name` for methods), e.g. ``logger.warning("TriageManager.scan: ...")``. Python's logging already shows the module name, but not the function/method name.
  - Background tasks: include the instance name — ``logger.info(f"speak_task: instance {task_env.task_name}: message")``. This groups log output from the same task instance when multiple run concurrently.
  - Classes with multiple instances: include instance identification — a natural name attribute (e.g. ``instance '{self.base_dir.name}'``) or ``instance 0x{id(self):x}`` as fallback. Not needed for obvious singletons (e.g. GUI app classes).
  - Exceptions: use ``{type(exc)}: {exc}`` in log messages, not bare ``{exc}``. The type name is cheap insurance against uninformative `str()` output.
- Timers: use the right clock for the job. ``time.perf_counter()``/``perf_counter_ns()`` for benchmarks (highest resolution, monotonic). ``time.monotonic()``/``monotonic_ns()`` for elapsed time in app code (animation, polling, timeouts — immune to NTP adjustments). ``time.time()``/``time_ns()`` only for wall-clock timestamps that need epoch identity (chat message timestamps, persistent records).
- License DRY: the project-level `LICENSE.md` is the single source of truth (2-clause BSD). Don't repeat the license in individual module docstrings unless a module has a *different* license from the project default (e.g. AGPL for Server and Avatar pose editor).
  - **The second reason a module carries the line is an invitation, not a disambiguation.** "This module is licensed under the 2-clause BSD license, to facilitate integration anywhere" says *lift this if it is useful to you* — the same move that got the BSD network stack adopted everywhere. So it belongs on the pieces that are worth taking on their own (`common/gui/utils`, `common/gui/tooltip`), independently of whether anything about the license was unclear. The distinction the licenses draw is worth keeping in view when choosing: the GPL family keeps *code* free, BSD keeps *people* free to do what they like with it.
- Blank lines in code are paragraph breaks — insert when the topic changes, not mechanically (e.g. not "always before `return`").
- **User-facing text is grammatical English, articles included** — *"Start a new chat"*, not *"Start new chat"*. Instrument-panel terseness is a concession that buys horizontal space, so spend it only where space is actually short. A UI element's own *name* (the *Thinking* / *Internet* / *Documents* toggles) is exempt: that is what the control is called. Full rules, including what a help-card row owes a reader who meets it before the prose, in `raven-style-guide.md` under "User-facing text".
- Properties: define as `def get_x(...) ... def set_x(...) ... x = property(fget=..., fset=..., doc=...)` instead of the `@property`/`@x.setter` decorator syntax.
- **Super init fires first.** A subclass `__init__` calls `super().__init__(...)` before doing anything of its own. The base is then free to declare every attribute it owns — including the ones a subclass will fill in — because nothing a subclass wrote can be sitting there yet.
  - **The failure this prevents is silent.** A subclass that assigns before the super call has that assignment overwritten by the base's own declaration, and nothing reports it: the attribute simply holds the base's default afterwards. What surfaces is whatever reads it next, somewhere else — a lookup for `None`, a render of nothing. (Live case 2026-08-27: `DPGStreamingChatMessage` set `node_id` before the super call and then asked the datastore for the payload of node `None`.)
- DPG string tags: any line that mentions a DPG string tag must carry a ``# tag`` comment (for greppability across the codebase). The only exception is a line that already passes ``tag=...`` as a keyword argument — the word "tag" is right there in the parameter name, so the comment would be redundant. This applies to any API that takes a DPG tag/alias: ``dpg.add_*``, ``dpg.hide_item``, ``dpg.show_item``, ``dpg.set_value``, ``dpg.set_item_pos``, ``dpg.get_item_rect_size``, ``dpg.does_item_exist``, ``guiutils.wait_for_resize``, etc. If the line already has a trailing comment, keep both: ``dpg.show_item("foo_window")  # tag  # existing note``.
- **As little global state as possible — except for appstate-category things** (Juha, 2026-09-22). Application state is the exception and a real one: the Visualizer keeps `dataset`, `selection_data_idxs_box` and the rest at module level on purpose, and its `CLAUDE.md` says so. What the rule is against is *incidental* globals — a shared component reaching for a module-level handle because plumbing a parameter through its callers looked tedious.
  - **So a shared component takes what it needs as a parameter**, even where the thing is process-global in fact. `helpcard.HelpWindow` takes `themes_and_fonts`; so does `FileDialog`, across sixteen call sites, rather than reading fonts `bootup` could have left somewhere. DPG really does have one font registry per process, so a module-level handle would have been *correct* and is still the wrong shape: it hides a dependency that a signature states.
  - The failure this prevents is not a wrong answer but an unanswerable question — with a global, "what does this widget need in order to work?" has no answer short of reading its body, and every future shared widget inherits the same shortcut.

- **Changing Raven's own library code is fine when it yields a better design.** `raven.common.*` and friends are first-party: if a caller needs a shape the library does not offer, prefer improving the library over working around it at the call site. Much of the caution that would apply in a corporate multi-team setting — freeze the interface, add an adapter, coordinate with owners — has no counterpart here; this is a solo-maintained project, and every consumer is in the same tree and greppable. The vendored-code note below says the same thing about `raven/vendor/`, and first-party code is the easier case, not the harder one. Not a licence to churn: the test is whether the design comes out cleaner, not whether the change is possible.
- Contract-style preconditions/postconditions would be useful, but mostly not implemented yet

## Key Patterns

### DearPyGui App Structure
See `dpg-notes.md` "Raven DPG app structure" section for layout patterns, startup sequence, background work, thread safety, DPG item management, and texture handling.

**An `app.py` is an OS entry point, not a library module.** Most are wiring skeletons: parse the command line, build the GUI, instantiate the objects, run the DPG render loop (the manual `while dpg.is_dearpygui_running()` form, so the animator can be ticked). Anything that would be worth calling from elsewhere — or worth testing — belongs in another module, beside the thing it operates on.

**Build the parser and call `parse_args` above the heavy imports**, in any entry point, GUI or CLI. `--help`
and a rejected option both exit from inside `parse_args`, so everything imported above them is time spent
to print a usage message — and a mistyped command line is the commonest reason anyone asks for one.

- **Every GUI app does this, and four of them had no choice.** Where the module body *is* the program, a
  parser placed below the imports would build the whole GUI before printing its help. The three with a
  real `main()` are not forced and do it anyway.
- **The CLI tools are where nothing enforces it**: measured 2026-09-23, three of them took 8.5–9.3 s to
  answer `--help`, against a median of 0.40 s across all 26 console scripts and 0.05–0.08 s for the GUI
  apps, because they imported `..client.api` and friends at module scope and parsed inside `main()`.
  - **All three now import those after parsing** (2026-09-30), and the config modules they read their help
    defaults from no longer import torch: the dtypes are named, and the colours come from the stdlib-only
    `raven.common.color`.
  - `raven-pdf2bib`'s library uses its heavy modules throughout, so its parser moved out instead, to
    `raven.papers.pdf2bib_cli`, the shape `raven.visualizer.importer_cli` already had.
- Where a tool genuinely needs a heavy import to *build* its parser — a default read from config — import
  that one lazily inside the function that needs it, as `librarian.gguftokenizer` does.

Two consequences worth stating, because both were learned the expensive way:

- **Behaviour that lands in `app.py` is untested behaviour.** Importing a Raven `app.py` **runs that app** — there is no `main()` and no `__main__` guard, so the module body *is* the program: it parses the command line, builds the GUI and enters the render loop, all at import time. Failing on pytest's own argv is only the first thing that goes wrong, and feeding it a plausible argv would get further into starting an app rather than closer to a test. That is a fine property for an entry point and a fatal one for anything else: a function put there cannot be exercised at all. `raven.cherrypick.preload.donate_outgoing_image` lives where it does for this reason.
  - **Whether they should have a `main()` is a separate question, and DPG argues against it twice** (Juha, 2026-09-10). Noted so the next reader meets the obstacles rather than proposing the wrapper as an obvious win.
    - **Module scope is doing work during GUI setup**: it is where the widget references are kept, and the callbacks that later use them are at module scope too. Move the setup into a function and those become locals, so every callback needs `global` or a closure over them — a restructuring rather than a wrapper.
    - **And a `main()` would advertise a re-entrancy a DPG app cannot have.** Call it twice and setup rebuilds widgets under tags that already exist, which is pitfall 5 — a duplicate tag **takes the process down** rather than raising, so the mistake costs a crash with no traceback rather than an error anyone can read. A module body cannot be run twice by accident, the import machinery running it once and caching it, so the current shape makes the error unavailable rather than merely unlikely.
    - Neither is what the rule above rests on: even with a `main()`, an entry module is where the wiring goes, and wiring is not what wants testing.
  - **What is left is reading the source**, which is enough for anything that is syntax rather than behaviour — that a handler is registered, that every registered callback makes some call. `raven/visualizer/tests/test_app_throttle.py` is the worked example, and it catches what an import could not: a handler added later is visible to the parse whether or not anything calls it.
- **App-level state that mirrors a component's state will drift.** A module-level "the current image is N" tracked beside the widget that holds it is correct only while the app is the sole writer, and it fails silently the moment anything else drives that widget. Ask the component instead, or give it the datum to carry (`ImageView.image_key` is the worked example). The corruption this produced outlived the session that caused it, and gave no sign of itself anywhere near where it happened.

### Device selection: a supported platform needs no configuration

**The level of support Raven aims at, across platforms, is "no config change needed"** (Juha,
2026-09-20). A user on a supported machine installs and runs; they do not first have to find out what
their accelerator is called and write it into a config file.

`common.deviceinfo` is where that promise is kept. The configs ship `device_string: "gpu"`, an alias
rather than a device, and `_autodetect_gpu` probes `_GPU_BACKENDS` in order — CUDA (which is also how
ROCm presents), MPS, XPU, Vulkan — takes the single match, and logs which one it resolved to. An
explicit `"cuda:0"` or `"mps"` remains available for pinning; it is not the path anyone is expected to
take.

- **So adding a backend means adding a probe, not documenting a setting.** A new accelerator that
  works only once the user edits a config has not been supported, it has been accommodated. The
  three-line `_GPU_BACKENDS` entry is the whole of the work, and the `hasattr` gate before each
  `is_available()` is what lets a probe name a namespace a given build may not have.
- **Multiple live backends raise rather than guess**, which is the one place the promise is
  deliberately not kept: two GPU vendors active at once (NVIDIA plus Intel Arc, say) is rare enough
  that picking silently would be worse than asking. The error names the candidates.
- **Apple Silicon is a supported target with a real user**, and it is the case that shows the promise
  working: no CUDA exists there, PyPI's macOS wheels carry MPS, and `"gpu"` finds it unaided. The
  install-side half — removing the `pytorch-gpu` source, which has no macOS wheels because there is
  nothing for them to be — is in the README under *Install on an Apple Silicon Mac*.

### Avatar Lipsync
TTS (Kokoro) provides timestamped phonemes → mapped to mouth morphs → THA3 animator. Audio playback occurs on the client side.
This coupling limits TTS engine choices (most don't expose timestamped phoneme data).

## Current State

### Well-structured (target style)
- `raven/librarian/` - Clean module separation (~34k lines across 29 modules, measured 2026-10-05). Note it has outgrown the per-module guideline below in several places — `app.py` is ~4.0k lines, `chat_controller.py` ~3.0k and `chatmessage.py` ~2.5k — without losing the layering, which is the property that made it the target style. Size is a smell here, not a verdict, and the largest of them is tolerated rather than endorsed; see the guideline below. See `raven/librarian/CLAUDE.md` for the layer map.

### Needs refactoring

Target ~700 lines per module as a guideline, not a hard limit — some modules can be longer when appropriate (e.g. lots of simple related code).

**The number came from the macro projects, and it does not transfer unchanged.** In `mcpyrate` and
`unpythonic`, 700 lines is plenty because the lines are Kolmogorov-hard, and a longer module really is a
sign that something wants splitting. So a module over the guideline is a prompt to look, not a finding:
ask whether the *layering* has gone, which is the property that made `raven/librarian/` the target style,
rather than whether the line count has.

**Two things stop that becoming "big is fine here".** First, watch the units — this codebase is ~40%
docstrings and comments, so a total line count roughly doubles the SLOC, and the figures we quote are
usually totals. `chat_controller.py` was 5090 lines and **2046 SLOC** on 2026-08-29; `raven/papers/deduplicate.py` is 1225
and 556. Second, density does not predict the right size either: the tempting story is that Raven is the
prose-heavy opposite of the macro projects, and *most of `chat_controller.py` looks Kolmogorov-hard*
(Juha, 2026-08-29). Raven has both kinds.

**`chat_controller.py` is tolerated rather than endorsed** — "tolerated for now until we figure out a
better solution, if ever" (Juha, 2026-08-29). Its layers hold, which is why it had not been split, but that
was an open acknowledgement that nobody had a decomposition worth the disruption. One turned up on
2026-10-05, after it had grown past 5.4k: the message classes, which reach the view and controller only
through attributes, moved out to `chatmessage.py`. Do not cite either size as licence for the next large
module. `raven/papers/deduplicate.py`, by contrast, is genuinely settled: 556 SLOC sits
inside the guideline, and splitting it would move prose around rather than simplify anything (Juha,
2026-08-28, settling exactly that question about the deduplicator).

- `raven/visualizer/app.py` - ~1.9k lines, 1204 SLOC. The split into `info_panel`, `selection`, `plotter`, `annotation`, `word_cloud`, `entry_renderer` and `app_state` has landed, and it was a real rescue: at 4.4k this was a god object, which nobody is pretending it was fine to be. What remains is *mostly* fine — still half again over the guideline, but ordinary size rather than a god object. See `raven/visualizer/CLAUDE.md` for the module map.
- `raven/visualizer/info_panel.py` - ~1.5k lines, 828 SLOC, the largest of the extracted modules; marginal against the guideline and the next split candidate, but not urgent.
- `raven/visualizer/importer.py` - ~1.3k lines, 595 SLOC — inside the guideline. Pipeline architecture; could still benefit from stage separation, but on structure rather than size.

### Test coverage

105 test modules as of 2026-09-01, ~3540 tests (`pytest -m "not ml"`). Library and utility code is broadly
covered, and the GUI layer is no longer the hole it was; what remains thin is the Visualizer, and untested
are the large DPG frontends.

- **`common/`** — bgtask, color, datastorelock, deviceinfo, docextract, filelisting, logsetup, netutil, nlptools, numutils, readcsv, running_average, smoothvalue, stringmaps, utils; `text/` (normalize, speakable); `audio/` (codec, resample, utils) and `audio/speech/` (tts, stt, lipsync, and a TTS→STT round trip); `image/` (codec, colorspace, lanczos, utils); `video/` (compositor, postprocessor, upscaler); `gui/` (animation, filedrop, filegrid, fontsetup, gridnav, helpcard, layout_math, messagebox, tablecursor, thumbnailgrid, tileicons, tooltip, utils, a characterization of DPG's own focus semantics, and all of `xdotwidget/`).
- **`librarian/`** — agent, appstate, chat_controller, chattree, chatutil, cleanup, hybridir, imagestore, indexer, llmclient, scaffold, sidecarstore, textfilestore.
- **`visualizer/`** — annotation, entry_renderer, importer, info_panel, plotter, selection, word_cloud. What is left out is a category rather than a list of modules; see below.
- **Elsewhere** — `vendor/file_dialog` (the largest single module's worth, at ~175 tests), `client/` (api, mayberemote), `papers/*`, `cherrypick/*`, `server/webfetch`, `xdot_viewer/dot_utils`.

What is **not** covered:

- **The Visualizer's two content builds, and everything that reads widget geometry back.**
  `info_panel._update_info_panel`, `annotation._render_worker`, and the scroll/anchoring machinery need
  *rendered frames* — so a running app, not just a context. This is a genuinely different problem from
  the rest of the package, which as of 2026-09-01 is covered: 177 tests over seven modules, everything
  `briefs/done/visualizer-test-coverage-brief.md` plans for. See `raven/visualizer/CLAUDE.md` for what each
  module's tests pin, and the brief for why `app.py` and `app_state.py` are out of scope rather than
  pending.
- **The DPG frontends**: librarian `app` and `cleanup_dialog`, and every Visualizer GUI module. **Not
  because DPG resists testing** — it runs without a mapped window, and `common/gui/tests/` already drives a
  real context with an unmapped viewport. See `dpg-notes.md`, "Testing DPG code". The barrier is that nobody
  has written them for the large frontend modules, which is a different and more tractable problem than
  "untestable".
  - **`vendor/file_dialog` is the proof, and it is a large frontend module by any measure**: 175 tests over
    a 2900-line DPG widget, covering its listing rules, its keyboard, its colours and its promised target.
    They are what made a month of keyboard work safe to do. Whatever is in the way for `app.py`, it is not
    the toolkit.
  - **And they run in CI, on all three platforms**, since 2026-08-12: `dearpygui` and `mistletoe` are in
    `requirements-ci.txt`, which brought 57 tests that had only ever run on a dev machine into every push
    (2090 → 2147 passing). The open question was whether GLFW could get a context on a runner with no
    display server; it can, on ubuntu, macOS and Windows alike. Tests that *map* a window are a separate
    case and still stay out — they carry the `gui` marker and need `--run-gui`.
  - **What is still dev-machine-only is `test_chat_controller.py`**, and not for a GUI reason: importing
    `chat_controller` reaches spaCy through the avatar client, so the module skips on itself. Same
    anti-pattern as the `llmclient` one that lazy `api.initialize` fixed, one layer up.
  - Splitting an operation from its dialog is what makes the operation testable at all; `cleanup.py` /
    `cleanup_dialog.py` is the worked example, and its module docstring explains why.
- **`librarian/minichat`** — the readline REPL, and the odd one out: no DPG anywhere in it, so none of the
  above applies. It is a terminal app with the same backend as the GUI, which makes it the *cheapest*
  frontend to test rather than the hardest. Untested because nobody has, not because anything is in the way.
- `config.py` modules, which are configuration-as-code and carry local overrides anyway.

## Upstream warning noise in `pytest raven/`

The pytest summary normally shows a handful of `DeprecationWarning`/`UserWarning` captures. They look alarming but are **all upstream** and not fixable from raven's side. Catalogued here so we don't re-investigate each time. (This subsection is temporary; eventually factor it out to a dedicated `.md`.)

- **`DeprecationWarning: builtin type SwigPyPacked/SwigPyObject has no __module__ attribute`** — from `sentencepiece`, whose Python wrapper is SWIG-generated. Verify with `find .venv -name "*.so" | xargs -I{} sh -c 'if strings "{}" 2>/dev/null | grep -q swigvarlink; then echo "{}"; fi'`. Python 3.12+ warns when built-in types don't set `__module__`; SWIG's generated helper types (`SwigPyPacked`, `SwigPyObject`, `swigvarlink`) pre-date that convention. Upstream fix has to happen in the SWIG project itself; every SWIG-wrapped library inherits the warning. `sentencepiece` is a transitive dep via NLP tokenizers (`transformers`, `kokoro`'s phonemizer chain).

- **`DeprecationWarning: torch.jit.script is deprecated`** — from `transformers` (HuggingFace). Many of its model files use `@torch.jit.script` as a decorator at module load: `deberta`, `deberta_v2`, `gpt_bigcode`, `zoedepth`, `sew_d`, `vits`, `sam3_video`, … When raven's tests import `sentence-transformers` (via `raven.librarian.hybridir` for embeddings), transformers eagerly loads these model modules and the decorators fire. Verify with `grep -rn "@torch.jit.script" .venv/lib/python3.12/site-packages/transformers/`. Upstream fix waits on HuggingFace migrating these decorators to `torch.compile`/`torch.export`. Raven's own code no longer calls `torch.jit.script`.

- **`UserWarning: pkg_resources is deprecated as an API`** — from `pygame` 2.6.1 (currently the latest on PyPI). Its `pkgdata.py` still imports from `pkg_resources`. Upstream fix waits on a pygame release that stops using it. Pinning `Setuptools<81` would silence it but isn't worth the collateral; just wait for the next pygame.

- **`DeprecationWarning: Deprecated in 0.9.0: WordPiece.__init__ will not create from files anymore, try WordPiece.from_file instead`** — from `tokenizers` (the Rust library), raised by `transformers`' own `models/bert/tokenization_bert.py`, which builds a `WordPiece` from an in-memory vocab dict. Seen via `test_load_classifier_caches`, which loads the sentiment classifier. No Raven code constructs a `WordPiece`, so there is nothing here to migrate; the fix is HuggingFace's.
  - **This is not a signal that BERT is going away**, which is the natural worry and the reason this entry is longer than the others. Checked 2026-08-25 against transformers 5.15.1: `transformers/models/deprecated/` holds nothing but its `__init__.py`, and `models/bert/` ships *both* `tokenization_bert.py` and `tokenization_bert_legacy.py` — the shape of a model being carried through an API transition, not retired.
  - The comparable breakage has already happened and is already absorbed: transformers 5.0 **removed** `TranslationPipeline`, and `nlptools._Translator` replaces it with `AutoModelForSeq2SeqLM` plus `generate`. Its docstring records that, and it is the pattern to reach for if another pipeline task goes the same way.

### Fixed locally (for reference)

- **`RuntimeWarning: divide by zero encountered in divide` — `raven/common/numutils.py:psi()`**: the mollifier helper computes `np.exp(-1.0 / x**m) * (x > 0.0)` and relies on the `(x > 0.0)` mask to zero the divide-by-zero. A previous attempt used `warnings.filterwarnings(..., module="__main__")` which silently failed (numpy emits the warning from its own internal module, not `__main__`). Correct fix: `with np.errstate(divide='ignore', invalid='ignore'):` — numpy's own mechanism for suppressing float-error warnings within a dynamic extent.

## LLM Backend
Any OpenAI-compatible API. **LM Studio is what the team uses**, so it is the one to assume when a question
turns on backend behavior. text-generation-webui (oobabooga) is also supported — `llmclient` detects the
flavor and adapts — but that path has not been re-validated against a recent ooba release, so treat its
quirk handling as untested rather than known-good.

Model choice tracks whatever Qwen currently ships: the **VL line was folded into the main line at Qwen3.5**,
so a current Qwen3.5/3.6 release covers both text and vision, and the separate `-VL` builds are historical.
Size follows VRAM in the usual way — a ~30B MoE wants 24 GB or more, a ~4B fits in 8 GB.

## Known Issues / TODOs
- Visualizer: the `app.py` split has landed (see `raven/visualizer/CLAUDE.md` for the module map). What remains is ordinary tidying — `info_panel.py` at ~1.5k lines is the next split candidate, and `importer.py` could use stage separation — not a god-object rescue
- Visualizer's remaining test gap is the two content builds and the widget geometry around them, which need a running app rather than a DPG context; the rest of the package is covered (the librarian gaps this used to list — `scaffold`, `appstate`, `llmclient` — are all covered now)
- DearPyGui_Markdown decorations sometimes land beside their text — tracked in `TODO_DEFERRED.md`, "Markdown
  decorations stay where their text was when the layout above them moves". All five of them are drawlists
  placed at an absolute position measured once, so they stay behind when content above them changes height
  (reproduced deterministically 2026-10-05, opening a thinking trace above a reply with code spans); the
  hidden-page fault (decorations on a help card's later pages) and the URL colour sitting one character off
  were both fixed on 2026-09-17
- Hindsight integration pending (PDM dependency conflicts; likely separate container with optional backend, keeping BM25+vector backend as primary)
- TTS engine expansion limited by phoneme timestamp requirement
- Many `# TODO: DRY duplicate definitions for labels` scattered through Visualizer `app.py`
- Annotation tooltip help section rebuilt every time (could be static with show/hide)
- `_update_info_panel` race condition: current item highlight sometimes doesn't update immediately after selection change
- Search match scrolling race condition: hammering the button can error out (`info_panel.py:670`/`685` — the code moved there in the refactor; the old `app.py:2978` pointer was past EOF. Not re-verified since the move, so it may or may not survive)
- XDot viewer: GraphViz `--concentrate` produces near-miss edge endpoints (0.02–0.09 graph units off) at edge split/merge points, visible as small gaps at high zoom. This is a GraphViz precision issue in the xdot data, not a rendering bug.
