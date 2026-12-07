<p align="center">
<img src="img/logo.png" alt="Logo of Raven" height="200"/> <br/>
</p>

![100% Python](https://img.shields.io/github/languages/top/Technologicat/raven)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![CI status](https://img.shields.io/github/actions/workflow/status/Technologicat/raven/ci.yml?branch=main)
[![codecov](https://codecov.io/gh/Technologicat/raven/branch/main/graph/badge.svg)](https://codecov.io/gh/Technologicat/raven)
![license](https://img.shields.io/github/license/Technologicat/raven)
![open issues](https://img.shields.io/github/issues/Technologicat/raven)

-----

<!-- markdown-toc start - Don't edit this section. Run M-x markdown-toc-refresh-toc -->
**Table of Contents**

- [The Raven constellation](#the-raven-constellation)
    - [Raven-visualizer: Visualize research literature](#raven-visualizer-visualize-research-literature)
    - [Raven-papers: Prepare a literature corpus](#raven-papers-prepare-a-literature-corpus)
    - [Raven-librarian: Multiversal LLM frontend](#raven-librarian-multiversal-llm-frontend)
    - [Raven-avatar: AI-animated anime avatar](#raven-avatar-ai-animated-anime-avatar)
    - [Raven-xdot-viewer: Interactive GraphViz graph viewer](#raven-xdot-viewer-interactive-graphviz-graph-viewer)
    - [Raven-cherrypick: Triage images quickly](#raven-cherrypick-triage-images-quickly)
    - [Raven-conference-timer: Countdown timer for talks](#raven-conference-timer-countdown-timer-for-talks)
    - [Raven-server: Web API server](#raven-server-web-api-server)
        - [Quickstart](#quickstart)
    - [The file browser](#the-file-browser)
    - [Dragging files in](#dragging-files-in)
    - [Options every app takes](#options-every-app-takes)
    - [Command-line tools](#command-line-tools)
        - [Document database](#document-database)
        - [Building a bibliography](#building-a-bibliography)
        - [Datasets and odds and ends](#datasets-and-odds-and-ends)
        - [Converting and repairing](#converting-and-repairing)
        - [The rules these tools apply](#the-rules-these-tools-apply)
- [Install & run](#install--run)
    - [From source](#from-source)
        - [Install PDM in your Python environment](#install-pdm-in-your-python-environment)
        - [Install Raven via PDM](#install-raven-via-pdm)
            - [Basic install without GPU compute support](#basic-install-without-gpu-compute-support)
            - [Install with GPU compute support](#install-with-gpu-compute-support)
                - [CUDA version and the `torch` wheels](#cuda-version-and-the-torch-wheels)
            - [Install on an Apple Silicon Mac (M series)](#install-on-an-apple-silicon-mac-m-series)
            - [Install on Linux with an AMD GPU (ROCm)](#install-on-linux-with-an-amd-gpu-rocm)
            - [Install on Windows (if Windows Defender gets angry)](#install-on-windows-if-windows-defender-gets-angry)
        - [Check that CUDA works (optional)](#check-that-cuda-works-optional)
        - [Activate the Raven venv (to run Raven commands such as `raven-visualizer` or `raven-server`)](#activate-the-raven-venv-to-run-raven-commands-such-as-raven-visualizer-or-raven-server)
        - [Stopgap: run Raven commands from any terminal (bash functions)](#stopgap-run-raven-commands-from-any-terminal-bash-functions)
        - [Activate GPU compute support (optional)](#activate-gpu-compute-support-optional)
        - [Choose which GPU to use (optional)](#choose-which-gpu-to-use-optional)
        - [Pin vsync to the right display on multi-monitor setups (NVIDIA + X11)](#pin-vsync-to-the-right-display-on-multi-monitor-setups-nvidia--x11)
        - [Exit from the Raven venv (optional, to end the session)](#exit-from-the-raven-venv-optional-to-end-the-session)
- [Configuration](#configuration)
    - [Settings that belong to your machine, not to Raven](#settings-that-belong-to-your-machine-not-to-raven)
- [Uninstall](#uninstall)
- [Technologies](#technologies)
- [Etymology](#etymology)
- [Privacy](#privacy)
- [License](#license)
- [Acknowledgements](#acknowledgements)

<!-- markdown-toc end -->

# The Raven constellation

*Raven* is a constellation of apps loosely related to natural language processing, with a focus on scientific use cases.

The goal is to make a large body of text navigable: screen tens of thousands of sources down to the few hundred that bear on your work — still far more than anyone can read — and then find out what those say. This README describes what ships today; for what Raven is for and where it is going, see [VISION.md](VISION.md).

*Raven* is 100% local, 100% privacy-first, 100% open source.

**Raven is not on PyPI yet; [install it from source](#from-source).** When it gets there it will be `raven-lab`, and the import package will stay `raven`. The index name `raven` belongs to Sentry's legacy client, so the qualified form is the closest available — and *lab* is what this is: a repo of experimental research prototypes across AI, LLMs and HCI, currently applied to literature management. **Install Raven into a venv**, as ML/AI applications generally require; Sentry's client ships a top-level `raven/` too, and a venv is what keeps the two apart.

Recent changes are explained in the [CHANGELOG](CHANGELOG.md).

For my stance on AI contributions, see the [collaboration guidelines](https://github.com/Technologicat/substrate-independent/blob/main/collaboration.md).

## Raven-visualizer: Visualize research literature

<a href="raven/visualizer/README.md"><img src="img/screenshot-main.png" alt="Screenshot of Raven-visualizer's main window" height="200"/></a>
<a href="raven/visualizer/README.md"><img src="img/screenshot-wordcloud.png" alt="Screenshot of Raven-visualizer's wordcloud window" height="200"/></a>

<a href="raven/visualizer/README.md"><img src="img/raven-visualizer-infographic.png" alt="Raven-visualizer at a glance: a semantic map of about 12,000 studies at the centre, clusters in colour and the studies that fit no cluster in gray. On the left, how a bibliography becomes the map: titles and abstracts embedded by a language model, grouped into clusters, laid out in 2D, and described by keywords. On the right, what you do with it: search, select, read the abstracts by cluster, see a word cloud, and set noise aside. Along the bottom, four cards: &quot;Local and private&quot;, &quot;At scale&quot;, &quot;Honest about filters&quot; and &quot;Keyboard first&quot;." width="800"/></a>

- **Documentation**: [Visualizer user manual](raven/visualizer/README.md)
- **Goal**: Take 10k+ studies, find the most relevant ones.
  - **Status**: :white_check_mark: Fully operational. Could still use more features; we plan to add some later.
- **Features**:
  - GUI app for analyzing BibTeX databases
  - Semantic clustering
  - Automatic per-cluster keyword detection
  - Command-line converters for Web of Science (WOS), arXiv, conference abstract PDFs, CSV files
  - 100% local, maximum privacy, no cloud services
- This was the original *Raven*.

*Added in v0.2.5: CSV import.*

## Raven-papers: Prepare a literature corpus

<a href="raven/papers/README.md"><img src="img/raven-papers-infographic.png" alt="The paper tools as a metro map: an arXiv line and a database line merge at deduplication, run on through filling in abstracts, setting aside what cannot be screened and LLM screening, and branch out to the Visualizer, Librarian and a reference check. Bars below show the record count falling at each stage. Along the bottom, five cards say why the tools are worth using: &quot;Auditable&quot;, &quot;Reproducible&quot;, &quot;Your criteria&quot;, &quot;Local and private&quot; and &quot;Agent-friendly&quot;." width="800"/></a>

- **Documentation**: [Paper tools manual](raven/papers/README.md), which documents the rules each tool applies. For which tool to reach for, and in what order, see [*Building a bibliography*](#building-a-bibliography).
- **Goal**: Turn what the databases hand you into a corpus worth screening, and say exactly what was done to it on the way.
  - **Status**: :white_check_mark: Operational, as command-line tools. In use for a scoping review.
- **Features**:
  - Find and fetch: arXiv search, BibTeX from arXiv identifiers, fulltext PDF download
  - Repair a database export before a parser refuses its damaged entries, and convert Web of Science, CSV and PDF metadata to BibTeX
  - Merge the duplicates a multi-database search leaves, matching on DOI and on normalized title
  - Fill missing and truncated abstracts from Crossref, by DOI, without a language model
  - Remove what cannot be screened, and with a local LLM, set aside what is not about your topic, handing you a worklist of everything it was unsure about
  - Check a manuscript's reference list against the corpus it was written from
  - Every step writes an audit of what it changed and why, for the method section
  - 100% local, apart from the arXiv and Crossref lookups you ask for

*Added in v0.2.11: `raven-fillbib`, `raven-scopebib` and `raven-checkrefs`.*

## Raven-librarian: Multiversal LLM frontend

<img src="img/screenshot-librarian.png" alt="Screenshot of Raven-librarian, with the AI avatar" height="200"/> <img src="img/screenshot-librarian-graph.png" alt="Screenshot of Raven-librarian, with the chat graph" height="200"/>

<a href="raven/librarian/README.md"><img src="img/raven-librarian-infographic.png" alt="Raven-librarian at a glance: a branching chat in the centre, the active path in colour and the side branches muted, with a rerolled reply as a sibling. On the left, what the AI can draw on: your documents by hybrid search, the web, attachments, and tools you add through MCP servers and skills. On the right, how you talk with it: typing, voice with an animated avatar answering aloud, subtitles with translation, and the chat graph. Along the bottom, four cards: &quot;Local&quot;, &quot;Private&quot;, &quot;Nothing lost&quot; and &quot;Scriptable&quot;." width="800"/></a>

- **Documentation**: [Librarian user manual](raven/librarian/README.md), which opens with a [quickstart](raven/librarian/README.md#quickstart) — what to start, and in which order.
- **Goal**: Pick up where *Visualizer*'s screening leaves off — a few hundred papers, still far more than anyone can read. Talk with a local LLM for synthesis, clarifications, speculation, ...
  - **Status**: :white_check_mark: Fully operational, and under active development — the GUI app `raven-librarian` is what we use day to day. A command-line client `raven-minichat` shares the same backend (note that the GUI app has more features).
    - For the GUI app `raven-librarian`, `raven-server` must be running.
    - For the command-line `raven-minichat`, we recommend having `raven-server` running; this allows the LLM to search the web.
- **Features**:
  - 100% local when using a locally hosted LLM
  - Natively multiversal branching chat history - think *Loom* ([original](https://github.com/socketteer/loom); [obsidian](https://github.com/cosmicoptima/loom)) or *[SillyTavern-Timelines](https://github.com/SillyTavern/SillyTavern-Timelines)*.
    - Chat messages are stored as nodes in a tree.
    - Branching is cheap. A chat branch is just its HEAD pointer.
    - The chain of `parent` nodes uniquely determines the linear history for that branch, up to and including the system prompt.
  - RAG (retrieval-augmented generation) with hybrid (semantic + keyword) search.
    - Semantic backend: [Chroma](https://www.trychroma.com/) (with telemetry off, for maximum privacy).
    - Keyword backend: [bm25s](https://huggingface.co/blog/xhluca/bm25s), which implements the [BM25](https://en.wikipedia.org/wiki/Okapi_BM25) ranking algorithm.
    - Results are combined with [reciprocal rank fusion](https://www.assembled.com/blog/better-rag-results-with-reciprocal-rank-fusion-and-hybrid-search).
  - Tool-calling (a.k.a. tool use). The AI is given five tools: `websearch` and `webfetch` for the live web, `search_documents` and `fetch_document` for your document database, and `list_consulted_documents` to see what this conversation has already read.
    - Web access can be limited to the sites you list, with a client-side domain allowlist (`webfetch_allowlist`, off by default), on top of the network-level checks *Raven-server* always enforces.
    - A configurable ceiling limits how many rounds of tool calls one reply may take. It is a backstop against a runaway agent loop, not a normal limit.
  - Message attachments. Attach images (on a vision model) and documents (on any model) to your message; a long web page the AI fetches becomes an attachment too, so one fetch cannot bury the conversation it was meant to inform.
    - Documents are read as text, so a text-only model can use them.
    - Attachments are stored alongside the chat, content-addressed, and can be opened from the chat log.
  - Chat graph. The branching history is drawn as a tree you can navigate: reach any chat you have ever started, look at a branch before switching to it, and see where the one you are considering left the one you are on. See [Chat graph](raven/librarian/README.md#chat-graph) in the Librarian README.
  - Scriptable. `raven.librarian.agent` runs one assistant turn from your own Python — your corpus, the branching chat tree and the tool-calling all in play — and returns a record of what the turn did, including the prompt it actually sent. See [Scripting](raven/librarian/README.md#scripting) in the Librarian README.
  - Anime avatar for the LLM, see *Raven-avatar* below.
    - Speech synthesizer with lipsynced animation.
    - Subtitles with machine translation.
    - Speech recognition. Use your mic to talk to the LLM.
      - Voice mode is 100% privacy-first; audio is never recorded to disk, and never sent anywhere except your local *Raven-server* for transcription.
- Uses any OpenAI-compatible LLM backend. We develop against [LM Studio](https://lmstudio.ai/); [oobabooga/text-generation-webui](https://github.com/oobabooga/text-generation-webui) is also supported.
  - We test our LLM functionality with the Qwen series, with Gemma as the multilingual alternative. Links below are to the [Unsloth](https://huggingface.co/unsloth) GGUF quants, which is how we run them: their [dynamic quantization](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) measures which layers tolerate compression and which do not, and quantizes each accordingly, so you get less quantization error for the same file size than from a uniform quant.
  - Recommended, by how much VRAM you have for the LLM:
    - 24 GB — [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF). A mixture-of-experts model, and about 2.75x faster to generate than the dense [Qwen3.6-27B](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF) beside it, which is worth reaching for when the MoE gets something wrong. [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) is the newer generation at that size.
    - 16 GB — [Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF).
    - 8 GB — [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF). Punches well above its size class; on our retrieval tests it scored perfectly.
  - Vision comes with the main line as of Qwen3.5, so no separate `-VL` build is needed to attach an image to a message.
  - [Gemma 4](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) works too, and is the one to try when the conversation is not in English. It is available from [E4B](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) up to [31B](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF), including a [12B](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) that the Qwen line does not currently offer.

## Raven-avatar: AI-animated anime avatar

<a href="raven/avatar/README.md"><img src="img/avatar-settings-editor.png" alt="Screenshot of Raven-avatar-settings-editor" height="200"/></a>
<a href="raven/avatar/README.md"><img src="img/avatar-pose-editor.png" alt="Screenshot of Raven-avatar-pose-editor" height="200"/></a>

- **Documentation**: [Avatar user manual](raven/avatar/README.md)
- **Goal**: Visually represent your LLM as a custom anime character, for PR stunts and for fun.
  - **Status**: :white_check_mark: Fully operational standalone tech demo, and Python bindings to integrate the avatar to Python-based GUI apps.
  - JS bindings possible, but not implemented yet. See [#2](https://github.com/Technologicat/raven/issues/2).
- **Features**:
  - One static input image into realtime video (THA3 engine).
  - Talking custom anime character with 28 emotional expressions.
  - Lipsync to *Raven-server*'s TTS. Record TTS-generated speech with lipsync (audio + image sequence).
  - Realtime Anime4K upscaler.
  - Realtime video postprocessor with visual effects such as [bloom](https://en.wikipedia.org/wiki/Bloom_(shader_effect)), [chromatic aberration](https://en.wikipedia.org/wiki/Chromatic_aberration), or [scanlines](https://en.wikipedia.org/wiki/Scan_line).
  - Web API to receive avatar video stream and to control the avatar.

## Raven-xdot-viewer: Interactive GraphViz graph viewer

*Added in v0.2.5.*

<img src="img/xdot-viewer.png" alt="Screenshot of Raven-xdot-viewer" height=200/>

- **Documentation**: [XDot viewer user manual](raven/xdot_viewer/README.md)
- **Goal**: View your `.dot` (`.gv`) and `.xdot` files in a GUI app with a focus on usability
  - **Status**: :white_check_mark: Fully operational prototype, usage: `raven-xdot-viewer myfile.xdot`
- **Features**:
  - Animated GUI, easy for pair work.
  - Layout engine switching.
    - If GraphViz is installed, the graph layout can be re-rendered with `dot`, `neato`, `fdp`, `sfdp`, `circo`, or `twopi`.
    - `.xdot` files can also be rendered as-is, using the existing layout information from the file.
  - Click on the end of an edge to follow it.
    - Click *on an edge* to jump between zoom-to-edge and its endpoint nodes.
  - Incremental fragment search for node/edge labels, like in *Visualizer*.
  - Supports fills, line styles, beziers, etc.
  - Supports the `tooltip` attribute, rendered as a tooltip (multiline plain text).
  - Supports the `URL` attribute on nodes. Right-clicking a node that has an URL (shown in the status bar) opens the URL in the default web browser.
  - Optional dark mode to reduce eye strain.
    - Node hue preserved, lightness flipped.
    - In dark mode, text color adapts based on perceived luminance (ITU-R BT.709) of the background.

## Raven-cherrypick: Triage images quickly

*Added in v0.2.6.*

<img src="img/cherrypick.png" alt="Screenshot of Raven-cherrypick" height=200/>

- **Documentation**: [Cherrypick user manual](raven/cherrypick/README.md)
- **Goal**: Triage a folder of images into cherries (keepers), lemons (rejects), and neutral.
  - **Status**: :white_check_mark: Fully operational prototype, usage: `raven-cherrypick some/path/to/images/`
- **Features**:
  - GPU-accelerated, mipmapped Lanczos scaling for high quality.
    - *Optional*: install `libturbojpeg` (Debian/Ubuntu: `sudo apt install libturbojpeg`) for fast JPEG decoding. Falls back to PIL if not present.
  - No on-disk thumbnail cache, no metadata files.
    - Thumbnails are generated on the fly, into a RAM cache. (Noise shown in thumbnail until it has loaded.)
    - Image state is encoded by directory path: `base/cherries`, `base/lemons`, where `base` is the directory you are viewing.
  - The same virtual view combines the cherry/lemon/neutral directories.
    - Can optionally be filtered to show just cherries, lemons, or neutral.
  - Easy two-hand operation: arrows navigate; X=lemon, C=cherry, V=clear mark (drop back to neutral).
  - Zoom/pan preserved when switching between images with the same dimensions.
    - Makes it easy to compare a detail in variations of the same shot, by flicking back and forth.
    - Especially useful for mobile photos taken of someone's conference slides from 20m away, without optical zoom.
  - **Compare mode**: select 2–9 images and press Enter to cycle through them automatically.
    - Adjustable speed (0.5–15 FPS), pause/resume, zoom while cycling.
    - Numbered badges on grid tiles, large overlay number on the main view.
    - Press `Shift`+a digit (1–9) to pick a winner and exit. (Bare `1` is zoom to 1:1, everywhere in Raven.)
    - Press Ctrl+Shift+C (or Ctrl+Shift+click the "mark cherry" button) to commit the winner as cherry and the other compared images as lemon.


## Raven-conference-timer: Countdown timer for talks

*Added in v0.2.6.*

<img src="img/conference-timer.png" alt="Screenshot of Raven-conference-timer" height=200/>

- **Documentation**: This is a very simple tool; this section is the full user manual.
- **Goal**: A simple, large-font countdown timer for conference presentations and similar.
  - **Status**: :white_check_mark: Fully operational, usage: `raven-conference-timer 15:00`
- **Features**:
  - Auto-sizes the window to fit the countdown text.
    - `--size N` sets the countdown font size in pixels (default 500; max 1000, DPG atlas limit).
  - Color changes at configurable thresholds: white → yellow → red → pulsating expired at a deeper red.
    - Thresholds configurable via `--yellow` and `--red` (default 5:00 and 2:00).
  - Both the main countdown time and the thresholds can use `mm:ss` (15:00) or bare minutes (15).
  - Hotkeys:
    - `Space` to pause/resume — the counter pulsates while paused.
    - `F11` to toggle fullscreen mode. No text resize - this just removes distractions by dedicating the screen to the timer and its blank background.
    - `F1` for help card.
    - `Esc` to exit.


## Raven-server: Web API server

<a href="raven/server/README.md"><img src="img/screenshot-server.png" alt="Screenshot of Raven-server" height="200"/></a>

- **Documentation**: [Server user manual](raven/server/README.md)
- **Goal**: Run all GPU processing on the server, anywhere on the local network.
  - **Status**: :white_check_mark: Fully operational.
- **Features**:
  - AI components for natural language processing (NLP).
  - Speech synthesizer (TTS), using [Kokoro-82M](https://github.com/hexgrad/kokoro).
  - Speech recognition (STT), using [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo).
  - Server side of *Raven-avatar*.
- Partially compatible with *SillyTavern*. Originally developed as a continuation of *SillyTavern-extras*.
- Python bindings (client for web API) provided.
  - JS bindings possible, but not implemented yet. See [#2](https://github.com/Technologicat/raven/issues/2).

### Quickstart

To start the server, the basic command sequence is:

```bash
$(pdm venv activate)  # activate Raven venv
source env.sh  # set up paths for CUDA libraries
raven-server
```

Other scripts that can be sourced before starting `raven-server`:

```bash
source run-on-internal-gpu.sh  # set GPU that is visible to Torch as cuda:0
```

```bash
source no-hammer-hf.sh  # use the installed AI models without checking for new versions
```

Full sequence:

```bash
$(pdm venv activate)
source env.sh
source run-on-internal-gpu.sh
source no-hammer-hf.sh
raven-server
```


## The file browser

Every app above opens the same file browser, so it is documented once: see
[the file dialog manual](raven/vendor/file_dialog/file-dialog-manual.md). It can be driven entirely from
the keyboard, and `F1` inside it lists the keys that particular dialog answers to.

## Dragging files in

Every GUI app accepts files dropped on it from your file manager. **What a drop means is whatever that app's open button already means**, so there is nothing new to learn per app:

| App | Drop this | and it |
|---|---|---|
| *Raven-librarian* | images, documents, or a mix of both | attaches them to your next message, exactly as the attach button does |
| *Raven-visualizer* | a `.pickle` | opens that dataset |
| | one or more `.bib` files | opens the importer dialog, with those files already filled in as inputs |
| *Raven-cherrypick* | a folder | opens it |
| *Raven-xdot-viewer* | a `.dot`, `.xdot` or `.gv` | opens it |
| *Raven-avatar-pose-editor* | an image with an alpha channel | loads it as the character |
| | a `.json` | loads emotion templates |
| *Raven-avatar-settings-editor* | an image with transparency | loads it as the character |
| | any other image | loads it as the backdrop |
| | a `.json` | loads animator settings |

The settings editor has two image slots and a drag cannot be aimed at either — due to technical limitations, the drop event only materializes when the mouse button is released, so we cannot highlight the target that would accept a drop being hovered — so the image decides: a character is a cutout, a backdrop is a full frame.

Drop something an app cannot use and it says so, naming what you dropped and what would have worked, rather than doing nothing. A drop that arrives while a dialog is open is ignored.

The drop feature works wherever the GUI toolkit's own windowing layer does: X11, macOS and Windows. **Wayland is untested** — please report if it does not work there.

## Options every app takes

Beside each tool's own options, several are spelled the same way everywhere. Not every tool takes every one of these; `--help` is authoritative for any given tool, and it is the up-to-date list.

- **`--log PATH`** mirrors everything the tool logs to a file as well as to the terminal (overwriting it each run), and **`--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}`** sets how much that is.
  - Worth knowing where to find, because several things Raven does report themselves *only* in the log: which records an import had to patch up, why a tokenizer was declined, which keyword replacements were applied. For a GUI app the launching terminal is often a window you are not looking at, which is what `--log` is for.
  - On the GUI apps, `raven-server`, `raven-minichat`, `raven-importer`, and the bibliography tools that log — `raven-wos2bib`, `raven-csv2bib`, `raven-pdf2bib`, `raven-deduplicate`, `raven-fillbib`, `raven-siftbib`, `raven-checkrefs`.
- **`--server-url URL`** points the tool at a *Raven-server* other than the configured one, and **`--backend-url URL`** at a different LLM backend. Each is logged against the configured value it replaced.
  - Handy for a one-off run against another machine without editing any settings.
  - `--server-url`: *Raven-librarian*, *Raven-visualizer*, *Raven-avatar-settings-editor*, `raven-minichat`, `raven-importer`, `raven-indexer`, `raven-pdf2bib`, `raven-dehyphenate`, `raven-web`. `--backend-url`: *Raven-librarian*, *Raven-visualizer*, `raven-minichat`, `raven-importer`, `raven-pdf2bib`, `raven-deduplicate`.
- **`--repl [PORT]`** opens an in-process REPL inside a running app, off unless asked for. On every GUI app, `raven-minichat` and `raven-server`.
  - `python -m unpythonic.net.client localhost` connects, and the app's own namespace is in scope.
  - A bare `--repl` uses port 1337 with its control channel on 8128, which is what the client expects by default; `--repl PORT` uses PORT and PORT+1, reached with `python -m unpythonic.net.client localhost PORT PORT+1`.
  - **It is unauthenticated, unencrypted, arbitrary code execution inside the app, under your credentials, as a feature.**
    - Bound to localhost only.
    - **A debugging aid**: do not leave it running, and if you must access it remotely, forward a port over SSH rather than exposing one.
- **`--version`** prints the version and exits, and **`--help`** prints the options. Every tool takes both, except `raven-check-audio-devices`, which takes no options at all and prints its version as it starts.

## Command-line tools

Beside the desktop apps, Raven installs a set of headless tools. They exist so that the parts of a workflow that do not need a window do not open one — a document collection can be indexed over SSH, and a bibliography can be assembled in a shell pipeline.

**Each of them can as well be run by an LLM agent, asked in plain words**, and their manuals are written for an agent to read as much as for you: point yours at the manual of the tool in question.

### Document database

- **`raven-indexer`** builds or refreshes *Librarian*'s RAG index over a documents directory, then exits. Useful when you have just dropped several hundred files into the folder and would rather not watch the GUI chew through them, and necessary on a headless machine. `-d/--db-dir` writes the index somewhere other than the configured location, so several collections can be kept side by side. See [the Librarian README](raven/librarian/README.md#indexing-from-the-command-line-raven-indexer) for the options.

### Building a bibliography

Each of these is documented in the [paper tools manual](raven/papers/README.md); what follows is only which to reach for.

- **`raven-arxiv-search`**, **`raven-arxiv2id`**, **`raven-arxiv2bib`** and **`raven-arxiv-download`** search arXiv, pull identifiers out of filenames, turn identifiers into BibTeX, and fetch the fulltext PDFs. See [*The arXiv tools*](raven/papers/README.md#the-arxiv-tools).
- **`raven-fixbib`** repairs what a database export does to a `.bib`, before a parser refuses the damaged entries whole. See [its section](raven/papers/README.md#raven-fixbib--repairing-a-database-export).
- **`raven-deduplicate`** merges the copies a multi-database search leaves behind, writing an audit of every merge. See [its section](raven/papers/README.md#raven-deduplicate--merging-a-multi-database-search).
- **`raven-fillbib`** fills missing and truncated abstracts from Crossref, by DOI, and writes an audit of what changed and what could not be helped. `raven-scopebib --fill` does the same as its first step. See [its section](raven/papers/README.md#raven-fillbib--filling-in-abstracts-from-crossref).
- **`raven-siftbib`** removes the records a review cannot screen, on criteria you name. See [its section](raven/papers/README.md#raven-siftbib--removing-what-a-review-cannot-screen).
- **`raven-scopebib`** sets aside the records that are not about what the search was for: an LLM judge on tests you write, a second pass over its removals, and a worklist of everything it was unsure about. See [its section](raven/papers/README.md#raven-scopebib--telling-which-records-are-about-what-you-searched-for).
- **`raven-checkrefs`** checks a corpus against a reference list written from it — a manuscript's, a coauthor's — and writes an audit of the records it leaves out and the entries with no record. See [its section](raven/papers/README.md#raven-checkrefs--does-the-document-still-match-the-corpus).
- **`raven-burstbib`** splits a bibliography into one file per entry, which is what makes it usable as a document database. See [its section](raven/papers/README.md#raven-burstbib--one-file-per-record).
- The three that get an export *into* BibTeX in the first place — **`raven-wos2bib`**, **`raven-csv2bib`** and **`raven-pdf2bib`** — are under [*Converting and repairing*](#converting-and-repairing) below.

### Datasets and odds and ends

- **`raven-importer`** runs *Visualizer*'s import pipeline (BibTeX → analyzed dataset) without the GUI.
- **`raven-web`** runs *Raven-server*'s web search and page fetch from the command line: `raven-web search QUERY` lists the results, `raven-web fetch URL` prints a page's main content as Markdown, as plain text with `--format text`, or with `--format raw`, its source as the site sent it. With `--json` it prints the server's result as it came, which makes it a web tool for any agent that can run a shell command. A server on another machine must be started with `--listen`.
- **`raven-mcp`** offers Raven's tools to other LLM frontends over MCP, the Model Context Protocol: web search and page fetch through *Raven-server*, and the lookup in *Raven-librarian*'s lorebook. The tools are *Librarian*'s own, so they are described and behave as they do there, `webfetch_allowlist` included.
  - **For Open WebUI**, run `raven-mcp` and add `http://127.0.0.1:8130/mcp` in Open WebUI as an MCP server (Streamable HTTP). For a frontend on another machine, start it with `--listen` — which lets anyone who can reach the port search and fetch through your *Raven-server*, so on a trusted network only.
  - **For Claude Code**, which starts the server itself: `claude mcp add raven -- raven-mcp --stdio`.
  - **`--max-chars`** limits how much of a fetched page one call returns (100 000 characters by default); the model reads a longer page in parts, each saying where the next one starts.
  - **`--no-lorebook`** leaves the lorebook out, for a frontend that has it already from [grimoire](https://github.com/Technologicat/grimoire), so that the LLM is not handed the tool twice.
  - The tools, the transports and every option are described in the server's manual, under [Raven's tools over MCP](raven/server/README.md#ravens-tools-over-mcp-raven-mcp).
- **`raven-check-cuda`** and **`raven-check-audio-devices`** report what the machine offers, which is usually the fastest way to settle an installation question.
- **`raven-bench-devices`** times the speech models on the GPU and on the CPU, and prints the settings that run each on the faster one. See [Choose which GPU to use](#choose-which-gpu-to-use-optional).

The other end-to-end recipes that chain these — [turning a folder of arXiv PDFs into a searchable database](raven/librarian/README.md#turning-a-folder-of-arxiv-pdfs-into-a-searchable-database), and [refreshing that collection when papers get new versions](raven/librarian/README.md#refreshing-a-collection-when-papers-get-new-versions) — are in the Librarian README.

### Converting and repairing

Five tools that **reshape data without judging what is in it**. They change how something is written, never what it says — which is what separates them from `raven-deduplicate`, which decides two records are the same paper, and `raven-siftbib`, which decides one cannot be screened. Those make calls you have to understand and may disagree with; these make none, and that is why undoing a PDF extractor's line-break hyphens sits beside unwrapping a container format.

Reach for one when the data you have is the data you want, in the wrong shape.

**Into BibTeX**, which is what the rest of the pipeline reads:

- **`raven-wos2bib`** converts a Web of Science export.
- **`raven-csv2bib`** converts a spreadsheet, once you have told it which column is which.
- **`raven-pdf2bib`** reads conference abstracts as PDFs and asks an LLM for the fields. The only one of the five that is not deterministic, and its manual says at length why you should check its output.

What each expects of its input, and what it does with a field it cannot read, is in the [paper tools manual](raven/papers/README.md#the-converters--getting-an-export-into-bibtex). They are documented there because that is where the workflow using them lives; what they have in common with the two below is the shape of the job, not the subject matter.

**Text and images:**

- **`raven-dehyphenate`** undoes line-break hyphenation — the `wave-\nlength` that a PDF text extractor leaves behind, rejoined into `wavelength`. It is essentially a command-line endpoint for the [`dehyphenate`](https://pypi.org/project/dehyphenate/) package, and it exists because this is a useful thing to do to extracted text and you do not always want to be inside Python to do it. Raven applies it internally too, on bibliographies at import and through the server's `sanitize` endpoint.
- **`raven-qoi2png`** converts [QOI](https://qoiformat.org/) images to PNG. QOI is a lossless format that encodes and decodes far faster than PNG at a similar size, which makes it a good cache and interchange format and a poor one to hand to anything else — hence a converter.

### The rules these tools apply

The recipes above say what to run. What each tool *decides* — what counts as the same paper, which records are dropped and why, what a merge keeps and what it discards — is in the [paper tools manual](raven/papers/README.md).

Worth reading before you report a number that came out of one of them. A deduplication count and a screening count both end up in a method section, and both are answerable questions.


# Install & run

The Raven constellation consists traditional desktop apps. It needs to be installed.

Currently, this takes the form of installing the app and dependencies into a venv (virtual environment). At least at this stage of development, app packaging into a single executable is not a priority.

Raven is developed and tested on Linux Mint. It should work in any environment that has `bash` and `pdm`.

It has been reported to work on Mac OS X, as well as on Windows (with [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main) to provide Python).

## From source

Raven has the following requirements:

 - A Python environment for running the [PDM](https://pdm-project.org/en/latest/) installer. Linux OSs have one built-in; on other OSs it is possible to use tools such as [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main) to install one.
 - A GPU that PyTorch supports, for running AI models. Raven is developed on NVIDIA (CUDA); Apple Silicon (MPS) and AMD on Linux (ROCm) are supported targets; Intel Arc (XPU) should work but is untested. See [Choose which GPU to use](#choose-which-gpu-to-use-optional).

### Install PDM in your Python environment

Raven uses [PDM](https://pdm-project.org/en/latest/) to manage its dependencies. This allows easy installation of the app and its dependencies into a venv (virtual environment) that is local to this one app, so that installing Raven will not break your other apps that use machine-learning libraries (which tend to be very version-sensitive).

Note that in contrast to many AI/ML apps, which use `conda` to manage the venv for the app, Raven instead uses PDM. The venv creation and management for the app is automatic, but you need a Python environment to run PDM in. That Python environment is used for running PDM **only**. Raven itself will run in the venv created automatically by PDM, which may even have a Python version different from that of the environment where PDM runs.

If your Python environment does not have PDM, you will need to install it first:

```bash
python -m pip install pdm
```

Don't worry; it won't break `pip`, `poetry`, `uv`, or other similar tools.

### Install Raven via PDM

Then, to install Raven, in a terminal that sees your Python environment, navigate to the Raven folder.

We will next initialize the new venv, installing the required Python version into it. This Python will be available for PDM venvs, and is independent of Python that PDM itself runs on.

Raven is currently developed against the minimum supported Python version, so we recommend to install that version, like this:

```bash
pdm python install --min
```

The venv will be installed in the `.venv` hidden subfolder of the Raven folder.

Then, install Raven's dependencies as follows. (If you are a seasoned pythonista, note that there is no `requirements.txt`; the dependency list lives in `pyproject.toml`.)

#### Basic install without GPU compute support

```bash
pdm install
```

This may take a while (several minutes).

Now the installation should be complete.

#### Install with GPU compute support

:exclamation: *This section is for NVIDIA GPUs. For Apple Silicon and for AMD, see the sections that follow it.* :exclamation:

:exclamation: *Using CUDA requires the proprietary NVIDIA drivers, also on Linux.* :exclamation:

```bash
pdm install --prod -G cuda
```

If you want to add GPU compute support later, you can run this install command on top of an already installed Raven.

Installing dependencies may take a long time (up to 15-30 minutes, depending on your internet connection), because `torch` and the NVIDIA packages are rather large (my `.venv` shows 11.1 GB in total).

Now the installation should be complete.

##### CUDA version and the `torch` wheels

The `torch`, `torchvision` and `torchaudio` versions are pinned as a matched set, and installed as **CUDA 12.8** (`+cu128`) wheels from a dedicated PyTorch package index declared in [`pyproject.toml`](pyproject.toml) (the `pytorch-gpu` entry under `[[tool.pdm.source]]`). This is deliberate:

- CUDA 12.8 wheels run on **both** CUDA 12 and CUDA 13 driver stacks — an NVIDIA driver is backward-compatible, and the wheels bundle their own CUDA 12.8 runtime, so they work on any reasonably recent driver (Linux ~R570+). What `nvidia-smi` reports as *"CUDA Version"* is the maximum your **driver** supports, not an installed runtime; you don't need a matching system CUDA toolkit.
- Pinning to the index keeps the CUDA build stable across dependency re-locks. (Without it, a re-lock could silently pull a CUDA-13 `torchaudio` wheel from PyPI while `torch` stays on 12.8, and the mismatched runtime fails to load at import.)

To target a **different CUDA version**, change the `cuXYZ` in that source's URL (e.g. `cu126`, `cu129`) and re-run `pdm lock && pdm install`. Bump the three `torch*` versions in `[project] dependencies` together, deliberately, if you also want a newer PyTorch.

:exclamation: *The `pytorch-gpu` index has Linux and Windows wheels only — no macOS wheels.* On **macOS** (or any platform that index doesn't cover), remove that `[[tool.pdm.source]]` block from [`pyproject.toml`](pyproject.toml) before installing, so `torch` resolves from PyPI instead. :exclamation:

#### Install on an Apple Silicon Mac (M series)

Apple Silicon is a supported target. Install as above, with the `pytorch-gpu` source block removed as described just now.

Removing it is not a downgrade — it is how you get the right wheels. There is no CUDA on Apple Silicon; PyTorch reaches the M series' GPU through **MPS** (Metal Performance Shaders), over the same unified memory the CPU uses, and the MPS builds are the ones on PyPI.

Nothing needs configuring afterwards: Raven's device settings ship set to detect, and on an M-series Mac that finds MPS on its own. See [Choose which GPU to use](#choose-which-gpu-to-use-optional), below, for what it reports and how to pin a backend instead.

#### Install on Linux with an AMD GPU (ROCm)

AMD GPUs are supported on Linux, through PyTorch's **ROCm** builds. Before installing, open [`pyproject.toml`](pyproject.toml), find the `pytorch-gpu` entry under `[[tool.pdm.source]]`, and change its URL to the ROCm index:

```toml
url = "https://download.pytorch.org/whl/rocm7.2"
```

Then install with the plain command, without `-G cuda` — that group holds NVIDIA's libraries, which an AMD machine has no use for:

```bash
pdm install
```

- **No system-wide ROCm install is needed.** The ROCm builds of PyTorch carry their own runtime libraries, and use those even where a system ROCm is present. What they need from the system is the `amdgpu` kernel driver, which ships with the Linux kernel.
- **Your user must be in the `render` group**, which owns the GPU's compute device `/dev/kfd`. Check with `groups`; if it is missing, `sudo usermod -aG render $USER`, then log out and back in.
- **A C++ compiler must be installed**, for its standard library headers: PyTorch's AMD GPU libraries compile some of their code on first use, and need those headers to do it. On Debian and Ubuntu, `sudo apt install g++`. Raven finds the headers by itself, and reports an error at startup if there is no compiler.
- **Check that PyTorch supports your GPU.** Not every AMD GPU is in a given ROCm build. With the venv active, run `raven-check-cuda`: it reports your GPU "via ROCm", names its architecture (a code such as `gfx1100`), and says whether this PyTorch build supports it — and if not, lists the ones it does. If it does not find your GPU at all, look up your GPU's product name (e.g. *Radeon RX 7900 XTX*) in [LLVM's table of AMD GPUs](https://llvm.org/docs/AMDGPUUsage.html#processors) to find its architecture code, and compare it with the list that `python -c "import torch; print(torch.cuda.get_arch_list())"` prints.
- **spaCy, the natural-language analyzer, runs on the CPU.** Its GPU route goes through CuPy, which Raven sets up for CUDA only. Everything else uses the GPU.
- **On an APU, speech synthesis may be faster on the CPU.** Run `raven-bench-devices` to find out; see [Choose which GPU to use](#choose-which-gpu-to-use-optional).
- **`env.sh` has nothing to do** on an AMD machine. It says so and succeeds, so the `bash` wrappers below work unchanged.
- **To use a different ROCm version**, change the `rocm7.2` in the URL, and re-run `pdm lock && pdm install`. The PyTorch versions Raven pins must exist for that ROCm version.

Nothing needs configuring afterwards: PyTorch presents an AMD GPU under ROCm the same way as an NVIDIA GPU under CUDA, and Raven's device detection finds it.

ROCm builds of PyTorch exist for Linux only, so on Windows an AMD GPU is not supported, and Raven runs on the CPU there.

:exclamation: *In general, if a package fails to install, but is not explicitly listed in the dependencies, you can try to find out which package pulls it in, by issuing the command `pdm list --tree`. This shows a tree-structured summary of the dependencies.* :exclamation:

#### Install on Windows (if Windows Defender gets angry)

*Installing Raven does **not** need admin rights.*

- Raven can be installed as a regular user.
  - We recommend [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main) as the Python environment.
- The only exception, that **does** need admin rights, is installing `espeak-ng`, so the TTS (speech synthesizer) can use that as its fallback phonemizer.
  - Raven only ever calls `espeak-ng` from *Raven-server*'s `tts` module, and only for those inputs for which the TTS's built-in [Misaki](https://github.com/hexgrad/misaki) phonemizer fails.
  - In practice, that is for out-of-dictionary words in English, as well as for some non-English languages.

*Using Raven does **not** need admin rights.*

- All the apps are regular userspace apps that you can run as a regular user.

If you get a **permission error** when trying to run `pdm`, try replacing "`pdm`" with "`python -m pdm`".

For example, instead of:

```
pdm install
```

run the command:

```
python -m pdm install
```

This works because PDM is just a Python module. This will be allowed to run if `python` is allowed to run.

Similarly, Raven apps are just Python modules, and can be run via Python, as follows. Full list as of Raven v0.2.9:

```
Command                                Replacement

raven-visualizer                  →    python -m raven.visualizer.app
raven-importer                    →    python -m raven.visualizer.importer_cli
raven-librarian                   →    python -m raven.librarian.app
raven-xdot-viewer                 →    python -m raven.xdot_viewer.app
raven-cherrypick                  →    python -m raven.cherrypick.app
raven-conference-timer            →    python -m raven.conference_timer.app
raven-arxiv2id                    →    python -m raven.papers.identifiers
raven-arxiv2bib                   →    python -m raven.papers.arxiv2bib
raven-arxiv-download              →    python -m raven.papers.download
raven-arxiv-search                →    python -m raven.papers.search
raven-burstbib                    →    python -m raven.papers.burstbib
raven-fixbib                      →    python -m raven.papers.fixbib
raven-deduplicate                 →    python -m raven.papers.deduplicate
raven-fillbib                     →    python -m raven.papers.fillbib
raven-siftbib                     →    python -m raven.papers.siftbib
raven-scopebib                    →    python -m raven.papers.scopebib.cli
raven-checkrefs                   →    python -m raven.papers.checkrefs
raven-dehyphenate                 →    python -m raven.tools.dehyphenate
raven-qoi2png                     →    python -m raven.tools.qoi2png
raven-web                         →    python -m raven.tools.web
raven-mcp                         →    python -m raven.tools.mcpserver
raven-csv2bib                     →    python -m raven.papers.csv2bib
raven-wos2bib                     →    python -m raven.papers.wos2bib
raven-pdf2bib                     →    python -m raven.papers.pdf2bib_cli
raven-server                      →    python -m raven.server.app
raven-avatar-settings-editor      →    python -m raven.avatar.settings_editor.app
raven-avatar-pose-editor          →    python -m raven.avatar.pose_editor.app
raven-check-cuda                  →    python -m raven.tools.check_cuda
raven-check-audio-devices         →    python -m raven.tools.check_audio_devices
raven-bench-devices               →    python -m raven.tools.bench_devices
raven-minichat                    →    python -m raven.librarian.minichat
raven-indexer                     →    python -m raven.librarian.indexer
```


### Check that CUDA works (optional)

Once you have installed Raven with GPU compute support, you can check if Raven detects your CUDA installation:

```bash
raven-check-cuda
```

This command will print some system info into the terminal, saying whether it found CUDA, and if it did, which device CUDA is running on.

It will also check whether the `cupy` library loads successfully. This library is needed by the [spaCy](https://spacy.io/) natural language analyzer (so that too can run on GPU).

Example output:

```
INFO:raven.tools.check_cuda:Raven-check-cuda version 0.2.3
Checking dependencies...
1. PyTorch availability check [SUCCESS] ✅
2. CUDA device availability check [SUCCESS] ✅ (Using NVIDIA GeForce RTX 3070 Ti Laptop GPU)
3. CuPy & CuPyX (for spaCy NLP) [SUCCESS] ✅

System information:
   Python version: 3.10.12
   OS: Linux 6.8.0-109049-tuxedo
   PyTorch version: 2.7.0+cu126
```

### Activate the Raven venv (to run Raven commands such as `raven-visualizer` or `raven-server`)

In a terminal that sees your Python environment, navigate to the Raven folder.

Then, activate Raven's venv with the command:

```bash
$(pdm venv activate)
```

Note the Bash exec syntax `$(...)`; the command `pdm venv activate` just prints the actual internal activation command.

:exclamation: *Windows users note: The command `$(pdm venv activate)` needs the `bash` shell, and will **not** work in most Windows command prompts.* :exclamation:

Alternatively, you can run the venv activation script directly. You can find the script in `.venv/bin/`.

:exclamation: *For Linux and Mac OS X, the script is typically named `.venv/bin/activate`; for Windows, typically `.venv/bin/activate.ps1` or `./venv/bin/activate.bat`.* :exclamation:

Whenever Raven's venv is active, you can use Raven commands, such as `raven-visualizer`.

### Stopgap: run Raven commands from any terminal (bash functions)

By default, Raven commands such as `raven-visualizer` only work when the Raven venv is active in the current shell, and some commands (such as `raven-server`) additionally need `env.sh` and other helper scripts sourced. Until a more permanent solution exists, you can define `bash` functions in your `~/.bashrc` that handle activation transparently, so the commands work right in a fresh terminal.

First, point a variable at your Raven checkout (adjust the path to match your setup):

```bash
export RAVEN_DIR="$HOME/Documents/raven"
```

Then, the pattern for any single Raven command:

```bash
raven-cherrypick() {
    (
        cd "$RAVEN_DIR" &&
        eval "$(pdm venv activate)" &&
        source env.sh &&
        cd - > /dev/null &&
        command raven-cherrypick "$@"
    )
}
```

The subshell (`( ... )`) keeps the activation local to the function call, so it doesn't leak into your interactive shell. `cd - > /dev/null` returns to the original directory before invoking the command, which matters for commands that take paths as arguments (e.g. `raven-cherrypick some/path/`). `command` skips the function lookup so the wrapper doesn't recurse.

For `raven-server`, also source `run-on-internal-gpu.sh` and `no-hammer-hf.sh` if you want the GPU pinning and HuggingFace offline-mode behaviour from the [Quickstart](#quickstart):

```bash
raven-server() {
    (
        cd "$RAVEN_DIR" &&
        eval "$(pdm venv activate)" &&
        source env.sh &&
        source run-on-internal-gpu.sh &&
        source no-hammer-hf.sh &&
        cd - > /dev/null &&
        command raven-server "$@"
    )
}
```

### Activate GPU compute support (optional)

If CUDA support is installed but not working, you can try enabling CUDA (for the current command prompt session) as follows.

With the venv activated, and the terminal in the Raven folder, run the following `bash` command:

```bash
source env.sh
```

This sets up the library paths and `$PATH` so that Raven finds the CUDA libraries. This script is coded to look for them in Raven's `.venv` subfolder.

### Choose which GPU to use (optional)

Raven's device settings ship as `"gpu"`, which is an instruction to detect rather than the name of a device. It probes the backends Raven knows — CUDA (which is also how an AMD card under ROCm presents itself to PyTorch), MPS (Apple Silicon), XPU (Intel Arc), Vulkan (only with a PyTorch built for it; the standard packages do not include it) — takes the one it finds, and says which at startup:

```
get_device_and_dtype: 'gpu' autodetect resolved to MPS (device_string='mps').
```

Raven is developed and tested on NVIDIA GPUs, and also tested on an AMD GPU under ROCm. The other backends are meant to work with no configuration, but we cannot test them all here: **XPU (Intel Arc) has not been tried at all**. If you run Raven on it, a report is welcome whichever way it goes — and if something is broken on yours, please [open an issue](https://github.com/Technologicat/raven/issues).

With one GPU in the machine that is the whole story, and nothing below is needed. To pin a backend rather than detect it, write its device string — `"cuda:0"`, `"mps"`, `"xpu"`, `"vulkan"` — into the config modules named just below. Raven refuses to guess when two different vendors are active at once (an NVIDIA card alongside an Intel Arc, say): it stops and names the candidates, and you pick one the same way.

**A model is not always faster on the GPU, though.** Speech synthesis is the case that turns up: its model is small, and on some machines — an AMD APU with a strong CPU, for one — it runs several times faster on the CPU, while on others the CPU is the slow side. To find out for your machine, run `raven-bench-devices`. It times speech synthesis and speech recognition on the GPU and on the CPU, and prints the lines to put in your `overrides.json` (see [Configuration](#configuration)) to run each on the faster device. Close other GPU work first, such as a local LLM: it slows the GPU timings.

If your machine has multiple GPUs, there are two ways to tell Raven which GPU to use.

If your system *permanently* has several GPUs connected, and you want to use a different GPU *permanently*, you can adjust the device settings in [`raven.server.config`](raven/server/config.py), [`raven.visualizer.config`](raven/visualizer/config.py), and [`raven.librarian.config`](raven/librarian/config.py).

If you switch GPUs only occasionally (e.g. a laptop that sometimes has an eGPU connected and sometimes doesn't), you can use the `CUDA_VISIBLE_DEVICES` environment variable to choose the GPU temporarily, for the duration of a command prompt session.

We provide an example script [`run-on-internal-gpu.sh`](run-on-internal-gpu.sh), meant for a laptop with a Thunderbolt eGPU (external GPU), which forces Raven to run on the *internal* GPU when the external is connected (which is useful e.g. if your eGPU is dedicated for a self-hosted LLM). On the machine where the script was tested, PyTorch sees the eGPU as GPU 0 when available, pushing the internal GPU to become GPU 1. When the eGPU is not connected, the internal is GPU 0.

With the venv activated, and the terminal in the Raven folder, run the following `bash` command:

```bash
source run-on-internal-gpu.sh
```

Then for the rest of the command prompt session, any Raven commands (such as `raven-visualizer`) will only see the internal GPU, and `"cuda:0"` in the device settings will point to the only visible GPU.

### Pin vsync to the right display on multi-monitor setups (NVIDIA + X11)

If you use multiple displays at different refresh rates (e.g. a 60 Hz external monitor alongside a 144 Hz laptop panel), Raven's GUI apps may run at the wrong refresh rate even though vsync is enabled. The symptom: `raven-librarian` (or any other Raven app) reports e.g. 144 FPS (in its `Ctrl+Shift+M` metrics debug window) while its window is actually on a 60 Hz display, wasting large amounts of CPU and GPU.

This is a quirk of the NVIDIA proprietary driver under X11: it picks **one** display to vsync to (by default the X11 primary), regardless of which display the window is actually on. Wayland handles per-output refresh rates correctly.

To pin vsync to the right display on X11, set `__GL_SYNC_DISPLAY_DEVICE` to the output name (as reported by `xrandr --query`) before launching the app:

```bash
__GL_SYNC_DISPLAY_DEVICE=DP-1 raven-librarian
```

Alternatively, make the desired display your X11 primary:

```bash
xrandr --output DP-1 --primary
```

The 4K external desktop monitor is a common case where this matters; on a single-display setup, no action needed.

### Exit from the Raven venv (optional, to end the session)

:exclamation: *There is usually no need to do this. You can just close the terminal window.* :exclamation:

If you want to exit from the Raven venv without exiting your terminal session, you can deactivate the venv like this:

```bash
deactivate
```

After this command completes, `python` again points to the Python in your Python environment (where e.g. PDM runs), **not** to Raven's app-local Python.

If you want to also exit your terminal session, you can just close the terminal window as usual; there is no need to deactivate the venv unless you want to continue working in the same terminal session.


# Configuration

Raven is currently mostly configured via text files - more specifically, Python modules (`.py`) that exist specifically as configuration files.

We believe that `.py` files are as good a plaintext configuration format as any, but in the long term, we aim to have a GUI to configure at least the most important parts.

In the meantime: each part of the Raven constellation has its own configuration file, and there is one more for the settings that belong to the constellation as a whole. Each configuration file is named `config.py`.

In the documentation as well as in the source code docstrings and comments, we refer to these files by their dotted module names. All of them, in the order you are most likely to want them:

- `raven.config` → [`raven/config.py`](raven/config.py)
  - Settings shared by the whole constellation, rather than belonging to any one app.
  - `toplevel_userdata_dir` is where Raven keeps your per-user data. It defaults to `~/.config/raven/`.
  - `GUI_IDLE_FRAMERATE` is the frame rate every Raven GUI app drops to when nothing is happening — twelve frames a second, against the sixty or more an unthrottled window draws. That is the difference between an idle Raven window costing a noticeable share of a CPU core and costing almost nothing. Anything that *is* happening returns the app to full speed at once: moving the mouse, a reply streaming in, an animation playing. So the throttle only ever spends frames nobody is watching.
    - Raise it if a slowly pulsating highlight looks steppier than you would like; lower it to save more. It is one number for all seven GUI apps, so the change reaches every window at once.
    - `GUI_INPUT_ACTIVE_S` is how long an app stays at full speed after you last touched it. Half a second, which is what it takes for tooltips and dropdowns to settle; there is rarely a reason to change it.
  - `CALIBRATION_FPS` is the reference clock everything animated is *tuned* against, and is **25**. It is not a speed Raven runs at — every animation is corrected at run time to whatever frame rate the machine actually achieves, so a slow machine shows a smoother-or-choppier version of the same motion at the same wall-clock speed, never a slower one.
    - What it *is* is the unit the numbers beside it are quoted in. The avatar's `pose_interpolator_step` is the fraction of the remaining distance covered in one frame at 25; its `blink_probability` is per frame at 25; a video postprocessor effect's durations are in frames at 25. Those settings are documented in their own files and read in this unit.
    - **Changing it is coherent but expensive.** Nothing assumes the number — every use is a ratio — so a different value is self-consistent. But it redefines the unit, so every quantity that was tuned against it is then wrong by the same factor and has to be re-tuned by eye. It is written down so the assumption is findable, not because it is a dial worth turning.
- `raven.visualizer.config` → [`raven/visualizer/config.py`](raven/visualizer/config.py)
  - *Raven-visualizer* settings, including plotter and word cloud colors, and word cloud image size.
  - Local AI model loading settings. Used if *Visualizer* is started when *Server* is not running.
- `raven.librarian.config` → [`raven/librarian/config.py`](raven/librarian/config.py)
  - *Raven-librarian* settings, including the AI avatar.
  - LLM configuration for the whole Raven constellation: server URL, system prompt, AI personality settings, text generation sampler settings.
  - The AI avatar has some more separate configuration:
    - Avatar video postprocessor settings are configured separately, in `raven/avatar/assets/settings/animator.json`.
      - Since finding nice-looking settings for the postprocessor requires interactive experimentation, we provide a GUI app for this. Use `raven-avatar-settings-editor` to edit `animator.json`.
    - Avatar emotion templates are shared between all characters and configured separately, in [`raven/avatar/assets/emotions/*.json`](raven/avatar/assets/emotions/).
      - There is usually no need to edit the emotion templates. But if you really want to, you can use the GUI app `raven-avatar-pose-editor`.
    - Avatar image assets are loaded from [`raven/avatar/assets/characters/`](raven/avatar/assets/characters/).
      - The default character (*Aria*, main image [`aria1.png`](raven/avatar/assets/characters/other/aria1.png)), contains an example of the additional cels needed to support all optional features of the animator, as well as the optional chat icon for *Raven-librarian*.
      - **A character declares itself** in a JSON file beside its image, [`aria1.json`](raven/avatar/assets/characters/other/aria1.json), giving the name that `llm_char_name` selects it by — and with it the voice, the personality ([`aria1.md`](raven/avatar/assets/characters/other/aria1.md)) and the chat glyph ([`aria1_icon.png`](raven/avatar/assets/characters/other/aria1_icon.png)). An image with no such file still animates everywhere, but is not a character *Raven-librarian* can pick by name. See [`raven.avatar.characters`](raven/avatar/characters.py).
    - The backdrop image is loaded from [`raven/avatar/assets/backdrops/`](raven/avatar/assets/backdrops).
- `raven.server.config` → [`raven/server/config.py`](raven/server/config.py)
  - AI model settings, except LLM.
  - A low-VRAM variant is also available, for systems with 8 GB or less VRAM. It runs the avatar on the GPU, and everything else on the CPU.
    - `raven.server.config_lowvram` → [`raven/server/config_lowvram.py`](raven/server/config_lowvram.py)
    - To use it, start *Raven-server* as `raven-server --config raven.server.config_lowvram`
  - An avatar-only variant runs just the modules `raven-avatar-settings-editor` needs.
    - `raven.server.config_avatar_only` → [`raven/server/config_avatar_only.py`](raven/server/config_avatar_only.py)
    - To use it, start *Raven-server* as `raven-server --config raven.server.config_avatar_only`
  - A web-tools-only variant runs just web search and page fetch, with no AI models: for a server that only backs `raven-mcp`'s web tools.
    - `raven.server.config_web_only` → [`raven/server/config_web_only.py`](raven/server/config_web_only.py)
    - To use it, start *Raven-server* as `raven-server --config raven.server.config_web_only`
- `raven.client.config` → [`raven/client/config.py`](raven/client/config.py)
  - *Raven-server* URL, shared between all client apps.
  - Audio device selection for voice mode (TTS/STT, i.e. speech synthesizer and speech recognition).
- `raven.papers.config` → [`raven/papers/config.py`](raven/papers/config.py)
  - Settings for the bibliography command-line tools (`raven-arxiv-search`, `raven-arxiv-download`, `raven-deduplicate` and the rest).
  - How Raven talks to arXiv: the API endpoint, the page size, and the delay it waits between requests. **The delay is arXiv's, not ours** — their terms of use require three seconds — so it can be raised but not lowered.
  - The `User-Agent` those requests carry. It names this project and its maintainer's address, which is what arXiv asks for. **Change it if you are running a modified Raven, or running it at volume**: that address cannot answer for what your copy did.
  - What `raven-deduplicate` treats as the same paper: the title similarity it merges at, whether a year may differ, and the instructions the optional AI judge is given.
- `raven.cherrypick.config` → [`raven/cherrypick/config.py`](raven/cherrypick/config.py)
  - *Raven-cherrypick* settings: which GPU thumbnails are built on, the thumbnail sizes offered, and the colors that mark a picked or rejected image.
- `raven.xdot_viewer.config` → [`raven/xdot_viewer/config.py`](raven/xdot_viewer/config.py)
  - *Raven-xdot-viewer* settings, including which GraphViz layout engines the filter offers.
- `raven.conference_timer.config` → [`raven/conference_timer/config.py`](raven/conference_timer/config.py)
  - *Raven-conference-timer* settings: the countdown's font size, the colors, and how much time is left when the counter turns yellow and then red.

The two avatar editors — `raven-avatar-pose-editor` and `raven-avatar-settings-editor` — have no configuration file of their own. They read *Raven-server*'s and *Raven-client*'s, and edit the avatar's JSON assets described above.

The paths are relative to the top level of the `raven` repository (i.e. to the directory this README is in).

## Settings that belong to your machine, not to Raven

Editing the files above works, and it has one flaw: what Raven ships and what *your* machine happens to be end up as the same lines in the same file. The backend URL naming your other box, the audio device that exists only here, your own name — those are yours, and they sit in files that `git pull` will one day want to change underneath you. If you work from a clone, they also show up as modifications every time you look at `git status`.

So you can put them somewhere else instead. Create `~/.config/raven/overrides.json`, keyed by the module names above:

```json
{
    "raven.librarian.config": {
        "llm_backend_url": "http://otherbox.local:1234",
        "llm_user_name": "Kaisa"
    },
    "raven.visualizer.config": {
        "clusters_keyword_method": "llm",
        "gui_config.word_cloud_w": 1024,
        "gui_config.figure_background_color": "white"
    },
    "raven.client.config": {
        "stt_capture_audio_device": "Built-in Audio Analog Stereo"
    },
    "raven.config": {
        "GUI_IDLE_FRAMERATE": 30
    }
}
```

Anything set here wins over the `config.py` that ships with Raven, and the settings that are yours stay yours across upgrades.

**The two files are for different things, which is why this is a split rather than a replacement.** `config.py` stays the place the *documentation* lives — what each setting means, what the other values are, why one was chosen — and it is also a Python file, so it can compute things: a directory built from another directory, a toolbar height from a font size, a setting whose value is a function and has no JSON spelling at all. None of that can move. Your overrides are the other half: short, specific to this machine, and needing no explanation beyond the occasional note. So read `config.py` to find out what you can set, and write `overrides.json` to set it.

Some values JSON has no type for can still be written, because the shipped setting says what kind of value it wants: a path as a string (`~` works), and a color or a size as a list. A Torch data type is written by its name in Torch, as the shipped configs write it — `"devices.embeddings.dtype": "float16"`.

Settings that have no JSON form at all, such as a function, are simply not overridable this way — Raven says so in the log and keeps the shipped value — and neither is a setting Raven *derives* from another, which has to be overridden in its own right. Those stay `config.py` edits.

- **The outer key names the module, and the keys inside it name that module's settings.** They are two levels of the file, not one long name.
- **A dotted name reaches inside a setting that holds other settings**, as deep as it needs to go.
  - `gui_config` in the *Visualizer*'s and *Librarian*'s configs is one of those, so its fields are written `gui_config.word_cloud_w`.
  - The same works for a dictionary's entries, so one device can be moved without restating the rest: `"devices.tts.device_string": "gpu"` in `raven.client.config`. A number used as a key is written as its digits (`PLACEHOLDER_POOL_SIZES.32`), and an item of a list by its position, counting from zero (`TILE_SIZES.2`).
  - Writing a whole dictionary instead *replaces* it, so any entry you leave out is gone. That is how to remove one, and the reason to prefer a dotted name when you mean to change a single entry.
- **A name beginning with `//` is commented out**, and is ignored in silence. JSON has no comments of its own, and a settings file is where you keep the alternative you switch to occasionally as well as the answer you are using today:

  ```json
  "raven.visualizer.config": {
      "clusters_keyword_method": "llm",

      "// note": "the larger white word cloud below is for print articles",
      "// gui_config.word_cloud_w": 1024,
      "// gui_config.figure_background_color": "white"
  }
  ```

  Delete the three characters to switch one on. It works on a whole component too — `"// raven.server.config": { ... }` — and nothing can collide with it, since no setting's name can begin that way.

  **`"// note"` above is the same rule doing a second job**: since *any* `//` key is ignored, one that names no setting at all is a free-form comment. Use it to say why an alternative is kept, which is the thing you will want a year from now and the thing a bare pair of numbers cannot tell you. Give each one a slightly different name (`"// note"`, `"// why"`, `"// see also"`) — they share an object, and JSON has nothing to say about two keys that are spelled the same.
- **Only settings that already exist can be overridden.** A misspelled name is reported in the log and ignored, rather than quietly becoming a setting nothing reads. The same goes for a value of the wrong kind — a word where a number belongs — which leaves the shipped default in place and says so.
- **A mistyped *module* name is the one thing that cannot be reported that way**, since no module would claim it. Raven logs the module names it found in the file when it reads it, so a setting that did not take effect can be traced there.
- **If the file has a syntax error, Raven says so and starts anyway**, on the shipped defaults. It will not refuse to run over a stray comma.
- Settings that Raven *derives* from other settings — the directories built from `toplevel_userdata_dir`, for instance — are worked out before your overrides are read. Override the derived setting itself rather than the one it came from.

For more, see the documentation for the individual constellation components (Visualizer, Librarian, Server).


# Uninstall

```bash
python -m pip uninstall raven-visualizer
```

Or just delete the venv, located in the `.venv` subfolder of the Raven folder.

AI models auto-install themselves elsewhere:

- The THA3 AI animator (of *Raven-avatar*) is auto-installed in the `raven/vendor/tha3/models/` subdirectory of your top-level `raven` directory.

- The dehyphenator AI model (of *Raven-server*'s `sanitize` module) is auto-installed in `~/.flair/embeddings/`.

- The [spaCy](https://spacy.io/) language model (`en_core_web_sm` by default) is auto-installed as a Python package into Raven's own venv, so deleting the venv removes it too.

- All other AI models are auto-installed from *HuggingFace Hub*.
  - These live at the default models cache location of the [`huggingface_hub` Python package](https://pypi.org/project/huggingface-hub/), which is usually `~/.cache/huggingface/hub`.
  - Note that this models cache is shared between many different Python-based AI apps, so removing everything is not recommended.


# Technologies

Raven builds upon several AI, NLP, statistical, numerical and software engineering technologies:

- Semantic embedding
  - AI model: [snowflake-arctic](https://huggingface.co/Snowflake/snowflake-arctic-embed-l).
  - Engine for running embedding models: [sentence_transformers](https://sbert.net/).
- Low-level NLP analysis for keyword extraction: [spaCy](https://spacy.io/).
- High-dimensional clustering: [HDBSCAN](https://hdbscan.readthedocs.io/en/latest/index.html).
- Dimension reduction: [OpenTSNE](https://opentsne.readthedocs.io/en/stable/).
- AI-powered PDF import
  - A large language model (LLM). Links are to the [Unsloth](https://huggingface.co/unsloth) GGUF quants, for their [dynamic quantization](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs); sizes are what the LLM itself needs, so leave room for the avatar and any server modules you run beside it.
    - At least 24 GB VRAM: [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) (**recommended**; mixture-of-experts, and much the faster of the two), [Qwen3.6-27B](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF) (dense, for what the MoE gets wrong), or [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF).
    - 16 GB VRAM: [Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF).
    - 8 GB VRAM (e.g. a laptop with an internal NVIDIA GPU): [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) (punches well above its size class).
    - Not in English? [Gemma 4](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF), which comes in sizes from E4B to 31B.
  - LLM inference server; we develop against [LM Studio](https://lmstudio.ai/), and also support [oobabooga/text-generation-webui](https://github.com/oobabooga/text-generation-webui) (start that one with the `--api` option to let Raven see it).
  - Communication with the LLM inference server: [sseclient-py](https://github.com/mpetazzoni/sseclient).
- File format support
  - BibTeX: [BibtexParser](https://bibtexparser.readthedocs.io/en/main/).
  - Web of Science: [wosfile](https://github.com/rafguns/wosfile).
- Avatar AI animator: THA3 [[code](https://github.com/pkhungurn/talking-head-anime-3-demo)], [[models](https://huggingface.co/OktayAlpk/talking-head-anime-3/tree/main)], [[tech report](https://web.archive.org/web/20220606125507/https://pkhungurn.github.io/talking-head-anime-3/full.html)].
- Many more open-weight small, specialized AI models for tasks such as sentiment classification, dehyphenation, and natural language translation; see [`raven.server.config`](raven/server/config.py) for details.
- Graphical user interface: [DearPyGUI](https://github.com/hoffstadt/DearPyGui/).
  - "Open"/"Save as" dialog: [file_dialog](https://github.com/totallynotdrait/file_dialog), but customized for Raven, bugs fixed, and much added on top — full keyboard operation, a thumbnail grid view, find-as-you-type, sortable view, overwrite confirmation with animated OK button, and more. By now most of that tree is ours.
  - Markdown renderer: [DearPyGui-Markdown](https://github.com/IvanNazaruk/DearPyGui-Markdown), but robustified for multithreaded dynamic use (programmatic creation/deletion of MD text widgets, possibly concurrently).
  - Toolbutton icons: [Font Awesome](https://github.com/FortAwesome/Font-Awesome) v6.6.0.
  - Word cloud renderer: [word_cloud](https://github.com/amueller/word_cloud).

Note that installing Raven will auto-install dependencies into the same venv (virtual environment). This list is here just to provide a flavor of the kinds of parts needed to build a constellation like this.


# Etymology

The name does three jobs at once, which is why it stuck. Jyväskylä once ran *Korppi*, a course-management system built in-house at the university before a commercial product replaced it — "Jyväskylä develops ravens" is the local tradition, cheekily generalized from a single data point. Ravens also collect shiny things, which is precisely what the visualizer does, and that is where the name came from back in the visualizer-only days. And *Corvus* is an actual constellation, which landed retroactively once Raven became a constellation of apps rather than one tool.


# Privacy

We believe in the principle of *privacy first*. Raven is 100% local, and never collects any user data.

Some components store data on your local computer for the purpose of providing Raven's services. For example, *Raven-librarian*'s document database indexes the documents you insert into the database for the purpose of providing the search capability. The data remains in the index as long as the document is in the database. If you remove a document, the index deletes all of its data related to that document.

AI components live on your local installation of *Raven-server*. In general, any data that needs to be processed by an AI component is sent to your local *Raven-server*, and the response is sent back to the client. Communication between the client and the server is **not encrypted**.

It is preferable to run both the client and the server on the same machine, so that your data is never sent over the network. Alternatively, if you can trust the devices on your local network (LAN), you can run *Raven-server* on another machine on that LAN. **Never** connect to *Raven-server* over the internet. Doing so is **not** secure; the server is simply not designed to support that use case.

When the client and the server are on different machines, install the same version of Raven on both. The two are released together, and the API between them may change in any release. What Raven carries forward from one version to the next is your data: an older chat history and app state are upgraded when a newer *Raven-librarian* loads them.

When Raven is installed, like any Python software, it pulls the Python packages it depends on from [PyPI](https://pypi.org/), using standard Python software installation methods. See the [PyPI privacy notice](https://policies.python.org/pypi.org/Privacy-Notice/).

AI models are downloaded from HuggingFace and self-hosted locally. HuggingFace may collect data (e.g. download statistics) when a model is installed; this is beyond our control. See the [HuggingFace privacy policy](https://huggingface.co/privacy).

**Some features exist to reach the network**, and this is what each one sends, and to whom:

- **The arXiv tools** (`raven-arxiv-search`, `raven-arxiv2bib`, `raven-arxiv-download`) send your search query, or the arXiv identifiers you give them, to [arXiv's API](https://info.arxiv.org/help/api/index.html), and download the PDFs you ask for from arxiv.org.
- ***Raven-librarian*'s *Internet* toggle**, on by default, gives the AI two tools. Both run on *Raven-server*, which is where the requests come from.
  - `websearch` sends the AI's search queries to DuckDuckGo, or to Google if `websearch_engine` in `raven.librarian.config` says so.
  - `webfetch` downloads the web pages the AI decides to read. Any public address by default, unless you set `webfetch_allowlist` in the same file to the sites it may visit. What a page says goes into the AI's context, instructions included; read [*Raven-librarian*'s security warning](raven/librarian/README.md#security-warning) before relying on the open default.
  - Turn the toggle off, and the AI is not offered either tool.
- **Filling abstracts from Crossref** (`raven-fillbib`, and `raven-scopebib --fill`) sends every DOI in your bibliography to [Crossref](https://www.crossref.org/). That list says what your review is about. `raven-scopebib` does this only when asked.

The arXiv and Crossref requests carry a `User-Agent` naming Raven and a contact address, as both services ask; see `raven.papers.config` to change it.

Apart from these, Raven reaches the network to fetch the AI models it runs: from HuggingFace, as above, and spaCy's language models through spaCy's own downloader, each the first time it is needed. By default a model load also asks HuggingFace whether a newer version exists; [*Raven-server* can start without that](raven/server/README.md#starting-without-contacting-huggingface-optional).

We run the [Chroma](https://www.trychroma.com/) local search engine backend in its *telemetry off* mode.

To the best of our knowledge, any other packages we use do not collect any telemetry data.

For Librarian, we **strongly recommend** self-hosting a local LLM, so that your conversations never leave your machine. Two backends we can speak for, both of which run quantized GGUF models on your GPU with partial offloading for low-VRAM environments:

- [**LM Studio**](https://lmstudio.ai/) is what we run day to day, and the one to assume if you are following along. It installs as an ordinary desktop application and finds and downloads models for you. It needs a little setup to serve a model to *Librarian*: the [Librarian quickstart](raven/librarian/README.md#quickstart) walks through it.
- [**oobabooga/text-generation-webui**](https://github.com/oobabooga/text-generation-webui) is the open-source alternative, and comes with several inference backends out of the box, including llama.cpp. Installing it asks about as much of you as installing Raven does, which is the fair way to put it — the trade is that LM Studio is closed source and the quicker of the two to get answering, while ooba is open source. Either way there are two things to set up, Raven and a backend.

Either way the model runs on your own hardware, which is the part that matters here.

However, at your choice, Raven should be able to connect to an OpenAI-compatible cloud LLM API (opt-in via `raven.librarian.config`). We do **not** recommend doing so, for privacy reasons; nor is supporting this use case a priority for development. Several different dialects of "*OpenAI compatible*" exist, so some *Raven-librarian* features (such as token count and continuing the AI's message) might not work on backends Raven has not been tested with.


# License

Everything in Raven is open source, under several licenses:

- **2-clause BSD** ([`LICENSE.md`](LICENSE.md)): everything not listed below.
- **AGPL-3.0-only**: `raven.server`, which is all server-side code including the avatar service ([`raven/server/LICENSE`](raven/server/LICENSE)), and `raven.avatar.pose_editor` ([`raven/avatar/pose_editor/LICENSE`](raven/avatar/pose_editor/LICENSE)). These derive from *SillyTavern-extras*, and keep its license.
- **MIT**: `raven.common.video.upscaler`, matching the Anime4K engine it uses; and `raven.common.text.english_stopwords`, a copy of spaCy's English stopword list, under spaCy's license.
- **LGPL-3.0-or-later** ([`raven/common/gui/xdotwidget/LICENSE`](raven/common/gui/xdotwidget/LICENSE)): `raven.common.gui.xdotwidget`, which derives from *xdottir* and through it from Jose Fonseca's `xdot.py`. Its ColorBrewer color schemes carry [their own license](raven/common/gui/xdotwidget/LICENSE_colorbrewer_color_schemes).
- **CC-BY-SA 4.0**: the image assets original to *Raven-avatar*, in [`raven/avatar/assets/`](raven/avatar/assets/).
- **Code adopted from other projects**, in [`raven/vendor/`](raven/vendor/), keeps the licenses it arrived under. See [`raven/vendor/README.md`](raven/vendor/README.md).

**For contributors**: a BSD-licensed module must not import anything from an AGPL-licensed one. The reverse is allowed, the AGPL module then using the BSD code under the BSD license. This is why some avatar-related code lives in `raven.common`.


# Acknowledgements

This work was financially supported by the [gH2ADDVA](https://www.jamk.fi/en/research-and-development/rdi-projects/adding-value-by-clean-hydrogen-production) (Adding Value by Clean Hydrogen production) project at JAMK, co-funded by the EU and the Regional Council of Central Finland.

<p align="center">
<img src="img/jamk_new_industry_en_blue.png" alt="JAMK Institute of New Industry" height="200"/> <br/>
<!-- <img src="img/JYU-logo-en.jpg" alt="University of Jyväskylä" height="200"/> <br/> -->
<img src="img/KSL-logo-en.png" alt="Regional Council of Central Finland" height="200"/> <br/>
<img src="img/co-funded-EU-horizontal.png" alt="Co-funded by the European Union" height="200"/> <br/>
</p>
