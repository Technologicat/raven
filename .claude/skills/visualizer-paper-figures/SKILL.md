---
name: visualizer-paper-figures
description: How to make a paper's figures with Raven-visualizer, scripted through its `--repl` — a dataset of a subset of studies, the map screenshot, and the word cloud — and the traps that make a scripted run fail silently or take the app down. Use when making or remaking figures from a Visualizer dataset for a manuscript, when driving the word cloud or the plot from a REPL session, or when a dataset turns out to lack a word cloud mode.
---

# Paper figures with Raven-visualizer

Recipes for the figures a review paper takes from the Visualizer, each run on 2026-12-10 for the health-education
review (`investigations/health-education-review/`, where the figures and how they were made are recorded).

**The safety rules come first and are not here**: `CLAUDE.md` → *Live GUI testing on a shared desktop* (announce a
launch, `cc-toast` in the launch command, close with `wmctrl -i -c`), and the `live-gui-testing` skill for the
launch-and-wait recipe. Everything below assumes a Visualizer launched with `--repl` and `--log`, with the dataset on
the command line.

## Which code runs

- **A shell without the venv activated** has no `raven-visualizer` on `PATH` and a system `python` that cannot
  import Raven. Call the venv's binaries by path, `.venv/bin/raven-visualizer` and `.venv/bin/python -m
  unpythonic.net.client`; check with `which python` first.
- **The console script runs the main tree's code**, and the running app keeps the code it started with. A change to
  the Visualizer needs a restart to show; reloading a module through the REPL leaves other modules holding the old
  one, so do not.

## The REPL session runs in `app.py`'s namespace: bind nothing it uses

Each piped line executes as if typed into `raven.visualizer.app`. **An import there rebinds the app's own globals.**
`from raven.visualizer import app_state` replaced `app.py`'s `app_state`, the state object, with the module of the
same name; the selection animation broke at once, and the next `open_file` took the app down.

**So bind only names with a prefix nothing in the app uses, and import modules whole:**

```bash
C="timeout 30 .venv/bin/python -m unpythonic.net.client localhost"
printf '%s\n' 'import raven.visualizer.word_cloud as _cc_wc' \
              'import raven.visualizer.plotter as _cc_pl' \
              'import raven.visualizer.app_state as _cc_asm' \
              'print("MODES", _cc_wc.available_modes(_cc_asm.app_state.dataset))' | $C | grep -a MODES
```

- **Every check `print`s**: a statement echoes nothing, so a pipe of assignments looks the same whether it ran or not.
- **`open_file(path)`** is in that namespace already, and loads another dataset into the running app.
- **A reading taken after the namespace was damaged is worth nothing.** With `app_state` clobbered, `open_file`
  stored the new dataset on the module, and the mode check that followed asked about the old one.

## A dataset of a subset of studies

Filter the `.bib` by citation key (keys may contain spaces and colons, so split on `\n@`, not on whitespace), then
import it:

```bash
source env.sh      # the pip-installed CUDA libraries, for spaCy and the embedder when no Raven-server answers
.venv/bin/raven-importer --no-llm --log run.log out.pickle subset.bib
```

- **`--no-llm` imports without the LLM stages**: no LLM grouping, phrase keywords instead of LLM ones. About ten
  seconds for forty records.
- **Never overwrite an existing dataset**; check the output path first.

## The map

- **A dataset grouped by the LLM (`clustering_method = "llm"`) shows as a *Theme map***: one circle per theme, drawn
  at equal aspect from 0.2.12 on. Any other is a *Semantic map*, filling the plot area.
- **For the screenshot**, the human selects what the figure shows (F9 selects everything visible), and the capture
  is the full window: `import -window "$WID" out.png`, `WID` from `wmctrl -l`. That is an unfocused capture, so it
  takes no keyboard.

## The word cloud

```bash
printf '%s\n' 'import raven.visualizer.word_cloud as _cc_wc' 'import raven.visualizer.plotter as _cc_pl' \
  '_cc_wc.gui_config.figure_background_color = "white"' \
  '_cc_wc._last_render_key = None' \
  '_cc_wc.set_mode("words")' '_cc_wc.set_export_size(2048)' \
  '_cc_wc.update(_cc_pl.get_visible_datapoints())' 'print("SUBMITTED")' | $C | grep -a SUBMITTED
sleep 8
printf '%s\n' 'import raven.visualizer.word_cloud as _cc_wc' \
  "_cc_wc.save_to_file('/abs/path/cloud.png')" 'print("SAVING")' | $C | grep -a SAVING
sleep 6; identify /abs/path/cloud.png
```

- **`update(..., wait=True)` does not wait for the render.** `wait` is a debounce — it waits for further input
  before *starting* — and the render runs in the background either way. Save in a separate call once it has had
  time, and check that the file exists: saving too early logs `no word cloud to save` and writes nothing.
- **`save_to_file` is asynchronous too**, hence the second sleep.
- **The background colour is read at render time but is not part of the render cache's key**, so a colour change
  alone re-shows the old cloud. Clearing `_last_render_key` forces the render. A print figure is white; the shipped
  default is dark, for the screen. The colormap's ends are cut to what shows against the background, by itself.
- **`plotter.get_visible_datapoints()`** is "all visible", already filtered as the GUI filters; passing `range(n)`
  would count records a filter set aside.
- **Phrase mode needs keyphrases in the dataset**, and an import grouped by the LLM has none
  (`keyphrase_display` is `None`). `available_modes` says which modes a dataset has; a second import with `--no-llm`
  provides phrases. On a small set of abstracts the phrase cloud may come out as mostly single nouns, adding little
  to the word cloud — look before choosing it.
- **Both modes count British and American spellings, and plurals with their singulars, as one** (0.2.12 on;
  `keyphrases.fold_spellings`, `fold_plurals`).

## The cluster table

Not yet made this way. Add the recipe here once it has been run.
