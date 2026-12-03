# The Raven coding style

Documents actual patterns observed in the Raven codebase. Adapted from unpythonic's house style — via [an extract made in 2026-02](briefs/reference/unpythonic-style-extract-2026-02.md), which is archived for provenance; unpythonic's maintained style guide lives in [its `CONTRIBUTING.md`](https://github.com/Technologicat/unpythonic/blob/master/CONTRIBUTING.md#style-guide).

## Philosophy

Raven inherits unpythonic's governing principle — *"find pythonic ways to do unpythonic things"* — but sits at a different point on the spectrum. Where unpythonic is a language extension library with deep metaprogramming, Raven is an application project that *uses* unpythonic idioms pragmatically:

- **Be correct.** Handle edge cases. Report errors clearly.
- **Be concise but readable.** No code golf, but no unnecessary ceremony either.
- **Closures over classes** when the state is simple. Classes when the state or interface is complex.
- **Keep it working.** Raven is built quickly and pragmatically. Polish where it matters (architecture, user-facing behavior), tolerate roughness elsewhere.
- **No macros.** Raven uses `mcpyrate` only for its `colorizer` utility. All logic is pure Python.
- **No currying.** `unpythonic.curry` is not used. Standard parameter ordering applies.

## Module structure

Modules follow a consistent layout:

```python
"""Short module description.

Longer explanation where useful.
"""

__all__ = ["public_name1", "public_name2"]

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# stdlib imports
import collections
import threading
from typing import Any, Callable

# third-party imports
import numpy as np

# unpythonic imports
from unpythonic import sym, box, unbox
from unpythonic.env import env

# internal imports (relative)
from ..common import bgtask
from ..common import utils as common_utils
from . import config as librarian_config
```

Key points:

- `__all__` is mandatory and placed immediately after the module docstring, before imports. Populated explicitly.
- Logging setup immediately after `__all__`. The three-line `logging.basicConfig` / `logger = ...` pattern is standard.
- Imports use `from ... import ...` style (not bare `import ...`), except for large namespaces like `numpy`, `torch`, `dearpygui`, and `json`.
  - **What gets imported is the *module*, not the names inside it** — `from ..gui import keyboardmark`, then `keyboardmark.COLOR` at the call site. That is what keeps a use site saying where a name came from.
  - **For a module whose public names are deliberately short, this stops being a preference.** `keyboardmark.COLOR` and `keyboardmark.PULSE_SECONDS` are bare because the module already supplies the noun; `from ..gui.keyboardmark import COLOR` leaves a bare `COLOR` that says neither which colour nor why this widget wears it, which is precisely the information the short name was leaning on the namespace to carry.
- Internal imports use relative paths (`.module`, `..module`).
- No star imports.
- `as` renaming is used sparingly and consistently: `env as envcls` (when `env` is also a parameter name), `config as librarian_config` (disambiguation), `utils as common_utils` / `utils as guiutils` (disambiguation).

### Application entry modules

For top-level app modules (`visualizer/app.py`, `server/app.py`, `librarian/app.py`), a heavier startup pattern is used:

```python
logger.info(f"App-name version {__version__} starting.")

logger.info("Loading libraries...")
from unpythonic import timer
with timer() as tim:
    import argparse
    import threading
    # ... all remaining imports ...
logger.info(f"Libraries loaded in {tim.dt:0.6g}s.")
```

This wraps all imports in a `timer` block to measure and log startup time. Imports go *inside* the `with` block.

## Module size

A guideline and not a limit, and the number is worth less than the reason behind it.

**First, watch the units, because we quote both and they differ by about half.** This codebase runs ~40%
docstrings and comments — deliberately, see *Comments* — so a module's total line count roughly doubles its
SLOC. Measured 2026-08-29: `chat_controller.py` is 5090 lines and **2046 SLOC**; `papers/deduplicate.py` is
1225 lines and 556 SLOC; `papers/bibtex.py` is 831 lines and 341 SLOC. A "5k module" is usually a 2k one
wearing its prose, and shrinking the prose to make a number look better would be the wrong repair.

- Target roughly 300–800 SLOC for a library module. Over that is a prompt to look, not a finding.
- **What you are looking for is whether the layering has gone**, not whether a counter has passed a
  threshold. A 900-SLOC module with no discernible internal structure is worse off than a large one whose
  layers hold, and no line count will tell you which of the two you are holding.
- **`chat_controller.py` is not an endorsement.** It is four times the target, its layers do hold, and it
  is *tolerated for now, until we find a better solution — if ever* (Juha, 2026-08-29). That is a standing
  acknowledgement that nobody has a decomposition worth the disruption, not a demonstration that 5k is
  acceptable when the layering is good. Take a better decomposition if one turns up; do not cite this
  module as licence for the next one.
- **The ~700 figure came from `mcpyrate` and `unpythonic`, and does not transfer unchanged.** There the
  lines are Kolmogorov-hard, and length really is the signal.
  - The tempting next step is to say Raven is the prose-heavy opposite, and that is wrong: **most of
    `chat_controller.py` looks Kolmogorov-hard too** (Juha, 2026-08-29), and it is our largest module.
    Raven has both kinds, so density does not predict the right size either — which is the actual reason
    the guideline cannot be a threshold. `papers/deduplicate.py` at 556 SLOC is genuinely prose-heavy and
    sits inside the target; `chat_controller.py` is dense and sits far outside it; both are where they
    should be.
- App modules run larger, and that is not automatically a debt. As of 2026-08-29 the biggest by total lines
  are `librarian/chat_controller.py` ~5.1k, `librarian/app.py` ~2.6k, `librarian/llmclient.py` ~2.4k, and a
  cluster of `app.py` files around 1.9k (cherrypick, visualizer, avatar settings editor).
- **An `app.py` is GUI layout instantiation and wiring, and that much really is irreducible.** Forty
  distinct widgets with distinct bindings need forty statements; no refactor compresses a description
  below what it describes, so for the wiring part the line count measures the *GUI*, not the code.
  - It compresses in exactly two places. Repetition **across** apps belongs in `raven/common/gui/` as a
    component each app opts into with one call — `filedrop.install(...)` is that chunk of wiring deleted
    six times over. Repetition **within** one app is a loop or a local helper.
  - **Check the premise before leaning on it.** The argument licenses a long `app.py` only to the extent
    the file *is* wiring, and ours may not be: measured 2026-08-29, `visualizer/app.py` has 390 of 1919
    lines mentioning `dpg.`, `cherrypick/app.py` 194 of 1922, `avatar/settings_editor/app.py` 350 of 1916
    — and they hold 58, 54 and 86 functions. That grep is a crude lower bound on wiring (a `with
    dpg.group():` body is wiring too), so it is a hint rather than a verdict. But a file of layout and
    wiring holding eighty functions is mostly holding callback *bodies*, and a callback body is logic.
  - Which is already ruled on elsewhere: anything worth calling from elsewhere, or worth testing, belongs
    in another module (`CLAUDE.md`, "An `app.py` is an OS entry point"). So the order to check an oversized
    `app.py` is logic that is not wiring, then cross-app repetition, then intra-app repetition — and only
    then conclude the GUI is simply big.
- **`visualizer/` is what a resolved case looks like**, and worth contrasting with the one above.
  `app.py` was 4.4k and genuinely a god object — not fine, and nobody pretended otherwise — until it was
  split into `info_panel`, `selection`, `plotter`, `annotation`, `word_cloud`, `entry_renderer` and
  `app_state`. The result is *mostly* fine, which is a real verdict rather than a hedge: `importer.py` at
  595 SLOC is inside the target, `info_panel.py` at 828 is marginal and already flagged as the next split
  candidate, and `app.py` at 1204 is still half again over. Improved and largely settled, with the
  remainder named.
  - **The two large modules got large for different reasons, and that is the useful distinction.**
    Visualizer was an organically grown experiment nobody had stopped to refactor (Juha, 2026-08-29) — the
    size was deferral rather than a decision, and refactoring simply collected the debt.
    `chat_controller.py` was designed with its layers and is large anyway. So one was answerable by
    looking, and the other has been looked at. Worth asking which kind you have before reaching for a
    split: the first kind pays back immediately, and the second may have no better arrangement to move to.
- `raven/librarian/` (~22.8k lines across 20 modules) remains the target architecture — for its layering,
  which is what made it the model, rather than for its per-module line counts.

## Where a utility lives, and when that answer expires

`raven.common.utils` is the grab bag: the home for things with no more proper home. Grab bags balloon into
chaos unless actively mitigated, so it is worth knowing what the mitigation is.

**Ask what the code is *about*, not who calls it.** An operation you cannot describe without naming its
subject belongs with that subject — the surface-syntax BibTeX readers (`header_key`,
`brace_repair_candidates` and friends) are BibTeX, whoever happens to call them. The exception is an
operation that is genuinely general and merely got written the first time somebody needed it here; the tell
is that you *can* say what it does without naming the domain. Number formatting written while doing BibTeX
work is still number formatting.

**But the right answer changes over time, and this is the part worth internalizing.** Those four readers
sat in `common.utils` with a comment explaining that two of their three callers were not paper tooling.
That was correct: there was no `papers.bibtex` module then, and creating one *solely* to host four
commonutil-looking functions is structure for its own sake — Bach. Once `papers.bibtex` existed for its own
reasons, the cost of the proper home dropped to zero and the judgement flipped. Nobody erred; the ground
moved.

**So the trigger is the arrival of a new module, not a periodic audit.** The day a module about X is
created is the day `utils` may already be holding something about X — and nothing prompts anyone to look,
because nothing breaks. That silence is the whole problem: accretion is the passive state, and a grab bag
gets tidier only when somebody goes and looks.

Note none of this is a rule you can apply mechanically, and it should not be turned into one. It is a way
of looking, and the useful residue is the moment to look rather than a procedure for looking.

## Naming

- **Functions**: `lowercase_with_underscores`.
- **Classes**: `PascalCase`, including exception classes.
- **Module-internal symbols**: single underscore prefix (`_update_annotation`, `_macrosteps_count`).
- **"Constants": the casing says who the constant is for**, which is the distinction to get right — it is
  not a matter of taste, and a name in the wrong case is a category error rather than an inconsistency.
  - **lowercase** — a **user-exposed config knob**, following Lisp/unpythonic tradition. These live in a
    `config.py`, and all four of Raven's are lowercase throughout.
  - **`SCREAMING_CASE`** — a **file-local implementation detail**. Padding, a regex, a table the module
    reads and nobody outside it should. The package holds ~290 of these, correctly.

  So a lowercase module-level constant that no user is meant to touch is a category error. Deciding the
  case is deciding whether it is a knob, which is the useful question anyway.

  **The GUI apps' `config.py` files are `SCREAMING_CASE` throughout, and that is right rather than drift**
  — `cherrypick`, `conference_timer` and `xdot_viewer`, about a hundred names between them. What they hold
  is layout geometry and theme, which the app *computes with* (`TOOLBAR_H = FONT_SIZE + 2 *
  DPG_FRAME_PADDING_Y`) rather than reads as a setting. The lowercase config modules hold settings proper:
  model names, URLs, thresholds. Living in a file called `config.py` is not by itself what makes something
  a knob. (Juha, 2026-08-29, declining a rename sweep this entry as first written would have licensed.)

  (This entry previously read "lowercase … `SCREAMING_CASE` is not used", which the codebase contradicted
  about 290 times over. Corrected 2026-08-29.)
- **Sentinel values**: `sym("name")` for human-readable sentinels:
  ```python
  action_ack = sym("ack")
  action_stop = sym("stop")
  status_pending = sym("pending")
  ```
- **Nonce objects**: `gensym("label")` when you need unique identity with readability.
- **Never name a real person or company as the exemplar of a defect.** Not in a commit message, a
  changelog, a brief, a `TODO`, a test fixture or a comment. The bug is ours; they turn up in it because
  a database wrote their name somewhere, and a public repo saying "the record that will not parse is
  *this named researcher*" attributes a fault to somebody who has nothing to do with it. Invent a name
  that has the same shape and move on.
  - **This stops at the tool's own output.** `raven-fixbib` quoting a user's unparseable record back at
    them — `Cannot split the following name ... into parts` — is not naming anybody; it is handing the
    user their own data so they can find the line. Sanitizing *that* would break the diagnostic. The rule
    is about text we author, not text we echo.
  - The failure is that it is invisible after the fact and hard to sweep: the name looks like ordinary
    prose, so it survives every reading. This one was cleaned from the code and the changelog on
    2026-08-28 and found still sitting in a brief and a test fixture a day later.
- **Other people and companies in test data and examples: invent them too.** Names in a fixture, a
  docstring example or a comment are made up — `Bloggs, PhD, MSc, Joan`, `Holm Dahl, Aksel`, `Vantage
  Academic Press`. Real corpora produce the *formats*, so those stay real; the names do not have to.
  - Two exceptions. A **stock example of the shape itself** — ask anyone for a name with a "van" in it
    and they will say `Ludwig van Beethoven` — where using it names the *shape* rather than a person, and
    an invented substitute would be less recognizable for no gain. (Two centuries dead helps; a living
    person is not a stock example of anything.) And a **name that is the fact**: "Elsevier" lemmatizes to
    "elsevi", the `_NN-V` DOI suffix is Springer's convention. Fictionalize those and the sentence stops
    being about anything.
- **Config modules**: Module-level variables, lowercase, with detailed comments.
- **DPG widget tags**: String literals, `snake_case`, commented with `# tag` on the same line for searchability.
- **String quotes**: double, `"like this"`. Single quotes are for the case that earns them — a value that
  itself contains a double quote, where `'he said "no"'` beats escaping. Not a rule anybody should have to
  think about; it exists so that greps for a literal find it. (The omission of this line let the tree drift
  to roughly a third single-quoted; a sweep is filed in `TODO_DEFERRED.md`.)

## User-facing text

Labels, tooltips, help-card rows, status lines — the words a user reads on screen. Different audience from
docstrings and comments, so the rules are their own.

- **Don't wall-of-text the user** (the maintainer, 2026-11-20), in a tooltip, a card or a manual alike. How is
  decided case by case: nesting where the ideas are hierarchical, a headline with the detail beneath it, and a
  paragraph break at a logical whole. The fleet's [`CLAUDE.md`](https://github.com/Technologicat/dotclaude/blob/main/CLAUDE.md) states the rule for all prose.
  - **A tooltip, for instance**, usually names its key right after the description, on the same line or the next.
    One whose keyboard explanation runs to several lines gets a blank line before the keys, as one logical whole:
    the Visualizer's filter selectors.

- **Write grammatical English, articles included.** *"Start a new chat"*, not *"Start new chat"*; *"Copy
  the chatlog to the clipboard"*, not *"Copy chatlog to clipboard"*.

  Instrument panels and help cards do often drop articles, and that telegraphic register is a real
  convention — but it exists to **buy horizontal space**. It is a concession, so make it only where space
  actually demands one. Cramping prose that had room to be correct pays the cost and buys nothing.

- **A UI element's *name* is a name, not a sentence.** The mode toggles read *Thinking*, *Internet*,
  *Documents*, *Chat graph* — no articles, because that is what the checkbox is called. The rule above is
  about labels that describe *an action*.

- **Styling is semantic, not decorative: choose it from what the word *is*, never from what you want to
  stand out.** Where user-facing prose points at a thing, the styling is what says which kind of thing, so
  a reader need not read the sentence to find out. The three below are the whole vocabulary and each has
  exactly one job; a word fitting none of them wants no styling rather than the nearest-looking one.

  **This applies where Markdown is actually rendered** — a help card's prose, and anywhere else going
  through `dpg_markdown`. Tooltips and status lines are plain `dpg.add_text` today, and a tooltip has its
  own convention: the key in square brackets after the caption, `"Load character [Ctrl+O]"`. Writing the
  table's syntax into one would put literal asterisks on screen. That is a fact about where the renderer is
  wired, not a limit — it could be used in a tooltip. Whether it should be is its own question, and it has
  a real cost on one side: `dpg_markdown` is a Python engine that parses the text and builds several
  widgets per run, where `add_text` is one widget. An app has one card and a tooltip on nearly every
  control, so the two differ by how many of them there are rather than by how often either is built.

  | | for | example |
  |---|---|---|
  | **bold**, in the text colour | a key you press | `**Ctrl+S**`, `**Shift+1–9**` |
  | `backticks` | a literal — a path, a filename, a config key, a command | `` `~/.config/raven/` ``, `` `raven-indexer` `` |
  | the highlight colour | a label you have to *find on screen* | the **Documents** checkbox, the **Maintenance** row |

  The highlight is the only one about the screen rather than about the text, which is why a key or a path
  wearing it reads as a different kind of thing from the same key or path elsewhere. It also carries
  emphasis and contrast where a sentence needs it — the xdot viewer's case-sensitivity pair — which is the
  same job from the other side: *this* one, not the others.

  **Backticks draw no background past a card's first page, and write them anyway.** The renderer gives
  inline code a background quad sized from a laid-out read of the text, and a card of two or more pages
  builds every page and hides the ones that are not current — a hidden widget has no metrics, so the quad
  comes out zero-sized. Measured, with the apparatus, in
  `investigations/dpg-markdown-decorations/`. Bold and the highlight colour are unaffected, being
  properties of the text widget rather than something drawn beside it. It is a rendering bug, not a reason
  to reach for a styling that does show: the markup says what the word is, and the day the decoration
  lands the prose is already right. Do not spend the highlight colour on a path to make it visible — that
  would say *go and find this on screen*, which a path is not.

  **Spend the colour sparingly, and judge it by the whole view rather than the sentence.**
  Raven-visualizer's second help-card page is the reference density: noticeably more than that, and a page
  reads as red rather than as having something highlighted in it.

- **Sentence case, never Title Case.** *"Open this help card"*, *"Chat graph"*, *"Message attachments"* —
  capitalize the first word and whatever is a proper noun, and nothing else. This is what the tree already
  does, near enough universally: an audit on 2026-09-09 across Librarian's page names, section headings and
  every hotkey action found one exception, *"Open this Help card"*, since fixed. Recorded so it stays that
  way rather than because it was in doubt.

- **A help-card page is named for what it holds**, not for the role it plays in the card. *Keyboard*,
  *Chat graph*, *Concepts*, *Features* — each says what a reader will find by turning to it, which is the
  only question a page name has to answer, the toolbar showing one name at a time. A name describing the
  page's place in a sequence (*More*, *Reference*, *Page 2*) tells them nothing they did not already know
  from the `2 / 3` beside it.

- **A row must be readable in the order the reader meets it.** A hotkey table sits above the prose that
  explains the view, so an entry that forward-references it explains nothing: *"Do what clicking the box
  does"* asks the reader to already know what clicking does. Say the thing.

- **The same key described twice must read the same both times.** Where a key appears on more than one
  help-card page, the *Action* is one string; only the *Notes* differ, carrying whatever is specific to
  that page. Two spellings of one action read as two features.

- **Nothing in a hotkey table may wrap**, and this one is a hard constraint rather than a preference.
  The card lays the keys out as two column-groups side by side in *one* table, so a row is shared between
  them: a cell that wraps makes that row taller and pushes **both** groups down from there on. The blank
  rows that group related keys then stop lining up, and the grouping is the thing the layout is spending
  its space to achieve.

  So an action or note that does not fit gets **shortened**, not wrapped — and this is the case where
  telegraphic phrasing is bought fairly, since the space really is short. `"Start/stop AI speaking"`
  rather than `"Speak the marked AI message / stop speaking"`. Check it on screen: the column is wide
  enough for roughly thirty-five characters, but that depends on the font, so the only real test is
  looking.

- **A row that varies its neighbour says `"Same, but …"`**, never the full action text again. The
  differentiator goes in the *Action* — `"Same, but backwards"`, `"Same, but jump 10"`, `"Same, the other
  way"` — and *Notes* is left for conditions orthogonal to it (`"Not while typing"`, `"When search field
  focused"`). Both cards already do this throughout; the point of writing it down is that two identical
  Action strings are the failure it prevents. A reader scans that column to see which keys are variants of
  one another, and repeating the text hides exactly the relationship the indentation is asserting.

- **Parallel rows want parallel shape.** Within a group, keep the split between columns consistent —
  `Home` / *"Back to where you are"* / *"Takes you to HEAD"* beside `Ctrl+N` / *"Start a new chat"* /
  *"Takes you to NEW"*, rather than folding one row's destination into its action and the other's into
  its notes.

### A help card cannot be checked by reading its source

Whether a cell wraps depends on column widths the table computes at run time from the content, and a card
has **no scrollbar by design**, so anything past the bottom edge is cut off in silence. The source can be
perfectly correct while the card on screen is missing rows: Raven-cherrypick's omitted its own `F1` row for
as long as it existed, and every reading of `hotkey_info` said otherwise.

**So open it and look**, at every page. Three things, of which the first two are invisible in the source:

1. Rows that are in `hotkey_info` and not on screen — compare the last row of each column-group.
2. Cells that wrap. The column-groups share table rows, so one wrapped cell pushes every group down from
   there and the blank-row grouping stops lining up, which is what that grouping spends its space on.
3. That grouping still lining up across the groups.

Measured 2026-09-14: writing the articles this section asks for into a three-group card at 1400 px made
eight cells wrap; at 1700 px none of them do. **So the first question about a wrapping cell is whether the
card can be wider, not which words to cut** — terse phrasing is a concession bought with horizontal space,
and there is usually space to buy.

### Card size, and what fits itself

Two sizes in `raven.config`, and a card takes one of them rather than a number of its own.
`GUI_HELP_WINDOW_W` / `_H` is for librarian, visualizer and cherrypick; `GUI_HELP_WINDOW_COMPACT_W` / `_H`
for xdot_viewer and the two avatar editors. The conference timer keeps its own, having four keys, and the
file dialog's card is sized to the dialog. (`GUI_MAIN_WINDOW_W` / `_H` is a separate question with a
separate membership — the four apps meant to be worked in all day.)

**A card's width is set by its widest hotkey row, not by how many column-groups it has.** Which is why the
compact size is 1550 against the full 1700 rather than something dramatically smaller: the width follows
the longest *action text*, and *"Focus the emotion preset chooser"* is as long in a nine-key app as in a
seventy-seven-key one. The compact number is the narrowest at which those three tables still do not wrap,
measured on screen — so a card that grows a longer action outgrows it, and the only way to find out is the
standing instruction at the top of this section.

**Narrowing is not the remedy for a card that looks wide for its height.** The fitted height falls with the
width as cells stop wrapping, so the ratio barely moves: xdot_viewer's card fits to 507 px at 1700 and to
456 px at 1500, which is 3.35:1 against 3.29:1. What would change it is fewer column-groups.

**A column-group keeps its Notes column even when every row leaves it empty.** Dropping it would buy real
width — a quarter of xdot_viewer's card is an empty Notes column — and the empty column is doing a job: it
says *this group has no notes*, where a group missing the column would read as somebody having forgotten
it. Settled 2026-09-14; don't re-open it as a width saving.

**The height is a starting value.** `HelpWindow` measures each page offscreen on first show and fits the
card to the tallest, clamping to the viewport and logging if it has to. It is skipped only for a card whose
owner sizes it itself (`on_parked`). Where a page cannot be measured, the configured height stands as a
floor.

### Pages

**Split by scope, not to find room** — though a split usually finds some. Page one is the app's keyboard and
nothing else, so it is a reference a reader can screenshot and keep open beside the app, which is what the
card's header invites and what prose sharing the page takes away. A later page is what the app *does*, read
once. If a page outgrows one screen, add a page rather than cutting the prose.

- **A distinct view or mode with its own keys earns its own page**, with the prose explaining it —
  Librarian's chat graph, Raven-cherrypick's compare mode.
- **The key that *enters* a mode stays on the main page.** Which key reaches a mode is part of the main UI,
  even when a later page explains the mode. Librarian keeps `Alt+G — Chat graph` on its keyboard page.
- **A secondary window's keys go on a *Windows* page**, under the key that opens it, with a prose section on the
  window; the keyboard page keeps the opening key alone. A key that changes what a window shows is the window's,
  wherever it is pressed from (the Visualizer's Shift+F12 steps the histogram's scale from the main window too).
  The Visualizer's word cloud, histogram and importer, and Librarian's audio input and revisions panels, are the
  worked examples (decided 2026-11-30). A row both pages show is defined once and used in both, so the two
  cannot drift.
- **A second page needs the icon font**, and an app that set its fonts up by hand rather than through
  `guiutils.bootup` has not got one. The page buttons are FontAwesome glyphs, which a text font has no
  codepoints for, so all four come out as replacement boxes — `guiutils.setup_icon_fonts` into whatever
  registry the app already has, and pass the result as `themes_and_fonts`. Raven-avatar-pose-editor is the
  one app in the constellation this applied to.

### Prose on a card

Two newspaper columns (`HelpWindow.prose_columns`, sections built by `helpcard.section`); a reader finishes
one column before crossing, so a section belongs wholly to one of them.

A card is mostly nouns pointing at things, so **the three stylings above carry most of the weight here** —
bold for a key, backticks for a literal, the highlight for a label to go and find. A card is also the
densest place they appear, which is where the budget matters: judge the colour by the page.

- **Say what no key table can say.** That is what earns a prose page. Raven-cherrypick's marks *move the
  user's files* into `cherries/` and `lemons/`, and its zoom and pan survive between images of the same
  dimensions — neither is deducible from a key.
- **Say what the app is, and who does the work.** Most of this constellation has a model in it, so *"it
  triages a folder"* is read as a claim that it classifies them.
- **Source it from the code**, not from what the keys imply. Raven-avatar-pose-editor's prose said `Ctrl+S`
  saves a JSON emotion template; `save_image` writes the PNG *and* drops the pose beside it.

### Before you finish

`python scripts/check_hotkey_tooltips.py` asks whether every key is named on the control that triggers it;
an app read through by hand goes in its `SIGNED_OFF` table, after which a newly bound key with no caption
fails the run. `python scripts/check_option_lists.py` asks whether the card offers every key its README
documents. Neither can read the app's key handler, so do that too: a card may legitimately omit keys — the
`Ctrl+Shift+` M/R/T/L debug keys are deliberately off every card, and live in the READMEs.

### A command-line tool's manual has two readers

A person, and an LLM agent running the tool on that person's behalf. The second is not hypothetical: by
2026-10-28 Juha was asking an agent to run Raven's CLI tools, in plain words, more often than running them
by hand. The manuals say so to their readers (`README.md` → *Command-line tools*, and the papers manual's
opening), so they have to hold up to it.

**Write so that the agent can act on the page literally**, because it will. For each tool, say:

- **What it changes in place, and what it writes beside its input** — and under which names.
- **What leaves the machine**, and to where: a DOI list sent to Crossref is a statement of what the review
  is about. `raven-scopebib --fill` is the model.
- **What to check afterwards**, and what a failure looks like when it is not an error message: an audit to
  read, a count that should add up, a file that should exist.

A person reading for the gist skims these and loses nothing. An agent that is not told them has to infer
them, from the code or from guesses, and its report back reads the same either way.

## Interface design

**When designing or changing an interface, check it against two established lists**: Jakob Nielsen's
[ten usability heuristics](https://www.nngroup.com/articles/ten-usability-heuristics/) (Nielsen and Rolf Molich
1990, refined by Nielsen in 1994), and Ben Shneiderman's
[eight golden rules of interface design](https://www.cs.umd.edu/users/ben/goldenrules.html) (*Designing the User
Interface*, 6th ed. 2016, §3.3.4). They overlap almost entirely; Shneiderman adds *universal usability*.

Most of what Raven does already follows from them, written down in other words. Mapped, so that a new design can
be checked against the list rather than against memory:

- **Visibility of system status.** The filter pill and the backend-status pill, the importer's progress. Raven
  narrows it: **status only when something is wrong or not as usual**, so that a status shown means something.
  Leaving "you see all the data" is always visible.
- **Match between the system and the real world.** The weakest of the ten here. *Misc*, *purity* and *cutoff* are
  our vocabulary, explained by tooltips; prefer the user's word where one exists.
- **User control and freedom.** Undo and redo of the selection, Esc to leave anything, **a reset per filter beside
  *Show all***: an exit from one action, not only from everything.
- **Consistency and standards.** One meaning per key across the scopes on screen together, Ctrl+S for save, F1 for
  help, and shared widgets from `raven.common.gui` rather than a copy per app (`CLAUDE.md`, *Hotkeys*).
- **Error prevention.** A control that cannot act is disabled rather than hidden, so nothing jumps; the file dialog
  asks for a second click before overwriting, and refuses a place it cannot write to while the user can still choose
  another.
- **Recognition rather than recall.** Hotkeys named in tooltips, the F1 card, the keyboard mark showing where the
  keys go. **Never make the user remember a state to restore it**: undoing one filter must not mean clearing all
  of them and redoing the rest from memory.
- **Flexibility and efficiency of use.** Keyboard first, and every keyboard action also reachable by mouse:
  reward the curious reader without punishing the casual one.
- **Aesthetic and minimalist design.** Colour only when something has something to say; **nothing jumps**, so a row
  that may appear reserves its height; acknowledgment by a flash rather than a dialog.
- **Help users recognize, diagnose and recover from errors.** Uneven. The command-line tools say what was expected
  and what to do; the GUIs mostly log, which a user never reads. **An error is reported where the user is looking,
  not in a modal box**: a red flash on the control that failed, a line in the window saying why, and the log for the
  details. A box has to be dismissed before anything else can be done, and DPG cannot stack one over a modal dialog
  anyway. **An acknowledgment comes after the fact**: a save flashes green once the file is written, red if it could
  not be, never "Saved" before the write.
- **Help and documentation.** The F1 card for the keys, and the manual for the rest (*User-facing text*, above).
- **Universal usability** (Shneiderman). Expert shortcuts and a path for the newcomer, as above; colour choices that
  read for colour-blind viewers and on light and dark backgrounds are part of it, and open (`TODO.md`, the light
  theme and the colormap).

The open ones are the place to look first when a design session comes round.

## Docstrings

reStructuredText format. Extensive for public API, pragmatic for internals:

```python
def submit(self, function: Callable, env: env) -> Symbol:
    """Submit a new task.

    `function`: callable, must take one positional argument.
    `env`: `unpythonic.env.env`, passed to `function` as the only argument.

           When `submit` returns, `env` will contain two new attributes:

               `task_name`: str, unique name of the task, for use in log messages.

               `cancelled`: bool. This flag signals task cancellation.
    """
```

Patterns:

- One-line summary, then blank line, then details — where *details* means arguments, return value, and
  which cases are handled. Why the shape was chosen, what went wrong the other way, which failure it
  prevents: those go in a comment below the `def`, where the maintainer who needs them is reading. A second
  docstring paragraph that is none of the three is the tell.
- **Don't describe an arrangement the user can change.** Where a thing is one member of a configurable
  set — a filter in a postprocessor chain, a step in a pipeline, a handler in a stack — its docstring
  describes *what must be on which side of it*, never where it currently sits. "The transport wants to be
  downstream of this, the noise being the camera's" stays true however the chain is arranged and tells a
  reader what rearranging would cost; "runs early in the chain" is a fact about today's default that goes
  silently false the moment somebody moves it, and says nothing about what moving it costs. Where the
  interaction is sharp enough to break the effect, say so and say by how much — `postprocessor.crt`
  measures which filters erase a raster and to what degree.
  - The *intent* behind an arrangement is worth writing down and belongs to the thing that owns it:
    the module docstring for a chain, not a paragraph repeated by each member.
- Parameters documented inline with backtick-quoted names and indented descriptions.
- **NOTE** / **CAUTION** markers for gotchas.
- Reference external resources (URLs, other modules) directly in docstrings.
- Module docstrings list what the module contains and where it sits in the architecture.
- Having no docstring is better than having a placeholder — make the absence explicit.

## Comments

**The standard is that prose must be as load-bearing for understanding as the code is for behaviour.**
Not "more comments is better": every line of prose earns its place the way a line of code does, and there
should be no *extra*. (Juha, 2026-08-29.)

Raven errs toward [literate programming](https://en.wikipedia.org/wiki/Literate_programming)
(Knuth, 1984), because dense code makes every reader re-derive the thinking that produced it — the same
objection as to theorem-proof-corollary mathematics monographs, which are excellent for *reference* and
poor for *learning*. Compressing a derivation moves the work from one writer to every reader, and here the
reader is usually the author six months on, or a session with no memory of the last one.

**The ~40% the codebase measures at is an observation, not a target.** It is what load-bearing prose
happens to cost here. Writing to hit a ratio makes the file worse, and two readings to refuse outright:

- *"Prose is cheap, so more of it is free."* It is cheaper per line than dense code, not free — someone
  reading the whole file reads all of it.
- *"Half is prose, so 5k total is really 2.5k."* Size is not bought back that way. Judge a module by its
  SLOC (see *Module size*), and note that a file needing that much explanation is saying something about
  its own complexity.

Comments read like prose and explain *why*, not *what*. The style has personality:

```python
# We do this as early as possible, because before the startup is complete,
# trying to `dpg.add_xxx` or `with dpg.xxx:` anything will segfault the app.

# But display at least one entry from each cluster.
if max_n is not None:
    ...
```

```python
import io  # we occasionally need one of Jupiter's moons
```

Recognized comment markers:

- `# TODO:` for known improvements, often with explanation of tradeoffs.
- `# HACK:` for acknowledged workarounds, with context on why.
- `# tag` on lines containing DPG widget tag string literals.
- `# pragma: no cover` always accompanied by an explanation.

## Horizontal separators

Major sections within a module are separated by:

```python
# --------------------------------------------------------------------------------
# Section title
```

This is used consistently throughout the codebase to visually group related functionality. A shorter variant without a title:

```python
# ----------------------------------------
```

is sometimes used for minor sub-sections within a major section.

## Formatting

- **Line width**: ~110 characters. Can locally go a few characters over for a more pleasing layout.
- **No line breaks in URLs**, even if over 110 characters. URLs must be copy-pasteable.
- **Blank lines**: Play the role of paragraph breaks in prose. Insert when the topic changes, not mechanically (e.g. not "always before `return`").
- **One blank line** after most function and class definitions.
- **Two blank lines** when the topic changes across a major boundary (before a horizontal separator, between classes).
- **f-strings** for all string formatting (not `%` or `.format()`).
- **European punctuation**: One space between full stop and next sentence.
- Timing values formatted with g-format: `f"{tim.dt:0.6g}s"`.

## Function signatures

### Parameter documentation in docstrings

Parameters that need explanation are documented with backtick-quoted names:

```python
def ai_turn(llm_settings: env,
            datastore: chattree.Forest,
            retriever: hybridir.HybridIR,
            head_node_id: str,
            ...):
    """Run the AI's response turn.

    `llm_settings`: Obtain this by calling `raven.librarian.llmclient.setup` at app start time.

    `datastore`: The chat datastore.

    `head_node_id`: Current HEAD node of the chat.
    """
```

### Type hints

Type hints should be used wherever they aid readability, on both public and internal functions.

**Prefer the modern spelling** (PEP 604 unions, PEP 585 builtin generics) over the `typing` aliases:

- `X | None` instead of `Optional[X]`; `X | Y` instead of `Union[X, Y]`.
- `list[X]`, `dict[K, V]`, `tuple[X, ...]`, `set[X]` instead of `List`, `Dict`, `Tuple`, `Set` from `typing`.

Both are available on our baseline (Python 3.11+), read more cleanly, and need no import. `typing` is still the home for things without a builtin spelling — `Any`, `Callable`, `NamedTuple`, `Protocol`, `TypeVar`, etc. — so import those as needed.

```python
def create_node(self,
                payload: Any = None,
                parent_id: str | None = None,
                timestamp: int | None = None) -> str:
```

The codebase is mid-migration from the old `typing`-alias spelling. Write new and modified code in the modern spelling; existing old-style hints can be left as-is unless you're already editing that code (same rule as for adding hints to untyped code).

**Where a docstring names a type, use the same spelling** — `dict | None`, never `Optional[dict]`. One dialect, not two.

Which is a narrower rule than it looks, because a docstring should mostly *not* name a type. The split is by whether a signature already carries it:

- **Parameters: no type in the docstring.** It is two lines up in the signature, and a second copy is a second thing to keep current. Write `` `reasoning_content`: the accumulated thinking trace. `` and stop.
- **Things with no signature: the type belongs in the docstring**, because there is nowhere else it can go. The attributes of a returned `unpythonic.env.env`, the keys of a returned dict, the arguments a callback parameter will be called with — all of these are contracts a reader cannot get from the code above.

```python
    Returns an `env` with the following attributes:

        `n_tokens: int`: Number of tokens emitted by the LLM.
        `phases: dict | None`: Where the wall time went; `None` when the model generated no text.
```

### Keyword-only arguments

Arguments without a standard ordering, or flags, use keyword-only syntax:

```python
def get_entries_for_selection(data_idxs, *, sort_field="title", max_n=None):
```

### Internal parameters

Parameters prefixed with `_` indicate internal use and should not be passed by normal callers:

```python
def reset_undo_history(_update_gui=True):
```

## Error handling

- **Error messages** report what was expected and what was actually received:
  ```python
  raise ValueError(f"Unknown mode '{mode}'; valid values: 'concurrent', 'sequential'.")
  ```
- **EAFP** (try/except) for performance-critical paths and thread-safety. Normal logic uses `if/elif/else`.
- Custom exceptions inherit from the most appropriate base.
- Logging of unexpected situations via `logger.error()` / `logger.warning()` before raising.

## Functional style

### Closures as the primary stateful pattern

State is captured in closure variables, not on objects, when the interface is simple:

```python
def make_copy_entry_to_clipboard(item):
    """Closure factory: create a callback that copies `item` to clipboard."""
    def copy_entry_to_clipboard():
        ...  # uses `item` from enclosing scope
    return copy_entry_to_clipboard
```

This pattern is ubiquitous for DPG button callbacks and event handlers.

### `@call` for scoped temporaries

`unpythonic.call` is used to limit the scope of temporary variables in script-style modules:

```python
from unpythonic import call

@call
def _():
    """Set up some config that requires temporary computation."""
    temp_value = expensive_computation()
    global_state.setting = transform(temp_value)
    # `temp_value` does not leak into module scope
```

### `unpythonic.env` as ad-hoc namespace

`env` from unpythonic replaces ad-hoc dictionaries and simple data classes:

```python
from unpythonic.env import env

llm_settings = env(model="Qwen3-VL-30B-A3B",
                   backend_url="http://localhost:5000",
                   personas={"assistant": "Aria"})

# Access as attributes
print(llm_settings.model)
```

Used throughout for passing related settings as a bundle. Particularly heavy in `llmclient` and `scaffold`.

### `unpythonic.box` / `unbox` for mutable references

When you need to replace an immutable value (like a `numpy` array) from inside a closure or across module boundaries:

```python
from unpythonic import box, unbox

selection_data_idxs_box = box(make_blank_index_array())

# Read
current = unbox(selection_data_idxs_box)

# Write (replace contents)
selection_data_idxs_box << new_array
```

### `unpythonic.sym` for sentinel values

Human-readable sentinel values that are distinct from any data value:

```python
from unpythonic import sym

action_continue = sym("continue")
action_done = sym("done")
status_pending = sym("pending")
status_running = sym("running")
```

These compare by identity (`is`) and print readably.

### Other unpythonic utilities used

- `gensym("label")` — unique identifiers with readable names (e.g. for tree node IDs)
- `timer()` — benchmarking context manager (startup timing, pipeline stages)
- `partition(pred, iterable)` — split iterable by predicate
- `ETAEstimator` — progress tracking in long-running pipelines
- `flatten` — flatten nested iterables
- `memoize` — function result caching
- `dyn` (dynamic variables) — implicit parameter passing through call chains (used in `importer.py` for status callbacks)
- `Values` — multiple named return values
- `islice` — lazy slicing
- `window` — sliding window over iterables

## OOP style

OOP is used when the state or interface demands it:

- **Data structures**: `Forest`, `PersistentForest` (tree storage with persistence)
- **Infrastructure**: `TaskManager` (background task scheduling), `HybridIR` (search index)
- **GUI components**: `DPGChatController`, `DPGChatMessage`, `Animator`, `Animation`
- **Server-side AI modules**: Each module in `raven/server/modules/` follows a consistent pattern with `init_module()`, `is_available()`, and task-specific functions.

```python
class TaskManager:
    def __init__(self, name: str, mode: str, executor: concurrent.futures.Executor):
        """..."""
        self.name = name
        self.mode = mode
        self.executor = executor
        self.tasks = {}
        self.lock = threading.RLock()
```

- `__repr__` / `__str__` implemented for debugging where useful.
- ABCs and metaclasses used only when needed, with detailed comments explaining why.
- **Properties**: Use explicit `property(fget=..., fset=..., doc=...)` instead of the `@property`/`@x.setter` decorator syntax. Define `get_x` and `set_x` as regular methods first, then bind them:
  ```python
  def get_x(self) -> int:
      return self._x
  def set_x(self, value: int) -> None:
      self._x = value
  x = property(fget=get_x, fset=set_x, doc="The x coordinate.")
  ```

## Configuration

Configuration uses Python modules (config-as-code), not YAML/JSON:

```python
# raven/visualizer/config.py

vis_method = "tsne"  # good quality, fast (recommended)

extract_keywords = True

clusters_keyword_method = "frequencies"
# clusters_keyword_method = "llm"
```

Patterns:

- Module-level variables with descriptive comments.
- Commented-out alternatives show available options.
- `devices` dicts map task names to hardware settings (device string, dtype).
- Config imports flow downward: `raven.config` (global) → component configs (`librarian.config`, `visualizer.config`) → modules.
- A shorthand alias is common: `gui_config = librarian_config.gui_config`.
- Prompt templates use `textwrap.dedent("""...""").strip()`.

**A config value does what it says on the tin: the number written is the number used.** When a layout change
means a width has to shrink, change the default — never subtract at the use site, and never wrap the read in
a helper that adjusts it. Two reasons, and the second is why this is a rule rather than a preference:

- **A hidden adjustment breaks anyone who overrides the value.** They set the number the name promises and
  get something else, silently, and only for them — which is the hardest kind of report to act on.
- **The adjustment is invisible where the value is read.** A call site says `gui_config.title_wrap_w` and
  means it; a reader tracing a layout has no reason to suspect a subtraction sitting somewhere else.

The comment beside the value is where the arithmetic goes, naming what else occupies that space — which is
what lets the next person change it correctly. `title_wrap_w=486, # Note there will be the keyboard mark's
dot and two columns of buttons to the left of each item title.` (Juha's correction, 2026-08-28: the first
version of that change subtracted the dot's width in `info_panel`, behind a helper whose name promised the
configured width.)

## Thread safety

### RLock for shared state

All shared mutable state uses `threading.RLock()`:

```python
self.lock = threading.RLock()

def some_operation(self):
    with self.lock:
        ...
```

`RLock` (reentrant) is preferred over `Lock` to allow the same thread to enter nested critical sections.

### Double-check after lock acquisition

For caches and registries:

```python
try:
    return self._cache[key]
except KeyError:
    with self._lock:
        if key not in self._cache:
            self._cache[key] = compute(key)
    return self._cache[key]
```

### Double-buffered GUI updates

Both the tooltip and info panel build new content in a hidden DPG group, then swap atomically:

1. Create new content in a hidden group (background thread)
2. Acquire content lock
3. Hide old group, show new group
4. `dpg.split_frame()` (wait for DPG to render)
5. Delete old group
6. Release lock

Each build gets a unique build number (appended to DPG tags as `_buildN`) for uniqueness.

### Cancellation via flag

Background tasks monitor a `cancelled` flag set by the task manager:

```python
def my_background_work(task_env):
    for item in items:
        if task_env.cancelled:
            return
        process(item)
```

## Background tasks

### `bgtask.TaskManager`

The standard pattern for background work in GUI apps:

```python
from ..common import bgtask

executor = concurrent.futures.ThreadPoolExecutor()  # default: number of CPU cores

# "sequential" mode: new task cancels previous one (for GUI updates)
info_panel_task_manager = bgtask.TaskManager("info_panel", mode="sequential", executor=executor)

# "concurrent" mode: tasks run independently
indexing_task_manager = bgtask.TaskManager("indexing", mode="concurrent", executor=executor)
```

Tasks are submitted with an `env` that receives `task_name` and `cancelled` attributes:

```python
task_env = env(data=my_data, callback=my_callback)
info_panel_task_manager.submit(update_info_panel_worker, task_env)
```

### Event-driven orchestration

High-level operations take optional callbacks for progress reporting:

```python
def ai_turn(llm_settings, datastore, ...,
            on_docs_start=None, on_docs_done=None,
            on_llm_start=None, on_llm_progress=None, on_llm_done=None,
            on_tools_start=None, on_tools_done=None,
            on_nomatch_done=None,
            on_prompt_ready=None):
```

The controller passes closures that update GUI state. This keeps the orchestration layer GUI-agnostic.

## DearPyGui patterns

### Widget tags

All widget tags are string literals (not integer IDs), using `snake_case`:

```python
dpg.add_button(label="Undo", tag="selection_undo_button")  # tag
```

The `# tag` comment marks lines containing widget tag references for searchability.

### Explicit `parent=` from background threads

DPG's container stack is global and not thread-safe. Background threads must always use explicit `parent=`:

```python
# Good: explicit parent, safe from any thread
dpg.add_text("hello", parent=my_group)

# Bad: uses implicit container stack, not thread-safe
with dpg.group():
    dpg.add_text("hello")
```

The `with` block style is fine in the main thread during GUI setup.

### Closure factories for per-item callbacks

Since DPG button callbacks can't receive custom arguments, closure factories are used:

```python
def make_select_cluster(cluster_id):
    def select_cluster():
        update_selection(get_data_idxs_for_cluster(cluster_id), mode="replace")
    return select_cluster

# In GUI setup:
dpg.add_button(label=f"Select #{cid}", callback=make_select_cluster(cid))
```

### `user_data` for widget metadata

DPG widgets store metadata in their `user_data` field as `(kind, data)` tuples:

```python
dpg.add_group(user_data=("entry_title_container", data_idx), parent=...)
```

Predicate functions check the kind for O(log n) lookups:

```python
def is_entry_title_container_group(item):
    ud = dpg.get_item_user_data(item)
    return ud is not None and ud[0] == "entry_title_container"
```

### Hotkey discoverability

Every hotkey must be discoverable through the GUI, on two surfaces:

1. **The help card** (`F1`, via `helpcard.HelpWindow`) — the full keyboard reference.
2. **Tooltips** — every GUI control with a hotkey names it in its tooltip, in brackets:

```python
with dpg.tooltip(btn):
    dpg.add_text("Open folder [Ctrl+O]")
```

This is non-negotiable: surfacing the key right on the control it triggers is how users learn the shortcuts in flow. A feature reachable by keyboard but only listed in the help card is a UX miss — most software in the wild gets this wrong; Raven apps don't.

There is no shared keymap — bindings live in the hotkey handler, and these surfaces mirror them by hand (KISS; hotkeys change rarely). Keep a comment at the hotkey handler reminding the next dev to update both surfaces when adding, removing, or rebinding a key:

```python
# No shared keymap — bindings live here, and the surfaces that make them
# discoverable mirror them by hand (KISS; hotkeys change rarely). If you add,
# remove, or rebind a key, update those surfaces too:
#   - the help card (search "HelpWindow")
#   - any tooltip naming the key (search its bracketed hint, e.g. "[Ctrl+O]")
```

**Positional hotkeys** (keys chosen for physical location, e.g. WASD as an arrow-key alias for one-handed use) are keyboard-layout-dependent — WASD lands at ZQSD on AZERTY, and Z/Y swap on QWERTZ. Until the fleet grows layout-aware remapping, keep positional bindings as *aliases* alongside the layout-independent originals (the arrow keys), never as replacements.

### Never lose the reader's scroll position

**No action in the GUI may cost the user their place, so long as the corresponding new position is
computable.** Not "rarely", and not "except after a rebuild": if it can be worked out where the thing the
reader was looking at has gone, the view goes there. That covers every action, including the ones the app
takes on its own — a message finalizing, a background rebuild, a panel repopulating — and not only the ones
the user asked for.

It is a standard rather than a nicety because the alternative silently punishes reading. A scroll position
is the reader's own state, built by hand, and an app that discards it teaches them not to scroll away —
which in a chat log or a document panel is most of what the thing is for.

**Visualizer's info panel is the worked implementation, and it goes to considerable lengths to keep the
promise** — which is the measure of how seriously the standard is meant, rather than a sign that it was
overbuilt there. `_update_info_panel`'s `scroll_anchor_data`, tags with the build number stripped so an
anchor survives a rebuild, and `_find_next_or_prev_item` to choose a new anchor when the old one no longer
exists. Borrow that shape rather than inventing a second one — a chat message and an info-panel entry are
the same problem in different clothes.

**What it does not license is making a preference retroactive.** A switch that says how the *next* thing
should look has no business rewriting what is already on screen; there the right answer is to change
nothing, and no anchor is needed because nothing moved. Librarian's *Show thinking* is deliberately of that
kind. The standard governs layout changes that *do* happen.

## Layered architecture

### Dependency direction

Dependencies flow strictly downward through layers:

```
Layer 5 - Applications:     app.py
Layer 4 - Controller:       chat_controller.py
Layer 3 - Orchestration:    scaffold.py
Layer 2 - Backends:         llmclient.py, hybridir.py
Layer 1 - Utilities:        chatutil.py, appstate.py
Layer 0 - Foundation:       config.py, chattree.py
```

Each layer only imports from layers below it. No circular dependencies. This pattern (demonstrated in `raven/librarian/`) is the target architecture for all components.

### Server/client split

All ML inference runs in `raven/server/modules/`. Client apps call the server via `raven/client/api.py`. Local fallback is available via `raven/client/mayberemote.py` when the server is not running.

## Testing

Tests use pytest and live in `tests/` subdirectories within each component:

```python
# raven/librarian/tests/test_chattree.py

import pytest
from raven.librarian.chattree import Forest, PersistentForest

@pytest.fixture
def forest():
    return Forest()

@pytest.fixture
def chain(forest):
    """A -> B -> C linear chain."""
    a = forest.create_node(payload="A")
    b = forest.create_node(payload="B", parent_id=a)
    c = forest.create_node(payload="C", parent_id=b)
    return forest, a, b, c

class TestCreateNode:
    def test_create_root_node(self, forest):
        node_id = forest.create_node(payload="root")
        assert forest.nodes[node_id]["parent"] is None

    def test_create_child_node(self, forest):
        parent_id = forest.create_node(payload="parent")
        child_id = forest.create_node(payload="child", parent_id=parent_id)
        assert forest.nodes[child_id]["parent"] == parent_id
```

Patterns:

- Fixtures for common setups (bare forest, linear chain, branching tree).
- Test classes group related tests by feature area.
- Tests use the public API, not internal state (except for verification assertions).
- `pytest.raises` for expected exceptions; `pytest.mark.xfail(strict=True)` for known bugs.
- Test file naming: `test_<module_name>.py`.

## External dependencies

Raven has many dependencies (ML frameworks, GUI toolkit, web server, etc.) — it's an application, not a library. However:

- Don't add dependencies without a reason. Prefer stdlib when reasonable.
- `unpythonic` is a core dependency used throughout.
- `mcpyrate` is used only for its `colorizer` utility (terminal colors). No macros.
- Heavy ML dependencies (`torch`, `transformers`, `sentence-transformers`, `spacy`) are confined to specific modules.
- Vendored dependencies live in `raven/vendor/` with attribution and modification notes.
