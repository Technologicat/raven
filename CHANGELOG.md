# Changelog

**Releases:**

- [0.2.12 (in progress)](#0212-in-progress)
- [0.2.11 (4 December 2026) — *"Magellanic Clouds"* edition](#0211-4-december-2026--magellanic-clouds-edition)
- [0.2.10 (6 October 2026) — *"Algol"* edition](#0210-6-october-2026--algol-edition)
- [0.2.9 (24 September 2026) — *"Pleiades"* edition](#029-24-september-2026--pleiades-edition)
- [0.2.8 (7 August 2026)](#028-7-august-2026)
- [0.2.7 (22 April 2026)](#027-22-april-2026)
- [0.2.6 (9 April 2026)](#026-9-april-2026)
- [0.2.5 (3 March 2026)](#025-3-march-2026)
- [0.2.4 (16 December 2025)](#024-16-december-2025)
- [0.2.3 (7 October 2025)](#023-7-october-2025)
- [0.2.2 (13 August 2025)](#022-13-august-2025)
- [0.2.1 (18 June 2025)](#021-18-june-2025)
- [0.1.x and older](#01x-and-older)

## 0.2.12 (in progress)

### Added

#### Raven-arxiv-search

- **A search term can name an arXiv field**: `au:Keskar AND ti:"sharp minima"` finds a paper by its author and a
  phrase of its title. The fields are arXiv's own (`ti`, `au`, `abs`, `co`, `jr`, `cat`, `rn`, `all`); a bare term
  searches the title and the abstract, as before.
- **`-o -` prints the BibTeX to stdout**, for a look at the results without a file, as `raven-arxiv2bib` already did.

#### Raven-visualizer

- **The table export agrees with the map**: it covers the selection, as the word cloud and the histogram do, and with nothing selected, what selecting everything (F9) would; with no display filter set, that is the whole dataset as before.
  - Only the clusters, years or authors those records reach get a row or a section; a cluster the purity or size cutoff shows as Misc goes with the rest, as on the map.
  - A line under the heading says which records are exported and why: the display filters set, and the selection, named as the results of the current search, or as everything passing the filters, where it is that, and counted otherwise.

#### Constellation-wide

- **`pin-gpu.sh` runs Raven on one GPU of several, named by a fragment of its name.** `source pin-gpu.sh 3070` for a
  terminal session, `./pin-gpu.sh 4090 raven-server` for one command, or `largest` and `smallest` by memory. NVIDIA
  and AMD (ROCm); on NVIDIA it pins the GPU by its UUID, so it picks the right card however the system numbers them.
  `run-on-internal-gpu.sh` now uses it.

### Changed

#### Raven-visualizer

- **The word cloud and the histogram have a light/dark background button**, at the left of their toolbars, shared by both windows and remembered between sessions. It replaces the `figure_background_color` setting, which is gone.
- **A map grouped by the LLM is titled *Theme map*, and drawn at equal aspect, so its themes are circles instead of ellipses.** Nearness on it means a shared theme, not similar meaning. Other maps keep the title *Semantic map* and fill the plot area as before.
- **The search field's hint writes the search syntax as you would type it**: `"cat photo"`, `@smith`, `#7`, `~2022`, without quotes around them.

#### Constellation-wide

- **Installing Raven needs no admin rights, and no separate `espeak-ng`.** The TTS's fallback phonemizer comes bundled with its Python dependencies; the docs telling you to install it system-wide were out of date.
- **Web pages come out as better Markdown**: tables as real Markdown tables, quotations as blockquotes, and LaTeX math without escaped brackets.
  - Applies to HTML documents Raven-librarian indexes, and to pages the LLM fetches from the web.
  - From trafilatura 2.4.0, which is now the minimum version.
- **A fetched page says which URL was asked for, when it came from another**, after a redirect or a rewrite such as
  arXiv's abstract page to its HTML rendering: `**Webfetch result for** [https://…](…) (asked for http://…):`.
  In Raven-librarian, and through raven-mcp.

### Fixed

#### Raven-visualizer

- **The outermost points of the map are no longer cut in half at its edge.** Fitting the view leaves a margin around the data.
- **The word cloud's word mode counts a British and an American spelling as one word**, as phrase mode already did, shown in the spelling the selection uses most. *Programme* and *program* now count as one in phrase mode too.
- **Plurals the lemmatizer leaves count with their singular, in both modes**: *-ies* (*methodologies*), and a list of Latin and Greek plurals (*curricula*, *spectra*, *bacteria*), where the singular occurs too. A singular ending in *-s* is no longer folded onto a shorter word: *series* stays apart from *serie*, and *species* from *specie*.
- **A table of the prolific authors keeps its line on the dataset as a whole.** It used to drop that line, and keep the one about themes, which an author does not have.
- **A cluster label or a phrase in the word cloud no longer takes a capital from a proper name it happens to share a word with**: *child* stays lowercase in a corpus mentioning the *Child and Adolescent Trial*, and an acronym seen mostly in the plural (*SDGs*) is capitalized. Datasets get this when imported again.

#### Raven-server

- **When web search cannot start Chrome, the log says why**, and says that it was unavailable rather than "not found": Chrome can be installed and still fail to start, as on a machine busy loading an LLM. The same for Firefox, the fallback.

#### Raven-avatar

- **`raven-avatar-settings-editor`'s recorded audio files now have the right extension.** The audio is FLAC, but the files were named `.mp3`, and the help card said MP3 too.

## 0.2.11 (4 December 2026) — *["Magellanic Clouds"](https://en.wikipedia.org/wiki/Magellanic_Clouds)* edition

### Added

#### Raven-librarian

- **Edited prompt files are picked up while the app runs.** A changed system prompt or character card becomes a new system prompt in the chat graph, and a new chat starts under it. Existing chats keep the prompt they were held under.
- **Agent skills**: procedures written in Markdown, which the AI follows when a task matches, or when a message starts with `/skill-name`.
  - In the [Agent Skills](https://agentskills.io) format, under `skills/` in the user folder. Bundled scripts are not run.
  - The **Skills** toggle (`Alt+K`) and `!skills` in `raven-minichat` switch them on and off. Changes are picked up while the app runs, in a skill folder linked in from elsewhere too.
- **A lorebook**: definitions of your terms, given to the AI when a term comes up in the conversation, so it reads the word the way you mean it.
  - Markdown files under `lorebook/` in the user folder, a section per term; a glossary is one file, and can be a link to one kept elsewhere. Changes are picked up while the app runs.
  - A term is matched as words, in any order, also when joined by a hyphen or an apostrophe ("hydra-tax"), and an entry's links bring the entries they point to. Each definition goes into the chat once per branch, within caps set in `raven.librarian.config`.
  - A word is letters of any script, digits and math symbols such as `∇`. Japanese and Chinese, written without spaces between words, are the exception: a term fires there only where something sets it apart, such as brackets or spaces.
  - A term fires however it is inflected: the AI is asked, in the background, for each term's other forms, in the languages set in `lorebook_languages` (English by default; Finnish adds stems). The answers are kept per model, so switching models asks again.
  - The AI can also look a term up itself. Asking for one that is not there, it gets the entry spelled nearly like it, or the entries whose definitions mention it.
  - The **Lorebook** toggle (`Alt+L`) and `!lorebook` in `raven-minichat` switch it on and off; from a script, `agent.turn(..., lorebook_enabled=True)`.
- **Tools from MCP servers**, beside the built-in ones.
  - List servers in `mcp.json`, in the format other MCP clients use. Both a server *Librarian* starts itself and one reached over HTTP or SSE.
  - The **MCP** toggle (`Alt+M`) and `!mcp` in `raven-minichat` switch them on and off; `allowed_tools` and `disabled` choose per server.
  - A script has them inside `with mcpclient.connected(llm_settings):`, with `agent.turn(..., mcp_enabled=True)`.
  - A server that dies or cannot be started is tried again, and one that keeps failing is left stopped, with a clickable pill above the message field to retry it. Either way the chat carries on.
  - Changes to `mcp.json` are picked up while the app runs.
  - The AI calls these tools without asking first; per-call approval is planned.
- **The context readout counts the tools on offer**, and each mode toggle's tooltip says about how many tokens its tools take up.
- **An edited message can be saved as a new branch**, beside the original rather than over it: **Shift** with the send key (**Ctrl+Shift+Enter** by default), or **Shift+click** on **Save**. The original and everything below it are kept, and the new branch has nothing below it — for asking a different question in place of one already asked.
- **`raven.librarian.sweep`, for asking the same question of every item in a set**, from a script.
  - Each answer goes to a ledger as it arrives, so an interrupted run resumes where it stopped, and failed items are tried again.
  - The ledger is named for the instrument: the question, the model and its quantization, and any setting you declare that the backend cannot report. Change any of them and the run starts a fresh ledger rather than mixing the answers.
  - A backend that goes away, or a model swapped mid-run, stops the run with a message, instead of marking every remaining item as failed.
  - Several items per model call, progress and an ETA for a console or a GUI, and cancelling that reaches the call in flight.
  - `agent.turn`, `agent.ask` and `agent.ask_record` take `maybe_abort`, which is what makes that cancel possible.
  - A run keeps a small state file beside its ledger, and `python -m raven.librarian.sweep DIR` says from it how far each run in a directory has got, while it goes or after it stopped.
- **A setting for whether the AI gets back its thinking from earlier turns**: `llm_retain_thinking` in `raven.librarian.config`, on by default.
  - Off, thinking from before your latest message is no longer sent. Thinking within the current reply, across its tool calls, still is.
  - The context-fill readout now counts the thinking that is sent. It used to count none.
  - Set it to match your model's chat template, which neither *Librarian* nor the backend can see; the README's *Thinking* toggle says how to tell.
  - Left on for a model whose template drops earlier thinking, it is usually noticed from the prompt size the backend reports: the readout then takes the backend's figure, and the log says to turn the setting off.
- **A reply cut off at the token limit says so**, under the reply, with the limit it reached: *[Cut off — the reply reached the token limit of 6400, set by llm_sampler_config.max_tokens in raven.librarian.config]*. It used to look finished.
  - The setting is named only when it is the one that applied; a limit a script chose is shown without it.
  - Unset, the limit is the model's context length. The README's *Configuration* says how to set it.
  - For scripts, `agent.TurnRecord.truncated` says the same, `agent.ask_until` does not accept such a reply however its text reads, and `agent.turn` takes a `max_tokens` of its own.
- **A one-shot question from a script can skip thinking, and carry attachments.** `agent.ask`, `agent.ask_record` and `agent.ask_until` take `thinking_enabled`, `staged_images` and `staged_files`, as `agent.turn` does.

#### Raven-visualizer

- **Search looks in the abstracts and the authors as well as the titles**: a plain query searches each paper's title, abstract and every author, by any part of their name.
  - `@smith` or `author:smith`, `^` or `title:`, and `abstract:` keep a term to one field, and terms of every kind combine: `#1 ~2023 @smith ^hydrogen fermentation`.
  - Parentheses give a prefix several terms, in any order: `^(Fe Mo Cu)`.
  - An author group matches one person, and initials match given names: `@(X.-M. Li)` finds Xiao-Ming Li, not a Li beside an X.-M. Ma.
  - Initials match from the first, `@(Y. Wang)` finding Y.-T. Wang too; in quotes they must be all of them, `@"Y. Wang"` leaving Y.-T. Wang out.
  - A term in double quotes is a phrase, its words in order: `"cat photo"` finds *cat photo* and not *photocatalytic*. Hyphens and spaces count alike, a plural on its last word is left off, and `"fast weight programmer (FWP)"` finds either half.
  - A match is highlighted in the abstract the info panel shows, and a matched author shows in the byline with their given names, in full where the search matched in them, as *Aaltonen, …, J. Smith, … (2021)*; hovering a byline shows the full author list.
  - The plot's tooltip shows each item's authors under its title, the matched ones among them, and where the abstract matched, the stretch around the match.
- **A byline's authors and year are links**: in the info panel, clicking an author searches for that person, by their initials exactly, and clicking the year searches for that year; with Shift, the term is added to the search.
  - Every author a byline names shows their initials, the first one included: *J. Q. Bloggs et al.*
  - Clicking *et al.*, or a *…* standing for authors left out, lists every author, each a link; *fewer* shortens it again.
- **A heading's keywords are links**: in the info panel, clicking a theme or a quoted phrase searches for it, as a phrase in quotes, so the search bar says what was clicked.
  - With Shift, the keyword is added to the search, narrowing it.
- **Export a table of the clusters, or of the years**, for a spreadsheet or an article: each with its size, its purity, its keywords and five example titles, from a toolbar button.
  - As a document with a section per cluster or year (`.docx`, the default, `.odt`, `.md`) or a spreadsheet (`.xlsx`, `.ods`, `.tsv`).
  - It follows the colouring: by size or purity, the clusters are ranked, the largest or the purest first.
  - The example titles are picked from the cluster's core outwards, in meaning, from the records' embeddings, which a dataset now keeps.
  - **Every paper instead**, from the "All papers" types in the save-as dialog, beside the "Representative sample" ones, each saying "of selection" or "in selection" when there is one: a document lists every title per group, the rest last; a spreadsheet becomes a row per paper, with its group, title, authors, year and link.
  - Each paper's DOI, or its URL, goes with it as a clickable link, the example titles' too in a document, in a dataset imported now: the importer keeps them.
  - **Ctrl+T** opens the export, and **Ctrl+Shift+O** opens the folder of the last table exported.
- **A year has keywords of its own**, shown under its heading in the info panel and the tooltip when colouring by year, in a dataset imported with them.
  - **Themes**, the LLM's keywords for the year's studies, without those most years share.
  - **Quoted**, the phrases the year's studies use more than the other years' do, where significantly so.
  - `year_keywords` in `raven.visualizer.config` turns them off at import.
- **Colour the map by author**: *author (A–Z)*, *author (papers)* and *author (focus)* in the *Colour by* selector colour the most prolific authors, counting every author of a paper, and group the info panel and the tooltip by author.
  - At most 100 authors, none with fewer than two papers: `prolific_authors_max` and `prolific_authors_min_papers` in `raven.visualizer.config`. A paper by two of them goes to the more prolific; the rest are *Others*.
  - The same author written with full given names and with initials counts as one, where only one full name fits the initials.
  - The info panel and the tooltip list the authors by how many of the papers shown are theirs, and each byline shows the author whose group the paper is in, in the info panel in the group's colour.
  - *author (focus)* orders them by how focused their work is: the mean similarity in meaning between every two of their papers. In a dataset that keeps the records' embeddings.
- **Colour the map by the clusters' size or purity**, beside cluster and year (**F2**, or the *Colour by* selector).
  - The largest or purest cluster comes first and brightest, in the info panel, the tooltip and the colour bar.
  - In purity mode, the colour bar's columns are the clusters' purities, as the histogram's bars are.
  - The histogram becomes a ranked bar chart, each bar labelled with its cluster's number.
- **The colour bar glows where the selection and the search results are**: a column holding selected records pulses in the selection's colour, and one holding search results in theirs, in the opposite phase as on the map. The larger the share of a column they are, the stronger the glow.
- **A histogram for print**: the selected records per cluster or per year, in the colour bar's colours, in a window of its own, saved as a PNG, a PDF or an SVG.
  - Colouring by year, it spans the years the year filter shows.
  - Colouring by size with some years filtered out, the bars go by their records in the years shown, largest first; each cluster keeps its colour.
  - A *Trend* checkbox fits a trend through the bars, with its statistics, when colouring by year, size or author (papers): a straight line on the linear scale; on the log scale an exponential by year, with the growth per year and the doubling time, or a power law by rank, with its exponent. The adaptive scale shows the log scale's fit, drawn through it.
    - By year, the fit covers the years shown, which it names: narrow the year filter to leave out an incomplete last year.
    - Each fit reports its R² where it was fitted, and its RMS error in records, which is what compares a straight line with a log fit.
  - Colouring by author, **Each coauthor** counts a selected paper for every prolific author on it, as publication metrics often do, rather than once, for its author group; clicking a bar then selects every paper of that author.
  - The window can be resized, and the figure is drawn at its size, so many bars get the width their captions need. A saved figure has the shape the window shows.
  - **Save at** in the window chooses a saved figure's size: as the window shows it, or a height in pixels at the save resolution and an aspect ratio, the text staying the same size in points.
  - While the window is open, **Ctrl+1** to **Ctrl+6** turn its checkboxes on and off, left to right, **Ctrl+Shift+S** steps *Save at* to its next size, and **Ctrl+Shift+O** opens the folder of the last save.
  - **F12** opens and closes it, and **Shift+F12** steps through its height scales: adaptive, which gives the small bars room without flattening the large ones (the histogram adjustment of Ward Larson, Rushmeier and Piatko, 1997), log, and linear.
  - It can write on its axis the counts of the tallest bars and those that cannot be read off it, and each cluster's leading theme under its bar.
  - Clicking a bar selects that cluster or year, a bar with nothing selected in it included, and dragging across bars selects all of them; Shift adds, Ctrl subtracts and Ctrl+Shift intersects, as on the colour bar.
  - Hovering a bar names it in a tooltip, as the colour bar does: its cluster or year, how many of its records are selected out of all of them, and a cluster's purity.
  - Colouring by cluster, size or purity, a second plot below the bars shows every cluster's purity against its size, with the purity and size cutoffs as dashed lines that follow the sliders.
    - The clusters the selection reaches are ringed, and those the cutoffs move to Misc are shown as the Misc filter shows Misc.
    - Colouring by author, it shows each prolific author's focus against their papers instead, for datasets that keep the records' embeddings.
    - Hovering a point names it, with its size and purity, or its papers and focus, and how many of its records are selected.
    - Clicking a point selects the records of each point the tooltip names: a cluster's, or every record an author is on. Shift, Ctrl and Ctrl+Shift combine as elsewhere.
    - The *Dataset analysis* switch in the window turns it off.
  - Its background is the word cloud's, `figure_background_color` in `raven.visualizer.config`, with its text and axes in black or white, whichever stands out more.
  - Both use the part of the colormap that shows against that background, set in `colormap_ranges`, as the plot does for its own: on white, the light end is left out, as the dark end is on black.
- **The word cloud has a Themes mode**, beside phrases and words: the themes the LLM named for the clusters, each sized by how many of the selected studies are in the clusters having it.
  - Offered where the dataset was imported with LLM keywords. **Shift+F10** now steps through the modes the dataset has.
  - **Shared themes**, a checkbox beside the modes, brings back the themes most clusters share, which are left out by default as in the cluster labels. **Ctrl+F10** turns it on and off.
- **`raven-importer` can import without the LLM**, as the GUI importer already could.
  - `--no-llm` leaves out the stages that need one for this run, and tries no backend.
  - `--llm optional` uses the backend if it answers, and otherwise imports with frequency keywords and no summaries, saying so at the end. The default is still to stop before starting when it does not answer.
- **The info panel can be on the right**, with the plot on the left and the toolbar still between them. **Ctrl+Shift+P**, or the new ↔ toolbutton, swaps the sides while the app runs.
  - The app remembers the side when it closes. `--panel-side left` or `right` chooses for one session, over what was remembered.
- **Two more ways for the importer to find the map's clusters**, chosen by `clustering_method` in `raven.visualizer.config`, or for one import by `raven-importer --clustering` or the importer window's new *Clustering* selector. The default is still HDBSCAN on the 2D map.
  - `"agglomerative"` clusters in the embedding space, and in the corpora we have tested places more of the corpus in clusters. Clusters of fewer than 5 records are shown as outliers. The tree is cut at 100 clusters (`clustering_n_clusters`), lowered for a small corpus so that clusters hold at least 10 records on average (`clustering_min_mean_cluster_size`). The map still positions the points, so a cluster can look scattered on it.
  - `"llm"` is for a small corpus: one LLM call groups every record into themes by what it is about. The themes are named, and the map shows one circle per theme. A corpus too large for one prompt is refused before asking. What the collection is for can be given to the model as context: `raven-importer --aim` or `--aim-file`, or the window's aim field.
  - The dataset records which method made it.
- **The Visualizer says how tight its clusters are.** A line above the plot gives the dataset's cluster purity: on average, how many of a clustered record's closest neighbours are in its own cluster. Each cluster's header in the info panel gives its own.
  - The importer measures it in the embedding space, whichever clustering method made the clusters. A dataset imported with an earlier version shows neither; importing it again adds them.
  - A slider beside it shows the clusters below a chosen purity as Misc, on the map and in the info panel, and back again as it moves. The selection is kept.
  - A second slider does the same for clusters below a chosen size. Together they narrow the map to the clusters worth reading: purity 50% and size 20, say, keep in colour the clusters that are both tight and large enough to be a topic, and Misc grayed or hidden sets the rest aside.
- **The Visualizer says how concentrated a dataset's authorship is**, beside the purity: how many authors, the share of them on only one paper, and the Gini coefficient of papers per author, from 0 where everyone is on as many papers towards 1 where a few authors are on most of them.
  - The same line opens a table export.
  - All three depend on the dataset's size; the README explains them, Gini included.
- **Misc can be grayed out or hidden.** A selector above the plot shows the records in Misc in colour, grayed out beneath the rest, or not at all, together with any clusters the cutoffs have moved there.
  - Grayed out is the default, set again for each dataset opened.
  - **F4** and **Shift+F4** step through the three. **Ctrl+M** puts the keyboard on the selector, where the arrow keys, Home and End choose and Esc leaves, as with the combos in Raven's other apps.
  - While anything is grayed or hidden, a pill above the plot and the plot's title say how many records are in focus or on screen. Clicking the pill shows everything again.
  - Only records in colour can be hovered and selected. Selected records that are grayed out or hidden leave the selection, and come back when shown again, unless the selection has changed meanwhile. A **Grayed points selectable** checkbox lets the grayed ones be hovered and selected too.
  - Search still counts the matches it cannot show, as in *"[7 matches, 3 hidden]"*.
- **The Visualizer can show only some years.** Fields above the plot set a range of years, and the records outside it are grayed out or hidden, a record with no year among them.
  - With the keyboard on the year selector (**Ctrl+E**), **Left** and **Right** slide the range a year at a time, keeping its width; with **Shift** they move the first year only, and with **Ctrl** the last. **F5** switches between grayed and hidden.
  - The year filter and the Misc selector apply together: a record is in colour only if both show it.
  - Each filter has a reset of its own, beside the one that shows everything, so one can be undone while the other is kept.
- **A cluster shows its themes, and phrases quoted from its studies.** Where the LLM keyworded a dataset along with the phrases, a cluster's header in the info panel and in the plot tooltip has two lines: **Themes**, the LLM's, which name what the cluster's studies share, and **Quoted**, the phrases, which quote what they say.
  - A theme the LLM gave most clusters is left out, and so is a quoted phrase repeating a theme.
  - A cluster's own themes come before those it shares with other clusters, past its first two shared ones, so the line shows what tells it apart.
  - Themes are written as the studies write them, with an abbreviation they spell out: *reinforcement learning from human feedback (RLHF)*.
  - A tooltip over more than two clusters shows the themes alone, to leave room for the titles.
  - Other datasets show their keywords on one line, as before.
- **Search for `#` and a number to find that cluster**: *#7* finds cluster 7's studies.
- **The word cloud can show phrases.** It now draws the selection's noun phrases by default, each sized by how many of the selected studies use it, with the single words one switch away.
  - Two radio buttons in the word cloud window choose, and **Shift+F10** switches from anywhere. The choice is kept between sessions.
  - Phrases are counted as the cluster keywords are, an abbreviation and its long form being one phrase.
  - A dataset imported before this has words only; import it again for phrases.
- **Select by rectangle or by lasso, as well as by painting**: three buttons beside the *Plotter controls* title choose what a left-drag in the plot does. Rectangle is the default.
  - Shift, Ctrl and Ctrl+Shift add to the selection, subtract from it and intersect with it, as before.
  - A click without a drag picks the records under the cursor, in every mode.
  - A drag can carry on past the edge of the plot, selecting up to the edge.
  - **Ctrl+R** steps to the next mode.
  - The info panel waits for the mouse to rest before showing the new selection: `drag_select_info_panel_wait_duration` during a drag, and `info_panel_wait_duration` otherwise, both in `raven.visualizer.config`.
- **Zoom in and zoom out buttons**, in the *Plotter controls* panel, with *Reset zoom*, which has moved there from the toolbar.
  - Numpad + and − zoom too.

#### Raven-server

- **Every module that loads a model says which**, at `GET /api/<module>/info`: the model's name, and its version where it reports one.
  - For scripts, every `raven.client.mayberemote` service that holds a model carries the same in `model_info`, in either mode: the server's model in remote mode, which its configuration decides, rather than the one asked for.
  - `allow_remote=False` keeps a service local whether or not the server is running, the counterpart of `allow_local=False`: for a result that must not depend on how the server is configured.
- **A web-tools-only config**, `raven-server --config raven.server.config_web_only`: web search and page fetch, and none of the AI models or the libraries they run on, so it takes a small fraction of the memory a full server does. For a server behind `raven-mcp` that does only those.

#### Raven-fixbib

- **A field read as the end of the one before it is split back out**: where the comma after a field went missing, or a stray `{{` … `}}` pair put the next field inside it. A slip of bibliographies kept by hand, where keywords can end up read as the last line of the abstract.
- **A DOI written into the citation key or the `url` is copied into a `doi` field**, where the other paper tools look for it. A hand-built bibliography sometimes uses the DOI as the key itself, as `https://doi.org/…`, `DOI: …` and the like.
  - Nothing is removed: the key and the `url` stay as they were, and a record with a `doi` field already is left alone. `--no-recover-dois` switches it off.

#### Raven-deduplicate

- **A run records itself beside its output, as `<output>_run.toml`, before any work**: inputs, output, audit, options, and the judge's ledgers, backend and models. `--run-file` runs it again, or finishes one that stopped, with nothing to retype; options given with it override it.
- **The audit is an Excel spreadsheet by default**, which opens as it is in any spreadsheet program. `--audit-format ods` or `tsv` writes OpenDocument or TSV, and a path given to `--audit` chooses by its extension.
  - The lines saying which tool and which input go on a second sheet, *Notes*, so the first row of the table is its header.
- **The audit links to each merged paper and carries its full abstract**, so a merge can be checked from the audit alone. The link is by DOI when the record has one, else its `url`.

#### Raven-fillbib

- **New tool: fill missing and truncated abstracts from Crossref**, by DOI. `raven-fillbib corpus.bib` writes `corpus_filled.bib` and an audit.
  - An abstract is replaced only where the record's own is the beginning of Crossref's, so a teaser cut off by a database export is completed, and a different version of the text is left alone and listed for you to look at.
  - Written in LaTeX: italics, bold, super- and subscripts, and a structured abstract's section headings, one paragraph per section. A plain language summary is left out.
  - A second text that a database export appended to an abstract the record keeps — a plain language summary, a graphical abstract, an alternate abstract — is removed, so what comes out is the abstract alone. The audit lists each such record. `--keep-appended` leaves them in.
  - The audit names every record it changed and every one it could not help, with the reason — `no DOI, cannot retrieve` among them.
  - Crossref's answers are kept beside the output, in `<name>.crossref.jsonl`, so a rerun asks only about DOIs it has not seen. `--cache FILE` puts them elsewhere, and `--no-cache` keeps none.
  - Beside each record's abstract the audit shows Crossref's, and how much of the record's text is in it, so the differences that matter sort to the top. A column says what each abstract is like now: present, ending in `...`, or none.
  - The printed summary says what was changed, and then what the abstracts are like after the fill, adding up to the number of records — including how many still have none, and why.
  - The abstracts remain their publisher's or authors' copyright: the filled file is for your own screening, not for publishing.

#### Raven-siftbib

- **`--where` keeps the records whose field compares to a number**, such as `--where 'year>=2022'` for the records a search engine returned from before the search's first year.
  - The comparisons are `<`, `<=`, `>`, `>=`, `==` and `!=`, made as numbers.
  - A record whose field is missing or not a number is removed too, and the audit says which.
- **The audits are Excel spreadsheets by default**, which open as they are in any spreadsheet program. `--audit-format ods` or `tsv` writes OpenDocument or TSV.
  - The lines saying which tool, which input and which criteria go on a second sheet, *Notes*, so the first row of the table is its header.
- **The audit links to each removed paper and carries its full abstract**, so a removal can be checked from the audit alone. The link is by DOI when the record has one, else its `url`.

#### Raven-scopebib

- **New tool: `raven-scopebib`, for setting aside the records of a literature search that are not about what it searched for.**
  - You write the tests in a definition file beside the `.bib`, one per way of being off topic; an LLM answers them for every record, reading the abstract wherever the title does not settle it.
  - The definition can say at length what belongs and what does not (`scope_notes`), which every LLM step reads, the reviewer included.
  - A record is removed only on positive evidence, and a second pass goes over every removal looking for a case that it belongs. Everything it was unsure about goes to one worklist for a person, `03a-CHECK-BY-HAND`, and `raven-scopebib finish` applies the decisions marked there. A row added for a record the run kept or removed outright overrides the run, and each override is listed. Running again after a change to the definition, `--decisions` carries your decisions into the new worklist, a decision the new run goes against first and highlighted; `--set-aside-finished` keeps a finished run's files under a dated name rather than overwriting them.
  - For the records it keeps, it can also record what each one says — the level a study is set at, say — and remove what your rules over those answers rule out.
  - `run --pilot` tries it on 50 records first, with one report to read before committing to the corpus.
  - `--fill` completes truncated abstracts and fills missing ones from Crossref before anything is judged, as `raven-fillbib` does, second texts appended to an abstract included (`--keep-appended` to keep them). Opt-in, since it sends the corpus's DOIs to Crossref.
  - Answers are saved as they arrive, so a run that stops resumes where it was. A record edited since it was answered — an abstract completed by `raven-fillbib`, a title corrected by hand — is asked again, and only it.
  - Every answer is saved, so an interrupted run resumes, and every run writes `run.toml`, which repeats it — with no LLM at all when every answer is saved. Each report names the model behind every step.
  - Before any work, a run works out whether it needs the LLM at all, and if it does, connects at once: a backend that cannot be reached, has no model loaded, or has the wrong one is reported at the start, not an hour in.
  - A backend that stops answering is asked again a few times before the run gives up, so a short network drop costs a pause. One that stays away during the run, or swaps its model, stops it with a message saying why; the reports cover what was settled, and passing the stopped run's `run.toml` back with `--run-file` resumes it, without retyping any of the original options, which by then are stored in the run file.
  - Each run keeps a copy of its definition beside its reports, which its `run.toml` names, so editing the definition for the next run leaves the earlier runs repeatable as they were.
  - `run.toml` is written before anything is asked, naming every step's model and instrument, the steps not yet reached included; so a run that dies partway, by Ctrl+C or a crash, can be resumed the same way.
  - On LM Studio, each step can use a model of its own, `--model STEP=KEY`: the run loads each in turn, by itself, and loads the starting model again at the end.
  - `--replicate` and `raven-scopebib compare` measure how far two runs agree, with Cohen's kappa: the test-retest reliability of the LLM's answers, or one model against another.
  - `raven-scopebib status` says how far a run has got, stage by stage, from its folder or its ledger directory: what is done, what failed, and about how long is left. It reads files only, so it works from another terminal while the run goes, or after it stopped.
  - How to write a definition file, and the rest, is in [the paper tools' manual](raven/papers/README.md#raven-scopebib--telling-which-records-are-about-what-you-searched-for).

#### Raven-checkrefs

- **New tool: `raven-checkrefs`, for checking a bibliography against a reference list written from it** — a manuscript's references, an appendix table, a coauthor's working list. It changes nothing; it writes an audit of where the two disagree.
  - Both ways: the records the document leaves out, and the entries in it with no record behind them.
  - A record is matched by DOI, then by its title appearing whole in an entry. A title spelled differently in the two is *proposed* with a score and the runner-up's beside it, to confirm by hand; the margin between them is what to read it by.
  - The document can be `.odt`, `.docx`, `.pdf`, `.txt` or `.md`, numbered or one entry per paragraph.
  - A failed match often points at a bad field in the `.bib`, such as a placeholder title.
  - See [the paper tools' manual](raven/papers/README.md#raven-checkrefs--does-the-document-still-match-the-corpus).

#### Raven-web

- **New tool: `raven-web`, Raven-server's web search and page fetch from the command line.**
  - `raven-web search QUERY` prints numbered results with title, link and snippet. `raven-web fetch URL` prints a page's main content as Markdown, or as plain text with `--format text`.
  - `--json` prints the server's result as it came, for scripts and agents. Progress goes to stderr, so stdout carries only the result.
  - The exit status says what happened: 1 for no result, 3 for a server that could not be reached or refused the request.

#### Constellation-wide

- **A folder button beside each save opens the folder the file was last saved to**, in the file manager: the Visualizer's word cloud, histogram and table export, and the avatar pose editor's and settings editor's saves. It is disabled until something has been saved there. In the Visualizer, **Ctrl+Shift+O** opens it, from the window the keyboard is in.
- **`raven-mcp` offers Raven's tools to other LLM frontends over MCP**: web search and page fetch through Raven-server, and the lorebook lookup. For Open WebUI, add `http://127.0.0.1:8130/mcp` as an MCP server; for Claude Code, `claude mcp add raven -- raven-mcp --stdio`. The tools are Raven-librarian's own, so they behave as they do there.
- **A long web page can be read in parts.** Raven-librarian's `webfetch` takes `offset` and `length` in characters, as its `fetch_document` does, and a part that stops short of the end says where to read on from. `raven-mcp` returns at most `--max-chars` of a page per call (100 000 characters by default), so a model reads a longer one that way.
- **A web page can be fetched raw**: the response as the site sent it, such as HTML, JSON or wiki markup, with nothing extracted. For an API endpoint or a data file, or where a page's markup is what is wanted. Raven-librarian's `webfetch` lets the LLM choose it, `raven-web fetch` takes `--format raw`, and `raven-mcp` offers it with the rest. A site that refuses a plain request is tried in Raven-server's headless browser, and a type that is not text is refused.
- **AMD GPUs are supported on Linux**, through PyTorch's ROCm builds. Install by pointing the PyTorch package source at the ROCm index; the README's new section *Install on Linux with an AMD GPU (ROCm)* has the steps. Every AI model runs on the GPU except spaCy, which runs on the CPU.
  - A C++ compiler must be installed (`sudo apt install g++` on Debian and Ubuntu): PyTorch's AMD GPU libraries compile some of their code on first use, and need its standard headers. Raven finds them by itself, and reports an error at startup if there is no compiler.
  - `raven-check-cuda` recognizes ROCm, names the GPU's architecture (`gfx…`), says whether the installed PyTorch supports it, and reports the ROCm version PyTorch uses.
  - `env.sh` succeeds on an AMD machine, so the `bash` wrappers the README suggests work there unchanged.
- **`raven-bench-devices` times the speech models on the GPU and on the CPU**, and prints the `overrides.json` lines that run each on the faster one. On some machines, an AMD APU for one, speech synthesis is several times faster on the CPU.
- **The QR code that `--qr` shows can be saved to a file**, for a slide or a poster: `python -m raven.common.gui.qroverlay raven-qr.svg`. PNG, SVG or PDF, chosen by the extension. It is the same code the apps draw, from the same URL.
- **A short network drop no longer fails what was asking Raven-server.** A request that could not reach the server is tried again: twice, a second apart, in the GUI apps and `raven-minichat`, and three times, five seconds apart, in the batch tools (`raven-importer`, `raven-indexer`, `raven-scopebib`, `raven-pdf2bib` and the rest), so an import or an indexing run rides out a Wi-Fi reconnect.
  - Only a request that never reached the server is retried. One that failed after it was sent may have been acted on, and is reported as before. Both budgets are in `raven/client/config.py`.

### Changed

#### Raven-librarian

- **The help card has a Windows page**: the audio input panel's keys and the revision panel's, each under the key that opens it, with what each panel is for. The revision panel's own keys were on no page before.
- **The mode toggles are in two rows.**
  - The first is what the AI may draw on; the second, how it answers and what you see and hear of it.
  - The status lights below them take three lines, and indexing has one of its own.
- **Starts several seconds sooner when it counts tokens with a tokenizer read from a `.gguf`** (`llm_tokenizer_path`, in `raven.librarian.config`).
  - The tokenizer is built once and kept in `~/.config/raven/librarian/tokenizer_cache/` (`llm_tokenizer_cache_dir`); later starts load it from there. Safe to delete; it is rebuilt when the `.gguf` changes.
  - A large document collection also loads faster.
- **API: `raven.librarian.chattree.PersistentForest` and `raven.librarian.appstate.load` no longer save at interpreter exit unless asked.**
  - `autosave` now defaults to `False`.
  - Code that builds its own datastore and relies on the save at exit must pass `autosave=True`, or call `save()`.
  - Librarian and Minichat behave as before.
  - This suits `raven.librarian.agent` scripting and tests, which build datastores of their own and should not have them written out at exit by default.
- **Librarian reads the loaded model from LM Studio's `/api/v1` REST API.**
  - An LM Studio too old to serve it is treated as a generic OpenAI-compatible backend. Chat still works there, but the context window falls back to the default and vision support is not detected.
  - Reloading the same model with different settings, such as another quantization or flash attention toggled, is now followed as a model change.
  - The per-turn note telling the model which model it is names its quantization, and states the context length once rather than twice.

#### Raven-visualizer

- **In the info panel, an item's wand button is now above its arrow**, so that the buttons read by row: the first acts on the item's cluster (back to its top, select it), the second on the item itself (copy it, search for it), beside its title.
- **The plot's tooltip lists the search matches first, then the selected items**, when more items are under the mouse than it lists.
  - How many it lists follows the window's height, at most `max_titles_in_tooltip`, in `raven.visualizer.config`.
- **The word cloud window can be resized, and the cloud is drawn to fill it**: laid out once per selection, it is drawn from that layout at any size, so a resize is quick and every size shows the same cloud.
  - **Save at** in the window chooses a saved PNG's size, 512 to 2048 pixels square; **Ctrl+Shift+S** steps it to the next size.
  - `word_cloud_layout_size`, in `raven.visualizer.config`, sets the size it is laid out at, which decides how many words fit. It replaces `word_cloud_w` and `word_cloud_h`; an override of those is reported in the log as naming nothing.
- **The word cloud's background setting is renamed `figure_background_color`**, in `raven.visualizer.config`, as the histogram shares it; it was `word_cloud_background_color`. An override of the old name is reported in the log as naming nothing.
- **The help card has a Windows page**: the word cloud, the histogram and the importer, each with the keys that work inside it. The keyboard page keeps the keys that open them.
- **An abbreviation most of the papers define is shown after its long form**, as in *fast weight programmer (FWP)*, where the long form showed alone; the papers may write either. For datasets imported from now on.
- **Within each cluster, the info panel and the plot's tooltip list papers in reference-list order**: by authors, then year, then title, where they were by title.
  - A paper with no authors is listed by its title in their place, as a reference list puts it, and an undated one after the dated ones by the same authors.
  - Accents do not move a name to the end: *Sá* comes before *Sipos*.
- **The semantic map keeps the dataset's topical structure much better.** With `vis_method = "tsne"`, the default, the map is now fitted on every record, where before it was fitted on a sample and the rest of the records placed by that fit.
  - On a corpus about a single topic, the sample was thin, and records of one cluster could end up spread across the whole map.
  - `vis_method = "umap"` is unchanged.
- **Cluster keywords are noun phrases, and say what each cluster is about.**
  - Where the keywords were single words, *palm, mill, effluent*, they are now phrases such as *palm oil mill effluent*. The first says what the cluster is about, and the rest how it differs from the others.
  - An abbreviation and its long form count as one keyword, spelled out where the papers define it each time they use it.
  - So do spellings that differ only by a hyphen or a space, *chain-of-thought* and *chain of thought*, *bit-width* and *bitwidth*.
  - Keywords are capitalized as the papers capitalize them: *Solomonoff induction*, *LoRA*. This applies to LLM keywords too, which lose their random title case.
  - This is `clusters_keyword_method = "phrases"`, the new default and the fallback when no LLM backend answers, in [`raven.visualizer.config`](raven/visualizer/config.py). It needs no LLM.
  - It replaces `"frequencies"`, which an import now refuses, saying what to write instead.
  - Datasets imported before keep their keywords; import again for the new ones.
- **Cluster keywords can combine an LLM and the phrases**, with `clusters_keyword_method = "hybrid"`: the LLM's first keywords name the cluster's theme, and the phrases that add something new follow, quoting the papers.
  - It needs an LLM backend, and falls back to `"phrases"` without one, as `"llm"` does.
  - `clusters_keyword_hybrid_llm_count`, in [`raven.visualizer.config`](raven/visualizer/config.py), sets how many of the LLM's keywords lead; 2 by default.
- **An import stopped part way asks the LLM only what it has not asked yet.** Cluster keywords and summaries are kept as they arrive, and an import run again reuses them; another model, or anything that changes a prompt, asks again.
- **The importer keeps its caches in a folder named after each BibTeX file**, beside it: `mydata/` for `mydata.bib`, where the `mydata_embeddings_cache.npz` and `mydata_nlp_cache.pickle` beside it used to be.
  - The old cache files are not read any more, so the first import of a file computes them again. Delete them when convenient.
- **LLM cluster keywords are given the cluster's phrases as evidence**, with their shares, beside the papers the prompt holds, which for a large cluster are a sample.
  - The keywords stay the LLM's own, and are better grounded in what the whole cluster says.
  - `clusters_llm_keyword_evidence`, on by default, in [`raven.visualizer.config`](raven/visualizer/config.py).
- **The LLM is asked for up to fifteen keywords per cluster.** The label shows six; the dataset keeps them all.

#### Raven-deduplicate

- **`--judge` keeps its answers in ledgers, in a directory beside the output (`--ledgers DIR`), in place of the JSONL file `--judge-state` named.** A ledger is kept per question and model, so answers another model gave are never read as this one's, and a record edited since it was asked is asked again. The run file records which model each question was asked with, and a re-run reads that model's answers, with no backend needed; one resumed with another model loaded is refused, naming both.
  - A backend that drops out mid-run is waited for, and one that stays away or changes model stops the run, saying so; running again resumes. Before, every remaining batch failed in turn.
  - A state file from an earlier version is not read: the questions in it are asked again.
- **A `--judge` run whose answers are all saved no longer needs a backend.** It reads them from its ledgers and connects only if there is something left to ask, so re-running a finished deduplication works with no LLM running.
- **The audit's default name is `<output>_audit.xlsx`**, where v0.2.10 wrote `<output>_audit.tsv`. `--audit-format tsv` keeps the old name.

#### Raven-siftbib

- **The audit's default name is `<name>_removed.xlsx`**, where v0.2.10 wrote `<name>_removed.tsv`. `--audit-format tsv` keeps the old name.

#### Raven-pdf2bib

- **A run is resumable by running it again, and the output files are rewritten from what it has learned.**
  - Each PDF's fields go to a ledger as they arrive, `pdf2bib-<slug>-<instrument>.jsonl`, beside the `-s` file or in the new `--ledger-dir`. A re-run asks only what is not yet answered.
  - **`-s` and `-f` are rewritten at the end of every run**, from everything the ledger holds, where they used to be appended to. Give them files of their own.
  - The ledger is named for the prompts, the model and its quantization, and the new `--declare`, for settings the backend cannot report. Changing any of them starts a fresh one.
  - Changing a conference option such as `--year` needs no re-asking: the options are applied when the files are written.
- **A document comes out done, flagged, or with no usable answer**, which used to be lumped together as failed.
  - Flagged, a person should look: the entry goes to `-f`, as failures used to.
  - No usable answer, a step stayed empty through its attempts: no entry, it is listed at the end of the run, and the next run asks again.
  - `-r` now applies to every step, the title included.
- **The run stops when the LLM backend goes away or its model changes**, saying why, and names the model before it starts. `-o` and `-of` still sort the PDFs, but resuming no longer depends on them.
- **Every model call is kept**, replies included, in a `-traces.jsonl` beside the ledger.
- **`--reask-flagged` and `--reask NAME …` ask the LLM again** about every flagged document, or the ones named. One that comes back clean counts as done, and its PDF moves from `-of` to `-o`.

#### Constellation-wide

- **A save dialog refuses a place it cannot write to**, saying why in the dialog, and stays open for another choice: a folder without write permission, a folder that does not exist, or a read-only file.
- **The apps and tools that talk to Raven-server take much less memory while the server is up.** `raven-dehyphenate`, `raven-pdf2bib` and `raven-indexer` take a fraction of what they did; `raven-minichat` and Raven-librarian most of a gigabyte less.
  - They no longer load the AI libraries for a local fallback they are not using. One that does fall back, the server being unreachable, loads them as before.
  - After an upgrade, restart Raven-server too: the document search in `raven-indexer`, `raven-minichat` and Raven-librarian needs a server of the same version, and says so if it is older.
  - Not yet Raven-visualizer and `raven-importer`, whose importer uses those libraries itself.
- **A Reddit address is fetched as given**, no longer redirected to `old.reddit.com`, which now sends a visitor who is not logged in to a login page. Reddit cannot currently be read without logging in, by either route, so a fetch of it fails as before, now naming the address that was asked for.
- **A fetched web page keeps its links**, with their targets, in Raven-librarian's `webfetch` and in `raven-web fetch`. A page whose content is mostly where it links to, a list of sources or a disambiguation page, was useless without them. A page comes out somewhat longer for it; where that matters, the LLM can ask for plain text instead, without the links, in Raven-librarian and through `raven-mcp` alike.
- **The PyTorch package source in `pyproject.toml` is named `pytorch-gpu`**, where it was `pytorch-cu128`, as it now serves AMD GPUs too. It is the same entry; instructions that name it, such as removing it on a Mac, mean this one.
- **spaCy's language model is downloaded on first use, not at install.** The first run that needs it fetches it, as the other AI models already are, and installs it into Raven's venv.
- **For scripts: the `raven.client.mayberemote` services take their arguments by name only**, `allow_local=True` rather than a bare `True`. A script passing them positionally needs the names added.
- **Batch work rides out about a minute of an unreachable Raven-server**, trying again after 5, 15 and 45 seconds, where it gave up after 15.
  - That includes an import started from Raven-visualizer's window and document indexing inside Raven-librarian, which used to get the few seconds an interactive app allows. A search, a voice message and the avatar keep that short wait.
  - The command-line tools that use the server had the longer wait already, and now wait longer still.

### Fixed

#### Raven-librarian

- **The avatar's video comes back when Raven-server answers again.** A stream lost to the network stayed at *[Connection lost]* for the rest of the session; it now resumes within one heartbeat, at most ten seconds, of the server answering.
  - After a server restart, which loses the avatar, it comes back as it was: its settings, emotion templates, emotion, overrides and data eyes, paused if it was paused. The same in Raven-avatar-settings-editor.
  - What comes back is what the app last asked for, including requests made while the server was down, so a speech that ended during the outage does not leave the mouth open.
- **Works with LLM backends that check the message format strictly**, such as gufo. Every message went out with an empty `tool_calls` list, which the OpenAI format allows on the AI's messages only, and such a backend refused every request.
- **Clicking the LLM backend pill flashes it**, as clicking the Raven-server pill does.
  - While the backend was not answering, the pill was re-set after each retry, and that cut the click's flash short before it showed.
- **Loading a second model in LM Studio no longer moves Librarian onto it.** In v0.2.10, a model loaded beside the one in use, and listed before it, became the model the next turn asked. Now the model in use stays in use while it is loaded unchanged; another model appearing does not count as a change. The same applies to a `raven.librarian.sweep` batch, which a second model no longer stops.
- **A message spoken into the microphone is sent with the attachments staged for it.** Before, it went out without them, and they stayed in the strip to be sent with the next message.
  - A spoken message now also waits, as a typed one does, while the AI is still writing or an attached document is still being read. The transcript goes into the message field, to be sent from there.
- **Documents saved while Librarian runs are re-indexed however the editor saves them.** An editor that saves by writing a temporary file and renaming it over the document went unnoticed until the next start, and when the temporary file had the document's extension, it was indexed as a document of its own.
  - A document that is a symlink is followed: editing the file it points to re-indexes it.
  - A document whose modification time went *back*, as when restoring it from a backup, is now re-indexed at startup.
- **A bare key in `api_key.txt` is sent as `Bearer <key>`**, the form OpenAI-compatible APIs expect. Before, the file went out verbatim as the `Authorization` header, so a bare key was rejected. A value naming its own scheme (`Bearer …`, `Basic …`) is still sent as is, and a blank file now means no key.
- **An embedding model loaded in LM Studio beside the chat model is no longer taken for it.** Before, whichever loaded model LM Studio listed first was the one Librarian named and sent requests to.
- **A web search with a blank query tells the AI that the query was blank**, and that it must not be. Before, the AI was told that the search engine did not respond, which was not what had gone wrong.
  - Raven-server refuses a blank query too, and a `max_links` that is not a positive integer.
- **A scripted turn without the character card no longer sends the task under the user's name.** `raven.librarian.agent.turn` with `use_character_card=False`, which the batch tools use, prefixed the task with the user's persona name (`Name: ...`), both in the stored chat and on the wire.
  - We measured this on one screening run: dropping the prefix changed the answers no more than running the same prompt again did, so saved answers in ledgers remain valid.

#### Raven-visualizer

- **A Ctrl+Shift paint stroke kept only the selected records under the brush where the stroke ended.** It now keeps the selected records found anywhere along the stroke.
- **A fast paint stroke could skip records, or select along a straight line instead of the curve drawn**, and one released quickly could select as a click at its starting point.
- **Saving the word cloud no longer reports success before the file is written.** A save that failed, to a folder without write permission say, was announced as saved and went unreported.
  - The save button now flashes green once the file is written, and red if it could not be, with the reason in the log.
- **A typographic hyphen in a title or an abstract no longer shows as a replacement glyph**, as in "co�occurrence".
  - It is now written as an ordinary hyphen, so a search typed with "-" also finds those records.
  - In a dataset imported from now on; an older one needs importing again.
- **Italic and bold in titles and abstracts are drawn in italic and bold**, where they showed as asterisks, as in *\*Clostridium butyricum\**.
  - A literal asterisk in a title or an abstract, such as a footnote mark, no longer reads as emphasis in a dataset imported from now on.
- **A search highlights every fragment it matched, including ones that overlap.**
  - Searching *photo otoca* highlighted only *photo* in *photocatalytic*, though the title matched.
  - The same applied to Raven-librarian's chat search, in the chat log and the chat graph.
- **A dataset given on the command line that cannot be opened is reported in a dialog**, as one chosen in the app is; the app hung at startup instead. The same dialog now reports a dataset that cannot be read when opened from the file dialog or dropped on the window.
- **The info panel's heading no longer counts Misc as a cluster.** With all items selected it read *in 69 clusters* where the clusters are numbered up to #67; it now reads *in 68 clusters + Misc*.
- **A dataset with no clusters opens instead of crashing the app.** Where every record was an outlier, colouring the map divided zero by zero, and the plotting library crashed on the result.
- **Opening a dataset no longer leaves the plot zoomed to the wrong range.** Moving the mouse over the plot while a dataset was loading could highlight points of the previous dataset, and the new plot's zoom fitted itself to them.
- **A small, spread-out bibliography imports instead of failing.** Where no cluster formed among the records' embeddings, the import stopped with "No clusters detected", though the map could still be drawn; a screened set of a few dozen records was enough to reach it. It now draws the map from every record. Fewer records than the smallest cluster still stop the import.
- **The importer keeps a record whose authors are listed APA-style**, as `Surname, I., Surname, I., & Surname, I.`, or carry a stray comma before an `and`. In v0.2.10 such a record was left out of the dataset, with a warning blaming unbalanced braces. The list is read as `raven-fixbib` now rewrites it.
- **The importer keeps a record that repeats an earlier record's key**, reading it under a new one (`key-2`) and saying so. In v0.2.10 it was left out of the dataset, with a warning blaming unbalanced braces.
  - Combining BibTeX files that may hold the same papers, run them through `raven-deduplicate` first and import its output: `raven-deduplicate -o combined.bib first.bib second.bib`. It matches papers by DOI and title, never by key: the same paper is merged whatever its keys, and different papers sharing a key are both kept, under distinct keys.
- **LaTeX emphasis in titles and abstracts reads as text again.** `\textit{in vitro}` came out as `\textitin vitro`, and `\textbf`, `\emph`, `\textsuperscript` and `\textsubscript` the same way; `p \textless .001` came out as `p textless .001`. Common in arXiv metadata and in database exports.
  - Bold and italic, from LaTeX or HTML, now arrive as Markdown (`**bold**`, `*italic*`) rather than as `*bold*` and `/italic/`, so the LLM stages read them in the notation they know. Super- and subscripts, from either, become Unicode characters when every character in them has one (H₂O, x²), and are otherwise written as `M_{age}`: Unicode's sub- and superscripts are a partial alphabet, and a half-converted `Mₐgₑ` read worse.
- **A brief LLM backend outage no longer costs an import a cluster's keywords, or saves an error as a summary.**
  - The importer waits for the backend, about a minute at most, and asks again; if it stays down, the import stops and says so. Answers already given are kept, so running it again resumes.
  - Until now a failed call counted as one of the three tries at a malformed reply, with no wait, and a failed summary was stored, error message and all.
- **An import no longer crashes when the file yields more or fewer records than when it was last imported**, as it does when a parser repair recovers records. The embedding and keyword caches were judged by the file's date alone, and the 2D clustering then failed with an `IndexError`. A cache that does not describe the records now is computed again.

#### Raven-server

- **Web search and page fetch recover when their browser stops answering.** Raven-server keeps one headless browser for each, and once its tab had crashed, every search (or every page needing the browser) failed until the server was restarted. A dead browser is now replaced, and the request tried again, once.
- **Stopping Raven-server with `SIGTERM` shuts it down cleanly**, as Ctrl+C does. It was killed where it stood, which left its headless browsers running after it was gone, one set per stop; a service manager stopping or restarting it piled them up.
- **Fetching a feed or an API's JSON no longer strips its markup.** Every response went through the extraction meant for web pages, which left XML or JSON as run-on text. A response that is text but not HTML now comes back as the site sent it.
- **On a GPU spaCy cannot use, such as an AMD one, Raven-server says so in one line.** spaCy runs on a GPU only through CuPy, or through Torch on Apple's MPS. Without either, the fall-back to CPU was logged with a full traceback, as if something had failed, at each start and for each module that loads spaCy.
- **Raven-server no longer logs "connection refused" warnings as it shuts down.** When the signal stopping it also reached its browser drivers, as a Ctrl+C in a terminal does, it asked the already-exited drivers to quit, and logged each retry.

#### Raven-avatar

- **The pose editor says whether its saves worked.** The save buttons flash green once every file is written, and red if any could not be, with the reasons in the log; before, a failed save showed nothing on screen.
  - A batch save that could not write its `_emotions.json` stopped with an unhandled error, unreported; it is now one of the failures the flash reports.
- **The settings editor reports a failed save on its button**, red, with the reason in the tooltip, and acknowledges a successful one in green, rather than opening a modal error box.
- **The pose editor's output index shows the poser's intermediate outputs correctly**, and walking through them no longer damages the character's face.
  - The smaller intermediates fill the view at their own resolution, and those that are data rather than images are shown as such: a mask in gray, and a warping field in red (horizontal) and green (vertical) around a mid-gray that means no shift.
  - Before, they were written into the view at the wrong size, and showing some of them changed a layer the poser keeps between renders, which left the face washed out in later renders.
- **The pose editor's output index chooser names each output**, such as *"9: face morpher, eye alpha"*, where it showed bare numbers.
  - The avatar README has a new section on what the outputs are, with the whole table.

#### Raven-arxiv2id

- **Other publishers' paper numbers in a filename are no longer taken for arXiv identifiers.**
  - A short word and seven digits, as in `journal.pcbi.1010628.pdf` or `ssrn-4814445.pdf`, passed for a pre-2007 arXiv identifier, and `raven-arxiv2bib` then failed on it.
  - Only the archives arXiv had, such as `hep-th` or `alg-geom`, now count.

#### Raven-arxiv2bib

- **An identifier arXiv rejects no longer loses the whole run.**
  - arXiv rejects a batch that holds a malformed identifier, and the run stopped there without writing the records already fetched.
  - A rejected batch is now asked again one identifier at a time, and the rejected identifiers are reported with the others that returned nothing.

#### Raven-pdf2bib

- **An LLM backend failing mid-run no longer writes its error message into the BibTeX as a field.** It used to pass for an answer.
- **A reply cut off at the token limit is asked again**, rather than written into the BibTeX as a half-finished field. One still cut off after its attempts counts as no usable answer, and the next run asks again.
- **A flagged document no longer crashes a run that was given no `-o` or `-of`.** Its notes are written only where a directory for them was given.
- **An abstract with no author list or no title leaves that field out**, and the entry is flagged for a check by hand (into `--failed`, when given). Before, the model's description of the absence, such as "The abstract does not list any authors", was written into the field as if it were the data. A section heading reported as the title, such as "Abstract", is treated the same way.

#### Raven-fixbib

- **An author list written APA-style is repaired**, rewritten into BibTeX's `and`-separated form, and so is a stray comma at the end of a name. A list whose parts do not pair up as surname and initials is still reported rather than guessed at. Both kinds are reported as names BibTeX cannot split, where v0.2.10 called them unreadable.
- **A record the parser abandons mid-header is reported with the parser's reason**, such as a citekey containing `=`. In v0.2.10 the reason came out empty.
- **`-o` given a path is refused with a message saying it takes a suffix**, as in `_fixed`. In v0.2.10 it crashed with a traceback.
  - An empty suffix is refused as well. It named the output after the input, so the input was overwritten without `--in-place` being asked for.

#### Raven-deduplicate

- **A record whose key an earlier record already has is no longer lost.** In v0.2.10 it was dropped without a word, which happens whenever two exports read as one corpus share a key scheme. It is now read under a new key and matched like any other record. The run names each repeated key, and says whether the two were the same paper and merged, under the key the file gave them, or different papers both kept.

#### Raven-siftbib

- **`-o` given a path is refused with a message saying it takes a suffix**, as in `_sifted`. In v0.2.10 the run failed writing its output, or wrote it into a directory named after the path, where one happened to exist.
  - An empty suffix is refused as well. It named the output after the input, so the input was overwritten.

#### Constellation-wide

- **`raven-check-cuda` gives the right command when CuPy is missing**: `pdm install -G cuda`, where it said `pdm update`. A missing CuPy also no longer hides the system information printed at the end.
- **Clicking elsewhere takes the keyboard off a combo.** In the apps whose combos the arrow keys browse (the Visualizer, both avatar editors, the XDot viewer and Raven-librarian's audio input panel), a combo that had the keyboard kept it, and its blue mark, after a click on an empty spot, so the arrow keys went on changing it.
  - Picking a choice from the dropdown with the mouse still leaves the keyboard on the combo.
- **Raven-server's `--secure` mode works with Raven's own apps.**
  - The apps sent the API key in a form the server could not read, so a secure server refused every request from them.
- **Closing an app while a file dialog is open no longer risks a crash on the way out.**
  - Rare, and not reproducible on demand: the dialog's background thread had to check on the app at the moment it was closing.
- **A fresh install no longer fails with `ModuleNotFoundError: No module named 'flair'`.**
  - Hits anything loading `raven.common.nlptools`, which includes Raven-server, Raven-librarian and the Raven-visualizer importer.
  - An install made after `dehyphen` 0.6.0 came out (27 October 2026) gets that version, which no longer brings in `flair`. `dehyphen` is now capped below 0.4; to repair such an install, run `pdm install` again.

## 0.2.10 (6 October 2026) — *["Algol"](https://en.wikipedia.org/wiki/Algol)* edition

### Added

#### Raven-librarian

- **The AI writes the query for the automatic document search**, from your message and the conversation, in a short extra request before replying. A message that needs nothing from the documents gets no search at all. Previously your whole message was the query. `docs_query_written_by_model` in `raven.librarian.config` switches back.
- **Auto-search: the search of your documents before each reply can be switched off on its own** (`Alt+A`), beside *Documents*. With it off, the AI keeps its document tools and searches when you ask it to or when it sees the need, and a turn no longer waits for the prompt processing the injected matches cost. In `raven-minichat`, `!autosearch`.
- **Ctrl+Shift+click on a message's copy button copies its node ID alone**, for reporting a message that misbehaves.
- **Messages can be edited.**
  - The pencil button, or **Ctrl+E**, opens the text of your message or an AI reply in place. The send key saves it, **Esc** cancels.
  - An edit is a new revision: the old text is kept, and the revision number in the grey line above the message goes up. The messages below the edited one are left as they are, so this is for small edits — fixing a typo, trimming a long reply before sharing a chat log.
  - Only the text changes. Attachments, an AI reply's thinking trace and the record of which model wrote it carry over.
  - Not available on the system prompt, the greeting or a tool result, and refused while a reply is being written.
  - **Clicking the revision number**, or **Ctrl+Shift+E**, lists every revision of the message, to show any of them in the chat or delete it. Deleting a revision **destroys** that version of the message, with no undo. Continue has always made revisions too, and this is the first way to reach them.
- **The chat graph can delete a message and everything below it.**
  - The toolbar's trash can **destroys** the message under the cursor and every branch below it, with no undo; **Shift+Delete** does the same from the keyboard. Two presses on the same message, as in the chat log.
  - A branch other than the one you are on can be deleted without leaving where you are. If you were inside what you deleted, you land on a neighbouring message.
  - Disabled on the system prompt and greeting the app is running with, and on the last greeting under any card.
- **Stop works while the AI is using its tools.**
  - The reply ends at once, where in v0.2.9 Stop waited for the tool calls to finish — for a web search or page fetch, as long as the site took.
  - The results that had arrived are kept, and each unfinished call is recorded as cancelled. An empty send lets the AI go on from what it has.
  - A web search or page fetch that was stopped also stops on *Raven-server*, where it used to run to its end.
- **The INTERNET indicator says what a web search or page fetch is doing**, such as *Opening DuckDuckGo…* or *Rendering the page…*, as DOCUMENTS does for a document search, and ends on *Done*.

#### Raven-server

- **The server releases an avatar whose client went away without unloading it**: a crash, a power loss, a dropped network. A client now checks in every 10 seconds for each avatar it holds, and one not heard from for 2 minutes has its avatar unloaded (`avatar_session_timeout` in the server config). In v0.2.9 such an avatar held its VRAM until the server was restarted.
  - **A stalled server does not count its own absence against its clients**: after a stall, every avatar gets a fresh 2 minutes.

#### Raven-avatar

- **The debug overlay breaks the avatar's render time down**, into posing, upscaling and postprocessing, the cel machinery, and the rest. Timed on the GPU itself, so the numbers are true without slowing the renderer. Toggle the overlay with **Ctrl+Shift+M**.
- **The settings editor previews the avatar drawn larger than its frames**, as *Raven-librarian* draws it in a large window. The **x drawn** slider under the upscaler sets how much; it is a preview only, and is not saved with the settings.
- **In the settings editor, the stats overlay is off until asked for**: the **Stats** checkbox beside **Pause**, or **Ctrl+M**. **Ctrl+Shift+M** also still opens DPG's own Metrics window.
- **The settings editor's record button has a key: Ctrl+Shift+Enter**, to start and to stop. Its tooltip, and the help card, now also say what a recording leaves: one MP3 per sentence, the frame sequence, and `audio_timing.txt` with each sentence's start and end frames.
- **The pose editor's four morph choosers have keys**: **Ctrl+B** for the eyebrow, **Ctrl+E** the eye, **Ctrl+M** the mouth and **Ctrl+R** the iris, each named on its label.
- **In both avatar editors, Esc leaves a chooser** the keyboard was browsing, as it does elsewhere in Raven.

#### Raven-cherrypick

- **In compare mode, Ctrl+Shift+C crowns the image on screen while paused**: it becomes a cherry, the rest of the compared set lemons, and compare mode exits onto it. While the cycle runs, the key does nothing.

### Changed

#### Raven-librarian

- **The instruction to base claims about documents on them is now part of the AI's standing setup**, worded to hold whether or not anything is in the conversation.
  - In v0.2.9 it was added to the system message only on a turn that brought in documents or an attachment, so the first such turn made the backend reprocess the whole conversation.
  - It is a bullet in `prompts/interaction.md` now, as is the reminder to write conversationally rather than in report form, which used to be added every turn. **If you keep your own copy of `interaction.md`**, add the two bullets from the shipped one: an override replaces the shipped text.
- **The figures under a reply say how long the auto-search took.**
  - Hovering the token-count line of a turn's first message shows, in a table of its own below the reply's breakdown, the query request's prompt processing, the time spent writing the query, and the time the search itself took.
  - A message that only calls a tool now has a breakdown too, with its prompt processing apart from the call, where the backend streams the call as it is written (LM Studio does).
- **A reply names the model writing it while it is being written**, in the grey line above it, as a finished reply already did.
- **Clickable names in the chat log highlight under the mouse**: an attached file's name, a document from the knowledge base, the revision link above an edited message. The button that does the same as clicking the name now sits right beside it.
- **Hovering the icon of the system prompt or of a tool result says which it is**, as hovering an AI or user message's icon names who wrote it. In v0.2.9 those two icons had no tooltip.
- **The [no sources retrieved] marker counts the internet as a source**, so it now also appears with *Internet* on and *Documents* off. With both off it still does not appear. A message that only calls tools never gets it, since what it asked for arrives after it.
- **The Chat graph switch is at the right end of the row above the panel**, beside the name of what the panel is showing. In v0.2.9 it was among the mode toggles below the panel.
- **Each status indicator stays up for at least half a second**, so a document search over in a tenth of a second reads as one rather than as a flicker. DOCUMENTS and INTERNET end on *Done*, held for half a second however long the work took.
- **Tool calls of different kinds run at once.** When the AI asks for a web search and a document search in the same step, the slower one no longer waits for the other to finish. Calls of one kind still run one after another, and the results reach the AI in the order it asked for them.
- **A web fetch refused by the allowlist offers its approval under the result**, as a button with a line naming the host, rather than as an extra button at the end of the message's button row, where it pushed the sibling counter out of line.
- **A long sentence is subtitled across several cards**, two lines each at most, rather than as one card covering much of the avatar.
  - With closed captions, each card goes up as its first word is spoken.
  - With translated subtitles, the whole sentence is still translated at once and then cut, each card going up at the same point in the speech as it starts in the translation.
- **A window wider than its default size gives the extra width to the chat graph**, or to the avatar panel when it is showing. The chat log stays at its default width, and a narrower window still takes the difference from it. In v0.2.9 all the extra width went to the chat log.
- **The avatar grows with a large window.** It fills its panel's height, as it did at the default size; past the size the server makes it at, Librarian enlarges the frames itself, at no extra cost in network bandwidth or server time. In v0.2.9 it stopped growing at that size.
  - `display_scaling` in `raven.librarian.config` chooses how: to fit the panel exactly (`"fit"`, the default), by whole factors only, which looks sharper (`"integer"`), or not at all (`"off"`).
- **The status indicators moved off the avatar, to the panel under the mode toggles**, so they stay in view while the chat graph has the panel or the avatar is asleep. In v0.2.9 they were drawn over the avatar and went with it.
- **The DOCS and WEB indicators now read DOCUMENTS and INTERNET**, as the toggles above them are called.
- **In those indicators, only the icon pulsates now.** The names hold still, in their row's colour. In v0.2.9 some rows pulsated their name as well and some did not.
- **The buttons for opening the documents and chat data folders, and for cleaning up the chat data, are on the bottom toolbar**, before fullscreen and Help. In v0.2.9 they had rows of their own under the mode toggles.
- **Sending an empty message answers your own last message**, when the chat ends on one — whatever `llm_allow_empty_send` says. It is how to ask a question again after deleting its replies, which v0.2.9 had no way to do with the setting off. The same holds when the chat ends on a tool result: the AI goes on from the results it has. With the chat ending on an AI reply, the setting still decides. In `raven-minichat` too.
- **A long document search result opens collapsed, to a snippet per match**, each under a handle on the document it came from: its title, and buttons to open it and its folder, as a fetched document has. Each match has its own chevron to show it in full, and the one beside the result expands them all, or collapses them all once all are expanded.
  - The result now opens with how many matches it found, and for what.
  - In v0.2.9 every match was shown in full, which for a search returning dozens buried the rest of the conversation.
  - A search stored by v0.2.9 collapses to its opening lines instead.
- **The AI can fetch a document by part of its ID**: without the file extension, or without the leading folders, as long as that names only one document. A name that fits several gets a list of them, to fetch again by the full ID. In v0.2.9 only the exact ID worked, and an AI that dropped the extension had to spend a round finding out.
- **A webfetch result says which address it is for, when the fetch failed too.**
  - In v0.2.9 only a fetched page opened with its address, and a failure was a bare sentence, such as *"This site doesn't render its content as static HTML"*, that did not say which site. Every result now opens with *"Webfetch result for"* and the address.
- **`llm_tokenizer_path` also takes a bare `tokenizer.json`.**
  - Besides a directory holding one, a HuggingFace repo id and a `.gguf`.
  - A model archive given as the path is searched for one too, in a directory named for the model. It is tried before a `.gguf` beside it, loading much faster, and the `.gguf` is used when the backend says the `tokenizer.json` counts differently.
  - A HuggingFace tokenizer is now checked against the backend before it is used, as a `.gguf` already was, and refused if it counts differently from the model being served.

#### Raven-avatar

- **The `metrics_enabled` animator setting is gone.** The timing it logged is now on the debug overlay, and in the server's log every 5 seconds at `--log-level DEBUG`, without slowing the renderer. An animator settings file that still names it loads with a warning that it is ignored.
- **The server's DEBUG log no longer fills with per-frame lines** while the avatar animates.
- **The settings editor's voice chooser is on Ctrl+Shift+V**, where it was Ctrl+V: pressed while typing the text to speak, Ctrl+V pasted as well.
- **In the settings editor, the upscaler's Preset comes after Quality, and is greyed out unless Quality is `low` or `high`**, the two that use Anime4K. The others ignore the preset.

#### Raven-xdot-viewer

- **The search field's keys now work as in Raven-visualizer.**
  - **Tab** moves the keyboard between the search field and the graph, keeping what is typed.
  - **Ctrl+Shift+F** clears the search.
- **The open dialog shows every supported graph file by default**, `.xdot`, `.dot` and `.gv` together, under a new *Graph files* filter. The single-type filters remain.

#### Constellation-wide

- **The install instructions no longer cover Intel Macs on macOS 10.x**, which Raven does not support.
- **Slider grabs are rounded**, as the sliders they move in already were. In v0.2.9 they were square.
- **The `--qr` overlay's label reads "Raven on GitHub"**, where it said "Get Raven".
- **A fault in one GUI animation no longer closes the app.** The animation is dropped and the error logged with its traceback; everything else carries on.
- **A dtype in `overrides.json` that is not a Torch dtype stops the app at startup, with an error naming it.**
  - In v0.2.9 it was ignored with a warning in the log, and the shipped value used instead, so a typo such as `"float61"` went unnoticed.
  - Valid names are unchanged: `"devices.embeddings.dtype": "bfloat16"` works as before.
- **Every app's window title now names the app as its command does**: `Raven-cherrypick`, `Raven-xdot-viewer`, `Raven-conference-timer`, `Raven-avatar-pose-editor` and `Raven-avatar-settings-editor`, as `Raven-librarian` and `Raven-visualizer` already were. Worth knowing if a window manager rule matches on the old titles.

### Fixed

#### Raven-librarian

- **The local tokenizer is read from the model, not from a multi-token-prediction head stored beside it.**
  - Such a head matches the model's name, and as the smaller file it was preferred; one without the model's vocabulary would have left the context-fill readout an estimate.
  - Among files matching the model's name, the largest is now read, so any other kind of file kept beside a model is passed over too.
- **Replies start sooner: the backend reuses what it processed before, instead of the whole conversation every turn.**
  - The context prefill between turns prepares the backend for the next reply. It sent the conversation with a different system message than a reply does, and ended it at the AI's last reply, which a chat template renders differently once something follows it; either way, nothing it prepared could be used. It now sends what the next reply begins with, up to your last message.
  - The context-fill readout counts the rest, usually the AI's last reply, itself. With an exact tokenizer (`llm_tokenizer_path`) that count is exact too, unless the reply holds an image. Without an exact tokenizer it is an estimate, and the readout shows `~` when the reply is a noticeable part of the whole.
- **Ctrl+arrows, Ctrl+Home, Ctrl+End and Ctrl+Delete edit text again while you type.** In v0.2.9 the first four also moved the chat to a sibling message, so jumping to the start of a message being typed could switch the conversation under it; and a held Ctrl+Shift+Delete could delete a message, its confirming second press arriving by key repeat. While the message field or the search field has the text cursor, these keys now only edit the text.
- **Loading a different model in LM Studio mid-session no longer brings the old one back.**
  - In v0.2.9 Librarian asked for the model that was loaded when it started, so LM Studio loaded that one again, or failed where it no longer fit.
  - Before each reply it now checks which model is loaded and asks for that one, unless its configuration names a model, so the context size and image support it works with are the new model's too.
  - With several models loaded, it uses the first LM Studio lists, and says so in its log.
- **The LLM backend's status row comes back when a reply fails because no model is loaded or the backend cannot be reached**, and goes away again once it can answer. In v0.2.9 the row appeared only at startup.
- **When the LLM backend refuses a request, the error in the chat gives the backend's reason**, such as *"Multiple models are loaded"*. In v0.2.9 it said only the HTTP status.
- **The chat log no longer jumps while the AI is writing.** Each update to the paragraph being written removed it and drew it again, so for a frame the log was shorter and the text below sprang down and back. The updated paragraph now replaces the old one in the same frame.
- **A missing or unreadable avatar settings file now ends the app cleanly.** In v0.2.9 the app reported the error and then ran on with every button dead, hung when closed, and left its avatar on the server until the server was restarted. It now exits with status 255, releasing the avatar.
- **A failed web search or fetch no longer counts as material retrieved.** A refused, timed-out or unreadable fetch, and a search with no results or no answer from the engine, left a reply without its [no sources retrieved] marker, and the AI was asked to base its claims on material that was not there.
- **Subtitles follow the window's size.** In v0.2.9 they kept the width of the window the app started in, so after going fullscreen they stayed narrow, even for a reply spoken again. A resize now applies from the next sentence.
- **The DOCUMENTS indicator lights while the AI searches the document database itself or reads a document from it**, as it does for the automatic search. In v0.2.9 it stayed dark for everything the AI did there on its own.
- **Setting `llm_char_name` in `overrides.json` now brings the character's face and voice along.**
  - Before, only the name and the card changed, and the avatar stayed Aria's, speaking in her voice.
- **The first Ctrl+Shift+O after starting the app no longer closes the attach dialog as it opens.**
  - In v0.2.9 that first press appeared to do nothing, and a second press opened the dialog normally. Clicking the attach button was not affected.
- **Tab between the panes no longer flashes a caret in another text field for a moment.**
  - Tab to the composer or the graph flashed one in the search field, and Tab or Shift+Tab to the search field flashed one in the composer.
- **Clicking the chat graph to give it the keyboard no longer switches branch.**
  - In v0.2.9 a click on the box the cursor was on counted as the second of the two clicks that switch branch — HEAD's box, where the cursor appears when the graph takes the keyboard, or the box it was left on before you went elsewhere. So the click switched branch and handed the keyboard straight back to the chat log. Tabbing to the graph and then clicking that box did the same.
- **Librarian could occasionally close by itself while redrawing a message**, with *"Unhandled exception in render loop"* in the log. Nothing was lost beyond what the once-a-minute autosave had not yet written.
- **Deleting a message is refused while a reply is being written.**
  - In v0.2.9 the delete went through, and deleting a message above the reply in progress destroyed the reply along with it, while it was still being written. The button now flashes red and says why.
- **A knowledge-base document opens again after its documents folder has moved** — as it did when v0.2.9 moved Librarian's data from `~/.config/raven/llmclient/` to `~/.config/raven/librarian/`.
  - The document's open button pointed at where the file used to be. The next start repoints it, without reindexing.
- **Ctrl+T closes an open thinking trace when the trace is scrolled out of view.**
  - In v0.2.9 it only ever opened it, when the message's buttons were on screen and its trace was above the view. Clicking the cloud was not affected.
- **Going to a box in the chat graph whose search count came from a thinking trace now opens that trace in the chat.**
  - In v0.2.9 the trace stayed closed when the box was on another branch, so the match the count promised could not be seen.
- **Going to a match in the chat graph no longer sometimes lands beside it, with the match off screen.**
  - The view glided the right way and then kept going, when the graph was redrawn again before its rearranging had finished.
- **Rerolling a reply no longer leaves extra space above the new one.**
  - Each message the reroll took off screen left a few pixels of blank space behind, so a reply that had called tools, being several messages, left a visible gap. The chat log also carried a little extra space wherever a reply had finished streaming. Both went away at the next full redraw, such as a branch switch, which is why the gap seemed to come and go.
- **A web search that fails now says why, instead of coming back empty.**
  - In v0.2.9 a search engine that did not answer, one that found nothing, and a Raven-server that could not be reached all gave the AI an empty result. Each now has its own sentence, saying whether trying again is worth it. A web page fetch reports a page that did not finish loading, and an unreachable server, the same way.
  - A search engine that has stopped answering is noticed within seconds, where each search used to wait a long time before failing. Librarian gives up on a web tool after a minute, set by `web_tool_timeout`, where it used to wait five.
  - A failed search is no longer remembered for the rest of the session, so asking again once the engine is back works.
  - A search that finds nothing, or fewer results than asked for, no longer waits a long time for more to load.
  - On a *Raven-server* with no web browser installed, a page that needs one to render is reported as that, where it used to be reported as a site that cannot be fetched as text.
- **An attached document that fits the context window is no longer cut in the middle after looking at a chat with an image.**
  - How much of a document fits is worked out from a running estimate of tokens per character, which a chat holding an image, or a short chat such as a fresh greeting, pushed far too high. A message sent next could then give the AI a paper with part of its middle missing, and say nothing about it. Short prompts and prompts with images no longer change the estimate.
  - The same thing made the prompt processing start over on the first message after switching to a chat with a long document.
  - With an exact tokenizer (`llm_tokenizer_path`), attached documents and the documents the AI fetches are now measured and cut by counting their tokens, so a shortened one comes out the size it was given, where it could come out well over or under.
- **An LLM backend that is down no longer causes an error while connecting, when `llm_tokenizer_path` is set.**
  - Looking for the local tokenizer failed when the backend named no model, where it should fall back to estimated token counts.
- **The avatar's glitch effect is no longer missed when the avatar was asleep (video off).**
  - When a new chat or a branch switch woke the avatar, the glitch ran out before the video came back, so the avatar returned to the new conversation without it. The glitch now starts once the video is back.
- **Resizing the window no longer makes the avatar flicker.** Each change of size briefly showed a stretched copy of the last frame, then the old size again, before the new one.
- **Keyword search in the knowledge base now finds numbers, model names and some proper names it used to miss.**
  - In v0.2.9 numbers and words containing digits (`2024`, `Qwen3`, `H2O`) were left out of the keyword index altogether, and some names were indexed under a mangled form (`Elsevier` as `elsevi`), so searching for them found nothing through keywords. The semantic half of the search was not affected.
  - A number written as a subscript or superscript now matches its plain spelling, so a search for `H2O` finds `H₂O` and one for `m2` finds `m²`, as in the Visualizer's search.
  - Each knowledge base is re-indexed in the background the first time it is opened after upgrading, shown by the INDEXING indicator. That takes seconds for a small one and can take tens of minutes for a large full-text one. Search keeps working meanwhile, and nothing in the knowledge base is lost. To do it ahead of time, run `raven-indexer`. For a knowledge base other than the configured one, give it both that knowledge base's documents directory and, with `-d`, its index directory: the indexer makes the index match the documents directory it is given, so pairing an index with the wrong one removes documents from it.

#### Raven-visualizer

- **The importer keeps a record that names a field twice**, merging the repeated values as `raven-fixbib` does. In v0.2.9 such a record was left out of the dataset, with a warning blaming unbalanced braces.
- **Every HTML entity in a title or abstract is decoded**, numeric ones included. In v0.2.9 only a handful were, so a typographic apostrophe exported as `&#8217;` showed as that code.

#### Raven-avatar

- **In the settings editor, the speech field's blue mark shows while you type in it.** In v0.2.9 it was dark while the field had the cursor and came on after Esc.
- **In both avatar editors, a key that moves to a chooser no longer flashes the mark on another one for a moment** on the way.

#### Raven-fixbib

- **A few rare HTML entities no longer stop the run with an error**, with `raven-deduplicate`, which reads through the same repair. About ninety entities stand for two characters, such as `&NotEqualTilde;`, and any of them in a file stopped both tools in v0.2.9.

#### Raven-deduplicate

- **The audit opens in a spreadsheet with every row intact**, and so does `raven-siftbib`'s. A title containing a `"` could merge rows on import in LibreOffice; such cells are now quoted.

#### Constellation-wide

- **Tab in the file dialog no longer lights up the path field for a moment.**
- **The file dialog's blue keyboard mark now follows a click.** In v0.2.9 it stayed where it was, and the keys went with it.
  - Clicking the find field puts the mark there.
  - Clicking a row or a tile puts it on the listing, so the arrow keys move through the listing. In the table, the cursor also moves to the row clicked, as it already did in the grid.
  - A click on the empty space below a short listing does not.
- **A tile's tooltip in the file dialog's thumbnail view no longer wears the blue keyboard-mark border.**
- **A click on a thumbnail tile sometimes did nothing**, wherever on the tile it landed — in the file dialog's thumbnail view and in Raven-cherrypick's grid. Intermittent, which is why it seemed to come and go.
- **`raven-indexer`, `raven-pdf2bib` and `raven-dehyphenate` answer `--help`, or reject a mistyped option, at once.**
  - In v0.2.9 each loaded its machine-learning libraries first, several seconds before any message appeared.
- **Every GUI app shuts down properly when asked to by a `SIGTERM`** — a plain `kill`, a logout, a session manager closing it — as when its window is closed. In v0.2.9 only Raven-librarian did, and the others ended on the spot, without running their own shutdown.
- **A `<font color=...>` in Markdown takes the short hex forms, `#f80` and `#f80c`.**
  - In v0.2.9 `#f80` was drawn in a wrong colour, magenta rather than orange, and a six-digit hex without its `#` that happened to be all digits, such as `123456`, raised an error.

## 0.2.9 (24 September 2026) — *["Pleiades"](https://en.wikipedia.org/wiki/Pleiades)* edition

### Added

#### Raven-librarian

- **Search across the whole chat history.**
  A search row across the top of the window: `Ctrl+F` to type, and the matches turn red and bold in the chat as you do. `Ctrl+Shift+F` clears it. The row works like the Visualizer's. It searches the conversation you are in; with the chat graph up, the same search reaches every other branch and every chat held under an older character card.
  - **`F3` and `Shift+F3` go to the next and previous matching message.**
    Below or above what is on screen, stopping at the first and the last. `Enter` in the field takes you to the first match and ends the typing, so `F3` is what cycles from there; the arrow buttons do the same. A counter says which match is at the top of the view, and follows as you scroll.
  - **`Ctrl+F3` and `Ctrl+Shift+F3` do the same over the whole tree.**
    Where `F3` walks the matches in the conversation you are in, these walk every match in the chat graph — the other branches, and the chats held under older character cards. Same search field and the same two checkboxes, with a counter and a pair of arrow buttons of their own. They work whether or not the graph is on screen, and going to a match puts it up.
  - **The same search as the Visualizer's.**
    Every word you type must occur, in any order, and a word with a capital letter in it matches case exactly. `cat photo` finds *photocatalytic*.
  - **Two checkboxes say where to look besides the messages themselves.**
    *Thinking* searches the reasoning traces too, and going to a match inside a collapsed trace opens it; *Tool results* searches what tools returned — web pages, search results, documents. `Alt+H` and `Alt+R` toggle them. Traces are off to begin with and tool results on, and both are remembered.
  - **The chat does not move under you while the highlighting updates.**
    This includes text scrolled out of view above.

- **A chat graph view.**
  The chat multiverse itself: every branch you have ever taken, drawn as a tree. Toggle it with the *Chat graph* checkbox below the avatar.
  - **The graph and the avatar take turns at the panel.**
    The avatar's video pauses while the graph covers it. Whenever the avatar has nothing to show, the graph stands in — while the avatar's video starts up, and once it has switched itself off after a spell of quiet. The checkbox is a preference for what to show when the avatar does have something to show.
    - **A reply does not speak itself while the graph is up and *Subtitles* is on.**
      Subtitles are drawn in the avatar panel's panel, so the graph covers them, hence subtitling is not available while the graph is up. With *Subtitles* off — so that no subtitles are requested - replies speak as usual, because then nothing blocks them.
      - `Ctrl+S` and a message's speak button always speak, captions or no.
  - **Every box on the graph says who is speaking and what they attached.**
    The speaker's icon — the same one the chat log uses, your character's own where it has one — sits on the box's left edge, and any images the message carries fan off its right edge as a deck of thumbnails — and an attached document as its file type's icon.
    - **Both decorations hang outside the box.**
      Neither costs the message's own words any room. A long stack is abbreviated to the first two, the last two, and a count.
  - **The `...N more cards` box walks through the chats held under older character cards.**
    Changing the system prompt starts a new card and the earlier chats stay under the old one. Your avatar and voice stay as configured while you look, and the "more" box wears the *HEAD* pill while you are away from your live chat.
  - **All graph transitions are animated.**
    When the picture is redrawn — stepping to another branch, opening a gap, going back or forward, a reply arriving — the box you are working with stays where it was on screen, and the rest rearranges around it.
    - **Three settings.**
      `chat_graph_animate_transitions` switches morph animation off, `chat_graph_animate_view` does the same for the graph's own pan and zoom, and `chat_graph_transition_rate` is the one speed both of them run at.
  - **Looking costs nothing.**
    Clicking a box *previews* it — the chat log scrolls to that message, or, for a message on another branch, the graph redraws around it — and leaves the conversation exactly where it was. Clicking the same box again is what switches to it.
  - **Three marks.**
    - The box under the mouse pointer lights up.
    - The message you are actually on wears a heavy outline and a *HEAD* pill.
    - The box a click or `Enter` would act on wears a dotted ring. The ring is a cursor.
      - The ring appears on HEAD when the graph takes the keyboard, the arrow keys move it.
      - It stays where you left it if you step away, going pale while the keys are elsewhere so you can tell "where I am" from "where I was". Tab back and carry on from there.
  - **Nothing is hidden without a box saying so.**
    Wherever the picture leaves something out it draws a dashed **…N more** box. There are five kinds, each opening what it stands for.
    - **Siblings past the edge of a level**, which slides the level's window onto the run it was hiding.
    - **Ancestors past the depth limit**, which doubles the depth shown.
    - **The subtree under a branch you are not on**, which says how far down it reaches as well as how much of it there is.
    - **The other character cards**, counted as cards.
    - **The results of a tool round.**
      A round of three or more tool result nodes folds into one box between the message that asked and the answer that followed, so a turn that consulted five web pages does not fill the picture with plumbing.
        - Open the box to get the results as ordinary boxes you can read and switch to.
        - `Backspace`, or the toolbar's fold button, puts them away again from anywhere inside the round.
  - **Full keyboard access.**
    `Tab` moves the keys between the search row, the chat log, the composer and the graph, and the pane holding them wears a blue mark. An exception is the chat log; when it is focused (for scrolling via keyboard), there is no blue mark.
    - **On the graph**: arrows move the cursor, `Enter` does what clicking does, `Backspace` folds a tool round, `Home` returns to the current chat, and `Esc` puts the cursor away, and pressing `Esc` again then defocuses the graph.
    - **`Ctrl+Left` / `Ctrl+Right` step along a level's siblings** whether they are drawn or not — `Ctrl+Shift` with either jumps ten, `Ctrl+Home` / `Ctrl+End` go to the ends — which is how you walk a level of hundreds.
    - **`F` fits the graph, `B` the current branch, `1` is actual size**, and the numpad `+` and `-` zoom about whatever the cursor is on.
    - **The view remembers where you have been.**
      `Alt+Left` and `Alt+Right` walk back and forward through the branches and gaps you opened, as a browser's do.
  - **A toolbar across the top offers the same things to the mouse**, each button naming its key.
  - **The chat search reaches the whole tree, not just the branch you are on.**
    With a search active, every box in the graph that matches wears a count above it — `3 (1)` being three hits, one of them in a thinking trace.
    - Each matching message shows the first match in its own text, in the same red and bold the chat log uses, so what a box matched on is readable without opening it. A **…N more** box counts the matches in everything it stands for, so a search result never hides behind one.
    - **`Ctrl+F3` and `Ctrl+Shift+F3` walk the search matches**, in reading order over the whole forest.
      Going to a match draws the picture around it, opens a folded tool round if that is where it is, and folds that round again as you step past; the buttons go grey when there is nothing further that way. Being a navigation action, it previews rather than commits.
    - **A box that matched only in its reasoning quotes the trace, in the trace's own blue** — the colour the chat log paints one.
      So which kind of text the hit came out of is legible without a word for it. The `(1)` of `3 (1)` is in that same blue, for the same reason.

- **A *Thinking* toggle.**
  - On by default. Switch off to ask a reasoning model to just answer. It applies from the next reply onward, and to every round of a tool-using turn.
  - **The switch does not touch tools.** It adds one field to the request and changes nothing else: the same tools are offered, and the same agent loop runs.
    - Whether a model keeps reaching for them without its reasoning channel is the model's own business.
  - **Nothing to configure per model.** It is sent as `reasoning_effort: "none"`, which LM Studio serves by rendering the model's *own* non-thinking branch, so a model that spells its thinking differently is covered without Raven knowing how it spells it.
    - Tested across Qwen 3.6, Qwen 3.8 and Gemma 4.
  - **Flipping it mid-conversation is free on Qwen and costs a full re-prefill on Gemma.** The two families put their thinking marker at opposite ends of the prompt, so only one of them can reuse the backend's already computed KV cache.
  - **The other two frontends reach it as well**: `!thinking` in `raven-minichat`, and `thinking_enabled` on `raven.librarian.agent.turn`.
    - On by default in both; a script doing a mechanical job — extract these keywords, normalize this citation — is where switching it off pays.

- **A *Show thinking* toggle.**
  - Off by default: a thinking model's trace starts collapsed behind its cloud, and turning the toggle on shows the trace as it arrives.
  - It takes effect from the next reply onward; the cloud, or `Ctrl+T`, opens the trace of a reply already on screen.
  - It says what is **shown**; whether the AI reasons at all is the *Thinking* toggle beside it.

- **A hotkey on every mode toggle**, mnemonic on its label.
  - They work while you are typing, which is when you tend to want one — on noticing that the answer wants the web, or the documents.
  - Each key is in its switch's tooltip, and they are tabulated in the README.

- **Librarian says when Raven-server has gone away.**
  - A row appears below the mode toggles and stays until the server answers again. Click it to retry immediately instead of waiting for the next check.
  - It names what stops working while the server is down — the avatar, speech, subtitles, translation, the search over your documents and the AI's internet access — and what does not, the chat itself going to a separate LLM backend.
  - It sits outside the panel the avatar and the chat graph take turns in, so it is readable whichever of them is showing.
  - Shown only when something is wrong, plus a moment when the connection re-establishes.

- **A READING indicator**, lit while an attached document's text is being extracted.
  - Arriving at a branch whose PDFs have not been read yet spends a second or two reading them before anything else can start, hence this indicator.
  - It appears in the avatar panel along with DOCS or SYSTEM.
  - Extraction is local work that happens before the backend sees anything.

- **The thinking trace lives in its bubble from the first word, and the cloud pulsates while the model is thinking.**
  - The trace grows inside the bubble it will stay in, collapsed, with the cloud beside it breathing for as long as the reasoning lasts and settling when the answer begins.
  - Same vocabulary as the INDEXING / DOCS / READING / SYSTEM / WEB indicators: pulsating means still working.

- **The thinking cost is reported.**
  - The thought bubble carries the same three figures the message does — tokens, wall time, speed — for the reasoning alone.
  - While a reply is being generated the cloud counts up (`Thinking… 12.4s, ~480t`), so a collapsed trace still says how long you have been waiting.
  - The message's own line is unchanged, and still covers the whole reply. Hovering it opens the breakdown: prompt processing, thinking, answer, total.
    - Those can differ startlingly — a reply reporting 44 t/s may turn out to actually have generated at 99 t/s, with over half the turn spent processing the prompt.
  - Prompt processing gets a row of its own, because nothing is being generated during it: how long it takes says how much of the prompt the backend's cache did not already hold.
    - It is shown as a time and not a speed, since a warm KV cache still reports the whole prompt as its size.
  - A turn that asks for a tool instead of replying says **Tool call** rather than showing an answer of zero length.
- **Each message says what produced it**, on the grey line above it that already says when: the model, for an AI reply, and the tool that answered, for a tool result.
  - Per message rather than per app. In a branching chat the siblings of one node can come from different models, and a chat reloaded from disk predates whatever model is loaded now.
  - The chat graph spells it the same way in a box's speaker line, and the per-message timing tooltip repeats it, so wherever you are looking the answer is to hand.

- **`raven.librarian.agent`, a scripting surface over Librarian's LLM agent loop.**
  - This allows you to drive Librarian's engine from your own Python, with your document corpus, the branching chat tree and the tool-calling all in play.
  - `raven.librarian.agent.turn(...)` runs one assistant turn and hands back a `raven.librarian.agent.TurnRecord` saying what it did.
    - This contains the reply, the reasoning the model emitted but did not send, how many tool rounds it took and which tools it called how often, whether the reply had retrieved material to stand on, and the prompts actually put on the wire.
    - The one-liner form needs nothing but settings and a question; pass a `raven.librarian.chattree.PersistentForest` and the whole conversation is kept on disk in Raven's own format.
  - Two defaults differ from the app on purpose:
    - The network tools are **off** unless asked for, because a script's tool calls are real ones and nobody is watching.
    - The automatic document search runs only when you supply a retriever.
  - No callbacks: what the GUI receives as events, a script gets as the returned record.
  - Attachments work without a chat datastore file.
    - A script can hand the model a PDF or an image and keep the whole thing in memory, so a batch that attaches a paper per question leaves nothing on disk to clean up afterwards.
    - Pass a `raven.librarian.chattree.PersistentForest` when the run is worth keeping, and the attachments are kept with it.
  - A batch can tell a real reply from a failed one.
    - A turn does not crash when the backend goes away — it writes the failure into the chat as a message, which is what you want when you are watching and a trap when you are not, e.g. when a backend stops answering overnight.
    - The record says which ones the model actually wrote, so a second pass can re-run just the failed ones, and a retry branches beside the failed attempt rather than erasing it.
  - `raven.librarian.agent.describe_turn(...)` builds the same record from a stored conversation, so a batch that saved its chats can be analyzed afterwards without hand-rolling a tree walk.

- **Exact context-fill counts, computed on your own machine.**
  - Point `raven.librarian.config.llm_tokenizer_path` at the folder where you keep your models.
    - Raven finds the `.gguf` for the model the backend says it is serving and counts with that model's own vocabulary, so the readout shows `62%` rather than `~62%`.
    - A `.gguf` file or a HuggingFace tokenizer folder works too, if you would rather name one exactly.
  - **Where the backend runs does not matter, only whether you keep the model.**
    - A model served from another machine counts exactly here as long as a copy of it is reachable by a file path from this one — local disk or a mount.
    - The exact quantization type does not matter: the file is allowed to be different from the backend's (`Q8_0` on disk, `Q4_K_XL` loaded).
    - Symbolic links are followed, so a folder of links into a central archive works.
  - **Loading takes a few seconds and happens in the background**, so the readout starts out as an estimate and sharpens once it is ready.
  - **It checks itself against your backend before believing itself.**
    - Once built, the tokenizer is asked to size two short pieces of text and the backend is asked the same; they have to agree, and only then does the readout drop its `~`.
    - This is what lets it work for any model family, and it catches a file that matched by name while belonging to a different model.
  - **It declines rather than guessing.**
    - A tokenizer file whose name only partly matches the model is not used.
    - In the case where the backend cannot be asked to confirm the tokenizer at all, only models we (the developers) have tested are trusted; anything else keeps the estimate.
    - Every refusal says why in the log (in the terminal that started Librarian; or start with `--log my_filename.log`), which also names which construction is counting for you.
  - **Two tokenizer constructions are assembled**: the byte-level one most current families share, and Gemma's, which is built differently throughout. We have tested Qwen 3.5, 3.6 and 3.8, and Gemma 4; other models using either construction are likely to work.

- **A digital-glitch effect on the avatar when the conversation is swapped out from under it.**
  - Stepping to a sibling branch, jumping to where a branch continues, starting a new chat, or rerolling a reply.
  - It runs on a clock of its own: long enough that a switch too fast to see still registers, and capped so that flicking through siblings reads as one glitch.
  - Your own postprocessor chain is left alone. The effect is laid over whatever is configured and taken off again afterwards, so a customized avatar looks like itself either side of the seam.
  - **The effect is yours to choose**, in `raven.librarian.config`: an on/off switch, the durations, and the effect itself as a fragment of a postprocessor chain.
    - It is written in the same format the animator settings use, so a look built in *Raven-avatar-settings-editor* can be copied out of the saved JSON and pasted in — a colour drain, an analog tracking wobble, or nothing at all.

- **A calculator the AI can reach for.**
  - Ask for a total, a square root or a percentage and the model works it out with a real evaluator rather than predicting the digits.
  - Nothing to switch on: it needs neither the documents nor the network, so it keeps working with both toggles off.
  - Expressions are Python's, with the `math` module's functions available under their bare names — `sqrt(2)`, `pi`, `log(1000, 10)`. Nothing else is reachable: no variables, no attribute access, no statements, and no random numbers.
  - An expression it cannot evaluate comes back as an explanation of what it does take, so the model can correct itself and answer rather than failing the turn.

- **A reply that stopped early says so.**
  - Stopping the AI keeps what it had written, which is the point of the cancel button — but what it keeps ends mid-sentence. A short grey line under the message now mentions the generation was interrupted.
    - *[Interrupted — the reply was stopped here]* for one you stopped, and *[Incomplete — Raven exited while this reply was being written]* for a chat that was closed mid-reply and reopened.
  - The line is added when the message is drawn and never stored on disk, so if you ask the AI to continue the message, that line is not part of the text the model sees. Likewise, it is not part of what an export or a script reads.

- **An *Audio input* panel** (`F9`, or the sliders button beside the mic), for setting up the microphone for voice mode.
  - The level at which the mic stops listening, and the length of silence that ends a recording, are yours to set. What you set is remembered between runs.
  - **A microphone device chooser** is one of the controls. Switching takes effect immediately, with the meter following.
    - The list is re-read each time the panel opens, so one plugged in mid-session appears if you re-open the panel.
    - Monitoring inputs are left out of it, since recording one would transcribe whatever is being played, the AI's own voice included.
  - **While the panel is open, Librarian listens without recording**: the level is live, nothing is kept, and nothing is sent to the AI.
    - This allows seeing the room's noise floor.
  - ***Measure the room*** does the arithmetic: it takes the loudest moment of the last few seconds — the figure shown right above the button, so the peak readout previews what the button will do — and puts the threshold a little above it.
  - **The automatic stop can be switched off** entirely, leaving the mic button as the only way to end a recording. That is the fallback for a room too loud for any threshold to separate speech from noise.
  - Both VU meters draw the threshold as a gray line, and it moves as you set it.
  - Starting values come from `raven.client.config`; *Reset to configured defaults* puts them back.

- **`Ctrl+Home` and `Ctrl+End` switch to the first and last sibling** of the chat message that has the blue keyboard mark.
  Bare `Home` and `End` still scroll the chat log.

- **The chat history is saved every minute while the app runs**, not only when it closes.
  - A crash loses at most the last minute of the conversation, and nothing is written while nothing has changed.
  - The interval is `raven.librarian.config.llm_autosave_interval`; `None` goes back to saving only at exit.

#### Raven-avatar

- **`atmospheric_dust`, light-catching motes drifting in the air around the character** — dust in a sunbeam, or with different tuning something nearer to pollen, snow or petals.
  - In the default chain, at the head of it: the dust is composited before the camera looks at the scene, so the particles are framed by the zoom and lit by the capture optics exactly as the character is.
  - **The particles carry a depth, and are the only thing in this pipeline that does**.
    - The character is a flat billboard, and the backdrop a flat plane.
    - So focus lives inside this filter, and sharp glints and soft bokeh discs are one population at different distances from the focal plane.
  - **`aperture` is the one expensive setting.**
    - Everything else is roughly free, `count` included, as the splat is batched on the GPU; widening the aperture makes each splat larger and costs the square of the size.
  - **With `bloom` switched off, bring `max_intensity` down to 1.0.**
    - A mote's alpha is derived as the least that can carry its light, and the headroom above 1.0 is only safe while `bloom` is downstream to clamp it back down (with its HDR to LDR exposure conversion).
  - Every parameter the filter takes is in the [filter manual](raven/common/video/postprocessor-filters.md#atmospheric_dust), and in the settings editor beside live controls.

- **The `zoom` filter can upscale with Lanczos or bicubic interpolation**, as `quality="lanczos"` and `quality="bicubic"`.
  - The zoom crops, then scales the crop back up to full size; its choices were bilinear or Anime4K. Lanczos is the sharpest resampler that runs no neural net, so it sits between the two in both look and cost.

- **`crt`, a raster projection filter** — simulates a cathode ray tube (CRT), for a retrofuturistic look.
  - The avatar is drawn by a scanning electron beam, through a phosphor mask, with the bright rows falling off as Gaussians into darkness between them.
  - **It is now in the default chain in place of `scanlines`**, which remains available as the cheap and simple version of the same idea that alternates hard between light and dark.
  - **`alpha_mode` picks the channel for rastering and darkening**: a display whose tube is simply off between the lines, so the gaps are dark, or the raster on alpha instead, so the gaps go transparent and the backdrop shows through between the lines.
    - The see-through-ness of the default chain is `translucent_display`'s job, one filter above, which is a single control rather than two that have to be tuned against each other.
  - **The mask pitch and the scanline period are in *output pixels*** rather than in fractions of the picture, so a chain tuned at one output size wants retuning at another — a 3-pixel triad is strongly visible at 1024 and invisible at 4K.
  - **Two of its parameters ship off, both for reasons that may not apply to you.**
    - Phosphor persistence needs more frames per second than the avatar can currently afford, below which a trail reads as a broken mix of overlaid still frames rather than as a continuous ghosting phenomenon.
    - The interlaced field alternation flickers, the avatar's render rate not being synchronized to your display's refresh.
      - The app itself **does** use vsync, so tearing cannot occur.
      - The issue is rather that each avatar frame, due to the timing of its arrival, spans a varying number of display refreshes, which breaks the steady alternating look that is crucial for interlacing to work properly.
  - **`brightness_compensation` is the knob to reach for first if the result looks bleached rather than rastered.**
    - The scanlines and the mask both darken the picture and the filter drives the beam harder to compensate, as a real tube does; at the default that can push the brightest parts of a pale character into white.
  - Every parameter the filter takes is in the [filter manual](raven/common/video/postprocessor-filters.md#crt), and in the settings editor beside live controls.

- **An `enabled` switch on postprocessor chain entries**, default on.
  Set it to `false` to skip a filter while its settings stay in the chain, so a look you spent a while tuning survives being switched off and back on.
  - It is handled by the chain rather than by any individual filter, and works anywhere a postprocessor chain does.

- **The settings editor says where the keyboard is, and `Ctrl+Space` reaches the text-to-speak field.**
  - The emotion chooser, the voice chooser and that field carry the blue pulse the rest of the constellation uses for the same thing.
  - `Ctrl+Space` matches what Raven-librarian uses to focus its message composer.

- **`lanczos` as an upscaler quality**, alongside `bilinear` and `bicubic`.
  - The sharpest of the three that skip Anime4K, and still under half the cost of Anime4K's `low` — worth trying if bicubic looks soft to you, but the neural upscaler is more than your GPU has to spare.
  - It is the same resampler Raven uses for still images everywhere else.
  - As with bicubic, the character's silhouette is scaled bilinearly, since a ringing alpha channel reads as a halo.
  - Note that in practice, when postprocessor effects are in use, `bicubic` often looks good enough, and is cheaper than `lanczos`.

#### Raven-fixbib

- **Records naming the same field twice are repaired too**, which is how a database export arrives.
  - A ProQuest record carries a separate `annote` for its copyright statement, its last-updated date and its subject terms, and BibTeX has no way to spell multiple copies of the same field key in the same record, so the parser rejects the entry whole — title, authors and all.
  - The repeats are merged into one field, values kept and joined by newlines, and everything else in the record is left character for character as it was.
  - **This can account for a large share of a file**, so a `.bib` assembled from several databases is worth running through this before trusting a count of it.

- **Every report names the fault**, so an unreadable `.bib` says what is wrong with it and not merely how much.
  - Each line carries the record's key, its line number in *your* file, which of the two faults it is, and the specifics — which fields repeat, which look unbalanced, or the parser's own complaint where it is neither.
  - An author reading `Bloggs, PhD, MSc, Joan` is reported as *too many commas* rather than as a suspected brace problem.
  - `--list` names every record that was repaired, not just how many. Off by default.

- **Spurious HTML in the field values is decoded**, which is the one fault here that afflicts records a parser is perfectly happy with.
  - A database that exports its web page rather than its record leaves entities behind, so a title meaning `Q&A` would reach your citations, your word cloud and your typeset bibliography as `Q\&amp;A`.
  - The result is BibTeX rather than plain text: a decoded character that BibTeX reserves is escaped on the way out, so `&amp;` becomes `\&` and the file stays as readable as it was.
  - `--keep-entities` switches this feature off.

- **A publisher's rights notice is moved out of the `abstract` into a `copyright` field of its own.**
  - The rights notice is not part of what the paper says, and anything reading the abstract as prose has to cope with it — hence publisher's names may turn up in a word cloud. This does once, in the file, what you would otherwise have to strip by hand before analysis.
  - **Moved, not deleted.** In a bibliography merged from several database exports, the notice is often the only thing saying which export a record came from, and `raven-deduplicate` keeps *all* of them when it merges — so a merged record's `copyright` field names every source it came from.
  - What each of these repairs does in detail — how repeats are merged, which entities are dropped rather than decoded, and what happens to a record that already has a `copyright` field — is in the [paper tools manual](raven/papers/README.md#raven-fixbib--repairing-a-database-export).
  - `--keep-notices` switches this feature off.

#### Raven-deduplicate

- **A new tool, `raven-deduplicate`**, for the bibliography a multi-database literature search leaves behind.
  - The problem this solves: if you search Scopus, Web of Science, ProQuest, Springer and arXiv for the same question and concatenate what they give you, your file will hold every paper once per database that indexes it — each copy in that database's dialect, with a different subset of the fields filled in. This tool finds those copies and merges them into one record.

  ```
  raven-deduplicate search.bib -o deduped.bib
  ```

  - **An audit TSV is written beside the output**, one row per merge: what was kept, what was merged away, which key matched, and every value that differed. A review has to answer for the number of duplicates it removed, and this is what that number is computed from.
  - **Nothing is written unless you ask.** Without `-o` the run reports what it would do; your inputs are never modified either way.
  - **`--judge` additionally asks an LLM about the near misses** — titles that no exact key joined, and merges whose records disagree about the DOI.
    - Off by default, since it needs an LLM backend to act as the judge.
    - The LLM is called through the same machinery Librarian uses. The same settings apply.
  - **The rules it applies are documented**: what counts as the same paper, what a DOI decides and what it does not, what a merge keeps, and why it errs toward leaving duplicates. See the [paper tools manual](raven/papers/README.md#raven-deduplicate--merging-a-multi-database-search).

#### Raven-siftbib

- **A new tool, `raven-siftbib`**, for the records a literature search returns that a review cannot actually use.
  A record carrying nothing but a title is not strictly speaking off topic — since nobody can tell what it is — it simply has no text to screen on, and a screening pass has to account for it rather than quietly carry it into the count. This removes such records and writes down what went.

  ```
  raven-siftbib corpus.bib --require abstract
  ```

  - **The criterion is yours.** `--require FIELD` keeps the records carrying that field; `--min-chars FIELD=N` keeps those whose field reaches a given length.
    - A run naming no criteria is refused rather than defaulted.
  - **`--min-chars` is for fields that are present but useless.**
    - Publishers sometimes export a truncated teaser in place of the abstract, a sentence or two ending mid-word, which satisfies a bare `--require abstract`, while still not being useful for screening.
  - **An audit TSV records what came out and why**, one row per removed record.
    - `--dry-run` reports what would go and writes nothing; the input file is never modified.
  - **Deterministic and offline.** No model, no network. Whether a record is *about* the right subject is a judgement rather than a test, and belongs to a different tool.
  - The criteria, the two output files and what the audit holds are in the [paper tools manual](raven/papers/README.md#raven-siftbib--removing-what-a-review-cannot-screen).

#### Raven-xdot-viewer

- **Graph labels now support bold and italic** when the graph says to use it.
  - GraphViz records the font it resolved into the xdot it writes, and the viewer honours it.
  - **The face is taken from the graph; the typeface is not.**
    - A graph asking for `Times-Bold` is drawn in Raven's own font, in bold — matching the weight and the slant, not the family.
    - A font name that spells its style some other way is drawn regular.

#### Constellation-wide

- **`--qr`**, which puts a scannable "Get Raven" code in the corner of any GUI app.
  - For running Raven where people are watching: a visitor sees a demo for a minute and walks off. Nobody writes down a URL, but scanning a QR code is much quicker. Off unless asked for.
  - The URL comes from the installed package's own metadata. Running from a source checkout, where there is no metadata to read, the overlay declines instead of showing a wrong address.
    - Note that usually, Raven *is* installed - into its own venv that sits beside the source tree. The QR code works fine also in this case.
  - This is a visual overlay only. The corner the overlay sits in stays clickable, and it costs no framerate in an app that is otherwise idle.

- **Drag files straight in from the file manager.**
  - Every GUI app accepts a drop.
  - A drop that arrives while a dialog is open is ignored.
  - **What a drop means is whatever that app's open button already means.**
    - *Raven-librarian*: images and documents are attached to your next message, exactly as the attach button does — mixed drops included.
    - *Raven-visualizer*: a `.pickle` opens that dataset; one or more `.bib` files open the importer dialog, with those files already filled in as inputs.
    - *Raven-cherrypick*: a folder opens it.
    - *Raven-xdot-viewer*: a `.dot`, `.xdot` or `.gv` opens it.
    - *Raven-avatar-pose-editor*: an image with an alpha channel loads as the character; a `.json` loads emotion templates.
    - *Raven-avatar-settings-editor*: an image with transparency loads as the character, any other image as the backdrop, and a `.json` as animator settings.
      - It has two image slots and a drag cannot be aimed at either — due to technical limitations, the drop event only materializes when the mouse button is released so we cannot highlight the target that would accept a drop being hovered — so the image decides: a character is a cutout, a backdrop is a full frame.
  - Drop something an app cannot use and it says so, naming what you dropped and what would have worked, rather than doing nothing.
  - The drop feature works wherever the GUI toolkit's own windowing layer does: X11, macOS and Windows.
    - **Wayland is untested** — please report if it does not work there.

- **`--repl`**, on every app and on the server: an in-process REPL for inspecting a running instance, off unless asked for.
  - `python -m unpythonic.net.client localhost` connects, and the app's own namespace is in scope.
  - For debugging intermittent issues — an instance that came up *wrong* and is still running, where the next launch will be fine and killing this one destroys the evidence.
  - **It is unauthenticated, unencrypted, arbitrary code execution inside the app, under your credentials, as a feature.**
    - Bound to localhost only.
    - **A debugging aid**: do not leave it running, and if you must access it remotely, forward a port over SSH rather than exposing one.

### Changed

#### Raven-avatar

- **The settings editor separates its postprocessor filters with a horizontal rule (line).**
  The panel lists every filter one after another, and there are enough of them now that where one ends and the next begins would not otherwise be clear at a glance.

- **The "data eyes" effect stays on for at least a second** before it fades, so a lookup that finishes quickly is still seen.
  A slow one keeps the effect on for as long as it runs, as before. The animator setting `data_eyes_min_duration` sets the minimum, next to `data_eyes_fadeout_duration`.

- **The settings editor's fractional sliders now show the value they set**, where four of them showed it multiplied by ten with an `x 0.1` label — upscale factor, animator speed, TTS speed and the lipsync AV offset.
  The animator's speed slider was the worst of them, since its label said only "Speed", so the 3 on screen was a 0.3 with nothing saying so. They read `1.4`, `0.3`, `1.0` and `-0.8` now.

#### Raven-librarian

- **A Librarian character now declares itself, and switching to a different character is one setting.**
  - A Librarian character is a JSON file — `aria1.json` — stating what it is *called* and which voice it speaks in.
  - Everything else sits beside it under the same stem and is optional:
    - `aria1.md` is its personality — character instructions for the LLM,
    - `aria1.png` is its avatar image,
    - `aria1_icon.png` is the glyph beside its chat messages, used both in the chat log and in the chat graph.
  - **`llm_char_name` then selects a character by that name.** This setting lives in `raven.librarian.config`.
    - Set it to `"Aria"` and the card, the voice and the face all follow.
    - This matches on the string inside the JSON, so a character's filenames need not resemble its name.
  - **It used to be four settings that had to be edited into agreement**. A mismatch showed as the new face answering in the old voice, or as the previous character.
  - **A character need not have a face.** One with a card and no image is an ordinary character, which is what a terminal frontend such as `raven-minichat` wants anyway. An image with no JSON still animates everywhere it did before (particularly in the avatar settings editor), but cannot be selected by name, as a Librarian character.

- **The AI is told what its setup is, once, instead of each character card saying so.**
  - The line framing the introductory block moved out of the character cards, where every author of one had to know to repeat it, and is now added automatically whenever a character is present.
  - **Its wording changed, because the old one was untrue.**
    - It used to say you could not see the text — while Librarian shows its system prompt on purpose.
    - It now says what was actually wanted: the setup is the AI's own ground, to be spoken *from* rather than quoted back or pointed at.
  - **It is added to each request rather than kept in the chat**.
    - The system prompt display in the chat log shows it under *Added to every request, not stored*, alongside the date and the loaded model, instead of it reading as prose you had written and could edit.
  - **A horizontal rule (line) now separates every part of the setup** — the notice, the system prompt, the character card, the user card — where previously only the end of the block was marked.
    - Three separately authored pieces run together read as one, and the user card in particular used to begin mid-flow, right after whatever sentence the character card ended on.

- **You can tell the AI who *you* are.**
  - Create a folder `~/.config/raven/librarian/users/`, and put a `juha.json` in it naming you, with an optional `juha.md` describing you, and an optional `juha_icon.png` for your messages in the chat.
  - **`llm_user_name` then selects it by that name.** This setting lives in `raven.librarian.config`.
  - Nothing ships — Raven has no sensible default for somebody it has never met — and without a profile you have a default name *User* and nothing else, exactly as before.
  - **Your messages can carry your own user-profile-specific icon.**
    - Until now the user always got the generic glyph, there being nowhere to declare another.
  - It is a directory rather than one file, so a name can select from several: a shared machine, or a work profile and a personal one, is then a matter of changing `llm_user_name`.

- **Hovering a message's role icon in the chat log names who wrote it.**
  - The chat log carries a timestamp and the text but no name, so the icon was the only indication of the speaker.

- **The help card (`F1`) has pages.**
  - The hotkey reference is on the first page, with nothing else, so you can now screenshot it and keep it open in an image viewer while you learn the shortcuts.
  - The chat graph's own keyboard is on the second page, with the prose that explains it, and everything else the card says *about* Librarian is on the third page, *Features*.
  - Turn pages with `Left` / `Right`, or `Home` / `End` for the ends, or the buttons in the card's new toolbar.
  - **The prose pages read as two newspaper columns**, for readability.
  - **Message attachments are described**: what an attachment is for (in contrast with the document database), what each kind asks of the model, how to attach one, and where to clean up the ones nothing refers to any more.
  - **Flipping *Internet* or *Documents* is noted as costing a pause** on the next reply. The tool declarations ride at the top of the conversation, so to switch the model's access to one or more tools, the whole chat has to be re-read.
  - The card sizes itself to its tallest page and keeps that height, so turning a page does not resize the help window under you.

- **The prompt texts are read from Markdown files now.**
  - The defaults ship under `raven/librarian/prompts/`. That folder's `README.md` documents the template variables and what each file is for.
  - Any of them can be overridden from `~/.config/raven/librarian/prompts/` (create the folder if needed) without touching the installed copy.
  - **`{model}` and `{context_length}` are gone from prompts.**
    - A prompt is built once at startup and stored as the message a chat is rooted at, so either would freeze at the value it had then while neither fact is stable.
    - Both are stated automatically in the per-turn system message instead, so you lose nothing by not writing them. A prompt for a previous version of Raven, still using one, now fails at startup, naming the issue.

- **The user data folder is now `~/.config/raven/librarian/`**, whereas previously it was `~/.config/raven/llmclient/`.
  - Named after the app you run rather than after the module that first wrote there.
  - It holds your chat history, your attachments, your document drop folder and its RAG index.
  - **Rename it by hand if you have one**: `mv ~/.config/raven/llmclient ~/.config/raven/librarian`.
    - Nothing migrates it for you, and a Librarian that finds neither starts a fresh chat history rather than saying anything is wrong. Done now, while Librarian has no outside users, precisely so the migration code never has to exist.

- **The *Tools* mode toggle has been split to separate *Internet* and *Documents* toggles.**
  - Each switch governs one group of tools outright — *Internet* the two that reach the network (`websearch`, `webfetch`), *Documents* the three that read your document database — so all four combinations mean something.
  - **Your setting carries over.** A stored *Tools* preference becomes the *Internet* setting on first start, which keeps the intent: the old switch governed web access too, so a user who had tools off gets the network off.
  - `get_current_time` answers to neither switch and is always available. The current time is injected into every reply regardless of both toggles, so withholding the tool would leave the AI reading a call it could not resolve.
  - In `raven-minichat`, the `!tools` toggle no longer exists; the `!internet` toggle has been added.

- **Librarian now opens even when the LLM backend cannot answer**, and says so instead of exiting.
  - **Previously a backend that was not running ended the app at startup with an error code** — although just reading past chats does not even use the backend.
  - A row above the message box reports what is wrong, in the words that say what to do about it — nothing is answering at that address (is the server running? is the address right?), or the server is running with no model loaded (load one).
  - It clears itself when the issue is gone. Start the server, or load a model, and the row turns green a few seconds later, names the model now loaded, and goes away. Clicking it checks immediately instead of waiting for the next check.
    - After the check goes green, Librarian again works as normal.
  - Nothing is polled while the backend is healthy — the row only exists while something is wrong, and the checking stops the moment it clears.
  - A backend that goes away *mid-session* is still additionally reported by the reply that fails, which you can reroll.
  - `raven-minichat` does the same and keeps the REPL — `!history` and `!dump` work with nothing loaded — reporting the verdict on the console. Its `!reconnect` command is the terminal's version of clicking the row.
  - `raven-pdf2bib` and `raven-importer` still exit instead, because they can run for hours — and they now also stop when the backend is *running with no model loaded*, which previously started the run and failed every step.
    - That one would read as a bug in Raven if not caught: the backend answers, so nothing looks wrong until every extraction comes back empty.
    - Neither pdf2bib nor the importer recover from a backend that goes away mid-run; that is still a run to restart.

- **Editing the system prompt no longer rewrites the one your existing chats were held under.**
  - Previously the stored system prompt was overwritten at every app start, so a conversation you had last month silently acquired today's instructions and there was no way to see what it had actually been written against.
  - Now the datastore keeps one system prompt per distinct text, and a chat stays rooted at the one it was held under. Changing the prompt back reuses the earlier one rather than creating an identical copy.
  - **On first start after upgrading, your existing chats appear under a second system prompt** — the text they were stored with, which differs from the current one.
    - Nothing is lost or moved: the app opens where you left off, and the older ones can be reached from the chat graph view.
    - However, starting a new chat will do so on the new v0.2.9 system prompt.
  - **The branch arrows in the chat log now work on the system prompt message.**
    - The arrows behave as they do on any other message; at the top of the chat they step between system prompts instead of between replies.
    - You can use this to switch between system prompts stored in the chat datastore. Alternatively, you can use the chat graph view to switch between them.
  - **A system prompt can be deleted when it is not the one in use.**
    - This **destroys the chats** held under it with it — which is the point, since in the datastore, those chats hang from that system prompt.
    - Deleting a system prompt leaves you where a new chat under the system prompt you land on would begin (on the AI greeting attached to that prompt), rather than on the bare prompt.
    - The system prompt currently in use stays undeletable, as before.
  - **Likewise, an AI greeting can be deleted when it is not the one in use** — for example, one left behind by an earlier character.
    - This destroys the chats started from it.
    - The last greeting under a system prompt stays; to be rid of it, delete the system prompt.
  - Cleanup understands this: chats under an older system prompt are **not** offered for deletion as unreachable.

- **Branching now works on the AI's opening greeting**, where it was refused before.
  - Branching sets where you are writing from and nothing else, so from a greeting it starts a new chat — which is a fair thing to want, and actually the same action as clicking the new-chat button.
  - It stays refused on a system prompt message.

- **The chat datastore is now `chat.json`, with its attachments in `chat.sidecars/` beside it.**
  - In v0.2.8, they were `data.json` and `data.images/` — the first said nothing about what was in it, and the second was named when images were the only thing you could attach, which stopped being true once documents could be.
  - **Both are automatically renamed on first start, together**, so there is nothing to do.
  - A `data.json` is adopted only if it actually looks like a chat datastore on the inside. The name is generic enough to belong to something else entirely, and the file is looked for beside whatever datastore path you configured — so if you have pointed Raven at a directory of your own, an unrelated `data.json` there is left alone.

- **The chat log now marks its ends when you reach them with the mouse wheel**, as it already did when you got there with the keyboard.
  - The wheel is scrolled by the GUI toolkit itself, so nothing in Raven was watching it.

- **The per-message hotkeys act on the message you are looking at**, rather than on the last one in the chat.
  - Scroll back and reroll, branch, speak, edit or step between siblings, and it happens to the bottommost message whose buttons are on screen — a blue dot beside them says which one that is.
  - **They used to always act on the end of the chat**, which is off screen precisely when you have scrolled away from it.
  - Reading a message taller than the window is the one case with no dot to show: its buttons are below the edge and no other message's are visible either, so the keys act on the message filling the view, and the dot returns as soon as a button row does.

- **The SYSTEM indicator now lights while the idle prefill is being read**, as it already did for a turn.
  - SYSTEM means the backend has a prompt and has emitted nothing yet, which is exactly what a prefill is — but only a turn raised it, so the app looked idle throughout.
  - Against a cold KV cache, the prefill can take a while with the GPU at its busiest.

- **`Esc` in the message composer now clears what you have written.**
  - In v0.2.8, it used to put back whatever the field held when your caret last entered it.
  - With text in the field, `Esc` clears it; press it again to leave the field.

- **The app starts with the keyboard in the chat log**.
  `Ctrl+Space`, or a click, puts the caret in the composer.
  - If you instead want the composer focused at startup, set `startup_keyboard_home = "composer"` in `raven.librarian.config`.

- **`Ctrl+P` pings the avatar**: it wakes the avatar if it is asleep (video off), and plays the "notice" lines above its head (if available for the current character).

- **Sending an empty message does nothing by default**, where it used to ask the AI to take another turn.
  - The request then ends on the AI's own reply, and current models mostly answer that with an empty message.
  - `llm_allow_empty_send` in `raven.librarian.config` switches the old behaviour back on, in both Raven-librarian and `raven-minichat`.

- **With speech on, the avatar's expression follows what it is saying.**
  - **It used to react to the reply as the text streamed in**, so the face was already showing the mood of a sentence the voice had not reached yet.
  - It now stays neutral while the reply is being written, and changes as each sentence starts to be spoken, from that sentence and the few before it.
  - With speech off, the expression follows the text as it arrives, as before.
  - Speaking a message again (`Ctrl+S`, or its speak button) does the same.

#### Raven-visualizer

- **The info panel shows each item's authors and year on a line of their own, above the title.**

- **The info panel's search counter stays up when no match is on screen**, reading `[–/N]`, so the count is there wherever the panel is scrolled.
  - Raven-librarian's chat search counter reads the same way.
  - In previous versions of Raven, Visualizer's search counter used to disappear while no match was on screen.

- **`Page Up`, `Page Down` and the up and down arrows scroll the info panel while you are typing a search**, so its results can be read down without leaving the field.
  - **Previously the field had to be left first**, and the mouse was the only way to do that without losing (`Esc`) or accepting (`Enter`) what you had typed.
  - **`Tab` now leaves it without doing either**, moving the keyboard between the search field and the info panel and keeping the search. `Shift+Tab` does the same.

- **Keyword extraction now counts nouns and proper nouns, and leaves the verbs out.**
  - A topic keyword is nearly always a noun, while the verbs of academic prose — *provide*, *improve*, *develop*, *investigate*, *identify*, *propose* — describe what a paper **does**, are the same in every field, and were crowding the head of the frequency list without saying anything.
  - Dropping them lifts the topic nouns into the top of the list instead, and removes a large share of the distinct words.
  - This is why *learning* and *learn* are counted separately, and should be: as a noun it is the topic, as a verb it is prose, and they are different words. The verb sense is now dropped along with the rest.
  - Affects the word cloud, the per-entry keywords and the frequency-based cluster keywords, for datasets imported from now on. `nlptools.count_frequencies` takes `accepted_pos=None` for the old, wider behavior.

- **An incomplete record is now imported rather than skipped.**
  - A missing title, author or year each becomes `[Title not specified]`, `[Author not specified]` or `[Year not specified]`, and the import log names every one (look in the terminal where you started Visualizer, or start with `--log my_filename.log`).
  - **Previously any of the three cost the record its place** — so an export carrying the abstract, the DOI and everything else but the authors, which is a shape whole conference proceedings arrive in, lost those records entirely along with the abstracts that were the part worth reading.
  - **The placeholders are shown, never analyzed.** The title one is Raven's word rather than the record's, and the same word on every such record, so feeding it to the keyword extractor and the semantic vector would gather those records into a cluster whose members share nothing but a field their database omitted.
    - Both stages read the abstract alone instead — which also fills a gap they had: an entry with an abstract and no title previously had no case at all. Authors and year never reached those stages to begin with.
  - **A record with neither a title nor an abstract is skipped**, with a warning naming it.
    - There is nothing to read, and its analysis text would have been the placeholder by itself.
  - A re-export writes the record's own author field back out, or nothing where it had none — never the placeholder, which would put Raven's words into somebody's bibliography as though a database had said them.

- **The info panel marks its ends when the mouse wheel *arrives* at one**, where previously it only did so once you were already there and turned the wheel one more notch.

- **A blue dot now marks the current info panel item** — the same mark, in the same shape, that Raven-librarian puts beside the chat message its hotkeys will act on, in place of the glow the item's buttons used to have.
  - It is drawn as part of the panel, so whatever covers the panel covers it too; up to v0.2.8, the old glow (incorrectly) floated on top of the word cloud window.

- **The importer now strips the publisher's rights notice off an abstract**, so `© 2022 IEEE.` and `This article is distributed under the terms of the Creative Commons Attribution 4.0 License` stop being treated as part of what a paper says.
  - A database export often appends one to abstracts it carries; everything downstream would then read it as prose.
  - **The word cloud is where you will see the difference**, with publisher names and licence wording largely gone from it.
    - A publisher named in the body of an abstract still counts, as it should.
    - `publisher_stopwords` in `raven.visualizer.config` still exists and still works; it now has much less to do.
  - **A paper *about* copyright keeps every word.**
    - That is the hard case — the phrases a notice is built from are also things a scientific abstract discussing open licensing says.
    - So the copyright sign is trusted on sight, while wording that is ordinary English (*All rights reserved*, *copyright held by*, a licence-grant clause) counts only where it opens a sentence, which is what appended boilerplate does and a clause inside an argument does not.
    - A bare *copyright* is never a match, and only the tail of an abstract is examined at all.
  - From Python, available as `raven.common.text.strip_boilerplate` for anything else reading a database-exported abstract, with `find_rights_notice` for a caller that wants to show what it removed rather than discard it.

- **LLM cluster keywords are now made comparable across clusters.**
  - Only affects `clusters_keyword_method = "llm"`.
    - The prompt is `config.clusters_llm_keyword_canonicalization_prompt`, and the log names every replacement it applies. (See the terminal you started Visualizer from, or start with `--log my_filename.log`.)
  - **Each cluster is keyworded on its own**, so one concept can come back under several spellings — an acronym in one cluster, its expansion in another, a stray capital in a third — which would cause two clusters sharing a topic looking as if they didn't.
    - Now a second pass over the whole vocabulary folds the variants together once every cluster has been seen.
  - **The LLM is asked for a mapping, not for a rewritten list, so the result can be checked.**
    - A replacement is applied only when it is itself one of the keywords the first pass extracted, which means an invented or rephrased term cannot reach the dataset — it is dropped instead of trusted.
  - Word clouds and cluster labels read the same list, so both benefit from this.

- **The importer's two LLM steps no longer run as a conversation with the assistant character** — cluster keyword extraction and abstract summarization.
  - Both outputs are parsed by the importer rather than read by a person, while the character card asks for Markdown, for a reported train of thought, and for conversational prose — all of which had to be undone before the result could be used.
  - Each of the two prompts already states its own task, so the character card was not needed there.

#### Raven-cherrypick

- **The thumbnail grid scrolls smoothly**, and flashes an arrow at the top or bottom edge as you arrive there, and again if you press or wheel further.
  - It was the last view in the constellation that jumped. A rebuild — changing the filter, or the tile size — still repositions instantly.
  - `SMOOTH_SCROLLING`, `SMOOTH_SCROLLING_STEP_PARAMETER` and `SCROLL_ENDS_HERE_DURATION` in `raven/cherrypick/config.py` tune or disable both.

- **"Open image folder" now shows you the pictures.**
  - It opens in the thumbnail grid, listing the current folder's images as you browse.
  - Walk into a folder and press **Pick folder** to take the one you are looking at.
    - Clicking a folder and pressing the button still takes that one, and the line above the buttons names whichever would be picked.
  - The images are there to be looked at, not picked — they are how you judge whether this is the right folder, instead of remembering what its name meant. So they are dimmed and do not respond to clicks, the answer this dialog gives being a folder.

- **While comparing, picking the winner is now `Shift`+a digit** rather than the bare digit, so that the hotkey `1` means "zoom to 1:1" everywhere.
  - Including in Cherrypick, and also in compare mode, where 1:1 previously could not be reached from the keyboard at all. This is a change to a key you may have in your fingers, and the only one in this release.
  - `1` is 1:1 in the chat graph and the graph viewer too, so it now means one thing across the constellation. A bare digit could not both do that and pick a winner; reaching for 1:1 while comparing would have thrown you out of compare mode instead.
  - `Numpad 1` works as well, for keyboard layouts where the main-row digits are shifted (such as azerty).

#### Raven-pdf2bib

- **The extraction steps no longer run as a conversation with the assistant character** — authors, title, keywords, abstract and the rest.
  - They run on prompts that already tell the model its answer "will be sent to a computer program that cannot understand natural language". The per-step progress indicators on stderr are unchanged.
  - When a step fails, the error report shows the model's thinking trace and its final answer laid out the way Librarian's export buttons lay them out, so a trace in an error report and a trace in an exported chat read the same way.
    - The usual cause of an empty step is the model overthinking until the token budget runs out, which is what the trace shows.

#### Raven-xdot-viewer

- **The search field wears the blue keyboard mark while it has the caret**, as in the other apps.

- **Small labels are sharper when zoomed out.**
  - Graph text is drawn from fonts prepared at a set of sizes, and there are now more of them at the small end, so a zoomed-out label is drawn close to its own size instead of stretched or shrunk from a distant one.

#### Constellation-wide

- **The file dialog can be driven from the keyboard.**
  Every app that opens a file browser has this.
  - **`Enter` goes as deep as the entry allows** — into the directory under the cursor, or accepting the file under it where there is nothing deeper — and **`Ctrl+Enter` accepts where you are**, as the OK button does. A line above the buttons names the path OK would return, and updates as you move.
  - **The parts that were mouse-only are keyboard-reachable now**: the shortcuts panel down the left side, the file type list, and a path field for the paths that do not come from browsing — one pasted from a terminal or from an external file browser, or a root like `/mnt` that is nowhere near where you are.
    - **The path field (`Ctrl+L`) says what `Enter` will do with it** — green while it names a folder that exists, red once it cannot lead anywhere, and plain while you are on your way to one (partial match). So a path that is stale, or mistyped at the far end, shows it as you go.
      - The path field does not have completion; that is what the filter (`Ctrl+F`) field is for (and it supports fragment search, e.g. "cat photo" for "photocatalytic").
  - **`F1` (or clicking the new help button) lists the keys**, on a help card that names the dialog it belongs to and offers only what that dialog instance can actually do.
    - Help on marking appears for a dialog where several files may be picked.
    - Help for thumbnails appears where there are files to show.
    - The text field is described as finding or as naming according to whether you are opening or saving.
  - Every key, and what each view does with it, is in the [file dialog manual](raven/vendor/file_dialog/file-dialog-manual.md).

- **The file dialog's find field says whether it found anything.**
  - Its text turns green while something in the folder matches what you have typed and red when nothing does — the same colours Raven-visualizer's search field uses — so a listing that has gone empty is distinguishable at a glance from a typo.
  - Typing `..` counts as a match: this way, the standard "up" path answers a search like any other name.
  - A save dialog leaves the field uncoloured, since there it names the file to be written, and a name nothing matches is the ordinary case.

- **The file dialog offers file types only where an app asked for them.**
  - **A dialog whose caller named no types used to list some 170 extensions** — `.vhd`, `.qcow2`, `.msi` and the rest — a menu of formats the app mostly has nothing to do with; in a folder picker it filtered a listing that holds no files at all. These cases now offer "all files" and nothing else.
  - **A folder picker offers no file types at all**, the `Show` control and the two keys that reach it being gone there. A type filter applies only when picking or saving files.
    - This also takes away the blank `Show` box that the pose editor's *Save all emotion templates* used to show, and Raven-cherrypick's *Open image folder* loses it too.

- **The cursor breathes.**
  The blue mark showing which entry the keyboard is on now pulses slowly, in the file dialog's list and in every thumbnail grid — Raven-cherrypick's included, where it is the same mark on a tile.
  - It costs no frame rate when nothing else is happening: apps that drop to a low frame rate while you read keep doing so, and the pulse simply runs at that rate (framerate-compensated so the animation speed is not affected).

- **A blue border says which control has the arrow keys.**
  - In the file dialog it marks whichever control the caret is in — the find field, the path field, the file type list, the listing, the shortcuts panel — so a chord that hands the keys elsewhere shows where they went.
  - The same mark appears on the layout engine list in Raven-xdot-viewer and on the browsable lists in both avatar editors, which the toolkit draws nothing on at all: the key that hands them the arrows used to look like a dead key until a value happened to change.
  - It is the blue the keyboard cursor already pulses in, breathing at the same rate, so several marks on one screen read as one idea rather than as things blinking at each other.
    - Two can be lit at once on purpose: the border says where the keys are, the cursor says what `Enter` would act on, and in this dialog those are different questions.

- **The file dialog can show hidden files and folders**, from a Hidden checkbox next to Thumbnails or with `Ctrl+H`.
  - **Whether they were shown was fixed when the app built its dialog**, with no control at all, so a dotfile — or a config directory in a folder picker — was simply out of reach.
  - The choice holds until you change it back.

- **The file dialog's sort now works via buttons, not via table headings.**
  - This was necessary for technical reasons; particularly, to have the uniform sorting UX for the list and thumbnail-grid views.
  - The table heading row can still be used for drag-resizing the columns, but clicking the headings now does nothing.

- **The file dialog is resizable, and opens larger.**
  - Drag its border when a directory warrants more rows than the default shows; every app that opens a file browser gets this. The new default is chosen so that reaching for the border should be the exception rather than the routine.
  - It will not shrink past the point where its own controls stop fitting — the sort buttons are fixed-width and cannot reflow, so below that size the Thumbnails checkbox would be clipped off the edge.
  - In the thumbnail view, the tiles reflow to fill the new width as you drag.

- **One idle frame rate for the whole constellation, and it now actually means a rate.**
  - Every Raven GUI app drops to a low frame rate while nothing is happening, to conserve GPU and CPU — thus reducing wasted electricity, saving a laptop's battery life, and helping fans to run quieter.
    - That rate is a single setting now — `GUI_IDLE_FRAMERATE` in [`raven.config`](raven/config.py), so changing it reaches every app at once. The default is unchanged from v0.2.8, at twelve frames a second.
  - **Raven holds that rate even when frames are expensive.**
    - Up to v0.2.8, the throttle used to sleep a fixed interval *on top of* whatever the frame had already cost, so the two agreed only while frames were nearly free. A view whose frame took 60 ms landed nearer seven frames a second than the twelve asked for, the throttle taking its cut from a rate that was already low.
    - As of v0.2.9, it now sleeps out what is left of the frame's budget, so a heavy view idles at the rate you set. Past the budget there is no sleep at all and the app runs flat out, which is what a cap on rate rather than on effort means.
  - If you had edited `IDLE_SLEEP_S` or `INPUT_ACTIVE_S` in an app's `config.py`, those are gone. Set `GUI_IDLE_FRAMERATE` — frames per second, where the old one was seconds per frame — and `GUI_INPUT_ACTIVE_S` in the top-level `raven.config` instead.

- **Your own settings overrides can live outside Raven's source tree now.**
  - Put them in `~/.config/raven/overrides.json`, keyed by config module (`"raven.librarian.config": {"llm_backend_url": "..."}`), and they win over what `config.py` ships.
  - **The backend URL naming your other machine, the audio device that exists only on this machine, your own name** — those stop being edits to tracked files that a `git pull` may want to change underneath you, and stop showing up in `git status`.
  - Editing a `config.py` directly still works, and is unchanged; `overrides.json` is an alternative.
  - **Only settings that already exist can be overridden**: a misspelled name, or a value of the wrong kind, is reported in the log and ignored rather than quietly becoming a setting nothing reads. A file with a syntax error is reported too, and Raven starts anyway on the shipped defaults.
  - The format — including how to reach a setting held inside another, and how to comment one out — is in the README, under [*Settings that belong to your machine, not to Raven*](README.md#settings-that-belong-to-your-machine-not-to-raven).

### Fixed

#### Raven-avatar

- **`bloom` no longer draws a halo around the avatar's outline.**
  - The antialiased edge picked up light from the empty space around the character. **The character itself was never affected** — the old and new readings agree wherever a pixel is fully opaque.
  - **It now decides what is bright by the light a pixel emits rather than by the colour it carries.**
    - In a straight-alpha frame, those differ wherever a pixel is not fully opaque: the colour alone is what the pixel *would* look like if it were, which for a nearly transparent one can be a large number attached to almost no light. The old reading called such pixels highlights and blurred that colour outward.

- **In the pose editor, keyboard shortcuts no longer fire behind a modal dialog.**
  - Every failed character-image or emotion load is reported through one, and the guard that suppresses hotkeys did not count it as a dialog — so the `Enter` that dismissed the error also did whatever `Enter` does in the editor behind it.

- **In the settings editor, the same guard missed the backdrop-image browser**, leaving hotkeys live while it was open.
  - The app's four other file dialogs were already covered.

#### Raven-librarian

- **On Windows, saving the chat no longer fails if another program happens to have the file open for a moment** — an antivirus scanner checking what was just written, a search indexer, a sync client.
  - The save is now tried again for up to ten seconds. This matters most at exit, with no later save to fall back on.

- **Startup no longer sometimes fails its first resize with "Alias already exists".**
  Loading the avatar's settings and the startup resize could set up the avatar's backdrop at the same moment, and the resize that lost aborted before re-laying out the chat log for the window's size.

- **The avatar's expression is no longer lost when it changes while the avatar is asleep (video off).**
  Switching to another chat sets the avatar's emotion from the message now on screen, and if the idle timeout had switched the video off, the change happened out of sight. The avatar now wakes and takes the expression once its video is back.

- **The help card no longer describes the *Speculation* toggle**, which has been gone since v0.2.8.
  - What it said about when a reply is marked *[no sources retrieved]* now matches what the app does: whether the marker is *shown at all* follows *Documents*.
  - Worth stating alongside it, since the marker's wording is easy to read as being about documents only: **anything retrieved counts as a source** — a document match, an attachment, or a tool result, a fetched web page included.

- **The character card no longer reaches the model as a code block.**
  - The character card is Markdown, and the two paragraphs naming the character were indented four spaces — which is what a code block *is* — while the rest of the card was not.
  - The model was therefore shown the sentence establishing who it is as if it were a listing.

- **A stored message now wears the icon of the character that wrote it, not the one loaded right now.**
  - Up to v0.2.8, every AI message was drawn with the currently configured character's icon, so a chat with turns by several characters showed them all as the same one. Most visible in the chat graph (new in v0.2.9), where a whole branch of them is on screen at once.
  - A character that cannot be identified (via the same mechanism as `llm_char_name`) gets the generic AI glyph rather than somebody else's face.

- **Copying a long tool result now copies the whole document, not the part the chat log had room for.**
  - A fetched page too long to show inline is kept as an attachment and previewed as an excerpt; the copy button was incorrectly taking just the preview.
  - **Copying the whole chat log keeps the excerpt**, and now says so, naming the attachment and its length. A log with several fetched long pages inlined would be unreadable, and it is the log rather than a single message that tends to get shared onward.

- **Closing Librarian with `kill`, a logout or a session manager now saves your chat.**
  - Up to v0.2.8, it saved once, when it exited cleanly, and a termination signal never reached it.
    - The audio library installs signal handlers of its own that hand the signal to an event queue Raven does not read, so a plain `kill` was discarded and did not even stop the app.
  - Such a signal now ends the render loop the way the window's close button does, and everything that runs on the way out — saving the chat, releasing the avatar on the server — runs.
  - Pressing `Ctrl+C` in the terminal where you started Librarian was never affected by this issue; it has always triggered a clean exit.

- **The send key now works when the composer does not have the cursor.**
  - `Ctrl+Enter` (or `Enter`, depending on your `send_message_key` setting) only sent while you were actually typing in the message field — so after a send, or after clicking anywhere else, the key did nothing and the Send button was the only way.
  - Most visible when you want to send an *empty* message, which is how you ask the AI to take another turn on its own (when this feature is enabled in `raven.librarian.config`): there was nothing to type, so there was nothing to press.

- **Continue no longer erases the message it was continuing** — on LM Studio and other backends without an explicit continue flag, which is where it was broken.
  - Asking the AI to carry on from where it stopped replaced the reply with the continuation alone: a message reading *1. Spring / 2. Summer* came back as *3. Autumn / 4. Winter*, and the first half was gone from the chat.
  - Those backends send only the new text, and Raven was storing that as the whole message. On oobabooga, which continues through a request field of its own, Continue was already working and is untouched.
  - **The thinking trace went the same way**, which is what you see if you stop a model mid-thought and continue: the trace stayed on screen for the whole of the new generation and vanished when the message completed. Both halves of a reply are now carried across.
  - **Continuing still records a new revision**, so the message as it read before is kept in the chat message's edit history. Unlike reroll, it does not spawn a new sibling.

- **An AI reply in progress no longer follows you into a different chat.**
  - Starting a new chat, switching a message's siblings, or jumping to where a branch continues while the AI was writing left that reply running, and it then delivered itself into whatever conversation you had moved to — appearing as a reply to a question asked on a different branch, and taking the chat position with it, so a message typed next attached itself somewhere unexpected.
  - **The reply is not thrown away.** It finishes on the branch it was generated for and is waiting there when you come back to it, which is what a branching chat ought to do; what stops is its claim on the view.

- **Cancel (`Ctrl+G`) now works while the model is still reading the conversation**, which on a long chat is where most of the wait is.
  - Cancelling asked the reply to stop at its next word, and before the first word there is no next word — so through the whole prompt-reading phase, which can run to tens of seconds on a branch with documents attached, the button did nothing.
  - It now abandons the request outright, and the backend stops working on it. Once text is arriving, cancelling behaves as it always did, and keeps what the model wrote so far.

- **The speculative prompt-reading Raven does while you are idle no longer holds up your next message.**
  - After a reply, Raven quietly asks the backend to read the current conversation, so the next turn's KV cache starts warm, so that the model starts replying immediately.
    - That reading went on to the end whatever happened next — up to a minute on a large chat — and anything you sent meanwhile waited behind it.
  - The speculative read is now dropped the moment it stops being useful: when you send, so your message goes straight out, and when you move to a different branch, which makes the reading pointless anyway since it was warming the branch you left.

- **Send and Reroll now refuse while a reply is in progress**, rather than starting a second one alongside it.
  - Two replies writing the same conversation interleaved their results. The Send button says why in its tooltip, and points at Cancel.

- **A thinking model's reasoning no longer ends up as part of the answer.**
  - Most current models are put *inside* the thinking block by their own chat template, so what reaches Raven carries only the closing `</think>`, and nothing before it says the text is a thought. On a backend that hands the raw stream over to Raven rather than splitting the reasoning off itself, the whole trace stayed in the answer, tags and all.
  - It is recognized at the close now. **The stored message keeps a clean answer and a separate trace**, the same as on a backend that does the splitting.
  - **In the chat log the reasoning moves into its bubble the moment the model stops thinking**, rather than staying in the answer until the whole reply finishes, and the answer then starts fresh. In `raven-minichat`, which cannot unprint, the closing marker says retroactively what it covers.
  - Not caught at the *start* of the thinking, which needs a signal the stream does not carry. Until the close arrives the reasoning is still shown as the answer.
  - LM Studio splits the reasoning off itself, so nothing changes there — thoughts render into the thought bubble right from the start.

- **A crash while the chat datastore is being written can no longer destroy the datastore.**
  - The save serialized straight into `chat.json`, which truncates the file as its first act — so a process that died anywhere in the write left a fragment where the whole history had been.
  - The new file is now written beside the old one and moved into place once it is complete and on disk, so what survives is either the previous save or the new one.
  - **Worst case you lose the current session rather than everything.**
    - And in most cases, not even that much — since as mentioned in the *Added* section above, v0.2.9 autosaves the chat history once a minute whenever anything has changed there.

- **Markdown headings now render as headings in the chat log**, instead of arriving with their `#` markers intact.
  - A heading is a block-level construct, and the chat view used to wrap every paragraph in a colour tag before handing it to the renderer — which makes the whole thing one paragraph, and a heading cannot occur inside one. The colour is passed alongside the text now.
  - Models that organize a long answer under headings (such as Qwen) are the ones this was costing.

- **The context-fill readout no longer collapses to a fraction of the truth.**
  - In v0.2.8, a chat with three papers attached, genuinely filling 68% of the window, could show `7%`: the readout takes its exact figure from the LLM backend, and LM Studio's can come back an order of magnitude short for a conversation it has already been asked about.
  - As of v0.2.9, Raven now disbelieves a figure far below its own estimate, and goes on showing the estimate's `~` rather than a confident wrong number.

- **The app no longer freezes for seconds when you move to a part of the chat that has documents attached.**
  - Switching between a message's siblings, or otherwise moving through the chat, refreshes the context-fill readout — and that used to read every attached document to count it, extracting a PDF's text on the spot. Everything you typed during that wait arrived at the end of it, so the app read as hung.
  - The readout now counts documents it has already read, leaves the rest to the check that follows a moment later, and shows `~` while any are outstanding.
  - The reading itself is no longer silent either: the new READING indicator (in the avatar panel) is lit for as long as it takes, so the `~` has something beside it saying what is being waited for.

- **Running `raven-librarian` and `raven-minichat` at once no longer loses one of the two sessions.**
  - Each holds the whole chat datastore in memory and writes it back on exit, so whichever closed last silently discarded everything the other had done — including a chat you were in the middle of.
  - The second app to start now says the datastore is already open, names it, and stops. Two Librarian instances did the same thing to each other, and are covered too.
  - **The claim is released when the process ends, crash included**, so there is no stale lock to notice or clean up.

- **The chat view now opens at the end of the conversation**, instead of part-way down it.
  - On startup, and after jumping to a chat's continuation, the latest message could be below the fold. **Pressing `End` found it there, so nothing was ever missing** — the view had simply stopped short.
  - The longer the conversation on screen, the further short it stopped.

- **The AI's opening greeting could be rerolled and continued**, which it is not supposed to allow — and the greeting in use could be deleted, which **destroys all chats below it**.
  - The buttons ask one shared list whether the message is a greeting, and that list was computed lazily, so the first question consumed it and the rest were answered from what was left: nothing. Which reads as "not a greeting". This is now fixed.

- **Two tooltips described the attachment store as holding images**, which stopped being the whole story once documents became attachable.
  - The two buttons that open that folder — one on an attached image, one on an attached document — also gave it two different names, though it is one folder.

- **List bullets and numbers no longer strand themselves when the text above them moves.**
  - Expanding or collapsing a message's thinking trace pushes the answer below it up or down — and the markers of any list in that answer stayed where they had first been drawn, leaving a column of orphaned numbers in the margin beside text that had walked off without them.
  - They travel with their line now, which also covers window resizes and message edits. Affects every Raven app that renders Markdown, not just the chat.

- **A stopped reply from a thinking model no longer reports a fraction of the tokens it generated.**
  - When the count has to be worked out locally — `raven.librarian.config.llm_tokenizer_path` is set and the backend reported none, which is what happens when you stop a reply part-way through — only the visible answer was counted, while the elapsed time beside it covered the thinking as well.
  - On a model that spends most of a turn reasoning, that left the `[Nt, Xs, Yt/s]` line under the message understating both figures by most of the turn.

- **Attaching a document no longer freezes the app while it is read.**
  - Reading a large PDF takes a while — for example, nearly four seconds for an 8.5 MB paper — and it used to happen before the attachment appeared at all, with the whole GUI unresponsive meanwhile: no typing, no buttons, no hotkeys. The attachment chip now appears at once and reads its document in the background.
  - The chip says which state it is in: **pulsating** while its text is being read, **calm** once it is ready, **red** if the document turns out to hold no text. Hovering a red chip — its icon or its filename — says what went wrong.
    - Previously a document with no readable text was reported in a dialog and then silently dropped, so the message went without it.
    - The scanned-PDF case is a common cause of a text extraction: a page of images has nothing for a text extractor to find. Run it through an OCR app first (e.g. `ocrmypdf`), and attach the resulting text instead.
  - **A message cannot be sent while an attachment is red, or still being read.**
    - The send button is disabled and says why; the send key refuses, flashing the send button red.
    - To send, wait until the read completes; and if an attachment went red, remove it.

- **Attaching a document no longer reads it twice.**
  - Its text was extracted once when you picked the file, to tell you straight away if a PDF turned out to be scanned pages with no text in them, and then extracted all over again when the message was sent.
  - For a large file each pass is seconds, so the wait happened twice for no reason. The first result is now kept and reused.
  - The cache is kept for the duration of the Librarian session, and is keyed by the file's contents, so it cannot go stale: a document whose bytes differ is a different entry.

#### Raven-cherrypick

- **Compare mode no longer skips an image, and no longer leaves the wrong picture cached behind it.**
  - The cycle would advance — the overlay number changed, the grid badge lit up — while one of the images never appeared, its slot showing one of the others instead. A three-image comparison would show you two, the same two every loop.
    - The bug was that cancelling compare mode filed the frame it was parked on under the index of the image you were looking at *before* compare mode started. From then on that index displayed the wrong picture — in compare mode, in the main view, and in the status bar's dimensions — until something reloaded it. So the mix-up outlasted the compare session that caused it, and came back every time you returned to that image.
    - Thus, which image was displayed wrongly depended on where you cancelled, which is why it seemed to come and go: cancel on the frame you started from and nothing went wrong at all.
    - **No file was ever touched** — this was the in-memory cache of decoded images handing back the wrong one, and reopening the folder cleared it.

- **A newly loaded image sometimes never appeared.**
  - It announced itself from a background thread while the previous one was still being drawn, and the announcement was cleared after that drawing finished rather than before it — so an announcement arriving mid-draw was discarded.

- **The image-number indicator now follows the compare cycle.**
  - The small number in the main view's bottom-left corner stayed on whichever image was current when you entered compare mode, so it named the wrong image for every frame of the loop while the overlay number and the grid highlight both moved.
  - It now names the frame on screen, and goes back to the current image when you leave. The window title follows the cycle too, for the same reason — it named the image you had left behind.

- **`Ctrl+Shift+C` during a compare cycle no longer marks the wrong image as the winner.**
  - Every other triage control is unavailable while comparing — the keys are ignored, the toolbar buttons and grid clicks are disabled — but this one chord slipped through, and it acted on whichever image was current *before* you started comparing rather than on anything you were looking at.
  - **Marking moves files**, so that put a picture you had not chosen into `cherries/` and the rest of the compare set into `lemons/`. It is now ignored during the cycle, like the rest.
  - The intended sequence is unchanged and still works: press the `Shift+digit` of the frame you want, which leaves compare mode on that image, then `Ctrl+Shift+C` to crown it.

- **Undo and redo are no longer (incorrectly) available mid-comparison**, by button or by key.
  - Both move files and then jump to what they moved, which left the grid pointing somewhere the cycle had not chosen.
  - `Ctrl+Z` and `Ctrl+Y` were already ignored while comparing; `Ctrl+Shift+Z` and the two toolbar buttons were not. Leave compare mode and they work as before.

#### Raven-visualizer

- **Search highlighting now marks what was typed when it contains `+`, `*`, `?`, `|`, `^`, `$` or a backslash.**
  - These were read as regex syntax: `C++` highlighted just the `C`, `a|b` every `a` and every `b`, and `^` or a backslash nothing at all.
  - **Which titles *match* was never affected**, only the red marking inside them.

- **The info panel's search counter and next button are right after going to one of the last matches.**
  - Those matches cannot be scrolled to the top of the panel, so the counter named an earlier match that was still on screen, and *next* stayed enabled while doing nothing.
  - The match you went to is now the current one until you scroll away. Likewise, *next* is now disabled when every match is above the view.

- **Raven-visualizer starts even when the LLM backend is down.**
  - With cluster keywords set to `"llm"` (or summaries on), the app used to exit at startup — no window, no message, exit status 255 — if the configured LLM backend did not answer. A feature that matters only while importing was killing every session, including the ones that never import anything.
  - The check now runs when the importer window is opened; the app opens as usual and says nothing about a backend it is not going to use.
  - `raven-importer` (the CLI tool) still stops rather than starting, which is the right answer for a batch tool: the check runs before any of the expensive stages, so nothing is lost, and finishing with frequency keywords where LLM ones were asked for would write a dataset quietly worse than the one requested. It now names what needs the backend and exits **2**.
  - **A failed import exits nonzero at all now.** Any error used to be logged as a warning and the process then exited **0**, so an import that failed reported success to whatever ran it.
  - **`raven-importer` gained `--backend-url`**, to point one run at a different LLM backend — the same spelling every other Raven tool uses. It had `--server-url` but no way to say where the LLM was.
  - **In the Visualizer, an import whose backend is unreachable now finishes instead of failing.** It falls back to frequency keywords and skips summaries, and says which of those it did in a notice above the status line, with the backend it tried and what to do about it underneath. Stop is there for anyone who would rather start the backend and run the import again.
  - **A dataset now records which cluster keyword method actually built it.** Keywords look the same whichever way they were arrived at, so there was previously no telling a dataset built as configured from one built by the fallback above. Datasets written by earlier versions do not carry the field and load exactly as before.

- **The wheel over the word cloud or the importer no longer disturbs what is behind them.**
  - Both float above the main window, and a wheel over either was taken as one over whatever its rectangle covered: the info panel would flash its end-of-scroll marker, or the plot would refresh the tooltip under a pointer that was not on it.
  - The app now asks what the pointer is actually on rather than whether it lies within a rectangle, which stays true of a rectangle with something drawn over it.

- **The LLM cluster-keyword step no longer builds a prompt too large to send.**
  - Every entry of a cluster went into one prompt, which holds while the clusters are small and does not in general — on a corpus whose search aimed at one topic, the largest cluster can carry hundreds of entries, and with abstracts attached that is a prompt of a few hundred thousand tokens.
  - The backend then either refuses it or silently drops the far end, and neither is a keyword list; the cluster it happened to was the largest one, whose label matters most.
  - An oversized cluster is now described from an even sample of it, spread from its centre outwards, so the label reflects the whole cluster rather than only its densest part. Which entries those are is worked out from the embeddings rather than from anything the clustering algorithm reports about its own members, so it reads the same whichever algorithm produced the clusters.

- **A bibliography record that cannot be parsed no longer ends the import.**
  - **One bad record used to abort the run and discard every record already processed** — an hour of work on a large bibliography, with no way to get past it — and whether a record is bad is a question of what some exporter wrote, not of anything visible beforehand.
  - Such a record is now logged and skipped. A failed dehyphenation does not even cost you that: being cosmetic, a failure there leaves the abstract untidied and keeps the record.

- **The info panel's smooth scroll is now really stopped when the panel's content is rebuilt**, rather than being told to stop by a call that tidies up after it and leaves it running.
  - A scroll in flight kept moving the panel through the swap, over the position the rebuild had just restored.

- **The plot's mouse hover and click-to-select now work on small datasets.**
  - Finding the datapoints under the cursor asks for a fixed number of nearest neighbours, and a dataset with fewer points than that gets an answer padded out with placeholders; those were read as real datapoints.
  - Below the threshold — a few dozen entries, which is an ordinary size for a focused bibliography — the hover highlight, the annotation tooltip and click-to-select therefore all did nothing at all.

#### Raven-xdot-viewer

- **The keyboard shortcuts work again from app start.**
  - `Ctrl+O`, `Ctrl+F`, `F1`, `F11` and the rest were dead until you clicked somewhere: the search field counts as focused from the moment the window appears, with nobody having touched it, and every shortcut was being held back for it.
  - Typing in the search field still keeps the plain keys to itself, which is what the check was for.

- **Dismissing an error dialog no longer also acts on the graph behind it.**
  - The dialog floats over the canvas, so clicking its button re-centered the view on whichever node happened to sit under the pointer.
  - v0.2.8 fixed the keyboard half of this; the mouse half was still open, because the graph's handlers are global — they fire wherever the cursor is — and decided "is the mouse over the graph?" geometrically, which cannot tell that a dialog is covering it. The app now asks what the pointer is actually on.

- **Button flashes and error reports in the file dialog no longer fade in steps.**
  - The idle throttle, which drops the app to a low frame rate when nothing is happening, asked only the graph whether anything was animating — so a flash lasting a second, or a report standing for three, ran at the idle rate once the half second bought by your click had passed.

#### Constellation-wide

- **Refreshing the file dialog now works after the folder it is showing has been deleted.**
  - Before, `F5` and the refresh button silently did nothing, which is exactly when you reach for them.
  - A folder deleted and recreated under the same name — rebuilt by a script, say — is now simply listed again. One that is gone for good sends the dialog to its nearest remaining parent, and the dialog says so.

- **Letters that go missing from text at startup now come back by themselves.**
  - Once in a while an app starts with one letter drawn as a blank gap wherever it appears in one font style — every `k` in plain text, say, while bold text keeps them.
  - A few seconds after startup, every app now makes the GUI toolkit redraw its font data, which puts such letters back. This is a workaround: it covers damage done during startup, where it has been seen, but a letter lost later in a session stays lost until a restart.

- **Code backgrounds, underlines and code-block borders now appear in text that was hidden when it was drawn** — a collapsed thinking trace once expanded, and a help card's pages past the first.
  Such text used to be decorated while hidden, which draws nothing, and nothing redrew it.

- **Markdown styling no longer lands beside its text after an emoji.**
  - Each emoji — or any other character outside the Basic Multilingual Plane (BMP), such as mathematical letters — before a bold, italic, code or link span shifted that span one character to the right: in `😀 **bold** end`, the bold fell on "old " instead of "bold", and a link's colour sat one character off the same way.
  - The emoji itself is still drawn as a missing-glyph box, the renderer having no emoji font yet.
  - This affected chat messages and help cards alike.

- **Closing an app no longer risks a crash on the way out.**
  - The Markdown renderer runs background threads that keep drawing after the window is gone, and they were not stopped before the GUI was torn down — so on an unlucky close the app died with a segfault instead of exiting.
  - Most likely while a Librarian message full of links was still being drawn in the chat log, which is why it showed up when closing Raven-librarian during startup, but every app that renders Markdown could hit it, including ones that only ever show a help card. The Markdown threads are now stopped and waited for before teardown.

- **An app no longer runs at full frame rate for the rest of the session after Raven-server goes down.**
  - Losing the video stream makes the avatar renderer pause itself, and pausing told the server first — the same server that had just gone away — so the call failed and the renderer stayed marked as running. The idle throttle reads that mark, so it never engaged again.
  - Telling the server is now a courtesy done last, and a missing GUI widget cannot skip the mark either.

- **`&amp;` and `&nbsp;` no longer survive into text taken from a bibliography.**
  - A database that exports HTML into a BibTeX field leaves them there, and Raven decoded the neighbouring entities (`&lt;`, `&le;`, `&auml;`) while passing these two through — so a title reading `Q&A` displayed as `Q&amp;A`, in the Visualizer's word cloud and info panel and in Librarian's citations alike.
  - An escaped entity is still decoded only once, so a source that wrote `&amp;lt;` to mean a literal `&lt;` keeps saying that.

- **Dehyphenation no longer crashes on text that leaves a line with no words in it.**
  - This could fail a Visualizer import part-way through a bibliography — losing the whole run — and made Raven-server's `sanitize` endpoint answer HTTP 400.
  - Two things produce such a line, and both are handled now: a line holding only spaces, which is not the *empty* line that marks a paragraph break; and rejoining a sentence broken across a hyphen, which can take the last word off the line it came from.

- **Bibliographies and imported documents now get the same defensive normalization as fetched web pages.**
  - Invisible characters — zero-width spaces, the invisible "tag" block used to [smuggle text](https://embracethered.com/blog/ascii-smuggler.html) past a human reader — are removed from BibTeX fields on import, and from every document the RAG indexer and chat attachments extract.
  - Both kinds of text end up embedded, keyworded and, depending on your configuration, in a prompt, and neither was being cleaned; a page fetched from the web always was.
  - Bidi marks are deliberately left alone, since right-to-left scripts use them legitimately.

- **The file browser now says when it cannot open a folder.**
  - Clicking a system directory, or one the OS will not let you read, did nothing whatsoever: the explanation was routed to a message box, and DPG will not draw one over a modal window — which every file browser in Raven is. So the dialog simply sat there, and the only account of what had happened went to a log nobody was reading.
  - The reason now appears in red on the line above the buttons, and fades after a few seconds.
  - The dialog's other two error reports — picking a file where a folder was expected, and a folder that cannot be listed at all — were lost the same way, and arrive the same way now.

- **Clicking the file browser's type filter no longer costs you the keyboard.**
  - Once you had clicked it — to read what the options were, say — the shortcuts that put the caret back in the name field (`Ctrl+F`, `Tab`, `Esc`) stopped doing anything, silently, for as long as that dialog stayed open.
  - The same was true of OK and Cancel, which normally close the dialog and so never showed it, except when confirming an overwrite.

- **The file browser's shortcuts work on a desktop that is not in English.**
  - Linux renames these directories on disk — a Finnish desktop has `~/Kuvat`, not `~/Pictures` — and the browser looked for the English names only, so on such a system every shortcut but *Home* failed to find its directory and reported an error as the dialog opened.
  - It now reads the directories the desktop actually defines. A place you genuinely do not have is left out of the panel rather than offered and broken.
  - Windows and macOS were never affected: they translate the name their file manager *shows* and keep the directory itself in English.

- **The file browser's second-click confirmation wording no longer suggests it would "overwrite" a folder.**
  - Where an app asks for a directory to write into and you name one that already exists, it still asks for the second click, but now says only that the folder exists — what becomes of what is already in it is the app's business, not the dialog's to promise.

- **The file browser's shortcut to your pictures is now labelled *Pictures***, after the folder it opens.
  It said "Images" while going to `~/Pictures` — which is what Linux, macOS and Windows all call that folder.

- **The file browser closes faster, and the button that opened it no longer looks dead afterwards.**
  - Closing it rebuilt the whole file listing — twice, if you picked something — although the listing was already hidden and gets rebuilt on the next open anyway.
  - The apps run one action at a time, so whatever you clicked next had to wait for that wasted work, which is why the attach button could ignore a click, its own click animation included. On a directory of ~1600 files that was roughly half a second per close.
  - Long listings are now cheaper to display too: the browser now draws only the rows on screen, where it used to draw all of them on every frame.

---

## 0.2.8 (7 August 2026)

### Added

#### Raven-librarian

- Keyboard shortcuts no longer fire behind a modal dialog. Opening the attach-file browser, or any dialog, left the chat hotkeys live underneath it — so Enter could send a chat message while you were picking a file. (`raven-xdot-viewer` had the same gap on its error dialogs.)

- Idle CPU/GPU throttle in the render loop. When the avatar is paused (auto-off after the configured idle timeout), no LLM turn is in flight, no RAG indexing is running, and there has been no recent user input, the GUI drops to ~12 fps instead of running flat-out. Same pattern as `raven-cherrypick`, `raven-xdot-viewer`, and `raven-avatar-pose-editor`.
- New INDEXING indicator (red, pulsating) shows while the RAG document database is being updated in the background — previously silent CPU/GPU work that read as "the app is broken". Includes per-document progress (`[14 / 186] | filename | elapsed 6 seconds, ETA 01:14, total 01:20`) and `Saving…` during the rebuild + datastore save tail. Mnemonic borrowed from audio/video apps: red = recording.
- The DOCS indicator (during RAG search) now reports per-phase progress — `Tokenizing query…`, `Embedding query…`, `Keyword search…`, `Semantic search…`, `Merging results…`.
- RAG: a search now interleaves cleanly with an in-flight indexing commit instead of blocking until the commit finishes. The slow per-document work (chunkify + tokenize + embed) runs outside the lock, so a query waits at most one document's worth of mutation time to start.
- RAG: closing the app while indexing is in progress no longer blocks until the full backlog is processed. The commit loop exits cleanly after the current document on cancellation, persists whatever was applied, and requeues the unprocessed remainder; on the next app start, `bootup`'s rescan re-detects the corresponding file changes via mtime.
- The indicators are now stacked vertically — INDEXING (red, RAG database update), DOCS (white, RAG search), SYSTEM (LLM prompt processing), WEB (websearch tool) — instead of overlapping at the same screen position. INDEXING and DOCS are independent and show simultaneously when an LLM query lands during a background reindex, each with its own progress label.

- **`raven-arxiv2bib`, a new command-line tool that fetches arXiv metadata for a list of identifiers and writes BibTeX.** This completes the path `raven-arxiv2id` starts, so a folder of downloaded papers becomes a searchable document database without leaving the constellation: `raven-arxiv2id -i ~/papers | raven-arxiv2bib -o papers.bib`, then `raven-burstbib`, then `raven-indexer`. Identifiers can also be given as arguments or in a file.
  - It waits arXiv's requested three seconds between requests, like Raven's other arXiv tools — a personal paper collection runs to hundreds or thousands of identifiers, which is exactly the scale at which politeness matters.
  - The version arXiv answered with is recorded, however the identifier was spelled — ask for `2410.07866v5` and the entry says v5; ask for the bare `2410.07866`, meaning "whatever is current", and the entry still says v5. So a bibliography records which revision it actually describes, and a set refreshed six months later differs visibly rather than silently. `--strip-versions` drops the suffix, for a bibliography meant for citing papers rather than tracking a collection.
  - Identifiers arXiv returns nothing for are reported at the end rather than aborting the run, so one withdrawn or mistyped entry cannot cost the several hundred that worked.

- **`raven-indexer`, a new command-line tool that builds or refreshes the document database without starting the GUI.** Indexing a corpus previously meant launching `raven-librarian` and waiting, which tied a batch job to a desktop session — and to the GUI being in a runnable state, so an unrelated frontend problem could block an indexing run that had nothing to do with it. Run with no arguments it indexes your configured documents directory; give it a directory to index that one instead, `-d` to write the index elsewhere, `-r` to descend into subdirectories, and `-q` for just the summary.
  - It reconciles rather than rebuilds: new files are added, changed files re-read, deleted files dropped, and files already indexed are left alone. Re-running it on an unchanged corpus takes a few seconds.
  - Interrupting it with Ctrl+C leaves a valid partial index rather than a corrupt one, and re-running resumes from there.
  - It ingests exactly what Librarian ingests, so the index it builds is the one the chat clients expect.

- The chat input is now **multiline**, for composing multi-paragraph messages. The send / microphone controls move below the text field.
  - **Ctrl+Enter sends, Enter inserts a newline.** Set `config.send_message_key = "enter"` to swap them. Ctrl+Enter is the default because a mis-aimed Enter costs much more than a mis-aimed Ctrl+Enter: sending half a message cannot be undone (there is no message editing yet — you would copy the sent text back out, paste, delete, resume), while an unwanted newline is one backspace.

- **Keyboard scrolling for the chat log, and a view that stops fighting you while the AI writes.** Previously the mouse wheel was the only way through a long conversation, and the view scrolled itself to the end on every arriving chunk. Page Up / Page Down now page the log — from inside the message field too, since reaching for them while typing is how you look back at what you are replying to — Up / Down nudge it a few lines, and Home / End jump to the start and to the latest message. Scrolling is animated rather than instant, matching `raven-visualizer`.
  - **The view follows a reply only while you are already at the end of it.** Scroll up to re-read something and you stay where you put yourself, instead of being hauled back down by every chunk — which on a thinking model meant waiting out the whole turn. Scrolling back to the bottom resumes following, as does pressing End.
  - **A "jump to latest" pill** appears in the bottom-right corner when a reply arrives while you are reading further up. It says whether the AI is still writing or has finished — pulsating while it writes — and clicking it takes you to the end. It clears itself when you get there, so there is nothing to dismiss. It stays away entirely when you are simply paging back through an old conversation, since nothing has arrived.
  - **Running into either end of the log flashes an arrow band**, the same end-of-scroll feedback `raven-visualizer`'s info panel gives. Only for scrolling you asked for, so a reply arriving at the end never flashes.

- **Attach images to your messages** when a vision-capable model (VLM) is loaded. A new paperclip button in the composer opens an image picker; picked images stack in a strip above the text field (each with its own remove button) and are sent with your next message — you can send an image with no text at all. Attached images render inline in the chat log, and the context-fill indicator now accounts for their token cost.
  - Attached images are stored locally beside the chat datastore (as sidecar files) and referenced internally, so a saved chat reloads offline and never phones home to fetch them — even if an image originally came from the web. Images larger than the configured cap (~1 MP by default) are downsampled before storage, keeping the full-resolution original as a second copy by default (`config.image_store_max_megapixels`, `store_original_image`).
  - The paperclip is disabled, with an explanatory tooltip, when the loaded model is known to be text-only. When the backend doesn't report vision capability (e.g. oobabooga), attachment is allowed and the backend decides whether it can use the image.
  - Each inline image carries its original filename as a tooltip and a small row of per-image actions: show the full-size saved copy, open the original source it came from (when a source location was recorded — disabled otherwise), and open the folder where images are stored. Failures (a moved or deleted file) flash a brief message on the button rather than interrupting with a dialog.

- **Attach documents (plain text, PDF, office formats, or saved web pages) to your messages** — the composer's attach button takes documents on *any* model (a document is fed to the model as text, so no vision model is required, unlike an attached image). Picked documents show as chips in the strip above the text field; on send, each document's text is folded into your message, and the context-fill indicator counts it.
  - Documents are stored locally beside the chat datastore (as sidecar files) and referenced internally, exactly like attached images — a saved chat reloads offline, and the chat JSON stays small even for a large PDF. Born-digital PDFs have their text layer extracted; a scanned/image-only PDF (no text layer) is rejected at attach time with a note to OCR it first.
  - Each attached document renders inline in the chat log as a chip (document icon + filename) with the same per-item actions as images: show the saved copy (opens it in your default app), open the original source (when recorded), and open the folder where attachments are stored.

- **A web page the AI fetches now becomes an attachment too, instead of being pasted into the chat log whole.** Asking it to read a paper used to drop the entire article into the conversation — dozens of screens to scroll past on the way to the answer. A long fetch now shows its opening paragraphs and a chip, with the same actions as a document you attached yourself: open the saved copy, open the page it came from, open the attachments folder. The AI still reads every word; only the log changes.
  - The fetched text is saved beside the chat under a content hash, so a page that later goes away is still readable in the conversation that used it, and re-fetching an unchanged page costs no extra disk. It also means a huge page is now sized against the context window rather than being sent whole. A fetched page is capped at `config.docs_fetch_max_fraction_of_context` (a tenth of the window) — the same ceiling the AI's document-database reads get, because both are the AI reaching for something on a hunch, and neither should be able to crowd out the conversation it was meant to inform. A document *you* attach has no such cap: that one is an instruction to read it.
  - Short fetches stay inline, where reading them in place beats clicking a chip; the threshold is `config.tool_result_attachment_threshold` (4000 characters), and `config.tool_result_preview_characters` sets how much of the opening is shown. Web *searches* are never turned into attachments at any length — the result is a list of links, and the links are the point.

- A document the AI pulls from **your own document database** now carries the same handles as one it fetched from the web: a named chip with buttons to open the file and to reveal the documents folder. Previously a knowledge-base fetch was plain text with no way to get at the source. The document is *not* copied anywhere — it is already your file, so the buttons open the original in place.

- **Attachments now open when you click them**, not only from the button underneath. Applies to inline images, attached documents, fetched pages and knowledge-base documents alike; the action row stays, since it is what distinguishes opening the saved copy from opening the original source.

- Two folder-opening buttons under the avatar panel — **Open documents folder** (the RAG drop folder where you put files for the AI to search; created if it doesn't exist yet) and **Open chat data folder** (the chat history and attached images) — for quick access to both without digging through the config for their paths.

- New **Clean up & save** button, on a Maintenance row under the same panel. Deleting a chat branch frees its messages but leaves the images and documents that were attached to them on disk — attachments are shared between branches, so no single deletion can safely decide a file's fate. This reclaims them, and saves the chat data as it goes.
  - It shows what it would delete *before* deleting anything: a count of unreachable messages, and the orphaned attachments — images as a grid of thumbnails, documents as a named list with sizes. Both sections start collapsed, so a large cleanup still opens as a one-line summary.
  - Because attachments are stored under a content hash, a stray file has no readable name of its own. Each one now carries a small description written beside it when it was stored — original filename, source, timestamp — so the preview can name it, sort it, and show where it came from, long after the message that referenced it is gone. Attachments stored before this release have no description and appear under their hash.
  - Every listed item can be opened in your default application before you decide — a thumbnail is enough to remember an image by, not always enough to judge it, and a document has no thumbnail at all. A downsampled image and the full-resolution original kept beside it count as one attachment, as they do in the chat log: one entry, showing the disk both occupy, and it is the original that opens.
  - Anything you want to keep can be copied out first, per item or all at once, to a staging folder (`config.attachment_staging_dir`), under its real filename rather than its hash. One file comes out per attachment — the full-resolution original where one was kept, otherwise the stored copy; the downsample is not worth keeping when the original is right there. Copies, so cancelling the cleanup afterwards costs nothing.

- **Navigation links between a tool call and its result.** When the AI uses a tool, the call appears in its message as a gear row; each now carries a down-arrow that jumps to that call's result, and each result carries an up-arrow back to the call it answers. The view scrolls there and briefly flashes the destination, so you can see where you landed. This matters most when one turn makes several calls — each arrow goes to *its own* result, and each return flashes *its own* gear, instead of leaving you to match them up by reading.
  - If a call has no recorded result — still running, interrupted, or answered on a different branch of the chat — the button says so instead of jumping.

- RAG: the **document database now ingests PDFs, office documents and saved web pages** alongside the plain-text formats — drop the file into the documents folder and its text is extracted and indexed like any other document. The ingested file types are configurable via the new `config.llm_docs_exts`.
  - Born-digital PDFs (`.pdf`), Word (`.docx`), PowerPoint (`.pptx`), the OpenDocument counterparts (`.odt`, `.odp`), and HTML (`.html`, `.htm`). The same set applies to documents attached to a chat message — one extractor serves both, so the two never accept different things. The legacy binary office formats (`.doc`, `.ppt`) are not supported, as reading them would mean calling out to a separate converter program.
  - Tables are read in place rather than appended at the end, so a value stays next to its label. On slides, text inside grouped shapes is read too, and so are presenter notes — on a lecture deck the notes are frequently where the argument lives, while the slide only states the claim.
  - A saved web page is stripped of navigation, sidebars and footers, leaving the article — the same readability extraction the `webfetch` tool applies to live pages, so a page read from disk comes out like the same page fetched. Its `<title>` is kept as a heading, since a filename saved off the web frequently names nothing.
  - Only the *text layer* is read, in every format. A document whose content is all pictures — a scanned PDF, a deck of diagrams — extracts as empty and is skipped. For a scanned PDF, running it through OCR first (e.g. `ocrmypdf --force-ocr in.pdf out.pdf`) gives it a text layer to index. A web page that builds its content with JavaScript likewise reads as empty: nothing here runs a page's scripts, because putting a file in the documents folder must never be enough to make it execute.

- **A ceiling on how many rounds of tool calls one reply may take** (`config.max_tool_call_rounds`, 20), so that a model rephrasing a search that keeps finding nothing cannot go around forever. It is a backstop rather than a working limit — a reply that finds what it needs stops well below it, and the number is set from where models actually stop: asked about something its document database had nothing on, Qwen3.6-35B-A3B rephrased the search nine or ten times before giving up and reporting the absence. A reply that does run long can be ended with Ctrl+G.
  - At the ceiling the AI is told its budget is spent, and any further call is answered with an error saying so rather than the tool being taken away. Withdrawing a tool mid-reply invalidates the language-model backend's cache of the conversation so far, and the rest of it then has to be reprocessed before the reply can continue. If the AI asks anyway, the tools *are* withdrawn, since nothing else can guarantee the reply ends; `config.max_tool_call_refusal_rounds` is how many times to try the gentler route first.

- New `webfetch` tool — the AI can retrieve a web page's main content as clean text/markdown, the natural companion to `websearch` (search → pick a link → fetch it). Static extraction with a headless-browser fallback for JS-rendered pages, and cleaner-source routing for arXiv, Reddit, and YouTube (transcript). An optional domain allowlist (off by default) constrains which sites the AI may visit on its own initiative, while URLs the user types into the chat are always honored for that turn; requests to private-network addresses and non-HTTP(S) schemes are refused server-side, and fetched text is stripped of invisible prompt-injection characters before the model sees it.
  - Every URL in the chat history now has a small inline "send to chat input" icon; clicking it drops the URL into your message draft (so you can add context and send) — the one-click way to hand a search result back to the AI as a user-typed, auto-allowed URL.
  - When the allowlist refuses a fetch, the denied result carries an "approve this host & retry" button: it allows the host for the rest of the session and re-runs that one fetch on a new conversation branch, so you don't have to edit the config and restart. Only the denied fetch re-runs — any companion `websearch` from the same step is preserved exactly, not re-queried.

- Now works with **LM Studio** and other OpenAI-compatible LLM backends, not just oobabooga. The backend is autodetected at connection time (override with the new `llm_backend_flavor` setting), and the wire-format differences are handled transparently: incremental tool-call streaming (LM Studio streams a tool call in fragments where ooba sends it whole), the `[DONE]` end-of-stream sentinel, and errors delivered as an HTTP-200 SSE event. New settings in `raven.librarian.config` (all autodetect by default): `llm_backend_flavor`, `llm_model` (names the model to send per request — e.g. drives LM Studio's just-in-time loading), and `llm_tokenizer_path` (an optional local tokenizer for exact token counts on backends without a count endpoint).
  - The character card now tells the model its **actual** loaded model identity and context-window size (read from the backend), instead of fixed values.
  - New **context-fill indicator** in the bottom toolbar — current conversation size vs the loaded context window, as a percentage. It starts from a fast estimate and, after a few seconds of inactivity, an idle background "prefill" reads back the backend's exact prompt-token count *and* warms the backend's KV cache, so your next turn starts generating sooner. Tunable via `config.context_prefill_idle_delay` (`None` disables it).
  - LLM output is **no longer capped at a fixed token count by default** — generation runs until the model stops on its own, or the context window fills. Modern models reliably signal completion, and the Stop button is there for interactive use. Set `llm_sampler_config["max_tokens"]` in `raven.librarian.config` to an integer to re-impose a cap.
  - The model's **thinking trace now always shows** as a collapsible thought bubble, regardless of how the backend delivers it. Previously, only models that emit `<think>` tags inline (e.g. via oobabooga) had their reasoning displayed; backends that stream reasoning on a separate channel (LM Studio, llama.cpp) left the thinking invisible — the chat looked frozen during the whole thinking phase. Reasoning is now stored separately from the answer text.
  - **Tool-call invocations are now visible in the chat history** — the function name and arguments the AI called (e.g. `websearch(query='...')`), shown with a cogs icon between the AI's message and the tool result, instead of silently vanishing. Works whether the call arrived as a structured field or inline tags.
  - Existing chats load seamlessly under the new format: thinking traces and tool-call invocations stored inline in older chats are migrated automatically on first load (and the migration is safe to re-run).

- **AI content is now disclosed as such**, on screen and in anything you copy out (EU AI Act Article 50).
  - The notice below the chat states outright that you are interacting with an AI system, ahead of the existing note that its answers need checking. The old wording only implied it. Always visible and not dismissable.
  - Exported chat text carries **origin metadata**, as a YAML front-matter block that names the generator, the export time, which messages came from a human, which from the AI, and which model produced each AI message. Both export routes emit it: the whole-chatlog copy (F8) gets one manifest for the document, and a single copied AI or tool message gets a one-message manifest of its own, since a lifted fragment travels without the document's. Copying one of your *own* messages is unchanged — there is no AI generation to disclose, and it keeps the copy clean for editing and resending.
  - This is what a system on this side of the model boundary can honestly attest to. The robust mark for AI-generated text is a watermark applied while the model samples; *Raven-librarian* runs third-party models through an OpenAI-compatible backend and never sees the sampler, so it records the origin metadata it does know rather than claiming a mark it cannot make.

#### Raven-visualizer

- Logs whether *Raven-server* is reachable once at startup, so its presence or absence is explicit from the first line of output rather than only surfacing when the importer first reaches for it. The server is optional for the Visualizer, so both outcomes log at info level.

#### Raven-server

- HTTP API: new `/api/embeddings/info` endpoint returns the loaded embedding models keyed by role (HF repo name and output vector dimension). Parallel to the existing `/api/stt/info` and `/api/tts/info`; lets clients size storage and avoid hardcoding values that drift when the server config changes.

- NVRTC sanity check at startup. Compiles a trivial element-wise kernel via the jiterator path right after device validation, so a broken NVRTC runtime (missing `libnvrtc-builtins.so`, version skew between bundled and host CUDA) surfaces as a clear startup warning instead of an opaque crash the first time a JIT-compiled path runs. Adds ~300 ms to startup on healthy CUDA setups, nothing on CPU-only ones.

#### Raven-avatar

- Settings editor: `Clear` and `Default` buttons on the postprocessor section header. `Clear` disables every filter for a blank-slate starting point; `Default` reloads the postprocessor chain from `animator.json`. Per-filter `Reset` buttons now have tooltips.
- Settings editor: idle CPU/GPU throttle in the render loop. When the avatar is paused (Ctrl+P) and there has been no recent user input, the GUI drops to ~12 fps; live playback runs at full fps as before. Brings the settings editor in line with the rest of the constellation.

#### Raven-cherrypick

- The window title bar now shows the current image's filename alongside the folder (`… — folder — filename`), so the open image is identifiable from the taskbar / window switcher. In fullscreen, where the window manager hides the title bar, the filename moves into the status bar instead — so long autonamed filenames don't crowd the rest of the status bar during normal windowed use.
- The cherry / lemon triage marker now sits just outside the top-right corner of the *image* rather than the corner of the viewer pane, so it stays beside the image when the image is small in a large window. It clamps back to the pane corner when the image fills the view.
- The current image's position number now shows at the lower-left of the main view (e.g. `13`), mirroring the thumbnail grid's tile numbers and the `[13 / 133]` status readout. Anchored to the image like the triage marker, so it stays put as you browse same-size images.
- **Undo / redo for triage moves** — `Ctrl+Z` / `Ctrl+Shift+Z` (also `Ctrl+Y`), plus toolbar buttons. Reverts the last cherry / lemon / clear / winner action, including a multi-select batch as one step, and keeps the view on the changed image so you see what changed — staying put when you're already on it (e.g. reverting a winner+losers set leaves the winner current), only moving when needed. Works from a filtered view too. Session-only: opening a folder rescans from disk, which is the source of truth.
- **WASD navigation** as an alias for the arrow keys, plus `Q` / `E` for page up / down — so triage can be done one-handed (left hand on WASD, with the `X` / `C` / `V` triage cluster right below it) on a coffee break. Mirrors the arrows everywhere they work, including panning the focused image pane. The arrow keys keep working unchanged.

#### Raven-arxiv-download

- Prints the paper's citation (`Authors (Year) - Title`) just before downloading its PDF, so it stays on screen during the rate-limit wait — a mistyped ID that resolved to the wrong paper is caught before the download completes. Only shown when a paper is actually being fetched; already-present papers are reported by their existing one-line status.
- Ends with a summary counted **by outcome** — downloaded, already present, duplicate identifier, no PDF available, failed. A rerun over the same list does almost nothing, that being the point of skipping papers already present, so a bare total answers nothing; and only the outcomes that occurred are named, so a clean run does not print `0 failed` for you to read past.
- Fetches metadata for up to 100 papers per request instead of one, roughly halving the wall time of a large download. arXiv's three-second politeness delay is charged per *request*, and each paper needs two of them — one for metadata, one for the PDF — so the metadata half of that cost now amortizes away: 170 papers went from 340 waits to 172. The PDF fetches are unchanged, one per paper, which is the floor.
  - A request that fails now costs its batch rather than the run, and transport failures (dropped connections, read timeouts) are retried with backoff before it comes to that. Batching makes this matter: one blip used to lose a single paper, and would otherwise now lose a hundred.
  - Papers are matched to the metadata that comes back by identifier, and a request naming a version is matched on *that* version. Asking for two versions of one paper in a single run therefore gets each its own metadata, rather than both silently receiving whichever arXiv answered with first.
- New `-s` / `--save-bib file.bib` option writes the papers' metadata as BibTeX alongside the PDFs, so downloading a set of papers and building its bibliography is now one command instead of two. This is free — naming the PDFs already requires the metadata, so nothing extra is fetched and no extra rate-limit waiting is incurred, unlike running `raven-arxiv2bib` over the same identifiers afterwards. Version suffixes are kept, since a download names a specific version and the bibliography should record which one it describes; papers already present in the output directory are included too, the bibliography being a description of the set you asked for.

#### Raven-arxiv2id

- New `-s` / `--strip-versions` option prints each identifier without its version suffix. This is what refreshes a collection of preprints: an arXiv identifier carrying a version means *that* version, and one without means whatever is current, so dropping the suffix turns the tool's output into a request for the latest of everything — `raven-arxiv2id -i ~/papers --strip-versions` piped to `raven-arxiv-download` fetches the papers that have been revised since you saved them, and to `raven-arxiv2bib` brings the bibliography along. Previously this needed hand-editing the identifier list, and there was no way to notice which papers had moved on.

#### Raven-fixbib

- **New tool**: repairs BibTeX records whose braces a parser refuses, which is how mathematics arrives when a `.bib` was built from PDFs — set-builder notation like `{0 <= rho <= 1` with its closing brace lost somewhere in the extraction. One such brace ends a field value early or leaves it unterminated, and the whole record goes missing from anything that reads the file: title, authors and all. `raven-fixbib myrefs.bib` escapes the stray braces and writes `myrefs_fixed.bib`; `--in-place` edits the original, and `--dry-run` only reports. Your bibliography is yours, so nothing is written back unless you ask.
  - Only the offending braces are escaped — the text is otherwise identical, character for character. What cannot be repaired is reported with its line number and the fields that look responsible, rather than guessed at: where a record lost a value's *terminator* rather than gaining a stray brace, nothing can know where the missing one belonged.
  - This is the other half of a fix that landed earlier for `raven-wos2bib`, which stopped *generating* unbalanced braces. This one repairs the files you already have.

#### Constellation-wide

- New `"gpu"` device string in config files: an explicit autodetect token that picks whichever GPU backend (CUDA / MPS / XPU / Vulkan) is available, falling back to CPU if none. Replaces the implicit autodetect that was meant to live inside the `"cuda"` string with a clearly-named alias — `"cuda"` now means exactly CUDA. The defaults in the server (`raven/server/config.py`, `config_avatar_only.py`, `config_lowvram.py`) and the Visualizer / Librarian client configs now use `"gpu"`. Explicit names like `"cuda:0"` or `"mps"` are still honored as deliberate choices — no cross-backend fallback. On a machine with multiple distinct GPU backends active simultaneously (rare — e.g. NVIDIA + Intel Arc), startup raises `RuntimeError` and asks for an explicit pick.

- New `--log <path>` and `--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}` CLI options on all major apps (`raven-visualizer`, `raven-importer`, `raven-librarian`, `raven-server`, `raven-minichat`, `raven-xdot-viewer`, `raven-cherrypick`, `raven-conference-timer`, `raven-avatar-pose-editor`, `raven-avatar-settings-editor`) plus the bibliography tools that emit log records (`raven-pdf2bib`, `raven-wos2bib`, `raven-csv2bib`). `--log` mirrors stderr to a file (overwritten each run) so users can capture session logs for bug reports without redirecting their terminal — especially useful for the GUI apps where the launching terminal is often a side window. The logfile path accepts `~` and is resolved to an absolute path. The mirroring survives third-party libraries (notably `flair`) that call `logging.shutdown()` on import.

### Changed

#### Raven-librarian

- **The attach dialog stops offering image formats when the loaded model cannot read them.** On a model the backend confirms is text-only, the picker offers *Documents* and *All files* — where before it offered images too and then refused them after you had picked one. A model whose capability the backend does not report is still offered everything, as it was: unknown is not the same as no.
  - What is offered is decided when the dialog opens, so loading a vision model mid-session makes images pickable without a restart.
  - Picking an image through *All files*, or dragging one in, is still refused with the same message — the picker steers, it does not enforce, and a drop never went through the picker at all.

- The F1 help card now describes the app as it is. It named `websearch` as though it were the only tool (there are five), said the document database takes `.txt` files (it takes PDF, Word, PowerPoint, OpenDocument, HTML and the plain-text formats), and twice called Raven-librarian a tech demo. Attachments still are not covered — the card is a single fixed-size screen, and there is no room left until that changes.
- Search results now have a **maximum length** (`docs_max_result_length`, default 2000 characters). A result is stitched together from however many neighbouring pieces of a document the search happened to find, and that had no upper bound — so the time the language model spent reading before it started replying varied by an order of magnitude between turns, with nothing to cap it. Long results are now returned as several results covering the same text, which bounds the wait at roughly five seconds without dropping anything. Set it to `None` for the old behavior.
- The document database now returns **50** matches per search instead of 20, which finds the right document markedly more often. Measured on a 12000-abstract corpus, the answer is present among the results 84.8% of the time at 50 against 74.7% at 20. The cost is the language model reading more text before it starts replying — about 1.7 seconds more per turn on a 30B model — and 50 is where that trade stops being worth it: going on to 100 buys half as much recall for four times the extra wait. Configurable as `docs_num_results` in `raven/librarian/config.py`; lower it if your backend is slow at reading prompts.
- **The Speculation toggle is gone, and Documents now governs everything to do with your document database** — the automatic search, the AI's own document tools, the reminder to stick to what was retrieved, and the marker below a reply. One switch, and the tools are not offered at all when it is off, so the AI cannot reach around it.
  - Speculation existed to gate a behavior that is itself gone. With it off, a question your document database had nothing on was answered by *"No matches in document database. Please try another query."* — the language model was bypassed entirely. That could not tell a question *about your documents* from a passing general question, so it refused both, and the toggle had to be flipped every time the discussion wandered.
  - **A question your documents have nothing on is now answered anyway**, with a `[no sources retrieved]` marker below the reply. The marker reports what was *retrieved*, not whether the answer used it.
  - With **Documents off** the marker does not appear, since it would only report the switch you just set. An **attachment still counts as grounding** either way — attach a PDF with the database off and the reply is treated as grounded in it.
  - Nothing to do either way. If you left Speculation at its default (off), that behavior is now simply what Documents-on does, and nothing changes. If you used to switch it on, replies are unchanged but you will now see the marker where you previously saw nothing, and the AI is reminded to stick to what was retrieved. `raven-minichat`'s `!speculate` command is gone with it.

#### Raven-server

- The server log now records **every** request, at `--log-level DEBUG`, and records the *shape* of one rather than its content: counts, lengths, formats, durations, and the names of models, voices and filters. Running under `waitress`, a request that arrived and succeeded previously left no trace anywhere, so there was nothing to look at when a client seemed to be talking to nothing.
  - Your text, audio and images are not logged, at any log level. Two deliberate exceptions: `webfetch` records the URL it was asked to fetch, that being the request's identity and undiagnosable without it, and an error names the offending byte offset and codepoint rather than quoting the text around it. A `websearch` query is your question in your own words, so it is counted and not quoted.
  - The embeddings endpoint used to be the only one that said anything, printing a line and drawing a progress bar per request; speech-to-text drew one too. Both are gone — a progress bar is a display for one foreground job, and a server handling several callers at once has no foreground to draw in. Transcription instead logs how much audio it was given and how long it took.

#### Raven-arxiv-download

- A repeated identifier is dropped before any metadata is fetched, rather than being carried to the download step and skipped there. **The two arXiv tools now treat duplicates alike**: `raven-arxiv2bib` already discarded exact repeats as it collected its input, and `raven-arxiv-download` paid for one all the way to the download step. Two *versions* of one paper are not repeats in either tool, and still fetch as two — asking for v3 and v5 is asking for both.

#### Raven-pdf2bib

- Extracts PDF text with the bundled `pypdf` instead of the external `pdftotext` (poppler-utils) binary — one fewer system dependency to install.

#### Constellation-wide

- Install (GPU): `torch` / `torchvision` / `torchaudio` are pinned as a matched set and installed as CUDA 12.8 (`+cu128`) wheels from a dedicated PyTorch index (`pytorch-cu128` in `pyproject.toml`), so a dependency re-lock can't silently swap in a mismatched-CUDA wheel that fails to load at import. These wheels run on both CUDA 12 and CUDA 13 driver stacks; macOS installs must remove that source first (see the README's CUDA section).

- **The file browser's Find field now searches the way the rest of Raven does.** Typing lowercase matches regardless of case, and typing any capital asks for an exact match — so `readme` finds `README.txt` while `README` finds only the shouted one. Several words are matched independently and in any order, anywhere in the name: `2026 report` finds `annual_report_2026.pdf`. This is the same search Raven-visualizer's search field and the graph viewer have always used.

- **The file browser's type filter can offer a named group of formats** instead of one entry per extension. Raven-librarian's attach dialog opens on *Documents and images*, which is every format it can actually take — 21 extensions, previously reachable only as *All files* with everything else mixed in — and offers *Documents* and *Images* for when you know which you want. Hovering the filter lists the extensions it covers.
  - The offered sets are asked for at startup rather than written down, so the picker cannot come to disagree with what Raven will accept.

### Fixed

#### Raven-librarian

- Moving or renaming your documents folder no longer breaks the index. On the next startup scan, Raven compared each document against the *full path* it was indexed under, so a folder reached by a different route — renamed, moved, or through a symlink — looked like an entirely new collection: every file to be re-read, every indexed document to be dropped. It did not get that far either, aborting the scan with `'<file>' is not in the subpath of '<documents dir>'`. Documents are now matched by their path *relative* to the documents folder, which is what identifies them. Existing indexes are unaffected and need no rebuild.
- A document that is a symlink is now indexed instead of aborting the run. Opening a document store containing one failed outright with `'<target>' is not in the subpath of '<documents dir>'`, because each document's path was resolved through the link before being turned into an id relative to the documents directory — so a link pointing anywhere outside that directory took the whole store down with it, no document indexed. Symlinks now keep the path they were reached by, which is also the one the id is built from. This makes a document collection assemblable as a *view* over files that live elsewhere, without copying them.
- A malformed tool-call request from the language model no longer kills the whole reply with a `TypeError`. Raven builds a report for the AI in each of these cases — a request missing its type, naming no tool, or carrying unparseable arguments — and then crashed on the way to delivering it, so none of them ever reached the AI. The report now arrives as an errored tool result, which the AI can read and act on.
- The F8 hotkey (copy the chatlog to the clipboard) now works. It raised a `TypeError` and copied nothing; only the equivalent toolbar button worked, which is why the failure went unnoticed.
- A language-model backend error mid-reply (e.g. a broken model prompt template) no longer fails silently — the AI turn used to vanish with no reply and no on-screen indication. The failure now appears as an assistant message naming the backend error and its reason; reroll it to retry.
- A chat round whose AI turn finishes *instantly* — a backend error, most often — no longer renders the AI's message above your own message. The user turn and the AI turn ran as separate concurrent background tasks with no ordering guarantee between them; harmless while the AI took a second or more to produce its first output, but visibly out of order when it returned at once. The user turn now completes before the AI turn starts.
- Models whose chat template requires all system messages to precede the first user turn (e.g. Qwen3.5) no longer fail every AI turn with a backend template error. The temporary context injects — current date and time, the focus-on-latest-input reminder, the answer-from-context-only reminder — sit after your latest message by design, so they now go out in the user role instead of as system messages.
- Pressing Enter on an empty input in a chat you haven't written in yet no longer produces a reply in which the AI discusses its own instructions. Sending an empty message is still the way to let the AI take another turn — but that now requires something of yours to take it about; with nothing said yet, the only input the model had was Raven's internal per-turn notes, so it answered those.
- Closing the window during startup is much more robust. A mid-boot close previously could hang the app or crash it (segfault), as deferred startup work and background tasks (the avatar renderer, the chat-view rebuild) run on background/callback threads and raced the GUI teardown. Shutdown now runs a deterministic two-phase sequence — cancel everything, drain it, then destroy the GUI context — and the racing operations bail once teardown has begun. (One rare crash path remains: a URL-heavy message still rendering in the vendored Markdown worker at the moment of close; tracked for a follow-up.)
- RAG: adding a new document to the database no longer logs a spurious `KeyError` traceback, and the indexing progress no longer counts a single new file as two changes. A new file's filesystem create+modify events could queue a *delete* for a document that was never indexed (more likely with larger files such as PDFs, which emit several write events while being copied in); the delete half of an update is now emitted only when the document actually exists.
- RAG: the documents directory is now auto-created at startup if missing. Previously, a fresh install or moved-aside docs dir crashed the app with `FileNotFoundError` from `inotify_add_watch` before the GUI came up.
- RAG: rapid sequences of file adds and updates no longer crash the indexing pipeline with `TypeError: string indices must be integers`. The pending-edits queue now stores delete entries in the same shape as add/update entries, so the dedup pass can run uniformly.
- The chat view no longer drags you back to the bottom while the AI is writing. Scrolling up to re-read something during generation now stays where you put it, across tool calls too — which on a thinking model is the difference between waiting and reading. The view follows new content only when you were already at the end when it arrived, and a reply finalizing or a tool result landing is treated the same way.
- The chat view now actually reaches the message you just sent. "Scroll to the end" read the panel's scroll maximum before the new message had been laid out, so it stopped where the *previous* message ended — on Send, the view typically stayed on the greeting.

#### Raven-visualizer

- With `raven-wos2bib`: BibTeX records with a brace in an unexpected field are no longer lost. The converter escaped some field values but not others, so a single `{` in, say, a DOI ended the field early and made the whole record unparseable — 8 records in 96296 on the Web of Science hydrogen corpus. Every field is now escaped. Existing `.bib` files converted with an earlier version keep the defect; reconvert them from the Web of Science source to recover the lost records.
- Importer: a BibTeX record that fails to parse is now reported instead of silently missing from the dataset. The warning names the file, the record key, the line, and which field's braces look unbalanced, so the offending data can be found and fixed. Previously a record that lacked a title was reported but one that could not be parsed at all was not — the wrong way round, since the second is the case that leaves no other trace.
- Importer: and where the culprit is a stray brace in the text — mathematics that reached the `.bib` through a PDF extractor, most often — the record is now **recovered** rather than only reported, and joins the dataset as though it had parsed. Only records that already failed are touched, so nothing that reads correctly today can be affected. Your `.bib` file is not modified: this repairs Raven's reading of it, and `raven-fixbib` is the tool that writes a repair back.
- Importer: BibTeX case-preservation grouping braces (`{Word}`, `{ACRONYM}`, `{{nested}}`) are now stripped from titles and abstracts, and common LaTeX diacritics (`\"o` → ö, `\'e` → é, `\c{c}` → ç, `\ae`, `\o`, …) are rendered as Unicode. Escaped literal braces (`\{`, `\}`) are preserved.
- Importer: **author names** now get that same treatment, which they were missing — a citation that read `H{"a}m{"a}l{"a}inen and Erkkil{"a}` now reads `Hämäläinen and Erkkilä`. It affected only names carrying diacritics, so it hit Nordic, German, Polish and Central European authors and left English ones alone (4% of names in a mixed-language mechanics bibliography). The raw BibTeX field is stored alongside, so export is unchanged. With *Raven-librarian*, whose attribution line for pasted BibTeX uses the same formatter.
  - Fixed in the same pass: the space-separated spelling of the letter-named accents (`{\c e}`, `{\k a}`, `{\v s}`) was left as literal text. Only the braced form (`\c{e}`) was recognized, though a LaTeX control word ends at the first non-letter and both are equally valid — and `.bib` files favour the space form, since the idiom wraps the whole accent in a case-protecting group.
- Opening a dataset while the mouse is over the semantic map no longer crashes the tooltip background task with `AttributeError: name 'kdtree' is not defined`. The new dataset was published to the app one field at a time, so a concurrent tooltip render could read it half-built; it is now assembled fully before becoming visible.
- Opening a dataset while the tooltip, info panel, or word cloud is rebuilding can no longer raise an `IndexError` from indices computed against the old dataset landing on the new one. Each background render now pins one dataset snapshot for the whole build instead of re-reading the shared reference as it can change mid-build.
- Running without *Raven-server* (which the Visualizer treats as optional, loading models locally) no longer dumps a multi-frame connection-refused stack trace to the log for every model load. The low-level reachability probe now logs a single concise line at debug level; callers that require the server still report a clear error.

#### Raven-server

- The console no longer prints the text sent for sentiment classification, nor the classification of it. That endpoint is fed whatever is being said in the chat — so on a session with the AI avatar running, the conversation was being written to the server's console and to any log capturing it, at every log level and with nothing to switch it off. Only the length is recorded now, at debug level.

#### Raven-avatar

- An AI reply ending on a stray Markdown bullet (`...to the naked eye:` followed by a lone `*`) no longer aborts the whole spoken utterance. Such a fragment reached the speech synthesizer as a sentence of its own, with nothing pronounceable in it, and the resulting zero-length audio crashed the encoder; fragments with no speakable content are now dropped before synthesis, and empty audio encodes cleanly rather than failing.
- The log no longer fills with the avatar announcing, every three seconds for as long as the session is idle, that it is returning to its neutral expression. It says so now only when it actually returns from one — so on a quiet session the line is silent, and when it appears it means something. *Raven-server*'s console had the matching half of this, dutifully reporting each of those re-assertions as it applied them; it too now speaks only on a change, and names what the emotion changed from.
- Releasing an avatar instance that the server does not have no longer fails. Leaving a client running across a *Raven-server* restart meant the client still held an instance ID from the previous server process, so closing it raised a 500 and a traceback on the server console on the way out. Unloading now succeeds whether or not the instance is there — the point of the call is that the instance is gone afterwards, and one that was never there satisfies that already.

#### Raven-cherrypick

- Triaging an image (cherry / lemon / winner) while its mips were still loading no longer leaves it stuck at a reduced resolution or failing to appear. The triage move relocates the file out from under the in-flight background decode, which then failed with `FileNotFoundError`; the load now restarts from the file's new location, whether it was filling in the full-res level of a preloaded image or doing the initial decode of a cache-miss one.
- Triaging then immediately navigating (e.g. `C` then `Right` within one ~16 ms frame) no longer tags the wrong image. DearPyGui dispatches same-frame key presses by keycode, not by press order, so navigation (lower keycode) moved the current image before the triage key read it; keyboard navigation is now deferred by one frame so a same-frame triage key acts on the intended image.
- In a filtered view (e.g. neutral-only), tagging the current image then pressing a navigation key no longer skips the image that took its place. The just-tagged image leaves the filtered set, and navigation was resolving from the nearest surviving tile and then stepping again, overshooting by one.
- Stepping off a grid row edge (`Right` from the last tile of a row, `Left` from the first) no longer reloads the next image's mips from scratch. The neighbor preload cache clipped its horizontal reach to the current row, so the row-wrap target — the actual `Left`/`Right` destination at an edge — was never prefetched; the horizontal reach now follows the linear navigation order across row boundaries.
- Navigating to a preloaded neighbor no longer flashes it at low resolution before sharpening. Speculative preloads were capped at a fixed quarter resolution, so even on a cache hit the larger mip levels were regenerated on arrival — a visible re-sharpen on every step. The cap is now adaptive to the current zoom: a neighbor is prefetched at exactly the resolution the pane shows it at, so small images at fit-zoom arrive crisp while multi-MP photos still avoid the slow full-res GPU→host readback they don't need.
- A thin colored stripe no longer appears along the image edge when zoomed in past 1:1. Under magnification the GPU's bilinear sampler read just past the texture boundary and wrapped to the opposite edge (a bright bottom row bleeding into the top, etc.); the sampled region is now inset by half a texel when magnifying. Unchanged at 1:1, which samples exactly on the texel grid.

#### Raven-arxiv-download

- Downloaded-filename titles no longer read as run-on sentences. Clause boundaries that the filename sanitizer used to drop (`:` `?` `!` `;` followed by a space) now become ` - `, em/en dashes become a plain `-` instead of collapsing to a double space, and a compound-joining `/` becomes `-` instead of mashing the two sides together (`Twitter/X` → `Twitter-X`, not `TwitterX`). Example: `…Own Exploration? Gradient-Guided…` → `…Own Exploration - Gradient-Guided…`.
- A nonexistent or malformed arXiv ID (e.g. a typoed month, `2614.19062`) now fails with a readable one-line "no arXiv entry for ID …" message — no traceback, since it's an expected user error — instead of an opaque `AttributeError`. The run continues to the remaining IDs; genuinely unexpected errors (network, parse bugs) still print a traceback for debugging.
- With *raven-arxiv-search*: HTTP 429 responses from the arXiv API no longer abort the run. Both tools now retry up to three attempts with backoff (honoring `Retry-After` when set, else exponential 3/6 s) and send an identifying `User-Agent` per arXiv's API TOU. Triggered occasionally on cache-miss bursts even when the caller is within the published 3 s rate limit; `raven-arxiv-download` also now goes straight to HTTPS instead of getting redirected from HTTP.

#### Constellation-wide

- All client HTTP calls to *Raven-server* and to the LLM backend now use connect/read timeouts, so a server or backend that becomes unreachable mid-connection fails fast instead of hanging indefinitely. Matters most when either is configured to run on another machine that is down. Timeouts are configurable in `raven.client.config` (`network_timeout`) and `raven.librarian.config` (`llm_network_timeout`); streaming endpoints bound only the connect, leaving long-lived streams unbounded.
- `dpg_markdown` bullet lists and blockquotes now render correctly inside tooltips (and any other initially-hidden container). Previously every bullet glyph in a tooltip stacked at the top-left, because DPG reports `get_item_pos() == (0, 0)` for children of a hidden container; the bullet drawlists are now deferred until their row has been laid out.
- `deviceinfo.validate`: `device_name` label now reflects the actual running backend. Previously a working MPS / XPU / Vulkan setup was logged as `'CPU'` in the startup "Compute device for ..." line because the labeling block was tied to a CUDA-prefix check it shouldn't have been. Cosmetic — the actual compute device was always correct.
- Every GUI app used to open with four `DeprecationWarning`s about `add_font_range`, a DearPyGui call that stopped doing anything in DPG 2.3, which builds font atlas character ranges by itself. Raven no longer declares ranges, and now requires `dearpygui>=2.3` (it was `>=2.0.0`) so that it doesn't have to. Text rendering is unchanged — a character that came out as a box before still does, and still means the font lacks that glyph.
- The file browser's type filter now matches extensions regardless of case, so a photo named `SCAN.JPG` appears under a `.jpg` filter instead of vanishing from it.
- On Linux and macOS, the file browser's shortcuts panel no longer lists raw block devices alongside the real mount points. It scanned `/dev` for anything named `sd…` or `nvme…` and offered each as a destination — on a plain single-disk machine, four extra entries naming the same disk in four ways, none of them a directory, so clicking one could only produce "the selected item is not a directory". Windows was never affected.

---

## 0.2.7 (22 April 2026)

### Added

- New submodule: `raven.papers` — consolidates all paper and bibliography tools.
  - New tool: `raven-arxiv-search`.
    - Usage: `raven-arxiv-search query.txt -o sometopic.bib`
    - Search arXiv with boolean expressions (AND/OR/ANDNOT, quoted phrases, parenthesized grouping), export results as BibTeX.
    - This was originally a standalone tool, [`arxiv-api-search`](https://github.com/Technologicat/arxiv-api-search).
  - New CLI option: `raven-arxiv-download --from-bib sometopic.bib -o papers/`.
    - Does as it says on the tin.
    - Takes the arXiv ID for each BibTeX entry from the `eprint` field.
      - Metadata records returned by arXiv's API (e.g. via `raven-arxiv-search`) include that field.
      - Additionally, if the `archiveprefix` field is present, it is checked that its value is `arxiv` before attempting to download the paper.
  - Internal changes:
    - Relocated from `raven.tools`: `raven-arxiv2id`, `raven-arxiv-download`, `raven-burstbib`, `raven-csv2bib`, `raven-pdf2bib`, `raven-wos2bib`. CLI command names unchanged.
    - Shared `RateLimiter` (thread-safe, tqdm progress bar) — extracted from the arXiv downloader, now also used by the search tool.
    - Shared `bibtex_escape`/`bibtex_unescape` — single source of truth, replacing duplicate definitions in `csv2bib` and `wos2bib`.
    - Consolidated arXiv ID handling: `identifiers.strip_version()` replaces three separate implementations.
    - New dependency: `feedparser>=6.0`.
- *Raven-cherrypick*: new "mark winner" action (Ctrl+Shift+C, or Ctrl+Shift+click cherry button). Marks the current image as cherry and all other selected images as lemon — one keystroke to commit a compare-mode choice.
- HTTP API: new `/api/stt/info` and `/api/tts/info` endpoints return the currently loaded model name and the model's native sample rate. Lets clients avoid hardcoding values that drift when the server config changes.
- *Raven-avatar*: client-side crop.
  - New crop panel in the settings editor — drag a rectangle on a viewport overlay, debounced push to the server, live preview. Works on the rendered avatar, independent of upscaler and postprocessor.
  - Server-side: crop now happens *before* upscale in the pipeline (previously after), so the upscaler only processes the cropped region.
  - Avatar renderer now sizes its texture reactively from decoded frame dimensions (previously fixed-size, mismatched when the server changed resolution mid-session).
  - New server-side telemetry: `X-Server-Stats` response header with per-request server time, so the client can display an end-to-end latency breakdown.
- *Raven-avatar*: avatar apps (settings editor, pose editor) now show the Raven version in the viewport title.
- *Raven-avatar*: settings editor now has per-parameter help as Markdown tooltips, sourced from each filter's docstring. An info button next to every postprocessor parameter shows that parameter's description, rendered via `dpg_markdown`. Filter-level info buttons show each filter's preamble. New helper module `raven.common.docstring_utils` parses Raven-style docstrings (`` `name`: description``) into summary + per-parameter sections.
- *Raven-avatar*: pose editor F1 help card with a prose section explaining the posing workflow. Hotkey table + two-column layout matching the settings editor / xdot viewer style.

### Changed

- *Raven-avatar* performance improvements:
  - ~4–5% faster avatar rendering via `torch.inference_mode`, cached `affine_grid` base grids in the THA3 engine, and zero-copy pose tensor expansion. Pure inference paths across the render pipeline (avatar, postprocessor, upscaler, pose editor) now use `inference_mode` instead of `no_grad`.
  - Chromatic aberration filter optimized, now 2.2× faster (batched grid_sample and GaussianBlur calls), cached grids, in-place alpha averaging.
    - Default postprocessor chain now 38–67% faster depending on resolution.
  - Auto-sized GaussianBlur kernels based on sigma (previously hardcoded at maximum). Saves blur cost at typical settings (e.g. CA at sigma=1.0: kernel 5 instead of 13).
  - Anime4K upscaler — eliminated unnecessary tensor clone, in-place output clamp.
  - New upscaler quality options: `bilinear` and `bicubic` bypass Anime4K entirely for compute-constrained GPUs.
    - This trades off image quality for ~18× faster upscaling - which may upgrade an avatar from 20 FPS to 25 FPS.
    - Quality difference is unnoticeable with the postprocessor enabled (with the default chain).
    - Main difference between Anime4K and `bicubic` is in details with thin lines, such as the rims of a character's glasses.
  - `bicubic` is now the default upscaler. The quality is good enough with the default smoke and mirrors enabled (and can now get 25 FPS at 1024x1024 on a laptop RTX 3070 Ti).

- *Video processing* (`raven.common.video`):
  - `chroma_subsample` filter to simulate a lo-fi video look.
    - Reduces chrominance (color) resolution while keeping luminance (brightness) at full resolution. Real video systems use this to improve compression, because human vision isn't as sensitive to color as it is to brightness.

- *Speech TTS wire format* default: MP3 → FLAC. FLAC is lossless, so the remote path now produces bit-identical audio to the local path; MP3's historical advantage (smaller files over the wire) doesn't matter on the trusted local network Raven targets. MP3 was originally chosen because Kokoro-FastAPI couldn't produce FLAC reliably; Raven no longer routes through Kokoro-FastAPI. The OpenAI-compatible `/v1/audio/speech` endpoint stays on MP3 (SillyTavern-facing; OpenAI spec defaults to MP3). Callers can still request any PyAV-supported format explicitly via `format=`.

- *Speech STT wire format* (client → server): MP3 → FLAC, for symmetry with the TTS direction and for the same reason — lossless on a trusted LAN beats lossy. `raven.client.api.stt_transcribe_array` now encodes the audio as FLAC before upload; the server continues to auto-detect the container format via PyAV, so no server-side change was needed.

- New module `raven.common.audio.resample` — device-agnostic sample-rate conversion (torchaudio-backed). Works on numpy arrays and torch tensors; three quality presets (`"default"`, `"kaiser_fast"`, `"kaiser_best"`) matching librosa's naming.
  - New dependency: `torchaudio>=2.4.0`.

- *TTS/STT* plumbing improvements:
  - New module `raven.common.audio.speech.stt` — Whisper wrapper callable in-process (no Flask).
    - `raven.server.modules.stt` is now a thin wrapper that decodes the audio container and forwards to the common layer.
  - New module `raven.common.audio.speech.tts` — Kokoro wrapper callable in-process (no Flask).
    - Two-layer API: `synthesize_iter` yields per-segment `TTSSegment` with already-absolute word timestamps, `synthesize` is the concatenating wrapper returning a single `TTSResult`.
    - `raven.server.modules.tts` is now a thin wrapper that casts float→s16 at the transport boundary, URL-encodes Unicode phonemes for HTTP headers, and handles Flask response construction.
  - New module `raven.common.audio.speech.lipsync` — engine-agnostic lipsync and subtitle driver.
    - Pure time-slicing for phoneme and word tracks, plus a callback-driven tick loop (`drive(on_tick, clock, tick_seconds)`).
    - Consumers compose tracks inside their own `on_tick` closure, calling `phoneme_at(stream, t)` / `word_at(timings, t)` as needed — lets the same loop drive avatar morphs, per-phoneme subtitles, word-level captions, or any combination.
    - No dependency on Kokoro or any other TTS engine.
  - New module `raven.common.audio.speech.playback` — synchronous audio playback + optional lipsync drive.
    - `play_encoded` and `play_encoded_with_lipsync` factored out of `raven.client.tts`; callers wrap in their own task manager for fire-and-forget.
    - Pure: takes the `player` as an explicit argument; the avatar-driving closure is caller-supplied.
  - `raven.client.tts` gains `play_encoded_with_avatar_lipsync` — the avatar-specific Raven wrapper that builds the mouth-morph closure and handles the server-side `avatar_modify_overrides` cleanup. Used by both `api.tts_speak_lipsynced` and `MaybeRemote.TTS.speak_lipsynced` local mode.

- `raven.client.mayberemote` new services, mirroring the existing `Dehyphenator` / `Embedder` / `NLP` pattern.
  - `TTS` and `STT`. Apps can now use speech locally when the server is down (or skip the round-trip entirely for latency), with a uniform API across modes.
    - `STT.transcribe` auto-resamples mismatched input.
    - `TTS.synthesize(format=...)` is shape-agnostic: no argument returns float32 `TTSResult` in both modes; `format="flac"`/`"mp3"`/… returns `EncodedTTSResult` ready for playback or storage.
      - Caching lives in the bottom layers (one source of truth per (location, shape)), so the mayberemote dispatcher has no cache state of its own.
    - `TTS.speak` / `TTS.speak_lipsynced`, mirroring `raven.client.api.tts_speak*`. Local-mode TTS; and local playback + remote avatar (for lipsynced).
      - `prep` accepts either `TTSResult` or `EncodedTTSResult` — encoded to FLAC internally as needed.
    - Stop / query playback via the player, not TTS: `raven.common.audio.player.instance.stop()` / `.is_playing()`. One call surface works for all three API paths (explicit-local, explicit-remote, maybe-remote), since the audio hardware is always client-local regardless of where synthesis happens.
    - `DPGAvatarController` now routes synthesis + playback through `MaybeRemote.TTS` (instead of the explicit-remote `api.tts_prepare_cached` / `api.tts_speak_lipsynced`). Stop goes through the player as above. Reads `tts_allow_local` / `tts_model_name` / `tts_lang_code` from `raven.client.config` and the device from `client_config.devices["tts"]`; flipping `tts_allow_local = True` gives the app standalone TTS capability (Kokoro loaded in-process when the server is unreachable).
  - New `raven.client.config.devices` — same shape and convention as `devices` in `raven.{librarian,visualizer}.config`. Validated by `raven.common.deviceinfo.validate` during `api.initialize` (CUDA → CPU fallback, `device_name` injection). Currently holds the `tts` record; more services join as their `<svc>_allow_local` paths gain real use.
  - `Classifier` (text sentiment), `Translator` (machine translation), `Postprocessor` and `Upscaler` (imagefx).
    - Each dispatches to the corresponding Raven-server module in remote mode and to a local in-process instance in local mode, with identical call surfaces.
    - `Translator` takes a `spacy_model_name` for local-mode sentence chunking.
    - `Upscaler` caches local `_LocalUpscaler` instances per `(width, height, preset, quality)` config, since Anime4K model choice depends on preset/quality and the constructor loads real weights.
  - With these, now every server module that isn't license-constrained (avatar, websearch) is reachable via `MaybeRemote` - and the same functionality is transparently available in-process in local mode.

- *`raven.client.api` init guard* collapses from a four-line `if not util.api_initialized: raise RuntimeError(...)` block at every function head to a one-line `util.require()`. New `raven.client.util.require()` (re-exported as `raven.client.api.require`) mirrors `raven.common.audio.{player,recorder}.require()`. 40 call sites rewritten; message now routes through the stack trace rather than prefixing each error with the function name.

- *TTS warmup* gains a common-layer implementation and routes through `MaybeRemote.TTS.warmup(voice)`, matching the three-layer shape of `synthesize` / `speak`. New `raven.common.audio.speech.tts.warmup(pipeline, voice)` runs the throwaway synthesis in-process; `raven.client.tts.tts_warmup(voice)` stays as the explicit-remote path; `MaybeRemote.TTS.warmup` dispatches. Raven-librarian now warms up via its avatar controller's TTS dispatcher, so standalone runs (`tts_allow_local=True`) warm the local pipeline instead of hitting the server.

- *Audio player / recorder singletons* lifted out of `raven.client` into `raven.common.audio`. `Player` / `Recorder` live next to their own classes now, not inside the remote-API config namespace. Apps that need audio call `raven.common.audio.initialize(player=..., recorder=...)` — each side accepts `True` (defaults), a kwargs dict, or `False` to skip. `raven.client.api.initialize` no longer touches audio; apps that don't use audio (e.g. `raven-importer`, `raven-dehyphenate`) therefore skip the pygame/pvrecorder init entirely. Downstream consumers read `raven.common.audio.player.instance` / `recorder.instance` (or `.require()` for fail-fast when uninitialized).
  - `raven.client.api.tts_stop` / `tts_speaking` and `MaybeRemote.TTS.stop` / `.is_speaking` removed; use `raven.common.audio.player.instance.stop()` / `.is_playing()` directly. Rationale: the three API paths (explicit-local / explicit-remote / maybe-remote) all share the same local audio hardware, so one call surface works for all of them.
  - `api.initialize` signature lost its `tts_playback_audio_device` / `stt_capture_audio_device` arguments — those belong to `raven.common.audio.initialize` now.

- *Image codec*: new module `raven.common.image.codec` with `encode` / `decode` — the unified image I/O layer. Parallel to `raven.common.audio.codec`.
  - Lifts the previously-duplicated decode logic out of `raven.server.modules.imagefx` (AGPL, this module 100% by @Technologicat) and `raven.common.image.utils` (BSD) into a single BSD-licensed home.
  - `decode` accepts bytes, binary streams, or filesystem paths interchangeably, and returns natural channel count (no forced RGBA).
  - Callers that need a guaranteed 4-channel output use the new `raven.common.image.utils.ensure_rgba` helper.
  - `IMAGE_EXTENSIONS` moved here from `image.utils`.

- *XDot viewer*: dense graphs no longer burn CPU while the cursor is outside the widget. The hover-refresh path was unconditionally marking the frame dirty every tick, which defeated the idle throttle; now the flag is only raised when hover state actually changes. Visible on graphs with many edges — idle FPS drops back to the background rate instead of pegging at the redraw rate.

- *Raven-avatar*: the "data eyes" effect fadeout moved from the client to the server. The client now sends one `start_data_eyes` / `stop_data_eyes` command; the server's animator cycles the cels and drives the fadeout like the other animation drivers. New HTTP endpoints `/api/avatar/start_data_eyes` and `/api/avatar/stop_data_eyes`, and a new animator setting `data_eyes_fadeout_duration` (default 0.75 s) alongside the existing `data_eyes_fps`. The former `avatar_modify_overrides({"data1": ...})` fade stream (~45 HTTP calls per fadeout at 0.75 s) is gone.

- *Raven-server* / *natlang*: `/api/natlang/analyze` now returns language-neutral JSON instead of a spaCy `DocBin` binary blob. Each response item is `{"lang": ..., "doc": <spaCy Doc.to_json()>}`, with optional `"vectors"` when the new `with_vectors` request flag is set. Per-item `lang` makes the wire format naturally multilingual-ready (for future server configurations loading multiple pipelines — e.g. English plus Finnish). Python clients remain unaffected at the API surface — `raven.client.api.natlang_analyze` continues to return `list[Doc]` — but non-Python clients (a future JS avatar frontend) can now consume the endpoint directly. Trade-off: the DocBin vocab-sharing optimization is gone, so repeated categorical strings (POS tags, dep labels, lemmas) appear once per token rather than once per batch; invisible in practice given Raven's LAN-only deployment (KB-range payloads on localhost or trusted LAN). `with_vectors=True` round-trips `doc.tensor` as base64 float32, giving `MaybeRemote.NLP` callers identical feature parity across local and remote modes.

- *Common utilities*: minimum `unpythonic` dependency bumped to 2.1.0. `environ_override`, `maybe_open`, `UnionFilter`, and `si_prefix` graduated to `unpythonic` in that release — Raven's local copies have been removed; the names now come from `unpythonic`.
  - Visible side effect: SI-prefixed numbers in log messages (bitrate, byte-rate, pixel-rate strings in the avatar renderer and audio codec) now use correct SI casing — lowercase `k` for kilo (previously uppercase `K`, which is the symbol for kelvin). `si_prefix` also gained binary (base-1024) mode, sub-unity prefixes (`m`, `µ`, ...), and correct handling of negative and zero values.

### Fixed

- *Raven-minichat*:
  - `raven-minichat` no longer crashes on MS Windows. Previously, the command would fail at startup with `ImportError: No module named 'readline'` because Python's stdlib `readline` module is POSIX-only. The fix is a three-tier hybrid load: try stdlib `readline` first (Linux/macOS), fall back to `pyreadline3` (a drop-in Windows replacement; `pip install pyreadline3` to get the full experience), and finally degrade gracefully to plain `input()` if neither is available — the chat loop still works, you just lose command history, tab completion, and persistent cross-session history. When running in the degraded mode, a startup notice explains what's missing and how to restore it.

- *Numerical utilities* (`raven.common.numutils`):
  - `psi()` (mollifier helper, also used via `nonanalytic_smooth_transition()`) no longer emits a stray `RuntimeWarning: divide by zero encountered in divide` when evaluated at `x = 0`. The function is correct — it uses the standard "compute-then-mask" idiom `np.exp(-1.0 / x**m) * (x > 0.0)` where `-1/0 = -inf`, `exp(-inf) = 0`, and the mask zeros the result — but numpy was still emitting the warning from the division step. A previous suppression attempt used `warnings.filterwarnings(..., module="__main__")`, which silently failed in practice (numpy emits the warning from its own internal module, not `__main__`). Replaced with `np.errstate(divide='ignore', invalid='ignore')`, numpy's own mechanism for suppressing float-error warnings within a dynamic extent.

- *NLP tools* (`raven.common.nlptools`):
  - `count_frequencies(..., lemmatize=False)` no longer crashes with `TypeError: 'int' object is not callable`. Latent bug: the non-lemmatize branch called `.lower()` on a spaCy `Token`, whose `.lower` attribute is the orth hash (an integer), not a method. The default `lemmatize=True` path rebinds the loop variable to `token.lemma_` (a `str`) before calling `.lower()`, so the default masked the bug. Every caller threading `lemmatize=False` through crashed.

- *CSV parsing* (`raven.common.readcsv`):
  - `parse_csv` with autodetected headers no longer silently drops the first data row. Latent bug: after sniffing the header via `next(reader)`, the code rebuilt a fresh `csv.reader` at the current (post-header) file position and then advanced another row via `reader.__next__()`, so the main parse loop effectively started at row 3. A `header + N`-row file returned `N - 1` rows; a `header + 1`-row file silently returned `[]`.

- *Audio codec* (`raven.common.audio.codec`):
  - `decode` no longer crashes on FLAC (and any other container that reports `duration=None` via pyav). A log-info line divided `None / av.time_base` on first frame, raising `TypeError`. Affected any caller decoding FLAC from a `BytesIO`.

- *arXiv tools* (`raven.papers`):
  - `raven-arxiv2id` (and other tools using arXiv ID extraction from filenames): fix detection of IDs embedded between underscores, letters, or hyphens in filenames. Previously, filenames like `Smith_2301.12345_notes.pdf` silently failed to match. Also adds support for 4-digit new-style IDs (2007–2014 era, e.g. `0704.0001`) and old-style IDs with subject class prefix (pre-2007, e.g. `hep-th/0601001`).

- *BibTeX tools* (`raven.papers`):
  - Fix `bibtex_escape`: unmatched `{` in source text (e.g. WoS abstracts) produced unbalanced braces that broke bibtexparser parsing. The old approach doubled braces (`{` → `{{`); now uses proper LaTeX escapes (`\{`, `\}`).
  - Add missing `#` and `$` escaping — both are BibTeX/LaTeX specials that could cause parse or render errors in downstream tools.
  - `pdf2bib` now applies `bibtex_escape` to all field values (literal, LLM-extracted, and function-generated). Previously, LLM output was written unescaped.
  - `requests` and `tqdm` added as explicit dependencies (were used directly but only present as transitive deps).
  - `raven-csv2bib` now converts **all** input files when given more than one. Previously, entries from all but the last file on the command line were silently dropped — the aggregation loop collected rows into an accumulator that a later loop never read, so only the last file's entries made it into the output.

- *Video processing* (`raven.common.video`):
  - Fix filter cache invalidation on resolution change. Filters using texture caches now check their own tensor dimensions instead of relying on the video frame dimensions, preventing stale data when the image resolution changes mid-session.

- *Raven-avatar*:
  - Settings editor: avatar panel now resizes with the window (especially noticeable when going fullscreen). Previously the rightmost column expanded uselessly; now the postprocessor column stays at its default width and extra space goes to the avatar panel.
  - Fix settings editor crash when loading filters with `!ignore` parameters (e.g. anything with a `name`). The canonize and generate paths now skip these, matching the GUI build path.
  - Pose editor: FPS counter no longer shows near-zero on the first frame (warmup fix), and an idle throttle brings CPU use down when the editor is not being interacted with. The window now also fits on 1080p displays without overflow.

- *Text file I/O* (Windows correctness): every text-mode `open()` in Raven now specifies `encoding="utf-8"` explicitly. On Linux/macOS the system default is UTF-8, so this was latent; on MS Windows Python's default is the ANSI code page (cp1252 in Western locales), silently corrupting non-ASCII content — emotion names with Unicode symbols, API keys with high-bit bytes, BibTeX entries with accented author names, audio timing reports with paths containing ä/ö. Affected `raven.common.readcsv`, the avatar pose / settings editors, `raven.server` (API key file, animator settings, emotion defaults), and `raven.papers.pdf2bib`. Also future-proofs for Python 3.15, which will start warning on a missing `encoding=` (PEP 597).


---

## 0.2.6 (9 April 2026)

### Added

- New GUI app: *Raven-cherrypick*.
  - An image triage tool for quickly sorting a folder of images into cherries (keepers), lemons (rejects), and neutral.
  - Start with `raven-cherrypick some/path/to/images/`. If no path given, defaults to CWD.
  - GPU-accelerated Lanczos scaling with mipmapped progressive loading and preload cache for instant image switching.
  - No on-disk thumbnail cache, no metadata files. Image state is encoded by directory path (`base/cherries`, `base/lemons`).
  - Easy two-hand operation: arrows navigate; X=lemon, C=cherry, V=clear mark. Ctrl+click in grid view for multi-select.
  - Filter view: show only cherries, lemons or neutral, or show all (G / Shift+G to cycle).
  - Jump to next cherry/lemon/neutral with B/N/M.
  - Zoom/pan preserved when switching between images with the same dimensions — useful for comparing variations of the same shot.
  - Compare mode: select 2–9 images and press Enter to cycle through them automatically. Adjustable speed, pause/resume, zoom while cycling. Press a digit key to pick a winner and exit.
  - Status bar: current position, image dimensions and approximate aspect ratio, selection count.
  - F11 fullscreen mode and F1 help card available.

- New CLI tool: *Raven-conference-timer*.
  - A large-font countdown timer for conference presentations.
  - Start with `raven-conference-timer 15:00` (or bare minutes: `raven-conference-timer 15`).
  - Auto-sizes the window to fit the countdown text. `--size N` sets font size in pixels (default 500).
  - Color changes at configurable thresholds: white → yellow → red → pulsating glow when expired.
    - `--yellow` and `--red` set the thresholds (default 5:00 and 2:00).
  - Hotkeys: Space to pause/resume, F11 for fullscreen, F1 for help card, Esc to exit.

- *Raven-xdot-viewer*:
  - GUI: combobox to choose which GraphViz layout engine to use, re-rendering the current graph with the chosen engine.
  - Tooltip support for node annotations (from GraphViz `tooltip` attribute; e.g. Pyan3 2.4.0+ generates these).
  - Dashed and dotted edge rendering.
  - Error dialog for failed graph loads.
  - Idle framerate throttle (reduced GPU usage when not animating).

- *Raven-avatar*:
  - F1 help card for the avatar settings editor.

- *Video processing* (`raven.common.video`):
  - New filter: VHS head switching noise (horizontal distortion bands at frame bottom). The most iconic VHS artifact.
  - New noise mode: VHS, with PAL and NTSC modes. NTSC comes with 4:2:0 chroma subsampling for a more authentic analog look.
  - Bloom filter: added `sigma` parameter for controlling glow width. Recommended values: 7.0 for dreamy early 2000s anime glow, 1.6 for modern tighter glow.

- *Common libraries*:
  - New module: `raven.common.image` (image utilities and GPU-accelerated loader pipeline).
  - Extracted `SmoothValue`/`SmoothInt` into `raven.common.smoothvalue` (shared across xdot viewer, cherrypick, and future apps).
  - `PyTurboJPEG` dependency added for fast JPEG decoding. Requires the `turbojpeg` system-level library (on Debian-based Linux: `sudo apt install libturbojpeg`).

### Changed

- *Video processing* (`raven.common.video`):
  - There are now two noise stages: `noise` (sensor/film grain, early in the chain) and `analog_vhs_noise` (VHS tape noise, later). This better models the physical signal path.
    - If you have custom chains that use `noise`, check whether you need both stages.
  - Split `desaturate` into `desaturate` (retouching stage) and `monochrome_display` (display output stage), allowing separate control over the artistic and output desaturation.
  - Renamed the `translucency` filter to `translucent_display` for consistency with the new `monochrome_display`, and moved it late in the chain because it models a scifi display device.
    - If you have custom avatar postprocessor chains (in `raven.server.config` or custom JSON presets), rename the filter in your chain. The bundled presets have been updated.

- *Dependencies*:
  - Bump `mcpyrate` to 4.0.0.
  - Bump `unpythonic` to 2.0.0.
  - Widen Python support to `<3.15`.
    - But narrow `requires-python` to `<3.13` for `kokoro`/`misaki` compatibility.

### Fixed

- Compatibility: detect "Item not found" across different Python/DPG versions, needed in GUI code.

- *Raven-xdot-viewer*:
  - Fix dark-mode text contrast on colored node fills (text now adapts based on perceived luminance).
  - Fix graph area too small on 1080p displays.
  - Fix `--size` flag for fonts smaller than the default 120px.


---

## 0.2.5 (3 March 2026)

### Added

- New GUI app: *Raven-xdot-viewer*.
  - This is a utility app for viewing GraphViz graphs (`.dot`, `.gv`, `.xdot`).
  - Start with `raven-xdot-viewer`.
  - In a future version, this technology will be deployed in Librarian for navigating the nonlinear chat history.

- Tools:
  - New command-line tool: *Raven-csv2bib*.
    - This converts comma-separated values (`.csv`) to BibTeX.
    - The first row of the `.csv` file must consist of column headers. Fields with these names will be populated in the BibTeX output.
      - For use with *Raven-visualizer*, the fields *Author*, *Year*, *Title* are required, and the field *Abstract* is optional.
        - If your dataset has no meaningful text descriptions beyond an item title, you can omit the whole *Abstract* column.
        - But if you have text descriptions, including them should improve the accuracy of the semantic map, by making it easier for Raven to detect which items are semantically similar.
      - Arbitrary other fields can be included and will be transcribed into the output BibTeX.
    - Author names use BibTeX format.
      - If an item has multiple authors, separate them with the lowercase literal word "and".
      - Each author name can have up to four parts (first, von, jr., last).
      - Each author name must be in one of three formats:
        - First von Last ("First Last" if no "von" part)
        - von Last, First ("Last, First" if no "von" part)
        - von Last, Jr., First
      - For more details, see: https://www.bibtex.com/f/author-field/

### Changed

- Bump minimum **Python** version to **3.11**.
  - **Upgrading to Raven 0.2.5 requires a fresh reinstall**.
    - To do this, delete the `.venv` hidden subdirectory inside your top-level Raven directory, then `pdm install`.
    - It should still remember if you had CUDA enabled, and if so, automatically install the NVIDIA packages.
  - Raven requires [`av`](http://pyav.org/docs/stable/) for its audio handling.
    - Particularly, the audio encoder for transporting TTS audio over the network from *Raven-server* to *Raven-librarian* needs `av`.
    - Recent versions of `av` may require installing some upgrades.
      - FFMPEG 7 is now required. Older versions (4, 5, 6) are no longer supported.
        - To see which version you have, `ffmpeg -version` (note only one dash).
        - For Ubuntu 22.04 based systems (e.g. Linux Mint 21.3), there is a PPA; for how to add it, see e.g. [here](https://blog.programster.org/install-ffmpeg-7-on-ubuntu-22).
      - To be able to build `av`:
        - Beside `ffmpeg` itself, you will need the various related `lib*-dev` packages from the same repository. You can use the `synaptic` GUI to locate them easily (filter the view by *Origin*).
        - From the distro's default repositories, you'll need `clang`.
        - You'll also need `cython`. For this, `pip install cython` (in the environment where you're running `pdm`) should work.
  - The Python upgrade was needed to support the [Hindsight](https://hindsight.vectorize.io/) AI agent memory system that will be later used by *Raven-librarian*.

---

## 0.2.4 (16 December 2025)

### Added

- Tools:
  - New command-line tool: *Raven-arxiv-download*.
    - This takes arXiv paper IDs from the command line (e.g. 2511.22570, 2411.17075v5, cond-mat/0207270, math/0501001v2), and downloads the corresponding PDFs.
      - Main use case is: people have recommended a bunch of interesting arXiv papers, hence you have dozens of URLs or arXiv IDs on your phone, and you'd like to download the fulltexts on your PC.
      - The files are automatically named based on the metadata record queried from the arXiv API.
      - You can download either the latest version of each paper (default) or a specific version (just specify e.g. "v2" at the end of the ID, in the usual arXiv notation).
      - Duplicates are not downloaded.
        - The tool checks the specified output directory (default: current working directory) whether there is already a PDF file with a matching (versioned) arXiv ID in the filename.
      - The tool automatically respects the one-request-per-three-seconds-of-wall-time limit of the arXiv API TOS.
    - For instructions, see the [visualizer user manual](raven/visualizer/README.md).

  - New command-line tool: *Raven-burstbib*.
    - This takes a BibTex `.bib` file, and splits it into many `.bib` files, each containing one individual entry from the input file.
      - The files are automatically named based on the slug (BibTeX item ID), omitting any characters that are not valid in a filename.
      - If the output file already exists, the tool appends "_2", "_3", ... to the filename until it finds a filename that is not in use.
    - This is convenient to turn a huge BibTeX file (full of scientific abstracts) into individual documents for *Raven-librarian*'s document database, so that you can synthesize information over them with your LLM.
      - Run `raven-burstbib -o my_topic my_references.bib` and then copy/move the `my_topic` subdirectory to `~/.config/raven/llmclient/documents/`.
      - Raven-librarian will pick them up at next start, or immediately (if already running).
        - Note that Librarian's search indexing may take a while. For progress messages, see the terminal window from which you started *Raven-librarian*.
    - The current implementation of `raven-burstbib` is hacky. It doesn't actually parse the file properly, but only splits at BibTeX item headers.
      - It will handle invalid slugs properly, but other types of invalid input may cause crashes or unexpected behavior. It does work if your input file is valid BibTeX. :)
      - If you encounter a bug, please [open an issue](https://github.com/Technologicat/raven/issues).

  - New command-line tool: *Raven-dehyphenate*.
    - This uses the `dehyphen` Python package to sanitize text bro-ken by hyp-he-na-tion.
    - This is useful for `pdftotext` outputs, and for text obtained from PDF files by OCR (such as with `ocrmypdf --force-ocr input.pdf output.pdf`).
    - Raven-server's `sanitize` module is used automatically, if the server is reachable and the module is loaded on the server; else the dehyphenator model is loaded locally.

- *Raven-visualizer*:
  - Importer: New keyword detection mode "llm".
    - This uses the LLM backend configured for *Librarian*.
      - When this mode is used, the LLM backend must be running when *Visualizer* (or the command-line tool `raven-importer`) is started.
    - To initialize the task, this uses the same system prompt and AI character as *Librarian* uses for its chat.
      - This gives results consistent with what *Librarian* would say, because the LLM operations are handled by the same AI simulacrum.
      - See `raven.librarian.config`.
    - The AI analyzes the titles and abstracts for each cluster (separately), and suggests keywords. These keywords are recorded as the cluster keywords for *Visualizer*.

- *Raven-librarian*:
  - New feature: STT (speech to text, speech recognition). Talk to the AI using your mic!
    - To start speaking to the AI, click the mic button next to the chat text entry field (hotkey Ctrl+Shift+Enter).
      - The mic starts glowing red, to indicate that Librarian is listening. The VU meter (audio input level) next to the mic button becomes active.
      - To stop speaking, and send the spoken message to the AI, click the mic button again, or wait until the recorder detects silence and stops automatically.
        - The gray line on the VU meter is the silence threshold level.
      - The mic stops glowing (and returns to its default white).
    - Librarian then runs the recorded audio through a locally hosted [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) speech recognizer, which lives in the `stt` module of Raven-server.
    - The transcribed text is then sent to the AI, just as if it was typed as text to the chat text entry field.
    - For now, this feature has certain limitations:
      - The recorder autostop settings are hardcoded: 1.5s of input audio signal level under -40.00 dBFS.
        - This should work under most circumstances, but if you are not in "most circumstances", you'll have to stop recording by clicking the mic button again.
      - It is not possible to edit the transcribed text before sending.
    - To choose your mic device, see `raven.client.config`.
      - By default, Librarian picks the first available NON-monitoring audio capture device, in the order listed by the command-line tool `raven-check-audio-devices`.
      - The default should work on laptops, and in general, most systems that have just one audio input device.
      - The help card (F1) shows which mic device is active. It is also printed to the client log at app startup.
  - Very rudimentary chat branch navigation added.
    - In the linearized chat view, each message has buttons for next/previous sibling, jump 10 siblings, jump to first/last sibling.
      - Hotkeys apply to the last message displayed in the view.
    - It's easier to show than explain (try it out yourself!); but when switching siblings in the linearized chat view:
      - The sibling node switched to becomes the candidate HEAD.
      - If the candidate HEAD has any child nodes (i.e. chat continuations):
        - The child node with the most recent payload (according to payload timestamp) is chosen.
        - That child node becomes the new candidate HEAD, and the process repeats.
      - Once no more child nodes are found (i.e. the candidate HEAD is a leaf node), the candidate HEAD becomes the final new HEAD.
      - The linearized chat view scrolls to the sibling node that was switched to, regardless of where the final HEAD is.
    - Contrast this with the branch button, which sets the chat HEAD to the given node, without scanning the subtree for continuations.
      - Just like in `git`, branching is cheap. Branching only sets the HEAD pointer; no data is copied.
      - If you branch, but then change your mind, click the "Show chat continuation" button on the last message (hotkey Ctrl+Down).
        This rescans the chat continuation just like when switching siblings.
  - The LLM system prompt, the AI's character card, persona names (AI and user), and the AI's greeting message can now be customized in `raven.librarian.config`.
    - Changes take effect when Librarian is restarted.
    - Limitation: for now, only one AI character icon is loaded. If you switch characters, old chats will show the current character's icon (the persona name is stored in the chat database, but the avatar and icon paths are not).

### Changed

- *Raven-visualizer*:
  - Configurable plotter colors (background, grid, colormap). Loaded from `raven.visualizer.config` at app startup.
  - Configurable word cloud colors (background, colormap). Loaded from `raven.visualizer.config` at app startup.
  - The section headings in the BibTeX import dialog are now clickable, and perform the same function as the icon buttons.
  - *Visualizer*'s importer now automatically uses *Raven-server* for embeddings and NLP if it is running.
    - If the server is not running, the AI models are loaded locally (in the client process) as before.
    - There is no visible difference from the user's perspective (other than saving some VRAM, if also *Librarian* is running at the same time).
  - The importer now sanitizes abstracts using the `sanitize` module of Raven-server. This feature is on by default.
    - This affects only new BibTeX imports. Existing datasets are not modified.
    - The feature can be turned off in `raven.visualizer.config`. See the `dehyphenate` setting.
    - For each abstract, all paragraphs are sent together for processing. This may cause paragraphs to run together, if an abstract contains multiple paragraphs, but is often the only way if the input text is REALLY broken and contains newlines at arbitrary places. It was felt this is preferable, because scientific abstracts are often just one 200-word paragraph.
    - Raven-server's `sanitize` module is used automatically, if the server is reachable and the module is loaded on the server; else the dehyphenator model is loaded locally.

- *Raven-librarian*:
  - The document database now uses *Raven-server* for embeddings and NLP.
    - This saves some VRAM, by avoiding loading another copy of the same models in the client process.
    - This also makes the `raven.librarian.hybridir` information retrieval backend fully client-server, allowing the AI components for this too to run on another machine.
    - Because *Librarian* requires *Raven-server* for other purposes, too, *Librarian* will not start if the server is not running.
  - The document database now ingests `.bib` files, too.
    - This allows using the `raven-burstbib` command-line tool to mass-feed abstracts into Librarian's document database.
      - The tool takes a `.bib` file and splits it into individual files, one per entry. Hence each entry becomes a separate document in Librarian's document database.
  - The app now recovers if `state.json` is missing or corrupt.
  - Many small UI improvements, for example:
    - Window resizing implemented.
    - Collapsible thinking traces.
    - Interrupt/continue.
    - Avatar idle off.
      - Configurable, optional. See `avatar_config.idle_off_timeout` in `raven.librarian.config`. Seconds as float, or `None` to disable.
      - This saves some GPU compute by switching off the avatar video after the AI avatar is idle for a while.
      - The avatar video switches back on when:
        - The AI starts processing (writing new message, continuing existing message, rerolling existing message).
        - The chat view is re-rendered (e.g. by switching chat branches, or resizing the window).
        - The AI starts speaking (Ctrl+S, send last message to TTS).
    - Help card added.
    - TTS audio playback device setup in `raven.client.config`:
      - For configuration symmetry reasons, `None` now means "use the first available playback device as listed by `raven-check-audio-devices`", not the system's default playback device.
      - The new special value "system-default" uses the system's default playback device, so that the playback goes to the same device as from other apps. (This is what `None` did before.)
      - The default configuration has been changed to use "system-default", so that behavior should remain the same.

- Tools:
  - *Raven-pdf2bib*: Overhauled. See updated instructions in the [visualizer user manual](raven/visualizer/README.md).
    - To initialize each LLM task, this uses the same system prompt and AI character as *Librarian* uses for its chat.
      - This gives results consistent with what *Librarian* would say, because the LLM operations are handled by the same AI simulacrum.
      - See `raven.librarian.config`.


### Fixed

- *Raven-visualizer*:
  - Fix bug: "reset zoom" missed some datapoints (in a "select visible", hotkey F9), if they were exactly at the edges of the data bounding box.
    - Note that also loading a dataset resets the zoom, so the bug also affected the initial view upon loading a dataset.
    - Workaround for previous versions: after a "reset zoom", zoom out by one mouse wheel click before using "select visible".
  - Fix bug: wrong dtype in the embedder loader's CPU fallback.
    - The CPU fallback loader now always uses float32.
    - Workaround for previous versions: when working without a GPU, configure the embedder explicitly to use dtype `torch.float32`. See `raven.visualizer.config` and `raven.server.config`.
  - Fix UI bug: the plotter axes no longer light up when the mouse hovers on them.
    - The axes are not clickable, so the highlight was spurious.
    - This was broken when we upgraded to DearPyGUI 2.0, where the plotter changed to introduce that hover-highlight by default. Now we disable the highlight by theming the plotter.

- *Raven-avatar*:
  - Fix bug: Also the background image is now hidden while the avatar is paused.

- *Raven-librarian*:
  - Fix bug: The avatar's subtitle now re-positions itself correctly when the GUI is resized while the avatar is speaking.


---

## 0.2.3 (7 October 2025)

### Added

- Prototype of *Raven-librarian*, a scientific LLM frontend GUI app.
  - Features an animated AI avatar with TTS and auto-translated subtitles, document database (plain text files for now), and tool-calling support (websearch for now).
    - Document database uses hybrid search (BM25 for keyword search, ChromaDB for semantic search).
  - In this prototype, chats are saved, but going back to previous chats is not yet possible because the GUI for that has not yet been developed.
  - When the *Documents* checkbox in the GUI is ON, the document database is autosearched, using the user's latest message to the AI as the query.
    - If, additionally, the *Speculation* checkbox is OFF, the LLM is bypassed when there is no match in the document database.
  - Websearch is enabled when the *Tools* checkbox in the GUI is ON.
  - Requires both *Raven-server* and the LLM backend (oobabooga/text-generation-webui, with `--api`) to be running.
  - For configuring Raven-librarian, for now, see `raven.librarian.config`.
    - The default location for the document database is `~/.config/raven/llmclient/documents`.
      - Librarian monitors this directory automatically, and also scans for offline changes at app startup.
      - Put `.txt` files there; they are search-indexed automatically. Replace files; the index is updated automatically. Remove files; they are removed from the index automatically.
      - If you need to force a manual index rebuild: make sure Librarian is not running, then delete `~/.config/raven/llmclient/rag_index`. It will be rebuilt at app startup.

- *Raven-avatar* now has a "data eyes" effect, for use as an LLM tool access indicator in Librarian.
  - Cel animation, up to 4 frames. Can be tested in `raven-avatar-settings-editor`.

- Speech video recording in `raven-avatar-settings-editor`.
  - Output goes in the `rec/` subdirectory.
  - TTS speech is saved as `.mp3` files, one per sentence.
  - Avatar video (avatar only, no background) is saved as as individual frames as `.qoi`.
    - For converting the video frames into a usable format, see the `raven-qoi2png` tool.
  - A speech timings list is saved as `.txt`.
  - These can be used to piece together a speech video in a video editor such as *OpenShot*.


### Changed

- *Raven-visualizer*'s importer now uses both the title and the abstract to cluster the inputs.
  - This requires *Snowflake-Arctic* or better as the embedding model; the older *mpnet* model tends to lead everything to become one cluster if the abstracts are used for clustering.
  - Old datasets must be imported again for the changes to take effect, because the embeddings are computed at import time.
    - Old embeddings caches must be deleted before re-importing!
    - For example, when `mydata.bib` is imported, Raven's importer produces:
      - `mydata_embeddings_cache.npz`: The vector embeddings. Delete this cache file!
      - `mydata_nlp_cache.pickle`: The natural language processing results, used for keyword detection. This cache is not affected by this change, so no need to delete.

- *Raven-server* now hosts all AI components, including embeddings and spaCy NLP.
  - spaCy NLP is only available for Python-based clients running the same versions of Python and spaCy, because it communicates in spaCy's internal format.


---

## 0.2.2 (13 August 2025)

### Added

- First complete tech demo of *Raven-avatar*.
  - See the GUI apps `raven-avatar-settings-editor` (completely new postprocessor settings GUI) and `raven-avatar-pose-editor` (ported from the old THA3 pose editor).
  - The settings editor requires *Raven-server* to be running.

- *Raven-avatar* now has cel-blending and animefx support.


---

## 0.2.1 (18 June 2025)

Otherwise the same as 0.2.0 (17 June 2025), but with the TODO cleaned up. Documenting both here.

### Added

- *Raven-server*: to provide an animated AI avatar, and to eventually host all AI components.
  - This is a web API server, initially ported and stripped from the discontinued *SillyTavern-extras*.
    - AGPL license! Affects the `raven.server` and `raven.avatar.pose_editor` directories.
    - All other components of *Raven* remain BSD-licensed. This includes `raven.avatar.settings_editor`.
  - Pose editor ported from wxPython to DPG, to match the rest of the *Raven* constellation, and to require only one GUI toolkit.
  - Added in d42d52356d61d290d4d9a1e5ffd0e1b6e0843c61, 22 May 2025. The entrypoint has since moved to `raven.server.app`.
  - Avatar has new features compared to the old Talkinghead:
    - Lipsync, to new TTS module based on Kokoro-82M.
    - Anime4k upscaling (super-resolution).


---


## 0.1.x and older

The project was started in December 2024.

No changelog was maintained.

These versions included only *Raven-visualizer*.
