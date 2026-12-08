# Open threads, November 2026

*A working list, opened 2026-11-16 because a single day had more threads in flight than anyone could hold in
their head. It points at where each thread's detail lives; it is not the place for that detail. Take an item
off when it closes, and delete the file when it is empty.*

## Done 2026-11-20: year filtering, for the AOKK review

`raven-siftbib --where 'year>=2022'`, the same in `raven-scopebib`'s sift, and live year filtering in the
Visualizer with a reset per filter. Also a zoom race on dataset load fixed, and *Interface design* (Nielsen,
Shneiderman) in `raven-style-guide.md`. Decisions: `briefs/visualizer-filter-by-date-and-recolour-brief.md`.

## Done 2026-11-19: the health-education methods draft, first version

See *Waiting on others* for what it still needs.

## Done 2026-11-18: material for an executive summary

The three infographics are in `img/` and embedded in the README and the apps' manuals (papers, Librarian,
Visualizer); the light-background plot on its own is `img/visualizer-plot-light.png`, Misc grayed, with a 2% margin.

## Done 2026-11-26: colouring the map by year, v0, and the keyword shortlist read

- **Colour by** cluster or year (F2, Ctrl+B), with the tooltip and the info panel grouping the same way, and the
  year before each tooltip title.
- **The colour bar**, now a sparkline of what is shown, its heights compressed data-adaptively (Ward Larson,
  Rushmeier and Piatko), naming the column under the mouse and selecting it on a click (`raven.visualizer.colorscale`).
- **Search by field**, a sigil to type and a prefix to read: `#7`/`cluster:7`, `~2022`/`year:2022`, ranges, `#misc`,
  `~none`. Author search will be `@smith`/`author:smith` (`TODO.md`).
- **The shortlist read** found eight keyword faults, fixed as one bundle with Themes putting shared terms last
  (`investigations/cluster-keywords/README.md`).

## Done 2026-11-27: the printable histogram, recovery from a server restart, and the keyword fixes

- **The keyword rules document**, `briefs/reference/cluster-keywords.md`, read and revised by the maintainer, with a
  reference list. The arXiv regression (cluster 4) is fixed: the keyword parser reads a bulleted list under a
  heading that names keywords.
- **Keyword fixes**: an abbreviation most papers define shows as *fast weight programmer (FWP)*; every word votes
  on its casing across the corpus (`keyphrases.EXTRACTION_VERSION` 5), meant to fix AOKK's *LLM-Based*: tonight's
  import is the first to show whether it does.
- **The word cloud's Themes mode**, with a *Shared themes* checkbox; both kept between sessions.
- **The printable histogram (F12)**: the colour bar's counts as a matplotlib figure, on adaptive, log or linear
  scales (Shift+F12), saved as PNG, PDF or SVG. Its scales, ticks and labels are in `raven.common.numutils`
  (`histogram_adjustment`, `log_scale`, `decade_ticks`, `spread_labels`, `data_labels`), the adaptive one linear in
  the CDF as in SAVU's `hdrplot.m`, which the colour bar's sparkline now follows too. The help card gained a
  *Windows* page. One background setting, `figure_background_color`, for the histogram and the word cloud, and
  `colormap_ranges` per background lightness for them and the plot.
- **Recovery from a Raven-server restart**: the client keeps each avatar's desired state (`api.avatar_restore`),
  batch work retries with backoff, and a dropped feed resumes. Tested live, `kill -9` included.
- **The Visualizer reports a dataset it cannot open**, from the command line too, where it hung.
- **Filed**: porting the rest of SAVU, and its pool-opening ensemble as a test and a JS toy (`TODO_DEFERRED.md`); an
  interactive HTML export of a dataset for supplemental material (`TODO.md`).

## Done 2026-11-30: year keywords (colouring by year v1), the table export, and the Visualizer polish

- **Colouring by year v1**: the importer keywords each year (`year_keywords`); a year's heading shows up to 12
  Themes, without those 30% of the years share (15% counts as shared), and as Quoted its most characteristic phrases,
  by log-odds with a Dirichlet prior (`keyphrases.salient_terms`), where significant (z ≥ 1.96). The years' LLM prompt
  names no domain and asks for no comparison.
- **The table export** (toolbar button): clusters or years, as the map is coloured (size and purity rank them), with
  size, purity, Themes, Quoted, More themes and five example titles from each group's core outwards; `.xlsx`, `.ods`,
  `.tsv`, `.docx`, `.odt`, `.md`. Datasets now keep their embeddings (float16), which the example titles need.
- **Keywords**: themes in the corpus's spelling with their abbreviation; `shared_last` at 5% of the clusters, two
  kept in place; the long-form fixes. The noise floor measured: two runs of one prompt overlap 0.43 at the median.
- **The histogram and the colour bar**: the histogram counts the selection, follows the year filter, plots purity in
  purity mode, has gridlines, a hover tooltip, click and drag to select; the colour bar glows over the selection and
  the search results, leaves empty columns empty, and in purity mode is the purities.
- **A heading's keywords are links** that select the items mentioning them (title or abstract), with the combine modes.
- The canonicalization goes through the answer cache now, so a re-import with unchanged prompts is quick.

## Done 2026-12-01: the search, emphasis, and colouring by author

- **Search**: titles, abstracts and authors; a field per term (`@`/`author:`, `^`/`title:`, `abstract:`, `#`, `~`),
  quoted phrases, parenthesized groups; an author group is one person, initials match from the first and in quotes
  exactly. Bylines show the matched authors with their given names (in full where the search matched them). The
  tooltip shows each item's byline and the abstract around a match, lists search matches first, and fits its count
  to the window. The overlapping-fragment highlight bug fixed in the Markdown renderer, the plain-text highlighter
  (`raven.common.gui.highlighttext`, new) and the chat graph.
- **Emphasis**: titles and abstracts draw their italics and bold (`raven.common.text.emphasis`); the importer
  escapes literal asterisks from now on.
- **Colouring by author** (`author (papers)`, `author (A–Z)`): the 100 most prolific authors, any position, at least
  two papers; each record to its most prolific author; global colours, the info panel and tooltip ordered by the
  papers shown; the byline marks the group's author. `investigations/author-colouring/` has the measurements.
- **The info panel builds faster**: two vocabulary-sized hot spots in the keyword display cached, and the reference
  sort key kept on the records.

## Next: Wednesday 2026-12-02, the AOKK meeting

- **Done 2026-11-30 evening: the tables from the two AOKK variants**, in
  `investigations/cluster-keywords/out/aokk-tables-2026-11-30/` (gitignored, so on the maintainer's machine only):
  for each of kept-and-held (61 clusters, 1,177 records) and kept (39, 682), the clusters by number, by size and by
  purity, and the years, as `.xlsx` and `.docx`. From `data/aokk-v3-{kept-and-held,kept}-evidence-years.pickle`,
  which have the year keywords and the embeddings; the worktree is removed.
  - **Seen while checking them, for a look**: the self-regulated learning cluster (kept-and-held #30, the purest)
    has *self-regulated learning (SRL)* under More themes, not Themes: the LLM names it for so many clusters that the
    umbrella filter keeps it off every Themes line, the one it is about included. And its Quoted line lists both
    *self-regulated learning (SRL)* and *self-regulation (SRL)*, two phrases sharing the abbreviation.
    The maintainer (2026-12-01): the only casualty seen so far, but the ranking could do better; **an LLM pass over
    every corpus's clusters, to find others like it, before the final ship-or-tune-further decision on the
    keywords.** Soon, not on 2026-12-01.
- **After the meeting, on the team's side**: the hand check of `03a-CHECK-BY-HAND.xlsx`, which fixes the final keeps.
- **Still open from 2026-11-24**: the number of clusters, perhaps by a sweep; not started. Tuesday's task, or after
  the meeting (the maintainer, 2026-11-30).

## Schedule: feature work ends this week, writing from Monday 2026-12-07

Decided by the maintainer on 2026-12-02: two studies are waiting for a writeup with deadlines near, so the feature work
is finished this week, and from Monday the work is writing, the health-education methods and the AOKK article.

**The plan to the holidays** (the maintainer, 2026-12-04): the build is finished on Friday 2026-12-04, the AOKK
cluster-count difference being the one item allowed to slip to the next week. The two weeks after it, to the holidays
(2026-12-19 to 2027-01-08), go to three papers:

- **Health education**: the maintainer writes the methodology section.
- **AOKK**: the methodology section, plus screenshots and examples of what the Visualizer can do, to set the stage for
  discussing what a review article's role is now and how AI tools can help there. The concrete examples come from the
  transcript of this week's meeting, where the maintainer, demoing Raven to the team, came up with them on the spot:
  what can be read off the data with the tools built in the past two weeks.
- **A paper on Raven**, by invitation, connected with the Jyväskylä conference of spring 2026 (the one
  `raven-conference-timer` was built for), drafted by the maintainer together with Claude. Material: a preliminary
  draft a coworker wrote with Codex from the team's meetings about Raven, which the maintainer reads first.

- **The AOKK article is not a classical systematic review**: a discussion, with examples, of what AI tools such as
  Raven can give a reviewer. Several observations about the dataset were made in the meeting of 2026-12-02, with the
  maintainer working in Raven; the details come from the meeting's transcript (Copilot), which the maintainer is
  waiting for.
- **One observation: how concentrated a field is by researcher**, i.e. how skewed papers-per-author is toward a few
  prolific authors. AI in education looks flat: in the kept-and-held set, the most prolific author has 8 of 1,177
  papers, where the hydrogen corpus's has 228 of ~12k. A number for it is a candidate metric (the share of papers the
  top few authors are on, or a Gini coefficient over papers per author; `investigations/author-colouring/` has the
  counts per corpus), and could be shown beside the dataset's purity.
- **Another: useful clusters.** Purity ≥ 50% and ≥ 20 records picked 11 clusters, covering 598 of the 1,177 records
  (the maintainer, 2026-12-02). See the minimum-size cutoff and the cut-tuning items below.

## Next, this week

Decided 2026-12-02, in the maintainer's order: the small UX items first, then the minimum cluster size beside the
purity cutoff, a concentration number for the dataset, and the resizable histogram; then at least the investigation of
the agglomeration cut, since the cluster count for the AOKK article is still open.

**Done 2026-12-02**: byline author and year links, initials for every named author, an expandable author list
("et al."), "and" before the last author, *author (focus)* (documented, with `investigations/author-colouring/`), the
load-time fix (`unicodize_basic_markup`), the size cutoff beside the purity cutoff (the sliders now labelled
*Cutoff*), and the authorship concentration readout (authors, share with one paper, Gini) in the row and the table
export. The two AOKK v3 sets re-imported with DOIs as `-links`.

**Done 2026-12-03**: the resizable histogram and word cloud (`raven.common.gui.resizableimage`; the cloud laid out
once at `word_cloud_layout_size` and drawn at any size, "Save at" 512–2048, the window snapped to the cloud and kept
in the viewport); saves acknowledged after the write, red on failure; save dialogs refusing an unwritable place, with
problems reported on the dialog's widest line and never in a modal box (style guide, *Interface design*); the cut
sweep (above); brief 04 closed; everything tabled for 0.2.11 re-gated to 0.2.12.

**Next, 2026-12-04: make 0.2.11 releasable by the end of the day** (maintainer, 2026-12-03). All of these are needed to
call the current changes complete:
1. **Done 2026-12-03:** the plotter's selection modes, rectangle (default), lasso and paint, in the plotter panel
   (now *Plotter controls*) with zoom in, zoom out and reset; a drag follows the mouse past the plot's edge.
2. **Done 2026-12-03:** the plot below the histogram's bars (*Dataset analysis*): the clusters' purity against their
   size, with the cutoffs as lines; by author, a box plot of focus by paper count, each author a point. Hovering a
   point names it. The bars' axis says "Selected records" and the lower plot "All clusters" / "All prolific authors".
   Still open from it, in the maintainer's words (2026-12-03; the glow and the remap filed in `TODO.md` for 0.2.12): the hover glow (a bar and its point glow together;
   a missing bar's glow shows the whole cluster's size, as clicking it selects the whole cluster, clamped to a bar's
   least and the room there is); the colour remap to the shown clusters when Misc is grayed or hidden (decided, not
   built; not when shown, as a cluster's colour would change while a cutoff is dragged); clicking an author's point
   selects every record they are on, with the usual modifiers (decided 2026-12-03). The hint is hidden over the
   lower plot's empty space (done 2026-12-03).
3. **Done 2026-12-04**, as *Save at* (four presets, built and compared on real data). Histogram size presets: heights 512, 768, 1024 px at 300 dpi; the default's aspect or 16:9, both to be built and
   compared (the maintainer, 2026-12-03).
4. **Done 2026-12-04**, as `raven.common.gui.folderbutton`. "Open save destination in file manager", wherever the constellation saves (the maintainer, 2026-12-03).
5. **Done 2026-12-04.** The constellation-wide save sweep: acknowledge after the write (below).
6. **Done 2026-12-04.** Swap the info panel's arrow and wand buttons.
7. **Done 2026-12-04**, with the help card. Hotkeys for the new controls, last, so that they cover everything.
8. **Done 2026-12-03 evening:** every dataset re-imported with the importer of 0.2.11
   (`investigations/cluster-keywords/run_final_imports.sh`, outputs `data/CORPUS-evidence-2026-12-03.pickle`,
   aebf4511; 15:42–21:34, all eight with status 0); Raven's `CLAUDE.md` dataset table points at them. **To hunt down,
   for the AOKK article** (maintainer, 2026-12-03): the AOKK v3 sets came out at 60 clusters (kept and held) and 38
   (kept), where the 2026-11-30 imports had 61 and 39; the article's numbers depend on which is right and why.
9. **Done 2026-12-04**, as a section of the server README. Document `raven-mcp`, new in 0.2.11 (the maintainer, 2026-12-03): today it is three bullets in the main README's
   tools list. A section of its own, in the server README or a README of its own as a second server app, linked
   from the main and server READMEs: its tools, its two transports (streamable HTTP on port 8130, and `--stdio` for
   a frontend that starts it), `--listen`, and its options (`raven.tools.mcpserver`).
10. **Done 2026-12-04**: 0.2.11 "Magellanic Clouds", tagged `v0.2.11` on 77b116a6, CI green on the commit and on the tag; the default suite (`ml` included), `--run-gui` and `--run-llm` (gufo) all passed locally first. The release (`release` skill); the maintainer's Mac-using colleague wants the new Visualizer.

**Done 2026-12-08: both methods drafts.**
- **Health education** (`investigations/health-education-review/METHODS-DRAFT.md`), reviewed by the maintainer and
  revised: the final set is 30 (10 more excluded on closer examination: 6 out of scope, 4 with no full text); the
  grouping is kept as formed on the 40, any further tuning by hand; the variation heatmap with a caption
  (`compare_groupings.py --paper`); the relation to the biology and geography papers. **Waiting:** the updated
  manuscript today or soon, with the list of the 10, then a new Visualizer dataset of the 30 for the word clouds
  (which mode, phrases or words, decided later).
- **AOKK** (`investigations/aokk-corpus-scope/METHODS-DRAFT.md`), first version, looked over by the maintainer: one
  question left, the chart's Education ProQuest identified/excluded pair being off by one; the final set waits on the
  team's hand check of the 495 held.

**Next, Monday 2026-12-07** (the maintainer, 2026-12-04), alongside the writing:
- **Track down the AOKK v3 cluster counts**, 60 / 38 against 61 / 39 (item 8 above); the AOKK article needs it.
  **A lead (2026-12-08):** the outliers moved with the count. Kept and held: 61 clusters with 102 outliers
  before, 60 with 110 now, 8 more; kept: 39 with 83, 38 with 86, 3 more. So likely one small cluster fell below the
  minimum size and dissolved into outliers; what changed between the imports to tip it is the question.
- **Read the clustering hyperparameter sweep's results**, which the maintainer has not looked at yet:
  `investigations/highdim-clustering/`, `cut_sweep.py` and its `cut_sweep_*.tsv`, one per corpus, the three AOKK sets
  included (fbb9722e). Likely bears on the item above.
- **If a palate cleanser is wanted: the Aria register work**, `investigations/aria-register/`, steps 1 and 2 run and
  provisional.

**Raised in a meeting, 2026-12-03 afternoon** (the maintainer's notes). **Decided the same day: the first three go into
0.2.11, to be cut tomorrow only if time runs out.**
- **With a year filter on and colouring by size, sort the histogram by the selected (visible) counts.** Decided: the
  bars' order only, each cluster keeping its colour, as *author (papers)* already orders the info panel. Small.
- **A trend helper in the histogram window**, for reading a linear trend (linear view) or an exponential one (log
  view) without a ruler on the screen, which does not carry over a video meeting. Decided: a fitted trend line as a
  toggle, its statistics (records per year, or a doubling time) in a matplotlib annotation.
- **Count a paper once for each of its coauthors in the author modes**, as publishing metrics often do. Possible for
  the bars only (a point on the map has one colour), and then the bars no longer sum to the selection nor match what a
  click selects, so the axis says so. Decided: a switch, as counting each paper once is as defensible a reading.
- **For later: a citation network**, from reference-list metadata or citations extracted from fulltexts: from a famous
  paper, see how the network expands; or trace a paper's lineage back in time. Filed in `TODO_DEFERRED.md`.
- **Open, from the same afternoon:** the histogram selects on a click while the info panel's links search; part of the
  open question on Ctrl and Shift across clickable fields, below.

**Previously planned for 2026-12-03**: the resizable histogram with an auxiliary strip below it (a second matplotlib axes sharing x:
sorted by size, each cluster's purity; sorted by purity, its size), then the agglomeration cut sweep for the AOKK
article. Also for this week (the maintainer, 2026-12-02): the plotter's selection modes, rectangle, lasso and paint
(decided below). Smaller items queued: swapping the arrow and wand buttons.

- **The Unicode hyphens are folded to "-"** (done 2026-12-02, in `raven.common.utils.normalize_unicode`), so they no
  longer render as "�" and a search typed with "-" finds them; a dataset shows it once imported again, which the
  end-of-week re-import covers.

- **Hotkeys for the past week's new controls** (the maintainer, 2026-12-03, to be reminded of once the word cloud is
  done): the table export button, and nearly all the selectors in the word cloud and histogram windows, the word
  cloud's new "Save at … px" combo among them.
- **Saves should acknowledge alike across the constellation** (the maintainer, 2026-12-03): the shape the
  Visualizer's three saves now share, the button flashing green once the file is written and red, with the reason
  logged, if it could not be, rather than "Saved" before the write. A sweep of the other apps' saves is still to do.
- **Histogram size presets** (the maintainer, 2026-12-03, to return to after the word cloud): physical sizes, since
  its text is in points, e.g. a column width (~8.5 cm) and a page width (~17.5 cm), with an aspect or a height to
  choose; the sizes are the maintainer's call.
- **The cut sweep ran on 2026-12-03** (`investigations/highdim-clustering/`, *Where to cut the tree*): **for the
  AOKK article the shipped cut of 100 stands**, being where the count of clusters worth reading peaks on the
  kept-and-held set, inside a plateau. An autoselector is not settled: the count has no peak on the largest corpus,
  so it needs a bound as well, a design question; the square-root size rule is the candidate.
- **The cut sweep has its objective now** (agreed 2026-12-02): one merge tree per corpus, cut at many cluster counts,
  each cut scored by the clusters that clear purity ≥ 50% and size ≥ 20 (how many, and how many records they hold),
  on the high-dimensional embeddings before any language analysis. An investigation first, across all six corpora,
  since tuning a cut to a count defined by thresholds we chose is fitting a number to our own examples; wired into
  the importer only if the corpora agree.
  - **The size threshold should scale with the corpus** (the maintainer, 2026-12-02): 20 records is 1.7% of the AOKK
    kept-and-held set and 0.2% of hydrogen. Candidates to build side by side and judge on the results: a fixed count,
    a share of the corpus, and something between (the square root of its size, say).
- **A size-against-purity scatter of the clusters, in the histogram window** (agreed 2026-12-02): one point per
  cluster, so the cutoffs are not chosen blind. The size and purity cutoffs it would inform work well as built.
- **Observed once, not reproduced** (the maintainer, 2026-12-02): an author name in a byline stayed red, the search
  highlight's colour, which a byline link takes when built as matched: by the search, or as the group's author when
  colouring by author. So likely a byline built in one of those states and not rebuilt when the search or the colouring
  changed; unverified. To catch with `--repl` if it recurs: the link's bound theme, and what the panel was built with. Failing an autoselector by Friday, a
manual sweep and a final clustering at the count that suits this study.

- **Re-import every dataset with the importer as it stands at the end of the week** (or once it is declared final
  for the week), so all of them carry embeddings, DOIs and URLs. The two AOKK v3 sets were re-imported on 2026-12-02 as
  `-links` (`run_aokk_years.sh links`).
- **An expandable author list in the byline**: on an "et al." paper only the first author is a link. The maintainer's
  pointer: Librarian's chat log has expandable parts to take the pattern from.
- **An auxiliary value per bar in the histogram**: sorted by size, the purity of each cluster, and sorted by purity,
  its size, without hovering every bar. Belongs with the resizable histogram.
- **Swap the info panel's arrow and wand buttons vertically** (the maintainer, 2026-12-02), so the arrow, which
  searches by the title, points at the title.
- **Drag to select in the plotter**, decided by the maintainer on 2026-12-02 after a look at the options:
  - **Built by hand** on our own press, move and release handlers, not on DearPyGui's query rectangles: its plot UX is
    quirky, and a hand-built drag gives control over the gesture and the modes.
  - **Left-drag**, as everywhere else. Not Alt+drag, which Linux desktops often take for moving the window; not the
    middle or right button, since macOS is supported. The existing right-drag zoom has the same problem.
  - **Three modes, chosen by a toggle** in the toolbar, or in the plotter's help if it fits there: rectangle (the
    default), lasso, and paint (today's radius brush).
  - **It combines with the selection by the Visualizer's chords**: bare drag replaces, Shift adds, Ctrl subtracts,
    Ctrl+Shift intersects.
  - The plotter's on-screen help exists because a cold user could do nothing in DearPyGui's plot without it.
- **Open, not to symmetrize naively: what Ctrl and Shift do across every clickable field.** The title's search button
  handles them differently from the links added 2026-12-02; the reasonable feature set has to be worked out first, so
  the same features can work on every clickable field.

- **First after the meeting (decided 2026-12-01): the histogram window resizable.** The figure re-rendered at the
  window's size, debounced, and the texture recreated; saving keeps the configured figure size. Bar captions are
  unreadable with many bars, author names and cluster themes alike, because their size follows the bar pitch in a
  fixed 8-inch figure.
- **Done 2026-12-02: the headings' keyword links search instead of select**, a quoted phrase finding what the link
  found (hyphens as spaces, a plural left off, `"long form (ABBR)"` either half). Still to do (the maintainer,
  2026-12-01): **the authors in a byline and the year before a title become links too**, a click searching for that
  one person (`@"A. Abuadala"`, the exact form) or that year (`~2010`) (decided 2026-11-30, `TODO.md`, under the
  abbreviation search): a click writes the keyword into the search bar, which then says what was clicked. Considered
  and set aside the same day: a header saying how the selection came about, since part of a selection can be painted
  by hand and has no description.
- **The whole-selection copy**: Ctrl-click (text) and Ctrl+Shift-click (Markdown) on the copy button copies every
  selected item, not only what the panel shows (decided 2026-11-30; `TODO.md`, the full report item).
- **Keywords for an author's group** (the maintainer, 2026-12-01: "so nice", and the GUI suggests to expect them,
  clusters and years having them). **In the importer** (decided 2026-12-01), so the author groups are found at
  import too, not only at load. The cost to plan for (the maintainer): a hundred or so prolific authors means
  possibly hours of GPU time for the LLM's themes. Open: whether that part is opt-in, with phrase keywords, which
  are cheap, as the default.
- **Choosing useful clusters is multiobjective** (the maintainer, 2026-12-02): in the AOKK kept-and-held map, #58
  has 74% purity with five records, while most high-purity clusters are large; purity ≥ 50% and ≥ 20 records
  picked out 11 useful clusters by hand. Proposed: a minimum size beside the purity cutoff, a cluster below
  either going to Misc (small, through the same relabelling); later perhaps a size–purity scatter of the clusters.
- **Tune the agglomeration cut at import from purity and size** (the maintainer, 2026-12-02): one merge tree on the
  high-dimensional embeddings, cut at many cluster counts, purity measured per cut, the cut chosen for a large
  share of large, pure clusters, before the language analysis. This is the open cluster-count sweep, with an
  objective. The objective's thresholds are ours, so measure it on every corpus first (an investigation), and
  wire it in only if they agree.
- **Table export, agreed 2026-12-02**: an every-title mode, chosen in the type selector (documents: every paper per
  group; spreadsheets: a row per paper); the importer keeps each record's DOI (or URL), and the datasets are
  re-imported; links in the export, plain DOI URLs as the interim.
- **An `author (focus)` mode, for 0.2.11 at an appropriate point** (decided 2026-12-01): the authors' counterpart
  of purity, filling the cell the groupings' grid leaves empty (identity / count / quality: cluster, size, purity;
  author (A–Z), author (papers), —). Focus is how concentrated an author's papers are on the map: a specialist in
  one or two clusters is focused, a generalist across the map is not; for instance the share of their papers in
  their commonest cluster, or the papers' spread in the embedding space, to choose between on the data.
  - **Also useful, and a different property** (the maintainer agreed): how independent an author's work is, such
    as the share of their papers as sole or first author. A number of its own, not purity's counterpart.
- **The author preparation costs 3.7 s at load on the ~12k-record corpus** (`search.prepare_authors`, since
  2026-12-01): profile it; caching repeated names is the obvious first try.
- **A byline's first author has no initials** (the maintainer, 2026-12-01): "Abuadala et al." leaves no way to
  tell, or search for, one Abuadala among several. The info panel's hover lists the full names for three or more
  authors; the plot tooltip has no hover. The cheap fix is the first author's initials always, "A. Abuadala et
  al."; whether every shown author gets them is to decide.
- **Open, not decided (the maintainer, 2026-12-01)**: name variants such as "Nan-Qi Ren" and "Nanqi Ren" are likely
  one person, and the author identity counts them as two. Whether to do anything about it is unsettled.
- **The trends window**, filed (`TODO.md`), probably one window with the keywords display; after the salient terms
  are seen in use. **Wanted for 0.2.12, not 0.2.11** (the maintainer, 2026-12-04): 0.2.11 has plenty of new
  features already, and a new window is a week or two of detail work, not an afternoon's.

## In progress: cluster keywords (2026-11-24)

`investigations/cluster-keywords/README.md` has the detail. Built today: `clusters_keyword_method = "hybrid"` (the
LLM's corpus-wide terms do not lead; an abbreviation counts as a repeat of its long form), the LLM's whole keyword
list kept in the dataset, hyphen and joined spellings folded, and keywords capitalized as the corpus does. The
maintainer has read the whole arXiv evidence comparison.

- **The new imports are done** (evening of 2026-11-24, all six corpora, LLM with evidence and hybrid).
- **Decided the same day**: the evidence is on by default; embedding terms by their sentences is rejected.
- **Built 2026-11-25**: a cluster shows **Themes** (the LLM's) and **Quoted** (the phrases; first called *Terms*) on two lines, in the
  info panel and the tooltip (the shortlist read's first finding: six terms cannot hold both); the LLM is asked for
  up to fifteen keywords; *test-time* compounds kept whole; `#7` in the search field finds cluster 7; the selection
  heading reads *68 clusters + Misc*.
- **In progress: the shortlist read**, `investigations/cluster-keywords/out/CORPUS-shortlist.md`; arXiv clusters 1
  and 7 read.
- **Done, evening of 2026-11-25: the re-import**, with the hyphen fix and the fifteen-keyword lists; the shortlists
  are made again from it.
- **Built 2026-11-26**: the extraction bundle (eight faults) and Themes putting shared terms last; the re-import
  waits on the maintainer's ping.
- **Then a document of the final keyword rules** (the maintainer, 2026-11-26: a lot of latent knowledge goes into
  them): each rule with the failure it prevents, from extraction to display. A reference document beside the code,
  `briefs/reference/cluster-keywords.md` (moved there 2026-11-27 from beside the module, describing how the rules
  are rather than what to build), linked from the module and from the Visualizer README. Reviewed 2026-11-27.
- **Still open**: the hybrid's ordering prompt (option 3), to be measured against tonight's import.

## Ready to pick up, no deadline

- **Matching the three reviews' study lists against the fulltext set** that arrived on 2026-11-17:
  `investigations/health-education-review/README.md`, *Open*. Also what the per-country table reads from.
- **Backend flavors for gufo and strata**, with a reasoning-effort setting and its selector in Librarian: built
  and tested on the local AI server. `TODO_DEFERRED.md`, the stock-take item.
- **Release 0.2.11 before the health-education paper comes out**, so that its methods can cite a released
  version (2026-11-19). No date yet; it follows the paper's schedule. The `release` skill has the process.
  - **What remains important for it** (the maintainer, 2026-11-25): **all-fields search**, with the full author
    list shown and searchable (`TODO.md`, *Author search* and *Fragment search across multiple fields*), and
    **colouring the map by year**. Also the README screenshots, retaken.
  - **Added 2026-11-27, for the health-education and AOKK studies**: a Themes mode for the word cloud and a
    printable histogram, both done the same day; the histogram's next steps are under *Next*.
- **All-fields search with one-line snippets** around each match and a toggle to the full abstract, designed
  2026-11-25: `TODO.md`, *Fragment search across multiple fields*. M.
- **Colouring the Visualizer's map by year: v0 done 2026-11-26.** Then v1 with per-year keywords, before 0.2.11
  is released. `briefs/visualizer-filter-by-date-and-recolour-brief.md`, *Decided: colouring by year*.
- **The year filter's two-handle range slider**, to replace the two fields later: a drawlist and custom code, as
  DPG has none. Same brief.
- **A light theme across the constellation**, with a roomier layout as an option, starting with a UI design
  session on the principles listed there: `TODO.md`, Cross-cutting. M or L.
- **Datasets of 100k records in the Visualizer**: level-of-detail rendering for the plot, on the model of
  Barnes–Hut chunking. `TODO.md`, the Visualizer's display section.
- **The pipeline figure's redraw**, for 0.2.12 or 0.2.13: `TODO.md`, the figure and screenshot sweep.

## Waiting on a decision

- **Aria's voice: how to measure from here.** Settled: two axes, and the absurd prompts kept with a setup turn.
  Open: ranking within a prompt against its cost in the rater's attention; the steganosaur and AGItater
  humour tests; whether to skip further judge tuning and go to step 4, the candidate card compared by hand.
  `investigations/aria-register/README.md`, *The fourth blind sample*.

## Waiting on others

- **The health-education methods description**: first draft done and reviewed on 2026-11-19
  (`investigations/health-education-review/METHODS-DRAFT.md`), with the run-to-run variation measured on the
  adopted prompt. Waiting on the coauthor for the two further exclusions, the reasons for the authors' own ten
  exclusions if the flowchart keeps the breakdown, and the word clouds. Two small fixes in the manuscript's
  Table 5 are noted in the study's README.
  - **Whether the maintainer has reviewed it is unclear** (2026-12-02): the maintainer will check after the meeting.
- **The AOKK study needs a methodology section too** (the maintainer, 2026-12-02), in the manner of the
  health-education one; the run's record is in `investigations/aokk-corpus-scope/README.md`.

- **The AOKK scoping review: year filtering is done (2026-11-20); next, clusters from the final keeps.**
  - **The clusters wait twice**: on the team's keep-sample ratings, which fix the final keeps, and on our design
    discussion of LLM grouping at about 2,000 records (`investigations/llm-thematic-grouping/README.md`, *Next*:
    the map's clusters as bins, a revision step over cluster summaries, batched allocation with reasons).
  - **With the final keeps**: comparing year-specific maps against the whole map filtered by year, for the
    trends. Both routes exist (`raven-siftbib --where 'year==2023'` per slice, or the live filter).
  - **2026-11-24: the keep sample is rated**, which unblocks rules v2; teachers as AI users are out; a table of the
    clusters is wanted for the article; and the number of clusters is open, perhaps to be swept.
  - **Done 2026-11-25: the run with the new rules** (`AOKK/scopebib-2026-11-25-rules-v3/`): of 3,765 records,
    2,588 removed, 495 to a person, 682 kept. Next, the team's: the hand check of `03a-CHECK-BY-HAND.xlsx`, which
    fixes the final keeps. `investigations/aokk-corpus-scope/README.md`, *The run of 2026-11-25*.
  - **Then, on the final keeps**: the cluster table export (a Visualizer feature, `TODO.md`; its hotkey needs the
    help card split) and the cluster-count sweep.
  `investigations/aokk-corpus-scope/README.md`, the meetings of 2026-11-19 and 2026-11-24, points to each.
