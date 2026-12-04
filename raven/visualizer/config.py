"""Configuration for raven-visualizer."""

import logging
logger = logging.getLogger(__name__)

import textwrap

from unpythonic.env import env

from .. import config as global_config
from .. import configoverrides
from ..common.text import stopwords

import dearpygui.dearpygui as dpg

# --------------------------------------------------------------------------------
# Per-user data

visualizer_userdata_dir = global_config.toplevel_userdata_dir / "visualizer"
state_file = visualizer_userdata_dir / "state.json"  # GUI choices kept between sessions; see `savedstate`

# --------------------------------------------------------------------------------
# Compute devices
#
# Configured in `raven.client.config.devices`. The importer reaches its embedder, its spaCy pipeline
# and its dehyphenator through `raven.client.mayberemote`, so what those records parameterize is the
# *client-side local fallback* used when Raven-server is not reachable — a client concern rather than
# this app's, and one `papers.pdf2bib` and `tools.dehyphenate` share.

# --------------------------------------------------------------------------------
# BiBTeX import config

# AI model that produces the high-dimensional semantic vectors, for visualization in `raven-visualizer`.
# Available on HuggingFace. Auto-downloaded on first use.
#
# NOTE: Raven uses embedding models in three places, and they don't have to be the same.
#  - Raven-librarian: RAG backend
#  - Raven-visualizer: producing the semantic map (this setting)
#  - Raven-server: served by the `embeddings` module
#
embedding_model = "Snowflake/snowflake-arctic-embed-l"
# embedding_model = "Snowflake/snowflake-arctic-embed-m"
# embedding_model = "sentence-transformers/all-mpnet-base-v2"

# Dimension reduction method for hiD -> 2D conversion, used for generating the semantic map.
#
# vis_method = "umap"  # best quality, slow
vis_method = "tsne"  # good quality, fast (recommended)

# How to find the clusters the map shows. One of:
#
#     "hdbscan_2d":    HDBSCAN on the 2D map, after dimension reduction. The original method.
#
#     "agglomerative": agglomerative clustering (average linkage, cosine) of the high-dimensional
#                      embeddings, centered first, with the tree cut at `clustering_n_clusters` and
#                      clusters smaller than `clustering_min_cluster_size` shown as outliers. For a
#                      small corpus the cut is lowered so that clusters hold at least
#                      `clustering_min_mean_cluster_size` records on average.
#                      Places more of the corpus in clusters. The 2D map still positions the points,
#                      so a cluster can look scattered on it. Measured in
#                      `investigations/highdim-clustering/`.
#
#     "llm":           for a small corpus: one LLM call groups every record into themes by what it
#                      is about, and the themes make both the clusters, named, and the map, one
#                      circle per theme. Every title and abstract goes into one prompt, so a corpus
#                      that does not fit in the model's context window is refused before asking;
#                      use "agglomerative" for one that size. Needs an LLM backend
#                      (`raven.librarian.config`); without one, a run that may go on without it
#                      clusters agglomeratively. What the collection is for can be told to the
#                      model per import: `raven-importer --aim`, or the importer window's aim field.
#
clustering_method = "hdbscan_2d"
# clustering_method = "agglomerative"
# clustering_method = "llm"
clustering_n_clusters = 100  # "agglomerative"
clustering_min_cluster_size = 5  # "agglomerative"
clustering_min_mean_cluster_size = 10  # "agglomerative"

# Whether to detect keywords, for visualizing per-cluster topics.
#
# Keyword extraction is somewhat expensive (requires NLP), so this can be disabled.
# It's useful when browsing the semantic map, so we recommend keeping it enabled.
#
extract_keywords = True
# extract_keywords = False

# Which method to use to decide keywords for clusters.
#
# These keywords will be shown in Visualizer, in the info panel header for each cluster,
# as well as in the mouseover tooltip in the semantic map.
#
# One of:
#
#     "phrases":     Extract the noun phrases of each cluster's titles and abstracts, and pick the ones
#                    that say what the cluster is about and how it stands out from the others: its most
#                    telling phrase, then phrases ranked both by how particular they are to the cluster
#                    and by how close their meaning is to the cluster's (see `raven.common.keyphrases`).
#                    Abbreviations are merged with their long forms.
#
#                    Fast, deterministic, needs no LLM backend. Also what "llm" falls back to when no
#                    backend answers.
#
#     "llm":         Send the title/abstract pairs for each cluster (one cluster at a time)
#                    to a language model, and ask it what it thinks are the common themes
#                    between the items in the cluster.
#
#                    Slow, can abstract where "phrases" can only quote, requires an LLM backend.
#
#                    This uses the LLM backend from Librarian's configuration (see `raven.librarian.config`),
#                    but not its AI character: the task is put to the model directly.
#
#     "hybrid":      Both: the LLM's first few keywords, which name the cluster's theme, then the phrases that
#                    add something new to them, which quote what the cluster's items actually say.
#
#                    As slow as "llm", and with the same requirements. Falls back to "phrases" in the same way.
#
clusters_keyword_method = "phrases"
# clusters_keyword_method = "llm"
# clusters_keyword_method = "hybrid"

# For "hybrid": how many of the LLM's keywords lead each cluster's label, before the phrases.
clusters_keyword_hybrid_llm_count = 2

# For "phrases" and "hybrid": how many of each cluster's phrases to keep in the dataset, best first, each with the
# share of the cluster's records containing it. The label shows the first few; the rest are there to look further.
clusters_keyword_list_length = 30

# For "phrases" and "hybrid": how many of a cluster's most particular phrases the label's tail is chosen from.
clusters_keyword_pool = 30

# For "phrases" and "hybrid": a label's first phrase says what the cluster is about, and the rest how it differs
# from the other clusters. A phrase found in at least this share of the clusters (and in no fewer than five, where
# there are five) cannot say how one differs, so it is never among the rest; it can still come first.
clusters_keyword_umbrella_fraction = 0.1

# For the LLM's themes: a theme found in at least this share of the clusters (and in two, at least) is shared, and only
# a cluster's first two shared themes keep their place; the rest go after the cluster's own, past the cut on screen.
clusters_keyword_shared_fraction = 0.05

# How many keywords a cluster's Themes line and Quoted line each show, in the info panel and the tooltip.
clusters_keyword_shown = 6

# Keywords for each year as well as for each cluster, with the same method, for colouring the map by year.
year_keywords = True

# For the years' keywords: as `clusters_keyword_umbrella_fraction` and `clusters_keyword_shared_fraction`. Adjacent
# years share most of what they are about, where clusters split it, so a theme says less about a year only once far
# more of the years have it.
# Chosen from three settings read on arXiv's years (`investigations/cluster-keywords/compare_year_thresholds.py`).
years_keyword_umbrella_fraction = 0.3
years_keyword_shared_fraction = 0.15

# As `clusters_keyword_shown`, for a year: twice as many.
years_keyword_shown = 12

# A year's Quoted line shows its most characteristic phrases, those its records use more than the other years' do
# (`raven.common.keyphrases.salient_terms`), as many as reach this z-score: 1.96 is the conventional 95 %. A year with
# too few records for any phrase to reach it shows none.
years_salient_z_min = 1.96

# Colouring by author: the most prolific authors, counting every author of a record, get a colour each, at most this
# many of them, and none on fewer records than the minimum; every other record is in Others. A record by two of them
# goes to the more prolific. Read when a dataset is opened.
prolific_authors_max = 100
prolific_authors_min_papers = 2

# For "phrases" and "hybrid": an abbreviation is shown as written ("ChatGPT") when at least this share of the
# records using it leave it unexplained, the corpus's readers evidently knowing it; otherwise spelled out, with the
# abbreviation after it ("FWP" becomes "fast weight programmer (FWP)").
clusters_keyword_short_form_share = 0.5

# For "llm" and "hybrid": the prompt asking the LLM for a cluster's keywords. It asks for up to fifteen: the label
# shows six, the dataset keeps them all, and a model asked for more does not pad but adds its most specific ones,
# general terms coming first (`briefs/visualizer-keyword-pools-brief.md`, measured on five corpora).
clusters_llm_keyword_extraction_prompt = textwrap.dedent("""
    **Instructions**

    Look at the titles (and abstracts where available) provided below, after these instructions.

    All of these items belong to a single cluster of a larger dataset, as grouped by an automatic
    clustering algorithm. Although the algorithm occasionally makes a mistake, at least almost all
    of the items should share a common theme, or possibly several common themes.

    Please identify the common theme(s), and suggest up to fifteen keywords accordingly.

    The keywords can be any nouns, noun phrases, or proper names that you think describe this set of items.
    The keywords will be shown in a visualizer app, to show the cluster topics to the user.

    The set of items to be analyzed is below, and the format of your answer is described after them.
""").strip()

# For "llm" and "hybrid": the format of the answer, which ends the prompt, after the items and the evidence.
clusters_llm_keyword_format_prompt = textwrap.dedent("""
    **Format of your answer**

    As your response, after you are done thinking, write only a comma-separated list of keywords, on one line.

    IMPORTANT: The result will be read by a computer program, so it needs to be in a standard format.

    Use only commas as separators (do NOT use the word "and"), and no bullets, headings or other formatting.

    If you find just one common theme, that is fine. In that case, write just that one keyword (no commas).

    If you cannot discern a common theme, that is also fine. In that case, as your response,
    after you are done thinking, write ONLY the exact string "keyword extraction failed"
    (without the quotes), so that the program can detect this case.
""").strip()

# For "llm" and "hybrid": after a cluster's items, also give the model the phrases the "phrases" method finds over
# all of the cluster's items, each with the share of the items containing it, as evidence. The items sent are a
# sample when the cluster is big; the phrases count every item. It grounds the model's keywords in the corpus
# without making it copy the phrases.
clusters_llm_keyword_evidence = True

# For "llm" and "hybrid", with the evidence on: what precedes the phrases. `{n}` is the number of items in the
# cluster.
clusters_llm_keyword_evidence_prompt = textwrap.dedent("""
    **Evidence from the whole cluster**

    The items above may be only a sample of the cluster. Below are noun phrases found automatically in all
    {n} items of the cluster, each with the share of the items whose title or abstract contains it, the most
    telling first. They were picked by a statistical method that cannot abstract: it quotes the texts, so a
    phrase may be too narrow, too generic, or one of several wordings of the same idea.

    Treat them as data about what the whole cluster contains, beside the items shown. They are not
    suggested keywords: choose the keywords by your own judgement of the cluster's themes.
""").strip()

# For the years' keywords (`year_keywords`), with "llm" and "hybrid": as the clusters' prompts, for the records of one
# year rather than of one cluster. The answer's format is the clusters' (`clusters_llm_keyword_format_prompt`). The
# model sees one year at a time, so the prompt asks for no comparison; what sets a year apart from the others is
# decided afterwards, from every year's keywords (`years_keyword_umbrella_fraction`, `years_keyword_shared_fraction`).
years_llm_keyword_extraction_prompt = textwrap.dedent("""
    **Instructions**

    Look at the titles (and abstracts where available) provided below, after these instructions.

    All of these items are from a larger collection, and all of them are from the same year. They may span
    several topics.

    Please identify the main theme(s) of this year's items, and suggest up to fifteen keywords accordingly.

    The keywords can be any nouns, noun phrases, or proper names that you think describe this set of items.
    The keywords will be shown in a visualizer app, to show the topics of each year to the user.

    The set of items to be analyzed is below, and the format of your answer is described after them.
""").strip()

years_llm_keyword_evidence_prompt = textwrap.dedent("""
    **Evidence from the whole year**

    The items above may be only a sample of the year. Below are noun phrases found automatically in all
    {n} items of the year, each with the share of the items whose title or abstract contains it, the most
    telling first. They were picked by a statistical method that cannot abstract: it quotes the texts, so a
    phrase may be too narrow, too generic, or one of several wordings of the same idea.

    Treat them as data about what the whole year contains, beside the items shown. They are not
    suggested keywords: choose the keywords by your own judgement of the year's themes.
""").strip()

# Each cluster is keyworded on its own, with nothing tying the runs together, so one concept can come back
# spelled several ways across clusters -- an acronym here, its expansion there, a capital letter elsewhere.
# Two clusters that share a concept then look no more alike than two that merely spell one alike, which is
# most of what a reader uses the keywords for. This second pass folds the variants together.
#
# It is asked for a mapping rather than for a rewritten keyword list, because a mapping can be checked: the
# program keeps only those entries whose replacement is itself one of the keywords the first pass produced,
# so a model that invents a term cannot introduce it. See `_canonicalize_cluster_keywords`.
clusters_llm_keyword_canonicalization_prompt = textwrap.dedent("""
    **Instructions**

    Below is a list of keywords, extracted from the clusters of a document dataset. Each cluster was
    processed separately, so the same concept may appear several times under different spellings:
    an acronym and its expansion ("LLM" and "Large Language Models"), a difference in capitalization,
    or a singular and a plural.

    Please identify the groups of keywords that mean the same thing, and choose one spelling from each
    group to represent it. Choose the spelling that reads best to a human; prefer the expanded form over
    an acronym.

    As your response, after you are done thinking, write one line per keyword that should be replaced,
    in the format:

        original keyword -> replacement keyword

    Write a line only for keywords that need replacing. If a keyword is already the best spelling of its
    group, or belongs to no group, leave it out entirely.

    IMPORTANT: The result will be read by a computer program, so it needs to be in a standard format.

    Use " -> " (space, hyphen, greater-than, space) as the separator, and write nothing else on the line.

    Both the original and the replacement MUST be copied exactly from the list below. Do not invent
    new terms, do not rephrase, and do not merge keywords that describe genuinely different things.

    If no keywords need replacing, that is fine. In that case, as your response, after you are done
    thinking, write ONLY the exact string "no changes needed" (without the quotes).

    The list of keywords is below.
""").strip()

# NLP model for spaCy, used in keyword extraction.
#
# NOTE: Raven uses spaCy models in three places, and they don't have to be the same.
#  - Raven-visualizer: keyword extraction (this setting)
#  - Raven-librarian: tokenization for keyword search
#  - Raven-server: served by the `nlp` module
#
# Auto-downloaded on first use. Uses's spaCy's own auto-download mechanism. See https://spacy.io/models
#
spacy_model = "en_core_web_sm"  # Small pipeline; fast, runs fine on CPU, but can also benefit from GPU acceleration.
# spacy_model = "en_core_web_trf"  # Transformer-based pipeline; more accurate, slower, requires GPU, takes lots of VRAM.

# Dehyphenate abstracts?
#
# This can fix PDF text bro-ken by hyp-he-na-tion, but may also cause paragraphs to run together
# (in those abstracts that have multiple paragraphs).
dehyphenate = True

# The model is `raven.client.config.dehyphenation_model` — shared with `papers.pdf2bib` and
# `tools.dehyphenate`, which want the same one.

# Summarize abstracts using an LLM? Requires an LLM backend to be available.
# Uses the LLM settings from Librarian's configuration (see `raven.librarian.config`).
summarize = False

summarize_llm_prompt = textwrap.dedent("""
    **Instructions**

    You are given the title and abstract of a scientific publication, provided below after these instructions.

    Your task is to write a concise summary of the abstract in 1 to 3 sentences. The summary should
    capture the main contribution and key findings of the paper.

    IMPORTANT: The result will be read by a computer program, so it needs to be in a standard format.

    Rules:
    - Write plain text only. Do NOT use any markup, bullet points, or formatting.
    - Do NOT include any preamble, introduction, or commentary. Start directly with the summary.
    - Do NOT start with phrases like "This paper" or "The authors". Start with the actual content.
    - If the abstract is very short (one or two sentences), return it as-is.
    - If no abstract is provided, write ONLY the exact string "summarization failed" (without the quotes).

    The publication to summarize is below.
""").strip()

# --------------------------------------------------------------------------------
# Stopword list for importer

# The word lists live in `raven.common.text.stopwords`, where the papers tools' title check reads them
# too, so that a content word means one thing across the pipeline. This is the stopword set
# `raven.visualizer.importer` uses during keyword detection.
custom_stopwords = set(stopwords.academic_stopwords)

# --------------------------------------------------------------------------------
# Raven-visualizer GUI

# For `word_cloud_colormap` below, see colormaps provided by Matplotlib:
#     https://matplotlib.org/stable/gallery/color/colormap_reference.html

# For `plotter_colormap` below, see colormaps provided by DPG:
#     https://dearpygui.readthedocs.io/en/latest/_modules/dearpygui/dearpygui.html?highlight=mvPlotColormap#
#
# From section "Constants":
#     mvPlotColormap_Default=internal_dpg.mvPlotColormap_Default
#     mvPlotColormap_Deep=internal_dpg.mvPlotColormap_Deep
#     mvPlotColormap_Dark=internal_dpg.mvPlotColormap_Dark
#     mvPlotColormap_Pastel=internal_dpg.mvPlotColormap_Pastel
#     mvPlotColormap_Paired=internal_dpg.mvPlotColormap_Paired
#     mvPlotColormap_Viridis=internal_dpg.mvPlotColormap_Viridis
#     mvPlotColormap_Plasma=internal_dpg.mvPlotColormap_Plasma
#     mvPlotColormap_Hot=internal_dpg.mvPlotColormap_Hot
#     mvPlotColormap_Cool=internal_dpg.mvPlotColormap_Cool
#     mvPlotColormap_Pink=internal_dpg.mvPlotColormap_Pink
#     mvPlotColormap_Jet=internal_dpg.mvPlotColormap_Jet
#     mvPlotColormap_Twilight=internal_dpg.mvPlotColormap_Twilight
#     mvPlotColormap_RdBu=internal_dpg.mvPlotColormap_RdBu
#     mvPlotColormap_BrBG=internal_dpg.mvPlotColormap_BrBG
#     mvPlotColormap_PiYG=internal_dpg.mvPlotColormap_PiYG
#     mvPlotColormap_Spectral=internal_dpg.mvPlotColormap_Spectral
#     mvPlotColormap_Greys=internal_dpg.mvPlotColormap_Greys


# TODO: Section this into subnamespaces?
gui_config = env(  # ----------------------------------------
                 # GUI element sizes, in pixels.
                 main_window_w=global_config.GUI_MAIN_WINDOW_W, main_window_h=global_config.GUI_MAIN_WINDOW_H,
                 help_window_w=global_config.GUI_HELP_WINDOW_W, help_window_h=global_config.GUI_HELP_WINDOW_H,
                 importer_w=600,
                 info_panel_w=600,
                 info_panel_header_h=40,  # The title section and the navigation controls section both have this height.
                 title_wrap_w=486,  # Note there will be the keyboard mark's dot and two columns of buttons to the left of each item title.
                 main_text_wrap_w=540,  # For wrapping the abstract.
                 info_panel_reserved_h=230,  # In the left part of the app window, how much vertical space to leave to GUI elements *other than* the item info content area.
                 toolbar_inner_w=36,  # Width of the content area of the "Tools" toolbar.
                 toolbar_separator_h=12,  # Height of a section separator spacer in the toolbar.
                 toolbutton_w=30,  # Width of a toolbutton in the "Tools" toolbar.
                 window_toolbar_separator_w=12,  # Width of the separator after the save controls in the word cloud's and the histogram's toolbars.
                 window_toolbar_row_h=22,  # Height of a row in those toolbars, i.e. how tall the separator's line is drawn.
                 toolbutton_indent=None,  # The default `None` means "centered" (the value is then computed and stored while setting up the GUI).
                 info_panel_button_w=26,  # Width of the inline buttons in the info panel. Same width as a DPG arrow button so all buttons align properly.
                 annotation_tooltip_w=800,  # Just the width; height is automatic depending on content.
                 font_size=20,  # Also in pixels.
                 # ----------------------------------------
                 # Figures: the word cloud and the histogram
                 #
                 # Their background, on screen and as saved: a Matplotlib colour, such as a name ("white") or a hex
                 # string. The default is the app's own background, (37, 37, 38); for a figure to print, "white".
                 figure_background_color="#252526",
                 # The histogram's text and axes on a dark background, the app's own text gray; on a light one, black.
                 figure_text_color_on_dark="#b4b4b4",
                 # ----------------------------------------
                 # Word cloud
                 #
                 word_cloud_colormap="viridis",  # Matplotlib colormap (name as string)
                 # The side of the square a cloud is laid out in, in pixels; it is then drawn at any size from that layout.
                 # Larger fits more words, up to the 1000 the cloud draws at most, on a large selection; the layout's time
                 # grows faster than its area, a few seconds at 1024 on a large selection.
                 word_cloud_layout_size=1024,
                 word_cloud_max_phrases=300,  # phrase mode: at most this many phrases (words mode draws up to 1000 words)
                 # ----------------------------------------
                 # Histogram (records per cluster or per year, for print)
                 #
                 histogram_figure_size=(8.0, 5.0),  # inches, as saved; the window shows the same figure
                 histogram_display_dpi=120,  # the window's image: 8 x 3.5 inches at this is 960 x 420 pixels
                 histogram_save_dpi=300,  # for a saved PNG; PDF and SVG are vector
                 histogram_tallest_labelled=2,  # with "Tallest" on, label this many of the tallest bars with their counts
                 # ----------------------------------------
                 # Plotter
                 #
                 # default colors
                 plotter_background_color=(37, 37, 38),  # measured from DPG default theme using GIMP
                 plotter_grid_color=(60, 60, 64),  # measured from DPG default theme using GIMP, from the major tick grid
                 #
                 # # light colors
                 # plotter_background_color=(255, 255, 255),
                 # plotter_grid_color=(255, 128, 64),
                 #
                 plotter_colormap=dpg.mvPlotColormap_Viridis,  # DPG colormap (one of the `dpg.mvPlotColormap_*` constants)
                 # The part of the colormap the colours are taken from, as `(first, last)` in [0, 1], by whether the
                 # background they are drawn on is dark or light: the plot's, `plotter_background_color`, and the word
                 # cloud's and the histogram's, `figure_background_color`. Each end of the colormap is lost against a
                 # background near its own lightness. Assumes a colormap that runs from dark to light, as perceptually
                 # uniform ones such as viridis do; one that runs the other way wants the two ranges mirrored.
                 #
                 # The dark bound was chosen by eye, from bounds compared side by side on the plot. The light one
                 # mirrors it: viridis at 0.85 has about the contrast against white (1.7) that it has at 0.2 against
                 # the plot's dark grey (1.74), and looks right on a white histogram. Both are well short of WCAG's
                 # 3:1 for graphical objects, which would need about 0.4 on dark and 0.6 on light, giving up 40% of
                 # the colormap: too much of the range, for an end that shows well enough in practice.
                 colormap_ranges={"dark": (0.2, 1.0), "light": (0.0, 0.85)},
                 plotter_search_results_highlight_color=(255, 96, 96),  # Raven default red
                 plotter_selection_highlight_color=(96, 255, 255),  # Raven default cyan
                 # ----------------------------------------
                 # Animations
                 n_many_searchresults=200,  # Number of data points to reach minimum per-datapoint glow highlight brightness for search results.
                 n_many_selection=30,  # Number of data points to reach minimum per-datapoint glow highlight brightness for selection.
                 glow_cycle_duration=2.0,  # seconds, for glow animations.
                 acknowledgment_duration=1.0,  # seconds, for button flashes upon clicking/hotkey.
                 scroll_ends_here_duration=0.5,  # seconds, for scrolling-past-end animation fadeout.
                 info_panel_wait_duration=0.25,  # seconds of quiet before the info panel rebuilds after a burst of input: typing a search, repeated undo
                 smooth_scrolling=True,  # whether to animate scrolling (all info panel scrolling, except scrollbar and mouse wheel, which are handled internally by DPG)
                 smooth_scrolling_step_parameter=0.8,  # Essentially, a nondimensional rate in the half-open interval (0, 1]; see math comment after `raven.common.gui.animation.SmoothScrolling`.
                 # ----------------------------------------
                 # Mouse
                 selection_brush_radius_pixels=10,
                 zoom_factor=1.2,  # per click of the plotter's zoom buttons, or press of Numpad + / -; zooming out divides by it
                 drag_select_click_threshold_pixels=4,
                 drag_select_info_panel_wait_duration=0.5,  # seconds the mouse must rest during a drag-select before the info panel rebuilds; see `info_panel_wait_duration`  # a press that moves less than this before release is a click, picking under the brush
                 datapoints_at_mouse_max_neighbors=100,  # affects performance
                 # ----------------------------------------
                 # Max numbers of dynamic stuff to put into GUI.
                 # Approximate; we always show at least one item per cluster.
                 max_titles_in_tooltip=10,
                 max_items_in_info_panel=100).finalize()  # settings may be changed, but a name not declared here is a typo, not a new setting


# Machine-local overrides (`~/.config/raven/overrides.json`); applied last, so they can name anything above.
configoverrides.apply(__name__, globals())
