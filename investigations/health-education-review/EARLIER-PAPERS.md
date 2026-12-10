# What the biology and geography papers report about the method

Condensed from the two published papers, for writing the health-education study's methods section: what each
reports, so that the new section can cite instead of repeating. Read from the published PDFs on 2026-12-10.

- **Biology**: Jeronen, E., & Jeronen, J. (2026). *Education Sciences*, 16(2), 201.
  https://doi.org/10.3390/educsci16020201
- **Geography**: Jeronen, E., & Jeronen, J. (2026). *International Journal of Educational Studies*, 9(2), 1–71.
  https://doi.org/10.53935/2641-533x.v9i2.1156

## Shared by both, nearly word for word

Both papers' section 4, *Materials and Methods*, follows one template, and the current health-education manuscript
carries it too.

- **4. Materials and Methods**, opening: the focus of the study, and Figure 2, the steps of the data analysis. Biology
  adds *"The study is qualitative with some quantitative elements."*
- **4.1. Selection of (the) Materials**
  - The selection method of Àlvarez-Garcia et al. (2015); a systematic review in the sense of Green et al. (2011).
  - Scopus, documents published 1 January 2000 to 31 December 2024, with the case for Scopus (Donthu et al., 2020).
  - The keyword areas, and a hierarchical search strategy from one term up to Boolean combinations. Search dates:
    biology 6 April – 9 May 2025, geography 4–18 May 2025.
  - The selection criteria (a)–(f): language, period, scope, educational levels, types of studies, quality.
  - The flowchart (Figure 3), aligned with Yli-Panula et al. (2020; biology also cites 2018 and 2020a, b).
    Identification by "article title, abstract, and keywords" without limiting document type; screening to articles,
    book chapters and books "with sufficient pertinence or adequate interdisciplinary coherence".
    - Biology: 1683 → 175, duplicates removed → 165 (119 articles, 45 chapters, 1 book).
    - Geography: 1014 → 127 (107 articles, 18 chapters, 2 books). No deduplication step mentioned.
  - Why mixed source types were kept: the most comprehensive picture.
- **4.2. Analysis Methods**: two phases, bibliometric then qualitative content analysis; the clusters describe the
  research topics, and the content analysis looks for ideas for developing the subject's teaching.
- **4.2.2. Content Analysis** (the coauthor's, listed for completeness): why content analysis follows the bibliometric
  step; the studies rejected on manual checking, and the per-country table; Elo & Kyngäs (2008), deductive and
  inductive; researcher triangulation and consensus instead of inter-rater reliability (Saal et al., 1980); ethics
  under the TENK guidelines.

## Bibliometric analysis (4.2.1): where the two differ

**Biology is the full account**, and the one to cite for the technical details.

- **Why AI-assisted**: scalability, since the literature has grown past what an unassisted person can follow, and
  *agile reviews*, on-demand reviews of a topic. In the near term such tools need validating, which is why this
  study pairs AI clustering with manual analysis.
- **Raven-visualizer** (cited as J. Jeronen, 2024), open source; the result is a two-dimensional semantic map, shown
  as Figure 4; a word cloud, Figure 5.
- **The automatic clustering** found six clusters and eight outliers. Each cluster was then analysed by hand from
  titles and abstracts into *item topics*. Studies that did not fit their cluster are marked as outliers, often from
  fields outside the subject, there because the search engine returned them. The outliers were excluded from the
  content analysis, each with its reason given in the text.
- **Overlaps**: the software places each study in one cluster at most; two studies were added by hand to a second
  cluster (167 placements for 165 studies).
- **Appendix B, *Technical Details of Automatic Bibliometric Clustering***, is the part the newer papers point to:
  - BibTeX (Patashnik & Lamport, 1985) holding authors, year, title and abstract.
  - Embedding with Snowflake-arctic-embed-l (Merrick et al., 2024; Snowflake, 2024): 335M parameters, 1024
    dimensions, normalized to the unit hypersphere, cosine similarity (Figure A1).
  - HDBSCAN (McInnes & Healy, 2017) in the high-dimensional space; representative points; t-SNE (van der Maaten &
    Hinton, 2008) fitted on them, applied to all; HDBSCAN again in 2D for the final clusters (Figure A2). The map
    distorts, as a map of the Earth does.
  - Exact parameters and versions: scikit-learn 1.6.1, OpenTSNE 1.0.2, seed 42, Raven 0.2.4,
    `raven/visualizer/importer.py`.
  - The word cloud: words split out, stopworded, lowercased, lemmatized with spaCy 3.8.5 (`en_core_web_sm`;
    Montani et al., 2023), counted, drawn by the `wordcloud` package 1.9.4.

**Geography** is short and cites biology for the details ("For a detailed explanation of the analysis process, see
E. Jeronen and J. Jeronen (2026)"), with one exception:

- **Cluster keywords by an LLM**: the titles of each cluster's studies given to a locally run LLM, Qwen3-30B-A3B
  quantized to 4 bits (one 24 GB GPU), asked for up to six keywords, used in the manual naming of the clusters. Said to
  be clearly more accurate than biology's classical NLP keywords, and able to supply a common term the studies
  themselves do not use.
- **Result**: seven clusters and 13 outliers, named by manual content analysis (Table 5); the outliers' reasons in the
  text, as in biology.
- **The word cloud** described in a sentence (stopwords, lowercasing, spaCy), Figure 5.

## What the health-education study changes, against that

From `METHODS-DRAFT.md` beside this file.

- The screening is LLM-assisted, with the authors deciding; neither earlier paper describes its screening beyond the
  flowchart's numbers.
- Deduplication and abstract completion by Raven's tools.
- Grouping into themes by an LLM over the whole set in one prompt, replacing embeddings, HDBSCAN and t-SNE. So there
  is no semantic map, no outliers from clustering, and no cluster keyword step: the LLM names the themes. The
  Visualizer still draws a map, but a constructed one: one circle per theme with its studies around the perimeter
  (`raven/visualizer/llmclustering.py`, `layout`), so nearness on it means shared theme and nothing finer.
- Run-to-run variation measured and reported.
- The exclusions after the grouping are made on reading the full texts, as the earlier papers' outliers were, but
  they are not marked inside the clusters.
