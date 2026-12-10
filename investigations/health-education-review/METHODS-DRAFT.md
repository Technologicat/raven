# The health-education review: a description of the methods, for the manuscript

*A free-form account of how the data was processed, from the search to the seven themes, for the authors to write
the manuscript's methods section from. It is not the section itself. It says what was done, with the numbers, in
an order that follows the flowchart. Wording, length and what to leave out are the authors' call. Started
2026-11-19 from the processing record in `README.md` beside it, which holds the provenance of every figure here.*

*Places where the record runs out and the authors know the answer are marked **[Question]**.*

*The closer examination excluded 10 of the 40, leaving 30 (the counts reported 2026-12-08), in two steps: 6 out of
scope, 40 → 34, then 4 with no accessible full text, 34 → 30. Which ten, derived on 2026-12-10 and confirmed by the
coauthor the same day:*

- *The 4 without an accessible full text, marked in red in the content-analysis sheets: Cooke et al. (2011), McNeil
  et al. (2015), Øvrebø (2015), Taylor et al. (2012).*
- *The 6 out of scope: the studies in the manuscript's Table 8 (the 40) that are missing from the content-analysis
  sheets (34 studies): Consorte-McCrea et al. (2018), Lee et al. (2004), Bloyd Null et al. (2023), Dinis et al.
  (2022), Gupta et al. (2022), Mikhailovich & Arabena (2005).*
- *Per theme, the 40 → 30 is #0 8 → 6, #1 9 → 9, #2 7 → 4, #3 5 → 3, #4 6 → 4, #5 2 → 1, #6 3 → 3.*

## Relation to the earlier studies

This study extends two earlier reviews by the same authors, on sustainability education in biology and in geography
at primary and secondary schools and in teacher education:

- Jeronen, E., & Jeronen, J. (2026). Bibliometric and content analysis of sustainable education in biology for
  promoting sustainability at primary and secondary schools and in teacher education. *Education Sciences*, 16(2),
  201. https://doi.org/10.3390/educsci16020201
- Jeronen, E., & Jeronen, J. (2026). Bibliometric and content analysis of sustainability education in geography for
  promoting sustainable development at primary and secondary schools and in teacher education. *International
  Journal of Educational Studies*, 9(2), 1–71. https://doi.org/10.53935/2641-533x.v9i2.1156

The method has been updated since:

- **The records are processed by machine.** In the earlier studies the search results were processed by hand,
  deduplication included; here Raven's tools deduplicate the records and complete truncated abstracts from Crossref.
- **The screening is done by an LLM**, with the authors reviewing it.
- **The studies are grouped into themes by an LLM**, in place of the earlier grouping by text embeddings, in which
  studies similar in meaning group together.

Details of the method that the earlier papers describe and that are unchanged are cited from them rather than
repeated.

(Both references checked against Crossref, 2026-12-08.)

## Overview

Processing ran in six steps:

1. The records were retrieved from Scopus.
2. Two technical steps prepared them: deduplication, and completing truncated abstracts from Crossref.
3. They were screened for relevance with a large language model (LLM) against a written definition of the review's
   scope. Every borderline case went to the authors, and the authors' decisions were final.
4. The 40 included studies were grouped into themes by the LLM, both with and without the review's aim given to the
   model. The authors compared the two, and used the grouping made with the aim.
5. The authors checked that grouping against every abstract and adopted it unchanged.
6. On closer examination, the authors excluded 10 of the 40: 6 that were not about health education in primary or
   secondary schools or in teacher education, and 4 whose full text was not accessible. The final set is 30
   studies. The themes, formed before these exclusions, were kept.

All of the LLM work was done locally, on the research group's own hardware: no record was sent to an external
service. The software was the open-source Raven toolkit (<https://github.com/Technologicat/raven>), version
0.2.11, running the model Qwen 3.8 27B, quantized to 4 bits (the `q4_k_xl` GGUF build), served by
LM Studio.

## Numbers for the flowchart

| Stage | Records |
|---|---|
| Identified in Scopus | 118 |
| Duplicates removed | 1 |
| Screened (titles and abstracts) | 117 (95 articles, 20 book chapters, 2 books) |
| Excluded at screening | 77 |
| Included, and grouped into themes | 40 |
| Excluded on closer examination | 10 (6 not about health education in primary, secondary or teacher education; 4 with no accessible full text) |
| Final set | 30 |

How the 77 exclusions break down between the LLM and the authors is in *Screening* below. The flowchart could show
it as one box or as two.

The raw export held 119 entries. One was an empty record template, included by accident and removed before
processing; by the authors' decision (2026-11-17) it is not reported, so the flowchart starts at 118.

## Search

As the manuscript already describes it: Scopus, documents published 2000–2024, in English, searched between 18 May
and 13 June 2025, with a hierarchical keyword strategy running from single terms up to Boolean combinations.

## How the process differs from PRISMA

The flowchart borrows PRISMA's shape, and the process follows PRISMA's order: screening on titles and abstracts, then
the full texts, retrieved once screening was complete. It differs in two ways:

- **Screening was done in two layers: first by an LLM, against a written definition of scope, then by the authors**,
  who reviewed its proposals, read every record it was unsure of or that contradicted their own earlier decisions,
  and had the final say. PRISMA assumes that screening is a basic mechanical filter,
  which is what was feasible when PRISMA 2020 was written.
- **The screening criteria were not fixed in advance.** The definition of scope was written from the authors' first
  two passes by hand and refined over four trial runs. So the approach is exploratory rather than confirmatory.

**Screening used titles and abstracts only.** Every full text available was then retrieved and examined by hand, and
those decisions are the only ones made against a full text: 6 studies excluded as out of scope, and 4 whose full text
could not be obtained.

The group's ongoing AOKK review, made with the same tools (discussed 2026-11-19), differs from this one here: there,
screening and eligibility were one step, with full texts read as needed during screening.

## Preparing the records

**Deduplication.** One paper had been exported twice. It was merged with Raven's deduplication tool, which matches
records on DOI and on normalized title, leaving 117.

**Completing abstracts.** Some databases export a truncated abstract. Each record with a DOI was compared against
Crossref's copy of the abstract, and an abstract was completed from Crossref only where the record's text was a
prefix of Crossref's. That completed two abstracts. Afterwards all 117 records had an abstract.

## Screening

**The definition of scope.** The scope was written down before screening: *studies on sustainability, sustainable
development and education for sustainable development (ESD) in health education*. It came with notes on what
belongs, and with six grounds for exclusion:

1. Not about health education.
2. Sustainability not framed by sustainable development or the Sustainable Development Goals (SDGs).
3. Education for health professionals.
4. Preschool or early-childhood education.
5. Not education at an educational institution.
6. Not about education at all.

The grounds were derived from the authors' own first two passes over the records by hand (28 and 29 October 2026).
Four trial runs of the screening on the same records (28–29 October) were used to refine the wording before the run
reported here (2 November 2026).

**The screening procedure.** Three stages, each asked of the LLM, with a person deciding wherever the stages did not
agree or were unsure:

- **The judge** read every record and answered, for each ground, whether that ground positively applies, with a
  confidence level. It read the title and venue first, and the abstract for any record the title could not settle.
  A record was proposed for exclusion only when a ground applied with high confidence, or with medium confidence
  after reading the abstract. Any weaker finding sent the record to a person. A record where no ground applied was
  kept.
- **The reviewer**, an independent second pass, read each record the judge had proposed to exclude. It was asked
  the opposite question: is there a credible case that the record belongs in scope? It was not told that the record
  had been judged, nor shown the grounds. A record it made a case for went to a person instead of being excluded.
  As a control on the reviewer's discrimination, 40 kept records were mixed in, unlabelled for the reviewer; in the
  authors' check of the reviewer's answers they were shown labelled, as the control.
- **Extraction and rules.** For each kept record, the LLM extracted structured fields from the record's own text:
  the setting, the learners, whether there is health content, the sense in which "sustainability" is used, and the
  health topic. Where a field had to be supported by a quotation, the quotation was checked against the record's
  text. Fixed rules over these fields then either excluded a record, using its own words as the evidence, or held it
  for a person. A rule resting on a quotation that could not be found in the text held the record rather than
  excluding it.

**What the screening proposed**, over the 117: 73 to exclude (72 by the judge, 1 by the rules), 36 to include, and
8 for a person to decide.

**The authors' decisions.** The authors read the records the screening sent to them, and their decisions overrode
the tool's in either direction:

- Of the 8 sent to them, they included 2 and excluded 6.
- They included 6 that the judge had proposed to exclude.
- They excluded 4 that the screening had proposed to include.

That gives 40 included studies: 32 of the tool's 36, plus the 6 reinstated, plus the 2 decided by hand. The 77
exclusions are the 67 proposed exclusions the authors let stand, the 4 they overruled, and the 6 they decided by
hand.

The authors had also decided 81 distinct records by hand during their passes and the trial runs (58 excluded, 23
included). Those decisions were carried into the reported run; where one contradicted the run (10 records), it was put
in front of the authors first.

So in the reported run, the authors read 18 records: the 8 the screening sent to them, and the 10 where the run
contradicted an earlier hand decision. Of the 67 proposed exclusions that stood, the authors had already excluded 48
by hand, the rule's one among them. The other 19, all the judge's, were never read by a person, and the reviewer had
found no case for including any of them.

**For the limitations, or the discussion:** of the 6 exclusions the authors reversed, 4 had been proposed on the
SDG-framing ground at high confidence. That ground is the one where the model and the authors' reading of the scope
diverged most.

**Exclusion grounds in the flowchart.** If the flowchart should give reasons for exclusion, the counts by ground
for the screening's 67 standing exclusions are in `exclusion-grounds.md` beside the run (generated 2026-11-19). It
has two tables: one counting a record under every ground found for it, and one counting each record once, by its
combination of grounds. The 10 exclusions the authors made themselves have no recorded reason. They are listed
there with an empty column, for the authors to fill in if the manuscript keeps the breakdown.

## Thematic grouping

**Earlier attempts.** The group's earlier reviews grouped their studies by text embeddings, in which studies similar
in meaning group together; that is the method the manuscript currently describes. On these 40 studies it found no
groups, so it was replaced. (For a reviewer who asks: no clusters were found either in the high-dimensional embedding
space or in a two-dimensional projection of it.)

**For the limitations:** grouping by text embeddings works well on larger datasets. The authors' working
hypothesis, not yet tested, is that it needs some 500 studies or more, depending also on how focused the dataset is.
On the AOKK review's set of about 680 kept studies it finds clusters.

**The method used.** All 40 studies were given to the LLM in a single prompt, each with its authors, year, title
and abstract, together with the review's aim: *"Sustainability education in health education, at primary and
secondary schools and in teacher education."* The model was asked to:

- group the studies into themes by what they are about, choosing the themes and their number itself;
- treat the aim as context, without making one theme per part of it;
- place every study at least once, under a second theme only by exception;
- give a one-sentence reason for each placement;
- mark one placement of each study as its primary one.

The answer came back as structured data (JSON) and was checked mechanically: every study placed, each with one
primary placement. Had it fallen short, the tool would have asked the model again with the problems listed; this
answer was complete at the first attempt.
The adopted run took about four minutes, on 11 November 2026, and produced 7 themes, with every study under exactly
one of them:

1. Conceptual foundations for integrating health and sustainability in education
2. Implementation and sustainability of school-based health and sustainability programs
3. Curriculum content, policy frameworks, and whole-school approaches
4. Teacher education and higher education for health and sustainability
5. Program evaluations and empirical interventions in school settings
6. Health education in diverse, global, and under-resourced contexts
7. Pedagogical strategies, instructional methods, and technology in health education

(Table 5 numbers them #0 to #6, in this order.)

**The authors' check.** The grouping was also run without the aim, which gave four broader themes. The authors
compared the two and chose the seven-theme grouping made with the aim. They read every abstract against its themes,
and adopted it as the model produced it, with no study moved and no theme renamed (17 November 2026). So the grouping is LLM-generated and
fully human-verified: every study's placement was checked, not a sample.

**After the closer examination.** The themes were formed on the 40 studies, before the closer examination excluded
10 of them, and the grouping was kept as it was rather than formed again on the 30. Any further adjustment of the
themes is made by the authors by hand.

**On repeatability.** An LLM grouping varies from run to run, so the grouping was repeated ten times under the adopted
run's conditions (19 November 2026): the same prompt, the same 40 studies as the model saw them, the same aim and the
same model on the same machine, at the low reasoning effort used throughout. The model's chat template accepts three
effort levels, `xhigh` (the default), `medium` and `low`, of which only `xhigh` and `low` add an instruction to the
prompt, `medium` adding none; thinking can also be switched off. The default is known to think at great length even on
simple tasks (Willison, 2026, <https://simonwillison.net/2026/Aug/16/qwen-38-27b/>), hence `low`. LM Studio takes no
effort setting from the client, so it was set to `low` on the LM Studio side, in a chat template otherwise identical
to the model's own. Only the order of the studies was shuffled in each run, so that a stable result could not come
from the order. The measurements are in `../llm-thematic-grouping/`.

**Figure: the run-to-run variation.** A heatmap of the ten runs, drawn by `compare_groupings.py --paper` into the run's
`llm-grouping/aim-topic+import-prompt/figures/` (2026-12-08). Draft caption: *The share of the ten runs in which each
pair of studies shares a theme, the studies ordered by average linkage; the columns are the same studies as the rows,
in the same order. The stable cores are the solid yellow blocks, such as Hayes et al. (2019) to Wiecha et al. (2004),
and Bajracharya (2009) to Cooke et al. (2011). The speckle shows which studies drift between themes.*

- **The ten runs produced four to seven themes each.** The adopted run's seven is within that range.
- **Agreement between runs**, averaged over all 45 pairs: an adjusted Rand index of 0.50 and an omega index of
  0.48. Both are 0 for chance agreement and 1 for identical groupings. The adjusted Rand index compares each
  study's primary placement (Hubert & Arabie, 1985); the omega index generalizes it to groupings where a study may
  sit under two themes (Collins & Dent, 1988).
- **A stable core**: 22 of the 40 studies fell into six groups that stayed together in every one of the ten runs.

So the themes are a plausible reading of the material rather than the only one, and the authors' check is what
makes this one the result. The figures describe the method, not the adopted run.

References, checked against Crossref (2026-12-08): Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal
of Classification*, 2(1), 193–218. https://doi.org/10.1007/BF01908075. Collins, L. M., & Dent, C. W. (1988). Omega: A
general formulation of the Rand index of cluster recovery suitable for non-disjoint solutions. *Multivariate
Behavioral Research*, 23(2), 231–242. https://doi.org/10.1207/s15327906mbr2302_6

## Still to come

- **Word clouds**: of the 40 grouped studies, as part of the bibliometric step (decided 2026-12-10; how they are made
  is in `README.md`), and possibly one of all 117 screened records beside it for comparison. They are made
  from the studies' titles and abstracts, with publisher boilerplate (copyright statements and the like) removed, in one of two modes:
  - **Phrases**: the noun phrases, each sized by how many of the studies use it. An abbreviation and its long form
    count as one phrase, and a longer phrase stands in for a shorter one it contains where it is found in at least
    half as many studies (*large language model* for *language model*).
  - **Words**: the single words, without stop words, each sized by how often it occurs.

  **Words only** (decided 2026-12-10): the phrase mode, tried, came out as mostly single nouns on these abstracts.
  British and American spellings are counted as one word. (Raven's third mode, the clusters' themes, does not apply
  here: the themes are the adopted grouping, which a new import would not reproduce.)

## Details the manuscript probably doesn't need

These are kept here so that a reviewer's question can be answered:

- **Corrections to the final bibliography.** One year was corrected against Crossref, and one author's spelling. The
  grouping is unaffected.
- **Run settings.** Seed 42 for the reviewer's control sample; the instruments (the exact prompts) of each screening stage are
  fingerprinted in the run's `run.toml`. The grouping ran from Raven at commit `69da540e`.
- **Reference check.** All 40 included studies are in the manuscript's reference list (35 matched by DOI, 5 by
  title), checked with Raven's reference checker on 17 November 2026.
- **The Qwen 3.6 run** in the data folder belongs to another study's model comparison, not to this review.
