# The health-education review: methods section, draft

*The paper's own prose, in the geography paper's voice, for the authors to polish and paste into the manuscript.
Written from `METHODS-DRAFT.md` and the decisions recorded in `README.md`; `EARLIER-PAPERS.md` lists what the two
earlier papers already report, which is cited here instead of repeated.*

*Each block says where it goes in the manuscript of 9 December 2026. Text marked [brackets] is still open. Figure
numbers are given as letters, because removing the embedding schematics (the current Figures 4 and 5) renumbers
everything after them.*

---

## 4.1. Selection of the Materials

*Keep the manuscript's paragraphs up to and including the selection criteria (a)–(f). Replace the paragraph beginning
"The sample selection process adhered to the flowchart" with the following.*

The sample selection process adhered to the flowchart shown in Figure 3, which aligns with the previous studies by Yli-Panula et al. (2020) and E. Jeronen & J. Jeronen (2026a, 2026b). During the first phase (Identification), 507 documents were retrieved from the Scopus database using each key term's "article title, abstract, and keywords" search option without limiting the document type. In the second phase (Screening), 353 documents were excluded because they were not articles, book chapters, or reviews, and 37 because of insufficient pertinence or inadequate interdisciplinary coherence, leaving 117 documents (95 articles, 20 book chapters, 2 books). Mixed types of sources were selected for the data analysis in order to obtain the most comprehensive picture of the current situation in health education for supporting SD in teacher education and primary and secondary school education.

In the second phase (Screening), the titles and abstracts of the 117 documents were screened for relevance, which excluded 77 documents and left 40 studies for the bibliometric analysis. In the third phase (Eligibility), the full texts of the 40 studies were examined, and 10 studies were excluded in two steps: first 6, because they were not focused on teaching health education in teacher education or in education at primary and secondary schools, and then 4, because their full text was not accessible. The final set for the content analysis consisted of 30 studies.

Figure 3. The process of selecting publications for the analyses (figure by the authors).

### Preparing the records

The bibliographic records were processed with the open-source Raven toolkit (J. Jeronen, 2026), version 0.2.11, which was also used for the screening and the bibliometric analysis described below. Some databases export a truncated abstract; therefore, the abstract of each record with a DOI was compared against the copy held by Crossref, and completed from it where the record's abstract was the beginning of Crossref's text. Two abstracts were completed in this way, after which all 117 records had a complete abstract.

### Screening

The screening was carried out in two layers: first by a large language model (LLM), against a written definition of the review's scope, and then by the authors, who reviewed the model's proposals and made the final decisions. The scope was defined as *studies on sustainability, sustainable development (SD) and education for sustainable development (ESD) in health education*. A study was excluded on any of the following grounds:

(a) It does not concern health education;
(b) Sustainability is not framed by SD or the SDGs;
(c) It concerns the education of health professionals;
(d) It concerns preschool or early childhood education;
(e) It does not concern education at an educational institution;
(f) It does not concern education.

The grounds were derived from the authors' own first two passes over the records by hand, and their wording was refined over four trial runs of the screening on the same records before the run reported here.

The LLM read the title and venue of each record, and its abstract wherever the title could not settle the question, and assessed for each ground whether it applied, together with the confidence of its assessment. A record was proposed for exclusion only when a ground applied with high confidence, or with medium confidence after the abstract had been read; records with a weaker finding were referred to the authors. Each proposed exclusion was then reviewed by an independent second pass of the LLM, which was asked whether there was a credible case for including the record, and any record for which it found one was likewise referred to the authors. Finally, for the records proposed for inclusion, the setting, the learners, the health content and the sense in which the term "sustainability" was used were extracted from the record's own text, and fixed rules over these either excluded a record, with its own wording as evidence, or referred it to the authors.

The screening proposed 73 records for exclusion and 36 for inclusion, and referred 8 to the authors. The authors' decisions overrode the screening in either direction: of the 8 referred records, they included 2 and excluded 6; they included 6 records that the screening had proposed to exclude, and excluded 4 that it had proposed to include. This resulted in 40 included studies. In addition, the decisions the authors had made by hand during their earlier passes and the trial runs were carried into the screening, and every record on which the screening contradicted such a decision was put before the authors.

The process follows the order of a PRISMA-style review (Page et al., 2021) but differs from it in two respects. First, the screening was done in two layers, by an LLM and then by the authors. Second, the screening criteria were not fixed in advance but refined during the trial runs, which makes the approach exploratory rather than confirmatory. The screening was based on the titles and abstracts only; the only decisions made against the full texts were the 10 exclusions in the eligibility phase.

All of the LLM work in this study was done locally, on the research group's own hardware, so that no record was sent to an external service. The model used was Qwen 3.8 27B, quantized to 4 bits and served by LM Studio.

---

## 4.2. Analysis Methods

*Replace the paragraph with the following; it differs only in naming themes instead of clusters.*

The data analysis was carried out in two phases: a bibliometric analysis, followed by a qualitative content analysis.
The themes produced by the bibliometric analysis gave a general description of the research topics. Then, content
analysis was used to search for meaningful views on the phenomenon under study and to find ideas for developing
health education focused on SD in teacher education and school teaching.

## 4.2.1. Bibliometric Analysis

*Replace everything from the start of 4.2.1 up to Table 8 with the following. The table and the descriptions of the
seven clusters after it stay.*

To identify the state of SE in health education studies, a bibliometric analysis based on the titles and abstracts
of the studies was performed. As in the earlier studies of this series (E. Jeronen & J. Jeronen, 2026a, 2026b), an
artificial intelligence (AI)-assisted approach was used, combining an automatic grouping of the studies with a manual
analysis of the result. The rationale for the approach, and the technical details of the earlier analyses, are
described in E. Jeronen & J. Jeronen (2026a).


In the earlier studies, the studies were grouped with Raven-visualizer by means of semantic embeddings, in which studies similar in meaning are placed near each other, followed by automatic clustering. On the 40 studies of this study, that method did not detect any clusters. Therefore, a grouping by an LLM was used instead, a mode added to Raven-visualizer for small datasets such as this one, and first released in version 0.2.11.

All 40 studies were given to the LLM in a single prompt, each with its authors, year, title and abstract, together with the aim of the review: *"Sustainability education in health education, at primary and secondary schools and in teacher education."* The model was asked to group the studies into themes by what they are about, choosing the themes and their number itself, and to give a one-sentence reason for each placement. Every study had to be placed in at least one theme, and in a second one only by exception. The answer was checked automatically for completeness. The grouping was also produced without the aim, which resulted in four broader themes; the authors compared the two and adopted the grouping made with the aim, which consisted of seven themes, with every study placed in exactly one of them.

The authors read every abstract against its theme and adopted the grouping as the model produced it, with no study moved and no theme renamed. The grouping is therefore generated by an LLM but verified by the authors study by study. The themes were formed on the 40 studies, before the eligibility phase, and were kept as they were for the 30 studies of the final set.

Figure A. The theme map for the dataset of this study (n = 40), in Raven-visualizer. Each circle is one theme, with its studies placed around it; the position of a study on the map shows its theme and nothing else. In the visualizer, the dataset can be explored interactively: here all studies are selected, and the panel on the right lists them by theme, with their titles and abstracts. (Screenshot by the authors.)

Because an LLM grouping varies from run to run, the grouping was repeated ten times under the same conditions, with only the order of the studies shuffled. The ten runs produced four to seven themes each. The agreement between the runs, averaged over all pairs of runs, was 0.50 as measured by the adjusted Rand index (Hubert & Arabie, 1985), and 0.48 as measured by the omega index (Collins & Dent, 1988), which extends it to groupings in which a study may belong to two themes; both indices are 0 for chance agreement and 1 for identical groupings. In addition, 22 of the 40 studies fell into six groups that stayed together in all ten runs (Figure B). The themes are thus one plausible reading of the material rather than the only one, and it is the authors' verification that makes the adopted grouping the result of this study.

Figure B. The share of the ten runs in which each pair of studies was placed in the same theme. The studies are ordered by average linkage, and the columns are the same studies as the rows, in the same order. The solid blocks are groups of studies that stayed together in every run, such as Hayes et al. (2019) to Wiecha et al. (2004), and Bajracharya (2009) to Cooke et al. (2011); the scattered cells show studies that moved between themes. (Figure by the authors.)



Additionally, a word cloud was generated from the titles and abstracts of the 40 grouped studies, after removing
publisher boilerplate such as copyright statements. It shows the single words of the studies, omitting common filler
words such as "the" and "of", each sized by the number of its occurrences; British and American spellings of a word
(e.g. "behaviour" and "behavior") were counted as one. The result is shown in Figure C.

Figure C. Word cloud, computed from the titles and abstracts of the grouped studies (n = 40). (Figure by the
authors.)

The grouping revealed seven themes, discussed below. The 40 grouped studies, the number of studies in each theme,
and the theme numbers and names are presented in Table 8.

*[Table 8 and its seven descriptions stay as they are, with all 40 studies.]*









## 4.2.2. Content Analysis

*Replace the sentence beginning "Based on manual checking, six studies were rejected" with the following.*

Based on manual checking, six studies were rejected, because they were not focused on teaching health education in
teacher education or in education at primary and secondary schools, which left 34 studies; their countries and
educational levels are shown in Table 9. The full texts of four of these could not be obtained, and they were
excluded, which resulted in a final set of 30 studies for the content analysis.

-> small correction here: the country analysis used 30 of the studies, not 34. Studies involving multiple countries and/or levels were counted once for each matching country/level cell.


---

## For the Limitations (section 6.8)

The grouping by semantic embeddings used in the earlier studies of this series detected no clusters among the 40
studies of this study. Our internal testing suggests that the method needs a larger dataset, in the order of
several hundred studies, depending also on how focused the dataset is. For small datasets, the grouping by an LLM
used in this study is an alternative, although its result varies from run to run and must be verified by the
researchers.

Of the six screening exclusions that the authors reversed, four had been proposed on the ground that sustainability
was not framed by SD or the SDGs. This is the ground on which the model's reading of the scope and the authors'
reading differed most.

## For Future Research (section 6.9)

*To add (decided 2026-12-10): the content-analysis automation, the strongest candidate. It is planned, not built, so
the draft sentence below describes intent only; the authors' hand coding of the 30 studies, and of the biology and
geography studies, is to serve as its test data.*

In this study, the bibliometric phase was supported by AI tools, while the content analysis was carried out by hand.
Future research could extend the AI assistance to the content analysis, with the coding of the studies in this
review and in the earlier studies of this series (E. Jeronen & J. Jeronen, 2026a, 2026b) serving as reference data
against which an automated analysis can be evaluated.

---

## References to add

- Collins, L. M., & Dent, C. W. (1988). Omega: A general formulation of the Rand index of cluster recovery suitable
  for non-disjoint solutions. *Multivariate Behavioral Research*, 23(2), 231–242.
  https://doi.org/10.1207/s15327906mbr2302_6
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218.
  https://doi.org/10.1007/BF01908075
- Page, M. J., McKenzie, J. E., Bossuyt, P. M., Boutron, I., Hoffmann, T. C., Mulrow, C. D., … Moher, D. (2021). The
  PRISMA 2020 statement: An updated guideline for reporting systematic reviews. *BMJ*, 372, n71.
  https://doi.org/10.1136/bmj.n71 (checked against Crossref, which gives no volume)

## Reference to update

- Jeronen, J. (2026). Raven—Absorb scientific literature (Version 0.2.11). https://github.com/Technologicat/raven
  (replaces the 2024 entry; cited in the text as J. Jeronen, 2026).

## Text to remove

- The embedding pipeline paragraphs of 4.2.1, with Figures 4 and 5 (the hypersphere and the pipeline schematics);
  their content is in E. Jeronen & J. Jeronen (2026a), Appendix B.
- The stemming description of the word cloud, which described the earlier version of the feature.
- The sentence "Co-occurrence analysis of the title and abstract was performed on these documents", which did not
  describe this study's analysis.
