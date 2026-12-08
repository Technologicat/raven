# AOKK review: methods, first draft

A draft of the methods description for the AOKK article on AI agents as students' learning partners in vocational and
higher education, written from this bundle's record (`README.md`), the corpus's own notes beside the data, and the
team's meetings. The article is not a classical systematic review: it discusses, with examples, what AI tools can give
a reviewer. So this section describes the tools' part in detail, as the health-education study's draft does
(`../health-education-review/METHODS-DRAFT.md`), on which this one is modelled.

*Places where the record runs out and the authors know the answer are marked **[Question]**.*

***Pending:** the team's hand check of the 495 records the screening held for a person
(`03a-CHECK-BY-HAND.xlsx`), which fixes the final set. Until it is in, the analysis is run on two sets: the kept
records alone (682), and the kept and the held together (1,177), the corpus as it stands if every held record is
kept. And the clustering of those two sets came out at 60 and 38 clusters in the imports of 2026-12-03, against 61
and 39 in those of 2026-11-30, which is to be explained before a count is reported.*

## Overview

Processing ran in five steps:

1. The records were retrieved from several databases and combined.
2. Technical steps prepared them: deduplication, removing retracted records and records with no audit trail,
   completing truncated abstracts from Crossref, and setting aside records with no abstract or from before 2022.
3. They were screened for relevance with a large language model (LLM), in two layers: the LLM against a written
   definition of scope, and the team over it, deciding every record the LLM held for a person.
4. The included studies were embedded and clustered by meaning, and each cluster was named by the LLM.
5. The clusters, and the years, were examined in Raven's Visualizer.

All of the LLM work was done locally, on machines under the authors' control: no record was sent to an external
service, apart from the DOIs sent to Crossref to complete abstracts. The software was the open-source Raven toolkit
(<https://github.com/Technologicat/raven>), version 0.2.11. The models:

- **The screening**: Qwen 3.8 27B, quantized to 4 bits (the `q4_k_xl` GGUF build), served locally by LM Studio, at
  the `low` reasoning effort, as in the health-education study.
- **The deduplication's judge**: Qwen 3.6 35B-A3B, the configured model at the time (2026-08-31).
- **The cluster names**: Qwen 3.8 Flash Next, served by gufo on a privately owned local AI server, remote access to
  the group's own GPU servers being still in preparation. The import logs of 2026-12-03 name that backend; the model
  is the one it serves, as the backend does not report it.

## Numbers for the flowchart

| Stage | Records |
|---|---|
| Retrieved, all databases combined | 6,934 |
| Duplicates merged away | 1,767 |
| Unique records | 5,167 |
| Retracted by their publishers after the search | 5 |
| Present only as copies from a collection with no audit trail | 713 |
| Screened after the technical steps | 4,449 |
| Set aside: no abstract | 670 |
| Set aside: published before 2022 | 14 |
| Screened by the LLM (titles and abstracts) | 3,765 |
| Excluded by the screening | 2,588 |
| Held for a person | 495 |
| Included by the screening | 682 |

**Per database**, from the team's chart (`prisma-inspired-chart.svg` beside the data, still being finished; these
boxes are its settled part). *Identified*: what the search found. *Excluded by the criteria*: removed by the
database's own limits. *Not exported*: past an export cap of 1,000 records.

| Database | Identified | Excluded by the criteria | Not exported | Imported |
|---|---|---|---|---|
| ACM | 5,499 | 2,694 | 1,805 | 1,000 |
| ERIC | 636 | 389 | 0 | 247 |
| Sage Journals | 1,276 | 666 | 0 | 610 |
| Web of Science | 912 | 331 | 0 | 581 |
| Computer Science Database, ProQuest | 178 | 79 | 0 | 99 |
| Scopus | 2,823 | 1,105 | 0 | 1,718 |
| SpringerNature Link | 9,228 | 2,882 | 5,346 | 1,000 |
| arXiv | 172 | 0 | 0 | 172 |
| Education ProQuest | 12,159 | 12,011 | 0 | 147 |
| **Total** | 32,883 | 20,110 | 7,197 | 5,574 |

Checked against the Zotero collections they were imported into (exported per collection on 2026-11-11), three points:

- **Education ProQuest imported 147**, as its collection holds (the maintainer, 2026-11-11); the chart's 148 is a
  clerical slip, as its 248 for ERIC was. With it, the imported column sums to 5,574, which is what the collections
  hold. **[Question]** The chart's identified and excluded counts for Education ProQuest differ by 148, so one of the
  two is off by one as well.
- **ERIC came through EBSCO**, not ProQuest as the chart's row says: its records link to EBSCO (the corpus's notes).

The export the deduplication read (6,934 records, of 2026-08-25) is larger than the imports, as it also held copies of
records in a collection the team excluded, and Zotero's unfiled copies of them; those copies are why 713 records are
taken out before screening (below). Every record of the nine collections is in it (checked by title, 2026-12-08;
one Scopus record has no title to check by).

## Search

The search phrase is in `search-phrase.txt` beside the data. In outline: an AI-agent term AND a collaborative-learning
term AND `student*` AND a higher-education term, run across the nine databases above, with the records collected in
Zotero and exported together. The searches and exports were made by hand, through each database's own website, so as
to stay within each service's terms of use. arXiv, which permits access through its API, was searched and exported
with Raven's arXiv tools. The period is the start of 2022 to the spring of 2026:
ChatGPT was released in November 2022, so the span holds nearly the whole history of the topic.

## How the process differs from PRISMA

The flowchart borrows PRISMA's shape, but the process differs from what PRISMA assumes (the team's discussion,
2026-11-19):

- **Screening and eligibility are one step, not two.** Some of the human decisions looked at the full text where
  the abstract did not settle it, fetched as needed.
- **PRISMA assumes otherwise**: that screening is basic mechanical filtering, which is what was feasible when PRISMA
  2020 was written; that every full text is retrieved and examined; and that full texts are retrieved only once
  screening is complete.
- **The screening rules were not fixed in advance.** They were iterated with the team within that combined step, over
  several meetings (below), so the approach is exploratory rather than confirmatory.
- **The rules may have been shaped by human decisions made against a full text**, which the section should say.

## Preparing the records

**Deduplication.** The combined export held 6,934 records, many of them found by more than one database. Raven's
deduplication tool merged them on DOI and on normalized title into 5,167 unique records, 1,767 being merged away from
1,296 clusters of copies. Where the rules could not decide, the LLM was asked: 14 times whether two records were one
work, and 12 times whether a DOI's claimed venue fitted the work carrying it, which caught one wrong DOI. Every merge
is in an audit file.

**Records taken out before screening.**

- **Five retracted** by their publishers after the search (reported by Zotero, 2026-11-11).
- **713 present only as copies from a collection the team had excluded.** That collection's search is no longer
  known, so it has no audit trail; it had reached the combined export by accident. Taken out by the team's decision
  (2026-11-19).

**Completing abstracts.** Some databases export a truncated abstract, or none. Each record with a DOI was compared
against Crossref's copy, and an abstract was completed from Crossref only where the record's text was a prefix of
Crossref's, or filled where the record had none: 175 filled and 441 completed. Every change is in an audit file.

**Setting aside what cannot be screened.** Records with no abstract (670) cannot be judged from their text, and were
set aside. Records published before 2022 (14), strays the databases returned against the search's limits, were set
aside with them. That left 3,765 records to screen.

## Screening

**The definition of scope**, as the team settled it over the meetings of 3, 5 and 6 November 2026: *studies of AI
agents as students' interactive learning partners, in vocational and higher education institutions*. The judge read
each record against five tests, each true only on positive evidence:

1. **No AI**: the work is about something with no artificial intelligence in it.
2. **Not education**: the work has no educational dimension at all, such as a machine-learning methods paper. Here,
   unlike the other tests, absence is evidence.
3. **Wrong level**: the work is set outside vocational and higher education institutions: school, training an
   employer gives its own staff, or informal learning.
4. **Teachers as learners outside an institution**: practising teachers in professional development that no
   educational institution runs.
5. **No learner's agent**: no AI that learners use or interact with, for instance AI as the subject being taught, an
   agent serving only teachers, or one a person operates in real time.

A work that does not say its level, or what it used, is not excluded for it: every record had already matched a
higher-education search term, so silence about the setting is no evidence against it.

**The screening procedure.** Three stages, each asked of the LLM, with a person deciding wherever the stages did not
agree or were unsure:

- **The judge** read every record and answered each test, with a confidence level. It read the title and venue first,
  and the abstract for any record the title could not settle at high confidence. A record was proposed for exclusion
  only when a test applied with high confidence.
- **The reviewer**, an independent second pass, read each record the judge had proposed to exclude, and was asked
  the opposite question: is there a credible case that the record belongs in scope? It was not told that the record
  had been judged. A record it made a case for went to a person instead of being excluded. As a control on the
  reviewer's discrimination, kept records were mixed in, unlabelled for the reviewer.
- **Extraction and rules.** For each kept record, the LLM extracted structured fields from the record's own text: the
  population, the educational level, whether a person is learning, the kind of study, the kind of agent and who
  operates it, the study's focus, and whether the abstract is enough to decide. Fixed rules over these fields then
  excluded a record, or held it for a person.

**The rules**, in order, the first that matches deciding. Excluded:

- school level, stated in the text;
- practising teachers' professional development outside an institution's programme;
- a literature review, having no learner-AI interaction of its own;
- not an empirical study, with no data from learners using the AI;
- an adaptive system working in the background, with no direct exchange with the learner;
- attitudes only, from learners who have not used the AI;
- an agent a person operates in real time;
- no educational level and no one learning.

Held for a person:

- no educational level, though someone may be learning;
- learning outside an institution, such as workplace training;
- no AI that learners use, by the extractor's reading;
- attitudes only, where whether the learners used the AI is not stated;
- students together with others, where the results may not apply to students;
- practising teachers on an institution's continuing-education course;
- a study of the system itself, its design or how well it works;
- practising teachers who are not the learners;
- the abstract does not settle it, so deciding needs the full text.

**What the screening proposed**, over the 3,765: 2,588 to exclude, 495 for a person to decide, and 682 to include.

**How the definition was developed.** The definition and the rules were written with the team and revised against
the team's own decisions, over five meetings (3, 6, 11, 19 and 24 November 2026):

- **The team's hand-screened records** (72, from an earlier tier held for review) were the first reference. Against
  them, the revisions took the records needing a person from 72 to 13, with no outright disagreement left once the
  team leader's ruling was applied: **where the decided rules and an earlier hand decision disagree, the rules win**
  (2026-11-06), a hand-picked set not being guaranteed free of mistakes. This reference is partly fitted, the
  definition having been written after reading those records.
- **A blind sample of 60**, drawn at random from a run's removals, keeps and holds (30, 20 and 10) and rated by the
  team without seeing the tool's answers (drawn 2026-11-06), under the rules of that day. Of the 54 rated: none of
  the 28 removals was rated in scope, so at most 10.1% of the removals are wrong (one-sided 95%); 14 of the 18 keeps
  were rated out of scope; and 1 of the 8 held for a person was rated in scope. The keeps being too lenient is what
  the rules of 11 and 24 November tightened.
- **A blind sample of 60 keeps** (2026-11-11), rated by the team (2026-11-24): 5 out of scope, 1 unsure, the rest in
  scope. Four of the five had teachers rather than students as the AI's users, which became a rule; the fifth was
  excluded by an existing one. That gives an upper bound (one-sided 95%) on the keeps' error of 24.6% among the
  conversational agents and 19.5% among the rest, at that run; the two rules it led to were added after it.

**The choice of model.** Three models were compared on a probe of 300 records (2026-11-02). Qwen 3.8 27B agreed with
the largest, Qwen 3.8 Flash Next, on 290 of 300 verdicts read from the abstract, was about as well calibrated, and
ran about twice as fast on the group's hardware, so it was chosen.

## Clustering

**The method.** The included studies were grouped by their titles and abstracts so that studies similar in meaning
group together. (For a reviewer who asks: text embeddings from the model `Snowflake/snowflake-arctic-embed-l`,
clustered agglomeratively in the embedding space, with average linkage and cosine distance, the embeddings centered
first, and the tree cut at 100 clusters.) The map shown in the
Visualizer is a two-dimensional projection of the same embeddings (t-SNE), on which the clusters are drawn.

**New in this study: how the clusters are found.** The group's earlier reviews used the clusterer of Raven before
version 0.2.11, which found the final clusters on the two-dimensional map, and left some studies in no cluster (E.
Jeronen & J. Jeronen, 2026, the biology paper, describes it). Here the clusters are found from the full description
of each study's meaning, before any map is drawn, and the map only shows them. Measured on two corpora from unrelated
fields, clusters found this way hold together measurably better than those found on the map. Fewer studies are left
outside any cluster as outliers, though some still are: 110 of the 1,177 in the kept and held set (9%), and 86 of
the 682 kept (13%), where the earlier method, on the corpus where this was measured, left about a quarter. The
measurements are in `../highdim-clustering/`. (For a reviewer who asks: the
earlier method was HDBSCAN, first on the embeddings and then again on the t-SNE projection; the new one is
agglomerative clustering with average linkage on the embeddings.)

**Where to cut the tree** was chosen by measurement (2026-12-03): cutting the same tree at every multiple of 5, and
counting the clusters worth reading, defined as those at least 50% pure and holding at least 20 records. On the kept
and held set, that count peaks at the cut of 100, at 11 clusters holding 598 of the 1,177 records, inside a plateau
of 9 to 11 from 40 to 140, so the choice is not fragile. The measurements are in `../highdim-clustering/`, *Where to
cut the tree*.

**Purity**: for a cluster, how many of each of its studies' closest neighbours in the embedding space are in the same
cluster, on average; for the dataset, the same over every clustered study.

**Naming the clusters.** Each cluster is labelled with keywords on two lines. **Themes**: what the cluster's studies
share, as the LLM names it from the phrases the studies use. **Quoted**: those phrases themselves, as found in the
studies' titles and abstracts. Themes most clusters share are moved off the Themes line, so that it says what tells
the cluster apart.

## Limitations, from the record

- **The judge's misses fall on one side.** All four teacher-as-user records in the rated keep sample were kept by
  the judge against a test it already had, its own reasons showing the misreading. The extracted fields separated
  them where the judge did not, which is why the rules over those fields exist.
- **The full-text check rarely fires against people's own judgement**: on the 72, it said 2 records needed the full
  text where the team's own column said about 7.
- **The corpus's edges.** ERIC's search reported 46 records as excluded at export, which never reached a file and
  cannot be checked. Nothing was exported from IEEE Xplore; 304 records with IEEE DOIs came in through the other
  databases, but how completely they cover it has not been measured.

## Still to come

- **The final set**, after the team's hand check of the 495 held records.
- **The cluster count**, once the 60-against-61 difference is explained.
- **The article's examples**: screenshots and observations made with the Visualizer, from the meeting of
  2026-12-02, whose transcript the authors are waiting for.

## Details the manuscript probably doesn't need

- **Deduplication** ran with Raven 0.2.9-dev, whose version the audit file's header records.
- **Which collection the excluded records came from**, and how every ProQuest record in the export was accounted for,
  are in the corpus's notes beside the data.
- **The screening run** reported here is that of 2026-11-25, with the rules of the meeting of 2026-11-24; every
  stage's instrument (the exact prompt) is fingerprinted in its `run.toml`.
