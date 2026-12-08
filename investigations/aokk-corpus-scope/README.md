# Sorting the AOKK corpus into in-scope and out-of-scope

The AOKK corpus was assembled by a boolean query — an AI-agent term AND a collaborative-learning term AND
`student*` AND a higher-education term — and the last three blocks are broad enough that a paper about
something else entirely can clear all four. This is the LLM pass that flags the ones that did, so they can
be reviewed and taken out.

The brief is `briefs/done/researchers-night/done/aokk-corpus-scope-classification-brief.md`; it carries the two
confirmed false-positive shapes and the argument for a two-pass design. This directory holds the
apparatus, and the measurements the brief left open.

Modelled on `investigations/agent-batch-classification/`, which did the same shape of job over ~1600
arXiv papers, and whose finding about escalation is the reason the escalation rule here is computed from the
input rather than taken from the model's own confidence.

## What is judged, and against what

The question is the broad one the search actually asked, not the narrower research questions:

> studies on different aspects of the use of AI agents in higher education

Judging against the research questions is a separate, later pass over a corpus that has already had its
obvious strays taken out — so "not about data-informed decision-making" stays a separate verdict asked
separately, rather than being folded in here where it would look like the same one.

**The source is the `.bib`, not the Visualizer dataset built from it.**
`00_stuff/rawdata/AOKK/multisource/tekoalyagentti_tutkimus_deduped.bib` has **5167 records with 5167
unique citekeys**, so there is a key to write the outputs against; `multisource.pickle` has no citekey, so
using it would mean matching 5007 records back to BibTeX by title in the critical path. The brief's
measurements reproduce on the `.bib` — median 13 title words, 5th percentile 7, 83% with abstracts.

The 160-record difference between the two is fully accounted for by the importer's own filter: the import
log records 158 skips for `no author` and one for `no title`. Sampling them, they are whole-proceedings
volume records — *"13th International Conference on the Future of Education (FoE 2023)"*. So judging the
`.bib` also puts 160 near-certain strays in front of the judge instead of inheriting a filter that
happened to remove them.

## All three tests ask for evidence of being *off* topic

This is the design decision that is not obvious, and every part of it was measured rather than reasoned
(below). Each record is judged on three booleans:

- **`no_ai`** — true only if the work is positively about something with no AI in it: human teaching
  staff, human undergraduate learning assistants, a non-AI technology.
- **`not_education`** — true only if the work has no educational dimension at all: a machine-learning
  methods paper, a computer-vision study, a finance or energy application. Asked in two ordered steps —
  *can you name the subject?* first, and only then *is it outside education?*
- **`wrong_level`** — true only if the work is positively set at a level other than higher education: a
  school, a workplace, the general public.

Any one true drops the record; an unanswered half withholds the verdict rather than deciding it, so an
incomplete run under-filters rather than silently losing studies.

**The direction matters because silence is the common case and it is not evidence.** Every record here
already matched a higher-education search term, so a title that does not restate the setting says nothing
against it. Asked the other way round — *is this in higher education?* — the model answers **no** for any
title that merely fails to say, and those drops look exactly like real ones in the output.

**`not_education` is the exception, and the one place absence *is* evidence** — a machine-learning paper
is not set at the wrong level, it is not set anywhere — which is why it is a test of its own rather than
part of the level question, and why it needs the name-the-subject precondition to stop that licence
becoming a licence to invent.

## Findings

### Whether the model confabulates on a thin title depends on what the rubric invites

`agent-batch-classification` found the model at its most confident exactly where the input carried least:
it classified `2006.05563.pdf` as AI with **high** confidence, explaining that the arXiv id was GPT-3's.
That is why the escalation rule there could not be driven by the model's confidence alone.

Asked only *what is present* — the first two rubrics — the model is honest about thin input: **28 of the
35 short titles came back `low`**, with reasons accurate about their own poverty (*"Generic title,
subject and setting unclear"*, *"Placeholder text"*). Asked to reason from what is *absent*, the same
model on the same 35 titles invents subjects for names it does not know, at high confidence. Same model,
same inputs, opposite behaviour, and the rubric is the only variable.

So the finding to carry forward is not "this model does or does not confabulate" but that **the rubric
decides whether it has room to.** Which is also why the structural escalation criterion stays: on the
honest rubrics it is nearly redundant, and there is no version of this where its redundancy can be
verified in advance.

### Asked as a test of being on topic, the model reads an unstated setting as the wrong setting

The first version of the rubric asked `about_ai` and `higher_ed` directly. Over the same 35 records,
**9 came back `about_ai=yes, higher_ed=no`, and 5 of those at medium or high confidence** — so the
confidence criterion would not have escalated them. The model's own reasons name the problem:

| title | confidence | why |
|---|---|---|
| Teachable Agent | medium | AI educational concept, typically K-12 |
| Vibe Coding in Education | medium | AI trend in education, specific level |
| AI Mediated Learning Architectures | medium | Explicit AI focus, but educational lev… |
| Chatbot and Digital Communication | medium | Mentions chatbot AI, but educational s… |
| Generative AI in CALL | low | AI in language learning, specific leve… |

Every one of those is a study that would have been dropped for not restating what the search had already
established. Reframed to ask for evidence of being off topic, the same 35 records come back **33 keep / 2
drop**, the silent cases now sitting at `no/no` with low confidence, and both drops are correct — *A
theology rhizome*, and *ECTRIMS 2025 ePoster*, which the model recognized from the acronym as the European
multiple-sclerosis congress.

**The lesson generalizes past this corpus**: when every record has already passed a filter, asking a model
to re-confirm that filter turns every silence into a rejection. Ask for the contrary evidence instead.

### The corpus is noisier than the brief's two shapes suggested

Over a random 200 (`--pilot 200`, seed 42, titles only), pass 1 answered every record and **dropped 55 of
them — 27.5%**, at high confidence for 36. That is far more than a picture of a corpus with a few strays
in it, so the first thing to ask is whether the judge is over-dropping. Reading the high-confidence drops
says it is not: link prediction, synthetic data generation, smart-grid security, crash analysis,
financial LLMs, computer vision and privacy-preserving neural networks, none of which mention education
at all — and a large contingent the higher-education block never excluded, on preschool, K-12, secondary
school, rural teachers, and children with neurodevelopmental disabilities.

The brief's own two shapes are in there and are caught: *Enhancing Well-being Through Food: A
Conversational Agent for Mindful Eating and Cooking* is the `"conversational agent"` shape exactly.

**The cut is roughly a quarter, then, and its bulk is not the two shapes the brief found by looking.**
Those are what a reader notices; what a corpus this size actually accumulates is off-domain AI research
and off-level education research, neither of which stands out until something asks about every record.

| | pass 1 over a random 200 |
|---|---|
| keep | 145 (high 85, medium 20, low 40) |
| drop | 55 (high 36, medium 16, low 3) |
| escalated to pass 2 | 43 (22%) |

**Which test fires says the same thing quantitatively**, and is the argument for having split them:

| test | drops |
|---|---|
| `not_education` alone | 40 |
| `wrong_level` alone | 8 |
| `no_ai` alone | 4 |
| more than one | 3 |

So **three quarters of the cut is "this is not about education at all"** — the test that did not exist in
the first two rubrics, and whose absence let a link-prediction survey through. The two shapes the brief
was written around are the small remainder.

### The venue is the field the record already has and the title does not

The prompt sent title and abstract, and threw the journal away. It should not have: **85.3% of this
corpus carries a venue, and — the case that matters — so do 852 of the 853 records with no abstract at
all.** Exactly one record in 5167 has neither.

A venue is often the strongest evidence in the record. *Proceedings of the Learning Analytics and
Knowledge Conference*, *CEPS Journal: Center for Educational Policy Studies*, *Journal of English as a
Lingua Franca* — each settles the domain question outright, and none of it needs the model to recall
anything.

**The case that shows why this matters is `bedi_generative_2025`, whose whole title is "Generative AI in
CALL".** Without the venue the model answered correctly — CALL is Computer-Assisted Language Learning —
but it answered *from recall of an acronym*, which is indistinguishable from the confabulation two
sections above until you check. Its venue is *The Palgrave Encyclopedia of Computer-Assisted Language
Learning*. Given that, the same verdict arrives with the evidence attached, and the model says so.

So the improvement is not accuracy, it is **groundedness**: the same answer, reached from the record
instead of from the model. And it is free — the field was already parsed and discarded.

It does not make the model credulous, which was the risk: given *KI - Künstliche Intelligenz* as the venue
for `Project VoLL-KI`, it still declines to guess what the project is and answers `low`.

Two cautions are in the rubric, because a venue is weaker evidence than it looks in two specific ways. It
rarely states the *level* — an education journal covers schools and universities alike — so it says little
about `wrong_level`. And it describes where the work was published rather than what the work is: a book
review in an education journal is still a book review.

**The second caution is in the rubric and the model overrode it anyway**, which is worth knowing before
trusting this field. A monograph titled *Search as Learning*, published in a venue whose name is about
information retrieval, was dropped as `not_education` at medium confidence — and its abstract turns out to
review education research on learning objectives and strategies, self-regulated learning, learning
retention and transfer, and tools to support learning during search. It is not merely educational; that is
its subject. A technical venue name outweighed a title that says *learning* twice.

So the venue is worth adding — it grounds the judgement, and the alternative was the model recalling
acronyms — but it introduces a false-drop mode of its own, in a corpus where an education topic is
routinely published in the venue of whatever field it is applied to. That is an argument for escalating
uncertain drops rather than for withholding the field.

### A truncated abstract, and why the model perceives it but must not act on it

A tenth of this corpus's abstracts are publisher teasers that break off mid-sentence, and pass 2 escalates
precisely the uncertain records — so for one in ten of them the "extra evidence" stops before the methods.
Told about it in the prompt, the model concluded from the absence anyway, at **high** confidence, on a
511-character preview that never reaches the method it was asserting about.

So the policy is enforced in Python: an uncertain-by-truncation **drop** is withheld and recorded as
unknown, which keeps the record and flags it for a reader, and the confidence is forced to `low` whatever
the model claimed. The division that makes this work is *perception versus restraint* — the model is
reliable at seeing that a text breaks off and unreliable at declining to conclude from it, so it is asked
the first and never trusted with the second.

**Detection has two halves, and neither is sufficient.**

- **An ellipsis at the end**, which needs no model. Not an ellipsis *anywhere*: mid-text it is ordinary
  rhetoric and says nothing. Not length either — some abstracts are simply short, and a complete
  96-character abstract ("Public sector AI procurement checklists can help guide efforts to create
  regulatable AI systems.") is a real record rather than a stub.
- **The model's own `truncated` answer**, for the publisher who cuts silently. There is no text-level
  signal for that: "ends without terminal punctuation" was tried and rejected on the data, selecting 115
  records that are *complete* — ending in a URL, a DOI or a keyword list — with a median length longer
  than the corpus's.

**The visible half's false-positive rate is measured across five corpora**, since a rhetorical trailing
ellipsis would trip it: outside this corpus, across more than 15,000 abstracts, exactly **one** ends in
one, and it is a bullet list of questions trailing off. The cost of that case is a single withheld drop,
which a reader sees rather than loses.

### Unscreenable is not the same claim as off topic

`--require-abstract` sets aside the records with no abstract *before* judging, into `unscreenable.tsv`
with a reason of their own.

The distinction is the point. A record with a bare title is not off topic — nobody knows what it is — it
is **useless to a review study**, which has nothing to read. Those are different claims, and merging them
would put a sixth of the corpus into the topical drop list with an empty reason column, where a reviewer
could neither audit them nor chase them down by DOI.

Note this is unrelated to whether the *model* can judge them: with the venue in the prompt it usually can.
The filter is about what a human reviewer can screen, which a venue name does not help with at all.

**It probably belongs in its own tool rather than here** (Juha's question, 2026-09-02, and the answer is
provisional). It needs no LLM — it is a mechanical `.bib` → `.bib` question, the same shape as
`raven-fixbib` and `raven-deduplicate` — and running it *first* removes 853 records and takes roughly 16.5%
off the LLM run, about 35 minutes of pass 1. Bundled into the judge, that is time spent classifying records
already destined to be discarded. It lives here for now because extracting it would be building the
generalization before the prototype has settled.

### A drop and a keep do not deserve the same standard of proof

Escalation began as "the model said `low`, or the title is too thin to have been answerable". Both hand-
checked false verdicts found during calibration slipped through it: *A theology rhizome* and *Search as
Learning*, each dropped at **medium** confidence, each plainly in scope once its abstract is read. Both
escalated anyway — but only because their titles are short enough to trip the structural rule, which is
luck. The same answers on a normal-length title would have stood, and the record would be gone.

So an uncertain **drop** now escalates where an uncertain keep does not. This is the brief's own asymmetry
made operational rather than a second guess at the confidence field: a false keep costs a reader one line
of review, and a false drop removes a study from the review with nothing left behind to notice it by.

Measured on the 200-record sample, it takes escalation from **5% to 15%** — which is affordable, and is
the strongest argument for batching pass 2 before the full run.

### One predicted pass-2 failure, worth checking when the full run lands

Pass 1 correctly drops a monograph titled *Translation in the Wild* as having no educational dimension:
it asks why large language models can translate at all — incidental bilingualism in pre-training data,
context windows, batch training — and no student appears anywhere in it.

**Its abstract is nonetheless a trap for pass 2**, which is where it goes next. The word *learning*
occurs six times in it — "Local learning", "Global learning", "deep learning" — every one of them the
*model's* learning. The rubric tells the judge that teaching, learning, students and courses count as an
educational dimension, so a literal reading flips this record to keep.

That is the `"learning assistant"` collision one layer down, and it is not special to this record: any
machine-learning paper's abstract is dense in exactly the vocabulary the rubric uses to recognize
education. Worth checking specifically once pass 2 has run over the corpus, rather than trusting that the
title-level fix covers it.

### The full run is an overnight job, and pass 2 is the half worth batching

Measured at the pilot's own rate: pass 1 runs ~104 s per batch of 40, so 5167 records is **~3.8 h**. Pass 2
takes one call per record at **~20 s**, and 19% of the corpus is ~980 records, so **~5.4 h** — the larger
half, for a fifth of the records.

Abstracts here average 1362 characters, so ten of them in one call is around 4k tokens of prompt. Batching
pass 2 the way pass 1 is already batched would cut its half to well under an hour. Worth doing before the
full run, and not worth doing before the calibration says the design holds.

### A random sample cannot test the thin-title criterion, and the thin group became the regression fixture

The thin titles are 35 of 5167, so a random sample of 200 is expected to contain **1.4 of them, and the
one actually drawn contained none.** The criterion exists to be tested, and a sample of any affordable
size cannot test it.

Hence `--thin`, which judges the whole group rather than a draw from it — few enough to read in full,
which is what the brief meant by calling them "a hand-checkable list". It is a separate calibration run
from `--pilot`, not a subset of one, so that neither contaminates the other's error rate.

**What it turned into is more useful than what it was for.** One batch, ~85 s, 35 records that are all
worst case by construction — so it is the fixture a rubric change is checked against, and it caught two
defects that the 200-record sample could not have. Run it after any edit to the prompt, before spending
ten minutes on the larger one.

### Every version of this rubric has failed in the same direction, and each failure has a different door

Three iterations in one afternoon, each fixing the previous one's blind spot:

1. **`about_ai` / `higher_ed`, asked as tests of being on topic.** The model answered "not higher
   education" for any title that failed to state a level — 9 of 35, five at medium or high confidence,
   none of which the escalation rule would have caught.
2. **Reframed to `no_ai` / `wrong_field`, asking for evidence of being off topic.** Fixed that, and
   opened the mirror hole: a pure machine-learning paper is not set at the *wrong* level, it is not set
   anywhere, so both booleans came back false and a link-prediction survey was kept. Pass 1 and pass 2
   read the same rubric differently, which is how it surfaced — pass 2 flipped 8 of 30 high-confidence
   drops to keep while its stated reasons said *"zero educational content"*.
3. **Split into `no_ai` / `not_education` / `wrong_level`.** Fixed that, and the sentence that made it
   work — *"the absence IS the evidence"* — turned out to be a licence to assert on no evidence at all. A
   three-word title is nothing but absence, so `Reportronic` was dropped at **high** confidence as a
   "clinical reporting tool" (it is a Finnish research-project management system used by universities),
   and `A theology rhizome` likewise, a record whose abstract says outright that it is about teaching
   theology students with ChatGPT.

**So the sibling investigation's finding does reproduce here after all**, and the earlier note in this
file saying it did not was measured against a rubric that gave the model nothing to confabulate *with*.
Invited to reason from absence, the model invents what an unfamiliar proper noun refers to and says so at
high confidence — which is `2006.05563.pdf` exactly. The repair is that investigation's own, which should
have been carried across at the start: an identifier is not a description, and the model is told not to
claim recognition of a name it does not know. `Reportronic` and `Intelligent Communities` came back
`keep`/`low` immediately afterwards, quoting the instruction.

The generalizable shape, since a `raven.papers` version of this will meet it again: **a rubric that asks
about absence needs a body of text for the absence to be measured in.** So `not_education` is asked in two
ordered steps — *can you name the subject at all?* first, and *is that subject outside education?* only
if the first is yes. A test that skips the precondition is answered from the model's imagination.

## Reviewing the drops, and checking the reviewer before believing it

The full run dropped 1219 of 4314 records, which is far past what anyone will re-read. `review_drops.py`
is the second reader over that list, and it is asked the *opposite* question — *make the strongest case
that this record belongs* — because re-asking "was this right?" buys a rubber stamp. It is told nothing
about provenance: not that the records were judged, not what the verdict was, not that a model produced
it. Its output is a one-line case, which a person can check against the abstract in seconds; "I confirm
the drop" is not checkable at all.

**A reviewer asked whether a case exists can manufacture one for anything**, so kept records are mixed in
unlabelled and shuffled among the rest. If both groups come back at the same rate the instrument is
measuring nothing, and that has to be read before any of its findings are.

Four slices, **all 1219 dropped records**, each reviewed exactly once (`score_review.py --dropped` checks
that rather than trusting the offsets):

| the judge said | n | case found | rate |
|---|---:|---:|---:|
| `drop` / high / title | 749 | 29 | 3.9% |
| `drop` / medium / abstract | 175 | 7 | 4.0% |
| `drop` / high / abstract | 295 | 1 | 0.3% |
| **contested overall** | **1219** | **37** | **3.0%** |

Four independent controls, one per slice: 70.0%, 57.5%, 50.0%, 65.0%, for separations of 65.8, 53.9, 49.5
and 65.0 points against a 20-point floor. The instrument discriminates, and the spread across the four is
what a forty-record control costs in precision.

**A drop is clean when it is high-confidence *and* was reached from the abstract. Neither half does it
alone.** The three cells make the conjunction plain:

- read the abstract, and hedged → **4.0%**
- never read the abstract, but confident → **3.9%**
- read the abstract, and confident → **0.3%**

So confidence buys nothing on a title-only verdict, and reading the abstract buys nothing where the model
still hedges; together they drop the contested rate more than tenfold. The single record behind that 0.3%
is the reviewer reaching, not a real miss — a ChatGPT-on-a-medical-exam benchmark defended as "assessing
its potential for higher education testing" — so that cell is effectively clean.

**Which says pass 2 should run on everything, not only on the unsure.** Escalation today is triggered by
doubt, so a record dropped *confidently* from its title never gets a second look — and those are the ones
being contested, thirteen times as often as the ones that did. Confidence measured against a title is not
just uninformative here, it is anti-correlated with correctness relative to having read the abstract. The
fix is the cheap resource: reading the abstract for the other 749 costs about two thirds again on top of
the pass 2 already run, against a corpus where the rate it buys is 0.3%.

**This was measured in four slices, and the first one alone said something different — twice.** With only
`high/title` and `medium/abstract` in hand their rates matched, and what was written here was that the
judge's confidence predicts nothing on the drop side: a generalization to the whole from two of its three
cells, in a paragraph that noted the third was unmeasured. The same partial reading also said `no_ai` had
produced zero contested drops, which the full pass turned into three. Recorded because the shape is
available to anyone reading a partial table, and it is not random which cell is missing: the one left out
is the one that was hardest to reach, which is exactly why it is the one most likely to differ.

**The uniform control was easier than what it was compared against, and the stratified draw confirms
it.** A uniform draw from the kept pool came out 31 high / 8 medium / 1 low, where the dropped records
under review are 44% medium — so the two groups differed in difficulty as well as in verdict. Redrawing
20 high / 20 medium took the control from 70.0% to 50.0%, so the effect was real and worth roughly twenty
points. It changed no conclusion: the separation is 49.5 points, and the arithmetic said in advance that
even rejecting *every* hedged keep would leave 34.5. Worth having as a flag (`--control-strata`), not
worth a run of its own — which is why it rode along with the slice that covered the missing cell.

Note the reviewer scores the *hedged* keeps well below the confident ones (35–50% against 65–77%). That
is the instrument agreeing with the judge's hedge rather than failing, and a pooled control rate cannot
tell the two apart — which is what `score_review.py` splits out.

**Two error shapes among the 37 contested drops, and a rate alone cannot tell them apart.** This is a
reading of all 37 rather than a measurement:

- **In the title-only cell, real misses of a predictable kind**: the title names a *domain* and the
  abstract names a *university setting*. Agricultural planning that turns out to be taught to university
  agriculture students; a literary translation platform trialled on translation students; a voice
  framework deployed in a Master's thesis seminar. Roughly eight of the ten hits in that cell.
- **In the abstract cells, the reviewer reaching** — an HCI review that "covers educational applications",
  a computational-social-science paper that "simplifies learning", an anchoring-bias study whose only tie
  is a college-admissions *dataset*. The prompt says a case must rest on what the record says and that
  reaching means there is none; these are where it reached anyway.

Which is why the two ~4% cells are not the same 4%: the title-only one is mostly the judge's error, the
hedged-abstract one mostly the reviewer's. A single contested rate hides that, and the repair differs —
pass 2 on the title-only records; a stricter reviewer prompt for the rest.

**Which test fired barely matters; whether an abstract was read matters a great deal.** `not_education`
accounts for 31 of the 37 and `no_ai` for 3, but that tracks how often each test fires rather than how
reliable it is: those 3 come from 88 title-only `no_ai` drops, a rate of 3.4% against the 3.9% baseline
for title-only drops of any kind. So `no_ai` asserting absence from a title — the failure the rubric was
rewritten three times to stop — is no more common than every other title-only mistake. The guard in that
test works about as well as a guard can; the residue is the cost of judging a title.

**What the drop list holds, now counted rather than estimated.** 37 contested records in 1219, listed in
`contested.tsv` worst cell first. The two-slice extrapolation had predicted about 42, most of the excess
coming from the first slice's `high/title` rate (4.4%) sitting above the full cell's (3.9%).

**The sort's ordering matches contestedness, which the partial data had denied.** `least_defended` ranks
by confidence then source, ordering the cells medium/abstract, high/title, high/abstract — and measured
contestedness runs 4.0%, 3.9%, 0.3%, the same order. The gap between the first two is noise either way;
what the sort gets right, and all that the data supports, is putting the clean cell last.

## Escalating every drop, and what that cost

The review's finding — a drop is trustworthy only when confident *and* made after reading the abstract —
argues for one change: escalate every dropped record to pass 2 rather than only the ones the model
doubted. `needs_escalation`'s third trigger dropped its confidence qualifier, and the 749 title-only
drops went through pass 2.

| | before | after |
|---|---:|---:|
| kept | 3095 | 3230 |
| dropped | 1219 | 1084 |
| unknown, kept anyway | 73 | 138 |
| **records needing a person to look** | **37** | **14** |

135 records rescued, and **23 of the 37 hand-check items resolved themselves** — escalation kept them
with nobody reading a word.

**The two instruments agree, which neither could establish alone.** Of the 29 title-only drops the
reviewer had made a case for, pass 2 rescued 23 (79.3%); of the 720 it had not, 112 (15.6%). A 63.8-point
gap between two questions asked in opposite directions — *make a case for this* against the original
off-topic rubric — neither seeing the other's output. `check_escalation.py` is that comparison, and it
carries the negative control: rates within 20 points would mean the review's flags said nothing about
what a second look would find, and would not say which of the two was at fault.

**Escalating changed what pass 2's prompt had to say, and forgetting that was a bug.** Pass 2 opened by
telling the model that *"the titles of the records below said too little to judge them from"*. True while
escalation meant doubt; false for every record the new rule sends, which arrives with an informative title
that was confidently judged. The prompt was instructing the model to discount the evidence that had been
working. It was caught by one record — a paper whose title named its subject plainly, kept because its
abstract was "too brief to tell what the work was about" — and after the fix that record came back a
confident, correctly-reasoned drop.

The general shape is worth more than the instance: **a rule change that alters which inputs reach a
prompt can falsify the prompt**, and nothing links the two. The rule lives in Python and the claim lives
in a string several hundred lines away.

**What escalation costs, beyond the compute.** Pass 2 sees strictly more text than pass 1 — it is given
the title too — but that does not make its verdict strictly better. A thin abstract beside an informative
title can dilute rather than add, so the prompt now says to judge from whichever says more. And the
residual failures are *invisible afterwards*: a record wrongly rescued rejoins the kept corpus and appears
on no hand-check list ever again, where a wrong drop stays in `dropped.tsv` where somebody can find it.
Reading the 47 rescues the reviewer could make no case for, roughly ten are keeps on a stated inability to
tell the level — "level unspecified", "unspecified student level" — of which one has *School Level* in its
own title. That is the same failure the prompt fix addressed, on the axis it did not reach.

## Asking what a record says, once deciding stops working

**The judge's shape is right for discarding and wrong for keeping.** A drop needs a reason, so every drop
carries one and can be audited — which is what the whole review above is. A keep needs no reason at all: a
record survives whenever no test can be positively established. So a study plainly set in a university and
a study whose level is simply never stated are kept by the same rule, and afterwards nothing distinguishes
them. The corresponding audit cannot be run, because there is nothing recorded to audit.

`extract_fields.py` asks for fields instead of a verdict — who the work studies, what level it is set at,
whether a *person* is learning, what the AI does, and the words in the text that settle the level. Three
things follow:

- **Extraction is an easier task than judgement**, needing no confidence to assert a negative. `not_stated`
  is a first-class answer, which is exactly what `wrong_level` lacks: that test fails on silence, and
  silence is common.
- **A removal carries its reason.** `level: school, evidence: "TK-12 educators"` is checkable at a glance.
- **Re-filtering is free.** The fields are stored, so a cutoff can be changed and argued about without
  another model call — the opposite of the judge, where every adjustment cost a run.

A 40-record pilot earned the pilot's keep immediately: `level` is reliable and its `evidence` is quoted
from the text rather than composed, while `human_learning` looked wrong about a third of the time — a
knowledge-tracing paper and a study of educator communities of practice both came back `false` where a
person plainly is learning. So that field did not belong in a removal rule on its own, which is a thing
worth knowing before building one rather than after.

### What the full extraction says

1234 unsure keeps. The `level` column is given for both vocabularies, since the second is what the split
was for and the pair is the measurement:

| `level` | first run | after the split |
|---|---:|---:|
| not_stated | 581 | 545 |
| higher_education | 296 | 320 |
| not_applicable | 223 | **152** |
| school | 96 | 101 |
| mixed | 28 | 28 |
| vocational | 10 | 9 |
| professional_training | — | **51** |
| informal | — | **18** |

`not_applicable` fell by 71 and the two new values took 69, which is the split doing exactly and only
what it was added for.

**The evidence field is what makes `level` trustworthy, and it held perfectly.** All 430 positive level
calls — `higher_education`, `school`, `vocational`, `mixed` — carry a phrase quoted from the record's own
text. All 581 `not_stated` carry none. The model never once named a level it could not quote, which is
exactly the instruction, and it is a structural check rather than a spot check: a claim with no quotation
beside it would have been visible without reading a single record.

The cross-tabs agree: `school`↔`school_pupils` 80 of 96, `higher_education`↔`university_students` 259 of
296, `not_applicable`↔`none` 108. And **the pilot's worry about `human_learning` did not survive the full
run** — it splits 181 false against 35 true under `not_applicable`, and 12 false against 279 true under
`higher_education`, so the field carries real signal and the pilot's third was small-sample noise. It is
still the softer of the two, which is why it is used only to corroborate.

### The filter, in tiers

`filter_keeps.py` applies a rule to the stored fields. Tiers, because a single removal count would hide
that they are not equally reliable:

| tier | rule | first run | after the split | |
|---|---|---:|---:|---|
| **A** | `level` is `school` or `vocational` | 106 | 111 | removed |
| **B1** | `level` is `not_applicable` **and** `human_learning` false | 181 | 153 | removed |
| **B2** | `level` is `not_applicable`, uncorroborated | 42 | **2** | **held** |
| **C** | `level` is `professional_training` or `informal` | — | **70** | **held** |
| | **removed in total** | **287** | **264** | |

**B2 going from 42 to 2 is the result.** That was the tier whose errors were false drops, and it existed
only because one value was doing two jobs. Its records did not turn out to be genuinely borderline: they
were mislabelled, and given somewhere correct to go they went there. The two survivors are a
theology-of-education paper with no AI in it at all — which the `no_ai` test catches on other grounds —
and a philosophical piece on the nature of generative AI.

**The net change understates it by an order of magnitude.** 23 fewer records are removed, and **159 of
the 1234 changed fate**. The cell that matters is 58 records the first vocabulary removed and the second
keeps: every one of them had been `not_applicable`, and they are now `not_stated` (53) or
`higher_education` with quoted evidence (5). That is the failure named above, caught — *a level that is
merely unstated being read as inapplicable*, in the one tier where being wrong loses a study. The model
now says it cannot tell, instead of saying the work is not about education, and by the asymmetry this
whole investigation runs on that is the answer that should win.

Movement in full, since a table of two totals hides all of it:

| | → removed | → held | → kept |
|---|---:|---:|---:|
| **removed →** | 223 | 6 | **58** |
| **held →** | 2 | 26 | 14 |
| **kept →** | 39 | 40 | 826 |

**Tier C exists because the split would otherwise have hidden what it revealed.** Giving workplace
training and informal learning their own values takes them out of `not_applicable`, so without a tier of
their own they fall through the filter and are kept in silence — the same invisibility the split was
meant to end, arrived at from the other side. It is held rather than removed, and for a different reason
than B2: **those two ask different questions of the person reading them.** B2 asks *is this label right?*,
which is about the extraction. C asks *is this in scope?*, which is about the review, and nothing in the
apparatus can answer it. `--remove-outside-institutions` is where that answer goes once it exists.

A's removals quote their own evidence — *"secondary-school"*, *"sixth-grade students"*, *"secondary
English classrooms"*. B1's are machine-learning methods papers: explainable-AI dialogue, interactive
machine learning, thematic analysis performed with an LLM.

**B2 is held back because that is where the extraction's errors concentrate**, and its mistakes would be
false drops. Reading the 42, they are a coherent category the vocabulary has no word for: *learning
contexts that are not higher education* — professional coaching, psychotherapist and actor training,
elderly lifelong learning, cochlear-implant rehabilitation, a teachers' community of practice. So
`not_applicable` is the wrong label for most of them, since they plainly are education, while the removal
may still be right for a higher-education scope. That is a judgement about scope rather than an
extraction failure, and it wants a person. One in the tier is simply wrong — *"Exploring the Potential of
ChatGPT to improve experiential learning in Education"*, whose level is unstated rather than
inapplicable.

264 removed of 3230, leaving 2966. **Nothing existing was overwritten**: the filter writes a new
`_filtered.bib` beside the judge's output, so the corpus of record is unchanged until somebody says
otherwise.

### What the split cost, and the two things that had to survive it

The re-extraction was one edit to `LEVELS` and the paragraph explaining it. Two properties were named in
advance as the ones a rewrite could quietly lose, and both were checked rather than assumed:

- **`not_stated` must stay a real answer.** A new value is exactly the kind of addition that tempts a
  model to place a record rather than admit it cannot, and **the first pilot showed precisely that** —
  `not_stated` fell from 17 of 40 to 11. Half of that was legitimate placement into the new values; the
  rest was reviews being mislabelled, one of them into a removal tier. A rule saying a survey has no
  setting of its own recovered them, and the count settled at 14.
- **The evidence rule is the check on the whole field.** A positive level call must quote the text that
  settles it, so a run returning unquoted positives has regressed whatever its distribution looks like.
  It held: 21 of 21 in the final pilot, 0 of 14 `not_stated` carrying a quotation they should not have.

**Three pilots over the same forty records, not one**, and the middle one is why the pilot was worth
running: it looked like an improvement, and its `not_stated` collapse was the failure the write-up had
predicted the day before. A single run would have shipped it.

One batch of ten failed on `"human_learning": unclear` — a bareword where JSON wants a string. The schema
invites it, that field's other two values being `true` and `false`, and ten records die on one malformed
one. Repaired in the parser rather than the prompt, deliberately: the prompt is the instrument, and
changing it mid-run would have discarded forty-five batches to buy what a five-line repair already buys.
The proper fix — three quoted strings, or a nullable boolean — waits for a change worth a new instrument.

## Open: is the off-topic rate too low to believe?

Raised 2026-09-29: the corpus's researchers find the off-topic drop rate suspiciously low. The search may
simply be that good — but nothing here yet measures how many off-topic records the judge *keeps*, so the
low rate is equally consistent with a judge that is too lenient. To do when the dataset is next opened.

The counts per stage, from the files in this directory: 5167 after deduplication, 853 set aside as
unscreenable, 4314 judged, **1084 dropped by the judge** (25%), 264 more removed by the field filter
(`filtered-out.tsv`), 2966 left. The judge's 25% is plausible; the field filter's 264 of the judge's
3230 keeps, 8%, is the figure that looks low (Juha, 2026-09-29).

**But every stage gets checked, not only the filter** (Juha, 2026-09-29). How reliable an AI-based
research pipeline is is itself one of the methodology questions the project is asking, so a measured
error rate per stage is a result in its own right, not only a diagnosis of the suspect one.

Everything measured so far audits the judge's *drops* — the reviewer, the escalation check — because a
drop carries a reason and a keep does not. Nothing yet audits any stage's keeps, nor the filter's
removals. Two checks, **agreed as the design** (Juha, 2026-09-29), to run when the dataset is next opened,
each applied per stage:

- **A hand-checked random sample of what each stage passed on**, by the researchers, who can judge scope
  better than anyone here. The number of off-topic records found among `n` gives a posterior on that
  stage's leak rate directly — with a uniform prior, Beta(`k`+1, `n`−`k`+1) — and even finding none
  bounds it: zero in `n` puts the 95% upper bound at about 3/`n` (the rule of three), so a hundred
  records rules out a leak much above 3%. The same arithmetic applies to a sample of each stage's
  *removals*, for the opposite error.
- **Planted records, as a positive control on each model-driven stage.** Mix records known to be off
  topic into that stage's input, unlabelled, and see whether it removes them: the judge's input for the
  judge, the extractor's for the field filter, so that each measurement is of one stage and not of the
  ones before it. If a stage keeps the planted records, its low removal rate says nothing about the
  search; if it removes them, the low rate is evidence that the search is good. The known-off-topic set
  can be taken from another corpus, or be real off-topic records from this one, found by the samples
  above. They should resemble the corpus's own failure shapes (a term used in another sense, a study
  set outside higher education) — a planted record that is obviously unrelated tests only the easy case.

The sift is deterministic, so planting tests nothing there that its code does not already say; a sample
of what it set aside checks whether its criteria remove records a reviewer could in fact have screened.

## Where this is headed: a `raven.papers` corpus filter

Decided 2026-09-02, and deliberately **not** acted on yet — the AOKK framing is what the calibration is
measured against, and generalizing before it is settled would mean calibrating a moving target. Recorded
here because the seam is visible now, while the code is in front of us, and would have to be re-derived
later.

Nothing about the machinery is AOKK-specific. What is:

| AOKK-specific | Already general |
|---|---|
| `SCOPE_QUESTION` — the corpus's own topic | the two-pass structure: batched titles, then abstracts for the unsure |
| the rubric's three tests and their domain examples | the escalation rule, and its structural half being computed rather than asked |
| | resumable JSONL keyed on citekey; `.bib` in, filtered `.bib` plus reasons out |
| | the title bounds (`MIN_CONTENT_WORDS`, `MIN_CONTENT_DENSITY`), calibrated across five corpora, and the ellipsis rule for a teaser |
| | the review TSV, and the verdict × confidence sort that makes it readable |

**The three tests are the interesting part of the generalization, not the boilerplate.** They are not a
fixed rubric that a second corpus would inherit — they are this corpus's answer to "which ways can a
record be off topic?", and a different boolean search has different ways. What generalizes is the
*shape*: one test per way, each asking for positive evidence of being off topic, with silence keeping. So
the tool's parameter is a list of named tests with their descriptions, and the AOKK three become its
first worked example rather than its schema.

The two corpus-measured constants want deriving from the corpus at run time rather than being carried
across, for the same reason — a corpus whose titles run short would need a different informative bound,
and inheriting 5 would silently escalate everything or nothing.

### What the two days after that changed about the shape

The paragraphs above describe generalizing *the judge*, because on 2026-09-02 the judge was the whole
apparatus. It is not: what emerged is **four instruments asking four different questions**, and the
generalization is the set rather than any one of them.

| instrument | question | what it is for |
|---|---|---|
| `raven-siftbib` | is this record *screenable*? | mechanical, deterministic, no model |
| `judge_scope.py` | is there evidence this is *off topic*? | removes, with a reason per removal |
| `review_drops.py` | can a case be made that it *belongs*? | audits the removals, from the opposite side |
| `extract_fields.py` | what does this record *say*? | makes the keeps filterable at all |

**The judge's shape is right for discarding and wrong for keeping**, which is the finding that produced
the fourth. A drop needs a reason, so every drop carries one and can be audited. A keep needs none — a
record survives whenever no test is positively established — so the keeps are unauditable by
construction, and no amount of improving the judge fixes that. Extraction is the answer, and it is a
different instrument rather than a better rubric.

Five things learned here that a generalized tool should be born with, none of them AOKK-specific:

- **Stamp the instrument into the answers, and name the file after it.** A prompt is what decides what an
  answer means, so answers from before and after a prompt edit are not the same measurement. Without the
  stamp, editing a vocabulary and re-running reports every record as already done and keeps the old
  answers; without the filename, every consumer has to remember to filter, and one of ours did not.
- **A filter's tiers should separate "this is wrong" from "this is out of scope."** Those ask different
  questions of the person reading them, and only the second is theirs to answer. Collapsing them into one
  removal count hides which is which.
- **Escalate every drop, not only the doubtful ones.** Measured here: confidence asserted against a title
  carries no information about whether the drop is right, and the confident title-only verdicts were the
  least reliable group in the output.
- **A closed vocabulary needs an explicit "not stated" value, and a rule that a positive answer quotes
  the text that settles it.** The quotation is a structural check — a positive call with no quotation is
  visible without reading a single record — and it is what makes the field trustworthy rather than
  merely consistent.
- **Do not mix JSON literals with strings in one field.** `true` / `false` / `"unclear"` invites a model
  to drop the quotes on the third, and one malformed field loses a whole batch.

**The reviewer is the piece most worth lifting**, and the least obvious. It is what makes an unattended
classification checkable at all: it asks the opposite question, never sees the verdict it is auditing,
and carries a negative control that says when its own answer means nothing. Everything else here is
machinery; that one is method.

## The run plan, and why sifting comes second rather than first

Decided 2026-09-02. `raven-siftbib --require abstract` would remove 853 of the 5167 records and take
roughly 16.5% off the LLM run, so the tempting order is to sift first and judge less. **It is the wrong
order while the judge is still being calibrated**, and right once it is not:

1. **Calibrate against everything, abstract or no.** A sixth of this corpus is title-only, and that is
   the hardest input the judge will meet — the case where a rubric that reasons from absence invents a
   subject, which is how two of the three rubric defects above were found. Sifting first would take
   exactly those records out of the calibration and leave the judge untested on the inputs most likely
   to break it.
2. **Sift, then run.** The final scoping-review corpus does not want records that cannot be screened,
   so they go before the full pass rather than being judged and then discarded — which also buys back
   the 16.5%.

So the sift is a step in the pipeline and *not* a step in the calibration, and the two pilots deliberately
run against the unsifted corpus.

## The converted ledgers, stamped with digests (2026-10-27)

From 2026-10-27 every `raven-scopebib` answer records a digest of its record as that stage's prompt shows
it, and a run asks again any record whose text has changed since. The ledgers `convert_to_scopebib.py`
wrote predate that, so a run would have read them as answering nothing. They were stamped once, from the
corpus the answers were given about:

```bash
raven-scopebib stamp 00_stuff/rawdata/AOKK/scopebib-2026-10-26/prototype/02-sifted.bib \
    --ledgers 00_stuff/rawdata/AOKK/scopebib-2026-10-26/ledgers
```

Stamped: 4314 title answers, 1876 abstract answers, 1377 reviews and 1234 extractions; a second run
stamped none. The stamp declares each answer to be about the record's text in that file, so the file
had to be the corpus as the answers saw it. Which corpus that was is not recorded — the prototype judged
in September, the conversion came later — but it does not matter here: the August deduplicated file and
the regenerated `02-sifted.bib` render all 4314 answered records identically in every stage, checked
record by record.

**What the stamp buys** is the next run after `raven-fillbib` (`investigations/bib-abstract-fill/`). A
trial on a copy of the ledgers, against the filled corpus: no title answer goes stale, since filling
changes no titles; 209 abstract answers, 82 reviews and 317 extractions are asked again; and the 175
records the fill gave an abstract are new to every stage, the sift having removed them before. Unstamped,
every answer would have been asked again.

The command stays in `raven-scopebib` for any other ledger written before digests, but no released Raven
can write one, so the manual does not describe it.

### The scope, as the team revised it (meeting of 2026-11-03)

**To carry into `aokk.scope.toml` before the full run, which is why the run waits on it.** Decided by the team:

- **Vocational training at an educational institution counts**, which the definition's first rule currently removes.
- **Teacher training and teacher education do not**, student teachers in a university degree included (Juha's
  understanding of the meeting, 2026-11-04). The definition currently names teacher preparation as degree study, so it
  needs an explicit line to the contrary.
- **The focus is the AI agent as the student's interactive learning partner**, in vocational and higher education,
  whatever the authors call it. An agent still only being designed is out.
- **A work placement that is part of a course counts**, if AI is used; staff training in a company does not. Whether that
  excludes only training an employer runs is being asked: the team's labels keep some studies in other professional
  settings, which matches Juha's understanding of the meeting. If it does, `wrong_level`'s wording narrows.

A changed definition makes new instruments, so the probes' title answers do not count toward that run. The team's
labels on the held-for-review tier applied this scope in practice, and read as narrower than the definition in other
ways too, literature reviews among them; those are still to confirm.

**Whether a newer model reads the level better** (2026-11-04, `rerun_extract_on.py`, the unrevised definition): the sheet's
tier came from Qwen 3.6's extraction, where 8 of the 9 studies the team included read `professional_training`. On the 3.8
27B, all 72 records re-asked, 2 of those move to `higher_education`, and so do 2 students the team dropped for other reasons,
with practitioners staying put, so it is not simply calling everything higher education. The other cases are mostly not
misreadings. Most of those abstracts do not say the learners are students: some name a corporate or industrial setting,
which a reviewer settled from the fulltext or the authors' affiliations. Two more follow the definition's own wording,
"psychotherapist training" among its examples. So those records staying *held for a person* is the tool working, and
removing that tier outright would lose them.

**The revised definition on the team's 72** (2026-11-04, the 3.8 27B, the tool end to end; outputs in
`AOKK/scopebib-2026-11-04-held72/`). Against the 68 settled decisions: removed 35 of the 60 the team dropped, sent 21 to a
person, kept 4; of the 8 the team kept, kept 2, sent 4 to a person, removed 2. The workload falls from 72 hand checks to 28.
Both removals of a kept record are ones the team's own rules question: one abstract says employee training, the other
informal learning. The kept drops are two reviews, a conceptual paper, and a study with no AI, kept from its title at medium confidence, the
judge never reading its abstract; the extractor then says it has no agent. **This
is partly fitted**: the definition was written after reading these records, and they are one hard tier, so it says the
definition reads as intended rather than how well it works. The fresh blind sample is the test.

**With medium-confidence title keeps escalated** (`escalate_on`, the same day): 17 more abstracts asked of the 72, and hand checks
fall to 19. Removed 44 of the 60 the team dropped, sent 13 to a person, kept 3; of the 8 the team kept, kept 2, sent 3 to a
person, removed 3. The study with no AI is now removed on reading its abstract. The third removal of a kept record is
another whose abstract names a corporate setting, among those the team is asked about. The three kept drops are the reviews
and the conceptual paper the tags are there to show. The new hold on no learner's agent caught nothing here. The same caveat
holds: partly fitted, and one hard tier, where escalation asks a larger share than it would on a whole corpus.

**After the team's answers of 2026-11-05** (2026-11-06, same model; outputs in `AOKK/scopebib-2026-11-06-held72/`). The team
answered five of the questions: student teachers are students and stay in, whatever they study; literature reviews are out,
having no empirical learner-AI interaction; a perceptions study is in if its learners interacted with an AI; a mixed sample
is out where its results cannot be said to apply to students; whether an adaptive tutor that does not converse counts is
still open. The definition follows: only practising teachers are removed, reviews are removed by rule, attitude studies
whose learners have not used the AI are removed and those that do not say go to a person, and a mixed sample goes to a
person. Against the 70 decisions: removed 49 of the 60 the team dropped, sent 10 to a person, kept 1; of the 10 the team
kept, kept 1, sent 6 to a person, removed 3. Hand checks fall from 19 to 16, and outright disagreements from 6 to 4.

- **The reviews are now removed, by the rule**, and the conceptual paper by the judge: the three kept drops of the run
  before.
- **All three removals of a kept record are ones the team's answers have not reached yet**: two whose abstracts name
  workplace training and one naming informal learning. They follow the scope as written; whether the team's keeps or the
  scope wins is on the question list.
- **Five of the six kept records sent to a person are held as professional training** (performers, a professional
  development centre, a corporate setting, therapists in training). If only employer-run training is out, as asked, most
  of these come back.
- **The one kept drop is a new kind**: an embodied agent that a teacher operates in real time, so no AI is acting on its
  own. Nothing in the definition says so yet.
- **The perceptions rule costs nothing here**: of 16 records extracted, 5 are perceptions after use and none leave the use
  unstated.

**A what-if for the open questions** (2026-11-06, the same 72; outputs and the variant definition in
`AOKK/scopebib-2026-11-06-held72-whatif/`, nothing tracked changed): only training an employer gives its own staff is out,
a practitioners' course from a centre, association or school that is not their employer is in, and an agent a person
operates in real time counts as no AI. Hand checks fall from 16 to 10; of the 10 the team kept, 5 are kept (from 1), 1 goes
to a person (from 6), and 4 are removed (from 3: the corporate-context one now goes by the judge). Disagreements rise from 4
to 6, one of them a borderline conceptual paper that the judge kept this time and removed the last.

- **The human-operated agent changed nothing**, because the judge kept that record from its title at high confidence and
  so never read the abstract, which says the educators role-play the patient in real time. A high-confidence title keep is
  not escalated, so a definition change that only the abstract can show does not reach it.
- **So it is an extractor field instead** (`agent_operator`, with a hold rule until the team decides), extraction
  reading the abstract of every kept record. On the 72 (the base run, re-extracted) it marks that record `human` and no
  other; the record goes to a person, though here by the earlier rule on professional training, which matches first.
  Against the team: removed 49 of 60 drops, 11 to a person, none kept; hand checks 17, disagreements 3.

**The meeting of 2026-11-06** (the maintainer and the team leader), settling the what-if's questions:

- **Employer-run training is out**, as the what-if had it: a practitioners' course from someone other than their employer
  stays in.
- **Therapists in training are in**: people training for a profession are students.
- **Student teachers' practice period at a company is in**, being part of their programme.
- **Teacher education at an educational institution is in, whoever takes it**: student teachers, and practising
  teachers taking a teaching qualification there, as in vocational teacher education. **Practising teachers'
  professional development outside an institution's programme is out** (`teacher_learning = professional_development`
  removes). **Practising teachers on an institution's continuing-education course** (täydennyskoulutus) go to a person
  (`teacher_learning = continuing_education`). The maintainer clarified this the same day, after a
  first reading that put qualification and continuing education out.
- **An agent doing a teacher's office work is out** (filling in a curriculum, planning documents, administration), even
  when a student teacher uses it: it is not helping anyone learn.

**The 72 under the settled definition** (2026-11-06, outputs in `AOKK/scopebib-2026-11-06c-held72/`). Against the 70
decisions: removed 52 of the 60 the team dropped, sent 8 to a person, kept none; of the 10 the team kept, kept 4, sent 4
to a person, removed 2. Hand checks 13, outright disagreements 2, both removals of records whose abstracts name a
workplace or corporate setting, which the scope excludes and the team kept. **The rules take precedence over the
team's hand decisions** (the team leader, 2026-11-06): a hand-picked set is not guaranteed free of mistakes, so where
the two disagree, the decided rules win. Read that way, both removals are correct, and the 72 leave no disagreement. The human-operated agent is removed by its
rule.

- **The full-text check rarely fires**: of 17 records extracted, it says 2 need the full text, and the team's own column
  says about 7 did, in their words "had to check the whole text", one with no access to the article. They agree on one.
  Part of the gap is the team reading on out of care rather than need, which a rater on the blind sample will show more
  plainly. So far the field is a weak signal, and it reaches only the records the judge kept.

**The blind sample, drawn 2026-11-06** (`draw_blind_sample.py draw ... --seed 17 --rules Rajaus.txt`; the pool run and the
sheet in `AOKK/scopebib-2026-11-full/`, the run's answers counting toward the full run). The pool of 300: removed 144 by
the tool (and 4 already in the team's 72), kept 98, sent to a person 52. Drawn at random within each: 30 removed, 20 kept,
10 to a person, none of them already rated. The sheet carries the team's own four columns, only the decision required and the other three marked optional, and, on a second tab, the
decided rules in Finnish (`Rajaus.txt`), which raters are asked to follow where they and their own reading disagree. Sent to the team the same day; their ratings are expected by 2026-11-11.
Unlike on the 72, the full-text check is the commonest reason for a hold here: 33 of the 52.

**Its ratings came back** as `pool300-blind/sample_filled.xlsx` (scored 2026-12-08 with `draw_blind_sample.py score`):
54 of 60 rated. Removed: 0 of 28 rated in scope, so at most 10.1% of removals are wrong (one-sided 95%). Kept: 14 of 18
rated out of scope. To a person: 1 of 8 in scope. Under the rules of 2026-11-06; the lenient keeps are what the rules
of 11 and 24 November tightened.

- **What it means for the full run**, scaled from the pool to the corpus's 4489 sifted records: about 2200 removed, 1480
  kept and 790 to a person, about 490 of those by the full-text check alone; without it, about 300. That is near the
  thousand the maintainer named as the point to reconsider (2026-11-06). The team asked for those records to be flagged;
  holding them is one reading of that and a tag is the other, which would leave the column for a person to filter
  without putting each record in the hand checks. For the team to choose, with the sample's "to a person" stratum, which
  shows whether those holds were worth reading.
- **An agent a person operates in real time is out**: `agent_operator = human` now removes, among the removal rules so
  that no hold matches it first.
- **A new check: records the abstract cannot settle**, needing the full text, go to a person (`abstract_enough`). It
  mirrors the team's own "was the abstract enough" column in their sheet, which makes that column its first check.

### The run queued next (2026-10-27): a full run with `--fill`

**Decided 2026-10-27: option 1 below**, a full run under the tool's own instruments. Waiting on the LLM
backend, behind the runs already queued.

**The queue, in order (agreed 2026-10-28):**

1. `probe_title_confidence.py` once per model, 300 records each (the plan below, part 1):

   ```bash
   for model in qwen3.6-35b-a3b qwen3.8-27b@q4_k_xl; do
       python investigations/aokk-corpus-scope/probe_title_confidence.py \
           00_stuff/rawdata/AOKK/multisource/tekoalyagentti_tutkimus_deduped.bib \
           --definition investigations/aokk-corpus-scope/aokk.scope.toml \
           --ledgers 00_stuff/rawdata/AOKK/scopebib-2026-10-26/ledgers \
           --require abstract --fill --sample 300 --model "$model" \
           --out "00_stuff/rawdata/AOKK/confidence-probe/${model%%@*}.tsv"
   done
   ```

2. Choose the full run's model from the pilots' comparison and the probe.

   **Decided 2026-11-02 (maintainer): the full run uses Qwen 3.8 27B**, after the probe below. Against Flash Next it
   agrees on 290 of 300 abstract verdicts, is calibrated about alike, and runs about twice as fast here: 4.2 and 6.0 s
   a record for the title and abstract passes, against 6.8 and 15.8 s. Flash Next had been the expected choice, being
   the newest and largest. The team's hand labels score the three models when they arrive. Beyond that, no more time
   goes into choosing a model: the study itself is what has been waiting, on GPU time.
   **The probe's first two results, 2026-11-02** (300 records each; `AOKK/confidence-probe/`). Share of title verdicts the
   model's own abstract pass overturned:

   | title confidence, escalated? | 3.8 Flash Next | 3.8 27B | 3.6 35B-A3B |
   |---|---|---|---|
   | high, no | 6.1% of 99 | 4.2% of 96 | 7.2% of 83 |
   | high, yes | 2.6% of 39 | 4.8% of 63 | 3.4% of 29 |
   | medium, no | 18.8% of 80 | 16.5% of 85 | 11.5% of 96 |
   | medium, yes | 19.4% of 36 | 24.2% of 33 | 19.7% of 61 |
   | low, yes | 28.3% of 46 | 34.8% of 23 | 19.4% of 31 |
   | overturns escalation would catch | 21 of 42 | 19 of 37 | 19 of 36 |

   Flash Next ran on Strata (IQ3_S, `q4_0` KV, 204,800 context, thinking budget 12,288; not in its ledger's header, which
   predates the probe's `--declare`).

   About the same number of overturns, with the 27B's *low* meaning more: on the 3.6, *low* and escalated *medium* are
   overturned alike. Against people, on health education's 81 hand decisions (`score_against_decisions.py`, one run each):
   the 27B agrees outright on 63, sends 8 to a person and disagrees on 10; the 3.6 agrees on 55, sends 9 and disagrees on
   17, removing 12 records the authors kept against the 27B's 6. Those decisions were made on lists a 27B run had sorted, so
   this reference leans toward the 27B; the AOKK team's labels are the fairer test.

3. The full run, below, with `--model judge=M --model review=M --model extract=M` for the chosen `M`; its
   pilot's answers and its probe's title answers count toward it. **The converted ledgers are read-only to the tool, for every
stage**: their instruments are the prototype's, and the definition and model of today make others (checked
2026-10-27: judge `c6ffa8eb`, review `26e2b783`, extract `c24e43c4`, against the converted `0970b39f`,
`8a01b1e4`, `14036139`). So nothing new can be answered into them — not the 1996 keeps never extracted,
and not what the fill changes. The stamping above is what lets `report` and `compare` read them against
the current text; it does not let a run add to them.

What is outstanding, from a dry `report` with `--fill` and the converted instruments named (never
connecting; the ledgers byte-identical afterwards): 175 records new to the corpus (the fill gave them an
abstract) and 209 abstracts whose text changed, for the judge; 35 drops never reviewed; 1996 keeps never
extracted.

The options:

1. **A full run under the tool's own instruments, with `--fill`.** Every stage over the whole corpus; no
   new code; one instrument throughout, the converted ledgers becoming the prototype's side of a
   `compare`. The most GPU time.
2. **Without the fill, extract all 3092 keeps** under the tool's own extractor — the plan of 2026-10-26 —
   and fill in a later full run. No new code; the corpus reported is the unfilled one.
3. **Converted answers where the text is unchanged, the tool's instruments for the rest.** The least GPU
   time, but it needs reading one instrument while writing another, which does not exist, and the reports
   would mix two instruments.

Option 1, the one chosen, as a command:

```bash
raven-scopebib run 00_stuff/rawdata/AOKK/multisource/tekoalyagentti_tutkimus_deduped.bib \
    --definition investigations/aokk-corpus-scope/aokk.scope.toml \
    --ledgers 00_stuff/rawdata/AOKK/scopebib-2026-10-26/ledgers \
    --require abstract --fill \
    --out-dir 00_stuff/rawdata/AOKK/scopebib-2026-10-27
```

The Crossref answers are already in the ledger directory (a copy of
`investigations/bib-abstract-fill/aokk_fillbib_cache.jsonl`), so Crossref is not asked.

**First, a pilot** (decided 2026-10-27): the same command with `--pilot` added, which draws 50 records and
takes the whole new path on the real backend — fill from the cache, sift, and every stage under the tool's
own instruments — before a night is spent on it. Its reports go to `pilot/` under the output directory, and
its answers go to the same ledgers, so they count toward the full run.

**The pilots, run 2026-10-27 with each model** (same 50 records, seed 42; reports in
`00_stuff/rawdata/AOKK/scopebib-2026-10-27-qwen3.6/pilot/` and `…-qwen3.8/pilot/`, with `compare`'s tables
in the latter). Each took about a quarter of an hour, startup included. `raven-scopebib compare`, 3.6
against 3.8:

| stage | measure | records | agreement | kappa |
|---|---|---|---|---|
| judge | verdict | 50 | 0.96 | 0.905 |
| judge | not_education | 50 | 0.96 | 0.891 |
| judge | no_ai, wrong_level | 50 | 1.0 | 1.0 |
| judge | confidence | 50 | 0.68 | 0.36 |
| review | belongs | 29 | 0.862 | 0.696 |
| extract | population | 34 | 0.853 | 0.78 |
| extract | level | 34 | 0.971 | 0.954 |
| extract | human_learning | 34 | 0.912 | 0.463 |

The two verdict disagreements are both 3.8 dropping as not about education what 3.6 keeps (young adults'
mental-health chatbots; a comparison of ChatGPT's factuality). All 16 confidence disagreements go one way,
3.6 medium where 3.8 says high, which changes how much escalates to the abstract pass and to a person.
Each model broke one batch's JSON (a stray quote; two strings for one value), which is what
`agent.parse_json_reply`'s item salvage was added for the same evening.

The pilots also found that a stage on a model an earlier stage had switched to never learned its
instrument, and wrote to `review-None.jsonl` and `extract-None.jsonl`; fixed the same evening, the files
kept in `ledgers/discarded-2026-10-27/`.

**Planned (agreed 2026-10-28): measure whether each model's title-pass confidence means what it says.**
The pilots' confidence gap does not decide the full run's model, because the rules only tell *low* from the
rest: escalation to the abstract pass fires on low (or a thin title, or any test true), and every drop is
decided on the abstract, where medium and high both drop. So the 16 disagreements, all 3.6 medium against
3.8 high, change no verdict; the medium/high split reaches only the reviewer's control draw. What would
matter is whether a model says *low* when its title verdict is going to be wrong — that is what stops a
wrong keep from passing on a title alone. Measured in two parts, the second checking the first:

1. **The abstract-informed verdict as reference.** A few hundred records the title pass did not escalate,
   put through the abstract pass anyway, by both models; for each model and each title confidence, how
   often the abstract overturns the title verdict. A calibrated model is overturned less at high than at
   medium, and its low catches most of the overturns. A probe script rather than a tool change, since the
   tool never asks the abstract pass about a record it did not escalate. One abstract pass per model over
   the sample. Weakness: the reference is the same models with more text, not ground truth.
2. **People, on a stratified blind subset of that sample**, rated in or out of scope without seeing which
   model said what, oversampling the cells where the models disagree; on the order of 40–60 records.
   This is ground truth for part 1's reference, after which part 1 alone can be trusted on the next corpus
   or model. **First, ask the AOKK team (meeting the week of 2026-11-02) whether they screened any records by
   hand**: those are labels already made. They had: the held-for-review tier. **The design for the sample itself is in
   `blind-sample-design.md`.**

## The meeting of 2026-11-11: two rules, and a sample of keeps

The team's answers to the full run's open questions (in the team report beside the run, gitignored): non-empirical
work is out, on the same ground as reviews; an adaptive system working in the background is out, as only direct
interaction with the AI counts; the removals look right, and the keeps are too many. Generative tools and feedback were
left open. Further: full texts are to be judged by an LLM with a subset checked by hand, a second model family is to
read the removals, and more rated records are wanted from both removals and keeps once the rules are frozen again.

**The full texts are retrieved automatically where they are open** (decided by the team; recorded 2026-11-19): those
behind neither a bot check nor a paywall. The rest are listed rather than fetched by other means. The fetcher is
planned in `TODO.md`, *Per-study attributes from the fulltext*, which the health-education review needs as well.

**The two rules**, added to `aokk.scope.toml`, among the removals: `study_kind` anything but `empirical` (a
`not_stated` is left to the other rules), and `agent_kind = adaptive`. Applied to the full run from its saved answers alone
(`AOKK/scopebib-2026-11-11-rules-v2/`, run with the full run's `run.toml` and a closed backend port, so that any
missing answer would have failed the run; none was): removed 2,454 → 3,210, sent to a person 817 → 469, kept 1,215 → 807.
The hand-check pile shrinks because records held for another reason, such as the full-text flag, are removed first
when they are non-empirical or adaptive.

**A blind sample of 60 keeps** from those 807, for the team to tune the rules on (`keeps60-blind/` there;
`draw_blind_sample.py draw ... --quota "kept: conversational=30" --quota "kept: rest=30" --seed 17 --rules Rajaus.txt`,
excluding the 72 and the earlier 60): 30 of the 442 conversational keeps, and 30 of the 350 others (14 feedback, 12
generative tool, 3 not stated, 1 other). The second half says whether the open categories should go; the first, what the
tuned pile still keeps wrongly. `Rajaus.txt` carries the 11.11 decisions, with generative tools and feedback marked
undecided. Sent to the team on 2026-11-12 as `sample-keeps.xlsx`; `draw_blind_sample.py score keeps60-blind FILLED.xlsx`
reads it back.

**Expected next (2026-11-12): rules v2, and probably a new LLM run.** The keeps are too lenient by the team's account,
and tightening them may need more than rules over today's fields: a new field, or a reworded test or extractor
question, changes the fingerprint and is answered afresh. GPU time is the only cost, and the final set comes out more
precise. The keep sample's ratings decide which, before v2 is frozen.

## The meeting of 2026-11-19: the corpus's edges, trends, and how the method differs from PRISMA

**Two corrections to the corpus**, settling questions in `multisource/README.md` (gitignored), *Where the records
came from*:

- **ERIC: 247 records, as Zotero has it.** The chart's 248 was a clerical error, and so were the 46 it marked as
  lost at export, so nothing is missing from ERIC. The chart has been corrected.
- **The excluded ProQuest collection is out**, and with it the 713 corpus records that exist only as copies from it
  (`multisource/excluded-library-only-keys.txt`). Which search produced that collection is no longer known, so it
  has no audit trail. It was meant to have been removed at an early stage, and reached the corpus by being included
  by accident in the Zotero export that was fed to `raven-scopebib`. They come out before the next full run.

**The span, and a new question: trends.** The corpus is meant to cover the start of 2022 to spring 2026. ChatGPT was
released in November 2022, so that span holds nearly the whole history of the topic. That makes an analysis of how
the topics have changed over the years possible, giving an overview of how AI agents have been used in education.

- **Records from before 2022 are strays** the search engines returned against the search's limits. They are
  removed by sifting: `raven-siftbib --where 'year>=2022'` (since 2026-11-20).
- **Year-specific maps** are wanted, by either of two routes: sift by year and import each slice with the existing
  importer, or filter the full dataset by year live in the Visualizer. The second is
  `../../briefs/visualizer-filter-by-date-and-recolour-brief.md`.
- **Grouping the final keeps by LLM**, of the order of 2,000 records, is to be explored, and whether it reports
  better than the map's clusters: `../llm-thematic-grouping/README.md`, *Next: does this scale to a couple of
  thousand records?* Design to be discussed first.

**Full texts** (decided earlier; see the 11.11 section): retrieved for the final keeps, the records that go on
to the detailed analysis. That is likely a substantial subset of the kept and the held together. That the fetcher
sends the corpus's DOIs to an outside service is fine by the maintainer, to be confirmed with the team at the next
meeting. **Settled 2026-11-25** (the maintainer): it is fine, the team having fetched full texts by hand
already, which sends each DOI to the service provider just the same.

**For the methods section: the process differs substantially from PRISMA** (the team's discussion):

- **Screening and eligibility are one step, not two.** Some of the human decisions looked at the full text where
  the abstract did not settle it, fetched as needed.
- **PRISMA assumes otherwise**: that screening is basic mechanical filtering (which is what was feasible when
  PRISMA 2020 was written), that every full text is retrieved and examined, and that full texts are retrieved only
  once screening is complete.
- **The screening rules were not fixed in advance.** They were iterated interactively within that combined loop,
  so the approach is exploratory rather than confirmatory.
- **And the rules may have been shaped by human decisions made against a full text**, which a report of the method
  should say.

## The meeting of 2026-11-24: the keep sample is rated, teachers as users are out, and clusters for the article

**The keep sample is rated.** The team has tuned the rules on the 60-record blind sample of keeps (see the 11.11
section), and the filled `sample-keeps.xlsx` has come back. A copy sits beside the blind key, as
`AOKK/scopebib-2026-11-11-rules-v2/keeps60-blind/sample-keeps-filled.xlsx`; `draw_blind_sample.py score keeps60-blind
FILLED.xlsx` reads it. This unblocks rules v2.

- **Five of the 60 were rated out of scope, one unsure, and the rest in scope.** By stratum: 3 of the 29 rated
  conversational keeps (an upper bound of 24.6%), and 2 of the 30 others (19.5%).
- **Four of the five have the teacher as the subject**, which is the rule the team decided the same day (below).
  The team's reasons, translated:

  | record | stratum | reason |
  |---|---|---|
  | `huang_empowering_2025` | conversational | teachers as the AI's users are what is studied |
  | `shi_investigating_2024` | conversational | the same |
  | `alammari_evaluating_2024` | other (`not_stated`) | the effects of adopting generative AI, from the teachers' point of view |
  | `varella_evaluating_2022` | conversational | the subjects are developers and teachers, not learners; and the context is producing content for XR |
  | `barenji_llm_2026` | other (feedback) | a RAG system evaluated on learners' essays; no interaction |

- **The fifth is an existing rule**: only direct interaction with the AI counts (the 11.11 meeting).
- **The unsure one, `li_eduaimentor_2026`** (conversational), needed the full text, and still does not say the level
  of education: it speaks only of students and learners, who could be in upper secondary school.
  - **A level the record does not state is left in** (the maintainer, 2026-11-24): neither a machine nor a person
    can do anything about it. That is already how `wrong_level` works, being true only when the work is
    *positively* set elsewhere. Upper secondary school is out, and has been since `Rajaus.txt` (*peruskoulu, lukio
    ja muu K-12-taso*); the definition's `wrong_level` and the `level` field carry it.
- **Why the judge kept them: it answered `learner_agent` true for all five**, though that test excludes an AI that
  serves only teachers. Its own reasons show the misreading: *"educators surveyed"* (`alammari`), *"level unclear"*
  (`shi`). So the teacher records are the judge's misses against a rule it already had. `barenji` is different: no
  rule removes one-way feedback, the 11.11 interaction rule being `agent_kind = adaptive`.
- **The extractor's fields separate them where the judge did not**, which suggests two rules for v2:
  - **`focus = system`** (the system's design, or an evaluation of how well it works): all three such records in the
    sample were rated out or unsure (`barenji`, `varella`, `li`), and none in. 54 of the 807 keeps.
  - **`population = inservice_teachers` with `teacher_learning = not_applicable`**, teachers who are not the
    learners: `shi` is one. 20 keeps; the 5 more with `teacher_learning = not_stated`, `alammari` among them, may
    want a person rather than removal. Practising teachers who *are* learning, on a course an institution runs,
    stay in.
  - **`huang` passes both**: the extractor read its population as the students, who did use the GPTs; the team's
    reading is that the instructors' design is what is studied. A borderline case the fields cannot see.
  - **Decided (the maintainer, 2026-11-24): both rules send to a person, as a final spot check, and v2 is rules
    only.** Holds are easy to drop programmatically afterwards. No new LLM run is needed, both rules reading fields
    the run already extracted.
- **The open categories are not where the errors are.** Of the 30 non-conversational keeps, one feedback record was
  rejected, and for lack of interaction, not for being feedback. No generative-tool record was rejected.

**Teachers as the users of the AI are out**, as against pupils or students. Not yet in `aokk.scope.toml`; it goes in
with rules v2.

**A table of the clusters is wanted for the article**: per cluster, its size and its keywords. It becomes an export
in the Visualizer (decided the same day; `TODO.md`, Visualizer, *A table of the clusters*).

**Two views for the Visualizer**: show the purest clusters, and show the largest ones (`TODO.md`, the same item).

**Open: the granularity.** How many clusters do we want? That is the clustering's cutoff parameter, and a sweep over
it could inform the choice.

## The run of 2026-11-25: the ProQuest-only records out, the year sift, and two hold rules

Rules only, as decided on 11.24: no question was asked afresh except the reviewer's control draw, which a changed
corpus draws anew (37 records, answered by the run's own model, `qwen3.8-27b@q4_k_xl`, on LM Studio). In
`AOKK/scopebib-2026-11-25-rules-v3/` (the 11.11 run's directory is the one named `rules-v2`).

- **The corpus**: `multisource/tekoalyagentti_tutkimus_deduped_without_retracted_without_library_only.bib`, the
  previous corpus without the 713 records that exist only as copies from the excluded ProQuest collection (the
  11.19 meeting); 4,449 records, each one byte for byte as before. `--where 'year>=2022'` then sifts the strays
  from before the span (11.19), with the missing abstracts, down to 3,765.
- **The two new rules**, in `aokk.scope.toml`, both sending to a person (11.24):
  - *focus = system*, a study of the system rather than of learners using it: 65 records.
  - practising teachers who are not the learners (*population = inservice_teachers*, *teacher_learning* not
    applicable or not stated): 15.
- **Result: removed 2,588, to a person 495, kept 682.** Of the 11.11 run's 807 keeps, 682 are kept still, 58 go to a
  person (43 by the system rule, 15 by the teacher rule), and 67 are gone, every one of them ProQuest-only.
- **The keep sample's rejects**: `barenji`, `varella` and the unsure `li` are held by the system rule, `alammari` by
  the teacher rule; `shi` was ProQuest-only and is gone. `huang`, which no field separates (11.24), is kept.

## The user's persona prefix in a one-shot prompt (2026-11-11)

**Question:** until 2026-11-11 a one-shot turn without the character card still sent its task as `Juha: You are
screening…`, the user's persona name being prepended to the stored message and again on the wire. The sweep
fingerprint does not cover that prefix. Does dropping it change the answers, which would mean the existing
ledgers no longer describe what the code asks?

The 72 hand-screened records (the 2026-11-06c run, Qwen 3.8 27B), run three ways: run 1 with the prefix, a
replicate with the prefix (`replicate = 2`, so fresh answers), and a run without it. Traces confirmed the prefix
present in run 1 and absent in the third. Verdict agreement with run 1:

| run | agreement | Cohen's κ | removed / to a person / kept |
|---|---|---|---|
| run 1 itself | | | 55 / 13 / 4 |
| replicate, same prompt | 0.86 | 0.62 | 54 / 16 / 2 |
| without the prefix | 0.93 | 0.80 | 57 / 9 / 6 |

The reviewer and the extracted fields show the same order. **Dropping the prefix changes the answers no more
than running again does**; with one run each on 72 records, its being the smaller of the two is within the noise.
So the prefix was dropped from bare turns (`agent.turn(..., use_character_card=False)`), the fingerprint left as
it was, and the ledgers written with the prefix kept. The data is in
`00_stuff/rawdata/AOKK/scopebib-2026-11-11-persona/`, gitignored.

## Files

| File | What it is |
|---|---|
| `judge_scope.py` | The classifier. `--pilot N` and `--thin` are the two calibration runs; a plain run does both passes and writes the outputs. Re-running resumes |
| `make_kept_and_held.py` | A run's keeps and the records it held for a person, in one BibTeX file, the held ones byte for byte from the run's preprocessed corpus: the corpus as it stands if every held record is kept. Written for the 11-25 run's re-import (2026-11-30) |
| `review_drops.py` | The second reader over `dropped.tsv`, asked whether a case can be made *for* each record, with kept records mixed in unlabelled as the control. `--skip`/`--limit` take a slice, `--control-strata` draws the control per confidence level |
| `score_review.py` | Scores a review against the judge's own cells — which drops are contested, and whether the control was easier than what it was compared against. The table in *Reviewing the drops* above is its output. `--contested` also writes the hand-check list |
| `blind-sample-design.md` | The planned test of the revised definition against people: a stratified sample rated without seeing the tool's answers. A draft; nothing has run |
| `convert_team_labels.py` | Turns the team's marked held-for-review sheet into a table of decisions by record. The sheet stays gitignored, as does its table of rows to check (`--flags`) |
| `rerun_extract_on.py` | Asks a model the extractor's questions over the records a decisions table names, through the tool's own stage and ledger, and sets the answers beside what was decided |
| `draw_blind_sample.py` | The stratified blind sample of `blind-sample-design.md`: `draw` takes a run's outcomes, leaves out what people rated already, and writes a shuffled sheet with no trace of the tool's answer, plus a separate key; `score` reads the filled sheet back, per stratum with a one-sided 95% bound, and weighted to the pool. Checked on a dry run over the 72 and a made-up filled sheet |
| `score_against_decisions.py` | How far a run's outcomes agree with a person's decisions, per run: decision against removed, sent to a person or kept, and each outright disagreement listed. Run e's ten known contradictions are its check. For comparing models against people |
| `probe_title_confidence.py` | Whether a model's title-pass confidence says when its title-only verdict will be wrong: a sample asked by the title pass and, every record of it, by the abstract pass, with the overturns counted by title confidence and by whether the tool would have escalated. One model per run (`--model`); answers go to the tool's own ledgers, so they count toward a full run. The opposite question to `check_escalation.py`, which looks at the records that *were* escalated. Part 1 of the plan under *The run queued next* |
| `check_escalation.py` | Whether escalating the title-only drops rescued the records the review had independently flagged. Its negative control is that a small gap would mean one of the two instruments is not working, without saying which. `--rescues` lists where they disagree |
| `extract_fields.py` | Asks what a record *says* — population, level, whether a person is learning, what the AI does — rather than whether it belongs, so the keeps can be filtered on stored fields instead of re-judged. `--pilot N` reads a sample first; `--all-keeps` widens the selection beyond the ones kept on a hedge. Runs as a `raven.librarian.sweep` since 2026-10-20: re-running resumes, failed records are asked again, and a backend that goes away stops the run. `--declare` states backend settings the backend cannot report (the KV cache quantization), which become part of the instrument. `--seed-from FILE` turns an extraction from before the sweep into a ledger, asking nothing |
| `filter_keeps.py` | Applies a rule to those fields, in four tiers, removing two of them and holding the other two for a person. Needs no model, so a cutoff can be changed and re-run for free. `-n` reports what would go; `--remove-uncorroborated` and `--remove-outside-institutions` remove the held tiers too, each of which is a decision rather than a flag |
| `regenerate_reports.py` | Rebuilds every stage's outputs into one directory, numbered by stage — `01-deduped.bib` and `01-dedup-merged.xlsx` through `04-filter-held-for-review.xlsx` — so that listing it shows the pipeline in order. Asks no model: the dedup judge, the scope judge and the extractor are all replayed from their saved state, and it reports any record that has no saved answer. `--format` chooses the tables' format; xlsx by default, these being the files that go to the team |
| `convert_to_scopebib.py` | Converts the saved answers of the judge, the extractor and the reviewer into `raven-scopebib`'s own ledgers, once, so the tool needs no importer for them. Each set is stamped with a hash of the script that made it, at its last commit before the answers were last written, and the conversion checks itself record by record against the prototype's own reading before it reports success. `aokk.scope.toml` is the definition it converts against |

Generated at runtime and **not committed** — they list the contents of a corpus that lives under
`00_stuff/`, which is gitignored research data, and this repository is public:

| File | What it is |
|---|---|
| `pilot-<seed>-<n>.jsonl`, `.tsv` | the random-sample calibration run and its hand-check table |
| `pilot-thin-<n>.jsonl`, `.tsv` | the same over every record with a title under the informative bound |
| `judged.jsonl` | the full run's resumable state |
| `<corpus>_in_scope.bib` | the corpus with the strays taken out, importable into Visualizer |
| `dropped.tsv` | every dropped record with a one-line reason — the reviewable half |
| `drop-review-<from>-<to>.tsv` | one slice of that list re-read by `review_drops.py`, with the control mixed in and labelled only here |
| `contested.tsv` | the hand-check list across every slice: each dropped record a case was made for, worst cell first, the judge's reason beside the reviewer's case, and an empty column to mark in |
| `dropped-before-escalating-titles.tsv` | the drop list as it stood before every drop was escalated to pass 2. Kept because it is what defines which records that run touched, and the review above was measured against it. Superseded as a drop list by `dropped.tsv`, and read only by `check_escalation.py` |
| `extracted-<instrument>.jsonl`, `-traces.jsonl` | the extracted fields per record, and the reasoning traces — one entry per model call, naming the keys that shared it, since a batched call yields one trace for the batch. The name is a hash of the instrument, so a run under a changed extractor writes its own file and reading one run's results is opening one file. Two formats: up to `extracted-446e1705.jsonl` one flat line per record, hashing the vocabularies and the prompt; from the sweep on, a ledger of `{id, v, status, answer}` lines with a header line per run, hashing the model and its quantization too. `filter_keeps.py` reads both. The reference run, seeded into a ledger with `--seed-from` and filtered, gave byte-identical outputs to filtering it directly (2026-10-20). That run was Qwen 3.6 35B-A3B's, by the maintainer's recollection; a 20-record pilot under the sweep on Qwen 3.8 27B agreed with it on `level` for 16, `population` for 14 and `human_learning` for all 20, at temperature 1 with no fixed seed |
| `extracted.jsonl` | the first extraction, from before that naming. Left as it is rather than renamed: it holds answers from two instruments, which is the state the naming exists to prevent, and `filter_keeps.py` says so if pointed at it |
| `<corpus>_in_scope_filtered.bib` | the in-scope corpus with the ruled-out keeps taken out. Written beside the judge's output rather than over it, so the corpus of record does not move until somebody decides it should |
| `filtered-out.tsv` | every record the filter removed, with the fields and the quoted evidence that removed it |
| `held-for-review.tsv` | the tiers held back for a person, sorted by tier: `not_applicable` with nothing corroborating it, where the extraction's errors land when it makes them, and the learning that happens outside an institution, where the scope question is |

**Every table here can be a spreadsheet instead.** Each script that writes tables takes `--format tsv|xlsx|ods`,
and an explicit output path chooses by its extension; every script that reads one accepts any of the three,
so a hand-check list can be marked up in Excel or LibreOffice and read back as it was saved. The work is
`raven.common.tabular`.

**The tables the team reviews carry each record's link and full abstract** — `dropped`, `filtered-out` and
`held-for-review`, as the dedup and sift audits do — so that a record can be judged from the table alone.
The link is the DOI's, else the record's `url`, else empty. In `dropped`, the column saying what the judge
had to go on (none, a teaser, the full text) is `abstract_kind`.

## Reproducing

```bash
B=00_stuff/rawdata/AOKK/multisource/tekoalyagentti_tutkimus_deduped.bib

python investigations/aokk-corpus-scope/judge_scope.py --bib $B --thin        # the thin-title calibration
python investigations/aokk-corpus-scope/judge_scope.py --bib $B --pilot 200   # the random calibration
python investigations/aokk-corpus-scope/judge_scope.py --bib $B              # the full run
```

A plain re-run of the last line replays from `judged.jsonl`, makes no model calls, and rewrites the
outputs — which is how to pick up a change to the filtering or the sort without paying for the run again.

Then the second reader over what it dropped, one slice at a time:

```bash
D=investigations/aokk-corpus-scope
python $D/review_drops.py --bib $B --dropped $D/dropped.tsv \
    --kept $D/<corpus>_in_scope.bib \
    --skip 0 --limit 400 --control-strata high=20,medium=20
```

`--skip` takes the next slice rather than re-asking about one already reviewed, and each run writes a file
named for its slice. The four that cover this corpus, in order, with the seeds they were run under — the
control draw is seeded, so these are needed to reproduce it and not only the dropped side:

| slice | records | control | seed |
|---|---|---|---|
| `--skip 0 --limit 400` | the hedged-abstract cell, and part of title-only | uniform, `--control 40` | 42 |
| `--skip 400 --limit 524` | the rest of title-only | `high=20,medium=20` | 43 |
| `--skip 924 --limit 200` | most of confident-abstract | `high=20,medium=20` | 42 |
| `--skip 1124 --limit 95` | the rest of it | `high=20,medium=20` | 44 |

The first ran before `--control-strata` existed, which is why its control is uniform, and why it is the
slice whose separation is flattered — see *Reviewing the drops*. Give a fresh `--seed` per slice:
repeating one re-asks about the same forty kept records instead of drawing forty more.

Then score them together, and get the list a person actually reads:

```bash
python $D/score_review.py $D/drop-review-*.tsv --dropped --contested
```

Cells first — a drop reached from the title alone and one reached from the abstract are contested for
different reasons, so their rates are reported apart and `contested.tsv` is ordered by which cell a record
came from. Read the control comparison before any of it.

Needs an LLM backend; `--backend-url` and `--model` point it elsewhere. The calibration runs above were
made against `qwen3.6-35b-a3b`, which is the model the numbers in this file describe. So were the full
runs: the model was kept the same throughout the pipeline, the dedup judge, the scope judge and the
extraction alike (maintainer, 2026-10-07).

A hand-check table has an empty first column: put an `x` in it on every row you disagree with. The rows
are sorted so that the cells of verdict × confidence are contiguous, because the two kinds of error are
not equally bad — a false drop loses a study silently, a false keep costs a reader one line — and they can
only be counted separately if they can be read separately.
