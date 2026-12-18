# Sketch: speech synthesis, the JavaScript avatar client, and visibility

**Status: a discussion sketch, on three separate threads** that came up in one conversation (2026-12-07)
and are decided separately. Each section carries its own status line.

1. [Speech synthesis](#1-speech-synthesis) — keeping Kokoro alive, adding engines beside it, Finnish.
2. [The JavaScript avatar client](#2-the-javascript-avatar-client) — why it is pressing, and what Raven's
   avatar has that others do not.
3. [Visibility](#3-visibility) — getting Raven seen, and the installation work that has to come first.

Related: [`emotion-vector-avatar-sketch.md`](emotion-vector-avatar-sketch.md) (the avatar's emotion read
from the model's activations), the roadmap's *JavaScript avatar client*, and in `TODO.md` the Kokoro fork
item with its forced-alignment note (2026-07-28), the bilingual-chat item, and the Finnish demo path.


## 1. Speech synthesis

**Decided** (Juha): Kokoro is kept alive whatever else happens — through upstream if it releases, by
vendoring if it does not; other engines are added beside it, never in its place. **Tentatively scheduled
for early January 2027**: the 3.14/3.15 port, and testing other engines. **Vendoring looks likely soon** (Juha, 2026-12-14): at the
pace of the Finnish work a Kokoro variant of our own will be needed anyway, and it might as well support Finnish and
German too — the vendored copy being where the per-language checkpoints (below, *If it works*) and the fixes
upstream has not taken would live. **How it gets published** (Juha, 2026-12-14): the checkpoints on Hugging Face, where people look for
weights (an account to create), with a model card, starting with v1 once we are satisfied with it; the code on GitHub, a
fork of Kokoro or kikiri ("Fikiri" or "Kikifi"), carrying the checkpoint loader (now the lab's `kokoro-xckpt.py`) as a
first-class part beside the language switch, Python 3.13 to 3.15 support, and no more of the warning about a dropout
that published Kokoro builds into an inference-time LSTM where it does nothing. To check for the model card: the
datasets' terms as they bear on weights (Common Voice forbids re-sharing the dataset, VoxPopuli wants a credit
line), and that only released voices, or ones passing the single-person rule, ship with it. **The VoxPopuli credit,
checked 2026-12-18**: VoxPopuli's data is CC0, "see also European Parliament's legal notice for the raw data"; the
notice (europarl.europa.eu/legal-notice, read from a saved copy, the site refusing automated fetches) authorises
reuse "for personal use or for further non-commercial or commercial dissemination, provided that the entire item is
reproduced and the source is acknowledged", the EU's items marked "© European Union, [year(s)] – Source: European
Parliament", and is silent on training. A model reproduces no item, so the reading here is that the conditions do
not bite; the model card acknowledges the source anyway: "© European Union, 2009–2020 – Source: European
Parliament" (VoxPopuli's recordings span 2009–2020, by its README).
**What to fork** (Juha, 2026-12-14, from what the repositories show): kikiri changed no inference architecture —
its Kokoro fork, `semidark/kokoro`, is upstream Kokoro (with its Python 3.13 support) plus two commits, 26 lines,
registering German; its real work is the training side, a StyleTTS 2 fork rebuilt to train Kokoro's architecture
(17 commits, about 2,800 lines), and its German weights. Upstream Kokoro (`hexgrad/kokoro`) has been quiet since
August 2025. So: **the inference fork is based on `semidark/kokoro`**, German coming with its lineage, and adds
Finnish as a language, the checkpoint loader, Python 3.14 and 3.15, and the dropout fix; offering the Finnish
commit back to kikiri can be asked, though Kokoro, not kikiri, is the name people know. **The training side**:
bug fixes go to kikiri as pull requests (the first, the silent non-load, posted 2026-12-14); if kikiri never
answers, we publish our patched StyleTTS 2 too, since we cannot know that no user will ever want to train, and
the patched code already exists. **Superseded 2026-12-18** (Juha): the training side is vendored into Kokkoro now,
inference and training in one repository, whether or not kikiri answers; pull requests upstream are a courtesy, and
a vendored part can be dropped if its upstream becomes active again, which is not expected (many TTS models of 40M
parameters and smaller have appeared in the past year; Kokoro's 82M is distinguished by its timestamps, and
fine-tuning it for Finnish proved workable). The lab's `briefs/monorepo.md` carries the plan. **The name** must be Kokoro-shaped, with a small edit distance to "Kokoro" so
people make the connection, and type on any keyboard (no *ä*); failing a pun that meets those, a plain
`kokoro-finnish`, for discoverability. **Chosen: Kokkoro** (Juha, 2026-12-14): one edit from Kokoro, the doubled consonant
being the Finnish length contrast our length test checks (*tuli*, *tulli*), with *kokko*, the midsummer bonfire,
inside it. Searching it finds mostly an anime character of that name; Kokoro and its G2P Misaki are named after
anime characters too (their documentation says so), so it keeps the family's convention. A fork can carry its own
name (`gh repo fork semidark/kokoro --fork-name kokkoro`).
**Python 3.13, 3.14 and 3.15, scouted** (2026-12-14; the lab's `kokoro-python-scout.sh`, throwaway venvs, CPU torch
2.15): Kokoro installs, imports, speaks English and phonemizes Finnish through espeak on all three alike. Nothing in
it breaks on the newer Pythons; three packaging matters stand in the way, the same for 3.13 as for 3.15: Kokoro's
own `requires-python <3.14`; misaki's — PyPI's 0.9.4 says `<3.13`, and the repository's `main`, which allows 3.13,
was never released and still says `<3.14`, so Kokkoro needs misaki from git or vendored, pin raised; and
`spacy-curated-transformers` in misaki's English extras, which pins thinc 9 while current spaCy excludes it, so pip
backtracks into an old spaCy without wheels — it serves only spaCy's transformer model (`trf=True`), not the default
English path or the Finnish one, so it becomes an optional extra. The rest (spaCy 3.8.21, thinc, blis, torch,
transformers) has wheels for all three. So "Kokoro supports 3.13" upstream holds only with an unreleased misaki.
The dropout warning did not show in the probe on torch 2.15, though Raven's venv shows it: to look at directly.
**misaki is vendored with Kokoro** (Juha, 2026-12-14): the two are sister packages and belong together as a set, and
misaki's packaging is what blocks. **`spacy-curated-transformers`, what it is for**: misaki needs it only for its
transformer G2P (`trf=True`); Kokoro's pipeline uses the default small spaCy model, and Raven creates `KPipeline` with
defaults, so Raven's speech never uses it — in Kokkoro it becomes an optional extra (**superseded 2026-12-18**, Juha:
Kokkoro drops the transformer G2P altogether, since it cannot install on two of the three target Pythons and nothing
uses it; the lab's `briefs/monorepo.md`). A newer thinc does not help: the
2.x line pip picks pins thinc 9, which current spaCy excludes, and no release supports thinc 10; the line that works
is 0.x, which spaCy's own `en_core_web_trf` 3.8 requires (`<1.0`) and Raven has (0.3.1, thinc 8.3, spaCy 3.8.18), so
misaki's unpinned dependency simply resolves to the wrong line. The 0.x line stops at Python 3.13 (0.3.1 says
`<3.14`; its `curated-tokenizers` 0.0.x has wheels to cp312 only). **For Raven's own 3.14/3.15 port**: the
librarian can use `en_core_web_trf` (`raven/librarian/config.py`, the small model being the default), and that path
meets these pins and missing wheels; Kokkoro does not. **The NLP stack** (2026-12-14): Kokkoro needs Finnish number
expansion too, which picks the grammatical case from a parse, so it depends on an NLP stack, spaCy today
(`fi_core_news_sm`). spaCy is in maintenance mode, carried by one person; its transformer branch is treated as dead
(Juha), and since Raven follows the officially supported Pythons it cannot rest on components that fall behind
them. The watch item, with the canary (spaCy's wheels for Python 3.16) and the leads for Finnish (Turku-NLP,
Stanza), is in Raven's `TODO_DEFERRED.md`.
**Timing, sentence by sentence against a paragraph** (the lab's `kokoro-timing.py`, 2026-12-14; a seven-sentence
paragraph, under one chunk, rendered whole and each sentence alone; stock English Kokoro with `af_heart`, `af_nova`,
`am_echo`, and our Finnish v1 epoch 3 with those and the two blends). Juha's memory, from over a year back: Raven's
lipsync was off when a whole paragraph was fed in, and a voice's speed depends on the text's length, a lone "Hello!"
being the pathological case and a sentence at a time about right. Raven speaks a sentence at a time, which, its
settings editor notes, "gives much better lipsync and better latency than TTS'ing a long text in one go"; and its
avatar shifts the video by a hand-calibrated `video_offset` (−0.8 s, `raven/librarian/config.py`, found with
`raven-avatar-settings-editor`). **The audio does not drift**: the decoder's
output runs a steady 35–68 ms ahead of the timeline the predicted durations give (fitted in 2.5 ms steps on each
sentence's *s*), the same in a paragraph's last sentence as in its first, in every voice and both languages. Kokoro's
own word timestamps assume 3 frames, 75 ms, about 15–25 ms more than measured. So a paragraph's lipsync, if it drifts,
drifts downstream of the audio — in the timestamps' bookkeeping, or the playback — not checked. **The speed does
change**: inside the paragraph `af_nova` and `am_echo` speak 18–34% faster than the same sentences alone in English
(8–13% in Finnish), the blends 11–21% in Finnish; `af_heart` is the exception, about the same in English and 3–14%
slower in Finnish. The last sentence comes closest to its pace alone in every voice (a sentence alone is always the
input's last, which may be why; a guess). A lone "Hello!" lasts 0.8–0.9 s, about 2.5 times its length inside the
paragraph ("Hei!": 0.6 s). Which pace sounds right is for the ear; what it means for Kokkoro is that a sentence at a
time is the pace the voices have alone, and a paragraph reads faster, by an amount that depends on the voice.
**Open**: whether upstream
releases; which other engines, and how Raven picks between them.

### Kokoro is kept alive

Kokoro's voice set is part of the technocultural heritage by now, as much as classic PS1 games are, and that
alone is reason enough to keep it alive (Juha). The voices that matter most:

- **`af_nova`** — Aria's default voice, unofficially. It stays until something that sounds similar and
  performs better comes along.
- **`ff_siwis`** and **`jf_alpha`** — the French and Japanese voices, especially worth preserving for how
  they sound reading English.
  **The same goes for Finnish** (Juha, 2026-12-15): a variant or a few that speak Finnish with an accent are an
  aim of the Finnish release, a feature worth preserving. The accent lives in a voicepack's timbre half (see
  *Speech synthesis*), so these voices ship with their own timbre.
- **`am_echo`** — the voice of Juha's DT character, so part of that character's definition.

**Upstream, as checked on 2026-12-07.** Both `hexgrad/kokoro` and `hexgrad/misaki` merged "Enable Python 3.13"
in August 2025 (kokoro #244, misaki #85), and nothing since. Neither has released it: the latest on PyPI is
0.9.4 for both, from April 2025, still declaring `<3.13`. kokoro has 46 open PRs, misaki 17. Not archived.

That reads as abandoned, but a year of silence no longer settles it: an AI coding session can bring an old
project back the moment a new version is needed, as happened with Juha's own wlsqm and pydgq. So the plan
runs in this order:

- **Nudge upstream, gently, to release what is already on `main`.** A release with 3.13 support is all
  Raven needs to lift its own ceiling one step. Asked on 2026-12-07:
  [hexgrad/kokoro#408](https://github.com/hexgrad/kokoro/issues/408), covering misaki too.
- **Port to 3.14 and 3.15 ourselves, and PR it upstream** — fleet policy wants both, and upstream has done
  nothing there. Doing it ourselves is likely faster than waiting.
- **Vendor only if upstream does not release.** Vendoring is the fallback that keeps the voices alive, not
  the goal.

**The Python range.** Raven's `requires-python` is `>=3.11,<3.13`. The ceiling is Kokoro's released cap,
and lifting it is what the plan above is for. The floor is fleet policy, independent of Kokoro: **3.11 stays
for as long as CPython supports it, until October 2027.**

### Other engines, in addition

Worth testing and evaluating soon (early January, tentatively). The obstacle has been lipsync: it needs
per-word timings and a phoneme string per word, which Kokoro reports and no other engine is known to. The
2026-07-28 note under `TODO.md`'s Kokoro item found that forced alignment (`torchaudio`'s
`Wav2Vec2FABundle`) plus engine-independent G2P covers both, since `lipsync.build_phoneme_stream` already
spreads a word's span linearly over its phonemes. With that, any engine could drive the avatar.

**An engine-agnostic shim, so the API stays the same whichever engine runs** (Juha). Today
`raven.common.audio.speech.tts` wraps Kokoro directly: `TTSPipeline` holds a `kokoro.KPipeline`, and the
server module and its config (`kokoro_models`) reach Kokoro through it. Its public functions —
`load_tts_pipeline`, `get_voices`, `synthesize`, `synthesize_iter`, the `prepare` family, `warmup` — are
the API to keep, with one backend per engine behind them. What a backend owes is audio plus `WordTiming`s:
from the engine where it reports them, as Kokoro does, and from forced alignment where it does not. Open,
for whoever specs it: how voices are named across engines (a character's voice has to say which engine it
belongs to), how each engine's language codes map onto Raven's, and how the config picks an engine.

**Finnish is blocked on this.** No Finnish-capable TTS, no Finnish as a supported language. What an engine
needs, to qualify (Juha):

- **Clear Finnish pronunciation.** An engine that mispronounces is no use, whatever else it offers.
- **A female voice**, for Aria, and **voices of both genders**, so characters can be configured.
- **Preset voices.** Voice cloning may be on offer, but it is not the point: Raven's characters are
  original, not likenesses of real people, so an engine that has voices only by cloning a recording does
  not qualify — **unless the recording is from Kokoro** (Juha). A clip of `af_nova` as the reference would
  give Aria a Finnish voice cloned from her own, so she would sound like herself in both languages. Untested,
  and the question is the first requirement again: whether a voice cloned from an English reference speaks
  clear Finnish. An accent carried across is fine as long as the speech is clear (Juha) — but other users
  may want a native-sounding voice, so this can be one option and not the only one.
- A bonus: several voices per gender, or knobs that shape a voice.
- **Not an operating system's own voice.** Linux is Raven's primary platform and has no standard TTS core,
  so the voices Windows and macOS ship with (such as Windows' Finnish Heidi) cannot be relied on.

**The lead carried forward** (Juha, 2026-12-07): **a voice-cloning engine plus a reference clip.** The
Chatterbox test below found the approach sound and the engine's Finnish wanting — so the search is for a
cloning engine whose Finnish is clean, fed by a blend of speakers or a Kokoro prompt as worked out there.

**A second lead: train Kokoro itself in Finnish.** Checked 2026-12-07:

- **Feasible in principle.** Kokoro is StyleTTS 2 with an ISTFTNet decoder, fine-tuned from StyleTTS 2's
  LJSpeech model, and StyleTTS 2's training code is public (MIT). Its input is IPA phonemes, and its
  114-symbol vocabulary has what Finnish needs (`ː`, `æ`, `ø`, `y`, `ŋ`, `ʋ`); Finnish spelling is nearly
  phonemic, and espeak-ng covers it, so G2P is the easy half.
- **Not released**: Kokoro's own training scripts, and StyleTTS 2's style encoder — the part that turns a
  recording into a voice vector ("decoder only: no diffusion, no encoder release", per the model card).
  Kokoro itself took a few hundred hours of audio and about 1000 A100 hours, roughly $1000.
- **Done for German**: [Thorsten-Voice/Kokoro](https://huggingface.co/Thorsten-Voice/Kokoro) (Apache-2.0)
  fine-tuned the whole network — BERT, predictor, text encoder, decoder — on one speaker's CC0 dataset,
  with [kikiri-tts](https://github.com/semidark/kikiri-tts), a patched StyleTTS 2 fine-tuning recipe,
  and ships a voicepack per checkpoint. German needed forks of `misaki` and `kokoro` for G2P, and a
  workaround for a phoneme (`ʏ`) missing from the vocabulary.
- **The catch is data, and our own rule.** That recipe makes one real person's voice, which the
  single-person rule rules out. **An untested variant**: fine-tune on many Finnish speakers so the network
  learns Finnish, then speak through Kokoro's existing voicepacks — `af_nova` in Finnish, if the style
  vector carries the voice while the fine-tuned layers carry the language. Whether a style vector survives
  a fine-tune that moved the layers it feeds is the open question. A new voice or two coming out of the
  fine-tune instead is acceptable too (Juha), as long as it is a blend.
- **kikiri-tts already does multi-speaker** (read 2026-12-08; Apache-2.0, active). Its workflow is dataset
  preparation, weight conversion, Stage 1, Stage 2, voicepack extraction. Stage 1 trains a multi-speaker
  base — their German one, `dida-80b/kokoro-deutsch-hui-base`, used about 51 hours from 51 speakers (24
  male, 27 female) — and Stage 2 fine-tunes single voices on top, each with an extracted voicepack. So
  the multi-speaker route is the recipe's own Stage 1, and voicepacks can be extracted despite the
  unreleased encoder. Other languages are on its roadmap.
- **The data on hand** (Common Voice 27.0 Finnish, validated): 15.65 h from 253 speakers, plus 6.92 h
  unvalidated. Female 4.97 h from 24 speakers, but 79% of it one woman — capped at 30 min per speaker,
  1.57 h; male 5.31 h from 62 speakers, well spread; 5.37 h with no gender given. About a fifth of the
  German base's 51 hours. Whether a fine-tune gets by on that is open; Juha's comparison is a LoRA on an
  image model, or SFT of an LLM, which work with little data. Crowd-recorded audio may teach the
  microphone along with the language, so filtering matters. Female Finnish volunteers are scarce.
- **Common Voice heard, 2026-12-09** (Juha; verdicts in the lab): one clip each from the 30 speakers with at
  least 5 minutes, who hold 12.3 of its 15.65 h — the other 194 share about 3 h, too little each to judge one
  by one. **Natural register and good quality: 5.2 h female, 4.5 h of it one speaker; 1.8 h male**, from six
  speakers each; another four speakers sit between natural and reading-aloud. Ten genders needed an ear (nine
  unlabelled, one labelled male who is female). Clip-level faults recur — mic clicks at the start and end,
  xruns, clipping — so trimming clip edges and a clipping check belong in the data preparation.
- **More audio to check** (the F5-TTS fine-tune above used both):
  - **VoxPopuli**, EU Parliament recordings 2009–2020: [`facebook/voxpopuli`](https://huggingface.co/datasets/facebook/voxpopuli),
    config `fi` — **27 transcribed hours from 39 speakers** (84 in its card; 39 in the data), CC0 (with
    the European Parliament's legal notice for the raw data). Whether its register suits a lab assistant
    is unknown until listened to.
    Downloaded 2026-12-08 for local listening: four parquet files, with gender and speaker ids per clip;
    the first training shard has **2856 female clips against 1083 male**, the reverse of Common Voice's
    gap. The [legal notice](https://www.europarl.europa.eu/legal-notice/en/) permits reuse "for personal
    use or for further non-commercial or commercial dissemination", crediting "© European Union, [year] –
    Source: European Parliament", and says nothing about AI training or speakers' rights in their voices;
    for a shipped model, the notice's webmaster contact "in cases of doubt" is the way to settle it.
    **Listened to, 2026-12-08**, eight clips from eight speakers: most in "Celestia voice" (parliamentary
    oratory), some with room reverb; one or two of the male clips usable, none of the four female ones —
    though with female clips outnumbering male, usable female speakers are likely to exist.
    **The selection plan, decided** (Juha): **judge speakers, not clips** — register and microphone
    distance mostly stay with a speaker, so one clip per speaker (84 of them, about 15 minutes of
    listening) rules whole speakers in or out. **Before that, filter acoustically** with a non-intrusive
    measure, so only clips past the acoustic bar get listened to. Candidates, untested here: Brouhaha
    (pyannote; per-frame SNR and C50 clarity, built for filtering speech data), SRMR (Falk et al. 2010;
    falls as reverb rises), DNSMOS (Microsoft; predicted quality including noise and reverb). A register
    classifier from a few dozen labelled clips is held in reserve, for if per-speaker judgement proves too
    coarse. The same plan serves LibriVox, with far fewer readers — and Common Voice too, where some
    speakers also use the oratory register (Juha: some people just speak into a microphone like that).
    **All 39 heard, 2026-12-09** (Juha; verdicts in the lab), one clip each, picked by a rough SNR since
    the acoustic-filter tools are not set up yet: mostly loud oratory, but **6 female and 8 male speakers
    in a natural or middle register** — the VoxPopuli candidates. Its gender labels are per clip and
    inconsistent (19 speakers carry both), so genders were settled by ear. Some clips open with the
    chair's English, and a few have equipment glitches: clip-level faults for a recognizer check to catch.
    **The vocal-effort measures track the register heard, in order** (alpha ratio medians: natural −10.6
    dB, middle −10.4, oratory −7.5, very loud −5.3), with wide overlap: good for ordering speakers before
    listening, not for replacing it.
  - **LibriVox**, public-domain audiobooks, likely usable on Juha's prior. The Hugging Face entry the
    F5-TTS card names, `mrfakename/librivox-full-catalog-archive`, is the catalog only, with no audio;
    the Finnish recordings themselves are on [librivox.org](https://librivox.org/), found by language:
    [29 completed books and 1 in progress](https://librivox.org/search?primary_key=22&search_category=language&search_page=1&search_form=get_results&search_order=alpha)
    as of 2026-12-08, much of it Juhani Aho. Readers show only in each book's metadata. Juha's first look:
    at least three female readers (about 80 and 12 minutes in *Juha*, about 2.5 hours in *Helsinkiin*),
    and male readers seemingly dominated by one person — to be confirmed from the complete metadata. **The
    tally, from the LibriVox API** (`/api/feed/audiobooks/?extended=1`, 2026-12-08): **74 hours in 232
    sections by 29 readers, but concentrated** — two readers hold 21 and 19 hours, the next two 7 and 6,
    and only eleven reach an hour. The search page's header counts 29 and 1, but its results list 28
    entries: 16 complete Finnish books, one abandoned (*Viimeinen ottelu*, no audio), and Finnish pieces
    in 11 multilingual collections, about 100 minutes in all. The API's book-level `language` tags those
    collections `Multilingual`, so only the site's language search finds them; section-level `language`
    is unreliable in whole Finnish books, which carry `English` on their sections. Archive.org also has
    the 128 kbps originals beside the 64 kbps files the API links. Which readers are female is for
    listening, not for the metadata.
    **Listened to, 2026-12-08** (Juha; the per-reader verdicts are in the lab): one clip per reader, and
    one per book for the top reader. **Style follows the book as well as the reader** — the top reader is
    careful in three books ("prioritizes clear pronunciation over sounding natural"), theatrical in two
    and natural in two — so the unit of selection is a reader's book. **Natural delivery with no quality
    complaint: about 13 h female and 10.5 h male**, two voices carrying most of each half. The rest is
    careful, theatrical, announcer-like, or recorded with what sounds like an overzealous noise canceller
    — the second reader, 19 h, among them, in both books heard.
    *Liian paha sappi*'s six readers are not native speakers (five minutes in all). Some voices are
    brighter than others; not split on that yet. Two readers credited on one book turned out to be one
    voice, by six sampled sections, so LibriVox has 27 voices, not 28.
  - **No non-commercial terms, decided** (Juha, 2026-12-08): research and personal use would be covered,
    but corporate partners would not. That excludes the two largest Finnish sets found:
    [Nord-Parl-TTS](https://huggingface.co/datasets/Aalto-Speech-Synthesis/Nord-Parl-TTS) (Aalto, 900 h of
    Parliament speech filtered for TTS; CC BY-NC-ND, gated, revocable) and
    [Lahjoita puhetta](https://www.kielipankki.fi/news/donate-speech-corpus-available-for-research-use/)
    (Kielipankki, ~3600 h of colloquial speech from 20,000+ speakers; academic, non-commercial).
  - **[YodaLingua-Finnish](https://huggingface.co/datasets/Thomcles/YodaLingua-Finnish) qualifies**:
    194 h, 2130 speakers, 24 kHz, CC-BY-4.0, gated by request. Its card names no source for the audio;
    transcripts are machine-made though the field says "ground truth", and the audio was denoised, which
    may leave artefacts. Unheard so far. **Its provenance is the open question**: if the audio was
    scraped, the uploader could not license other people's recordings, and the CC-BY label would mean
    nothing. **Skipped for the first version** (Juha, 2026-12-08); asking the uploader can come later.
- **The data on hand, 2026-12-08**: Common Voice (15.65 h validated, plus 6.92 h unvalidated),
  VoxPopuli (27 h), LibriVox (74.1 h; downloaded and verified into the lab, 232 files at 128 kbps).
- **Speakers, and the training set's consistency** (Juha): at least a rough male/female split, ideally
  stratified by speaker, and then **similar voices grouped**, since timbre varies between speakers and
  the training set should be consistent. The ids are already there — Common Voice and VoxPopuli carry
  a speaker id per clip, VoxPopuli a gender too, Common Voice a gender for about two thirds of its
  hours; LibriVox names readers per section, and 205 of its 232 sections have one reader (the rest,
  mostly *Ruhtinas*, 4.8 h with two, need diarization or dropping). For grouping by timbre, one
  speaker embedding per speaker, clustered (SpeechBrain's ECAPA, for one). For Common Voice's missing
  genders, pitch alone does not decide it — some women have a low voice (Juha) — so a classifier on
  the same embeddings, with the uncertain ones settled by ear.
- **LibriVox needs cutting into clips, which needs a forced aligner for Finnish.** Sections run a median
  of 18 minutes and up to 65, and training wants clips of a few seconds with exact text; the books'
  texts are on Project Gutenberg. Surveyed 2026-12-08:
  - **CTC alignment with a Finnish speech-recognition model, chosen to try first.** The algorithm is
    Kürzinger et al. 2020 (CTC segmentation, built for long audio whose text is only partly right);
    the model, one of at least fifteen Finnish wav2vec2 models on Hugging Face, all Apache-2.0 —
    `jonatasgrosman/wav2vec2-large-xlsr-53-finnish` the most used, Finnish-NLP's 1B ones trained on
    more. Letters suffice for Finnish's near-phonemic spelling, so no pronunciation dictionary.
  - **Fallbacks**: Aalto's [finnish-forced-alignment](https://github.com/aalto-speech/finnish-forced-alignment)
    (MIT; Leinonen, Virpioja & Kurimo, [NoDaLiDa 2021](https://aclanthology.org/2021.nodalida-main.36);
    built on Kaldi, last updated April 2022), and Whisper (MIT) transcripts with word timestamps,
    matched to the text — also a cross-check where the reader departs from it.
  - **Meta's MMS aligner** (torchaudio's `MMS_FA`), the usual multilingual choice: weights CC-BY-NC 4.0.
    Whether that reaches its output — timestamps, not the model — is unsettled (Juha); with open
    options available, not needed.
  - **No Finnish model found for the Montreal Forced Aligner.**
  - **Next, before building anything on it**: align one chapter against its Gutenberg text and listen
    to the clips cut from it. Then a Stage 1 smoke run on Common Voice, whose clips come with
    transcripts — kikiri-tts setup, Finnish phonemes through the symbol map, finite losses — before
    the bigger data preparation.
  - **Done 2026-12-08**: the chapter aligned well by ear once clip ends were padded into the following
    pause; the Stage 1 smoke run (300 clips, 12 speakers, from the German base, on the local AI server)
    trained to a validation loss of 0.315, at about 16–18 s per step of 4 clips once MIOpen's kernels
    were compiled. The plan from there (Juha): **finish the loop on the smoke data** — Stage 2, which
    trains the prosody predictor where Finnish length lives, then conversion to Kokoro format and
    Finnish synthesis — and **cut the natural-delivery LibriVox books into clips**; then speaker
    selection and the training mix in an interactive session; then the real runs. **Training should
    be resumable**, so it can use the local AI server's idle GPU time and pause whenever the LLM is
    needed; at roughly 30 h per epoch, that means resuming mid-epoch. **What kikiri's StyleTTS 2 does
    now**, read 2026-12-08: it saves only at epoch ends (`save_freq`), with weights, optimizer states and
    the epoch and step counters but not the OneCycleLR schedulers (which, it turned out, are never
    stepped: the learning rate is constant); resuming (`pretrained_model` plus `load_only_params: false`)
    restarts at the saved epoch index, which looks like it repeats the finished epoch; there is no signal
    handling. **The fix**: a lab-kept patch to both training scripts that saves every N steps and on a stop signal,
    schedulers and position in the epoch included, and resumes from there; plus pause and resume
    commands. Around a hundred lines, and a test that a resumed run continues where it stopped.
  - **The whole loop runs, 2026-12-08.** Stage 2 on the same smoke data (validation: mel 0.413, duration
    1.283, F0 4.33), the result kept as a Kokoro model file (its five inference modules), a voicepack
    averaged over the 12 speakers with kikiri's extraction, and Finnish synthesized in stock Kokoro
    through the strict loader — which our own checkpoint passes. Two short epochs moved the weights about
    1% from the German base, so the clips test the loop, not the quality.
  - **LibriVox cut into clips, 2026-12-08**: five books by the natural-delivery readers, 17,216 clips,
    15.7 h. Checked by transcribing every clip and comparing with its text: median character error 6.5%
    with the aligner's own recognizer; the bad clips are mostly one- or two-word fragments, so a filter
    on length and error keeps about 14.8 h at trial thresholds (1.5 s, 30%), to be set by ear. The
    recognizers write modern Finnish, so the error rate penalizes old spellings even where the cut is
    right. Whisper (through Raven) cross-checks, as an independent recognizer.
  - **Resumable training, built and tested 2026-12-09** (the lab's `patches/kikiri-resumable.patch`, with
    pause and resume scripts): a resume checkpoint every N steps and on a stop signal, and a resume into the
    middle of the interrupted epoch. Tested unattended on both stages: paused at step 21, resumed at step 21,
    with the iteration counter and the Adam step counters restored (Stage 2's checked on the predictor, which
    that stage steps from the start; the decoder only from its joint epoch), and the epoch finished and
    validated. **The learning rate is flat**: neither training script ever steps its OneCycleLR schedulers,
    which with `div_factor=1, final_div_factor=1` would hold it at 1e-4 anyway. **Juha's stance**: keep the
    constant LR if it works, since compute does not allow re-running the training many times to compare
    schedules; a cyclical LR worked well in his VAE experiments (on MNIST), so schedules are worth trying if
    small-scale tests make experiments cheap. An external RTX 4090 joins from 2026-12-10, which is faster.
  - **Clip filter results, 2026-12-09** (≥ 1.5 s; character error ≤ 30% by both the aligner's recognizer and
    Whisper): **LibriVox**, re-cut from four books (*Satuja* dropped by ear), keeps 11,730 of 14,118 clips,
    **12.1 of 12.9 h**, from three readers (6.0, 5.0 and 1.2 h). **VoxPopuli**, every clip of the 14
    candidate speakers picked by ear, keeps 2,244 of 2,524, **5.9 of 6.7 h**, most of it from five speakers.
    **Numbers written in digits are open**: VoxPopuli's transcripts write them so (208 clips, 0.7 h; LibriVox
    has almost none), and waiving the check for those clips would add 0.3 h. Juha: include them only if they
    can be trusted, since training-data quality comes first.
  - **Numbers written out, heard 2026-12-09** (the lab's `scripts/expand-numbers.py`, verdicts in the lab): digit
    text has to become words in the form said whatever the rule, since espeak-ng would read one form where speakers
    inflect. A first version picking each number's reading by what wav2vec2 heard got 3 of 20 wrong by ear: **the
    recognizer does not hear Finnish case endings reliably** ("kolmekymmene prosenttiin" for *kolmenkymmenen
    prosentin*). Grammar now narrows the case (spaCy's parse: agreement with the noun after, a label in apposition
    after a noun, compounds whose hyphen was dropped), and the recognizer picks among what is left; the two errors
    of that kind are fixed, pinned by tests from the verdicts. Years written out are one word (*kaksituhattayksi*,
    Juha); spoken readings by halves (*kaksikymmentä kaksikymmentä*) are a candidate. **A digit clip goes in only
    if Whisper wrote the same numbers**: VoxPopuli's transcripts drop the thousands in places ("500" for 500 000),
    and 17 such clips passed the plain filter. That keeps 156 of 208 digit clips (0.52 h).
  - **What the same listening showed about VoxPopuli's text** (Juha's verdicts): **the transcripts are not
    verbatim** — words changed, missing or reordered, stutters left out, spoken forms written in standard Finnish
    — within the filter's 30% error; **they hold no colons or hyphens at all** (0 of 9,074 segments), so "EUn" for
    EU:n (449 such tokens in 410 segments) and "11 vuotiaana" for 11-vuotiaana; and **clips can start mid-word**,
    the previous segment's tail. **espeak-ng reads Finnish abbreviations wrongly even when spelled correctly**
    (checked 2026-12-09): "EU:n" comes out *eeuu : än*, "YK:n" *yk : än*, "USA" *usa*, and "EUn" *eun*. So
    abbreviations need the respelling lexicon designed for Raven's normalization layer (below), for training text
    and for runtime alike.
  - **Before the real training run, as of 2026-12-09** (the list Juha and Claude agreed on):
    1. **Digit clips: the `verified` rule, decided** (Juha): a digit clip goes in when the aligner's recognizer is
       within the filter's limit against the written-out text and Whisper wrote the same numbers. If it misfires
       much, inspect samples and decide the next step a posteriori.
    2. **VoxPopuli's edited transcripts, open**: what matters is that text and audio match closely, not that the
       text is correct Finnish. Juha's lead: train on Whisper's transcript, since a slightly misheard word should
       hurt pronunciation less than a missing one.
    3. **The training mix, open**: wanted a principled rule rather than case-by-case choices (Juha), with reader
       616 (LibriVox, *Helsinkiin* and *Rautatie*) represented well enough to generate similar voices from, but not
       so much that the model renders only that voice.
       **Temperature sampling over speakers, agreed**: each speaker gets h^α of its gender's time (the rule
       multilingual training balances languages with; Conneau & Lample 2019, Arivazhagan et al. 2019), only natural
       or middle register by ear, **with a cap on how often a speaker's clips repeat** (Juha: repetition is a known
       data-quality hazard). The lab's `configs/training-speakers.ods` lists the 33 eligible speakers and
       `scripts/mix-table.py` the shares; **men are the bottleneck, 5.5 h against 21.2 h**, so **reader 10131's
       *Ruhtinas*** (natural by ear) was cut and added: 3.69 of its 4.33 h kept by the filter, the men now at **9.2
       h**, reader 10131 at 23% of the men's time at α = 0.5 and 16% at α = 0.3. If quality falls short by ear, the ladder:
       a balanced mix; then a female-weighted one, all of the women's hours and the men repeated to a fixed share,
       one checkpoint still; then a separate women-only fine-tune, a second checkpoint for Raven to pick by voice.
       Whether 5.5 h (or about 10 h with *Ruhtinas*) of male data is enough is to be seen from short comparison
       runs on the external RTX 4090.
    - **Training speed, measured 2026-12-10** (the lab's `scripts/train-bench.sh`: Stage 1 on the smoke data, batch 4,
      the same torch 2.11 and packages): **the personal machine's external RTX 4090, in its clock-limited night mode, takes
      0.89 s per step against the local AI server's 18.5 s, about 21× faster**, against an estimate of 3–5×. And no
      warm-up: 53 s from launch to step 10, steps 10–30 at the settled speed, where the server's first run spent
      about 20 minutes as MIOpen compiled and tuned kernels. In that run the 4090 idled between bursts while the
      training process held one CPU core at 100%, so batch size and data loading are the next things to measure
      (larger batches fit in 24 GB on CUDA; kikiri's batch of 4 guards against a MIOpen hang). **cuDNN's autotuning,
      off in StyleTTS 2, makes training about 9× slower**: 8.2 s per step against 0.89, and 20.5 minutes to step 10
      against 53 s, since it tunes once per input shape and every new utterance length is a new shape; it never
      settles. Its warm-up (12, then 21 s per step) resembles the server's MIOpen warm-up (25, then 50). So StyleTTS
      2's default is right, and the comparison of the two GPUs with it off is fair. **So the real run may belong on the personal machine, in its evening windows**, a run moving
      between the two machines by its resume checkpoint (CUDA to ROCm and back, untested; at 21×, a night on the
      server buys about half an hour of the personal machine, so training on the personal machine alone is the simpler plan, Juha:
      "a possibility it is, at this point"). **Batch 4 is the limit on the 24 GB card**: 8 and 16 run out of
      memory in the decoder, which works on 24 kHz audio; batch 4 gives 4.5 clips per second. Mixed precision is
      the lever left, to judge by ear. **The resume patch passes on CUDA too**, both stages. And **training must
      see one GPU**: Stage 2's DataParallel split each batch over the 4090 and the personal machine's 8 GB laptop GPU and
      ran out of memory; the lab's launcher now exposes only the GPU with the most memory, by UUID.
    - **Where the real run's files live** (agreed 2026-12-10):
      - **The products go to every machine**: the Kokoro-format model file (about 330 MB) and the voicepacks, which
        listening and Raven need.
      - **The full training checkpoints get one backup copy, on the personal machine, with the external GPU**: the
        latest resume checkpoint and the best epoch, 1–2 GB each, so a multi-day run does not exist only on the
        local AI server's disk. **Kept outside that machine's incremental backup** (Juha): files of 1–2 GB saved
        and deleted daily are close to the worst case for a backup whose retention keeps a yearly copy
        indefinitely.
      - **Golden checkpoints, the ones a released voice comes from, go into that backup** for local archival.
      - **Intermediate epochs stay on the local AI server**, pruned as the run goes.
      - **What is publishable eventually goes to GitHub or Hugging Face** (no Hugging Face account yet; this project
        may be the reason to make one).
    - **Also to do** (Juha, 2026-12-09): **an STT comparison on our own clips**, since it drives Raven's voice input
      as well (Raven loads `whisper-base` by default; the lab used `whisper-large-v3-turbo`): `whisper-base`, the
      Finnish fine-tune `Finnish-NLP/whisper-large-finnish-v3`, and probably NVIDIA's Canary-1B-v2 and
      Parakeet-TDT-0.6B-v3 (25 European languages, CC-BY-4.0; a NeMo environment). Measured on LibriVox, in case a
      model was trained on VoxPopuli. **First result, 2026-12-09**: `whisper-base` against `whisper-large-v3-turbo`
      on the lab's clips, character error against each clip's text — LibriVox median 14.1% against 0.0% (all 14,118
      clips the two share; 83% against 96% within the filter's 30%), VoxPopuli 10.5% against 1.6% (2,524). **Turbo it is for Finnish voice input** (Juha), Raven's default
      `whisper-base` having been chosen for English, where it was good enough and much faster and smaller. And **Piper's Finnish *Harri* heard for ourselves**: it was ruled out on
      Hugging Face users' comments, not by ear.
    4. **Clip-level cleaning, decided**: trim clip edges (mic clicks), detect clipping, normalize levels, catch
       clips that start mid-word, and find the chair's English in VoxPopuli clips — seen with speaker 28314, but
       it may be in others too. **Measured and heard, 2026-12-10** (the lab's `scripts/clip-audit.py`, verdicts in
       the lab): clipping is one sitting of one VoxPopuli speaker, every peak at full scale (proposed: drop a
       clipped clip and the rest of its sitting); VoxPopuli's start clicks stand out at about 5 dB above the clip's
       loudest speech peak, LibriVox's do not separate from loud onsets; the end measure finds speech, not clicks
       (one pop in twelve), but showed **VoxPopuli clips cut off mid-word at the end**, the fragment missing from
       the text; and a first-word measure finds mid-word starts only around its middle, short first words
       inflating its top. A fragment measure (an extra token heard before the text's first word) finds 4 of 5
       mid-word starts heard, with false alarms: a pointer for listening, not yet a filter. **LibriVox was re-cut**
       with neighbouring clips meeting at the quietest point between them: a quarter of all cuts moved, starts by up
       to 0.15 s and ends by up to 0.30 s, but none of the four heard to start in the previous word's tail, which suggests those come from the
       alignment placing the start a syllable early (inferred, not checked); on the automatic measures the re-cut is a
       wash (under the same filter it keeps 14,482 clips, 15.74 h, against 14,543 and 15.78 h; wav2vec2 fails 788
       against 769, Whisper 855 against 871), so whether the moved cuts sound better is for the ear: a blind A/B
       set is made (the lab's `samples/2026-12-10-recut-ab`). **Decided, 2026-12-10** (Juha): a clipped clip goes with every clip cut from
       the same recording; clicks above a threshold per pool go, heard at 5 dB for VoxPopuli and 12 dB for
       LibriVox (Common Voice's to set once its pool exists; LibriVox has clicks too, below its threshold
       unheard); and VoxPopuli clips are to be trimmed to the span of their own text, aligned against the clip,
       which should also remove the cut-off ends, leading word-tails and the chair's English.
    4b. **The Common Voice pool, next** (Juha, 2026-12-10): every clip of the 16 eligible speakers, through the same
       checks as the other pools (wav2vec2, Whisper, the filter, the audit), then a listening set around its click
       threshold, since its listening already heard mic clicks at clip edges.
       **Built 2026-12-10**: 6,845 clips, 8.62 h; the filter keeps 6,297 (8.07 h), and trimming them to their text
       (below) takes away 2.37 h of silence around the sentences. The click measure only works before trimming,
       where an edge is still lead-in (on VoxPopuli's trimmed clips its median moves from -27 to -5 dB), so the
       listening set takes clips by the raw measure on a ladder from -30 to 0 dB and gives each raw and trimmed:
       is there a click, and did trimming take it away (the lab's `samples/2026-12-10-commonvoice-clicks`).
       **Heard 2026-12-11**: trimming took away every click and mic bump at both edges, so **Common Voice needs no
       click rule**; what it cannot fix is a recording that stops mid-word (*ylläpitämisee--*), for the edge check.
       **The peak measure is a stopgap** (Juha, 2026-12-11): a click is better recognized by its spectrum (a
       broadband transient, from an FFT) or by an open audio-embedding model, if one exists; or by a small LLM with
       native audio input (Gemma 4's E2B and E4B tiers, too small to be much use otherwise), prompted to describe the
       clip (Juha).
       **Trimming to the text, built** (the lab's `scripts/trim-to-text.py`): each clip's training text aligned
       against it as one utterance and cut as the aligner cuts between utterances, for VoxPopuli and Common Voice
       alike; blind A/B sets made (`samples/2026-12-10-voxpopuli-trim-ab`, `-commonvoice-trim-ab`). The four
       VoxPopuli clips trimmed most lost 1.8–3.0 s at the start, where the official text opens with *Arvoisa
       puhemies* and the speaker did not say it (Whisper heard the chair in another language, then *Hyvät
       kollegat*): the edited transcripts of item 2, which trimming cannot fix where the text is not what was said.
       Whisper can invent words over silence ("Kiitos."), so a Whisper text is trusted only where the aligner's
       wav2vec2 heard the same; here it did (*kitoksia puhemies*). **Maximum paranoia for data cleaning**
       (Juha, 2026-12-11): **check both texts** — wav2vec2 is often bad on Finnish (inflections all over, words
       that are not Finnish), Whisper much better but hallucinating confidently and wrong now and then even where
       it mostly hears right (both missed *homoseksuaalien nuorten*), and the official transcripts are human-
       curated (a *miljardia* the speaker meant but did not say). Seen in VoxPopuli, 2026-12-11: **Whisper wrote
       *Kiitos.* or the like for 28 clips of 5–19 s**, under Whisper's 30 s window, so not a length problem; the
       filter already drops all of them. And **109 clips have an empty official transcript**, also all dropped,
       which Whisper's text could rescue where the checks agree.
       **Whisper is bad at cut-off sentences, and anything that confuses it ends in hallucination** (Juha,
       2026-12-11): so its text is least trustworthy at a clip's edges, where VoxPopuli's cuts fall mid-word
       (whisper_08's invented last word, `listening/voxpopuli-text-choice.md` in the lab, may be one).
       **The text choice, heard 2026-12-11**: on 16 kept clips the referee picked the best text available in 12,
       the worse in one, and in two no text was right; always-official would have been right in 5, always-Whisper
       in about 8. Every text leaves out stutters (*öö*, *ää*, repeated syllables) and breaths, in most clips.
       **Decided 2026-12-11** (Juha): **the referee's pick is VoxPopuli's training text**; an **edge check**
       (the lab's `scripts/edge-check.py`: the first and last words' fit in a word-by-word alignment, which caught
       both of Whisper's invented edge words heard) is to be set by ear (`samples/2026-12-11-voxpopuli-edge-words`);
       a rule for clips where no text is right was tried (the three texts' disagreement) and dropped, as it did not
       separate. **Trimming, heard 2026-12-11** (blind A/B, the lab's `listening/voxpopuli-trim.md` and
       `commonvoice-trim.md`): Common Voice's trimmed clips won all 20 edges; VoxPopuli's won 7 of 10 starts and lost
       5 of 10 ends, cutting real speech (the alignment can finish the text early, at a near-repeat of its last
       word). So **Common Voice is trimmed at both edges, VoxPopuli at the start only**, and every cut is faded
       over a few milliseconds ("whenever processing audio", Juha). **Common Voice is the better-quality
       dataset** (Juha): a semi-controlled setting, volunteers reading exactly the given text and nothing more.
       **The edge check, heard 2026-12-11** (the lab's `listening/voxpopuli-edge-words.md`): a last word fitting
       below -7 was cut off by the clip's end every time (4 of 4), one of two between -4 and -7, none above, so
       **a clip whose last word fits below -4.5 goes** (`clip-filter.py --last-word-logp`; 58 of VoxPopuli's 2,234
       kept clips, 0.21 h); the cut-off ends VoxPopuli's untrimmed clips keep. **First words do not separate**
       (two worst fits said fine, real faults in between), so no rule there. The threshold is VoxPopuli's; where
       Common Voice's and LibriVox's last-word fits fall is to be looked at before applying it to them.
       **LibriVox stays on its original cut** (the lab's `listening/librivox-recut.md`): the re-cut at the quietest
       point between utterances won no pair of twenty and cut a word-final *t* off twice, presumably at the stop's
       closure, the quietest moment near a word's end; so the trimmer's end window now starts 0.1 s past the last
       letter. A final *t*'s burst is a click to any detector looking at the sound alone; **the transcript can
       tell them apart** (Juha): an NLP model, given a mostly correct text, can say whether the word should end
       in a *t*.
       **v1 trains on the personal machine's external RTX 4090** (Juha, 2026-12-11), in windows of about 1.5 h, which are
       easy to find; the maintainer pings when the machine is needed interactively. **The mix is chosen for the
       best training quality the datasets allow** (Juha), from the table on the final hours and a sample of every
       eligible speaker heard side by side.
       **A working female Finnish voice or two is the prize** (Juha, 2026-12-11): the open-source TTS space so far
       genuinely lacks one, and the data leans female (21 h against 9 h). On the male side, v1's samples are to be
       heard beside Piper's *Harri* on the same texts (the lab's `samples/2026-12-09-piper-harri`, from
       `refs/texts.json`).
       **Harri, heard again 2026-12-11** (Juha): acceptable, the `medium` voice above all; a bit machine-like in
       tone, but good Finnish pronunciation. Worth offering in Raven later if the license allows, which first needs
       an aligner in Raven, for engines that give no word timings of their own.
       **Memory, measured 2026-12-11** (the lab's `scripts/memory-fit.sh`, on the external 4090): Stage 1 fits batch
       4 with clips up to 22 s (21.5 GB); Stage 2, with its SLM adversarial training on, fits batch 3 up to 14 s
       (22.6 GB) and not batch 4 at any length; at batch 2 no Stage 2 step completes (every step skipped, cause not
       confirmed). Measuring it found two bugs in kikiri's `train_second.py` that would have stopped the real run at
       joint training's first step (the lab's `patches/kikiri-slm-ref.patch`, on the upstream list). So **no clip
       longer than 14 s**: **LibriVox re-cut into sentences** (its prose had been split at the Gutenberg texts'
       line wraps, so 46% of clips ended mid-sentence, the last word cut off in 7 of 10 heard), long sentences split
       at commas above 160 characters; and **VoxPopuli's clips over 14 s split at their sentences** (the lab's
       `scripts/split-sentences.py`; Juha's choice over dropping them, the men's hours being the bottleneck). The
       sentence cut keeps more of LibriVox (16.3 h against 15.8 h), and its last-word misfits fall from 7.1% to
       0.6%. **The v1 training set** (the lab's `data/training-set-v1`): 18,665 clips, 27.0 h, women 19.0 h and men
       8.0 h; the mix table on these hours and one clip per speaker are the lab's `samples/2026-12-11-v1-speakers`.
       **The speakers, heard 2026-12-11** (one clip each, the lab's `listening/v1-speakers.md`): VoxPopuli
       speaker 197805 dropped (very loud oratory, clipped); clipping below full scale heard in two clips that passed
       the full-scale rule, presumably clipped while recorded and lowered afterwards, beyond repair; hall reverb in
       every VoxPopuli speaker, one more reason for its low weight; Common Voice's largest woman (cea18d12, 2.75 h)
       sounds band-limited with overemphasized treble, possibly 22 kHz sampling, which an equalizer could correct
       (Juha); single xruns in two small Common Voice speakers, left for v1.
       **Cut only at pauses** (2026-12-11): the sentence cut's VoxPopuli pieces all ended inside their last word
       where cut at a split, so `aligner.py` now cuts between two utterances only where the quietest 10 ms between
       them is 25 dB below the recording's speech level, merging them elsewhere, and splits a merged clip over 14 s
       again at its quietest boundary (merging alone had left 22% of LibriVox's hours over 14 s). The pause cut's
       ends heard: all twenty clean (the lab's `listening/pause-cut-ends.md`). **Equalization**: cea18d12 cut 4.3 dB
       above 2.4 kHz, preferred in 9 of 10 heard blind, and a7d5adc3 6.3 dB above 3.1 kHz (the lab's
       `configs/speaker-eq.json`). **The v1 set, rebuilt**: 17,107 clips, 25.96 h (women 18.2 h, men 7.8 h);
       **smoke-tested on the 4090**, Stage 1 at batch 4 (18.3 GB) and Stage 2 at batch 3 with joint training on
       (21.6 GB), both to step 20 on the real lists.
       **The v1 mix** (Juha, 2026-12-11): **α = 0.7, repeats capped at 3×, and a weight per speaker by ear**,
       the share w·h^α (1.5 for great audio and a nice voice, 0.5 for reverb, poor audio or a loud oratory sample,
       1 otherwise; the lab's `configs/training-speakers.ods`): the two LibriVox women take 34% and 31% of the
       women's time, LibriVox's 10131 36% of the men's. 10,901 training entries an epoch. **10131's "slight
       clipping"**: none at full scale (his peaks never pass -3.5 dBFS), but his peaks bunch within a decibel (p50
       -9.7, p90 -8.7 dBFS, against 3 dB for the two women), so presumably a limiter in his recording chain.
       **Estimated time on the 4090** (from the smoke runs): Stage 1 about 0.9 s a step at batch 4, some 40 min an
       epoch; Stage 2 with joint training about 3.9 s a step at batch 3, some 4 h an epoch, so kikiri's 10 epochs
       would be about 7 h and 35–40 h. **Loudness for v2** (Juha): the loud oratory samples, and a soft/loud pair from
       one woman in LibriVox or Common Voice, could teach the model different loudnesses; useful once the style
       vector can be varied in real time from the LLM's activations, v3 at the earliest.
       **v1 Stage 1: 2026-12-11 18:20 to 2026-12-12 01:38, 7 h 17 min** for its 10 epochs, on the personal machine's
       4090 in night mode (1.5 GHz): 2,725 steps an epoch at batch 4, about 44 min an epoch, about 1.0 s a step;
       18.2–18.7 GB. **Validation mel loss** by epoch: 0.282, 0.279, 0.272, 0.274, 0.272, 0.271, 0.264, 0.265,
       0.264, 0.269 — flat from epoch 7, so ten were enough, seven nearly so. Against kikiri's training guide
       (`docs/TRAINING_GUIDE.md`, from Kokoro's English to German): Stage 1 mel loss 0.8 → 0.25 over 10 epochs, a
       plateau above 0.4 a warning sign; their German base ended at 0.3264 (README). Ours started at 0.37, from
       their German base rather than from English, and ended near their healthy end point; mono loss mostly under
       their 0.05, discriminator at their 3.8–4.2, generator about 4 against their 2.5–3.5. Stage 2 then runs epoch by
       epoch, each checkpoint heard before the next, 10 at most (Juha); on 2026-12-12 he let it run on instead,
       every epoch rendered into one listening set as it lands, to compare the epochs afterwards.
       **v1 Stage 2 started 2026-12-12 11:05**, on the same 4090 in night mode: 3,633 steps an epoch at batch 3,
       about 1.85 s a step while joint training is still off (it starts at the fourth epoch), so about 1 h 50 min an
       epoch; 15.9–16.6 GB. Mel loss 0.41 at the first logged step, where kikiri's guide expects about 0.43;
       **validation after epoch 1**: mel 0.330, duration 0.642, F0 2.71. Validation mel by epoch: 0.330, 0.319,
       0.320, 0.307. Joint training (from the fourth epoch) runs at about 3.5 s a step, some 3 h 30 min an
       epoch, with 22.5 GB; the training mel loss jumped from about 0.22 to 0.32 as it started, while the
       validation loss went on falling. At epoch 4 the clones are as weakly distinct as at epoch 2 (13–14 of
       32 nearest their own speaker). Epoch 5: validation mel 0.306, 3 h 29 min. Epoch 6: 0.313, the first rise. **Stage 2 finished 2026-12-14 00:05** after its 10 epochs (paused
       overnight after epoch 6); validation mel 0.310, 0.313, 0.312, 0.310 for epochs 7–10, flat since epoch 5; at
       epoch 10, 14 of 32 clones are nearest their own speaker, as before. **Usable voices at epoch 10** (Juha, 2026-12-14; the lab's
       `listening/perturbed-voices.md`): Kokoro's own `af_heart`, `af_nova` and `am_echo`, ported as they are, "usable
       as-is", with no perceived warble ("there may be a very slight warble - but much less than in
       others") — released voices, which the house rule allows, so v1 has shippable
       voices of both genders. `ff_siwis` next, its warble very slight; `af_sarah` and `bf_emma` borderline;
       `af_bella` warbles noticeably; `am_michael`, `am_adam`, `bm_george` strongly. **The validation mel loss is the wrong yardstick for
       Stage 2's joint part** (Juha, 2026-12-14, on the table): it measures reconstruction against the recording,
       and holds within ±0.004 from epoch 5 on, while the ear, UTMOS and the high band's ripple all move;
       what joint training optimizes (the adversarial and SLM terms) is not in it. By ear, a quick listen: the warble may be getting slightly better at epoch 6, especially near the
       end of a shorter clip, and, as before, the difference is easier to hear in the women's clips than
       the men's; more epochs and the measure to tell.
       **The training mel loss changes target at the joint epoch** (kikiri's `train_second.py`): before it, the
       decoder is frozen and the mel term compares its output with its own reconstruction from the true pitch;
       from then on, with the recording. So its jump from 0.22 to 0.32 is a new yardstick, not a regression;
       the validation loss compares with the recording throughout and is the comparable one. **Every term per
       epoch** (the lab's `loss-curves.py`), epochs 4–6 of the joint stage: the generator objective (5·mel +
       F0 + 20·CE + norm + duration + adversarial + WavLM feature matching) is flat at about 10.1, its mel,
       F0 and norm terms still creeping down while the waveform adversarial term rises (3.03, 3.12, 3.18) with
       its discriminator steady at 3.97; the SLM adversarial pair moves the same way, the generator's loss
       rising (0.33, 0.40, 0.45) and the discriminator's falling (0.47, 0.41, 0.38). The losses alone suggest
       both discriminators gaining on the generator; measured directly (below, on epoch 10), the waveform ones
       turn out not to discriminate at all, and only the SLM one has learned anything — the wrong thing.
       **Heard at epoch 5** (Juha, 2026-12-13; the lab's `listening/perturbed-voices.md`): the length test
       ("Tuuli tuli tulliin") passes "with flying colors across the board", and the Finnish pronunciation is
       right. The clones sound ok; **every other voice has a warble**, worse in later epochs — "like a bad loop
       in a looped sample-based instrument", the right frequency profile with audible temporal seams — which
       has replaced the smoke test's metallic few-millisecond echo, so it may go with more training. Voices
       moved along a principal direction are audibly lower quality, which may be most of why ECAPA calls
       them someone else. **Kokoro's voices carry over**: `af_heart`, `af_nova`, `af_sarah` have a very slight
       warble and are otherwise "*perfect*" — Nova recognizably Nova, "now just pronouncing Finnish
       perfectly"; `ff_siwis` ok-ish, with no French accent, as expected of a checkpoint that speaks only
       Finnish; `am_echo` and `am_adam` a slight warble; `af_bella`, `bf_emma`, `am_michael`, `bm_george` a
       strong one, not usable yet. **Across epochs 1–5** (the global blends; the lab's
       `listening/v1-stage2-epochs.md`): the warble lessens up to epoch 3, then grows again — epoch 4 about as
       warbly as 2, epoch 5 the warbliest — so it turns with joint training, which also starts training the
       decoder and the style encoder. The blend sounds ok, but **one global blend cannot be the only voice
       shipped**: more than one is wanted. **Listening per epoch from here on** (Juha): the epoch set, plus
       the perturbed and blended voices of the latest epoch.
       **Not the style encoder's drift**: a blind A/B at epoch 5 (the lab's `listening/encoder-ab.md`) of the
       blends' timbre from Stage 1's style encoder against epoch 5's co-trained one (half the speakers'
       spread apart) heard no difference for the men and at most a faint lean towards Stage 1's for the women;
       in the men's Lorentz line the warble is strongest in the vowels, and in their other line it is at the
      start more than the end.
       **A warble measure, first look** (the lab's `warble.py`, 2026-12-13): spectral flux folded by position
       within the decoder's 300-sample frame finds **seams at the frame period** in the synthetic audio
       (peak over median 0.25–0.89 dB, against 0.15–0.17 for real recordings and about 0.2 for the same fold
       at an unrelated period, the control), and they **grow when joint training starts** (women 0.25 at
       epoch 3 to 0.77 and 0.66 at 4 and 5; men 0.61 to 0.89 and 0.84), as the warble did by ear. Its rank
       agreement with the warble grades read from the verdicts is still weak (+0.29 over the ten epoch
       groups; epoch 4 above 5, where the ear has 5 the worse), on four clips a group. Harmonic and pitch
       wobble at 4–20 Hz do not follow the grades at all. **On the graded voices of epoch 5** (the clones and
       Kokoro's, 17 groups) no measure follows the grades either (seam +0.06, harmonic +0.13, pitch −0.20),
       and at epoch 6 the seam score jumps to about 1.2 dB for both genders while the ear heard the warble
       perhaps easing. So the frame-period seams are a real artifact that grows with joint training, but not
       the warble heard; the warble still has no measure. Aside, not a result: the women's synthetic voices
       wobble more in pitch at 4–20 Hz than real women's (60–78 cents against 46), the men's not (41–59
       against 62), and the warble is heard more in the women's clips. Two clips a Kokoro voice make the
       per-voice scores noisy (the control scatters to 0.7 dB).
       **UTMOSv2** (Baba et al. 2024, a learned MOS predictor trained on English listening tests; MIT; the
       lab's `utmos-score.py`) is not calibrated for this data — it scores the real recordings lowest of all
       (2.35 women, 2.44 men) — and it orders Kokoro's voices against the ear (+0.40; `bf_emma`, heard as
       strongly warbled, scores highest). It does follow the training: steady through epochs 1–3 (women
       3.15–3.27, men 2.67–2.85), a drop as joint training starts (2.46, 1.80), then a recovery (epoch 6:
       2.57, 2.52), in step with the ear's "may be getting slightly better" at epoch 6. Kept per epoch as a
       general quality trace, a proxy; the warble itself still has no measure.
       **Looking instead of measuring** (2026-12-13): renders of one line from two epochs aligned by DTW (the
       lab's `epoch-diff.py`) differ mostly in slow changes (below about 5 Hz, below 2 kHz), with no fast
       fluctuation that tells epochs 3 against 5 from the ear's equal pair 2 against 4. Two other things
       show. **The model has learned a band limit at about 7.7 kHz**, a cliff 30–40 dB deep that deepens over
       the epochs, where a real LibriVox reader reaches 11.7 kHz; presumably from the training clips
       band-limited at source (VoxPopuli's and some of Common Voice's), not checked. And **the band from 4
       to 7.5 kHz gets rougher with joint training**: its long-term spectrum's ripple goes from about 2.4–3.0
       dB at epochs 1 and 3 to 3.5–3.9 dB at 5 and 7, in both genders, against 2.5–2.8 dB in real speech;
       no fixed spacing (so not a comb of the decoder's 80 frames a second). It fits the warble being heard
       "at a much higher frequency" than the voice, on one clip an epoch so far.
       **Not a subharmonic** (2026-12-14): zoomed in on the first "tuli" of the length test, where the warble
       is strongest by ear, the later epochs show energy between the harmonics above about 1 kHz that epoch
       3 does not; but the halfway point between harmonics is no stronger than the quarter points (−1 to
       −6 dB, every epoch, as in real speech), so it is smearing, not period doubling. **Epochs 6–10 did
       not fix the warble** (by ear), and **epochs 8–10 rush**: the everyday line is about 5% shorter
       from epoch 8 (women 5.45–5.78 s through epoch 7, 5.17–5.28 s after), and the ear hears the pause
       after "Hei!" go; Stage 2 trains the duration predictor, so timing can move between epochs. If
       epochs 6–7 hold up elsewhere, one of them, not epoch 10, is the checkpoint to keep; all ten are kept.
       **The warble lives below 4 kHz** (Juha, 2026-12-14; the lab's `listening/band-split.md`): split at 4 kHz,
       epoch 5's low half keeps the warble where the whole clip has it (strongest in the first "Tuli", in the
       *a* of "kansa" and "kanssa"), while the high half is treble noise in which the warble is not recognizable
       (an echo at the end of the first sentence aside); epoch 3's low half has none. So the rougher 4–7.5 kHz
       band is not the warble, and the search narrows to the voice's own band. **Epoch 3, the last before the
       adversarial training, sounds the best overall** of the blends, while Kokoro's ported voices improved
       through epoch 10: the best checkpoint may differ by voice.
       **Not a short echo either** (2026-12-14): a cepstrum of the first "Tuli" below 4 kHz shows a peak at 25
       samples (1.04 ms) at epochs 5 and 10 and not at 3, but the controls have it too — real recordings (3–5×
       background) and every epoch, both genders, both lines — so it belongs to speech spectra generally
       (presumably the vowels' formant spacing of about 1 kHz), not to the warble. What remains from that vowel:
       its spectrum lines up less well on a pitch-scaled axis at epochs 5 and 10 (frame-to-frame correlation
       0.970 at epoch 3, 0.945, 0.940) while the absolute axis holds (0.93): less harmonic, on one vowel.
       **Which checkpoint** (Juha, 2026-12-14; the lab's `listening/checkpoint-voices.md`; the length test on epochs
       3, 7 and 10): **epoch 3 is the best for Kokoro's voices** — `af_heart` "great, except slight warble at 'ss' of
       'kanssa'", `af_nova` "great", `am_echo` "ok, slight warble during 'kansa, kanssa'" — while epoch 7 is rushed
       and warbly in places, and epoch 10 mixed (`af_heart` "surprisingly good", `af_nova` ok but with lower-quality
       *s*, `am_echo` warbly). The blends warble at all three epochs. Together with the per-epoch listening, the
       warble comes with the joint, adversarial stage, and the best v1 checkpoint is epoch 3, before it, for the
       Kokoro voices; the blends need something more than a choice of epoch.
       **Harmonics in the *s*** (2026-12-14): in Audacity the female blend's *s* and *ss* ("kansa, kanssa") are
       smooth noise at epoch 3 and sharp harmonic lines at epoch 10 (Juha). Kokoro's decoder drives a harmonic
       source with the predicted pitch wherever it exceeds 10 Hz (`voiced_threshod=10`), and noise ten times
       stronger below that, so a voiceless sound is pitched when the predictor gives it a pitch. Captured from
       the model (the lab's `pitch-curve.py`): **for the women's voices the predicted pitch stays voiced through
       the *s* sounds** (100–217 Hz at epochs 3 and 10; the blend voiced through all three at epoch 10), while
       `am_echo`'s *s* is mostly unvoiced (3–7 Hz at epoch 3). It follows the ear in places — `af_heart`'s
       epoch 3 warble at "ss" sits on a voiced 170 Hz, and its epoch 10, "surprisingly good", has the least
       voiced *s* (33 Hz) — and fits the warble being heard more in women's voices throughout. Not known yet:
       whether the pitch targets in training (StyleTTS 2's pitch extractor, in the checkpoint) mark *s* voiced
       too; and this accounts for a pitched *s*, not for the vowels' warble ("Tuli").
       **Speed** (Juha): Kokoro's speed parameter, which Raven exposes, skips words, apparently at random,
       already at 1.2–1.3×, so Raven keeps it at 1.0; slowing down is untried.
       **Next: which part of joint training makes the warble** (agreed 2026-12-14, night). Joint training switches
       on two things at once, so the design is a 2×2 factorial whose two other cells already exist (epoch 3:
       decoder frozen, no adversary; epochs 4–10: decoder trained, adversaries on), and two runs fill it,
       each one epoch from v1's epoch 3 with its optimizer state (the lab's `configs/styletts-fi-v1{A,B,C}-stage2.yml`,
       `patches/kikiri-joint-switches.patch`): **run A**, decoder and style encoder frozen, adversaries on; **run
       B**, decoder trained, no adversary (SLM off by the patch, waveform by `lambda_gen: 0`). Plus **run C**, two
       more epochs with no joint training at all, in case epoch 3's kind of training keeps improving. And **run D**
       (added 2026-12-14), joint training as v1's but with the SLM adversary off, the direct test of the prediction
       from v1's discriminators, and the likeliest v1 candidate if it holds; each epoch's own discriminators are
       measured too (the lab's `variant-disc.sh`). The queue A, B, C, D ends about 23:30. On the
       personal machine in the daytime too, while the maintainer writes (about 3.5 h for A and for B, 3.7 h for C, so
       A–B–C from 10:00 ends about 20:45); each judged by ear on the five-voice length test against v1's epochs 3
       and 10, with the predicted pitch through *s* and UTMOS beside. Hyperparameters come after: whichever
       switch carries the warble is the one knob worth tuning. **Run A's first start** (2026-12-14) silently loaded none of epoch 3's
       weights but the discriminators': Stage 2's epoch checkpoints store each module with DataParallel's `module.`
       prefix, and kikiri's loader, run before the wrapping with `strict=False`, skipped every key; the losses gave
       it away (duration CE 0.10 against epoch 3's 0.025). Fixed in the lab's patch, which now also reports keys it
       cannot load, and the queue checks the first steps' CE. **Freezing the decoder saves no time**: run A trains
       at about 3.5 s a step, as v1's joint epochs did, so the decoder's own update is not what makes joint
       training slow (night mode). **Run B, with no adversary, trains at about 1.5 s a step** against run A's 3.5 (night
       mode): A trains all that B does but the decoder, plus the adversaries, so the SLM adversary — its WavLM
       passes — looks to be what makes joint training slow; run D, which drops only the SLM, will settle it.
       **Run A's measures** (decoder frozen, adversaries on; one epoch from Stage 2 epoch 3): voiced pitch through
       the length test's *s* 0.68 of frames (v1 epoch 3 0.72, epoch 10 0.66), UTMOS median 3.11 (3.02, 2.72), 15 of
       32 clones nearest their own speaker (15, 14); its own SLM discriminator still leans towards the voices that
       warbled in v1, but weakly (Spearman +0.16 against v1 epoch 10's +0.75; at epoch 3, before any adversarial
       training, the discriminators output about 0 throughout). Its validation line (mel 0.336, duration 0.652,
       pitch 2.852, WavLM distance 1.647) is biased: the new WavLM term raised on the validation set's last batch,
       a single clip, after that batch's other losses were summed but before it was counted, so mel, duration and
       pitch read about 22/21 high (about 0.321, 0.622, 2.72); the WavLM figure is not affected. Fixed for B on
       (`squeeze(1)`). **Heard** (Juha, a very quick listen, 2026-12-14): on Kokoro's voices "clean, but brighter
       than ep 3"; the blends "warble and echo" (as epoch 3's warble too).
       **Run B's measures** (decoder trained, no adversary; one epoch from Stage 2 epoch 3): **UTMOS collapses
       to a median 1.19**, against 2.72–3.11 for every other checkpoint measured, while its validation mel loss,
       0.294, is the lowest of any Stage 2 epoch (v1's ran 0.306–0.330; duration 0.619, pitch 2.548, WavLM
       distance 1.617). Voiced pitch through *s* 0.61 of frames, the lowest yet; 15 of 32 clones nearest their
       own speaker. The renders are speech of normal length and level, but their spectrograms show the
       harmonics smeared, with broadband streaks through the voiced stretches up to 8 kHz that epoch 3 and
       run A do not have. So a decoder trained on the recordings' mel alone moves the mel loss the right way
       and UTMOS the wrong way: if the ear agrees, a concrete case of the mel loss not measuring what is wanted.
       Its discriminator check says nothing: with `lambda_gen: 0` and the SLM off, no discriminator trains, so
       B's score as epoch 3's did (about 0 throughout); the same holds for run C. **Heard** (Juha, 2026-12-14):
       "unusable - strong metallic echo", on Kokoro's voices and the blends alike; the ear agrees with UTMOS.
       **So the prediction fails in both cells, for one epoch**: A, with the adversaries on, is clean on Kokoro's
       voices, and B, with none, is not clean but unusable in another way. The decoder trained without an
       adversary breaks the sound within an epoch; the adversaries, at least for that long, do not add the warble
       to a frozen decoder. Run D (decoder trained, waveform adversary on, SLM off) is now the informative one.
       The lab's `listening/joint-variants.md`.
       **Run C's measures** (no joint training, two more epochs of epoch 3's kind): **UTMOS 3.06 at epoch 4 and 3.28
       at 5, the highest of any checkpoint** (v1's epoch 3 3.02, run A 3.11); voiced pitch through *s* 0.83 and 0.79
       of frames, the most of any (epoch 3 0.72); 16 and 14 of 32 clones nearest their own speaker. Validation at
       epoch 5: mel 0.323, duration 0.611, pitch 2.681 (epoch 3: 0.320, 0.620, 2.552). Its discriminators never train,
       as B's. About 1.85 s a step, as B. **Heard** (Juha, 2026-12-14): "In C, Kokoro voices are OK. ep 5 speaks
       faster than ep 4 - on af_nova, a bit too fast. Blends still warble, but fair, since that happened already during
       ep 3." The clip lengths agree: `af_nova` reads the length test in 4.12 s at epoch 3, 4.00 at C's epoch 4 and 3.85
       at 5 (7% faster); `af_heart` 4.50 → 4.28 → 4.22; the blends about 5% faster at both.
       **Run D's measures** (decoder trained, the waveform adversary on, the SLM adversary off; one epoch): UTMOS 2.52,
       the lowest but B's (v1's epoch 10 2.72); voiced pitch through *s* 0.73; 15 of 32 clones; validation mel 0.309,
       duration 0.618, pitch 2.580. Its waveform discriminators score real and synthetic alike at about 0.49, as v1's
       epoch 10 did; the SLM discriminator never trains. Its clips are about as long as epoch 3's (`af_nova` 4.12 s).
       **Heard in blind pairs** (`samples/2026-12-14-variant-pairs`, Juha, 2026-12-14; verdicts in the lab's
       `listening/joint-variants.md`): **D warbles** — more than run A and v1's epoch 10 with `af_heart` (both "a bit
       overly bright"), more than v1's epoch 3 and, a bit, epoch 10 with `af_nova`; less than epoch 3 only with
       `af_heart`; and the women's blend is "about as bad" as at epoch 10. **Run C is the cleanest**: less warbly than
       v1's epoch 3 with `af_heart` ("especially in 'kansa, kanssa'") and than run A with `af_nova` (perhaps slightly).
       **So the 2×2 answers**, for one epoch each and Kokoro's voices: training the decoder is what goes wrong — with no
       adversary it turns metallic (B), with the waveform adversary it warbles (D, as v1's epochs 4–10 with both); a
       frozen decoder with the adversaries on warbles less (A: heard clean at first, but already warbling with `af_heart`
       and `am_echo` on a later listen, Juha, so not worth training further); and no joint training is cleanest (C,
       though it speaks faster each epoch), so C is continued, as run C2, for epochs 6–8 (Juha: "about the last thing
       we can do without catching the warble"). **The prediction from v1's discriminators fails**: the SLM adversary is not
       needed for the warble, since D has it without one; the SLM discriminator's preference for the warbly voices is
       at most a contributor.
       **How did kikiri get its joint training to work?** (Juha's question, 2026-12-14, worth investigating.) Kikiri's
       German fine-tune (`configs/config_german_ft.yml` in kikiri-tts) is our recipe in all but two things: its batch is
       12, ours 3 (what fits the 4090's 24 GB at our clip lengths), and its Stage 2 voices trained on clean synthetic
       audio, one voice each, ours on real recordings of many speakers; both start joint training at epoch 4 of 10, with
       style diffusion off. (StyleTTS 2's own LibriTTS recipe is gentler still: batch 16, joint training from epoch 16
       of 30, after five epochs of diffusion.) **Its checkpoint barely warbles**: Victoria's epoch 10 reading German
       with four voices (`samples/2026-12-14-kikiri-german-warble`) — Victoria, `af_heart`, `am_echo` "ok", `af_nova`
       "maybe a slight warble in 'still'", Victoria with "a slight background hiss" (Juha). So the joint stage itself
       can work; what breaks it here is the batch size, the data, or both. **The batch is the cheaper to test**:
       gradient accumulation on the 4090, four batches of 3 to an update, for kikiri's 12 at about the same time per
       epoch (the local AI server's memory would allow a real batch of 12, but at about 19× the time, which the
       schedule cannot afford; Juha). Accumulation is not quite a larger batch for adversarial training — the
       generator and discriminators still alternate per update — and needs a patch to `train_second.py`. The data
       follows: a joint stage on the cleanest subset (LibriVox only, say).
       **Next, agreed for 2026-12-15** (Juha): the accumulation patch first, then one epoch of full joint training
       from v1's epoch 3 at an effective batch of 12, against v1's warbly epoch 4; then as much of run C2 (run C
       continued, epochs 6–8, no joint training; config and queue entry ready) as the window holds.
       The comparison is on Kokoro's voices: the blends warble from epoch 3 already, before any joint training
       (Juha). If accumulation helps, it goes to kikiri as a pull request (Juha): the lab's
       `patches/kikiri-grad-accum.patch`, run E (`configs/styletts-fi-v1E-stage2.yml`), started 2026-12-15 09:10.
       **Run E, heard** (2026-12-15; ten Kokoro voices, `samples/2026-12-15-kokoro-voices`, verdicts in the lab's
       `listening/kokoro-voices.md`): no warble in `af_heart` ("cleaner" than epoch 3, "no warble in 'kanssa'"),
       `af_nova`, `af_sarah`, `ff_siwis` ("nice accent"), `am_echo` and `am_adam`; a slight one in `am_michael`, perhaps
       in `af_bella`, one in `bm_george` — where v1's joint epochs had graded `ff_siwis`, `am_echo` and `am_adam` slightly
       warbly at epoch 5 and `am_michael`, `am_adam`, `bm_george` strongly so at epoch 10. But several are "slightly
       metallic" (`af_heart` at epoch 3 too), `af_bella` "clearly", `bm_george` "strongly". So the larger batch
       looks to ease the warble; the like-for-like check, E against v1's own epoch 4 (never graded on Kokoro's
       voices), is not yet heard. **It speaks faster** (Juha): 4–18% shorter than epoch 3 in every voice (`af_nova`
       4.12 s → 3.58, `am_echo` 4.43 → 3.78), faster than C's epoch 5 in most, and in several than v1's epoch 10 —
       every continued run speeds up, E the most. Measures: UTMOS 1.94 (against the ear, again), voiced pitch
       through *s* 0.78; its SLM discriminator finds its own clips more real than the recordings (0.68 against
       0.65) and again prefers the warbly voices (+0.65).
       **Kokoro's speed factor fixes E's pace** (Juha, `samples/2026-12-15-kokoro-speed`): slowed to epoch 3's
       length, the pace sounds right, but the pause after a full stop stays short. E predicts the full stops
       shorter (several from 2 frames to 1, 25 ms each), and Kokoro divides each token's continuous duration by
       the factor before rounding it to at least 1 frame (`kokoro/model.py`), so a pause predicted under about
       1.3 frames stays at 1 for factors down to 0.87; the commas kept their 4 frames. Raven speaks a sentence at a
       time, so the pause between sentences is mostly its own gap; inside a sentence the commas carry the pauses.
       **Run F, heard** (2026-12-15; `samples/2026-12-15-kokoro-f`, ten voices at v1's epochs 3 and 4, E's and F's):
       "In set F, the metallic sound of set E is gone. Still speaking fast. Hard to say about warble - at least it
       didn't get worse" (Juha). F's pace is about v1's own first joint epoch's: slower than E in eight voices,
       still 4–9% faster than epoch 3 in all ten, so every continued run speeds up, with or without joint training.
       Its validation pitch loss, 2.49 against v1's epoch 4's 2.60, is not comparable: validation runs the extractor
       on its stored statistics, drifted in the other runs and pretrained in F. Measures: UTMOS 2.22, voiced pitch
       through *s* 0.69. **So the pitch fix earned its retrain** (Juha, the same day): **v1p**, v1 retrained from the
       German base with the pitch extractor held in eval mode in both stages (the lab's
       `configs/styletts-fi-v1p.yml`), started after run C2 was stopped at the end of its epoch 6, "one more data
       point" for the no-joint-training path, its later epochs not worth the time.
       **C2's epoch 6**, the one it got: UTMOS 3.06, voiced pitch through *s* 0.84, 16 of 32 clones (C's epoch 5:
       3.28, 0.79, 14) — and its pace back near epoch 3's (`af_nova` 4.07 s against C's epoch 5's 3.85 and epoch 3's
       4.12; `af_heart` 4.47 against 4.22 and 4.50), so the speed drifts both ways from epoch to epoch rather than
       only faster. **Heard** (Juha, a quick listen): "C2 ep 6 doesn't sound as hurried as the previous one"; the
       warble not worse; the men's blend clearly less warbly than at v1's epoch 10, "arguably apples to oranges".
       **Against epoch 3, its starting point** (Juha, 2026-12-16): the warble gone from `af_heart`'s "kanssa" and
       `am_echo`'s opening "Tuli", `af_nova` about identical, the men's blend's unwanted echo gone though its
       warble remains, the women's blend hard to say (its *s* in "kansa, kanssa" overly loud, like clipping). So
       three epochs without joint training did improve on epoch 3 a little — which makes the no-joint-training
       branch pN worth its place in v1p's comparison.
       **v1p's Stage 2, planned** (agreed 2026-12-15): every earlier variant sat on a decoder trained in Stage 1 with
       the bug, and F changed only the pitch target against D (the warble not clearly less; against E, F also
       drops the gradient accumulation, so E's metallic sound being gone in F does not tell which change
       removed it), so which parts to train is reopened on the fixed base, cheaply: v1p's Stage 2 epochs 1–3 once,
       without joint training (about 5.7 h), then one epoch each branched from its epoch 3 — **pJ**, the recipe as
       intended (full joint training, the fix on; about 3.4 h, the likely shipping path if clean), **pK**, the same at
       an effective batch of 12 (E's half-good result retested), and **pN**, no joint training (C's path; about
       1.9 h) — heard on the ten Kokoro voices against v1p's epoch 3; the best continues a few epochs. Freezing the
       decoder or dropping the SLM adversary waits unless pJ and pK still warble.
       **pK against pJ is compared at equal data** (agreed 2026-12-16): one epoch each, so with a constant learning
       rate pK makes a quarter of pJ's optimizer steps, as kikiri's batch of 12 does per epoch. If pK sounds
       cleaner but less trained, it continues a few epochs from its own checkpoint, which gives the
       equal-updates comparison at its epoch 4; scaling the learning rate with the batch is not the first
       comparison, GAN training being touchy about it. If pK turns metallic and pJ does not, gradient
       accumulation brought E's metallic sound, and its PR is dropped; if pK is no worse than pJ, the PR is
       worth posting as running kikiri's recipe at its own batch size on 24 GB.
       **pJ, heard** (2026-12-16; `samples/2026-12-16-v1p-branches`, twelve voices at v1p's epoch 3 and pJ's
       epoch 4): "I think pJ warbles more" (Juha, a quick listen, across the board). So the pitch fix does not save joint training as the recipe
       has it, at batch 3. **The 25 ms measure's first prediction held**: recorded before the listen and not
       shown to the listener, pJ +0.126 ± 0.005 against v1p's +0.020 (control lag 17.5 ms −0.022 and +0.013);
       UTMOS 2.88 → 1.90 and voiced pitch through *s* 0.64 → 0.47 point the same way. One prediction, so the
       measure is promising across checkpoints, not yet trusted; pK and pN test it again.
       **pK, heard** (2026-12-17; the same set, per voice against v1p's epoch 3): "clearly metallic in most of the
       samples"; warblier in `af_heart`, `af_bella` and `bf_emma`, not clearly warbly in `af_sarah`, `ff_siwis` and
       `bm_george`, slightly in `am_michael` and maybe `am_adam`, and `am_echo` "remarkably clean compared to other
       voices'" (Juha; pJ tagged warblier than v1p's epoch 3 in every voice and both blends). So **our effective
       batch of 12 brought E's metallic sound**: either batch 12 itself does, on this data, or the accumulation is
       not equivalent to a real batch of 12, which a one-step gradient check on the local AI server is to tell
       (the pull request waits on it, and goes either way if the patch is exact: Juha, 2026-12-17). The larger batch
       does not cure the warble either.
       **But pK did not test batch 12** (2026-12-17): Stage 2 crops a batch's clips to its shortest, so accumulated
       batches of 3 trained on longer segments than batch 12 would (2.24 s against 1.87 s on average, simulated over
       our list). So pK is a run of accumulated batches of 3, and its metallic sound says nothing yet about batch 12
       (Juha: fix the agreement, then retrain). The lab's `kikiri-micro-batch.patch` fixes the crop: full batches
       loaded and trained in micro-batches with the full batch's crop; run pM is pK with it. The lab's `accum-probe.py`
       (one Stage 2 step on the local AI server, every random draw pinned) then measured what remains: the
       discriminators' step timing changes the generator's gradient by under 0.7%, against 46–118% between two draws
       of 12 clips, negligible, so an exact two-pass accumulation is not worth its 30–40% of time; and the relativistic
       loss's batch median changed nothing visible. The micro-batched gradient still differs from the native one by
       39–94%, but that is the step amplifying rounding: every module agrees to rounding except the prosody style
       encoder, 1e-3 apart on identical input (its spectral normalization, whose power iteration advances with each
       train-mode call, and the step calls it once per clip first: 12 times in a batch of 12, 3 in a micro-batch;
       confirmed, since with every spectral norm converged after the checkpoint load the encoder agrees to 7e-6, the
       checkpoint's saved state having lagged, its u moving by up to 1.4), and scaling its
       output by 1 + 1e-6 in a native step alone moves the gradient by 22–80%. So the accumulation is right up to
       rounding and equivalent to a full batch in distribution; no two ways of computing this gradient agree
       pointwise. Why it is so sensitive is not known; a discontinuity (the sine source's voiced/unvoiced threshold,
       the relativistic loss's mask) is the guess.
       **The dose of joint training, heard** (2026-12-17; `samples/2026-12-17-joint-dose`, run pR: pJ's recipe on a random
       800-line subset, epochs after about 267, 534, 800 and 1,068 joint steps, kikiri's Victoria's dose at the last):
       "I'm not picking up warble in most of the voices this time - but the metallic effect is there, for every ep of
       pR. Also, subjective loudness gets louder as the episodes go on" (Juha; `bm_george` warbles in "kanssa" from the
       second, maybe the women's blend too). The *s* measure rises steadily with the dose: +0.038, +0.070, +0.098,
       +0.125 (v1p's epoch 3 +0.020, pJ +0.126), so by 1,068 steps it is where pJ's 3,633 put it, a metallic checkpoint
       and a warbly one alike. The loudness is not the RMS level (−26.0 to −27.1 dB, no trend), the share above 4 kHz
       (no trend) or the crest factor (18.1 to 17.5 dB, too small); unexplained. **A hypothesis from it, not tested**:
       counted in optimizer steps of joint training, every metallic run had about a thousand or fewer (pR 267–1,068,
       pK and E 908, by accumulation) and every warbly one 3,633 (pJ, F, D), so the metallic sound may be an early stage
       of joint training and the warble a later one, pK's metallic sound then coming from its fewer steps rather than
       its batch; continuing an accumulated run to about 3,600 steps would test it.
       **Whether the cepstrum tells warble from metallic** (Juha's question, 2026-12-17; `vowel-echo.py --max-ms 30`): no.
       At 2.71 ms, pK's own peak: pN −0.015, v1's epoch 10 (the most warbly) −0.021, pR's epochs 4 and 7 (metallic)
       −0.007 and +0.007, pJ −0.002, pK +0.039, so it is pK's, not the metallic sound's. At 12.5 ms: +0.016, +0.028,
       +0.030, +0.054, +0.065, +0.072 in the same order, rising with the dose of joint training rather than with the
       warble. At 25 ms the vowels stay near zero (+0.001 to +0.015), so the duration-frame echo is the *s*'s. Like the
       *s* measure, the cepstrum marks drift from a clean checkpoint and not which artifact. Noted: pR's epoch 7 also
       peaks at 8.33 ms, a third of the duration frame, beside 12.5 ms, a half.
       **Warble and metallic may be one phenomenon** (Juha's hypothesis, 2026-12-17): two manifestations of the same
       artifact, sounding different by the waveform it modulates or by its strength, alike to the spectral and cepstral
       measures. Consistent with it so far: both arrive only with joint training, every measure that rises for one
       rises for the other, and within run pR the same recipe went from metallic towards warble with the dose
       (`bm_george` from its second epoch).
       **The amplifier is in the decoder** (2026-12-17, the same probe): with the spectral norms converged, every input of
       the generator's decoder agrees to rounding (6e-6) between the two ways of batching, and its generated audio still
       differs by 20%, the gradients by 28–87%. So some operation inside the decoder turns rounding-sized differences
       into a different waveform, which is where the warble lives too. **Located** (the same probe, every decoder
       layer's output during the generated-audio pass, first clip, spectral norms converged): everything before the
       generator, and the F0 it upsamples, agree to 1e-6; **the sine excitation (`generator.m_source.l_sin_gen`)
       differs by 1e-2**, a factor of 10^4 in one layer; the source branch's `noise_convs` and its instance-normed
       `noise_res` blocks then reach 0.2–0.7, while the harmonic path's own upsampling stays at 4e-7 and the last layer
       ends at 7e-3. The sine generator integrates F0 into phase over the whole clip (about 51,000 samples), which
       accounts for that size without a discontinuity; the source branch's instance norms, dividing by each channel's
       own spread, magnify it where the source is weak. So the decoder's sensitivity enters through the source branch:
       F0, sine, `noise_convs`, `noise_res`. A hypothesis, not a finding: the warble, a periodic modulation, may live
       there too, joint training adjusting that branch adversarially; freezing `m_source`, `noise_convs` and `noise_res`
       in joint training, a narrower form of the decoder freeze, would test it.
       **A real batch of 12, heard** (2026-12-17; `samples/2026-12-17-batch-12`, run pM: batches of 12 trained as
       micro-batches of 3 with the whole batch's crop, `kikiri-micro-batch.patch`, one epoch from v1p's epoch 3): "pM -
       slightly cleaner than pK, but possibly still metallic. nova and echo clean, as usual" (Juha); the *s* measure
       +0.128, with pJ's +0.126 and below pK's +0.162. So the crop was part of pK's metallic sound, not all of it; pM
       made pK's 908 optimizer steps, so the metallic-early hypothesis stands. Whether the micro-batch patch goes
       upstream waits on the maintainer's call, after pS.
       **Stage 2, 2.4 times faster** (2026-12-17; the lab's `train-bench.sh` and `memory-fit.sh`, the personal machine's
       4090 in night mode, batch 3): kikiri's `train_second.py` turns on autograd's anomaly detection unconditionally;
       with it off (the lab's `kikiri-anomaly-switch.patch`, a finite-loss tripwire in its place, Juha's suggestion) and
       the unused decoder pass under `no_grad` (`kikiri-gt-pred-nograd.patch`, after upstream's open #4), a step takes
       1.42 s against 3.46, an epoch of the full set about 1.5 h against 3.5. The `no_grad` saves the memory (batch 3 now
       fits 22 s clips: 21.0 GB, out of memory before at 24.1); batch 4 still does not. Both change no gradient (the
       `no_grad` measured to rounding; anomaly detection only checks). Run pS took both.
       **The recipe for the final product, tentatively** (agreed 2026-12-17, until a finding overturns it): the full
       training set for Stage 1 and the non-joint part of Stage 2, where breadth teaches pronunciation, durations and
       prosody for any text and any voicepack; joint training only as a small dose, or none. kikiri's Victoria had
       about 266 joint steps at batch 12, and pR matched that dose and was still metallic, so the dose alone does not
       explain kikiri's cleanness (its single synthetic speaker, or its base, may). If pS's frozen source branch is
       clean at pR's dose, a short joint phase with it frozen is the candidate recipe; if not, the pN path, no joint
       training, stays the release candidate.
       **The source branch frozen, heard: no better** (2026-12-17; `samples/2026-12-17-source-frozen`, run pS, pR with
       `generator.noise_convs` and `generator.noise_res` fixed, `kikiri-freeze-parts.patch`): "Not much difference to pR,
       and worse than ep 3" (Juha); the *s* measure +0.063 and +0.132 against pR's +0.070 and +0.125. The hypothesis is
       refuted: the source branch amplifies small differences, but the artifact is made elsewhere, as the drift map
       suggested (the lab's `weight-drift.py`: joint training moves the whole decoder by 3–6%, `noise_convs` most at
       7.4% in pJ, and the sine source `m_source` not at all, its linear layer getting no gradient). By the plan above,
       **the pN path, no joint training, is the release candidate.**
       **The training data carries no such echo** (2026-12-17; the lab's `data-echo.py`, the two measures on WAV files
       with the *s* and vowel frames picked by spectrum, there being no phone alignment for the clips). Whether pN's
       remaining echo came from the data was the question (Juha), Stage 1 needing no rerun for the fixes: v1p's
       already has the only one that changes its numbers, the pitch extractor's. On 300 clips per source, the *s* at
       25 ms is +0.002, −0.003 and −0.002 (Common Voice, LibriVox, VoxPopuli; ± 0.002 at most, 1,600–3,700 frames),
       and the vowel cepstra show no peak at 12.5 or 25 ms. The instrument check, the v1p-branches set's renders
       measured the same way: the *s* in the span method's order (pK +0.227, pJ +0.142, v1p +0.094, pN +0.062; about
       40 frames each, ± 0.02), all higher than that method's values, and the 12.5 ms cepstral peak in pJ and pK
       (+0.074, +0.083) and not in v1p or pN; an injected 3 ms echo shows at +0.151. So the fixed-delay structure is
       the model's, not the data's, by these two measures; whether they capture the warble a listener hears is open.
       **pN continued, heard** (2026-12-17; `samples/2026-12-17-pN-continued`, run pN2, three more no-joint epochs
       after pN's epoch 4, 0.6 s a step with anomaly detection off): the *s* measure stays flat (+0.013, +0.017,
       +0.014, +0.012 for epochs 4–7), so more no-joint training adds no echo, and the ear picks among them. Epoch 6
       was named best or fine in eight of the twelve voices, epoch 7 in seven (Juha: heart, emma, michael and the
       female blend best at 6; sarah, adam and the male blend at 7; nova, siwis and george fine at both). Remarks
       beside it: bella, sarah and emma "slightly metallic", as already at v1p's epoch 3; siwis "vocals sound like they
       have reverb"; a slight echo in the *s* of "kanssa" in both blends; and echo, clean at v1p's epoch 3, has "a
       sudden stop after "kanssa", sounds like "kanssap"" at epochs 6 and 7. Across the set: "if anything, this set
       gets rid of the warble. Some echo is left" (Juha). Two readings, not told apart: the warble and the echo are
       separate and more no-joint training removes only the first, or they are one artifact, now faint enough to
       sound like an echo rather than a warble (Juha). The *s* measure, flat at v1p's level, does not tell them
       apart. **Epoch 6 is the release candidate**
       for the 54-voice triage, epoch 7 its alternate. For the triage: echo on several texts at epochs 4, 6 and 7, to
       tell a stable "kanssap" from a one-off; and a few *s*-heavy sentences, where the remaining echo is heard.
       **Where the metallic sound comes from, heard** (2026-12-18; `samples/2026-12-18-metallic-source`, bella, sarah,
       emma, nova and kikiri's Victoria voicepack through stock English Kokoro, kikiri's German base, kikiri's Victoria
       checkpoint, v1p's epoch 3 and pN2's epoch 6; six single-speaker clones, local measurements, through the last
       two). **kikiri's own Victoria checkpoint is metallic**: "clearly" on its own voice, and on sarah, emma and nova
       (Juha); so kikiri's own Stage 2 fine-tune, from the same German base we started from, carries the sound itself,
       and it was joint-trained ("WavLM discriminator active from epoch 4", its model card, 10 epochs); so our joint
       runs reproduced kikiri's own result rather than broke something that worked there. The German base sounds "lowpass-filtered" on every Kokoro voice.
       bella may not be metallic at all, rather "a bright voice" (Juha). Our checkpoints' remaining artifact is an echo:
       a "looping" *ss* in "kanssa" from v1p's epoch 3 on (bella, emma, Victoria's voicepack; better at pN2's epoch 6 for
       sarah), and an echoing first *a* in "kansa" and "kanssa" (emma, Victoria's voicepack). The clones, the voicepacks
       closest to the training, have it too ("loopy" *ss* in three of six; "slightly echoing/metallic" at epoch 6 in
       two), so it is not a mismatch of voicepack and decoder. And a definition of the warble (Juha, on the VoxPopuli
       man's clone): ""T" and "k" echo/warble in both checkpoints … Finnish has a lot of open syllables (consonant,
       then vowel), and the echo interacts with the vowel, which makes the vowel sound warbly. The signature is a clean
       consonant, followed by an artificial-sounding artifact, possibly 25ms after." The delay is not heard: the ear
       tells only that the sound matches the earlier artifact, and every measurement so far has pointed at 25 ms, so
       25 ms is an inference from those two (Juha). So the warble, the looping *ss* and the echoing vowel may be one
       thing: a delayed copy of the sound, heard differently by what it lands on. If the delay is 25 ms, it is the
       duration frame (600 samples, the predictor's frame, twice the decoder's hop), which would point at something
       frame-locked in the decoder's input; a hypothesis. An onset-locked measure, the echo after a *t* or *k*
       release, where the ear hears it strongest, is to tell the delay.
       **am_echo's "kanssap" is not a habit** (2026-12-18; `samples/2026-12-18-echo-kanssa`, three texts with "kanssa"
       at a sentence's end, before a comma and mid-sentence, at v1p's epoch 3, pN's epoch 4 and pN2's epochs 6 and 7):
       all "clean" (Juha); before "kalaan" a "slight hint of a "p", but that's caused by the following "k"", a valid
       pronunciation; no pause at the comma, also valid, as in casual or enthusiastic speech. So the "kanssap" belongs
       to the length test alone, where "kanssa." is followed by "Tuuli", another stop (perhaps its closure, cut short
       by the pause; not checked). am_echo stays a first voice.
       **The echo after a stop's release is at 12.5 ms, the decoder's frame** (2026-12-18; the lab's `burst-echo.py`:
       stop releases found by a near-silent closure and a sharp rise above 2 kHz, the release's first 8 ms correlated
       with the band 3–40 ms later; on `burst-pool.sh`'s renders, twelve stop-rich sentences by six Kokoro voices, 290–
       590 releases per checkpoint). An injected 25 ms echo reads +0.441; the training data reads within ±0.016 at every
       delay (Common Voice, LibriVox, VoxPopuli, 400–1,300 releases each). At 12 and 12.5 ms: stock English Kokoro
       −0.022 and −0.004, kikiri's German base +0.010 and +0.020, kikiri's Victoria +0.012 and −0.019; v1p's epoch 3
       +0.056 and +0.033, pN's epoch 4 +0.054 and +0.027, pN2's epoch 6 +0.043 and +0.036; pJ +0.082 and +0.106, pK
       +0.087 and +0.123. At 25 ms nothing stands out (+0.007 to +0.046, the largest in pK, about a second echo of the
       first). So: the delay is the decoder's hop (300 samples), not the duration frame; our Finnish training puts a
       weak copy there, before any joint training, which more no-joint epochs leave as it is; joint training roughly
       doubles it; neither base has it. Victoria's metallic sound does not show here, so it is either another artifact
       or one this measure does not reach. Heard as a pitch, a 12.5 ms repetition would sit near 80 Hz (E2), an
       octave above 25 ms's.
       **Resynthesis puts the joint echo in the decoder** (2026-12-18; the lab's
       `resynth.py`: 150 training clips through each checkpoint's decoder with their own F0, energy, alignment and
       style vector, as Stage 1 trains it, measured by `burst-echo.py`, 450–650 releases each; the resyntheses match
       their recordings in level, spectral envelopes correlating 0.98–0.99). At 12 and 12.5 ms: the recordings −0.008
       and +0.006 (an injected 12.5 ms echo +0.513); v1p's Stage 1 end, v1p's Stage 2 epoch 3 and pN2's epoch 6 all
       +0.018 and +0.011, identical, the decoder and the encoders feeding it being unchanged since Stage 1; pJ +0.067
       and +0.090; the German base +0.025 and +0.048. So our no-joint decoder, given real curves on the training
       speakers, makes little echo, against +0.043 to +0.056 at 12 ms in inference; but that comparison is not like
       for like (inference was measured on Kokoro's voicepacks reading the pool's texts, the resynthesis on the
       training speakers' own clips), so the difference may be the predictor or the voicepacks. Joint training's echo
       is in the decoder itself, as the drift map suggested.
       **The predictor's curves add a little** (the same 150 clips, `resynth.py --predicted`: the predictor's F0, its
       energy or both in place of the real ones, the real alignment kept). At 12 and 12.5 ms, pN2's epoch 6: real
       +0.020 and +0.009; its F0 +0.033 and +0.018; its energy +0.025 and +0.026; both +0.032 and +0.028; v1p's
       Stage 2 epoch 3 and pN3's epoch 10 alike; pJ +0.051 to +0.067 and +0.091 to +0.099 whichever curves. A rise of
       about +0.01 to +0.02, near the measure's noise (about ±0.015 at 550 releases), and no one curve stands out. So
       the no-joint echo is weak wherever it is measured, and its source among the predictor's curves, its durations
       and the voicepacks is not separated; the next like-for-like test is inference with the training speakers'
       clone voicepacks on the pool's texts. **The per-voice score agrees with the ear only weakly** (the 54-voice
       pool, pN2's epoch 6, 2 to 111 releases a voice): the voices heard as echoing score +0.047 at 12–12.5 ms, the
       clean ones +0.032, an echoing voice outscoring a clean one in 64% of pairs (73% among voices with 40 releases or
       more); a direction, not a screen.
       **The voicepacks are not the difference** (2026-12-18; `burst-pool.sh` with the 32 training speakers' clone
       voicepacks of pN2's epoch 6, local measurements, reading the pool's sentences through that epoch): the clones
       +0.027 and +0.049 at 12 and 12.5 ms (925 releases), Kokoro's 54 voices +0.035 and +0.038 (2,521). So the weak
       no-joint echo comes with inference itself, the predictor's curves (about half of it, by the swap above) and
       presumably its durations, the texts differing too between the two measurements. **The hunt stops here** (agreed
       2026-12-18): the release candidate stands, the remaining no-joint echo is faint, and a fix would be in the
       predictor's training or a smoothing of its curves at inference, for a later version if wanted.
       **pN at epochs 6, 8 and 10, heard** (2026-12-18; `samples/2026-12-18-pN-epochs`, ten voices on the length test;
       the measures flat across them): epoch 6 best or tied in heart, nova, alloy, sarah and siwis; epoch 8 best or
       tied in heart, nova, echo ("clean in 8"), michael and both blends; epoch 10 "speaks too fast" or "sounds
       hurried" in nova, siwis and the female blend, and emphasizes heart's loopy *s* (Juha). So the speaking speed
       worsens by epoch 10 rather than easing, and epochs 6 and 8 are close. A "kanssap" (or "kanssak": "the sound is
       clearly a stop") in alloy and puck at all three epochs and in echo at 6 and 10, on the length test only, where
       a stop follows. **The release ships pN2's epoch 6** (Juha, 2026-12-18, on the evidence so far): it is best for
       the women (heart, nova, alloy and sarah, and siwis, one of the accents; the goal is to ship them all), and the triage was done on it.
       **The triage's coarse pass, heard** (2026-12-18; `samples/2026-12-18-triage-pass1`, all 54 Kokoro voices on
       pN2's epoch 6 reading "Kissa ja missi menivät messuille Essin kanssa."; the verdicts in the lab's
       `listening/kokoro-voices.md`). **35 clean**: af_alloy, af_aoede, af_heart, af_kore, af_nicole, af_nova, af_sarah,
       af_sky, am_echo, am_michael, am_onyx, am_santa, bf_isabella, bm_daniel, bm_fable, bm_george, bm_lewis, em_alex,
       hf_alpha, hf_beta, if_sara, im_nicola, jf_alpha, jf_gongitsune, jf_nezumi, jf_tebukuro, jm_kumo, pf_dora,
       zf_xiaoni, zf_xiaoxiao, zf_xiaoyi, zm_yunjian, zm_yunxia, zm_yunxi, zm_yunyang (some of them "lowpass" or like "an
       old phone line", heard clearest on the *s*, whose treble it cuts: Juha). **Three nearly clean**: ef_dora and
       ff_siwis with a (very) slightly "loopy" *s*, hm_omega with slightly echoing vowels. **Sixteen echoing or
       metallic**: af_bella (perhaps "the bright voice interacting with the echo artifact"), af_jessica, af_river,
       am_adam, am_eric, am_fenrir, am_liam, am_puck, bf_alice, bf_emma, bf_lily, em_santa, hm_psi, pm_alex, pm_santa,
       zf_xiaobei. The candidate's accents survive in eight languages of Kokoro's nine (Spanish through em_alex,
       Portuguese through pf_dora, French nearly through ff_siwis); both first voices are clean.
       **The release keeps every voice that passes the triage** (Juha, 2026-12-18): a faithful port, which is most
       likely what a user looking for a Finnish Kokoro wants, and variety, one of the aims. am_santa included, its
       stereotypical Father Christmas being the original authors' intent. The "lowpass" voices are shippable: it is a
       part of how they sound, presumably from their style vectors, since on our checkpoint it hits only some voices.
       None is rejected outright, so **all 54 ship**, the sixteen heard as echoing in the bottom tier of the tier list
       (Juha, 2026-12-18; the worst were "echoing throughout", nothing unintelligible).
       **v1 is the code and the checkpoint together** (Juha, 2026-12-18): a checkpoint is useless without an
       inference stack that can run it, and upstream Kokoro has had no release for a while, so the monorepo
       (inference and training stacks) is brought into shape first and released with the checkpoint, rather than the
       weights alone ahead of it. Better a properly built v1 than a rushed one, after two weeks of work, even if it
       takes past a day.
       **The recipe's out-of-distribution texts** (for its write-up): Stage 2's SLM adversary also renders sentences
       that have no recording, judged only as real or synthesized speech, for generalization to unseen text. Ours come
       from Common Voice's own `validated_sentences.tsv` (sentences validated for reading aloud, many never recorded):
       the lab's `ood-texts.py` takes those of 60–200 characters that no clip of the training subset reads, draws 500
       with a fixed seed, and `styletts-lists.py` phonemizes them with the training texts' G2P into `OOD_texts.txt`.
       Nothing in it is tied to 27.0, so a replication on the current release draws a different 500, which serves
       equally. Its licence, checked 2026-12-18: the release package is CC0-1.0 as a whole, sentence lists included
       (the dataset's page on the Mozilla Data Collective: "License: CC0-1.0"), under the same two restrictions as
       the recordings, no speaker identification and no re-hosting; the recipe re-shares nothing, drawing from the
       package its user downloads.
       **The release's README** (Juha, 2026-12-18): a tier list of the voices, so a user need not listen through them
       all to find the best, and a short audio sample of every shipped voice if the disk space allows (FLAC, Ogg or
       MP3). For scale, an estimate: a five-second clip is roughly 40 kB as Ogg Vorbis and about 120 kB as FLAC, so
       some 2 MB or 6 MB for all 54. Kokoro's own repository grades its voices in a `VOICES.md` (recalled, to be
       checked), which a faithful port could mirror. The format (Juha): playable in the browser, in the README on GitHub
       if that is possible (whether GitHub plays audio inline is to be checked: it may strip `<audio>`, leaving
       uploaded video attachments as the way), working on every platform, compressed, under about 10 MB in all. FLAC
       has played everywhere he has tried it, where Ogg has failed on some players (Android VLC drifting the pitch on
       held notes) and MP3 on others; Vorbis and FLAC are not audibly different, even on good equipment.
       **Which voices ship first, tentatively** (Juha, 2026-12-17; to be settled on the candidate checkpoint):
       `af_nova` and `am_echo`, the cleanest in pN and the least touched by joint training in every run today. Then two
       aims, orthogonal (Juha): accents, a feature in themselves (`ff_siwis`'s especially, and the other non-English
       voices'), and variety, more voices whatever their language, English ones included; each as soon as a checkpoint
       carries the voice well, the 54-voice triage deciding, a v2 if need be.
       **Choosing the clips, heard** (`samples/2026-12-17-quality-subset`, pR against pQ, each speaker's best 800 by
       UTMOSv2 with the four worst-by-ear speakers dropped, at 534 and 1,068 joint steps): all metallic; pQ "slightly
       cleaner" or "cleaner of the two" in six voices, pR in one (`af_heart`), no difference in three (Juha). The *s*
       measure does not resolve it (pQ +0.066 and +0.145, pR +0.070 and +0.125). **The flagged speakers, dropped or
       halved** (`samples/2026-12-17-flagged-speakers`, pQ against pW): "both Q and W metallic" in eight voices, nova and
       echo no different from v1p's epoch 3, small differences either way (Juha; pW +0.060 and +0.175, the highest yet).
       So the data's quality is a small lever: the metallic sound comes with the joint training at any dose tried. **The 25 ms measure, per voice** (recorded before the tags): from v1p's epoch 3 it rises in
       all ten voices for pJ (+0.031 → +0.133 overall) and for pK (+0.169), so at the checkpoint level it called both
       worse, which they are. But it does not say which: pK's `am_echo`, heard remarkably clean, rose to +0.215, among
       the highest, and pK's metallic voices rose as much as its warbly ones. So it marks a checkpoint drifting from a
       clean reference, warble and metallic alike, and not a voice's warble; a screen for runs at most.
       **The lag scan** (2026-12-17; `frame-echo.py --scan`, every 0.5 ms from 1 to 30 ms, five voices, 140 *s* spans
       per checkpoint), asked by Juha whether 25 ms is a multiple of a shorter metallic period: in pJ and pK the only
       lag that stands out is **25 ms itself** (+0.126, +0.163, against v1p's +0.020), and only that half-millisecond:
       24.5 and 25.5 ms stay within ±0.006 in all three. So a copy exactly one duration frame (600 samples) back,
       not a broad acoustic echo. No peak at 12.5, 8.3 or 6.25 ms; pK alone is mildly up at 5, 10 and 15 ms (+0.048,
       +0.052, +0.079, where v1p ranges about ±0.06 across lags), too weak to call a 5 ms comb. The measure reads only
       the *s*, and the metallic sound may live elsewhere, in the vowels.
       **Next, the vowels** (agreed 2026-12-17): their autocorrelation is dominated by the pitch, so the measure there
       is the cepstrum of vowel frames averaged across voices, where a fixed digital echo keeps a sharp peak at its
       delay while the pitch peaks (at 1/F0) smear out; with a clean vowel given an injected echo as the control
       that the peak can show. pK against pJ and v1p, for a metallic period. ("Echo" in this sketch means the
       digital effect, a delayed copy, as Juha has used it throughout; the acoustic kind is reverb.)
       **The vowels, measured** (2026-12-17; the lab's `scripts/vowel-echo.py`, three texts, five voices, two renders
       each, 1,700–2,400 vowel frames per checkpoint; its control, v1p's audio given an injected 3 ms echo of gain
       0.3, peaks at exactly 3.00 ms, +0.153): **pJ's and pK's strongest cepstral peak is at exactly 12.5 ms, the
       decoder's frame** (300 samples): +0.065 and +0.072, against v1p's +0.018 and stock Kokoro's −0.005, with the
       neighbouring bins (±0.04 ms) near zero. So the vowels carry a copy one decoder frame back, as the *s* carries
       one a duration frame back, and joint training strengthens both. **pK alone has a peak at 2.71 ms** (65
       samples, about 369 Hz), +0.039, where v1p, pJ and stock are all negative (−0.002 to −0.019): a candidate for
       the metallic sound, not a multiple of either frame. Stock Kokoro's curve is flat overall (its strongest peak
       +0.008, against +0.046 for v1p), so all our checkpoints carry more fixed-delay structure than Kokoro's own.
       **pN** (no joint training): 12.5 ms +0.017, 2.71 ms −0.015, its peak list nearly v1p's; so the vowels' frame
       echo comes with joint training. pN's *s* at 25 ms: +0.013 (v1p +0.020); heard as the cleanest yet (Juha).
       **v1p's epoch 3, heard** (Juha, 2026-12-16; `samples/2026-12-16-v1p-ep03`, twelve voices against v1's epoch 3,
       both before joint training; verdicts in the lab's `listening/kokoro-voices.md`): **cleaner on Kokoro's
       voices** — `af_heart`'s slight echo in "kansa, kanssa" gone or weaker, `af_nova` cleaner, `am_echo`'s warble on
       "kansa" gone, `bm_george`'s echo and warble gone (its quality still low, with a hiss), `bf_emma` and
       `am_michael` pronouncing more clearly ("like a TV news anchor"), `am_adam` perhaps cleaner, `ff_siwis`'s
       slight warble replaced by a slight reverb-like effect that "sounds good". **The blends are unchanged**, a
       slight warble in both. So the pitch fix in Stage 1 pays off before any joint training, on Kokoro's voices;
       the blends' warble has some other cause. Measures: UTMOS 2.88, voiced pitch through *s* 0.64, 14 of 32
       clones (v1's epoch 3: 3.02, 0.72, 15).
       **The held *s***: in some warbly voices the long *ss* of "kanssa" sounds "as if … made by looping a short 's'
       clip, or by convolving a clean 'ss' with something" (Juha). Heard against treated copies of a clean one
       (`samples/2026-12-16-ss-effects`), the closest is a decaying echo at 25 ms — the duration frame, and the
       25–35 ms the earlier echo set pointed at. Measured, every voice's *ss* correlates with itself at 25 ms
       (positive in seven of eight, clean ones included; negative at 12.5 ms in all), so the structure is
       frame-locked and in all our checkpoints' voices, and what makes it audible in some is not known.
       **Not the architecture alone** (2026-12-16; Juha asked whether the base could have learned it from
       synthetic training data): the same measure, three voices per checkpoint on the same phonemes, gives at
       25 ms −0.04, −0.06, −0.07 for stock English Kokoro — the same architecture and frame grid, and nothing —
       +0.09, +0.01, +0.04 for kikiri's German base, +0.09, +0.18, +0.08 for kikiri's Victoria (its Stage 2), −0.02,
       +0.05, +0.09 for v1's epoch 3 and +0.18, +0.23, +0.04 for v1p's (controls: white noise −0.03, a clean *ss*
       with a 25 ms echo +0.71). So it is in the kikiri lineage and not in Kokoro's own, faint in the German
       base and clearer after further training in kikiri's recipe; single renders, about ±0.05 of noise, so
       whether the base's synthetic data or the recipe brings it is not settled.
       **Firmer, the same day** (the lab's `frame-echo.py`: three texts full of *s*, five voices, two renders
       each, 140–150 *s* spans per checkpoint; the correlation at 25 ms, with 17.5 ms as a control lag, which
       stays within −0.022 to +0.015): stock English Kokoro −0.052, kikiri's German base +0.003, v1p's epoch 3
       +0.020, v1's epoch 3 +0.047, kikiri's Victoria +0.058, **v1's epoch 10 +0.140** (standard errors
       0.003–0.009). So the base's synthetic data did not bring it: training in kikiri's code adds it, joint
       training adds much more, and the pitch fix halves it at epoch 3 — in the order the ear heard these.
       **Voice by voice it fails**, as every measure before it: over the ten voices graded at v1's epoch 10, Spearman
       −0.69 against the grades, the clean `af_nova` (+0.199) and `af_heart` (+0.164) highest and the strongly warbly
       `am_adam` (+0.068) and `am_michael` (+0.075) lowest, the women at +0.162 on average against the men's +0.097 —
       a voice's own character outweighing the warble, as with the 2–4 kHz flatness. So at most a measure of
       one voice set across checkpoints, the use the branches need; whether it predicts their verdicts is the
       next test.
       **Batch normalization at batch 3** (Juha's question, 2026-12-15): the decoder and predictors have none (instance
       norm, AdaIN, weight and spectral norm), and the text aligner uses group norm (its checkpoint holds no running
       statistics; Stage 1 trained it, 138 of its 143 tensors having moved); but the pitch extractor does (`Utils/JDC`,
       five `BatchNorm2d`), and its output is the pitch loss's target. It is never stepped, yet Stage 2 puts every
       module in train mode, so it normalizes each batch of 3 by its own statistics and keeps updating its running
       ones: in v1's epoch 3 they have moved 2–31% from the pretrained ones, the first layer's mean 112%, while its
       weights are unchanged (0, the control). Accumulation does not reach this, the norm still seeing 3 clips. No
       norm needs replacing (Juha asked whether group norm would do): a frozen network's batch norm in eval mode is a
       fixed per-channel map, the same at any batch size, so the fix is to reload its pretrained statistics and hold
       it in eval mode, a patch of a few lines. Whether it has anything to do
       with the warble is untested. **The learning rate is constant**: kikiri's OneCycle schedulers have
       `div_factor` and `final_div_factor` 1 and are never stepped in Stage 2, so each module trains at its fixed rate
       throughout, as kikiri's German fine-tune did. Juha's lead: a multi-cycle cyclical rate (Smith 2017,
       [arXiv:1506.01186](https://arxiv.org/abs/1506.01186)), which improved randomthought's CVAE on MNIST
       (`clr.py`'s exponential variant, γ 0.9, half-cycles of 2 epochs, the infinitely smooth profile); its cycles
       span several epochs, so a test costs a day of training.
       **What today's runs can and cannot say** (2026-12-15): E tests the optimizer's batch (updates on 12 clips'
       mean gradient), F the pitch extractor's batch norm
       alone; if only one cures the warble on Kokoro's voices, that is the cause or a necessary part of it, if each
       helps partly the next run combines them, if neither does the remaining difference from kikiri is the data.
       Both speak only to the warble joint training brings to Kokoro's voices: **the blends warble at epoch 3
       already** (Juha), before any joint training, and a checkpoint that has learned a warble may not unlearn it
       however it is fine-tuned. Stage 1 has the same batch-norm question: it computes the pitch target under
       `no_grad`, so the extractor's weights never change (its optimizer step finds no gradients), but in train mode
       at batch 4, so its statistics follow each batch. If F helps, the full test is a retrain from Stage 1 with the
       extractor held in eval mode there too — **worth running whatever F shows** (Juha): a known, easily fixed bug
       should at least be tried fixed, as a matter of correctness, even if the networks learn around it. About
       a day and a half of the 4090 (Stage 1 about 7.5 h, Stage 2 to epoch 3 about 5.7 h, a joint epoch 3.4 h);
       the switch is in both stages (the lab's `kikiri-pitch-eval.patch`), and the fix is a pull request to kikiri
       in its own right. **C2's question is quality, not only degradation** (Juha): whether
       anything about the Kokoro voices improves over epoch 3 as the no-joint-training path continues, which is for
       the ear, beside its pace (`soxi`). **Why it matters**: rid of the warble to a reasonable degree, Kokoro's own
       voices speaking Finnish could ship (Juha).
       **Which of Kokoro's voices ship** (Juha, 2026-12-15): all of them get heard, not only the ten tracked so far
       (the American and British ones and `ff_siwis`): Kokoro v1.0 has 54, in nine accents, `jf_alpha`'s Japanese
       accent among those worth hearing. First a triage pass, all 54 reading the length test at one checkpoint,
       "usable for Finnish or not"; then the voices that pass against the checkpoints in question. **Deferred until
       there is a candidate checkpoint for shipping**, since a triage against anything else would be wasted on
       the wrong model — though a pass at v1's epoch 3 might still widen the shortlist (Juha).
       **A first release can ship Kokoro's own voices speaking Finnish** (Juha, 2026-12-15): new voices are not
       required if the existing ones work well. **Accents** (Juha's observation, 2026-12-15): `ff_siwis` speaks
       Finnish with a French accent, while the American voices sound native. Why is not known; a test goes with the
       triage, "worth doing in the name of curiosity, if nothing else", and it may say how to prepare the voices that
       ship: swap a voicepack's halves between `ff_siwis` and an American voice — Kokoro gives the decoder the first
       128 values (timbre) and the predictor the last 128 (prosody; `kokoro/model.py`) — and hear whether the accent
       follows the rhythm and pitch or the timbre.
       **Done the same day: the accent lives in the timbre half** (`samples/2026-12-15-accent-swap`; the lab's
       `voicepack-splice.py`). `ff_siwis` and `jf_alpha` against `af_heart` and `af_nova`: "taking the timbre from the
       non-English voice has the accent … using the timbre from the English voice loses the accent" (Juha). The
       heard pace went with the timbre too, while the clips' lengths follow the prosody half, as the code has it
       (`jf_alpha`'s timbre on `af_heart`'s prosody takes `af_heart`'s 4.50 s, the reverse `jf_alpha`'s 4.75): at the
       same timing, how fast a voice sounds goes with its timbre. A first look, one pair only and not measured:
       spectrograms of `af_heart` and of `jf_alpha`'s timbre on `af_heart`'s timing, which line up onset for onset,
       show `af_heart`'s vowels gliding through their formant transitions and `jf_alpha`'s timbre holding steadier
       formants within the same durations, with more energy at 3–5 kHz — held rather than glided vowels, which
       could sound slower at the same timing. Measuring it would take a formant tracker over a few voices and
       texts. **Accents are worth a section of the eventual writeup** (Juha). **For the voices that ship**: an accent is a property of the
       timbre, so an accented voice's sound cannot be kept without its accent by swapping its delivery; and the
       American voices' timbres are the ones that speak Finnish natively.
       **What the literature says on batch size, checked**: Keskar et al. (2016,
       [arXiv:1609.04836](https://arxiv.org/abs/1609.04836)) find large batches converging to sharp minima that
       generalize worse, small ones (their "small" is 32–512) to flat ones, which they attribute to gradient
       noise; both our batches, 3 and 12, are far below that range. BigGAN (Brock, Donahue & Simonyan 2018,
       [arXiv:1809.11096](https://arxiv.org/abs/1809.11096), section 3): an eightfold batch improved their
       Inception Score by 46%, "each batch covering more modes, providing better gradients for both networks"
       (their conjecture), but the same models became unstable and collapsed — better results, not steadier
       training, at batches of 256 to 2048.
       Goodfellow, Bengio & Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (2016), §8.1.3: "Small
       batches can offer a regularizing effect (Wilson and Martinez, 2003), perhaps due to the noise they add to
       the learning process. Generalization error is often best for a batch size of 1. Training with such a small
       batch size might require a small learning rate to maintain stability because of the high variance in the
       estimate of the gradient." So the trade at our end of the scale is regularization against stability, and
       the book's remedy for the instability is a smaller learning rate — ours is kikiri's (the same in both configs),
       constant, used there with a batch of 12.
       **Where joint training's time goes**, from
       the four runs' full epochs, all on the 4090 on 2026-12-14 (in night mode, clock-limited to 1.5 GHz; Juha): B (decoder only)
       1.65 s a step, C (neither) 1.85, D (decoder and the waveform adversary) 2.19, A (both adversaries, decoder
       frozen) 3.4. So the SLM adversary, with its WavLM passes, costs about 1.2 s a step, more than half of the joint
       stage's extra time; the waveform adversary about 0.5.
       **What kind of sound the warble is** (2026-12-14; the lab's `warble-effects.py`, verdicts in the same file):
       twelve known effects on `af_heart` at epoch 3 gave partial matches only for the strong fixed resonance, the
       strong static echo, a flanger (but the warble has no sweep), ring modulation and amplitude modulation at the
       frame rate (but with a longer period). Swept across delays, the closest is an echo fed back, at 25–35 ms
       (Juha: "But still pretty far from the warble sound"). His next thought: an echo, plus voicing in the
       consonants with a wide spectrum. **The predicted pitch is voiced through nearly every short voiceless
       consonant**, in every voice at epochs 3 and 10 (`pitch-curve.py --phonemes ptkshf` on the length test):
       every single *t*, *k* and *s*, word-initial ones included, at the voice's own pitch; only the long
       ones (the *tt* of "mutta", the *ss* of "kanssa") go unvoiced, and not always. So the decoder's harmonic
       source runs through them in the clean voices too (`af_heart` at epoch 3: 0.93 of those frames voiced; the
       women's blend 0.86), and the predicted voicing alone does not tell a clean voice from a warbly one; at the
       extreme, the women's blend at epoch 10 voices all of them, the long ones included (1.00). Whether the
       *output* is harmonic there, which the ear would hear, is the next measure.
       **Measured the same day, and it does not track the warble** (the lab's `consonant-harmonics.py`, over every
       voice the warble grades cover: four texts, fresh renders, the consonants' spans from the predicted durations).
       Per clip: how periodic the output is below 4 kHz through the voiceless consonants, the share of them that are,
       their level against the vowels', and the vowels' periodicity as the instrument's own check (about 0.9). A
       harmonic tone injected into the consonants raises the periodicity (0.41 → 0.45 → 0.59 at −10 and 0 dB), so the
       measure can see one. Against the grades, no measure holds its sign across the three graded families (consonant
       level +0.67 for Kokoro's voices at epoch 10 and for the blends' epochs, −0.32 for epoch 5's voices; periodicity
       −0.33 to +0.42). The audio, found on the way, runs 2 duration frames (50 ms) ahead of the timeline the durations
       give, fitted on the *s* of every clip that has one (107 of 111 clips; Kokoro's own word timestamps start 3
       frames early); a duration frame is 600 samples, 25 ms, twice the decoder's. **A fold at that 25 ms frame**
       (`warble.py --period 600`, since the echo set's 25–35 ms and the 40 Hz ring modulation pointed near it) finds
       no structure beyond its control (0.94 dB against 0.75) and no consistent agreement with the grades (+0.34,
       −0.61, 0.00). **How much these correlations can say**: with 10 and 17 groups a Spearman needs about 0.65 and
       0.49 to clear chance at the 5% level, and over a few dozen measure-and-family pairs some will clear it by
       chance; rendering the same voices again moved the consonant periodicity's by up to 0.3; and epoch 5's family
       grades every clone 0, so anything that tells the clones from Kokoro's voices correlates there (the 300-sample
       fold's control did, +0.70). A measure is believed when it holds across the families; the SLM discriminator's
       +0.75, on one family of ten, clears the bar alone but not by much.
       **A lead: the spectrum's peakiness at 2–4 kHz, within one voice** (the lab's `warble-contrast.py`, 2026-12-14).
       Juha's thought, from the spectrograms: the warble may be more audible as the spectrum collapses from diffuse
       smears into sharp peaks (by epoch 10, against epoch 3), though less hiss would look the same. Measured as the
       spectral flatness of a band (geometric over arithmetic mean of the power, over speech frames), paired clip by
       clip within the blends (the same voice and text at two epochs, both genders, four texts, eight pairs): **at
       2–4 kHz it fell wherever the ear heard the warble grow** — epoch 3 → 5 in 8 of 8 pairs, 3 → 1 in 7 of 8,
       4 → 5 in 8 of 8 — and rose where it eased, 2 → 3 in 6 of 8. That follows the ear's non-monotonic order (1
       worse than 3, 5 the worst), not the training's progress, so steadily falling hiss would not explain it; two of
       the four contrasts lie within one training stage (1 → 3 before the joint epoch, 4 → 5 after it). The pairs of
       one contrast share a checkpoint, so it is four agreeing contrasts, not 29 independent pairs. The other bands do
       not hold a sign (0–1 kHz grows flatter from 3 to 5 and 10, but also from 2 to 3). **Across voices it fails**:
       against the grades of Kokoro's voices and the clones, +0.13 and +0.18 (the warble predicts negative), since a
       voice's own spectrum (0.18–0.33 between voices) outweighs the change (0.01–0.02); over the blends' epochs −0.40
       and −0.37. So at best a measure of a voice against itself — over epochs, or between runs, which is the use the
       joint-variant runs need. **Its test, written down before the listen**: the predicted warblier clip of each of
       the eight blind pairs in `samples/2026-12-14-warble-pairs`, kept away from the listener until the verdicts.
       **It failed** (verdicts in the lab's `listening/joint-variants.md`): right on all four pairs of the women's
       blend, but two of those reuse the very clips the contrasts were measured on, and on the other voices right on
       one of four; `af_nova`'s pair, the largest difference measured (0.27 against 0.30), was the ear's closest to a
       tie. So it follows something in the women's blend over its epochs, not the warble. **What the pairs did
       settle, by ear**: epoch 3 is the less warbly in all five pairs it is in (both blends, `af_heart`, `af_nova`);
       the women's blend warbles more at epoch 5 than at 10, and more at run A's epoch 4 than at v1's epoch 3;
       `af_heart` perhaps more at v1's epoch 10 than at run A's epoch 4. A pair asking only "which warbles more"
       took the ear a short listen and gave firm answers where the grades per voice were coarse.
       Aside: a modulation spectrum (the band envelopes' spectrum, for a periodic component too fast for a
       spectrogram's 40 ms window) finds a known 80 Hz modulation at once, but a voice's own pitch, coming through as
       modulation at F0, swamps the difference between epochs.
       **One epoch answers only which mechanism** (Juha): switching
       terms on moves the optimum, so the first epoch or two after a switch show the transition, not where the
       run goes; the clean variant then gets about three epochs to show its convergence (for the full
       configuration, v1's seven joint epochs already did, and the warble stayed). **What to watch in Stage 2**,
       the validation mel loss being blind to the joint part: the adversarial balance (`loss-curves.py`: steady
       generator and discriminator losses for a settled GAN; v1's were still trending at epoch 10); the WavLM
       feature distance on the validation set (computed only on training batches today; a small patch); the
       validation pitch and duration losses; fixed renders per epoch measured (voiced pitch in fricatives,
       UTMOS, ECAPA distinctness); and the ear. All of it logged and plotted per run (agreed). This is the "v1 quickly"
       plan (Juha); for v2, the other variant also runs a few epochs, to see where it heads.
       **How complete v1 was at epoch 10**: the SLM pair had settled by epoch 7 (generator about 0.47,
       discriminator about 0.36); the waveform pair was still drifting steadily, its generator loss 3.03 at
       epoch 4 to 3.35 at 10 against a flat discriminator (3.95–3.98). Whether more training would cure the
       warble, or the generator follows a discriminator that has learned something else (a co-evolved
       basin), the losses cannot say; running epoch 10's discriminators on the graded clips can — if they score
       warbly clips as more fake, in the ear's order, the pressure points at the warble.
       **Done the same night** (the lab's `disc-score.py`, epoch 10's discriminators on epoch 10's renders, against
       the ear's epoch 10 grades of Kokoro's voices, real recordings as the anchor): **the waveform discriminators
       do not discriminate** — `mpd` and `msd` score real (0.51–0.52) and every synthetic voice (0.48–0.52) at the
       least-squares "cannot tell" point, so their generator loss's rise was not them winning (an earlier reading
       here had it so); **the SLM discriminator follows the warble grades the wrong way round** (Spearman +0.75):
       it finds the warbly voices *more* real (`af_bella`, `af_sarah`, `bf_emma`, `am_adam`, `bm_george` 0.62–0.65,
       against `af_heart`, `af_nova`, `am_echo` 0.54–0.59 and real recordings 0.57–0.60). A generator chasing it is
       pushed towards the warble, a co-evolved basin that more epochs would not leave. Its generator step trains
       BERT and the predictors, the pitch predictor among them, which fits the voiced pitch through the women's
       *s*. Confound: different voices, ten groups of two clips; it may score voice character that lines up with
       the grades. **Predicted before the runs**: run A (decoder frozen, adversaries on) still warbles, run B (no
       adversary) does not. Then (2) why the blends warble where Kokoro's
       voices do not, and (3) the v2 data mix (the 7.7 kHz band limit). Each epoch is heard as a female and a male
       blend (twelve speakers each, the speakers weighted 1 or more, 20 clips apiece, kikiri's `extract_voicepack.py`
       with Stage 1's style encoder), in the lab's `samples/2026-12-12-v1-stage2-epochs/`.
       **Stage 2 on the local AI server, measured 2026-12-11** (the lab's `scripts/train-bench.sh STAGE=2`, the v1
       set, joint training on): 74 s a step at batch 3, against 3.9 s on the 4090, so about 19× slower; batch 6 did
       not hang (kikiri's ROCm warning) but took about 115 s a step, 0.05 clips a second against 0.04, so a larger
       batch buys little there. Stage 2 stays on the personal machine.
       **Stutters and fillers for v1**: trained untranscribed, with VoxPopuli, the oratory, weighted down
       through the mix rather than detected (wav2vec2 hears a filler in 3% of its clips, against most of the 16
       heard), and v1's samples listened to for stray *öö* before anything more.
    5. **The training-text builder, decided**: the number expansion and the abbreviation respelling (edge and
       departure clips dropped) combined into the text that is phonemized, and `styletts-lists.py` taught the
       stress notation (a hyphen for a secondary stress). **Built 2026-12-10** (the lab's `scripts/training-text.py`, and
       `styletts-lists.py`, which lets espeak phonemize the whole text and demotes the later primaries of a
       hyphenated word: *ee-see-ärrän kanta*, ˈeːsˌeːˌærræŋ kˈanta). It keeps 14,464 of LibriVox's 14,482 kept
       clips (*Ruhtinas*'s Roman numerals the main loss) and 2,166 of VoxPopuli's 2,234 (2,177 with the referee's
       texts). **Levels** (the lab's `scripts/training-set.py`): one gain per recording to a speech level of
       -20 dB, peaks kept under -1 dBFS; one gain per recording agreed (Juha, 2026-12-11).
- **What a Kokoro voice is**, from the installed `kokoro` 0.9.4 and its weights (2026-12-08):
  - **Generation from scratch, no audio snippets.** Phonemes go through the text encoder and a phoneme
    BERT, the predictor sets each phoneme's duration, pitch and energy, and the decoder, an ISTFTNet
    vocoder, predicts a spectrogram's magnitude and phase and inverts it into a 24 kHz waveform. Audio
    is only training data.
  - **The model and the voice are separate files.** The checkpoint holds all 82M parameters: decoder
    53M, predictor 16M, BERT 6.3M, text encoder 5.6M. A voicepack such as `af_nova.pt` is a 510 × 256
    tensor, one style vector per input length, and the pipeline picks the row for the utterance's
    phoneme count (`pack[len(ps)-1]`).
  - **The style vector splits in two**: the first 128 dimensions condition the decoder (`model.py`,
    `ref_s[:, :128]`), the last 128 the predictor (`ref_s[:, 128:]`) — roughly timbre and prosody.
    Pronunciation lives in the weights, which is why a new language needs a new checkpoint.
  - **The German releases are complete retrained checkpoints, each with its own voicepacks.** Whether a
    voicepack works on a checkpoint it was not made for is stated nowhere; the cards say only that
    English Kokoro with a German voice "collapses to silence on long German utterances". The repos now
    live under the [`kikiri-tts`](https://huggingface.co/kikiri-tts) organization: a Stage 1 base,
    `kikiri-german-base-51speakers-synthetic`, **trained on synthetic (TTS-generated) audio from 51
    voices**, the generating TTS unnamed on the card; and Stage 2 voices `kikiri-german-victoria` and
    `-martin`. All Apache-2.0, 327 MB per checkpoint. **The synthetic data, per the maintainer**
    ([issue #44](https://github.com/semidark/kikiri-tts/issues/44), 2026-09-26, "in good faith", AS IS):
    QwenTTS re-synthesizing and expanding the HUI corpus's LibriVox readers (CC0), so each voice is a
    clone of a real reader — Martin of a named LibriVox volunteer. Released voices, so usable as they are
    under the single-person rule's scope. **QwenTTS's terms, checked 2026-12-08**: the open
    [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) family is plain Apache-2.0 (repository and model
    cards, ungated, no use policy beyond the license), and its base model's card names fine-tuning other
    models as a use. That the maintainer used the open model, not Alibaba's hosted Qwen TTS service, is
    inferred from "no hosted or proprietary commercial TTS APIs" — worth confirming upstream.
  - **Starting a Finnish fine-tune from the German base instead of English Kokoro** is Juha's lead: the
    two languages' pronunciation is close, so the result should sound more native. Two listening tests
    before any training: the German checkpoint reading Finnish phonemes in a German voice (a German
    reading Finnish, or an American?), and the same checkpoint with `af_nova` (does a voice carry over
    to a checkpoint it was not made for?).
  - **Listened to, 2026-12-08 — the hypothesis checks out** (Juha): German is a better base for a
    Finnish fine-tune than English. Fifteen clips from the lab's `scripts/kokoro-xckpt.py`:
    - **The control works.** The Stage 1 base "sounds like an old speech synthesizer"; the Victoria
      Stage 2 checkpoint's quality "is perfect for German".
    - **Voicepacks carry over to the German checkpoints**: `af_nova` on Victoria's checkpoint speaks
      "perfect German". The reverse does not: Victoria's voicepack on English Kokoro is intelligible but
      "weird, not natural at all". Not recommended.
    - **Finnish on the German checkpoints sounds like a foreigner speaking Finnish**, the accent slightly
      less thick than Chatterbox's; "might be tunable". The best so far is `af_nova` on the Stage 1
      base reading the long text: like Kokoro's own `af_nova` with a lighter accent, "very much like a
      German speaking Finnish, instead of a native English speaker speaking Finnish".
    - **Short sentences come out less natural**, which Kokoro, and apparently kikiri, struggle with in
      general; on the short text Victoria's checkpoint did better than the base. **Long vowels and
      consonants need work** ("Tuuli tuli tulliin").
    - The loading needs care: kikiri's checkpoints use different parameter names, and Kokoro's own
      loader falls back to a non-strict load that silently leaves the mismatched layers untrained. The
      script translates the names and loads strictly.
- **Making voices from a trained checkpoint, discussed 2026-12-09** (to plan in detail once a checkpoint
  exists). StyleTTS 2 learns a style space, not speaker ids: a style encoder maps a clip to 256 numbers (128
  for the decoder, roughly timbre; 128 for the predictor, roughly prosody), and multi-speaker training
  reconstructs each clip from another clip's style by the same speaker. So the whole mix trains one space,
  and voices are points in it — roughly a VAE, but without a prior to sample: kikiri, like Kokoro, turns off
  StyleTTS 2's diffusion over style vectors. Ways in, all wanted (Juha):
  - **Blends**: style vectors averaged over a few similar speakers — two or three per style, where the data
    has them; many mixed speakers drift towards a bland centre.
  - **Directions in the space** (PCA over speakers' vectors, moving along what tracks pitch, brightness,
    effort): could salvage a style only one speaker has, such as LibriVox reader 616, among the nicest to
    hear.
  - **Optimizing the style vector with the model frozen**, two ways. Against target clips with the training
    mel loss: recovering a known speaker's style is a consistency test of the trained model, and perturbing
    the solution just enough to sound like someone else with similar traits makes a voice of no one in
    particular. Against attribute targets (pitch from the predictor, brightness from the decoder's output)
    with a term keeping the vector near real speakers': voice design from nothing. Also wanted: start from
    a voice that sounds nice, read off its parameters, and tweak.
  - **The first experiment, planned 2026-12-12** (agreed by Juha), on v1's Stage 2 checkpoints. Perturbation
    first, since the voices he marked "nice" differ too much from each other for a blend of them to be
    likely to work; blends of a few similar voices second.
    - **Style vectors** per clip for all speakers: the timbre half from Stage 1's style encoder, the prosody
      half from the epoch's predictor encoder, as kikiri's `extract_voicepack.py` makes them.
    - **The "different person" measure**: ECAPA speaker embeddings (Desplanques et al. 2020,
      [ECAPA-TDNN](https://arxiv.org/abs/2005.07143); SpeechBrain's VoxCeleb model, already in the lab's
      `voice-profile.py`), calibrated in the synthetic domain, since synthesis itself lowers similarity.
      For a speaker A, a clone of A rendered and scored against A's real clips is the same-person reference
      (and the consistency test: whether the model reproduces A at all); clones of every other speaker B of
      the same gender, scored against A's real clips, are the different-person distribution. A perturbed
      voice passes when it scores against A like a B does, below that distribution's upper end; then his
      ear decides. Real-against-real pairs check that ECAPA separates speakers on this data at all.
    - **Perturbations**, from each "nice" speaker: linear combinations towards the nearest speaker of the
      same gender and towards the gender's centroid, at a few weights; steps of ±1σ and ±2σ along the top
      principal directions of the speakers' vectors.
    - **Local or global directions**: Juha expects them to be local, the model being nonlinear (a tangent
      space). Tested by stepping along the same global direction from several speakers and comparing what
      the step does to the rendered pitch, brightness and ECAPA position, and by the principal angles
      between neighbourhood and global PCA bases (thin, with 16 speakers per gender).
    - **Kokoro's released voices** (`af_nova` and others), both ways: the voicepack ported as it is, and
      extracted through our encoders from stock Kokoro's audio.
    - Listening only at the end: the candidates that pass the measure, each beside its source clone,
      labelled as a measurement.
    - **First results, on epoch 2** (2026-12-12; the lab's `perturb-voices.py`, `render-voices.py`,
      `voice-ecapa.py`, `pc-effects.py`). ECAPA separates the real speakers well: a clip scores 0.66–0.91
      against its own speaker's centroid, 0.29–0.61 against the nearest other. **The model reproduces
      speakers only weakly yet**: 14–15 of 32 clones are nearest their own speaker's real clips, and the
      clone's margin over the most similar other clone runs from 0.27 down to below zero, so the measure is
      informative only for the well-reproduced speakers (of the "nice" ones: 8800, fb0d052d, def01509,
      97ca0854; 18c299f1, 14795b73, f6c374d6, cfb162f7, 4eeeb22a). **Linear combinations barely move a
      voice** (towards the nearest speaker or the centre at t = 0.55, still 0.84–0.92 ECAPA-similar to the
      clone); **steps of 2σ along the first principal direction move it most** (0.48–0.77). **Local or
      global**: for the men the first direction is global — from all seven starting speakers, +1σ raises
      pitch 2.9 semitones (spread ±0.5), the spectral centroid 108 Hz and the alpha ratio 1.7 dB, a single
      higher-brighter-more-effort axis. For the women it is not (its pitch effect runs from −2 to +1.75
      semitones by starting speaker), and the second and third directions, both genders, have spreads larger
      than their means: local, or changing something these measures do not see, since they still move the
      ECAPA identity. The principal angles agree: 9–20° between the neighbourhood and global first
      directions, 30–86° for the second and third. Seven starting points and ~12 s of audio each; Kokoro's
      rendering is not deterministic (a re-render moved one clone's identification), but **its test–retest
      noise is small**: two renders of all 284 voices differ in similarity to the base speaker by 0.002 at
      the median and 0.014 at most, flipping 3 of 252 verdicts, against clone margins of about 0.1 where
      the measure is informative (the lab's `perturb-epoch.sh`, `ecapa-retest.py`). Listening set: the lab's `samples/2026-12-12-perturbed-voices`. **No
      conclusions until later epochs** (Juha): the model is two epochs into Stage 2, and how distinctly it
      reproduces speakers, and so all of the above, may still change; the measurements are to be repeated.
  - **One checkpoint for Kokoro's languages plus German and Finnish** (Juha, 2026-12-13, longer term): pack
    kikiri's German and our Finnish onto Kokoro, since a 40M model (Phonon) already holds several languages
    including Finnish, and Kokoro has 82M. Kokoro's training data is unreleased, so one way to keep its
    languages is rehearsal on its own output: stock Kokoro generates the English, Japanese and the rest that
    are mixed in beside the new languages' data (teacher-generated rehearsal; how well it works for TTS is not
    checked). Also wanted: a rally-English checkpoint, English with a Finnish accent, as `ff_siwis` speaks
    English with a French one.
    **Tried on epoch 7** (2026-12-14; the lab's `listening/rally-english.md`): English read through Finnish
    espeak, letter by letter, is "out" ("for the matk today" — "not even rallienglanti sounds like that"); but
    English phonemes (Misaki, Kokoro's English front end) on the Finnish checkpoint are "close to what I'm
    looking for": `af_nova` with "a recognizably Finnish accent", if a bit fast. So the English phoneme
    embeddings survived the Finnish fine-tune that never used them, and the Finnish training shows as the accent.
  - **A blog post on JAMK's platform** (Juha, 2026-12-13): the project, written up from this sketch and the lab's
    listening notes, once v1 has a result to tell. **Naming in the writeup** (the maintainer asked for it clear,
    2026-12-14): say the stage every time, *Stage 1 epoch N* and *Stage 2 epoch N*, counted from 1 as the training
    log shows them; the checkpoint files count from 0 (Stage 2's epoch 3 is `epoch_2nd_00002.pth`), and Stage 1's
    result is `first_stage.pth`. In this sketch an epoch with no stage named is Stage 2's, and runs A–D continue
    from Stage 2 epoch 3, the last before joint training.
  - **A voicepack extractor for users** (Juha, 2026-12-12): once this works, an app that makes a voice
    from the user's own clips. Plus, if feasible, a mode that makes a voice by adjusting parameters; if
    the principal directions turn out local, plain sliders along them may not be.
- **If it works, the Finnish voice(s) get released** (Juha, 2026-12-08), the shape still open. The
  wish: Kokoro, plus kikiri for German, plus our Finnish fine-tune, as one package Raven pulls in, so the
  voice list gains two languages. A fitting shape, from what is verified above: **one checkpoint per
  language (327 MB each), voicepacks shared** — Raven picks the checkpoint by language and the voice by
  name, loading checkpoints lazily. A single multilingual checkpoint would need Kokoro's unreleased
  training data to keep its other languages. If Kokoro's voices carry over to our Finnish checkpoint as
  they did to the German one, the Finnish voice list needs no voice derived from anyone. Raven would need
  a strict loader for kikiri-format checkpoints, espeak G2P for `de` and `fi` (stock Misaki has it), and
  a language-to-checkpoint map.
- **The Finnish training recipe gets open-sourced too, if it works** (Juha, 2026-12-09), data cleaning
  included. The datasets cannot be re-shared, so the recipe takes the original dataset packages as its
  input: every step from those packages to training data has to be a script, with choices made by ear
  (speakers, books) kept as lists the scripts read.
- **G2P needs no system package.** Misaki runs espeak-ng from
  [`espeakng-loader`](https://pypi.org/project/espeakng-loader/), a wheel bundling `libespeak-ng` 1.52 and
  its data, Finnish included, for Linux, macOS and Windows on x86 and ARM; `kokoro` depends on
  `misaki[en]`, which pulls it in. Verified 2026-12-08: the library the process maps hashes identical to
  the wheel's, not the system's. `misaki.espeak.EspeakG2P(language="fi")` works as installed. What its
  Finnish gets wrong, tested:
  - **Long consonants are consistent by class**: stops take the length mark ("kukka" → `kˈukːa`,
    `tˈytːø`), continuants a doubled letter (`kˈissa`, `kˈello`, `sˈaŋŋen`). A convention, learnable.
  - **Numbers**: cardinals are right ("1917" → *tuhat yhdeksänsataa seitsemäntoista*); decimals
    ("21,5"), clock times ("14.30") and inflection are not. Inflected ordinals are hard for any system
    (Juha: hard for native speakers too).
  - **Loanwords are read as Finnish spelling.** Sometimes right, as Finns say it: "WhatsApp" → *vhats
    app*, "Hiace" → *hiase*. Sometimes not: "Shakespeare" should be *šeikspier*, and "Toyota" comes out
    with a Finnish *y* where Finns say *tojota*. Juha: case by case for every foreign word; some common
    ones have a de facto standard pronunciation, and for the rest a default rule — as in the original
    language, or as written, as if native. Some have two accepted forms (*sähkömagneettinen* with or
    without *ng*), and either is correct.
  - **Foreign letters** (Juha): Å, found only in Swedish words and names such as *Åland*, is said as O;
    W, unused in modern Finnish, as the native V — *Volkswagen* has both, and V as German "fau" is
    foreign to Finns. In loanwords, W is typically a bit wider than V, to tell them apart; V does in a
    pinch, but sounds rural. Kokoro has `w` in its symbol set, so the lexicon can give loanwords a real
    w. Finnish itself has no z sound and no English j sound, but loanwords may: *Zürich* has a sounded
    z, while *pizza* is effectively *pitsa*. espeak agrees on Å, W and *pitsa*, but makes
    every Z a *ts* (*tsyrikh*, *tseniitti*), so Z belongs in the loanword lexicon. espeak's *volksvagen*
    and *tsyrikh* are acceptable, but sound a bit rural (*lande*): **the register to aim for is a city
    dweller's, who pronounces foreign words correctly** (Juha) — which settles the loanword default
    above towards the original language's pronunciation.
  - So the work is a **normalization layer in front of espeak** — numbers in context, a loanword lexicon,
    a default rule — rather than a G2P of our own.
- **The normalization layer, designed 2026-12-08** (with Juha; it lives in Raven, unless split off as a
  library, since Raven's TTS needs it at inference):
  - **Numbers through `num2words`** (LGPL-2.1), which does all fourteen Finnish cases, ordinals in any
    case, decimals and years (checked: 18 illative *kahdeksaantoista*, 1917 illative *tuhanteen
    yhdeksäänsataanseitsemääntoista*). What is ours is choosing the case:
    - **A colon ending names it**: "1917:ssä" inessive, "5:nnen" a genitive ordinal, "18:aan" illative.
    - **A numeral with a trailing period is an ordinal** ("5. luku"); dates ("8.12.2026") are a pattern
      of their own.
    - **Separators**: comma and dot are both decimal (programmers write a dot, in Finnish too); a colon
      followed by digits is a time ("14:30" — the colon is what Finns write, whatever the language
      authority says); a dot is a time only after "klo" or "kello".
    - **A bare numeral agrees with the noun after it**, which matters almost always — "3 kissalle" is
      *kolmelle kissalle*; writing "3:lle" is the older convention, now rare. **spaCy's Finnish model
      tags the noun's case correctly**, tested on the hard cases: *kalkkunaa* partitive and *kalkkunan*
      genitive, where reading the ending alone would take *-na* for an essive (*kalkkuna*, *Kiiruna*,
      *piina*). A partitive noun keeps the numeral nominative ("3 kissaa", *kolme kissaa*). spaCy is
      already Raven's; the Finnish pipelines are CC BY-SA 4.0, a license on the pipelines, not on
      Raven's BSD code.
    - **Units and currencies inflect with the numeral**: "3 km:n matka" is *kolmen kilometrin matka*. So
      each unit needs its case forms: some twenty units by fourteen cases, a table an LLM can draft for
      review.
  - **A lexicon for loanwords and names**: a TSV in Raven, entries as Finnish-style respellings
    ("Shakespeare → Šeikspiir") that espeak then phonemizes, with IPA as an escape hatch for sounds
    Finnish spelling cannot write (a wider w, a voiced z, English j). Matched on stems so Finnish endings
    carry through ("Shakespearen", "Zürichissä") — the machinery `grimoire`'s `lorebookcore` already
    has, with its Finnish-tuned rules for stem length and consonant gradation.
  - **Abbreviations, decided 2026-12-09** (Juha): espeak-ng misreads them however they are written ("EU:n"
    *eeuu : än*, "USA" *usa*), so they are respelled before it. **A table, one row per abbreviation**, with its
    kind and reading, revised as we go:
    - **Spelled**, in Finnish letter names with the case ending attached: *SDP:n* → *äsdeepeen*. A
      consonant-final letter name takes a stem before the ending: R *är* → *ärrä-* (*ECR:n* → *eeseeärrän*),
      Z *tset* → *tseta-* (*tar.gz:n* → *tar-geetsetan*). The others follow the R pattern: *äffä-*, *ällä-*, *ämmä-*,
      *ännä-*, *ässä-*, *äksä-* (confirmed by Juha).
    - **A space starts a new main stress**, Finnish stressing every word's first syllable, so a reading's spacing
      chooses its stress groups (*uues aa*); **a hyphen starts a secondary one** (*ee-uu*: primary on E,
      secondary on U, Juha). espeak-ng cannot be told a secondary stress by spelling ("eeuu" swallows the U,
      "ee-uu" and "ee uu" stress both, checked 2026-12-09), so the respelling phonemizes the parts apart and turns
      every primary after the first into a secondary.
    - **The table is a LibreOffice spreadsheet** in the lab (`configs/abbreviations.ods`), easier to edit than a
      TSV in an office app; `git diff` shows it as text.
    - **Roman numerals are numbers, not abbreviations** (Juha, 2026-12-09, on "Geneve II"), but "looks like a
      Roman numeral" cannot decide alone: VoxPopuli's other one, "jääkiekon MM", is an abbreviation. So the table
      wins, and an unlisted valid Roman numeral after a capitalized word goes to the number expander. **Its
      reading depends on what it names**: the speaker said *Geneve kakkonen*, the numeral noun, and Juha accepts
      it (compound *Geneve-kakkosneuvottelujen*); **decided**: a plain cardinal as the default
      (*Geneve kaksi*), and a table for regnal numbers, read as ordinals (*Kaarle kahdestoista*). num2words has
      no numeral nouns (*ykkönen*, *kakkonen*, …), so those would need a small table of their own. VoxPopuli has
      only the two "Geneve II", so for training data the two clips are excluded, and the rules wait for the port
      to Raven, where LLM text has more ("Elisabet II", "World War II").
      **W is *vee***, not *kaksoisvee*, in a spelled abbreviation (*WHO* → *vee-hoo-oo*): the long name is what a
      native speaker reduces (Juha). Where V and W meet, the reduction collides (*VW* would be *vee-vee*), and a
      speaker who doesn't mind sounding a little pedantic says *vee-wee-konsernin*, the *wee* intentionally wide
      and exaggerated: a reading the table writes through the IPA escape hatch. Not in our data; needed in Raven.
    - **Read as a word**: *ETYJ:in* → *etyjin*; read the English way as a Finnish word, with *-i-* before endings
      when it ends in a consonant: *CAP* → *käp*, *käpi-*. *CETA* by its expansion (*Comprehensive*: *keta*).
      **An abbreviation that could be read as a word often is** (Juha: "often", not always), so for one not in the
      table, a pronounceable shape could default to a word reading and the rest to spelling — the fallback for
      runtime, with "pronounceable" a rule still to write. Exceptions defy prediction: *USA* is *uues-aa*, yet
      *NSA* is spelled, *än-äs-aa*.
      **Established abbreviations have a standard reading** (*UNICEF* always as a word, *unisef*); **short-lived
      political ones are known only from recordings** (Juha), so the training table is checked against VoxPopuli's
      own clips (the lab's `scripts/abbreviation-clips.py`), with Juha's readings before listening kept as a data
      point (tag `abbreviations-before-listening`). The automatic check against Whisper leaves 55 edge uses and one departure,
      which training drops; hearing what their speakers said is optional, for later, when the table is ported
      into Raven (Juha, 2026-12-10).
    - **Exceptions** to the letter names: *USA* → *uues aa*, the U and S run together.
    - **Units in a table of their own**, SI with its prefixes: "a shortish table, even with prefixes" (Juha).

    **Built in the lab first, for agile testing, then ported into Raven.** The lab's
    `scripts/abbreviation-inventory.py` finds 111 abbreviations (998 occurrences) in VoxPopuli's Finnish text and
    none in Common Voice's sentences or the LibriVox texts; *EU* alone is 690. Juha writes down how he would
    pronounce them, without promising to know every one.
  - **Foreign words at scale**, 10³–10⁵ of them, beyond any hand-written list. **Proposed**: a word not found
    in a Finnish word list (the Institute for the Languages of Finland's *Nykysuomen sanalista*, which Juha
    has used academically; Kotus's open-data page lists it under LGPL, EUPL 1.1 and CC BY-ND 3.0, any of them
    — LGPL suits Raven, using it unmodified; to confirm at download, since a registry records slightly
    different terms), but known to Misaki's English dictionary, takes Misaki's English pronunciation — already
    in Kokoro's phoneme set, spoken by the same checkpoint, so no second engine and no voice to match — mapped
    to a Finnish city dweller's version by a table of some forty phonemes (Juha to design: ɹ→r, keep æ, θ kept
    or mapped as a register choice). That covers English, likely the bulk; for names and other languages, an
    LLM-drafted lexicon of the most frequent, spot-checked. **Whether the Finnish fine-tune can still say
    English phonemes is open** — kikiri retrained every module on German only, yet its German base still says
    English fine (heard 2026-12-09); our Finnish smoke checkpoint adds an echo of a few milliseconds, slightly
    metallic — the first quality signal from our own training, after 23 minutes of mixed-microphone data, to
    check against the real run. Juha: sounding like a native Finnish speaker comes first, and losing English
    would be funny but acceptable.
  - **Other languages' loans** (Juha): German ones exist, rare (*zeitgeist* as *tsaitgaist*;
    *schadenfreude* has a native equivalent, so nobody uses it). French loans mostly do not exist as such
    (*genre* counts as Finnish and is said as written). Japanese loans nearly just work — *anime*, *sushi*
    — since Finnish sounds are nearly a superset of Japanese ones, except that the romanized J is voiced
    (as in English) and the romanized Y is the Finnish j. A cultured Finn expects Swedish said correctly
    (*smörgåsbord* as *smöörgosbuurd*), as a cultured Brit is expected to manage French and German: a v2
    feature. And the Swedish meant is *finlandssvenska*, pronounced like archaic Swedish; Finns are not
    good at making out *rikssvenska*, least of all from Skåne.
  - **Engines** (Juha): one TTS engine at a time by reflex, switching when the user changes language, on
    the fly later; loading two at once only if it buys real functionality — and the English route above
    needs only a second phonemizer, not a second engine.
- **Kokoro has no Finnish at all**, not even an attempt — but a fine-tune managed German, which shares
  some pronunciation structure with Finnish. **More languages** would be interesting if the model has
  the capacity (Juha): German is already done by kikiri-tts and could be adopted; Finnish is critical
  locally but highly specific.

Leads as of 2026-12-07:

- **Ruled out for Finnish: Chatterbox Multilingual** (Resemble AI, MIT; 0.5B parameters). The deciding
  test, 2026-12-07, is at the end of this entry: even a real Finnish speaker's full conditioning comes out
  heavily accented towards English, so its Finnish is weak in the model itself, beyond what any reference
  or blend can fix. What else was learned stays below, for the next engine that clones voices.
  From its README and source, read 2026-12-07 — what a listening session would not add:
  - **Finnish is in V3**, the current release, in the supported-language list.
  - **One built-in voice, otherwise cloning.** Generation takes a ~10 s reference clip; without one it
    uses the single voice shipped as `conds.pt`. No preset library. But the conditioning a clip produces
    is an object the model loads from a file, as it does the built-in voice, so **presets can be made**:
    condition once on a clip, ship the result. With Kokoro clips as the references, that is the route
    above, and it meets the preset requirement.
  - **The accent question is documented**: a reference clip in another language than the text may carry
    its accent across, mitigated by setting `cfg_weight` to 0.
  - **A knob, `exaggeration`** (default 0.5), which feeds an emotion-intensity input — of interest under
    *Tone of voice* below.
  - **Every output is watermarked** (Resemble's PerTh), imperceptibly.
  - **No word timings**, so lipsync would come from forced alignment.
  - **Abandoned, by its own account**: Resemble AI has left voice AI for deepfake detection, and the README
    calls the repository an archive, with no support or updates. So it would be vendored from the start.
  - **Its pins clash with Raven's environment**: `torch==2.6.0` and `torchaudio==2.6.0` below Python 3.14,
    `transformers==5.2.0`, `numpy<2` below 3.13, `gradio==6.8.0`, `diffusers==0.29.0`. Raven runs numpy
    2.4/2.5 and transformers 5.26, so using it means loosening the pins in a vendored copy, or a separate
    process with its own environment. **Vendoring is preferred** (Juha): it saves users from starting
    several servers or containers. Whether the pins can be loosened needs an investigation — **worth doing
    only if Chatterbox is still the most promising Finnish lead** when the time comes.
  - **Listened to, 2026-12-07: mixed.** V3 in a venv of its own, two Finnish texts (a translation of the
    settings editor's Lorentz paragraph, and length minimal pairs: *tuli, tuuli, tulli*), in the built-in
    voice and cloned from an `af_nova` clip at CFG 0, 0.3 and 0.5. Juha's verdict:
    - **The built-in voice is outright bad.**
    - **The Kokoro clones are better but not usable**: recognizably `af_nova`, with an accent so thick it
      sounds like someone who has only just learned the basics of Finnish. Lowering CFG to 0 did not cure it.
    - **The engine is still welcome**: a voice-cloning model with Finnish among its languages would be worth
      having, **if clean Finnish reference clips of both genders can be found**. Where they would come from
      is open, given that the characters are original rather than likenesses of real people. The first idea
      (Juha): search for permissively licensed voice clips. Mozilla's Common Voice has Finnish — the F5-TTS
      fine-tune above was trained on it — and has been distributed only through Mozilla Data Collective since
      October 2025, so that a contributor who withdraws consent can be removed. Current release:
      [Common Voice Scripted Speech 27.0 – Finnish](https://mozilladatacollective.com/datasets/cmu5vgfuk00aunq07xzlhzvxg)
      (17 September 2026; 253 speakers, about 23 hours; older versions are withdrawn). Read on 2026-12-07:
      - **License CC0-1.0**, "Restrictions/Special Constraints: None provided."
      - **Forbidden**: attempting to determine speakers' identity, and re-hosting or re-sharing the dataset.
      - **Intended use**: training and evaluating speech recognition, also computer-aided language learning
        and language revitalization. Worded as intent, not as a limit.
      - **The platform's general terms** (binding on download) forbid derivative works "except as expressly
        permitted in the Data Consumer License" — which here is CC0, waiving those rights — and require that
        model outputs contain no personal data and are disclosed as machine-generated.

      **Decided** (Juha): no raw clips are shipped, and **no embedding derived from any single real person,
      whatever the license allows** — only a blend of several speakers, mapping to no recognizable person.
      On that reading the license permits it; not legal advice.
      **Its scope, clarified** (Juha, 2026-12-08): **the rule is about creating new voices.** A voice's
      timbre and prosody are arguably personal data, and when we train, verifying permission to reproduce
      a voice is our responsibility. **Voices already released in other systems are fine to use** — the
      German kikiri voices, say — unless they are an obvious ripoff of a celebrity. Synthetic voices are
      preferred where there is a choice, as the ones with the least legal baggage.
      **Restated** (Juha, 2026-12-12): **the constraint is that no voice recognizable as a real person is
      kept or shipped**, a voice being personal data that needs its owner's permission to clone, in a
      free and open-source product as in any other. Blending was one way to meet it, always tentative; the
      way is chosen by what works. **Also allowed: one speaker's voice perturbed until it is someone else**
      with a similar timbre — a linear combination with other voices, or a step along the directions the
      speakers differ in — once it is both measurably not that speaker (speaker-embedding similarity to
      their clips below the level separating different speakers, calibrated on our data) and audibly not,
      by his ear. Which way is used is decided a posteriori, from what the experiments produce. He expects
      perturbation to work best: the voices he marked "nice" differ too much from each other for a blend of
      them to be likely to work, though that is to be tried second.

      **Blending, from the code.** A Chatterbox voice (`Conditionals`) has two speaker embeddings — the voice
      encoder's, which the code already averages over windows of a clip, and the vocoder's — which are plain
      vectors and blend naturally. It also has a speech prompt: the first ~6 s of the clip as speech tokens
      and ~10 s as a mel spectrogram, time sequences from one recording that cannot be averaged. So a blend
      mixes embeddings and takes its prompt from one recording. **One variant worth trying: the prompt from a
      Kokoro clip, the embeddings blended from Finnish speakers** — whether the embeddings then pull the
      pronunciation towards Finnish, or the prompt dominates and keeps the accent, is untested. Crowd-sourced
      recordings may also not be clean enough to embed from.

      **Tested locally, 2026-12-07**, with Common Voice 27.0 Finnish (never shipped). Per gender, the eight
      speakers with the most clips each gave a ~13 s reference; the two embeddings were averaged across them
      (the voice encoder's renormalized, as its own `utt_to_spk_embed` does for one speaker's utterances).
      Three variants, both texts: one speaker's full conditioning (the ceiling), the blend with that
      speaker's prompt, and the blend with a Kokoro prompt (`af_nova` or `am_echo`) at CFG 0. Juha's verdict:
      **all of them, the ceiling included, are heavily accented towards English**, and the Kokoro-prompted
      female run stopped dead after the spelled-out year — a single 39-letter compound — leaving silence.
      Only that run: the other variants read the same text to the end, so the failure belongs to that
      combination (an English prompt at CFG 0, the weakest text guidance of the three), not to the model's
      Finnish as a whole. One run, so the cause is not established.
      The blending mechanics work; the model's Finnish does not. The ~10-line recipe for blending (detach
      and clone the conditioning, average both embeddings, swap them into another clip's conditioning) is
      reusable for any engine built the same way.
  - **5.7 GB of VRAM** while generating (observed by Juha), against Kokoro's 82M parameters — this model has
    0.5B. It needs to come down to fit beside the LLM and THA3. Half precision would be the first thing to
    try; untested.
- **Ruled out: Piper `fi_FI-harri`** (MIT voice, CC0 training data, fine-tuned from the English `lessac`
  voice). Small and fast, but a Hugging Face discussion reports severe pronunciation errors, stretched
  phonemes, and unstable reading of numbers and letters, which fails the first requirement.
- **Ruled out for shipping, worth hearing: Gradium's Phonon** ([blog, 2026-12-10](https://huggingface.co/blog/phonon-15-languages)):
  small on-device models, about 40M parameters (50.5M listed) per language, Finnish among fifteen
  (`gradium/phonon-40m-fi`), with voice cloning and a Rust runtime fast on a CPU; ranked first on the Open TTS
  Leaderboard's word error rate in 9 of its 10 new languages, per the post. **Weights CC BY-NC 4.0**, so not for
  Raven, by the same rule as Koskinen's below; architecture, sample rate, training data and text front-end not
  stated. One more to hear beside v1 and Harri, as a reference for what a small Finnish model can do (Juha,
  2026-12-11); its test sample sounds much more natural than Harri (Juha). Whether it has a female Finnish voice
  is not known; word timings presumably not (a guess), which an aligner in Raven would supply anyway.
- **Ruled out: Asmo Koskinen's Finnish models**, all CC-BY-NC-4.0 — non-commercial, which blocks them for
  the commercial partners who want to use Raven, as it does NLLB-200 in `TODO.md`. They are
  [SanoTTS](https://huggingface.co/AsmoKoskinen/SanoTTS_Finnish_Model) (4.4M parameters, distilled for a
  Raspberry Pi), the Piper voice it was distilled from, and an
  [F5-TTS fine-tune](https://huggingface.co/AsmoKoskinen/F5-TTS_Finnish_Model) with several speakers,
  trained on Common Voice, VoxPopuli and LibriVox Finnish, which cannot read numbers. That last one does
  show a multi-speaker Finnish fine-tune can be done from public speech data, should no engine qualify as
  it stands.
- **Not Qwen3-TTS**: it has no Finnish, per the Oamk article under *On being first* below, whose avatar
  speaks Finnish through Piper on its server version.

### Tone of voice

Kokoro has no tone of voice. Juha expects it to arrive as **native TTS in an LLM, or as something that plugs
into its activations**, since choosing a tone needs the speaker's emotional state and intent. If the
activation readout of the emotion-vector sketch lands, the same signal could serve the voice as well as the
face. A prediction, not a plan.

### The LLM side of Finnish

`TODO.md` records Qwen, Gemma and Gemini as understanding Finnish without producing acceptable Finnish. A
coworker has Qwen 3.8 27B writing fluent Finnish — at least far more fluent than anything Juha has got —
so it is not a limit of the model family. Which difference matters is open:

- **The model.** Juha runs Qwen 3.8 Flash Next (125B-A6B, plus 55B of n-gram embeddings), a technology
  preview of Qwen 4.0. Juha's hypothesis: a preview checkpoint may have been released before its training
  was complete.
- **The serving setup**: quantization, KV cache type, sampler settings.

And there are LLMs trained for Finnish: the Oamk avatar (under *On being first* below) runs **Poro 2**,
trained on the LUMI supercomputer and called the more fluent of the two, and the lighter **Ahma**.


## 2. The JavaScript avatar client

**Decided** (Juha): urgent — the roadmap lists it as near-term, and this section is why the window is
closing. **Decided too**: no public claim that Raven is the first of its kind until a focused search backs it.

**AI companion apps are standardizing on Live2D**, and some now advertise generating a Live2D model from a
single image. So THA3 needs to be out there, as a client others can drop in, before Live2D is what
everybody has already settled on.

- **Licensing.** Live2D's Cubism Core is under Live2D's proprietary license, and publishing needs an
  agreement, waived for individuals and businesses under ¥10M a year in revenue. **THA3 is MIT-licensed.**
- **What each costs and gives.** THA3's point is animating a single image; the face cels Raven has had for
  about a year give up part of that, and a Live2D model made from one image narrows the gap from the other
  side. A traditional-CG rig sounds easier on the GPU than THA3's ~500 MB network (Juha's impression; he has
  not used Live2D, so what a rig can do is not known here).

**Speech in the browser: `kokoro.js`** (Juha, 2026-12-18, noticed in Kokkoro's vendored Kokoro, at
`kokoro/kokoro.js/`). hexgrad's own JavaScript library, `kokoro-js` on npm (1.2.1, Apache 2.0), runs Kokoro
"100% locally in the browser" through [Transformers.js](https://huggingface.co/docs/transformers.js), on the
ONNX export `onnx-community/Kokoro-82M-v1.0-ONNX`, with WebAssembly or WebGPU as the backend, and phonemizes with
the npm `phonemizer` package (its README and `package.json`, read 2026-12-18). For the JS client that could mean
speech with no server at all. Open, for when the port starts: whether it returns the word timestamps the
avatar's lip sync uses; whether its phonemizer speaks Finnish; and exporting our Finnish checkpoint to ONNX,
which nothing does yet.

**What Raven's avatar has.** SillyTavern already supports 28-sprite sets, so that the same distilBERT
classifier can pick among them; the 28 emotions are not the new part. Raven animates them in real time,
with believable idle motion and lip-synced TTS, and has done so for a year.

**On being first.** As far as Juha has seen, nobody has put avatar technology on a scientific librarian or a
virtual lab assistant. Companions use avatars; research builds them — Alibaba's
[LiveAvatar](https://github.com/Alibaba-Quark/LiveAvatar) ([arXiv:2512.04677](https://arxiv.org/abs/2512.04677),
streaming audio-driven generation from a 14B diffusion model on five H800s) and
[TaoAvatar](https://pixelai-team.github.io/TaoAvatar/) ([arXiv:2503.17032](https://arxiv.org/abs/2503.17032),
full-body Gaussian-splatting avatars for mobile and AR); and professional LLM tools stay text-only, with an
image input at most. A reasonable read, not a checked one. **Before claiming it publicly, run a focused
search on avatar technology outside AI companions.**

**Checked so far: an Oamk talking avatar (2026), which does not contradict the claim.** Risto Ihalainen,
[*Puhuva avatar toimii ilman pilvipalvelua, kun paikallisuus tehdään tietoisesti*](https://oamkjournal.oamk.fi/2026/puhuva-avatar-toimii-ilman-pilvipalvelua-kun-paikallisuus-tehdaan-tietoisesti/),
Oamk Journal 172/2026 (30 November 2026), from Oamk's [Arctic AI-botti](https://oamk.fi/hankkeet/arctic-ai-botti/)
project (2025–2027, Pohjois-Pohjanmaan liitto and EU funding). A **3D** avatar with Three.js lipsync timed
to the speech, running locally: Whisper over WebGPU, the Finnish LLMs Poro 2 and Ahma through Ollama, RAG
over an organization's documents plus Finnish Wikipedia, and for speech the Windows voice Microsoft Heidi
locally or Piper on the server. Its use is an event information desk (FutureTech Oulu, October 2026), and
the article is about local versus cloud AI; it says nothing of research or literature work. A prototype,
with no code published. So it is neither a librarian nor a lab assistant, and it shows no emotions or
single-image animation — but it is the nearest thing found, and a Finnish group working on the same local
stack is worth knowing about.


## 3. Visibility

**Decided** (Juha): grassroots, starting small, not an ad campaign. **Open**: the plan itself, for a session
in the next month or so.

Raven is unknown, and 0.2.11 would already be useful to researchers. There is no advertising budget, the
internet is hostile to self-promotion, and grassroots interest is more believable than any campaign.

**Installation comes first.** Not necessarily PyPI — the bar is that Raven is no harder to install than
other ML/AI apps, and today it is:

- **NVIDIA users** (Windows and Linux) have to add an install flag.
- **AMD users on Linux, and macOS users,** have to edit a configuration file before installing.

Those are no-gos for many potential users, especially researchers who are not programming-native. Juha's
own reaction to another project in that state would be to star it to note interest and come back much later,
once the packaging is up to a reasonable standard. That is the reaction to design against.

**Windows users want an installer** (`.exe`, with an uninstaller registered where Windows keeps them) — or
better, **a portable distribution**: many Windows users in organizations have no admin rights, and nothing
Raven does needs them.

That is what makes Raven a proper open-source product rather than a repository to clone.
