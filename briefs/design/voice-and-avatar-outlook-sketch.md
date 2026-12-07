# Sketch: the voice, the avatar, and getting them seen

**Status: a discussion sketch.** Written 2026-12-07 from a conversation during a PR sweep. **Decided**
(Juha): Kokoro stays, as one engine among several rather than the only one; Python 3.11 support stays for
now; the JavaScript avatar client is urgent; no public claim that Raven is the first of its kind until a
focused search backs it. **Open**: which other engines, and how Raven picks between them; everything under
*Visibility*, which wants a session of its own.

Related: [`emotion-vector-avatar-sketch.md`](emotion-vector-avatar-sketch.md) (the avatar's emotion read
from the model's activations), the roadmap's *JavaScript avatar client*, and in `TODO.md` the Kokoro fork
item with its forced-alignment note (2026-07-28), and the Finnish demo path.

## Kokoro stays

Juha, 2026-12-07: Kokoro's voice set is part of the technocultural heritage by now, as much as classic PS1
games are, and that alone is reason enough to keep it alive, whatever TTS does next. Three voices are named
as having lasting value: `af_nova`, and the French and Japanese voices reading English.

So the direction is **optional support for other engines, with Kokoro kept**, not a replacement.

## The Python ceiling

kokoro and misaki cap at `<3.13`, and Raven's `requires-python` is `>=3.11,<3.13` because of it. Dropping
3.11 would leave Raven on 3.12 alone, so **3.11 stays until the ceiling moves** (Juha, 2026-12-07). Two
ways to move it, both substantial:

- **Vendor Kokoro and make it work on 3.13 and later.** The `TODO.md` item to fork kokoro/misaki is this
  route.
- **Add another engine, and recover the timings by alignment.** The lipsync driver needs per-word timings
  and a phoneme string per word, which Kokoro happens to report and no other engine is known to. The
  2026-07-28 note under the same `TODO.md` item found that forced alignment (`torchaudio`'s
  `Wav2Vec2FABundle`) plus engine-independent G2P covers both, because `lipsync.build_phoneme_stream`
  already spreads a word's span linearly over its phonemes. That would make the engine choice free.

## What TTS is missing: tone of voice

Kokoro has no tone of voice. Juha expects that to arrive as **native TTS in an LLM, or as something that
plugs into its activations**, since choosing a tone needs the speaker's emotional state and intent, and
those live in the model rather than in the text. That is the same signal the emotion-vector sketch reads
for the face, so if the activation readout lands, the voice could use it too. A prediction, not a plan.

## Finnish

**No Finnish-capable TTS is the blocker for Finnish as a supported language.** Leads as of 2026-12-07,
none tested:

- **Chatterbox Multilingual** (Resemble AI, MIT): Finnish (`fi`) is in the 23-language release's list.
  Version 3 (June 2026, 25 languages) is not confirmed to keep it — check `SUPPORTED_LANGUAGES` in the
  installed version.
- **Piper `fi_FI-harri`** (MIT voice, CC0 training data, fine-tuned from the English `lessac` voice): small
  and fast, but a Hugging Face discussion reports severe pronunciation errors, stretched phonemes and
  unstable reading of numbers and letters.
- **SanoTTS Finnish Model** (`AsmoKoskinen/SanoTTS_Finnish_Model` on Hugging Face): exists; nothing else
  known.

Each would need timings from alignment rather than from the engine, which the section above already wants.

**The LLM half is not a model-family limit after all.** `TODO.md` records Qwen, Gemma and Gemini as
understanding Finnish without producing acceptable Finnish. A coworker has since configured a Qwen to write
fluent Finnish (Juha, 2026-12-07), so the limit is in configuration, and how is worth asking them.

## The avatar's window

The JavaScript avatar client is on the roadmap as near-term; this adds why it is pressing. AI companion
apps are standardizing on **Live2D**, and some now advertise generating a Live2D model from a single image
(seen 2026-12-07 on a companion app's site). Two differences matter:

- **Live2D is proprietary**: the Cubism SDK's Core is under Live2D's proprietary license, with a
  publication agreement required, waived for individuals and businesses under ¥10M a year in revenue.
  **THA3 is MIT-licensed.**
- **Cost against flexibility.** A traditional-CG rig is presumably far lighter on the GPU than THA3's ~500 MB
  network. THA3's point is animating a single image, which the face cels Raven has had for about a year give
  up in part; and if a Live2D model can be made from one image, that advantage narrows from its side too.

What Raven has that a sprite or a rig does not, per Juha: 28 emotions, animated in real time, with
believable idle motion and lip-synced TTS, working now.

**On being first.** As far as Juha has seen, nobody has put avatar technology on a scientific librarian or a
virtual lab assistant: companions use avatars, research builds them (Alibaba's LiveAvatar and TaoAvatar),
and professional LLM tools stay text-only. That is a reasonable read but not a checked one, so **before
claiming it publicly, run a focused search on avatar technology outside AI companions.** One lead to start
from: an Oamk Journal article (2026) on a locally run talking avatar in Finnish, using Piper.

## Visibility

Raven is unknown, and 0.2.11 would already be useful to researchers. Constraints, from Juha: no advertising
budget, an internet hostile to self-promotion, and grassroots interest being more believable than any
campaign. So **start small and do not come across as an ad campaign**. Packaging, meaning PyPI, is a
separate job, needed before Raven can be called a proper present. The plan itself is the next session's work.
