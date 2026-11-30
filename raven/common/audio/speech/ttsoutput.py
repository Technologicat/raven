"""What the TTS engine's output looks like, and the conversions on it that need no engine.

The constants of Kokoro's output (its sample rate, its phonemizer's diphthong shorthand), the cleanup that
makes its word metadata lipsync-ready, and the encoding of its audio to bytes and back. Shared by the engine
(`raven.common.audio.speech.tts`), Raven-server, and the client, which applies the same cleanup to what the
server sends and so needs it without loading the engine.
"""

__all__ = ["SAMPLE_RATE",
           "dipthong_vowel_to_ipa",
           "clean_timestamps",
           "expand_phoneme_diphthongs",
           "finalize_metadata",
           "encode",
           "decode"]

import io
from dataclasses import replace

import numpy as np

from .datatypes import WordTiming, TTSResult, EncodedTTSResult


# Native output sample rate of the TTS engine (currently Kokoro, which runs at 24 kHz —
# documented in Kokoro's own README). Exposed as a module constant so callers can reference
# it by name rather than reading it off `TTSPipeline.sample_rate` when they don't have a
# pipeline handy. If the engine is ever swapped, update this value and any fixed-rate
# assumptions that follow.
SAMPLE_RATE = 24000


# Misaki's (Kokoro's phonemizer) shorthand for diphthongs → canonical IPA.
# Kokoro emits the single-letter form; most downstream consumers (lipsync, captioning)
# want the two-character IPA form. `expand_phoneme_diphthongs` does the substitution.
#
# Phoneme characters and per-phoneme comments come from Misaki docs:
#   https://github.com/hexgrad/misaki/blob/main/EN_PHONES.md
dipthong_vowel_to_ipa = {
    "A": "eɪ",  # The "eh" vowel sound, like hey => hˈA.
    "I": "aɪ",  # The "eye" vowel sound, like high => hˈI.
    "W": "aʊ",  # The "ow" vowel sound, like how => hˌW.
    "Y": "ɔɪ",  # The "oy" vowel sound, like soy => sˈY.
    # 🇺🇸 American-only
    "O": "oʊ",  # American "oh" vowel sound.
    # 🇬🇧 British-only
    "Q": "əʊ",  # British "oh" vowel sound.
}


def _is_word(s: str) -> bool:
    """True if `s` is a lipsync-meaningful token (not an incidental single-char glyph).

    Multi-char string -> `True` unconditionally.

    Single-char string -> `True` if alphanumeric, or a common punctuation mark
                          (the latter are used in lipsync, to close the avatar's
                           mouth between phrases).
    """
    return len(s) > 1 or s.isalnum() or s in ",.!?:;"


def clean_timestamps(timings: list[WordTiming], for_lipsync: bool = True) -> list[WordTiming]:
    """Filter raw Kokoro word metadata.

    Consists of two filters:

    - **Always**: drop consecutive entries with the same `start_time`. Originally
      seen with Kokoro-FastAPI; not yet confirmed with the in-process Kokoro path
      but kept as a precaution — cost is one comparison per entry.

    - **Only when `for_lipsync=True`**: drop incidental single-char tokens that
      aren't letters, digits, or common end-of-phrase punctuation (``,.!?:;``).
      These tokens tend to be tokenization artifacts (stray apostrophes, dashes,
      whitespace markers) and confuse the lipsync driver if they slip through.
      For captioning / transcript display, these tokens may be relevant —
      disable the filter there.

    The filter preserves the `WordTiming` instances themselves (no copying) — the
    returned list is a subset of the input list.
    """
    out = []
    last_start_time = None
    for timing in timings:
        if timing.start_time == last_start_time:
            continue
        if for_lipsync and not _is_word(timing.word):
            continue
        out.append(timing)
        last_start_time = timing.start_time
    return out


def expand_phoneme_diphthongs(timings: list[WordTiming]) -> list[WordTiming]:
    """Expand Misaki's single-letter diphthong shorthand to canonical IPA.

    Misaki (Kokoro's phonemizer) emits diphthongs as single capital letters:
    `A`, `I`, `W`, `Y`, `O`, `Q` (see `dipthong_vowel_to_ipa` for the mapping).
    Most downstream consumers want two-character IPA — lipsync phoneme lookup,
    captioning, display.

    Returns new `WordTiming` instances with expanded `.phonemes` (does not mutate
    the input). Idempotent: the IPA expansions contain none of the source letters,
    so running twice produces the same result as running once.
    """
    def _expand(phonemes: str) -> str:
        for shorthand, ipa in dipthong_vowel_to_ipa.items():
            phonemes = phonemes.replace(shorthand, ipa)
        return phonemes
    return [replace(t, phonemes=_expand(t.phonemes)) for t in timings]


def finalize_metadata(timings: list[WordTiming]) -> list[WordTiming]:
    """Apply the standard post-processing pipeline to raw Kokoro word metadata.

    Composes `clean_timestamps(for_lipsync=True)` and `expand_phoneme_diphthongs`
    into a single call. Single source of truth for "what does lipsync-ready TTS
    metadata look like?" — both the in-process `prepare` and the HTTP wire path
    in `raven.client.tts.tts_prepare` use this helper, so the sequence can't
    drift between paths.

    Returns a new list of new `WordTiming` instances (`clean_timestamps` returns
    a filtered subset, `expand_phoneme_diphthongs` then returns copies with
    expanded phonemes).
    """
    timings = clean_timestamps(timings, for_lipsync=True)
    timings = expand_phoneme_diphthongs(timings)
    return timings


def encode(result: TTSResult, format: str) -> EncodedTTSResult:
    """Convert a `TTSResult` to an `EncodedTTSResult` by encoding the audio.

    Companion to `decode`: takes raw float audio and produces wire/playback-ready
    encoded bytes. Handles the float → s16 transport cast internally.

    `format`: any PyAV-supported audio format, e.g. `"mp3"`, `"flac"`, `"wav"`.
              Sample rate, duration, and `word_metadata` pass through unchanged.

    Empty `audio_bytes` → empty `EncodedTTSResult` (audio_bytes=b"").
    """
    if not len(result.audio):
        return EncodedTTSResult(audio_bytes=b"",
                                audio_format=format,
                                sample_rate=result.sample_rate,
                                duration=result.duration,
                                word_metadata=result.word_metadata)
    audio_s16 = np.array(result.audio * 32767.0, dtype=np.int16)
    from .. import codec as audio_codec  # noqa: PLC0415 -- PyAV, only when there is audio to encode
    audio_bytes = audio_codec.encode(audio_data=audio_s16,
                                     format=format,
                                     sample_rate=result.sample_rate)
    return EncodedTTSResult(audio_bytes=audio_bytes,
                            audio_format=format,
                            sample_rate=result.sample_rate,
                            duration=result.duration,
                            word_metadata=result.word_metadata)


def decode(encoded: EncodedTTSResult) -> TTSResult:
    """Convert an `EncodedTTSResult` to a `TTSResult` by decoding the audio.

    Companion to `EncodedTTSResult`: takes wire/playback-encoded audio (MP3 etc.)
    and decodes it to the raw float format expected for in-process consumption.
    Sample rate, duration, and word_metadata pass through unchanged.

    Empty `audio_bytes` → empty `TTSResult` (zero-length float array). That
    supports the "cancelled / no audio produced" case from `tts_prepare` without
    a special code path.
    """
    if not encoded.audio_bytes:
        return TTSResult(audio=np.zeros(0, dtype=np.float32),
                         sample_rate=encoded.sample_rate,
                         duration=encoded.duration,
                         word_metadata=encoded.word_metadata)

    from .. import codec as audio_codec  # noqa: PLC0415 -- PyAV, only when there is audio to decode
    _metadata, audio = audio_codec.decode(io.BytesIO(encoded.audio_bytes),
                                          target_sample_format="fltp",
                                          target_sample_rate=encoded.sample_rate,
                                          target_layout="mono")
    audio = audio.astype(np.float32, copy=False)
    return TTSResult(audio=audio,
                     sample_rate=encoded.sample_rate,
                     duration=encoded.duration,
                     word_metadata=encoded.word_metadata)
