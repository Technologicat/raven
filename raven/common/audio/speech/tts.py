"""Text-to-speech engine (Kokoro), as an in-process library.

Two-layer API:

- `synthesize_iter` yields one `TTSSegment` per Kokoro segment, with
  timestamps already rewritten to absolute (from start of whole audio).
  A streaming consumer can forward segments as they come.

- `synthesize` is a thin concatenating wrapper: collect all segments,
  flatten the audio, concatenate the metadata list, return one
  `TTSResult`. The single-response server path uses this.

Audio is float32 in [-1, 1] throughout, at 24 kHz, mono — Kokoro's native output.

Transport concerns (s16 cast, URL-encoding raw phonemes for ASCII-only
HTTP headers, audio-format encoding, Flask Response construction) live
in the server wrapper at `raven.server.modules.tts`. Client-side
remote/local dispatch lives in `raven.client.mayberemote.TTS`.
"""

__all__ = ["TTSPipeline",
           "load_tts_pipeline",
           "get_voices",
           "synthesize_iter",
           "synthesize",
           "prepare",
           "prepare_cached",
           "prepare_encoded_cached",
           "warmup"]

import functools
import logging
logger = logging.getLogger(__name__)

import os
from dataclasses import dataclass, replace
from typing import Iterator, Optional

import numpy as np
import torch

import kokoro

from ...hfutil import maybe_install_models
from .datatypes import WordTiming, TTSSegment, TTSResult, EncodedTTSResult
from .ttsoutput import SAMPLE_RATE, encode, finalize_metadata


@dataclass(eq=False)
class TTSPipeline:
    """Loaded Kokoro pipeline + the on-disk location of its voice files.

    `model_name`: the HuggingFace repo identifier this pipeline was loaded
                  from (e.g. `"hexgrad/Kokoro-82M"`). Available as metadata
                  for diagnostics and info endpoints.

    `kpipeline`: the live `kokoro.KPipeline` instance.

    `modelsdir`: filesystem path where the Kokoro model repo is installed.
                 Needed by `get_voices` — Kokoro itself doesn't expose a voice
                 enumeration API, so we scan `.pt` files under this directory
                 (matching Kokoro-FastAPI's approach).

    `lang_code`: e.g. `"a"` for American English, `"b"` for British.
                 See `load_tts_pipeline` for the full list.

    `sample_rate`: mirror of `SAMPLE_RATE`, for API symmetry with `STTModel`.

    `eq=False` on the dataclass: identity-based hashing, so a `TTSPipeline`
    instance is usable as an `lru_cache` key (see `prepare_cached`). Safe
    because pipelines are singletons per `(model_name, device_string, lang_code)`
    via `_tts_pipelines`.
    """
    model_name: str
    kpipeline: kokoro.KPipeline
    modelsdir: str
    lang_code: str
    sample_rate: int


def _zero_inert_rnn_dropout(model: torch.nn.Module) -> None:
    """Set `dropout` to zero on every single-layer RNN in `model`, where it has no effect anyway.

    Torch applies an RNN's dropout between its layers only, so on a single-layer RNN the setting changes
    no output, and setting it to zero is an exact no-op.
    """
    # Kokoro builds its LSTMs with `num_layers=1, dropout=0.1`. Under ROCm, a nonzero dropout still makes
    # MIOpen set up dropout state, which compiles a HIP kernel at run time; that kernel includes rocRAND's
    # headers, which neither the ROCm Torch wheels nor a minimal system ROCm install provide, so every
    # synthesis failed with `miopenStatusUnknownError`.
    #
    # TODO: if we vendor Kokoro, fix this at the source, in its model definition, and drop this function.
    for module in model.modules():
        if isinstance(module, torch.nn.RNNBase) and module.num_layers == 1 and module.dropout > 0:
            module.dropout = 0.0


# Cache, keyed by (model_name, device_string, lang_code). Same pattern as `nlptools._spacy_pipelines`.
_tts_pipelines: dict[tuple[str, str, str], TTSPipeline] = {}


def load_tts_pipeline(model_name: str,
                      device_string: str,
                      lang_code: str = "a") -> TTSPipeline:
    """Load (and cache) a Kokoro pipeline.

    `model_name`: HuggingFace repo identifier, e.g. `"hexgrad/Kokoro-82M"`.
                  Auto-downloaded via `maybe_install_models` if not present.
                  Downloading the full repo is required even for in-process
                  use, because `get_voices` reads the voice files from disk
                  (Kokoro has no voice-listing API).

    `device_string`: e.g. `"cpu"`, `"cuda:0"`. Forwarded to Kokoro.

    `lang_code`: selects the phonemizer. From Kokoro's README:

        🇺🇸 'a' → American English, 🇬🇧 'b' → British English
        🇪🇸 'e' → Spanish,           🇫🇷 'f' → French
        🇮🇳 'h' → Hindi,             🇮🇹 'i' → Italian
        🇯🇵 'j' → Japanese           (pip install misaki[ja])
        🇧🇷 'p' → Brazilian Portuguese
        🇨🇳 'z' → Mandarin Chinese   (pip install misaki[zh])

        Word-level metadata (`get_metadata=True` in `synthesize`) currently
        supports English only (`"a"` or `"b"`).

    **System-package prerequisite**: Kokoro's phonemizer (Misaki) falls back to
    `espeak-ng` for out-of-dictionary words. If Misaki fails to initialise or
    silently mis-pronounces uncommon text, the OS-level `espeak-ng` is probably
    missing.

    - Linux: `sudo apt install espeak-ng`
    - Windows: see installation notes at https://github.com/hexgrad/kokoro

    Repeat calls with the same `(model_name, device_string, lang_code)` return
    the cached pipeline; the underlying model is loaded at most once per process.
    """
    cache_key = (model_name, device_string, lang_code)
    if (cached := _tts_pipelines.get(cache_key)) is not None:
        logger.info(f"load_tts_pipeline: returning cached pipeline for {cache_key}")
        return cached

    logger.info(f"load_tts_pipeline: ensuring Kokoro models are installed at '{model_name}'.")
    modelsdir = maybe_install_models(model_name)

    logger.info(f"load_tts_pipeline: loading on '{device_string}', lang_code='{lang_code}'.")
    kpipeline = kokoro.KPipeline(lang_code=lang_code, device=device_string, repo_id=model_name)  # Kokoro's parameter is still `repo_id`
    _zero_inert_rnn_dropout(kpipeline.model)

    pipeline = TTSPipeline(model_name=model_name,
                           kpipeline=kpipeline,
                           modelsdir=modelsdir,
                           lang_code=lang_code,
                           sample_rate=SAMPLE_RATE)

    _tts_pipelines[cache_key] = pipeline
    return pipeline


def get_voices(pipeline: TTSPipeline) -> list[str]:
    """List the voices installed on disk for this pipeline, sorted alphabetically.

    Scans `pipeline.modelsdir` for `.pt` files — Kokoro ships one voice per `.pt`.
    The scan is a directory walk over ~30 small files; cheap enough to re-run,
    no internal caching.
    """
    voices = []
    for _root, _dirs, files in os.walk(pipeline.modelsdir, topdown=True):
        for filename in files:
            if filename.endswith(".pt"):
                voices.append(filename[:-3])  # drop the ".pt"
    return sorted(voices)


def _audio_duration(audio: np.ndarray, sample_rate: int) -> float:
    """Seconds of audio in a rank-1 array."""
    return len(audio) / sample_rate


def synthesize_iter(pipeline: TTSPipeline,
                    voice: str,
                    text: str,
                    speed: float = 1.0,
                    get_metadata: bool = True) -> Iterator[TTSSegment]:
    """Synthesize `text` as an iterable of `TTSSegment` objects.

    Yields one `TTSSegment` per Kokoro output segment, in order.

    Timestamps in `segment.word_metadata` are **absolute** (from start of whole audio),
    not segment-relative as Kokoro natively emits them — `t0` is accumulated across
    segments inside this generator so consumers of either API layer see the same
    convention.

    `voice`: one of `get_voices(pipeline)`. Leading/trailing whitespace is stripped
             (SillyTavern compatibility: ST sends whitespace around comma-separated
             voice-list entries).

    `speed`: 1.0 = normal. Practical range ~0.8–1.2. Below that Kokoro starts sounding
             like a broken record player; above, it skips phonemes.

    `get_metadata`: if `True`, each segment's `word_metadata` is a populated list.
                    If `False`, each segment's `word_metadata` is `None`.
    """
    # SillyTavern compatibility
    voice = voice.strip()

    voices = get_voices(pipeline)
    if voice not in voices:
        raise ValueError(f"synthesize_iter: unknown voice '{voice}'; installed voices: {voices}")

    kpipeline = pipeline.kpipeline
    _unused, tokens = kpipeline.g2p(text)

    # Kokoro emits per-segment-relative timestamps; we rewrite to absolute here.
    t0 = 0.0
    for segment_num, result in enumerate(kpipeline.generate_from_tokens(tokens=tokens,
                                                                        voice=voice,
                                                                        speed=speed),
                                         start=1):
        logger.info(f"synthesize_iter: processing segment {segment_num}")

        # float32 [-1, 1], mono, on CPU. The one .cpu().numpy() per segment happens here —
        # this is the engine→common-layer boundary for device locality.
        audio_numpy = result.audio.cpu().numpy().astype(np.float32, copy=False)

        word_metadata: Optional[list[WordTiming]]
        if get_metadata:
            if not result.tokens:
                raise RuntimeError("synthesize_iter: no tokens in segment result, cannot build word metadata.")
            word_metadata = []
            for token in result.tokens:
                if not all(hasattr(token, field) for field in ("text", "start_ts", "end_ts", "phonemes")):
                    raise RuntimeError(f"synthesize_iter: token missing mandatory field (text, start_ts, end_ts, phonemes). Got: {token}")
                word_metadata.append(WordTiming(word=token.text,
                                                phonemes=token.phonemes,
                                                start_time=(t0 + token.start_ts) if token.start_ts is not None else None,
                                                end_time=(t0 + token.end_ts) if token.end_ts is not None else None))
        else:
            word_metadata = None

        yield TTSSegment(audio=audio_numpy,
                         sample_rate=pipeline.sample_rate,
                         t0=t0,
                         word_metadata=word_metadata)

        t0 += _audio_duration(audio_numpy, pipeline.sample_rate)


def synthesize(pipeline: TTSPipeline,
               voice: str,
               text: str,
               speed: float = 1.0,
               get_metadata: bool = True) -> TTSResult:
    """Synthesize `text` to a single concatenated `TTSResult`.

    Thin wrapper over `synthesize_iter`: collect segments, flatten audio,
    flatten metadata, compute duration. Use this when you want one blob
    of audio + one flat metadata list (the current HTTP server path).

    For streaming consumers, prefer `synthesize_iter`.
    """
    segments = list(synthesize_iter(pipeline, voice, text, speed=speed, get_metadata=get_metadata))

    if not segments:
        # Kokoro yielded nothing — extremely short / empty input, or an internal bug.
        # Return a valid empty result rather than raising.
        return TTSResult(audio=np.zeros(0, dtype=np.float32),
                         sample_rate=pipeline.sample_rate,
                         duration=0.0,
                         word_metadata=[] if get_metadata else None)

    audio = np.concatenate([seg.audio for seg in segments])
    sample_rate = segments[0].sample_rate
    duration = _audio_duration(audio, sample_rate)

    if get_metadata:
        word_metadata: Optional[list[WordTiming]] = []
        for seg in segments:
            # `seg.word_metadata` is guaranteed non-None when get_metadata=True
            # (synthesize_iter raises otherwise), but mypy doesn't know that.
            if seg.word_metadata is not None:
                word_metadata.extend(seg.word_metadata)
    else:
        word_metadata = None

    return TTSResult(audio=audio,
                     sample_rate=sample_rate,
                     duration=duration,
                     word_metadata=word_metadata)


def prepare(pipeline: TTSPipeline,
            voice: str,
            text: str,
            speed: float = 1.0,
            get_metadata: bool = True) -> TTSResult:
    """Synthesize `text`, with `word_metadata` post-processed for lipsync use.

    Thin composition over `synthesize` + `finalize_metadata`. Parallel to the
    single common-layer call that every other `MaybeRemoteService` delegates to
    in local mode.

    Use this when you want a ready-to-consume `TTSResult` and don't want to
    remember the post-processing sequence. Use bare `synthesize` when you want
    access to the raw Kokoro output (e.g. inspecting pre-cleanup timestamps).
    """
    result = synthesize(pipeline, voice, text, speed=speed, get_metadata=get_metadata)
    if result.word_metadata is not None:
        result = replace(result, word_metadata=finalize_metadata(result.word_metadata))
    return result


@functools.lru_cache(maxsize=128)
def prepare_cached(pipeline: TTSPipeline,
                   voice: str,
                   text: str,
                   speed: float = 1.0,
                   get_metadata: bool = True) -> TTSResult:
    """Memoized `prepare`. Same signature, cached across calls.

    Kokoro's vocoder is stochastic, so re-synthesizing the same input
    produces slightly different audio each time. The cached version returns
    the same audio for the same arguments as long as it is in the cache.

    Keyed by `(pipeline, voice, text, speed, get_metadata)`. Pipeline identity
    is the cache key (see `TTSPipeline` docstring). Cache size 128 matches
    `raven.client.tts.tts_prepare_cached`.
    """
    return prepare(pipeline, voice, text, speed=speed, get_metadata=get_metadata)


@functools.lru_cache(maxsize=128)
def prepare_encoded_cached(pipeline: TTSPipeline,
                           voice: str,
                           text: str,
                           speed: float,
                           get_metadata: bool,
                           format: str) -> EncodedTTSResult:
    """Cached `prepare` in encoded form. Other-shape companion to `prepare_cached`.

    Synthesizes once via `prepare_cached`, then encodes on top. Two-level cache:
    asking for the same text in two formats synthesizes once and encodes twice;
    asking for the same text in the same format hits both levels.

    `format`: any PyAV-supported encoding, e.g. `"mp3"`, `"flac"`. No default —
              callers who ask for encoded audio always care which encoding.
    """
    return encode(prepare_cached(pipeline, voice, text, speed=speed, get_metadata=get_metadata), format)


def warmup(pipeline: TTSPipeline, voice: str) -> None:
    """Warm up the TTS pipeline for `voice`, loading the voice's weights up front.

    The first invocation of the TTS for a given voice may take some extra time as
    the voice is loaded; this call does that explicitly with a throwaway synthesis.

    Bypasses `prepare_cached` on purpose — caching the warmup call would defeat its
    point. The pangram used covers enough phonemes to exercise the phonemizer too.
    """
    logger.info(f"warmup: Warming up TTS for voice '{voice}'.")
    prepare(pipeline, voice=voice, text="The quick brown fox jumps over the lazy dog.", speed=1.0, get_metadata=True)
    logger.info(f"warmup: Warmup for voice '{voice}' done.")
