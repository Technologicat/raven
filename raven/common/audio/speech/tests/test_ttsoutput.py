"""Tests for raven.common.audio.speech.ttsoutput — the TTS output's cleanup and decoding, which need no engine."""

import numpy as np

from raven.common.audio.speech import datatypes as speech_datatypes
from raven.common.audio.speech import ttsoutput


class TestCleanTimestamps:
    def test_dedup_applies_in_both_modes(self):
        t = [speech_datatypes.WordTiming(word="hello", phonemes="h", start_time=0.0, end_time=0.5),
             speech_datatypes.WordTiming(word="world", phonemes="w", start_time=0.0, end_time=0.6),  # dup start_time
             speech_datatypes.WordTiming(word="after", phonemes="a", start_time=0.7, end_time=1.0)]
        for for_lipsync in (True, False):
            cleaned = ttsoutput.clean_timestamps(t, for_lipsync=for_lipsync)
            assert [w.word for w in cleaned] == ["hello", "after"], f"for_lipsync={for_lipsync}"

    def test_lipsync_drops_incidental_single_char(self):
        t = [speech_datatypes.WordTiming(word="hello", phonemes="h", start_time=0.0, end_time=0.5),
             speech_datatypes.WordTiming(word="-",     phonemes="-", start_time=0.5, end_time=0.6),
             speech_datatypes.WordTiming(word="world", phonemes="w", start_time=0.6, end_time=1.0)]
        cleaned = ttsoutput.clean_timestamps(t, for_lipsync=True)
        assert [w.word for w in cleaned] == ["hello", "world"]

    def test_non_lipsync_keeps_incidental_single_char(self):
        # For captioning / transcript uses, single-char tokens are kept.
        t = [speech_datatypes.WordTiming(word="hello", phonemes="h", start_time=0.0, end_time=0.5),
             speech_datatypes.WordTiming(word="-",     phonemes="-", start_time=0.5, end_time=0.6),
             speech_datatypes.WordTiming(word="world", phonemes="w", start_time=0.6, end_time=1.0)]
        cleaned = ttsoutput.clean_timestamps(t, for_lipsync=False)
        assert [w.word for w in cleaned] == ["hello", "-", "world"]

    def test_lipsync_keeps_common_punctuation_singletons(self):
        # Common end-of-phrase punctuation is kept (used to close the mouth for lipsync).
        t = [speech_datatypes.WordTiming(word="hello", phonemes="h", start_time=0.0, end_time=0.5),
             speech_datatypes.WordTiming(word=".",     phonemes=".", start_time=0.6, end_time=0.7),
             speech_datatypes.WordTiming(word="bye",   phonemes="b", start_time=0.8, end_time=1.1)]
        cleaned = ttsoutput.clean_timestamps(t, for_lipsync=True)
        assert [w.word for w in cleaned] == ["hello", ".", "bye"]

    def test_preserves_identity_not_copies(self):
        # Cleaning should not copy WordTiming instances — the output list is a subset view
        # into the input (cheap, composable).
        t = [speech_datatypes.WordTiming(word="hello", phonemes="h", start_time=0.0, end_time=0.5)]
        cleaned = ttsoutput.clean_timestamps(t)
        assert cleaned[0] is t[0]


class TestExpandPhonemeDiphthongs:
    def test_expands_each_shorthand_to_canonical_ipa(self):
        t = [speech_datatypes.WordTiming(word="hey",   phonemes="hˈA", start_time=0.0, end_time=0.5),
             speech_datatypes.WordTiming(word="high",  phonemes="hˈI", start_time=0.5, end_time=1.0),
             speech_datatypes.WordTiming(word="how",   phonemes="hˌW", start_time=1.0, end_time=1.5),
             speech_datatypes.WordTiming(word="soy",   phonemes="sˈY", start_time=1.5, end_time=2.0),
             speech_datatypes.WordTiming(word="go",    phonemes="ɡˈO", start_time=2.0, end_time=2.5),
             speech_datatypes.WordTiming(word="go_uk", phonemes="ɡˈQ", start_time=2.5, end_time=3.0)]
        out = ttsoutput.expand_phoneme_diphthongs(t)
        assert out[0].phonemes == "hˈeɪ"
        assert out[1].phonemes == "hˈaɪ"
        assert out[2].phonemes == "hˌaʊ"
        assert out[3].phonemes == "sˈɔɪ"
        assert out[4].phonemes == "ɡˈoʊ"
        assert out[5].phonemes == "ɡˈəʊ"

    def test_leaves_non_shorthand_phonemes_alone(self):
        # Ordinary IPA strings without Misaki shorthand pass through unchanged.
        t = [speech_datatypes.WordTiming(word="fox",  phonemes="fˈɑks",  start_time=0.0, end_time=0.5),
             speech_datatypes.WordTiming(word="lazy", phonemes="lˈeɪzi", start_time=0.5, end_time=1.0)]
        out = ttsoutput.expand_phoneme_diphthongs(t)
        assert [w.phonemes for w in out] == ["fˈɑks", "lˈeɪzi"]

    def test_does_not_mutate_input(self):
        t = [speech_datatypes.WordTiming(word="hey", phonemes="hˈA", start_time=0.0, end_time=0.5)]
        ttsoutput.expand_phoneme_diphthongs(t)
        assert t[0].phonemes == "hˈA", "expand_phoneme_diphthongs mutated its input"

    def test_is_idempotent(self):
        t = [speech_datatypes.WordTiming(word="hey", phonemes="hˈA", start_time=0.0, end_time=0.5)]
        once = ttsoutput.expand_phoneme_diphthongs(t)
        twice = ttsoutput.expand_phoneme_diphthongs(once)
        assert once[0].phonemes == twice[0].phonemes == "hˈeɪ"


class TestFinalizeMetadata:
    def test_applies_both_filters(self):
        # Input: a dup timestamp, a single-char incidental, and a diphthong shorthand.
        # Expected: dedup drops the dup, lipsync filter drops the incidental, diphthong
        # expansion rewrites the phonemes.
        t = [speech_datatypes.WordTiming(word="hey",   phonemes="hˈA", start_time=0.0, end_time=0.5),
             speech_datatypes.WordTiming(word="again", phonemes="əɡˈɛn", start_time=0.0, end_time=0.6),  # dup start_time
             speech_datatypes.WordTiming(word="-",     phonemes="-",   start_time=0.6, end_time=0.7),   # incidental
             speech_datatypes.WordTiming(word="high",  phonemes="hˈI", start_time=0.7, end_time=1.2)]
        out = ttsoutput.finalize_metadata(t)
        assert [w.word for w in out] == ["hey", "high"]
        assert out[0].phonemes == "hˈeɪ"
        assert out[1].phonemes == "hˈaɪ"

    def test_empty_input_returns_empty(self):
        assert ttsoutput.finalize_metadata([]) == []

    def test_does_not_mutate_input(self):
        t = [speech_datatypes.WordTiming(word="hey", phonemes="hˈA", start_time=0.0, end_time=0.5)]
        ttsoutput.finalize_metadata(t)
        assert t[0].phonemes == "hˈA"


class TestDecode:
    # Pure function wrapping audio_codec.decode — empty-bytes fast path is pure, full
    # decoding path needs a real encoded audio blob. The roundtrip via tts_prepare is
    # covered by the server integration tests; here we cover the branches that don't
    # need the server.

    def test_empty_bytes_returns_empty_ttsresult(self):
        encoded = speech_datatypes.EncodedTTSResult(audio_bytes=b"",
                                                    audio_format="mp3",
                                                    sample_rate=ttsoutput.SAMPLE_RATE,
                                                    duration=0.0,
                                                    word_metadata=[])
        result = ttsoutput.decode(encoded)
        assert isinstance(result, speech_datatypes.TTSResult)
        assert result.audio.dtype == np.float32
        assert len(result.audio) == 0
        assert result.sample_rate == ttsoutput.SAMPLE_RATE
        assert result.duration == 0.0
        assert result.word_metadata == []

    def test_empty_bytes_preserves_none_metadata(self):
        encoded = speech_datatypes.EncodedTTSResult(audio_bytes=b"",
                                                    audio_format="mp3",
                                                    sample_rate=ttsoutput.SAMPLE_RATE,
                                                    duration=0.0,
                                                    word_metadata=None)
        result = ttsoutput.decode(encoded)
        assert result.word_metadata is None
