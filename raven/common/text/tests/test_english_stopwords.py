"""Tests for raven.common.text.english_stopwords — the copy of spaCy's English stopword list."""

import pytest

from raven.common.text.english_stopwords import english_stopwords


def test_the_copy_is_spacys_list():
    """If this fails after a spaCy upgrade, the list changed upstream: regenerate the copy from it."""
    stop_words = pytest.importorskip("spacy.lang.en.stop_words")
    assert english_stopwords == frozenset(stop_words.STOP_WORDS)


def test_the_list_is_lowercase():
    assert all(word == word.lower() for word in english_stopwords)
