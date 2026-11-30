"""Tests for `raven.common.spacydocs` — spaCy documents to and from the JSON form Raven-server sends.

The round trips load `en_core_web_sm`, so they are `ml`-tier; the multilingual test needs only spaCy itself.
"""

import pytest

pytest.importorskip("spacy")

import spacy  # noqa: E402 -- after the guard

from raven.common import spacydocs  # noqa: E402

SPACY_MODEL = "en_core_web_sm"


@pytest.fixture(scope="session")
def spacy_pipe():
    return spacy.load(SPACY_MODEL)


def _analyze(nlp, text):
    """The documents for `text`, a string or a list of them, as `raven.common.nlptools.spacy_analyze` returns them."""
    return list(nlp.pipe([text] if isinstance(text, str) else text))


@pytest.mark.ml
def test_serialize_deserialize_spacy_docs_single(spacy_pipe):
    docs = _analyze(spacy_pipe, "Alice met Bob in Paris.")
    data = spacydocs.serialize_spacy_docs(docs[0])  # single-Doc path
    assert isinstance(data, list) and len(data) == 1
    assert data[0]["lang"] == "en"
    assert "doc" in data[0]  # pristine spaCy Doc.to_json output
    assert "vectors" not in data[0]  # default: no vectors on the wire
    recovered = spacydocs.deserialize_spacy_docs(data)
    assert len(recovered) == 1
    assert [t.text for t in recovered[0]] == [t.text for t in docs[0]]

@pytest.mark.ml
def test_serialize_deserialize_spacy_docs_multiple(spacy_pipe):
    docs = _analyze(spacy_pipe, ["First text.", "Second text."])
    data = spacydocs.serialize_spacy_docs(docs)
    assert len(data) == 2
    recovered = spacydocs.deserialize_spacy_docs(data)
    assert len(recovered) == 2
    for orig, rec in zip(docs, recovered):
        assert [t.text for t in orig] == [t.text for t in rec]
        assert [t.lemma_ for t in orig] == [t.lemma_ for t in rec]
        assert [t.pos_ for t in orig] == [t.pos_ for t in rec]

def test_deserialize_spacy_docs_multilingual():
    """Deserializer handles multiple languages in a single batch.

    Forward-compat check: the wire format puts `lang` on each item so that a future
    server configuration could load multiple pipelines (e.g. English + Finnish) and
    route texts per language within a single request. No live model download needed
    — `spacy.blank(lang)` works for any language code spaCy recognizes.

    Also exercises the vocab cache path in `deserialize_spacy_docs` (same lang reused
    across items should `spacy.blank()` only once).
    """
    items = [
        {"lang": "en",
         "doc": spacy.blank("en")("Hello world.").to_json()},
        {"lang": "fi",
         "doc": spacy.blank("fi")("Hei maailma.").to_json()},
        {"lang": "en",  # same lang again — should hit the vocab cache
         "doc": spacy.blank("en")("Second English doc.").to_json()},
    ]
    recovered = spacydocs.deserialize_spacy_docs(items)
    assert len(recovered) == 3
    assert recovered[0].lang_ == "en"
    assert recovered[1].lang_ == "fi"
    assert recovered[2].lang_ == "en"
    assert [t.text for t in recovered[0]] == ["Hello", "world", "."]
    assert [t.text for t in recovered[1]] == ["Hei", "maailma", "."]
    assert [t.text for t in recovered[2]] == ["Second", "English", "doc", "."]

@pytest.mark.ml
def test_serialize_spacy_docs_doc_json_schema(spacy_pipe):
    """Contract: `item["doc"]` is pristine `Doc.to_json()` output.

    Locks in the documented wire-format promise so that non-Python clients (e.g. a
    future JS avatar frontend) can rely on the standard spaCy JSON schema.
    """
    docs = _analyze(spacy_pipe, "Alice met Bob in Paris.")
    data = spacydocs.serialize_spacy_docs(docs)
    doc_json = data[0]["doc"]
    # Top-level keys match spaCy's Doc.to_json schema.
    assert "text" in doc_json
    assert "tokens" in doc_json
    assert "ents" in doc_json
    assert "sents" in doc_json
    # Per-token dict keys match spaCy's schema (no extra or renamed fields).
    for token in doc_json["tokens"]:
        assert set(token.keys()) >= {"id", "start", "end", "tag", "pos", "morph", "lemma", "dep", "head"}

@pytest.mark.ml
def test_serialize_deserialize_spacy_docs_with_vectors(spacy_pipe):
    """Round-trip `doc.tensor` / `token.vector` when `with_vectors=True`.

    `en_core_web_sm` has no vocab vectors (dim 0), but `tok2vec` populates `doc.tensor`;
    `token.vector` falls through to `doc.tensor[i]` when vocab has none.
    """
    import numpy as np
    docs = _analyze(spacy_pipe, "Alice met Bob in Paris.")
    data = spacydocs.serialize_spacy_docs(docs, with_vectors=True)
    assert "vectors" in data[0]
    assert data[0]["vectors"]["dim"] == docs[0].tensor.shape[1]
    recovered = spacydocs.deserialize_spacy_docs(data)
    # Tensor round-trips bit-for-bit (float32 → base64 → float32 is lossless).
    assert np.array_equal(recovered[0].tensor, docs[0].tensor)
    # `token.vector` falls through to `doc.tensor[i]` on the blank-vocab reconstructed Doc.
    for orig_tok, rec_tok in zip(docs[0], recovered[0]):
        assert np.array_equal(orig_tok.vector, rec_tok.vector)


ATTRIBUTES = ("text", "lemma_", "pos_", "tag_") + spacydocs.LEXICAL_FLAGS


def _assert_wire_tokens_match(doc):
    data = spacydocs.serialize_spacy_docs(doc)
    assert len(data[0]["lexical"]) == len(doc)
    (wire,) = spacydocs.tokens_from_json(data)
    assert [tuple(getattr(t, a) for a in ATTRIBUTES) for t in wire] == \
           [tuple(getattr(t, a) for a in ATTRIBUTES) for t in doc]


@pytest.mark.ml
def test_wire_tokens_carry_spacys_attributes(spacy_pipe):
    """Read from the JSON without spaCy, each token has the text, lemma, tags and lexical flags spaCy gives it."""
    doc = _analyze(spacy_pipe, "Ten samples, 1,000 cells and 3.5 litres: larger than H2O’s.")[0]
    assert any(t.like_num and not t.is_alpha for t in doc), "nothing here is a number only by `like_num`"
    _assert_wire_tokens_match(doc)


def test_wire_tokens_without_a_lemmatizer_or_tagger_match_spacys_blanks():
    doc = spacy.blank("en")("ten apples")
    assert doc[0].lemma_ == "" and doc[0].pos_ == "", "a blank pipeline now fills these in; the case is moot"
    _assert_wire_tokens_match(doc)


def test_reading_tokens_needs_no_spacy():
    """The reader works on the JSON alone, as a client without spaCy has it."""
    item = {"lang": "en",
            "doc": {"text": "ten apples", "tokens": [{"id": 0, "start": 0, "end": 3, "lemma": "ten", "pos": "NUM"},
                                                      {"id": 1, "start": 4, "end": 10, "lemma": "apple"}]},
            "lexical": [{"is_alpha": True, "like_num": True}, {"is_alpha": True, "like_num": False}]}
    (tokens,) = spacydocs.tokens_from_json([item])
    assert tokens == [spacydocs.WireToken("ten", "ten", "NUM", "", True, True),
                      spacydocs.WireToken("apples", "apple", "", "", True, False)]


def test_a_document_from_an_older_server_says_so():
    """Without the flags the tokens cannot be read as spaCy would; the error names the likely cause."""
    item = {"lang": "en", "doc": {"text": "ten", "tokens": [{"id": 0, "start": 0, "end": 3}]}}
    with pytest.raises(ValueError, match="restart Raven-server"):
        spacydocs.tokens_from_json([item])
