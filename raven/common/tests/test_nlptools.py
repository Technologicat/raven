"""Tests for `raven.common.nlptools` — runs the full ML stack in-process.

Marked as `ml`-tier: skipped on CI (the `-m "not ml"` filter in the workflows)
and further guarded by `importorskip` so the file also cleanly skips in any
environment without the heavy ML deps.

All fixtures load real small models on CPU once per session, so the whole file
amortizes model load cost across many cheap assertions.
"""

import pytest

# Skip the whole file when any of the heavy deps are missing (e.g. CI).
pytest.importorskip("spacy")
pytest.importorskip("flair")
pytest.importorskip("dehyphen")
pytest.importorskip("sentence_transformers")
pytest.importorskip("transformers")
# ...and the module itself, so the skip does not depend on which of its deps is missing first.
pytest.importorskip("raven.common.nlptools")

pytestmark = pytest.mark.ml

from raven.common import nlptools  # noqa: E402 -- must come after the importorskip guard above

# Model names: the canonical defaults from `raven/server/config.py`, except the
# embedder where we pick the lighter `-m` variant (440 MB) over `-l` (1.3 GB)
# to keep the test suite snappy — both are listed side-by-side in config.py.
SPACY_MODEL = "en_core_web_sm"
CLASSIFIER_MODEL = "joeddav/distilbert-base-uncased-go-emotions-student"
DEHYPHEN_MODEL = "multi"
EMBED_MODEL = "Snowflake/snowflake-arctic-embed-m"
TRANSLATOR_MODEL = "Helsinki-NLP/opus-mt-tc-big-en-fi"

# CPU keeps tests reproducible across dev machines regardless of GPU state, and
# avoids contention with any other GPU work happening in parallel on the box.
DEVICE = "cpu"
DTYPE = "float32"

# --------------------------------------------------------------------------------
# Session-scoped fixtures: load each model once, reuse across all tests.

@pytest.fixture(scope="session")
def spacy_pipe():
    return nlptools.load_spacy_pipeline(SPACY_MODEL, DEVICE)

@pytest.fixture(scope="session")
def classifier():
    return nlptools.load_classifier(CLASSIFIER_MODEL, DEVICE, DTYPE)

@pytest.fixture(scope="session")
def dehyphenator():
    return nlptools.load_dehyphenator(DEHYPHEN_MODEL, DEVICE)

@pytest.fixture(scope="session")
def embedder():
    return nlptools.load_embedder(EMBED_MODEL, DEVICE, DTYPE)

@pytest.fixture(scope="session")
def translator():
    return nlptools.load_translator(TRANSLATOR_MODEL, DEVICE, DTYPE,
                                    source_lang="en", target_lang="fi")

# --------------------------------------------------------------------------------
# Stopwords

def test_default_stopwords_is_lowercase_set():
    assert isinstance(nlptools.default_stopwords, set)
    assert len(nlptools.default_stopwords) > 0
    # Canonical English stopwords should be present.
    assert "the" in nlptools.default_stopwords
    assert "and" in nlptools.default_stopwords
    # Nothing uppercase — they are normalized before storage.
    assert all(w == w.lower() for w in nlptools.default_stopwords)

# --------------------------------------------------------------------------------
# spaCy pipeline: loader caching, analyze, serializers

def test_load_spacy_pipeline_caches(spacy_pipe):
    again = nlptools.load_spacy_pipeline(SPACY_MODEL, DEVICE)
    assert again is spacy_pipe  # identity, not just equality

@pytest.fixture
def stub_spacy(monkeypatch):
    """`spacy.load` returning a stand-in, a cache of its own, and `spacy.require_cpu` recorded; `prefer` in the
    returned dict is what `spacy.prefer_gpu` does. No model is loaded, and the session's pipeline is untouched."""
    box = {"prefer": lambda gpu_id: False, "require_cpu": 0}
    monkeypatch.setattr(nlptools, "_spacy_pipelines", {})
    monkeypatch.setattr(nlptools.spacy, "load", lambda name: f"pipeline {name}")
    monkeypatch.setattr(nlptools.spacy, "prefer_gpu", lambda gpu_id=0: box["prefer"](gpu_id))
    monkeypatch.setattr(nlptools.spacy, "require_cpu", lambda: box.__setitem__("require_cpu", box["require_cpu"] + 1))
    return box

def _warnings(caplog):
    return [r for r in caplog.records if r.levelname == "WARNING" and r.name == nlptools.logger.name]

def test_spacy_without_a_gpu_backend_says_so_in_one_line(stub_spacy, caplog):
    # As on an AMD GPU, where thinc has neither CuPy nor MPS: expected, so a line rather than a traceback.
    caplog.set_level("INFO")
    nlptools.load_spacy_pipeline("stub_model", "cuda:0")
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and "found no GPU backend" in warnings[0].getMessage()
    assert warnings[0].exc_info is None, "an expected fallback carries no traceback"
    assert stub_spacy["require_cpu"] == 1
    assert ("stub_model", "cpu") in nlptools._spacy_pipelines, "cached under the device it actually runs on"

def test_spacy_gpu_backend_that_fails_keeps_its_traceback(stub_spacy, caplog):
    def broken(gpu_id):
        raise RuntimeError("the backend is there and broken")
    stub_spacy["prefer"] = broken
    nlptools.load_spacy_pipeline("stub_model", "cuda:1")
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and warnings[0].exc_info is not None, "an unexpected failure keeps its traceback"
    assert ("stub_model", "cpu") in nlptools._spacy_pipelines

def test_spacy_on_a_gpu_warns_nothing(stub_spacy, caplog):
    stub_spacy["prefer"] = lambda gpu_id: True
    nlptools.load_spacy_pipeline("stub_model", "cuda:0")
    assert _warnings(caplog) == [] and stub_spacy["require_cpu"] == 0
    assert ("stub_model", "cuda:0") in nlptools._spacy_pipelines

def test_pipeline_info_names_the_pipeline_it_was_loaded_as(spacy_pipe):
    info = nlptools.pipeline_info(spacy_pipe)
    assert info["model"] == "en_core_web_sm"
    assert info["version"].count(".") == 2, f"expected a version number, got {info['version']!r}"


def test_spacy_analyze_single_str(spacy_pipe):
    docs = nlptools.spacy_analyze(spacy_pipe, "The quick brown fox jumps over the lazy dog.")
    assert isinstance(docs, list)
    assert len(docs) == 1
    tokens = [t.text for t in docs[0]]
    assert "fox" in tokens
    assert "dog" in tokens

def test_spacy_analyze_multiple(spacy_pipe):
    docs = nlptools.spacy_analyze(spacy_pipe, ["Hello world.", "Goodbye world."])
    assert len(docs) == 2

def test_spacy_analyze_with_pipes(spacy_pipe):
    text = "The first sentence is here. This is the second one. And a third."
    docs = nlptools.spacy_analyze(spacy_pipe, text, pipes=["tok2vec", "parser", "senter"])
    assert len(docs) == 1
    sents = list(docs[0].sents)
    assert len(sents) == 3

def test_serialize_deserialize_spacy_pipeline(spacy_pipe):
    config_str, data_bytes = nlptools.serialize_spacy_pipeline(spacy_pipe)
    assert isinstance(config_str, str)
    assert isinstance(data_bytes, bytes)
    nlp2 = nlptools.deserialize_spacy_pipeline(config_str, data_bytes)
    # Should produce analyses compatible in shape with the original.
    orig = list(spacy_pipe.pipe(["The cat sat on the mat."]))[0]
    copy = list(nlp2.pipe(["The cat sat on the mat."]))[0]
    assert [t.text for t in copy] == [t.text for t in orig]

# --------------------------------------------------------------------------------
# Classifier

def test_load_classifier_caches(classifier):
    again = nlptools.load_classifier(CLASSIFIER_MODEL, DEVICE, DTYPE)
    assert again is classifier

def test_classify_returns_sorted_descending(classifier):
    output = nlptools.classify(classifier, "I am so happy and excited about this wonderful news!")
    assert isinstance(output, list)
    assert len(output) > 0
    # Every entry has label + score, and the list is sorted descending by score.
    for entry in output:
        assert set(entry.keys()) >= {"label", "score"}
    scores = [entry["score"] for entry in output]
    assert scores == sorted(scores, reverse=True)
    # The top prediction for clearly joyful text should be in the positive cluster.
    assert output[0]["label"] in {"joy", "excitement", "admiration", "love", "amusement", "pride"}

# --------------------------------------------------------------------------------
# Dehyphenator

def test_load_dehyphenator_caches(dehyphenator):
    again = nlptools.load_dehyphenator(DEHYPHEN_MODEL, DEVICE)
    assert again is dehyphenator

def test_dehyphenate_single_char_passthrough(dehyphenator):
    # Early exit path: single character is returned as-is (guards against `dehyphen` crashing).
    assert nlptools.dehyphenate(dehyphenator, "x") == "x"

def test_dehyphenate_single_line_passthrough(dehyphenator):
    # Early exit path: <=1 newline means there's nothing to fix.
    s = "A single line of text."
    assert nlptools.dehyphenate(dehyphenator, s) == s

def test_dehyphenate_list_input(dehyphenator):
    # List path maps the helper over each item; single-char elements hit the passthrough.
    out = nlptools.dehyphenate(dehyphenator, ["x", "y"])
    assert out == ["x", "y"]

def test_dehyphenate_survives_whitespace_only_lines(dehyphenator):
    # A line holding only spaces or tabs is not the empty line `dehyphen` splits paragraphs on, so
    # it reaches the formatter and splits into no words at all. That crashed the importer on a real
    # BibTeX abstract. Both positions are checked because they fail differently inside `dehyphen`:
    # a whitespace line in the middle raised `IndexError`, one at the end raised `AssertionError`,
    # and a guard could plausibly fix either alone.
    middle = "The first line of text.\n   \nThe last line of text."
    trailing = "The first line of text.\nThe last line of text.\n   "
    for broken in (middle, trailing):
        out = nlptools.dehyphenate(dehyphenator, broken)
        assert isinstance(out, str)
        assert "The first line of text." in out
        assert "The last line of text." in out

def test_dehyphenate_survives_paragraph_join_emptying_a_line(dehyphenator):
    # When `dehyphen` judges two paragraphs to be one sentence broken across a hyphen, it moves the
    # first word of the second onto the end of the first with `pop(0)`. A line that held only that
    # word is left with no words in it, and `dehyphen`'s own `assert_format` then rejects the result
    # it just produced -- but only once there is a third paragraph, because nothing re-inspects the
    # combined paragraph until it is joined again. One real BibTeX abstract in 2518 hit this.
    #
    # The two cases below are negative controls, and both are needed: each removes one of the two
    # conditions, and a fixture missing either would pass against the unfixed code.
    crashed = "Some introductory text with eval-\n\nuation\nof the method here\n\nA third paragraph follows."
    only_two_paragraphs = "Some introductory text with eval-\n\nuation\nof the method here"
    second_paragraph_starts_with_several_words = ("Some introductory text with eval-\n\n"
                                                  "uation of the method here\nmore text\n\n"
                                                  "A third paragraph follows.")
    for text in (crashed, only_two_paragraphs, second_paragraph_starts_with_several_words):
        out = nlptools.dehyphenate(dehyphenator, text)
        assert isinstance(out, str)
        assert "evaluation" in out, f"the hyphen-broken word should still be rejoined: {out!r}"

def test_dehyphenate_fixes_broken_word(dehyphenator):
    # A hyphen-broken paragraph should get reassembled. We don't assert an exact
    # string (the model's perplexity-based joiner has minor leeway), just that
    # "evaluation" (the fixed word) ends up present as a contiguous token.
    broken = ("The system performs automatic eval-\n"
              "uation of the incoming documents.\n"
              "It then writes the results to disk.")
    out = nlptools.dehyphenate(dehyphenator, broken)
    assert isinstance(out, str)
    assert "evaluation" in out

# --------------------------------------------------------------------------------
# Embedder

def test_load_embedder_caches(embedder):
    again = nlptools.load_embedder(EMBED_MODEL, DEVICE, DTYPE)
    assert again is embedder

def test_embed_sentences_single(embedder):
    vec = nlptools.embed_sentences(embedder, "A quick brown fox.")
    assert isinstance(vec, list)
    assert len(vec) > 0
    assert all(isinstance(x, float) for x in vec)
    # Normalized embeddings have unit L2 norm.
    norm = sum(x * x for x in vec) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-3)

def test_embed_sentences_multiple(embedder):
    vecs = nlptools.embed_sentences(embedder, ["Hello world.", "Goodbye world."])
    assert isinstance(vecs, list)
    assert len(vecs) == 2
    assert all(isinstance(v, list) for v in vecs)
    # Both entries should have the same dimensionality.
    assert len(vecs[0]) == len(vecs[1]) > 0

# --------------------------------------------------------------------------------
# Translator

def test_load_translator_caches(translator):
    again = nlptools.load_translator(TRANSLATOR_MODEL, DEVICE, DTYPE,
                                     source_lang="en", target_lang="fi")
    assert again is translator

def test_translate_single(translator, spacy_pipe):
    out = nlptools.translate(translator, spacy_pipe, "The cat sits on the mat.")
    assert isinstance(out, str)
    assert len(out) > 0
    # Heuristic: Finnish output shouldn't be identical to the English input.
    assert out.lower() != "the cat sits on the mat."

def test_translate_list(translator, spacy_pipe):
    outs = nlptools.translate(translator, spacy_pipe,
                              ["Hello, world.", "The sun is shining today."])
    assert isinstance(outs, list)
    assert len(outs) == 2
    assert all(isinstance(s, str) and len(s) > 0 for s in outs)

def test_translate_chunked_multisentence(translator, spacy_pipe):
    # Exercises the sentence-splitting chunker path directly.
    text = "The first point is clear. The second follows from it. A third and final point closes."
    out = nlptools._translate_chunked(translator, spacy_pipe, text)
    assert isinstance(out, str)
    # Should contain three joined fragments (roughly — we don't count Finnish sentences, just length).
    assert len(out) > 0

# --------------------------------------------------------------------------------
# Frequency / NER / keyword suggestion

@pytest.fixture(scope="module")
def sample_docs(spacy_pipe):
    texts = [
        "Finite element methods discretize partial differential equations. "
        "The finite element approach is widely used in structural analysis.",
        "Machine learning algorithms train on large datasets. "
        "Neural networks power modern machine learning systems.",
        "Climate models simulate atmospheric circulation. "
        "The climate system exhibits strong nonlinear dynamics.",
    ]
    return nlptools.spacy_analyze(spacy_pipe, texts)

def test_count_frequencies_basic(sample_docs):
    freqs = nlptools.count_frequencies(sample_docs[0], min_occurrences=1, min_length=3)
    # Lemmatized form of "methods"/"method" should collapse to "method".
    assert "method" in freqs or "methods" in freqs
    # Descending order.
    counts = list(freqs.values())
    assert counts == sorted(counts, reverse=True)

def test_count_frequencies_keeps_nouns_and_drops_verbs_by_default(spacy_pipe):
    # A topic keyword is nearly always a noun, and the verbs of academic prose -- describing what a paper
    # *does* rather than what it is about -- are the same in every field, so they crowd the head of the
    # frequency list without saying anything. The default `accepted_pos` keeps nouns and proper nouns.
    #
    # This also pins the deverbal-noun distinction, which is the reason a POS filter is the right tool
    # rather than a stopword list: "learning" tagged NOUN lemmatizes to "learning" and is the topic,
    # while "learning" tagged VERB lemmatizes to "learn" and is prose. They are different lexemes and
    # merging them would lose the difference between "machine learning" and "students learn".
    docs = nlptools.spacy_analyze(spacy_pipe,
                                  ["Machine learning improves outcomes. "
                                   "Researchers investigate methods and develop systems. "
                                   "Students are learning to use the system."])
    nouns_only = nlptools.count_frequencies(docs[0], min_occurrences=1, min_length=3)
    everything = nlptools.count_frequencies(docs[0], min_occurrences=1, min_length=3, accepted_pos=None)

    # The nouns survive under both settings, so the filter is not simply emptying the result.
    for noun in ("learning", "method", "system"):
        assert noun in nouns_only, f"{noun!r} is a noun and should survive the default filter"
        assert noun in everything

    # The verbs are the difference. Note this is the negative control as well as the assertion: if
    # `accepted_pos=None` also dropped them, the two settings would agree and the test would pass
    # against a filter that did nothing.
    dropped = {"investigate", "develop", "learn"}
    assert dropped & set(everything), \
        f"the wider net should keep verbs, else this fixture cannot tell the two apart; got {sorted(everything)}"
    assert not (dropped & set(nouns_only)), \
        f"the default should drop verbs; got {sorted(set(nouns_only) & dropped)}"


def test_count_frequencies_lemmatize_flag(sample_docs):
    freqs_lemmatized = nlptools.count_frequencies(sample_docs[0], lemmatize=True, min_occurrences=1, min_length=3)
    freqs_raw = nlptools.count_frequencies(sample_docs[0], lemmatize=False, min_occurrences=1, min_length=3)
    # Raw (non-lemmatized) form can surface plurals separately; at least one word from
    # the lemmatized set should not appear literally in the raw-form counts.
    assert set(freqs_lemmatized.keys()) != set(freqs_raw.keys())

def test_count_frequencies_stopwords(sample_docs):
    # A custom stopword list drops the listed words.
    freqs = nlptools.count_frequencies(sample_docs[0],
                                       stopwords={"finite", "element"},
                                       min_occurrences=1,
                                       min_length=3)
    assert "finite" not in freqs
    assert "element" not in freqs

def test_count_frequencies_min_length(sample_docs):
    freqs = nlptools.count_frequencies(sample_docs[0], min_length=20, min_occurrences=1)
    assert freqs == {}  # no 20-character words

def test_count_frequencies_min_occurrences(sample_docs):
    # Threshold of 99 filters out everything.
    freqs = nlptools.count_frequencies(sample_docs[0], min_occurrences=99)
    assert freqs == {}

def test_count_frequencies_list_of_docs(sample_docs):
    # Aggregates over all docs.
    freqs = nlptools.count_frequencies(sample_docs, min_occurrences=1, min_length=3)
    assert len(freqs) > 0

def test_count_frequencies_empty():
    assert nlptools.count_frequencies([]) == {}

def test_detect_named_entities(spacy_pipe):
    # Sentences packed with clear entities.
    docs = nlptools.spacy_analyze(spacy_pipe,
                                  "Alice met Bob in Paris. Later, Alice visited London with Charlie.")
    ents = nlptools.detect_named_entities(docs[0])
    assert isinstance(ents, dict)
    # At least some of the canonical names should come through.
    found = {e.lower() for e in ents.keys()}
    assert {"alice", "bob", "paris"} & found

def test_detect_named_entities_list_input(spacy_pipe):
    docs = nlptools.spacy_analyze(spacy_pipe,
                                  ["Alice visited Paris.", "Bob went to London."])
    ents = nlptools.detect_named_entities(docs)
    assert isinstance(ents, dict)
    assert len(ents) >= 2

def test_detect_named_entities_empty():
    assert nlptools.detect_named_entities([]) == {}

# --------------------------------------------------------------------------------
# The installed model against the installed spaCy

def test_installed_spacy_model_matches_installed_spacy():
    """The spaCy model must declare a version range that admits the installed spaCy."""
    # `pyproject.toml` names the model by URL, because spaCy publishes its models as GitHub release
    # assets rather than on PyPI. A URL bypasses resolution, so nothing re-examines it: raising the
    # `spacy` floor cannot move it, and no upgrade will ever propose a newer one. The pin therefore
    # goes stale silently, and the model keeps loading when it does — spaCy's own W095 is a warning,
    # which in a suite that already prints a known set of upstream deprecations is indistinguishable
    # from the noise. What a mismatch actually costs is a model used with a spaCy it was not trained
    # against, i.e. quietly worse output rather than a failure anyone would trace back to a version.
    #
    # Read from the installed package rather than from the network: `spacy validate` fetches an
    # upstream compatibility table, which answers a question about PyPI instead of about this machine.
    # It would also make the test slower, unusable offline, and — the one that actually costs time —
    # flaky, failing on a network hiccup in a way that reads as a real version mismatch.
    import json
    import pathlib

    import spacy
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    model = pytest.importorskip(SPACY_MODEL)
    root = pathlib.Path(model.__file__).parent
    metas = sorted(root.rglob("meta.json"))
    assert metas, f"{SPACY_MODEL} has no meta.json; cannot tell which spaCy it was built for"

    # The package ships two — one at the top level and one inside the versioned data directory — so
    # every one of them is checked rather than whichever a sort happens to put first.
    installed = Version(spacy.__version__)
    for meta in metas:
        declared = json.loads(meta.read_text(encoding="utf-8"))["spacy_version"]
        assert installed in SpecifierSet(declared), (
            f"installed spaCy {installed} is outside the range {declared} declared by "
            f"{meta.relative_to(root)} in {SPACY_MODEL}; the model URL in pyproject.toml "
            f"needs to move with it")
