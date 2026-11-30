"""spaCy documents to and from a JSON-friendly form, for sending analyses over the network.

Raven-server's `natlang` module serializes with `serialize_spacy_docs`. A client either rebuilds the
documents with `deserialize_spacy_docs`, which needs spaCy, or reads the tokens straight from the JSON with
`tokens_from_json`, which needs nothing: each token's text, lemma and part of speech are in the serialized
document, and its lexical flags, which spaCy computes by language-specific rules, are sent beside it. That
is what lets a client without spaCy — Raven's keyword search in remote mode, or a client in another
language — read an analysis exactly as spaCy would.

spaCy is imported only by the functions that make or rebuild documents, since importing it loads torch
where torch is installed (thinc probes for it).
"""

__all__ = ["LEXICAL_FLAGS",
           "serialize_spacy_docs", "deserialize_spacy_docs",
           "WireToken", "tokens_from_json"]

import base64
from typing import TYPE_CHECKING, List, NamedTuple, Union

import numpy as np

if TYPE_CHECKING:
    from spacy.tokens import Doc

# The lexical flags sent with each token, by their names in spaCy.
LEXICAL_FLAGS = ("is_alpha", "like_num")


def serialize_spacy_docs(docs: Union["Doc", List["Doc"]],
                         *,
                         with_vectors: bool = False) -> List[dict]:
    """Serialize one or more spaCy documents to a JSON-friendly list of dicts for network transport.

    Each output item has shape::

        {"lang": "en",
         "doc": <spacy.tokens.Doc.to_json() output>,
         "lexical": [{"is_alpha": bool, "like_num": bool}, ...],  # one per token
         "vectors": {"dim": int, "b64": "..."}}  # optional

    where `lang` is the document's language code (from `doc.lang_`), `doc` is the pristine
    per-spaCy `Doc.to_json()` output, `lexical` carries spaCy's `LEXICAL_FLAGS` for each token in
    order, and `vectors` (present only when `with_vectors=True` and the doc actually has a tensor)
    carries `doc.tensor` as base64-encoded float32 with shape `(n_tokens, dim)`.

    `docs`: A single `Doc`, or a list of `Doc` instances (typically output of `raven.common.nlptools.spacy_analyze`).

    `with_vectors`: If `True`, include `doc.tensor` per-doc in the output.
                    `token.vector` on the reconstructed client-side doc then falls through
                    to `doc.tensor[i]`, giving feature parity with in-process use.
                    Default `False` to keep the wire small; most consumers don't need vectors.

    Example::

        doc1 = nlp("The quick brown fox.")
        data1 = serialize_spacy_docs(doc1)  # list with one item

        doc2 = nlp("Second document.")
        data2 = serialize_spacy_docs([doc1, doc2])

        # ...in another process, later...
        docs1 = deserialize_spacy_docs(data1)
        for token in docs1[0]:
            print(token.text, token.lemma_)
    """
    from spacy.tokens import Doc  # noqa: PLC0415 -- see the module docstring
    if isinstance(docs, Doc):  # single doc
        docs = [docs]
    items = []
    for doc in docs:
        item = {"lang": doc.lang_,
                "doc": doc.to_json(),
                "lexical": [{flag: bool(getattr(token, flag)) for flag in LEXICAL_FLAGS} for token in doc]}
        if with_vectors and doc.tensor is not None and doc.tensor.size > 0:
            tensor = doc.tensor
            if hasattr(tensor, "get"):  # CuPy-backed (GPU-resident thinc arrays) — copy to host
                tensor = tensor.get()
            arr = np.ascontiguousarray(tensor, dtype=np.float32)
            item["vectors"] = {"dim": int(arr.shape[1]),
                               "b64": base64.b64encode(arr.tobytes()).decode("ascii")}
        items.append(item)
    return items

def deserialize_spacy_docs(doc_items: List[dict]) -> List["Doc"]:
    """Reconstruct spaCy documents from the JSON items produced by `serialize_spacy_docs`.

    Each item is self-describing (carries its own `lang`), so no language parameter is needed;
    this naturally supports multilingual responses (e.g. mixed English and Finnish in a single
    batch). Vocabs are cached per unique language seen, so repeated calls with the same
    language-code pay only one `spacy.blank()` construction.

    `doc_items`: List of items as produced by `serialize_spacy_docs`. Each item is a dict
                 with keys `{"lang", "doc"}` and optionally `"vectors"`.

    Returns a list of `spacy.tokens.Doc` instances, in the same order as the input items.
    When an item carries `"vectors"`, the decoded float32 array is assigned to `doc.tensor`
    on the reconstructed Doc, so `token.vector` works as expected downstream.
    """
    import spacy  # noqa: PLC0415 -- see the module docstring
    from spacy.tokens import Doc  # noqa: PLC0415 -- same
    vocab_cache = {}
    docs = []
    for item in doc_items:
        lang = item["lang"]
        if lang not in vocab_cache:
            vocab_cache[lang] = spacy.blank(lang).vocab
        vocab = vocab_cache[lang]
        doc = Doc(vocab).from_json(item["doc"])
        if (vec := item.get("vectors")) is not None:
            arr_bytes = base64.b64decode(vec["b64"])
            arr = np.frombuffer(arr_bytes, dtype=np.float32).reshape(-1, vec["dim"])
            doc.tensor = arr.copy()  # copy: `frombuffer` returns a read-only view over the decoded bytes
        docs.append(doc)
    return docs


class WireToken(NamedTuple):
    """One token read from a serialized document, with the attributes of a spaCy `Token` it carries.

    The names are spaCy's, so code reading `token.text`, `token.lemma_`, `token.pos_` and the `LEXICAL_FLAGS`
    takes either. `lemma_`, `pos_` and `tag_` are `""` where the pipeline that analyzed the document had no
    lemmatizer or tagger, as in spaCy.
    """
    text: str
    lemma_: str
    pos_: str
    tag_: str
    is_alpha: bool
    like_num: bool


def tokens_from_json(doc_items: List[dict]) -> List[List[WireToken]]:
    """Read the tokens of the documents produced by `serialize_spacy_docs`, without spaCy.

    Returns one list of `WireToken` per item, in order.

    Raises `ValueError` for an item with no `lexical` field: one serialized by an older Raven, as from a
    Raven-server not restarted since an upgrade.
    """
    out = []
    for item in doc_items:
        if "lexical" not in item:
            raise ValueError("tokens_from_json: a serialized document has no `lexical` field, so it comes from an "
                             "older Raven. If it is Raven-server's answer, restart Raven-server on the same "
                             "version as this client.")
        doc = item["doc"]
        text = doc["text"]
        out.append([WireToken(text=text[token["start"]:token["end"]],
                              lemma_=token.get("lemma", ""),
                              pos_=token.get("pos", ""),
                              tag_=token.get("tag", ""),
                              is_alpha=flags["is_alpha"],
                              like_num=flags["like_num"])
                    for token, flags in zip(doc["tokens"], item["lexical"], strict=True)])
    return out
