"""spaCy documents to and from a JSON-friendly form, for sending analyses over the network.

Raven-server's `natlang` module serializes with `serialize_spacy_docs`, and the client rebuilds the documents
with `deserialize_spacy_docs`. Kept apart from `raven.common.nlptools`, which loads the NLP models, so that the
client side of the round trip costs spaCy and nothing more. Importing spaCy loads torch where torch is
installed (thinc probes for it), so `raven.client.api` imports this module only when it has documents to
rebuild.
"""

__all__ = ["serialize_spacy_docs", "deserialize_spacy_docs"]

import base64
from typing import List, Union

import numpy as np

import spacy
from spacy.tokens import Doc


def serialize_spacy_docs(docs: Union[Doc, List[Doc]],
                         *,
                         with_vectors: bool = False) -> List[dict]:
    """Serialize one or more spaCy documents to a JSON-friendly list of dicts for network transport.

    Each output item has shape::

        {"lang": "en",
         "doc": <spacy.tokens.Doc.to_json() output>,
         "vectors": {"dim": int, "b64": "..."}}  # optional

    where `lang` is the document's language code (from `doc.lang_`), `doc` is the pristine
    per-spaCy `Doc.to_json()` output, and `vectors` (present only when `with_vectors=True`
    and the doc actually has a tensor) carries `doc.tensor` as base64-encoded float32
    with shape `(n_tokens, dim)`.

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
    if isinstance(docs, Doc):  # single doc
        docs = [docs]
    items = []
    for doc in docs:
        item = {"lang": doc.lang_,
                "doc": doc.to_json()}
        if with_vectors and doc.tensor is not None and doc.tensor.size > 0:
            tensor = doc.tensor
            if hasattr(tensor, "get"):  # CuPy-backed (GPU-resident thinc arrays) — copy to host
                tensor = tensor.get()
            arr = np.ascontiguousarray(tensor, dtype=np.float32)
            item["vectors"] = {"dim": int(arr.shape[1]),
                               "b64": base64.b64encode(arr.tobytes()).decode("ascii")}
        items.append(item)
    return items

def deserialize_spacy_docs(doc_items: List[dict]) -> List[Doc]:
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
