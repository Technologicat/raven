"""The client in remote mode loads no ML library: `raven.client.api`, initialized; `mayberemote` services whose
modules the server runs, NLP tokens included; and the RAG index's module, `raven.librarian.hybridir`.

Each check runs in a fresh interpreter, since this one has most of the stack loaded already. The server is faked
inside the child, so nothing here opens a connection.
"""

import subprocess
import sys

import pytest

HEAVY = ("torch", "spacy", "transformers", "sentence_transformers", "flair", "kokoro", "pygame", "av")

# With an argument, the child imports that module first: the negative control.
_CHILD = """
import sys
if len(sys.argv) > 1:
    __import__(sys.argv[1])
from raven.client import api, mayberemote
from raven.client import config as client_config
api.initialize(raven_server_url="http://127.0.0.1:1", raven_api_key_file=None, maybe_network_retry=None)
api.raven_server_available = lambda: True
api.modules = lambda: ["sanitize", "natlang"]
api.sanitize_info = lambda: {"model": "multi"}
api.natlang_info = lambda: {"model": "en_core_web_sm", "version": "3.8.0"}
api._natlang_request = lambda text, pipes, with_vectors: [
    {"lang": "en", "doc": {"text": "ten apples", "tokens": [{"id": 0, "start": 0, "end": 3, "lemma": "ten"},
                                                             {"id": 1, "start": 4, "end": 10, "lemma": "apple"}]},
     "lexical": [{"is_alpha": True, "like_num": True}, {"is_alpha": True, "like_num": False}]}]
service = mayberemote.Dehyphenator(allow_local=True, model_name="multi",
                                   device_string=client_config.devices["sanitize"]["device_string"])
assert not service.is_local()
nlp = mayberemote.NLP(allow_local=True, model_name="en_core_web_sm",
                      device_string=client_config.devices["nlp"]["device_string"])
assert [token.lemma_ for token in nlp.tokens("ten apples")[0]] == ["ten", "apple"]
%s
print(" ".join(name for name in %r if name in sys.modules))
"""


def _child(extra: str = "") -> str:
    """The child's script, running `extra` after the client's own checks."""
    return _CHILD % (extra, HEAVY)


def _heavy_modules(script: str, *extra_imports: str) -> set[str]:
    result = subprocess.run([sys.executable, "-c", script, *extra_imports],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"the child failed:\n{result.stderr}"
    return set(result.stdout.split())


def test_an_initialized_client_with_remote_services_loads_no_ml_library():
    script = _child()
    assert "torch" in _heavy_modules(script, "raven.common.deviceinfo"), \
        "importing deviceinfo did not show torch, so this check cannot see torch being loaded"
    assert _heavy_modules(script) == set()


def test_the_rag_index_module_loads_no_ml_library():
    """`raven.librarian.hybridir`, which every Librarian frontend imports, beside a client gone remote."""
    pytest.importorskip("raven.librarian.hybridir")  # chromadb and bm25s, which CI does not install
    script = _child("import raven.librarian.hybridir  # noqa: F401")
    assert "torch" in _heavy_modules(script, "raven.common.deviceinfo"), \
        "importing deviceinfo did not show torch, so this check cannot see torch being loaded"
    assert _heavy_modules(script) == set()
