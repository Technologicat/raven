"""The client in remote mode loads no ML library: `raven.client.api`, initialized, and a `mayberemote` service whose
module the server runs.

Each check runs in a fresh interpreter, since this one has most of the stack loaded already. The server is faked
inside the child, so nothing here opens a connection.
"""

import subprocess
import sys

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
api.modules = lambda: ["sanitize"]
api.sanitize_info = lambda: {"model": "multi"}
service = mayberemote.Dehyphenator(allow_local=True, model_name="multi",
                                   device_string=client_config.devices["sanitize"]["device_string"])
assert not service.is_local()
print(" ".join(name for name in %r if name in sys.modules))
""" % (HEAVY,)


def _heavy_modules(*extra_imports: str) -> set[str]:
    result = subprocess.run([sys.executable, "-c", _CHILD, *extra_imports],
                            capture_output=True, text=True, timeout=300, check=True)
    return set(result.stdout.split())


def test_an_initialized_client_with_a_remote_service_loads_no_ml_library():
    assert "torch" in _heavy_modules("raven.common.deviceinfo"), \
        "importing deviceinfo did not show torch, so this check cannot see torch being loaded"
    assert _heavy_modules() == set()
