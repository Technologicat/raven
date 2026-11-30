"""Tests for raven.server.app — a server whose config enables no model-backed module loads no ML library.

Importing `raven.server.app` runs the server, so each check runs it in a fresh interpreter, on a config written
for the test, with `waitress.serve` replaced: the replacement reports what got loaded, and returns instead of
serving. Nothing listens on a port.
"""

import subprocess
import sys
import textwrap

import pytest

for _name in ("flask", "flask_cors", "flask_compress", "waitress", "markdown", "colorama"):
    pytest.importorskip(_name, reason="Raven-server's web stack (not in the CI minimal dep subset)")

HEAVY = ("torch", "spacy", "transformers", "sentence_transformers", "flair", "kokoro", "pygame", "av")

# With an argument, the child imports that module first: the negative control.
_CHILD = textwrap.dedent("""
    import sys
    if len(sys.argv) > 2:
        __import__(sys.argv[2])
    sys.path.insert(0, sys.argv[1])
    import waitress
    def serve(*args, **kwargs):
        print("MODULES", " ".join(name for name in %r if name in sys.modules))
        print("SERVER_MODULES", " ".join(sorted(name for name in sys.modules if name.startswith("raven.server.modules."))))
    waitress.serve = serve
    import runpy
    sys.argv = ["raven-server", "--config", "nothing_enabled", "--port", "1"]
    runpy.run_module("raven.server.app", run_name="__main__")
""" % (HEAVY,))


def _run(config_dir, *extra_imports: str) -> dict[str, set[str]]:
    result = subprocess.run([sys.executable, "-c", _CHILD, str(config_dir), *extra_imports],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"the server failed:\n{result.stderr}"
    found = {}
    for line in result.stdout.splitlines():
        key, _, rest = line.partition(" ")
        if key in ("MODULES", "SERVER_MODULES"):
            found[key] = set(rest.split())
    assert found, f"the server never reached `serve`:\n{result.stdout}\n{result.stderr}"
    return found


@pytest.fixture
def config_dir(tmp_path):
    """A server config enabling nothing, importable as `nothing_enabled` from the returned directory."""
    (tmp_path / "nothing_enabled.py").write_text("from raven.server.config import *  # noqa: F401, F403\n"
                                                 "enabled_modules = {}\n")
    return tmp_path


def test_a_server_with_no_model_backed_module_loads_no_ml_library(config_dir):
    assert "torch" in _run(config_dir, "raven.common.deviceinfo")["MODULES"], \
        "importing deviceinfo did not show torch, so this check cannot see torch being loaded"
    found = _run(config_dir)
    assert found["MODULES"] == set()
    assert found["SERVER_MODULES"] == set(), "a module the config leaves out was imported anyway"
