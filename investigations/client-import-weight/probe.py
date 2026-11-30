"""Run one Raven entry point, and report which heavy packages it loaded, what first imported each, and its peak RSS.

    python probe.py [--stop MODULE:NAME[:before|after]] [--json PATH] -m MODULE [ARGS...]
    python probe.py [--stop ...] [--json PATH] -c CODE

`-m` runs MODULE as `__main__` with ARGS as its command line, as `python -m` would; `-c` runs CODE.

`--stop` ends the run at a function: `before` it is called (the default), or `after` it returns. The report is
written, and the process leaves with `os._exit`, which works from any thread. The function is wrapped when
its module finishes importing, so the target need not be imported yet. `dearpygui.dearpygui:show_viewport`
stops a GUI app with everything built and no window mapped; `builtins:input` stops a REPL at its prompt.

Without `--stop`, the report is written at exit.

Run with `PYTHONPATH` set to the tree to measure: `sys.path` starts at this script's directory, so otherwise
`raven` comes from the editable install, which may be another checkout. `run_all.sh` sets it.

For each heavy package, the report names the Raven frames on the stack when the package was first looked
for: the outermost is where the run started, the innermost the line that imported it.

The first importer hides any later ones, the package being cached by then, so the report also lists, per
heavy package, every Raven module the run loaded that imports it at module level (`direct_importers`). Read
from each module's source; an import inside a function is not counted, since it costs only when called.
"""

import argparse
import ast
import atexit
import importlib.abc
import json
import os
import pathlib
import resource
import runpy
import sys
import threading
import traceback

HEAVY = ("torch", "spacy", "transformers", "sentence_transformers", "flair", "kokoro", "pygame", "av", "cupy")

_chains: dict[str, list[str]] = {}
_reported = threading.Lock()
_opts = None


def _raven_frames(stack) -> list[str]:
    frames = []
    for frame in stack:
        path = frame.filename.replace(os.sep, "/")
        if "/raven/" in path and "/investigations/" not in path:
            frames.append(f"{path[path.rindex('/raven/') + 1:]}:{frame.lineno} {frame.name}")
    return frames


class _Watcher(importlib.abc.MetaPathFinder):
    """Records the stack at the first lookup of each heavy package, and wraps the `--stop` target when its module loads."""

    def __init__(self, maybe_stop):
        self.maybe_stop = maybe_stop

    def find_spec(self, fullname, path=None, target=None):
        if fullname in HEAVY and fullname not in _chains:
            _chains[fullname] = _raven_frames(traceback.extract_stack()[:-1])
        if self.maybe_stop is not None and fullname == self.maybe_stop[0]:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                spec = finder.find_spec(fullname, path, target) if hasattr(finder, "find_spec") else None
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    original = spec.loader.exec_module
                    stop = self.maybe_stop

                    def exec_module(module, original=original, stop=stop):
                        original(module)
                        _wrap(module, stop[1], stop[2])
                    spec.loader.exec_module = exec_module
                    return spec
        return None


def _wrap(owner, name: str, when: str) -> None:
    function = getattr(owner, name)

    def wrapper(*args, **kwargs):
        if when == "before":
            _finish(f"stopped before {name}")
        result = function(*args, **kwargs)
        _finish(f"stopped after {name}")
        return result
    setattr(owner, name, wrapper)


def _module_level_imports(path: str) -> set[str]:
    """Top-level package names imported at module level in the source at `path`, outside any function or class."""
    try:
        tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return set()
    names = set()

    def visit(body):
        for node in body:
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
                names.add(node.module.split(".")[0])
            elif isinstance(node, (ast.If, ast.Try, ast.With)):  # `try: import x`, `if TYPE_CHECKING:` (counted; rare here)
                for field in ("body", "orelse", "finalbody", "handlers"):
                    for child in getattr(node, field, []):
                        visit(child.body if isinstance(child, ast.ExceptHandler) else [child])
    visit(tree.body)
    return names


def _direct_importers() -> dict[str, list[str]]:
    found = {name: [] for name in HEAVY}
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("raven.") or module_name.startswith("raven.vendor."):
            continue
        path = getattr(module, "__file__", None)
        if path is None:
            continue
        for name in _module_level_imports(path) & set(HEAVY):
            found[name].append(module_name)
    return {name: sorted(modules) for name, modules in found.items() if modules}


def _report(how: str) -> dict:
    return {"run": _opts.module if _opts.module is not None else "-c",
            "args": _opts.args,
            "how": how,
            "maxrss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            "loaded": [name for name in HEAVY if name in sys.modules],
            "first_import": {name: _chains.get(name, []) for name in HEAVY if name in sys.modules},
            "direct_importers": _direct_importers()}


def _finish(how: str) -> None:
    if not _reported.acquire(blocking=False):
        return
    report = _report(how)
    text = json.dumps(report, indent=2)
    if _opts.json is not None:
        with open(_opts.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text, file=sys.stderr, flush=True)
    if how != "exit":
        os._exit(0)


def main() -> None:
    global _opts
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stop", default=None)
    parser.add_argument("--json", default=None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-m", dest="module")
    group.add_argument("-c", dest="code")
    # Everything after `-m MODULE` is the module's own command line, options included, which argparse would
    # otherwise try to parse as ours.
    argv = sys.argv[1:]
    split = next((i for i, arg in enumerate(argv) if arg in ("-m", "-c")), len(argv))
    _opts = parser.parse_args(argv[:split + 2])
    _opts.args = argv[split + 2:]

    maybe_stop = None
    if _opts.stop is not None:
        module_name, name, *rest = _opts.stop.split(":")
        when = rest[0] if rest else "before"
        if module_name in sys.modules:  # `builtins`, say
            _wrap(sys.modules[module_name], name, when)
        else:
            maybe_stop = (module_name, name, when)
    sys.meta_path.insert(0, _Watcher(maybe_stop))
    atexit.register(_finish, "exit")

    if _opts.module is not None:
        sys.argv = [_opts.module, *_opts.args]
        runpy.run_module(_opts.module, run_name="__main__", alter_sys=True)
    else:
        sys.argv = ["-c"]
        exec(compile(_opts.code, "<probe -c>", "exec"), {"__name__": "__main__"})


if __name__ == "__main__":
    main()
