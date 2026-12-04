"""Pins that the Visualizer's hotkeys stand aside for every file dialog the app defines.

While a file dialog is open it handles its own keys, and the main window's hotkeys must not fire behind it: a
dialog the guard does not know about loses its keys to whatever the main window binds them to. The table
export's dialog did, Ctrl+Shift+F clearing the search and closing the dialog instead of reaching its type picker,
because the guard kept a hand-copied list of the dialogs that the export's arrival did not update. Now the guard
and `is_any_modal_window_visible` share one list, `is_any_file_dialog_visible`, and this test holds that list to
every dialog-visibility check `app.py` defines.

These read `app.py` as source rather than importing it, since importing a Raven `app.py` runs the app; see
`test_app_throttle.py`.
"""

import ast
import pathlib

_APP = pathlib.Path(__file__).resolve().parent.parent / "app.py"


def _module() -> ast.Module:
    return ast.parse(_APP.read_text(encoding="utf-8"))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"app.py defines no function '{name}'")


def _called_names(node: ast.AST) -> set[str]:
    """The bare names and attribute names called anywhere under `node`."""
    names = set()
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            if isinstance(call.func, ast.Name):
                names.add(call.func.id)
            elif isinstance(call.func, ast.Attribute):
                names.add(call.func.attr)
    return names


class TestTheFileDialogList:
    def test_it_covers_every_dialog_check_the_app_defines(self):
        tree = _module()
        checks = {node.name for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name.startswith("is_") and
                  node.name.endswith("_dialog_visible") and node.name != "is_any_file_dialog_visible"}
        assert checks, "no dialog checks found, so this test cannot see a missing one"
        missing = checks - _called_names(_function(tree, "is_any_file_dialog_visible"))
        assert not missing, f"file dialogs the hotkeys would not stand aside for: {sorted(missing)}"

    def test_the_hotkey_guard_and_the_modal_check_both_use_it(self):
        tree = _module()
        for name in ("hotkeys_callback", "is_any_modal_window_visible"):
            assert "is_any_file_dialog_visible" in _called_names(_function(tree, name)), name
