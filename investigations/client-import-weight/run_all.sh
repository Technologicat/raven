#!/bin/bash
# Run `probe.py` over every entry point that uses Raven's client API, with Raven-server up, so that each takes
# its remote path. One JSON report per entry point goes to `data/NAME/`, NAME being the first argument
# (default `latest`). GUI apps stop just before their window
# would map, so nothing takes the keyboard; the REPL stops at its prompt.
#
# Measures the tree this script lives in, with Raven-server running at the configured URL. A script's
# `sys.path` starts at its own directory, so without `PYTHONPATH` the probe would import `raven` through the
# editable install, which may be another checkout.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$HERE" rev-parse --show-toplevel)"
export PYTHONPATH="$ROOT"
PROBE="$HERE/probe.py"
DATA="$HERE/data/${1:-latest}"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK:?}"' EXIT
mkdir -p "$DATA"

# Small inputs, made here so that the run needs nothing outside the repository.
printf 'This text was bro-\nken by hyphen-\nation at the line ends.\n' > "$WORK/hyphenated.txt"
mkdir -p "$WORK/docs"
printf 'A short document about the airspeed of an unladen swallow.\n' > "$WORK/docs/swallow.txt"
python - "$WORK/three.bib" <<'EOF'
import sys
entries = [("a", "Hydrogen production by electrolysis", "Electrolysis splits water into hydrogen and oxygen."),
           ("b", "Steam methane reforming", "Reforming natural gas yields hydrogen and carbon dioxide."),
           ("c", "Photocatalytic water splitting", "Sunlight drives a catalyst that splits water.")]
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for key, title, abstract in entries:
        f.write(f"@article{{{key},\n  title = {{{title}}},\n  author = {{Doe, Jane}},\n  year = {{2024}},\n  abstract = {{{abstract}}}\n}}\n\n")
EOF
mkdir -p "$WORK/pdfs"

GUI_STOP="dearpygui.dearpygui:show_viewport"

run() {  # name, then the probe's arguments
    local name="$1"; shift
    echo "=== $name" >&2
    PYTHONFAULTHANDLER=1 python "$PROBE" --json "$DATA/$name.json" "$@" > "$WORK/$name.out" 2> "$WORK/$name.err" || true
    if [ ! -s "$DATA/$name.json" ]; then
        echo "no report from $name; its stderr ends:" >&2
        tail -5 "$WORK/$name.err" >&2
    fi
}

run dehyphenate      -m raven.tools.dehyphenate "$WORK/hyphenated.txt"
run indexer          -m raven.librarian.indexer -d "$WORK/index" "$WORK/docs"
run importer         -m raven.visualizer.importer_cli --no-llm "$WORK/three.pickle" "$WORK/three.bib"
run pdf2bib          --stop "raven.papers.pdf2bib:_initialize_client_api:after" -m raven.papers.pdf2bib_cli --slug probe --year 2026 -i "$WORK/pdfs" -o "$WORK/pdfs-out"
run scopebib-server  -c "from raven.papers.scopebib import cli; cli._nlp(on_server=True, server_url=None)"
run minichat         --stop "builtins:input" -m raven.librarian.minichat
run librarian        --stop "$GUI_STOP" -m raven.librarian.app
run visualizer       --stop "$GUI_STOP" -m raven.visualizer.app
run settings-editor  --stop "$GUI_STOP" -m raven.avatar.settings_editor.app
run pose-editor      --stop "$GUI_STOP" -m raven.avatar.pose_editor.app
run cherrypick       --stop "$GUI_STOP" -m raven.cherrypick.app
run xdot-viewer      --stop "$GUI_STOP" -m raven.xdot_viewer.app
run conference-timer --stop "$GUI_STOP" -m raven.conference_timer.app
