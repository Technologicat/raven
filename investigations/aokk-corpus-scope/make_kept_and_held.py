"""Write a run's kept-and-held BibTeX: its keeps, and the records it sent to a person, before anybody has decided them.

A `raven-scopebib` run writes its keeps as `03c-kept.bib`, and the records it holds for a person only as rows of
`03a-CHECK-BY-HAND.xlsx`. Importing the corpus as it will stand if every held record is kept wants both in one file;
the held records are taken byte for byte from the run's `00c-preprocessed.bib`, which is what the judge read.

    python investigations/aokk-corpus-scope/make_kept_and_held.py RUN_DIR [OUTPUT.bib]

`OUTPUT.bib` defaults to `RUN_DIR/kept-and-held.bib`. Fails, writing nothing, if a held key is not in the preprocessed
file, or if a record is both kept and held.
"""

import argparse
import pathlib
import sys

from raven.common import tabular
from raven.papers import burstbib


def slug_of(key: str) -> str:
    """A BibTeX key as `burstbib` names records, so that the sheet's keys compare with the files'."""
    return burstbib.get_slug(f"@misc{{{key},")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=pathlib.Path, help="the run's output directory")
    parser.add_argument("output", type=pathlib.Path, nargs="?", help="where to write; default RUN_DIR/kept-and-held.bib")
    opts = parser.parse_args()
    run_dir = opts.run_dir
    output = opts.output if opts.output is not None else run_dir / "kept-and-held.bib"

    kept = burstbib.burst_bibtex((run_dir / "03c-kept.bib").read_text(encoding="utf-8"))
    preprocessed = dict(burstbib.burst_bibtex((run_dir / "00c-preprocessed.bib").read_text(encoding="utf-8")))
    held_slugs = [slug_of(row["key"]) for row in tabular.read_table(run_dir / "03a-CHECK-BY-HAND.xlsx")]

    missing = [slug for slug in held_slugs if slug not in preprocessed]
    both = sorted(set(held_slugs) & {slug for slug, _text in kept})
    if missing or both:
        for slug in missing:
            print(f"held but not in 00c-preprocessed.bib: {slug}", file=sys.stderr)
        for slug in both:
            print(f"both kept and held: {slug}", file=sys.stderr)
        return 1

    records = [text for _slug, text in kept] + [preprocessed[slug] for slug in held_slugs]
    output.write_text("".join(text if text.endswith("\n") else text + "\n" for text in records), encoding="utf-8")
    print(f"{len(kept)} kept + {len(held_slugs)} held = {len(records)} records -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
