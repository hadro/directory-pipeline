#!/usr/bin/env python3
"""Check error_budget.py's wiring against the committed entry_placement.py results.

The per-entry CSVs are summed into entry_placement.py's table (shares of placed
entries) and printed beside the committed row they should reproduce:

  breweries     entries_brewers.txt, rows published and surya (same day, same code:
                should match exactly, except Tovey's published boxes, re-aligned on
                disk since)
  Tulsa 1921    entries_tulsa_1921_width.txt, row surya_nofloor. Under width_floor.py
                that row WAS today's shipped width-aware floor; its "surya" row was
                the old 15 px floor. That run predates the PR #15 binder, which
                refused every street-section entry (street_name), so Tulsa is also
                printed without the entries that carry a street_name
  Green Books   entries_green_books_width.txt, row surya_nofloor, likewise. That run
                scored the first entries file by name (gemini-3-flash-preview on five
                Green Book volumes); pass --gb-first a CSV scored with --ner-model '*'
                on those volumes to substitute them
  cascade       the same two files' cascade rows: they ran both detectors on the
                width-aware floor, as error_budget.py's cascade does

    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/budget/validate_budget.py \\
        output/_phase0/budget/*.csv --gb-first output/_phase0/budget_validation/gb_first.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from error_budget import REPO, ner_model_for  # noqa: E402

COMMITTED = REPO / "docs" / "evidence" / "2026-11-17-indra-lines"
OUT = REPO / "output"


def committed(name: str, config: str) -> str:
    text = (COMMITTED / name).read_text(encoding="utf-8")
    head = re.match(r"(\d+) pages, (\d+) entries", text)
    row = next(ln for ln in text.splitlines() if ln.split()[:1] == [config])
    return f"{head[2]:>7s} entries  " + "  ".join(row.split()[1:])


def ours(rows: list[dict], config: str) -> str:
    b = Counter(r[f"{config}_band"] for r in rows)
    placed = len(rows) - b["unplaced"]
    if not placed:
        return f"{len(rows):7d} entries  0 placed"
    shares = "  ".join(f"{b[k] / placed * 100:.1f}%" for k in ("good", "partial", "weak", "wrong"))
    tall = sum(int(r[f"{config}_tall"]) for r in rows) / placed * 100
    return f"{len(rows):7d} entries  {placed}  {shares}  {tall:.1f}%  {b['unplaced']}"


def has_street(rows: list[dict]) -> list[bool]:
    """Whether each row's entry carries a street_name (Tulsa's street section)."""
    cache, out = {}, []
    for r in rows:
        img = OUT / r["page"]
        if img.parent not in cache:
            cache[img.parent] = ner_model_for(img.parent, OUT)[0]
        p = img.parent / f"{img.stem}_{cache[img.parent]}_entries.json"
        if p not in cache:
            cache[p] = json.loads(p.read_text(encoding="utf-8")).get("entries", [])
        out.append(bool(cache[p][int(r["entry"])].get("street_name")))
    return out


def show(label, rows, txt, ours_cfg, theirs_cfg):
    print(f"{label}\n  committed {theirs_cfg:14s}{committed(txt, theirs_cfg)}\n  ours      {ours_cfg:14s}{ours(rows, ours_cfg)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--gb-first", type=Path, help="Green Book volumes rescored with --ner-model '*'")
    args = ap.parse_args()
    rows = [r for p in args.csvs for r in csv.DictReader(open(p, newline="", encoding="utf-8"))]
    print("columns: entries, placed, good, partial, weak, wrong (shares of placed), tall, unplaced\n")

    brew = [r for r in rows if r["collection"].startswith(("brewers_guide_", "tovey_s_"))]
    if brew:
        for cfg in ("surya", "published"):
            show(f"Breweries, {cfg}", brew, "entries_brewers.txt", cfg, cfg)
        for grp in ("brewers_guide_", "tovey_s_"):
            print(f"  ours, {grp}* published: {ours([r for r in brew if r['collection'].startswith(grp)], 'published')}")

    tulsa = [r for r in rows if r["collection"] == "tulsa_1921"]
    if tulsa:
        show("Tulsa 1921, baseline", tulsa, "entries_tulsa_1921_width.txt", "surya", "surya_nofloor")
        street = has_street(tulsa)
        print(f"  ours without street_name entries ({sum(street)} removed):\n"
              f"            {'surya':14s}{ours([r for r, s in zip(tulsa, street) if not s], 'surya')}")
        print(f"  committed cascade:        {committed('entries_tulsa_1921_width.txt', 'cascade')}\n"
              f"  ours without street_name entries:\n"
              f"            {'cascade':14s}{ours([r for r, s in zip(tulsa, street) if not s], 'cascade')}")
        print(f"  ours, street_name entries only:\n"
              f"            {'surya':14s}{ours([r for r, s in zip(tulsa, street) if s], 'surya')}")

    gb = [r for r in rows if r["collection"] == "green_books_and_related"]
    if gb:
        show("Green Books, baseline (published NER model)", gb, "entries_green_books_width.txt", "surya", "surya_nofloor")
        if args.gb_first:
            first = list(csv.DictReader(open(args.gb_first, newline="", encoding="utf-8")))
            vols = {str(Path(r["page"]).parent) for r in first}
            swapped = [r for r in gb if str(Path(r["page"]).parent) not in vols] + first
            for ours_cfg, theirs in (("surya", "surya_nofloor"), ("cascade", "cascade")):
                show(f"Green Books, {ours_cfg}, first entries file by name on {len(vols)} volumes",
                     swapped, "entries_green_books_width.txt", ours_cfg, theirs)


if __name__ == "__main__":
    main()
