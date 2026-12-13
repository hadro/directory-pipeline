#!/usr/bin/env python3
"""Draw the stratified page sample for the Phase 0 column labels (roadmap §6, item 1).

Reads output/_phase0/census_pages.csv (docs/evidence/2026-12-06-column-census/census_pages.py)
and writes pages.js next to this file: `window.PAGES = [...]`, one record per page
with id, stratum, image (path relative to this folder) and collection.

Strata, disjoint, tested in this order (a page lands in the first that fits):
  guard1       branch guard1
  span_fail    branch span_fail
  x1gap        no midpoint gutter, but _legacy_reading_order reads it column-major
  narrow_only  no midpoint gutter, the narrow-line profile finds one
  no_gutter    no midpoint gutter, no narrow gutter, no x1gap, branch no_gutter
  control      branch ran (the column path completed)
  guard2       branch guard2 (Surya:Gemini line ratio says Gemini read across columns)
  locate_fail  branch locate_fail (no locatable column start)
  dense        4-6-column volumes outside the census (polk 1917/1925/1933, Trow, Queens 1933):
               every page with an image and a *_surya.json in the volume directory

Census strata need >= 25 lines (a near-empty page has no columns to label) and skip
logs/ and _* copies. No collection supplies more than a third of a stratum when others
can fill it. Fixed seed, so reruns give the same file.

Blind spot: a stratum is a property of today's detector, so the sample over-represents
pages where it fails; false-gutter rates are read on the control and no_gutter strata,
not extrapolated to the corpus.

    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/labels/sample.py
"""
import csv
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT / "output"
SEED = 20261207
SIZES = {"guard1": 21, "span_fail": 21, "x1gap": 21, "narrow_only": 21,
         "no_gutter": 21, "control": 15, "dense": 30,
         "guard2": 15, "locate_fail": 10}  # appended last: the older strata keep their draws
DENSE_GLOBS = ["nypl_polk_1917_*", "nypl_polk_1925_*", "nypl_polk_1933_34_*", "nypl_polk_trow_*",
               "ia_trow_*", "nypl_trow_*", "harvest_trow*", "*queens*1933*", "harvest_queens1933*"]


def stratum(r):
    mid, nar = int(r["n_gutters_midpoint"]), int(r["n_gutters_narrow"])
    if r["branch"] in ("guard1", "span_fail", "guard2", "locate_fail"):
        return r["branch"]
    if mid == 0 and r["x1gap_column_major"] == "1":
        return "x1gap"
    if mid == 0 and nar > 0:
        return "narrow_only"
    if mid == 0 and r["branch"] == "no_gutter":
        return "no_gutter"
    return "control" if r["branch"] == "ran" else None


def spread(pool, n, rng):
    """Round-robin over collections, at most ceil(n/3) from one; relax the cap if short."""
    by = {}
    for p in pool:
        by.setdefault(p["collection"], []).append(p)
    for v in by.values():
        rng.shuffle(v)
    for cap in (math.ceil(n / 3), n):
        got, taken = [], Counter()
        while len(got) < n and any(by.values()):
            for c in sorted(by):
                if by[c] and taken[c] < cap and len(got) < n:
                    got.append(by[c].pop()); taken[c] += 1
        if len(got) == n:
            break
        by = {}
        for p in pool:
            by.setdefault(p["collection"], []).append(p)
    return got


def main():
    rng = random.Random(SEED)
    pools = {s: [] for s in SIZES}
    for r in csv.DictReader(open(OUT / "_phase0" / "census_pages.csv")):
        s = stratum(r)
        if (s and int(r["n_lines"]) >= 25 and (OUT / r["page"]).exists()
                and not r["page"].startswith("_") and "/logs/" not in r["page"]):
            pools[s].append({"image": r["page"], "collection": r["collection"]})
    for g in DENSE_GLOBS:
        for d in sorted(OUT.glob(g)):
            for sj in sorted(d.glob("*_surya.json")):
                img = sj.with_name(sj.name[:-len("_surya.json")] + ".jpg")
                if img.exists():
                    pools["dense"].append({"image": img.relative_to(OUT).as_posix(), "collection": d.name})
    pools["dense"] = list({p["image"]: p for p in pools["dense"]}.values())
    # Drop duplicate image bytes under different volume dirs? Not checked: ids come from the path.
    pages = []
    for s, n in SIZES.items():
        got = spread(pools[s], n, rng)
        print(f"{s:12s} pool {len(pools[s]):5d}  drawn {len(got):3d}  collections {len({g['collection'] for g in got})}")
        pages += [dict(g, stratum=s) for g in got]
    rng.shuffle(pages)  # the labeller should not see a stratum in a row
    rel = os.path.relpath(OUT, HERE).replace(os.sep, "/")
    pages = [{"id": f"p{i+1:03d}", "stratum": p["stratum"], "image": f"{rel}/{p['image']}",
              "collection": p["collection"]} for i, p in enumerate(pages)]
    (HERE / "pages.js").write_text("window.PAGES = " + json.dumps(pages, indent=0) + ";\n")
    print(f"{len(pages)} pages -> pages.js")


if __name__ == "__main__":
    main()
