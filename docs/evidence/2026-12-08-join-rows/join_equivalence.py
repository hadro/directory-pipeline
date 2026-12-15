"""Does production align_image(join_rows=...) hand build_aligned_lines() exactly what
the measured evidence arm (common.prepare, join_with) does? Inputs only: the NW
alignment is deterministic, so identical inputs mean identical boxes.

    ./.venv/bin/python docs/evidence/2026-12-08-join-rows/join_equivalence.py \
        [--output-root output] [--census output/_phase0/census_pages.csv] [--workers 6]

The census CSV is Phase 0's (docs/evidence/2026-12-06-column-census/census_pages.py).
Prints counts and page names only.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--output-root", type=Path, default=WT / "output")
ap.add_argument("--census", type=Path, default=WT / "output/_phase0/census_pages.csv")
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--limit", type=int)
ARGS, _ = ap.parse_known_args()
OUT, CENSUS, WORKERS, LIMIT = ARGS.output_root, ARGS.census, ARGS.workers, ARGS.limit
sys.path.insert(0, str(WT / "docs/evidence/2026-11-17-indra-lines"))
sys.path.insert(0, str(WT))

import common as C  # noqa: E402  (imports the worktree's pipeline.align_ocr)
import pipeline.align_ocr as A  # noqa: E402

assert Path(A.__file__).resolve().is_relative_to(WT.resolve()), A.__file__


class Done(Exception):
    pass


CAP = {}


def capture(lines, gemini_lines, fragment, ads, column_groups=None, fallback_order=None, **_):
    CAP.update(lines=lines, gl=gemini_lines, ads=ads, groups=column_groups, fallback=fallback_order)
    raise Done


A.build_aligned_lines = capture
A.resolve_fragment_fn = lambda image_path, w, h: (lambda bbox: None, {})


def key(x):
    return json.dumps(x, sort_keys=True, default=list)


def one(page: str):
    img = OUT / page
    gem = C.pick_gemini(img)
    surya = img.with_name(img.stem + "_surya.json")
    if gem is None or not surya.exists():
        return page, "skip", None
    slug = gem.name[len(img.stem) + 1: -len(".txt")]
    gl, ads = C.read_gemini(gem)
    res = []
    for join in (False, True):
        CAP.clear()
        status, _ = A.align_image(img, slug, force=True, quiet=True, join_rows=join)
        if not CAP:
            res.append("no_build:" + status)
            continue
        _, ordered, groups, fallback = C.prepare(surya, join_with=gl if join else None)
        same = (key(CAP["lines"]) == key(ordered) and CAP["gl"] == gl and CAP["ads"] == ads
                and key(CAP["groups"]) == key(groups) and key(CAP["fallback"]) == key(fallback))
        res.append("same" if same else "DIFF")
    n_joined = None
    if res[1] == "same":
        from utils.row_join import join_rows
        lines = A._expand_multiline_surya_lines(A.parse_surya(surya, min_confidence=0.35)[1])
        n_joined = len(lines) - len(join_rows(lines, gl)) if gl else 0
    return page, "/".join(res), n_joined


if __name__ == "__main__":
    rows = list(csv.DictReader(open(CENSUS)))
    pages = [r["page"] for r in rows if "/logs/" not in r["page"]][:LIMIT]
    tally, diffs, joined_pages, joined_rows = {}, [], 0, 0
    with ProcessPoolExecutor(WORKERS) as ex:
        for page, res, nj in ex.map(one, pages, chunksize=8):
            tally[res] = tally.get(res, 0) + 1
            if "DIFF" in res:
                diffs.append(page)
            if nj:
                joined_pages += 1
                joined_rows += nj
    print("pages", len(pages))
    for k, v in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"  off/on {k}: {v}")
    print(f"pages where the join merged anything: {joined_pages}, pieces merged: {joined_rows}")
    print("DIFF pages:", len(diffs))
    for p in diffs[:30]:
        print("  ", p)
