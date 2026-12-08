#!/usr/bin/env python3
"""Check census_pages.csv's branch column against the real aligner, in memory.

Runs the unmodified pipeline.align_ocr.align_image() on a stratified sample (up to
--per-branch pages of every branch, fixed seed) and reads off which branch it took, by
observation only: plan_columns() and column_breaks() are wrapped to record their results,
the guard and span constants are replaced by float subclasses that record each comparison
build_aligned_lines() makes against them (same values, same results), and
_locate_column_start() and _alignment_cost() are wrapped to record their calls. Nothing is
written: build_aligned_lines() is wrapped to raise once it returns, which align_image()
catches before it writes the *_aligned.json, and resolve_fragment_fn() is stubbed so no
info.json is fetched. Each page runs with the model census_pages.py chose for it.

Also, over every page: (a) whether a *_aligned.json exists for the chosen model (did the
aligner use that text?), and (b) x1gap_column_major (from census_pages.py's marked copy
of _legacy_reading_order) against the real function's output: a row-major result is
always sorted by 50 px band, so an output whose band ever decreases must be column-major.
The converse does not hold (columns stacked one below another), so (0, 1) must be zero
and (1, 0) may not be.

Prints counts and page names only. For "ran" pages it also prints which alignment
_alignment_cost() keeps, the step the census does not replicate.

    ./.venv/bin/python docs/evidence/2026-12-06-column-census/validate_census.py \\
        > docs/evidence/2026-12-06-column-census/validate_census.out      # about 45 s
    ./.venv/bin/python docs/evidence/2026-12-06-column-census/validate_census.py \\
        --only ran --per-branch 99999 --workers 3 --pick-csv output/_phase0/ran_pick.csv \\
        > docs/evidence/2026-12-06-column-census/validate_census_ran.out  # about 4-5 min

--pick-csv writes one row per sampled "ran" page, (page, pick), pick being per-column or
whole-page: what error_budget.py's report uses to split the "ran" branch.
"""
import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
import pipeline.align_ocr as A  # noqa: E402
import census_pages as C  # noqa: E402
from utils.models import DEFAULT_OCR_MODEL  # noqa: E402

LOG: dict = {}


class Spy(float):
    """A constant that records every comparison made against it while LOG['active']."""
    def __new__(cls, value, name):
        obj = float.__new__(cls, value)
        obj.name = name
        return obj

    def _rec(self, result):
        if LOG.get("active"):
            LOG["cmp"].append((self.name, result))
        return result

    def __lt__(self, o): return self._rec(float.__lt__(self, o))   # noqa: E704  x > SPY
    def __le__(self, o): return self._rec(float.__le__(self, o))   # noqa: E704  x >= SPY, SPY <= x
    def __gt__(self, o): return self._rec(float.__gt__(self, o))   # noqa: E704
    def __ge__(self, o): return self._rec(float.__ge__(self, o))   # noqa: E704  x <= SPY


class Done(Exception):
    pass


def _wrap(name, record):
    real = getattr(A, name)

    def wrapper(*a, **k):
        out = real(*a, **k)
        record(out)
        return out
    setattr(A, name, wrapper)


def install():
    for const in ("_PARTITION_MAX_HEADER_FRAC", "_PARTITION_MAX_MERGE_RATIO",
                  "_PARTITION_SPAN_LO", "_PARTITION_SPAN_HI"):
        setattr(A, const, Spy(getattr(A, const), const))
    _wrap("column_breaks", lambda out: LOG.setdefault("breaks", out))
    _wrap("plan_columns", lambda out: LOG.__setitem__("plan", out))
    _wrap("_locate_column_start", lambda out: LOG["locate"].append(out))
    _wrap("_alignment_cost", lambda out: LOG["cost"].append(out))
    real_build = A.build_aligned_lines

    def build(*a, **k):
        LOG["active"] = True
        try:
            real_build(*a, **k)
        finally:
            LOG["active"] = False
        LOG["built"] = True
        raise Done
    A.build_aligned_lines = build
    A.resolve_fragment_fn = lambda image_path, w, h: (lambda bbox: None, {})


def observed(page: str) -> "tuple[str, str]":
    LOG.clear()
    LOG.update(cmp=[], locate=[], cost=[])
    image = C.OUT / page
    slug = C.volume_slug(image.parent)
    status, _ = A.align_image(image, slug or DEFAULT_OCR_MODEL, force=True, quiet=True)
    if status == "missing":
        return "no_gemini", ""
    if not LOG.get("built"):
        return f"error:{status}", ""
    if LOG["plan"] is None:
        if "breaks" not in LOG:
            return "no_lines", ""
        return ("no_gutter" if not LOG["breaks"] else "plan_none"), ""
    fired = [n for n, res in LOG["cmp"]]
    if not fired:
        return "gemini_empty", ""
    if ("_PARTITION_MAX_HEADER_FRAC", True) in LOG["cmp"]:
        return "guard1", ""
    if ("_PARTITION_MAX_MERGE_RATIO", True) in LOG["cmp"]:
        return "guard2", ""
    if LOG["cost"]:
        whole, cols = LOG["cost"]
        return "ran", ("whole-page" if whole < cols else "per-column")
    if any(n.startswith("_PARTITION_SPAN") and not res for n, res in LOG["cmp"]):
        return "span_fail", ""
    return "locate_fail", ""


def bands_decrease(page: str) -> int:
    sj = C.OUT / page
    (_, _, w, _), lines = C.load_lines(sj.with_name(sj.stem + "_surya.json"))
    bands = [ln["bbox"][1] // A._READING_ORDER_BAND for ln in A._legacy_reading_order(lines, w)]
    return int(any(b < a for a, b in zip(bands, bands[1:])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-branch", type=int, default=30)
    ap.add_argument("--only", help="sample this branch only (e.g. ran --per-branch 99999 "
                    "to get the _alignment_cost pick on every ran page)")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    ap.add_argument("--pick-csv", type=Path, help="write (page, pick) for every sampled ran page")
    args = ap.parse_args()
    C.WORKERS = args.workers
    rows = list(csv.DictReader(C.CSV_PATH.open(encoding="utf-8")))

    by = defaultdict(list)
    for r in rows:
        by[r["branch"]].append(r)
    rng = random.Random(0)
    sample = [r for b in ([args.only] if args.only else C.BRANCHES)
              for r in rng.sample(by[b], min(args.per_branch, len(by[b])))]
    with ProcessPoolExecutor(C.WORKERS, initializer=install) as ex:
        obs = list(ex.map(observed, [r["page"] for r in sample]))

    print(f"# Branch check: {len(sample)} pages, up to {args.per_branch} per branch (seed 0)\n")
    agree = Counter()
    for r, (o, pick) in zip(sample, obs):
        agree[(r["branch"], o)] += 1
    print(f"  {'census':13} {'real aligner':13} pages")
    for (c, o), n in sorted(agree.items()):
        print(f"  {c:13} {o:13} {n:5}" + ("" if c == o else "   MISMATCH"))
    for r, (o, _) in zip(sample, obs):
        if r["branch"] != o:
            print(f"  mismatch: {r['page']} census={r['branch']} real={o}")
    picks = Counter(p for (o, p) in obs if o == "ran")
    print(f"\n  ran pages, _alignment_cost keeps: {dict(picks)}")
    if args.pick_csv:
        ran = [(r["page"], p) for r, (o, p) in zip(sample, obs) if o == "ran"]
        assert len(ran) == sum(picks.values()) and all(p in ("per-column", "whole-page") for _, p in ran)
        with args.pick_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["page", "pick"])
            w.writerows(ran)
        print(f"  {len(ran)} rows -> {args.pick_csv.name}")

    print("\n# Text choice: chosen model has a *_aligned.json beside the page")
    has = Counter()
    for r in rows:
        if r["branch"] == "no_gemini":
            continue
        image = C.OUT / r["page"]
        slug = C.volume_slug(image.parent)
        has[image.with_name(f"{image.stem}_{slug}_aligned.json").exists()] += 1
    print(f"  {has[True]:,} of {sum(has.values()):,} classified pages; without: {has[False]}")

    print("\n# x1gap_column_major vs the real _legacy_reading_order output (band ever decreases)")
    lined = [r for r in rows if int(r["n_lines"])]
    with ProcessPoolExecutor(C.WORKERS) as ex:
        exact = list(ex.map(bands_decrease, [r["page"] for r in lined], chunksize=50))
    cmp = Counter((int(r["x1gap_column_major"]), e) for r, e in zip(lined, exact))
    print(f"  (census, band decreases): {dict(sorted(cmp.items()))} over {len(lined):,} pages with lines")


if __name__ == "__main__":
    main()
