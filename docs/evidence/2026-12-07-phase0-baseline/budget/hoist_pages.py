#!/usr/bin/env python3
"""The gutter-hoist page set, regenerated: pages where plan_columns() hoists a mid-page line.

docs/evidence/2026-09-22-gutter-hoist/hoist_harm.py measured 1,676 pages (+ 997 that
Guard 1 stops) at commit 8740c4a but saved no page list. This recomputes its test on
today's code, geometry only (no alignment): the census's line loading (parse, split,
short-line and margin filters), plan_columns(), and a hoisted line is mid-page when its
top lies strictly between the first column's top and the last column's bottom
(hoist_harm.py's rule, copied). Pages: every census page with n_hoisted > 0.

Differs from the 2026-09-22 set in three known ways: today's width-aware line floor
(PR #14), the census's Gemini choice (the model the aligner reads, not the first .txt
alphabetically) and page set (10,515 pages, not 10,406), and no Gemini text is needed
here (hoist_harm.py skipped pages without it). Writes output/_phase0/hoist_pages.csv
(page, branch, n_hoisted, n_mid), every page tested, so n_mid = 0 rows are kept.

    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/budget/hoist_pages.py \\
        > docs/evidence/2026-12-07-phase0-baseline/budget/hoist_pages.out     # about 30 s
"""
import csv
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "2026-12-06-column-census"))
import census_pages as C  # noqa: E402
from census_pages import A  # noqa: E402

OUT = C.OUT / "_phase0" / "hoist_pages.csv"


def mid_hoists(page: str) -> int:
    sj = C.OUT / page
    (_, _, w, _), lines = C.load_lines(sj.with_name(sj.stem + "_surya.json"))
    plan = A.plan_columns(lines, w) if lines else None
    if plan is None:
        return 0
    header, cols = plan
    cols = [c for c in cols if c]
    top, bot = min(c[0]["bbox"][1] for c in cols), max(c[-1]["bbox"][3] for c in cols)
    return sum(top < ln["bbox"][1] < bot for ln in header)


def main():
    rows = [r for r in csv.DictReader(C.CSV_PATH.open(encoding="utf-8")) if int(r["n_hoisted"])]
    with ProcessPoolExecutor(3) as ex:
        mids = list(ex.map(mid_hoists, [r["page"] for r in rows], chunksize=20))
    assert all(0 <= m <= int(r["n_hoisted"]) for r, m in zip(rows, mids))
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["page", "branch", "n_hoisted", "n_mid"])
        w.writerows((r["page"], r["branch"], r["n_hoisted"], m) for r, m in zip(rows, mids))
    hit = [(r, m) for r, m in zip(rows, mids) if m]
    print(f"{len(rows)} census pages hoist a line; {len(hit)} hoist a mid-page line "
          f"({sum(m for _, m in hit)} lines). By census branch:")
    for b, n in Counter(r["branch"] for r, _ in hit).most_common():
        print(f"  {b:13s}{n:6d}")
    past = [(r, m) for r, m in hit if r["branch"] != "guard1"]
    print(f"2026-09-22 evidence, for scale: 1,676 pages past Guard 1 (7,346 mid-page lines) + 997 Guard 1 "
          f"pages = 2,673; here {len(past)} ({sum(m for _, m in past)} lines) + {len(hit) - len(past)} = {len(hit)}.")
    print(f"-> output/_phase0/{OUT.name}")


if __name__ == "__main__":
    main()
