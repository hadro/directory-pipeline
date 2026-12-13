#!/usr/bin/env python3
"""What "Tulsa street pages: 22.1% wrong" measured: three readings, on the same 150 pages.

Tulsa street pages are the pages of tulsa_1921 whose entries carry a street_name field:
the street-directory section, 150 pages, 21,902 entries, no page mixed (the set PR #15
and the Indra README's "21,902 entries ... (150 pages)" name). The README's 22.1% sits
beside configurations it ran on the width-aware floor with the fixed binder, and calls
it "today". This scores, per entry, with entry_placement.py's judge:

  disk_fixed    the aligned JSON on disk, re-bound with today's binder (PR #15)
  surya_15px    Surya re-aligned in memory with the pre-PR #14 height-only 15 px floor
                (the "surya" configuration of the 2026-11-17 result files), today's binder
  surya_width   Surya with the shipped width-aware floor (the budget's "surya")

and prints wrong as a share of placed entries and of all entries. The published boxes
(each entry's own canvas_fragment) come from error_budget.py's CSV, not from here.
Blind spots: entry_placement.py's (lenient tall and partial bands; the reading layer is
Surya's and Indra's lines).

    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/budget/street_definitions.py \\
        > docs/evidence/2026-12-07-phase0-baseline/budget/street_definitions.out
"""
from __future__ import annotations

import json
import multiprocessing
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "docs" / "evidence" / "2026-11-17-indra-lines"))
from common import read_gemini  # noqa: E402
from compare_detectors import eligible_pages  # noqa: E402
from entry_placement import SHIPPED_FLOOR, aligned_on_disk, band, detector_boxes, printed_share  # noqa: E402

sys.path.insert(0, str(REPO))
import pipeline.align_ocr as A  # noqa: E402
from utils.entry_binding import bind_entries, identity_tokens  # noqa: E402

VOL = REPO / "output" / "tulsa_1921"
MIRROR = REPO / "output" / "_indra_lines_2048_nosplit" / "tulsa_1921"
CONFIGS = ("disk_fixed", "surya_15px", "surya_width")
_shipped = A.filter_short_lines


def height_only(lines, min_height=None):
    """filter_short_lines before PR #14: max(15 px, 35% of the median height)."""
    if not lines or min_height is not None:
        return _shipped(lines, min_height)
    hs = sorted(ln["bbox"][3] - ln["bbox"][1] for ln in lines)
    floor = max(A._MIN_LINE_HEIGHT, round(statistics.median(hs) * 0.35))
    return [ln for ln in lines if ln["bbox"][3] - ln["bbox"][1] >= floor]


def street_entries(surya: Path):
    stem = surya.name[: -len("_surya.json")]
    ents = sorted(surya.parent.glob(f"{stem}_*_entries.json"))
    if not ents:
        return None, []
    e = json.loads(ents[0].read_text(encoding="utf-8")).get("entries", [])
    return ents[0], e if any("street_name" in x for x in e) else []


def score(job):
    key, surya, gem, entries = job
    entries = [e for e in entries if identity_tokens(e)]
    gl, ads = read_gemini(gem)
    img = surya.parent / (surya.name[: -len("_surya.json")] + ".jpg")
    page_bbox, s_read, _ = A.parse_surya(surya, min_confidence=0.0)
    indra = MIRROR / surya.name
    _, i_read, _ = A.parse_surya(indra, min_confidence=0.0)
    width = page_bbox[2]
    disk = aligned_on_disk(img, entries)
    binds = bind_entries(entries, disk, canvas_width=width)
    boxes = {"disk_fixed": [disk[b.line_index]["bbox"] if b.line_index is not None else None for b in binds]}
    A.filter_short_lines = height_only
    boxes["surya_15px"] = detector_boxes(surya, gl, ads, entries, width, SHIPPED_FLOOR)[0]
    A.filter_short_lines = _shipped
    boxes["surya_width"] = detector_boxes(surya, gl, ads, entries, width, SHIPPED_FLOOR)[0]
    return {c: Counter(band(None if b is None else printed_share(e, b, (s_read, i_read)))
                       for e, b in zip(entries, boxes[c])) for c in CONFIGS}


def main():
    jobs = []
    for key, surya, indra, gem in eligible_pages(VOL, MIRROR, None):
        _, ents = street_entries(surya)
        if ents:
            jobs.append((key, surya, gem, ents))
    assert len(jobs) == 150, f"expected the 150 street pages, found {len(jobs)}"
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("fork")) as pool:
        res = list(pool.map(score, jobs, chunksize=2))
    n = sum(sum(r["disk_fixed"].values()) for r in res)
    assert n == 21902, n
    print(f"{len(jobs)} Tulsa 1921 street pages, {n} entries.")
    print(f"{'':13s}{'unplaced':>9s}{'wrong':>7s}{'weak':>6s}{'wrong/placed':>14s}{'wrong/all':>11s}")
    for c in CONFIGS:
        t = Counter()
        for r in res:
            t.update(r[c])
        assert sum(t.values()) == n
        placed = n - t["unplaced"]
        print(f"{c:13s}{t['unplaced']:9d}{t['wrong']:7d}{t['weak']:6d}"
              f"{t['wrong'] / placed * 100:13.1f}%{t['wrong'] / n * 100:10.1f}%")


if __name__ == "__main__":
    main()
