#!/usr/bin/env python3
"""Score today's gutter detectors against the Phase 0 column labels (roadmap §6 item 1).

Input: labels.json exported by label.html. Per stratum, over labelled pages that are not
spreads or skips, it reports:
  ncols mid     share where column_breaks() on the aligner's lines gives gutters + 1 == label
  ncols narrow  the same for the narrow-line profile (lines < 35% of page width, >= 10 of them)
  mid in label  share of today's midpoint gutters lying inside a labelled gutter interval
  false gutter  share of pages labelled 1 column where column_breaks() finds >= 1 gutter
  missed        share of labelled gutters containing no midpoint gutter
Label x is in image pixels; it is scaled to the Surya page width before comparing.
Prints counts and page ids only.

Blind spots: a labelled interval is wide, so "inside" is generous; one gutter in the wrong
place among right ones still counts as inside if it lands in any interval; strata are
chosen where today's detector fails, so do not read overall rates from them.

    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/labels/score_labels.py \\
        docs/evidence/2026-12-07-phase0-baseline/labels/labels.json
    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/labels/score_labels.py --self-test
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
NARROW = 0.35


def detect(surya_json):
    """(midpoint gutters, narrow-profile gutters, page width) as the aligner and census see them."""
    import pipeline.align_ocr as A
    from utils.column_utils import column_breaks
    page_bbox, lines, _ = A.parse_surya(surya_json)
    lines = A.filter_margin_lines(A.filter_short_lines(A._expand_multiline_surya_lines(lines)), page_bbox[2])
    w = page_bbox[2]
    narrow = [ln for ln in lines if ln["bbox"][2] - ln["bbox"][0] < NARROW * w]
    return (column_breaks(lines, w) if lines else [],
            column_breaks(narrow, w) if len(narrow) >= 10 else [], w)


def score_page(lab, mid, nar, w):
    """Per-page facts from one label and the detectors' gutters (x in page-width pixels)."""
    k = w / lab["w"]
    ivs = [(a * k, b * k) for a, b in lab.get("gutters", [])]
    return {"ncols": lab["ncols"],
            "mid_ok": len(mid) + 1 == lab["ncols"], "nar_ok": len(nar) + 1 == lab["ncols"],
            "mid_in": sum(any(a <= g <= b for a, b in ivs) for g in mid), "mid_n": len(mid),
            "missed": sum(not any(a <= g <= b for g in mid) for a, b in ivs), "lab_n": len(ivs)}


def report(rows):
    by = defaultdict(list)
    for s, r in rows:
        by[s].append(r); by["ALL"].append(r)
    pct = lambda n, d: f"{n}/{d} = {100*n/d:.0f}%" if d else "n/a"  # noqa: E731
    for s, rs in sorted(by.items()):
        one = [r for r in rs if r["ncols"] == 1]
        print(f"{s} ({len(rs)} pages)")
        print("  ncols mid    ", pct(sum(r["mid_ok"] for r in rs), len(rs)))
        print("  ncols narrow ", pct(sum(r["nar_ok"] for r in rs), len(rs)))
        print("  mid in label ", pct(sum(r["mid_in"] for r in rs), sum(r["mid_n"] for r in rs)), "(of midpoint gutters)")
        print("  false gutter ", pct(sum(r["mid_n"] > 0 for r in one), len(one)), "(of pages labelled 1 column)")
        print("  missed       ", pct(sum(r["missed"] for r in rs), sum(r["lab_n"] for r in rs)), "(of labelled gutters)")


def score(labels_json, detector=detect):
    data = json.loads(Path(labels_json).read_text())
    rows, skipped = [], defaultdict(int)
    for p in data["pages"]:
        if p.get("skip") or p.get("spread"):
            skipped["skip/spread"] += 1; continue
        if not p.get("ncols"):
            skipped["unlabelled"] += 1; continue
        sj = (HERE / p["image"]).resolve()
        mid, nar, w = detector(sj.with_name(sj.stem + "_surya.json"))
        rows.append((p["stratum"], score_page(p, mid, nar, w)))
    print("skipped:", dict(skipped))
    report(rows)
    return rows


def self_test():
    import tempfile
    # Two columns, gutter labelled 480-520 on an image 1000 px wide; page width 2000.
    lab = {"ncols": 2, "w": 1000, "gutters": [[480, 520]]}
    r = score_page(lab, [1000.0], [], 2000)
    assert r["mid_ok"] and not r["nar_ok"] and r["mid_in"] == 1 and r["missed"] == 0, r
    r = score_page(lab, [], [1000.0], 2000)
    assert not r["mid_ok"] and r["nar_ok"] and r["missed"] == 1, r
    r = score_page({"ncols": 1, "w": 1000, "gutters": []}, [700.0], [], 2000)
    assert r["mid_n"] == 1 and r["mid_in"] == 0 and r["ncols"] == 1, r
    fake = {"p1": ([1000.0], [], 2000), "p2": ([300.0], [], 2000), "p3": ([], [], 2000)}
    pages = [{"id": "p1", "stratum": "a", "image": "x/p1.jpg", **lab},
             {"id": "p2", "stratum": "a", "image": "x/p2.jpg", "ncols": 1, "w": 1000, "gutters": []},
             {"id": "p3", "stratum": "b", "image": "x/p3.jpg", "ncols": 1, "w": 1000, "gutters": []},
             {"id": "p4", "stratum": "b", "image": "x/p4.jpg", "spread": True},
             {"id": "p5", "stratum": "b", "image": "x/p5.jpg"}]
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "labels.json"; f.write_text(json.dumps({"pages": pages}))
        rows = score(f, lambda sj: fake[sj.stem.replace("_surya", "")])
    assert len(rows) == 3 and [r["mid_ok"] for _, r in rows] == [True, False, True], rows
    print("self-test ok")


if __name__ == "__main__":
    self_test() if sys.argv[1:] == ["--self-test"] else score(sys.argv[1])
