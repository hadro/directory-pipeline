#!/usr/bin/env python3
"""Frozen no-gold alignment fixture built to see the gutter-hoist fix (docs/plans/gutter-hoist-fix.md).

Measures: for ~200 fixed pages, the box-vs-Surya disagreement share (share of bound lines
whose Gemini text has head similarity < 0.5 with Surya's own reading of the box) for three
alignments: disk (the *_aligned.json on disk), whole (whole-page) and shipped
(build_aligned_lines, live code, in memory). Buckets: clean <= 20%, borderline, failing > 50%.
Scoring is imported from 2026-10-17-column-alignment-panel/, not copied.

Strata: "mid" = pages with at least one mid-page hoisted header line (a header line whose top
sits inside the column body), the set 2026-09-22-gutter-hoist/hoist_harm.py counts, found here
by the same test applied lazily to a seeded shuffle of census pages (same filters as that
script; parse_surya min_confidence 0.35 as placement_panel.prepare uses). Mid pages are split
half "g1" (header share > _PARTITION_MAX_HEADER_FRAC, Guard 1 reverts them today) and half
"cols" (column path runs today). Other strata are census branches minus mid pages.

Blind spots: self-referential (weak Surya text on a box reads as failure; the judge never
sees the image); not placement truth. Small strata: single-page moves are noise.
EVIDENCE SCRIPT, NOT A CI TEST: it needs the gitignored output/ and the census CSV. A CI
version would need a committed mini-corpus (page jpg-less: surya json + gemini txt) of the
frozen pages, with the census CSV dropped (strata are stored in fixture.json).

Move rule: a page moves when its bucket changes or its share shifts by > 0.05. Check exits
non-zero when, in the shipped column, more pages got worse than better.

Freeze in chunks (each < 10 min), then merge:
    fixture.py --freeze --only STRATUM     # writes parts/STRATUM.json; STRATUM from --list
    fixture.py --merge                     # parts/ -> fixture.json
    fixture.py                             # check (run in the background, ~12 min)
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "2026-10-17-column-alignment-panel"))
from box_vs_surya import bucket, disagreement  # noqa: E402
from placement_panel import A, OUT, candidates, pick_gemini, prepare  # noqa: E402

CENSUS = OUT / "_phase0" / "census_pages.csv"
FROZEN, PARTS = HERE / "fixture.json", HERE / "parts"
SEED, SHARE_MOVE, KEYS = 20261207, 0.05, ("disk", "whole", "shipped")
ORDER = {"clean": 0, "borderline": 1, "failing": 2, "unscorable": 3}
MORT = "the_national_directory_of_morticians_nationaldirectornati"
# stratum -> (collections, pages wanted). Mid strata split half g1 / half cols.
MID = {"mid/tulsa_1921": (["tulsa_1921"], 25), "mid/tulsa_1922": (["tulsa_1922"], 25),
       "mid/green_books": (["green_books_and_related"], 55), "mid/morticians": ([MORT], 55)}
OTHER = {"guard2": 10, "locate_fail": 6, "span_fail": 6, "no_gutter": 12, "ran": 8}  # Tulsa+GB+Morticians pooled
COLLS = ["tulsa_1921", "tulsa_1922", "green_books_and_related", MORT]


def score(page):
    """-> (is_mid, is_g1, {disk/whole/shipped}) or None."""
    img = OUT / page
    gem = pick_gemini(img)
    aligned = img.parent / f"{gem.stem}_aligned.json" if gem else None
    if not (gem and aligned.exists()):
        return None
    disk = json.loads(aligned.read_text(encoding="utf-8")).get("lines", [])
    lines, ordered, groups, fallback, gl, ads, _ = prepare(img, gem)
    if len(gl) < 5:
        return None
    mid = g1 = False
    if groups:
        header, cols = groups[0], groups[1:]
        tops = [c[0]["bbox"][1] for c in cols if c]
        if tops:
            top, bot = min(tops), max(c[-1]["bbox"][3] for c in cols if c)
            mid = any(top < ln["bbox"][1] < bot for ln in header)
            g1 = len(header) / len(lines) > A._PARTITION_MAX_HEADER_FRAC
    import json as _j
    raw = _j.loads((img.parent / f"{img.stem}_surya.json").read_text(encoding="utf-8")).get("lines", [])
    surya_at = {tuple(ln["bbox"]): ln.get("text", "") for ln in raw if ln.get("bbox")}
    surya_at.update({tuple(ln["bbox"]): ln.get("text", "") for ln in lines})
    res, _ = candidates(ordered, groups, fallback, gl, ads)
    out = {}
    for key, ls in (("disk", disk), ("whole", res["whole"][0]), ("shipped", res["shipped"][0])):
        d, n = disagreement(ls, surya_at)
        if d is None:
            return None
        out[key] = {"share": round(d, 4), "lines": n, "bucket": bucket(d)}
    return mid, g1, out


def strata():
    return list(MID) + ["other"]


def pool(rows, colls, branches=None):
    p = sorted(r["page"] for r in rows if r["collection"] in colls and (branches is None or r["branch"] in branches))
    random.Random(f"{SEED}{colls}{branches}").shuffle(p)
    return p


def freeze(only):
    rows = list(csv.DictReader(CENSUS.open()))
    picked = []

    def safe(page):
        try:
            return score(page)
        except Exception:  # noqa: BLE001 - unreadable page is not a sample
            return None

    if only.startswith("mid/"):
        colls, want = MID[only]
        need = {True: want // 2 + want % 2, False: want // 2}  # g1 / cols
        for page in pool(rows, colls):
            if not any(need.values()):
                break
            s = safe(page)
            if s and s[0] and need[s[1]] > 0:
                need[s[1]] -= 1
                picked.append(dict(page=page, collection=colls[0], stratum=only, sub="g1" if s[1] else "cols", **s[2]))
        print(f"{only}: {len(picked)}/{want} (unfilled g1/cols: {need[True]}/{need[False]})")
    else:
        for branch, want in OTHER.items():
            got, per = 0, [want // 4 + (i < want % 4) for i in range(4)]
            for coll, w in zip(COLLS, per):
                n = 0
                for page in pool(rows, [coll], [branch]):
                    if n >= w:
                        break
                    s = safe(page)
                    if s and not s[0]:
                        picked.append(dict(page=page, collection=coll, stratum=f"other/{branch}", sub="", **s[2]))
                        n += 1
                got += n
            print(f"other/{branch}: {got}/{want}", flush=True)
    PARTS.mkdir(exist_ok=True)
    (PARTS / (only.replace("/", "_") + ".json")).write_text(json.dumps(picked, indent=1) + "\n", encoding="utf-8")


def merge():
    allp = [p for f in sorted(PARTS.glob("*.json")) for p in json.loads(f.read_text(encoding="utf-8"))]
    assert len({p["page"] for p in allp}) == len(allp), "duplicate page"
    FROZEN.write_text(json.dumps(allp, indent=1) + "\n", encoding="utf-8")
    for f in PARTS.glob("*.json"):
        f.unlink()
    PARTS.rmdir()
    print(f"merged {len(allp)} pages -> fixture.json")
    t = defaultdict(lambda: [Counter() for _ in KEYS])
    for p in allp:
        for i, k in enumerate(KEYS):
            t[p["stratum"]][i][p[k]["bucket"]] += 1
    for st, cs in sorted(t.items()):
        print(f"| {st} | {sum(cs[0].values())} | " + " | ".join(
            " / ".join(str(c[b]) for b in ("clean", "borderline", "failing")) for c in cs) + " |")


def moved(old, new):
    nb = new["bucket"] if new else "unscorable"
    return nb, nb != old["bucket"] or (new and abs(new["share"] - old["share"]) > SHARE_MOVE)


def direction(old, new):
    if not new:
        return -1
    if new["bucket"] != old["bucket"]:
        return 1 if ORDER[new["bucket"]] < ORDER[old["bucket"]] else -1
    return 1 if new["share"] < old["share"] - SHARE_MOVE else -1 if new["share"] > old["share"] + SHARE_MOVE else 0


def check():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    trans, mv, net = defaultdict(Counter), [], {k: Counter() for k in KEYS}
    for f in frozen:
        r = None
        try:
            r = score(f["page"])
        except Exception:  # noqa: BLE001
            pass
        s = r[2] if r else {}
        for k in KEYS:
            nb, m = moved(f[k], s.get(k))
            trans[(f["stratum"], k)][(f[k]["bucket"], nb)] += 1
            d = direction(f[k], s.get(k))
            net[k][d] += 1
            if m:
                mv.append((f["page"], f["stratum"], k, f[k]["share"], s[k]["share"] if k in s else None, nb))
    print(f"{len(frozen)} frozen pages\n")
    for (st, k), t in sorted(trans.items()):
        print(f"{st:18s} {k:8s} " + ", ".join(f"{a}->{b} {v}" for (a, b), v in sorted(t.items())))
    print(f"\npages that moved (bucket change or share shift > {SHARE_MOVE}): {len(mv)}")
    for m in mv:
        print("  ", *m)
    better, worse = net["shipped"][1], net["shipped"][-1]
    print(f"\nshipped: better {better}, worse {worse}")
    sys.exit(1 if worse > better else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--only", choices=strata())
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(strata()))
    elif a.merge:
        merge()
    elif a.freeze:
        assert a.only, "--freeze needs --only STRATUM"
        freeze(a.only)
    else:
        check()
