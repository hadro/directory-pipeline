"""Per-volume wrong boxes for two entry_placement.py --csv runs (the "surya" configuration).

    ./.venv/bin/python docs/evidence/2026-12-08-join-rows/per_volume.py BASE.csv JOIN.csv

Shares are of placed entries, as the Phase 1 brewery bar (within 0.5 points per volume) reads them.
"""
import collections
import csv
import sys

BANDS = ("good", "partial", "weak", "wrong")


def per_volume(path):
    v = collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open(path)):
        vol = r["page"].split("/")[0][-8:]
        for b in BANDS:
            v[vol][b] += int(r["surya_" + b] or 0)
    return v


def shares(c):
    placed = sum(c[b] for b in BANDS)
    return placed, 100 * c["wrong"] / placed, 100 * (c["wrong"] + c["weak"]) / placed, 100 * c["good"] / placed


base, join = per_volume(sys.argv[1]), per_volume(sys.argv[2])
print(f"{'volume':10s} {'placed':>15s} {'wrong %':>15s} {'wrong+weak %':>17s} {'good %':>13s}")
for vol in sorted(base):
    pb, wb, wwb, gb = shares(base[vol])
    pj, wj, wwj, gj = shares(join[vol])
    flag = "  outside 0.5" if max(wj - wb, wwj - wwb) > 0.5 else ""
    print(f"{vol:10s} {pb:6d} -> {pj:6d} {wb:6.2f} -> {wj:5.2f} {wwb:7.2f} -> {wwj:6.2f} {gb:5.1f} -> {gj:5.1f}{flag}")
