"""Every join row_join makes on the census's Guard 2 pages, with its geometry, and crops of a
sample for a visual check: is a joined box one printed row, or two columns' rows?

    ./.venv/bin/python docs/evidence/2026-12-08-join-rows/guard2_joins.py OUTDIR \
        [--output-root output] [--census output/_phase0/census_pages.csv]

Writes OUTDIR/joins.csv (every join), OUTDIR/sample.csv and OUTDIR/crops/*.png (the
sample: the 24 widest gaps, one per page, and 36 at random, seeded). Prints counts only.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("outdir", type=Path)
ap.add_argument("--output-root", type=Path, default=WT / "output")
ap.add_argument("--census", type=Path, default=WT / "output/_phase0/census_pages.csv")
args = ap.parse_args()
OUT, CENSUS, DEST = args.output_root, args.census, args.outdir
sys.path.insert(0, str(WT / "docs/evidence/2026-11-17-indra-lines"))
sys.path.insert(0, str(WT))
import common as C  # noqa: E402
import pipeline.align_ocr as A  # noqa: E402
from utils.row_join import join_rows  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

rows = [r for r in csv.DictReader(open(CENSUS)) if r["branch"] == "guard2" and "/logs/" not in r["page"]]
joins = []
for r in rows:
    img = OUT / r["page"]
    gem = C.pick_gemini(img)
    surya = img.with_name(img.stem + "_surya.json")
    if gem is None or not surya.exists():
        continue
    gl, _ = C.read_gemini(gem)
    page_bbox, lines, _ = A.parse_surya(surya, min_confidence=0.35)
    lines = A._expand_multiline_surya_lines(lines)
    page_w = page_bbox[2] - page_bbox[0]
    originals = {tuple(ln["bbox"]) for ln in lines}
    for out in join_rows(lines, gl):
        if tuple(out["bbox"]) in originals:
            continue
        X0, Y0, X1, Y1 = out["bbox"]
        pieces = sorted((ln for ln in lines
                         if ln["bbox"][0] >= X0 and ln["bbox"][2] <= X1
                         and min(Y1, ln["bbox"][3]) - max(Y0, ln["bbox"][1])
                         >= 0.6 * (ln["bbox"][3] - ln["bbox"][1])),
                        key=lambda ln: ln["bbox"][0])
        gaps = [b["bbox"][0] - a["bbox"][2] for a, b in zip(pieces, pieces[1:])]
        joins.append({
            "page": r["page"], "collection": r["collection"], "bbox": out["bbox"],
            "n_pieces": len(pieces), "pieces": [p["bbox"] for p in pieces],
            "max_gap_frac": round(max(gaps) / page_w, 4) if gaps else 0.0,
            "width_frac": round((X1 - X0) / page_w, 4),
        })

DEST.mkdir(parents=True, exist_ok=True)
with open(DEST / "joins.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["page", "collection", "bbox", "n_pieces", "pieces",
                                      "max_gap_frac", "width_frac"])
    w.writeheader()
    w.writerows(joins)

pages_with = len({j["page"] for j in joins})
print(f"guard2 pages {len(rows)}, pages with a join {pages_with}, joins {len(joins)}")
for t in (0.02, 0.05, 0.10, 0.20):
    print(f"  joins with a gap over {t:.0%} of page width: {sum(j['max_gap_frac'] > t for j in joins)}")
for t in (0.5, 0.7):
    print(f"  joined boxes wider than {t:.0%} of the page: {sum(j['width_frac'] > t for j in joins)}")

# The sample: the 24 widest gaps (one per page at most), plus 36 at random (seeded).
by_gap = sorted(joins, key=lambda j: -j["max_gap_frac"])
worst, seen = [], set()
for j in by_gap:
    if j["page"] not in seen:
        worst.append(j)
        seen.add(j["page"])
    if len(worst) == 24:
        break
rest = [j for j in joins if j not in worst]
random.Random(20261208).shuffle(rest)
sample = [("gap", j) for j in worst] + [("rand", j) for j in rest[:36]]

crops = DEST / "crops"
crops.mkdir(exist_ok=True)
manifest = []
for k, (why, j) in enumerate(sample):
    im = Image.open(OUT / j["page"]).convert("RGB")
    X0, Y0, X1, Y1 = j["bbox"]
    h = Y1 - Y0
    band = im.crop((0, max(0, Y0 - 3 * h), im.width, min(im.height, Y1 + 3 * h)))
    d = ImageDraw.Draw(band)
    off = max(0, Y0 - 3 * h)
    for p in j["pieces"]:
        d.rectangle((p[0], p[1] - off, p[2], p[3] - off), outline=(0, 90, 255), width=2)
    d.rectangle((X0 - 3, Y0 - off - 3, X1 + 3, Y1 - off + 3), outline=(255, 0, 0), width=3)
    if band.width > 1600:
        band = band.resize((1600, round(band.height * 1600 / band.width)))
    name = f"{k:02d}_{why}.png"
    band.save(crops / name)
    manifest.append({"crop": str(crops / name), "why": why, "page": j["page"],
                     "max_gap_frac": j["max_gap_frac"], "width_frac": j["width_frac"],
                     "n_pieces": j["n_pieces"]})
with open(DEST / "sample.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0]))
    w.writeheader()
    w.writerows(manifest)
print(f"crops written: {len(manifest)}")
