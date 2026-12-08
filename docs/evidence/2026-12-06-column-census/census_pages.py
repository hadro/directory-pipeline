#!/usr/bin/env python3
"""The column census, one row per page: which plan_columns() branch each page takes.

Measures, for every *_surya.json under the collections utils.collections.eval_collections
keeps (one page set, no line-count floor, nothing dropped): the branch the aligner's
column path ends in, the gutters column_breaks() finds, the same detector on a profile of
narrow lines only, whether _legacy_reading_order would read the page column-major, how
many lines plan_columns() hoists, and how many Surya boxes are tall. Writes
output/_phase0/census_pages.csv, then prints the roadmap §2.1-2.2 tables from that CSV.

Branches, in the order the aligner reaches them (a page gets the first that applies):
  no_gemini     align_image() reports "missing": no {stem}_{slug}.txt for the volume's model
  no_lines      no Surya lines left after the confidence, short-line and margin filters
  no_gutter     column_breaks() finds no interior valley
  plan_none     column_breaks() found a gutter but plan_columns() returns None
  gemini_empty  a plan exists but the .txt has no content lines (whole-page path)
  guard1        hoisted header group > _PARTITION_MAX_HEADER_FRAC of the planned lines
  guard2        planned Surya lines : Gemini lines >= _PARTITION_MAX_MERGE_RATIO
  locate_fail   _locate_column_start() cannot place a column in the Gemini sequence
  span_fail     a column's Gemini span is outside _PARTITION_SPAN_LO..HI of its Surya lines
  ran           the column path completes; ncols is its column count

Which Gemini text: the one align_ocr.py would read when pointed at the volume directory,
i.e. get_ocr_model(volume) from pipeline_state.json, else
discover_ocr_slug(volume, require_txt=True) (the commonest model among aligned JSONs whose
.txt still exists). Today that gives each page the text its *_aligned.json was built from.

What is called and what is replicated. Every geometric and text test calls the aligner's
own functions (parse_surya, _expand_multiline_surya_lines, filter_short_lines,
filter_margin_lines, column_breaks, plan_columns, _locate_column_start, _normalize) and
its own constants. Two code paths are replicated because they are inline: the line
loading and Gemini parsing of align_image() (pipeline/align_ocr.py ~1460-1504), and the
guard sequence of build_aligned_lines() (~1041-1083). validate_census.py checks both
against the real align_image() in memory. x1gap_column_major runs _legacy_reading_order's
own source, exec'd with its column-major return marked (asserted, so a rewrite of that
function fails loudly here instead of drifting).

Blind spots. The census is not placement. "ran" is an upper bound on pages that ship
per-column: _alignment_cost() then picks whole-page or per-column, and that pick is not
replicated (validate_census.py reports it on its sample). n_gutters_narrow keeps narrowprof.py's definition (lines < 35% of page width, >= 10 of
them); gutters_crossed keeps midpoint.py's (a body line < 30% of page width with
x1 < gutter < x2). n_lines, median_line_h and n_tall_boxes are over the filtered lines
the aligner sees.

    ./.venv/bin/python docs/evidence/2026-12-06-column-census/census_pages.py \\
        > docs/evidence/2026-12-06-column-census/census_pages.out
    ./.venv/bin/python docs/evidence/2026-12-06-column-census/census_pages.py --report   # CSV only

About 30 seconds with 4 workers on 10,515 pages.
"""
import csv
import inspect
import re
import statistics
import sys
import textwrap
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import pipeline.align_ocr as A  # noqa: E402
from pipeline.state import get_ocr_model  # noqa: E402
from utils.collections import eval_collections, summarize_exclusions  # noqa: E402
from utils.column_utils import column_breaks  # noqa: E402
from utils.models import discover_ocr_slug, model_slug  # noqa: E402

OUT = ROOT / "output"
CSV_PATH = OUT / "_phase0" / "census_pages.csv"
FIELDS = ["page", "collection", "volume", "n_lines", "page_w", "page_h", "median_line_h",
          "branch", "ncols", "n_gutters_midpoint", "gutter_xs", "n_gutters_narrow",
          "x1gap_column_major", "gutters_crossed", "n_hoisted", "n_tall_boxes"]
BRANCHES = ["ran", "guard1", "guard2", "locate_fail", "span_fail", "no_gutter",
            "gemini_empty", "plan_none", "no_lines", "no_gemini"]
NARROW_PROFILE = 0.35   # narrowprof.py
NARROW_BODY = 0.30      # midpoint.py
TALL = 2.0
WORKERS = 4

# _legacy_reading_order, verbatim, except that it says which return it took.
_src = textwrap.dedent(inspect.getsource(A._legacy_reading_order))
_src = (_src.replace("def _legacy_reading_order(", "def _legacy_column_major(")
        .replace("return [ln for col in cols for ln in col]", "return True")
        .replace("return lines\n", "return False\n")
        .replace("    return sorted(\n        lines,", "    return False and sorted(\n        lines,"))
assert _src.count("return True") == 1 and _src.count("return False") == 2, "source drifted"
_ns = {"_READING_ORDER_BAND": A._READING_ORDER_BAND}
exec(_src, _ns)  # noqa: S102
legacy_column_major = _ns["_legacy_column_major"]


@lru_cache(maxsize=None)
def volume_slug(vol: Path) -> "str | None":
    model = get_ocr_model(vol) or discover_ocr_slug(vol, require_txt=True)
    return model_slug(model) if model else None


def load_lines(sj: Path):
    """align_image() ~1460-1469: parse, split multi-line boxes, then the two filters."""
    page_bbox, lines, _ = A.parse_surya(sj)
    lines = A._expand_multiline_surya_lines(lines)
    lines = A.filter_short_lines(lines)
    lines = A.filter_margin_lines(lines, page_bbox[2])
    return page_bbox, lines


def gemini_lines(txt: Path) -> "list[str] | None":
    """align_image() ~1491-1504: content lines, delimiter markers dropped."""
    if not txt.exists():
        return None
    return [ln.strip() for ln in txt.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not re.match(r"^=== .+ ===$", ln.strip())]


def branch(lines, page_w, gem, breaks):
    """build_aligned_lines() ~1041-1083, in its order. Returns (branch, plan)."""
    if gem is None:
        return "no_gemini", None
    if not lines:
        return "no_lines", None
    if not breaks:
        return "no_gutter", None
    plan = A.plan_columns(lines, page_w)
    if plan is None:
        return "plan_none", None
    if not gem:
        return "gemini_empty", plan
    header, cols = plan
    n_s, n_g = len(header) + sum(map(len, cols)), len(gem)
    if len(header) / n_s > A._PARTITION_MAX_HEADER_FRAC:
        return "guard1", plan
    if n_s / n_g >= A._PARTITION_MAX_MERGE_RATIO:
        return "guard2", plan
    norms = [A._normalize(g) for g in gem]
    cuts, prev = [], 0
    for j, col in enumerate(cols):
        if j == 0:
            cut = A._locate_column_start(col, norms, 0, n_g) if header else 0
        else:
            cut = A._locate_column_start(col, norms, prev + 1, n_g)
        if cut is None or cut < prev:
            return "locate_fail", plan
        cuts.append(cut)
        prev = cut
    bounds = [0] + cuts + [n_g]
    for col, (a, b) in zip(cols, list(zip(bounds, bounds[1:]))[1:]):
        if col and (b - a == 0 or not
                    (A._PARTITION_SPAN_LO <= (b - a) / len(col) <= A._PARTITION_SPAN_HI)):
            return "span_fail", plan
    return "ran", plan


def census_page(sj_str: str) -> dict:
    sj = Path(sj_str)
    stem = sj.name[: -len("_surya.json")]
    image = sj.with_name(stem + ".jpg")
    rel = image.relative_to(OUT)
    slug = volume_slug(sj.parent)
    gem = gemini_lines(sj.with_name(f"{stem}_{slug}.txt")) if slug else None
    (_, _, w, h), lines = load_lines(sj)
    breaks = column_breaks(lines, w) if lines else []
    br, plan = branch(lines, w, gem, breaks)

    width = lambda ln: ln["bbox"][2] - ln["bbox"][0]  # noqa: E731
    heights = [ln["bbox"][3] - ln["bbox"][1] for ln in lines]
    med_h = statistics.median(heights) if heights else 0
    narrow = [ln for ln in lines if width(ln) < NARROW_PROFILE * w]
    body = [ln for ln in lines if width(ln) < NARROW_BODY * w]
    return {
        "page": rel.as_posix(), "collection": rel.parts[0], "volume": rel.parent.as_posix(),
        "n_lines": len(lines), "page_w": w, "page_h": h, "median_line_h": round(float(med_h), 1),
        "branch": br, "ncols": len(plan[1]) if br == "ran" else 1,
        "n_gutters_midpoint": len(breaks), "gutter_xs": ";".join(f"{b:g}" for b in breaks),
        "n_gutters_narrow": len(column_breaks(narrow, w)) if len(narrow) >= 10 else 0,
        "x1gap_column_major": int(bool(lines) and legacy_column_major(lines, w)),
        "gutters_crossed": sum(any(ln["bbox"][0] < b < ln["bbox"][2] for ln in body)
                               for b in breaks),
        "n_hoisted": len(plan[0]) if plan else 0,
        "n_tall_boxes": sum(hh > TALL * med_h for hh in heights),
    }


def run_census() -> None:
    kept, dropped = eval_collections(OUT)
    print(summarize_exclusions(dropped), file=sys.stderr)
    files = sorted(str(f) for c in kept for f in c.rglob("*_surya.json"))
    print(f"{len(files)} *_surya.json under {len(kept)} kept collections", file=sys.stderr)
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(census_page, files, chunksize=20))
    CSV_PATH.parent.mkdir(exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, FIELDS)
        wr.writeheader()
        wr.writerows(rows)


def pct(n, d):
    return f"{n:,} ({n / d:.1%})" if d else f"{n:,}"


def report() -> None:
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    for r in rows:
        for k in FIELDS:
            if k not in ("page", "collection", "volume", "branch", "gutter_xs"):
                r[k] = float(r[k])
    N = len(rows)
    tot = Counter(r["branch"] for r in rows)
    assert sum(tot.values()) == N and set(tot) <= set(BRANCHES), tot

    print(f"# Column census, one page set: {N:,} *_surya.json pages "
          f"({len({r['collection'] for r in rows})} collections, eval_collections)\n")
    print("## §2.1 Branch counts (denominator: all pages)")
    for b in BRANCHES:
        print(f"  {b:13} {pct(tot[b], N)}")
    nc = Counter(int(r["ncols"]) for r in rows if r["branch"] == "ran")
    print("  ran by column count:", ", ".join(f"{k}-col {v}" for k, v in sorted(nc.items())))
    gt25 = [r for r in rows if r["n_lines"] >= 25]
    t25 = Counter(r["branch"] for r in gt25)
    print(f"\n  pages with >= 25 filtered lines: {len(gt25):,}; their branches: "
          + ", ".join(f"{b} {t25[b]}" for b in BRANCHES))

    print("\n## §2.1 By collection, >= 50 pages (denominator: the collection's pages)")
    short = ["ran", "guard1", "guard2", "locate_fail", "span_fail", "no_gutter",
             "plan_none", "gemini_empty", "no_lines", "no_gemini"]
    hdr = ["ran", "G1", "G2", "locate", "span", "none", "planN", "gemE", "noLn", "noGem"]
    print(f"  {'collection':45} {'pages':>5} " + " ".join(f"{h:>6}" for h in hdr))
    by = defaultdict(Counter)
    for r in rows:
        by[r["collection"]][r["branch"]] += 1
    for coll, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        if n >= 50:
            print(f"  {coll[:45]:45} {n:5} " + " ".join(f"{c[b]:6}" for b in short))

    def gutter_block(label, sub):
        pages = [r for r in sub if r["n_gutters_midpoint"]]
        g = sum(r["n_gutters_midpoint"] for r in pages)
        x = sum(r["gutters_crossed"] for r in pages)
        print(f"  {label}: {len(pages):,} pages with a midpoint gutter, {g:,.0f} gutters; "
              f"crossed by >= 1 narrow (< 30% W) body line: {pct(int(x), g)}")

    print("\n## §2.2 Midpoint gutters crossed by a narrow body line (denominator: gutters)")
    gutter_block("all pages", rows)
    gutter_block("pages >= 25 lines", gt25)

    def narrow_block(label, sub):
        gained = [r for r in sub if not r["n_gutters_midpoint"] and r["n_gutters_narrow"]]
        lost = [r for r in sub if r["n_gutters_midpoint"] and not r["n_gutters_narrow"]]
        print(f"  {label} (denominator {len(sub):,} pages): narrow profile finds a gutter "
              f"where the full one found none on {pct(len(gained), len(sub))}; "
              f"loses one on {pct(len(lost), len(sub))}")
        gc = Counter(r["collection"] for r in gained)
        print("    gained, top collections:", ", ".join(f"{k} +{v}" for k, v in gc.most_common(5)))

    print("\n## §2.2 Narrow-line profile (< 35% W, >= 10 such lines) vs the full profile")
    narrow_block("all pages with lines", [r for r in rows if r["n_lines"]])
    narrow_block("pages >= 25 lines", gt25)

    print("\n## §2.2 No-gutter pages that _legacy_reading_order reads column-major")
    for label, sub in (("all pages with lines", [r for r in rows if r["n_lines"]]),
                       ("pages >= 25 lines", gt25)):
        ng = [r for r in sub if not r["n_gutters_midpoint"]]
        cm = [r for r in ng if r["x1gap_column_major"]]
        print(f"  {label}: {pct(len(cm), len(ng))} of {len(ng):,} no-gutter pages")
        for coll in ("tulsa_1921", "tulsa_1922", "green_books_and_related"):
            n = [r for r in ng if r["collection"] == coll]
            print(f"    {coll}: {sum(r['x1gap_column_major'] for r in n):.0f} of {len(n)}")


if __name__ == "__main__":
    if "--report" not in sys.argv:
        run_census()
    report()
