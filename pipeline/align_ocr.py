#!/usr/bin/env python3
"""Align Gemini OCR text with Surya bounding boxes using Needleman-Wunsch.

For each image that has both {stem}_{model}.txt (Gemini) and
{stem}_surya.json (Surya), produces {stem}_{model}_aligned.json with
line-level bounding boxes from Surya and corrected text from Gemini.

Reading-order correction
------------------------
OCR lines are re-sorted by detected column (left→right) then top-to-bottom
within each column before alignment.

IIIF canvas URIs and dimensions are read from manifest.json cached by
download_images.py in each item directory.

Confidence tiers
----------------
  line   — matched with line-level bboxes from Surya
  manual — user-confirmed in --review-alignment
  crop   — per-line crop OCR (no NW alignment); same aligned-JSON shape with
           "method": "linecrop" (produced by an experimental line-crop tool)

Output JSON
-----------
  {
    "image": "0001_58030238.jpg",
    "model": "gemini-3.1-flash-lite",
    "canvas_uri": "https://...",
    "canvas_width": 2048,
    "canvas_height": 3000,
    "lines": [
      {
        "bbox": [x1, y1, x2, y2],
        "canvas_fragment": "canvas_uri#xywh=x,y,w,h",
        "confidence": "line",
        "gemini_text": "corrected line text"
      }
    ],
    "unmatched_gemini": ["lines with no OCR match"]
  }

Usage
-----
    python align_ocr.py output/greenbooks --model gemini-2.0-flash
    python align_ocr.py output/greenbooks --model gemini-2.0-flash --workers 4
    python align_ocr.py output/greenbooks --model gemini-2.0-flash --force
"""

import argparse
import difflib
import functools
import json
import os
import re
import statistics
import sys
import threading
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

from utils import iiif_utils, row_join
from utils.column_utils import (
    MIN_COLUMN_COVERAGE,
    MIN_COLUMN_FRAC,
    bbox_centre,
    column_breaks,
    inversion_rate,
)
from utils.models import DEFAULT_OCR_MODEL, model_slug, discover_ocr_slug
from pipeline.state import find_state_dir, get_ocr_model, record_stage

_print_lock = threading.Lock()


# ---------------------------------------------------------------------------
# IIIF image-service helpers
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=64)
def _fetch_info_json(info_url: str) -> tuple[int, int]:
    """Fetch a IIIF info.json and return (width, height). Cached by URL.

    Cached by info_url so manifests that use a shared identifier as their
    canvas namespace (e.g. Tulsa Library 1922, where every canvas_id starts
    with the same manifest ID) only hit the network once regardless of how
    many canvases reference it.
    """
    import time as _time
    for attempt in range(2):
        try:
            with urllib.request.urlopen(info_url, timeout=15) as resp:
                info = json.loads(resp.read())
            return int(info.get("width") or 0), int(info.get("height") or 0)
        except Exception as exc:
            if attempt == 0:
                _log(f"  Warning: could not fetch {info_url} (attempt 1): {exc} — retrying")
                _time.sleep(2)
            else:
                _log(f"  Warning: could not fetch {info_url} (attempt 2): {exc} — giving up")
    return 0, 0


@functools.lru_cache(maxsize=256)
def _get_natural_dims(canvas_id: str) -> tuple[int, int]:
    """Return (width, height) of the natural image by fetching info.json.

    Parses the IIIF Image API service base from *canvas_id* (a URL of the form
    ``https://host/prefix/identifier/region/size/rotation/quality.fmt``), then
    delegates to _fetch_info_json which is cached by URL.  Returns (0, 0) on
    any error.
    """
    parts = urlparse(canvas_id)
    path_parts = parts.path.split("/")
    # IIIF Image API path: /{prefix}/{identifier}/{region}/…
    # Service base = scheme + host + first 4 path segments (index 0–3, where 0 is "")
    if len(path_parts) < 5:
        return 0, 0
    service_base = f"{parts.scheme}://{parts.netloc}" + "/".join(path_parts[:4])
    return _fetch_info_json(f"{service_base}/info.json")

# ---------------------------------------------------------------------------
# Tunable alignment parameters
# ---------------------------------------------------------------------------

# Needleman-Wunsch gap penalty (must be negative).
# -40 was calibrated on Green Book scans; lower magnitude = more gaps allowed.
_NW_GAP = -40
# Second-pass alignment uses a more permissive gap penalty to catch lines that
# the first pass left unmatched.  Only applied when ≥ _PASS2_MIN_LINES remain.
_NW_GAP_PASS2    = -20
_PASS2_MIN_LINES =  5

# Pages whose median Surya detection confidence falls below this threshold are
# flagged needs_review=True in the aligned JSON so --review-alignment can
# surface them for manual inspection.
_LOW_CONFIDENCE_PAGE_THRESHOLD = 0.5

# Pages where Surya detects significantly more lines than Gemini produced are
# flagged possible_column_merge=True.  A ratio near 2.0 is the signature of
# Gemini reading across two columns and merging each visual row into one line.
# Pages with fewer than _MERGE_MIN_LINES (e.g. ads, covers) are excluded
# because short pages have naturally noisy ratios.
# _MERGE_RATIO_MAX caps the upper end: extremely high ratios (> 5×) indicate
# a map or diagram where Surya over-detects tiny labels — not a column merge.
_MERGE_RATIO_THRESHOLD = 1.8
_MERGE_RATIO_MAX       = 5.0
_MERGE_MIN_LINES       = 10

# Anchor matching: commit Gemini↔Surya line pairs that are near-verbatim
# matches BEFORE running the global NW.  This prevents the aligner from
# consuming heading words (city names, state names, category lines) on the
# wrong Gemini lines — the failure mode where e.g. "CHERAW" entries mapped to
# CHARLESTON bounding boxes because the global NW preferred nearby wrong words
# over paying the gap cost to reach the real CHERAW Surya line.
_ANCHOR_MIN_LEN    = 3     # minimum normalised chars to consider a line as an anchor
_ANCHOR_MAX_SUFFIX = 6     # extra trailing chars allowed in prefix match
_ANCHOR_SIM_HIGH   = 0.92  # similarity threshold when prefix match doesn't apply


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, file=sys.stderr)


# ---------------------------------------------------------------------------

def parse_surya(
    path: Path, min_confidence: float = 0.35
) -> tuple[tuple[int, int, int, int], list[dict], "float | None"]:
    """
    Parse a Surya JSON file produced by run_surya_ocr.py.

    Returns (page_bbox, lines, median_confidence) where each line is:
        {'bbox': [x1, y1, x2, y2], 'text': str, 'surya_confidence': float}

    median_confidence is the median detection confidence across ALL lines on the
    page (before threshold filtering), or None if no confidence values are
    present.  Lines whose confidence is below min_confidence are excluded from
    the returned list but still contribute to the median so the page-level
    quality estimate reflects the raw scan quality.

    page_bbox is (0, 0, image_width, image_height).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    w = data.get("image_width", 0)
    h = data.get("image_height", 0)
    page_bbox = (0, 0, w, h)

    raw_lines = [ln for ln in data.get("lines", []) if ln.get("bbox")]
    # Compute page-level median confidence from ALL detected lines (pre-filter)
    # so the quality estimate is not inflated by the threshold.
    all_confs = [float(ln["confidence"]) for ln in raw_lines if "confidence" in ln]
    if all_confs:
        sorted_confs = sorted(all_confs)
        mid = len(sorted_confs) // 2
        median_conf: "float | None" = (
            sorted_confs[mid]
            if len(sorted_confs) % 2 == 1
            else (sorted_confs[mid - 1] + sorted_confs[mid]) / 2
        )
    else:
        median_conf = None

    lines = [
        {
            "bbox": ln["bbox"],
            "text": ln.get("text", ""),
            "surya_confidence": round(float(ln.get("confidence", 1.0)), 4),
        }
        for ln in raw_lines
        if ln.get("confidence", 1.0) >= min_confidence
    ]
    return page_bbox, lines, median_conf


def _expand_multiline_surya_lines(lines: list[dict]) -> list[dict]:
    """Split Surya lines whose text contains embedded newlines into individual entries.

    Surya sometimes groups a tall region of adjacent directory entries into a
    single detection with newline-separated text.  Since NW alignment is 1-to-1
    at line granularity, only one Gemini line gets a bbox while the rest become
    unmatched.  Splitting the region bbox proportionally by sub-line count gives
    each Gemini line a valid candidate to align against.
    """
    result: list[dict] = []
    for ln in lines:
        text = ln.get("text", "")
        sub_texts = [t.strip() for t in text.split("\n") if t.strip()]
        if len(sub_texts) <= 1:
            result.append(ln)
            continue
        x1, y1, x2, y2 = ln["bbox"]
        h_per = (y2 - y1) / len(sub_texts)
        conf = ln.get("surya_confidence", 1.0)
        for i, sub_text in enumerate(sub_texts):
            result.append({
                "bbox": [x1, round(y1 + i * h_per), x2, round(y1 + (i + 1) * h_per)],
                "text": sub_text,
                "surya_confidence": conf,
            })
    return result


# ---------------------------------------------------------------------------
# Reading-order correction
# ---------------------------------------------------------------------------

# Lines under this height (px) must also be wide to be kept: see filter_short_lines.
_MIN_LINE_HEIGHT = 15
# ...at least this share of the page's median line width.
_SHORT_LINE_MIN_WIDTH = 0.5


def filter_short_lines(lines: list[dict], min_height: int | None = None) -> list[dict]:
    """Remove lines too short to be text the aligner should place.

    Every line under 35% of the page's median line height goes (dot leaders,
    rules). A line under *_MIN_LINE_HEIGHT* px is kept only when it is at least
    *_SHORT_LINE_MIN_WIDTH* of the median line width. The narrow ones are
    fragments Gemini folds into a neighbouring line: header pieces ("PHY",
    "811"), wrapped tails ("bldg.", "av."). Kept, they take a Gemini line each
    and reading order drifts. The wide ones are real lines in small type, or
    lines without tall letters, which the old height-only floor dropped. On
    Tulsa 1921 that took Surya from 539 clean pages to 646, 1 page clean to
    failing; dropping the floor outright gave 662 but 7 (evidence:
    docs/evidence/2026-11-17-indra-lines/ on claude/indra-line-detector).

    With *min_height*, lines are filtered on height alone.
    """
    if not lines:
        return lines
    height = lambda ln: ln["bbox"][3] - ln["bbox"][1]  # noqa: E731
    if min_height is not None:
        return [ln for ln in lines if height(ln) >= min_height]
    relative = round(statistics.median(map(height, lines)) * 0.35)
    wide = _SHORT_LINE_MIN_WIDTH * statistics.median(ln["bbox"][2] - ln["bbox"][0] for ln in lines)
    return [ln for ln in lines
            if height(ln) >= relative
            and (height(ln) >= _MIN_LINE_HEIGHT or ln["bbox"][2] - ln["bbox"][0] >= wide)]


def filter_margin_lines(
    lines: list[dict], img_w: int, margin: float = 0.05
) -> list[dict]:
    """Drop Surya lines whose entire bbox falls within a left or right scan margin.

    Book scans often capture a sliver of the facing page at one or both edges.
    Surya correctly detects this text with high confidence, but it should not be
    aligned to the main page's Gemini output.  Lines are excluded when they start
    past the right margin boundary (x1 > img_w * (1 - margin)) or end before the
    left margin boundary (x2 < img_w * margin).  The default 5 % margin is wide
    enough to catch all facing-page bleed observed across tested volumes while
    leaving no legitimate content at risk.
    """
    if not lines or not img_w or margin <= 0:
        return lines
    left_limit  = img_w * margin
    right_limit = img_w * (1 - margin)
    return [
        ln for ln in lines
        if ln["bbox"][2] >= left_limit and ln["bbox"][0] <= right_limit
    ]


_READING_ORDER_BAND = 50  # pixels — horizontal band height for y-band sort.
# Lines within the same 50 px band are sorted left-column-first; bands are
# sorted top-to-bottom.  This keeps row pairs (y-difference ≤ ~35 px) in the
# same band while placing centred section headings (which have ≥ 80 px of
# whitespace above/below them) in their own band ahead of body content —
# preventing them from being pushed to the end of the line sequence by a pure
# column-major sort.


# A line crossing a gutter is treated as a page-spanning header (emitted ahead
# of the columns) when it is at least this fraction of page width, or when it
# sits above the top of every non-first column.  Below this, a gutter-crossing
# line is just a wide body entry — common in narrow-page city directories where
# entries wrap mid-word — and hoisting it would corrupt the sequence.
_HEADER_MIN_WIDTH_FRAC = 0.30
# Running heads ("OHIO—Continued", "BREWERS' GUIDE.") sit above the columns but
# run narrower than _HEADER_MIN_WIDTH_FRAC — typically 24–30% of page width — so
# the rule above misses them and they get sorted into a column ~50 positions
# deep, wrecking the NW alignment for the whole page.  A line qualifies as one
# only inside the page's top band and above this width, both measured against
# the page; the two together keep mid-page fragments out.
_HEADER_MIN_NARROW_WIDTH_FRAC = 0.15
_HEADER_TOP_BAND_FRAC         = 0.15


def plan_columns(
    lines: list[dict], page_width: int
) -> "tuple[list[dict], list[list[dict]]] | None":
    """
    Resolve a page into (header_lines, [column_lines, ...]) in reading order.

    Returns None when the page does not resolve into two or more substantial
    columns — callers should fall back to :func:`_legacy_reading_order`.
    """
    if not lines or page_width <= 0:
        return None
    breaks = column_breaks(lines, page_width)
    if not breaks:
        return None

    def col_index(x1: int) -> int:
        for i, b in enumerate(breaks):
            if x1 < b:
                return i
        return len(breaks)

    def spans_gutter(ln: dict) -> bool:
        return any(ln["bbox"][0] < b < ln["bbox"][2] for b in breaks)

    def _body_top(pool: list[dict]) -> int:
        tops = [
            min((ln["bbox"][1] for ln in pool if col_index(ln["bbox"][0]) == c),
                default=None)
            for c in range(1, len(breaks) + 1)
        ]
        tops = [t for t in tops if t is not None]
        return min(tops) if tops else 0

    body_top = _body_top(lines)
    # A running head is itself gutter-spanning, so when it is the topmost thing
    # in its column it sets the very body_top that would exempt it and can never
    # qualify.  Measuring body_top over non-spanning lines only breaks that
    # circularity (see _HEADER_TOP_BAND_FRAC below for the paired constraint).
    body_top_nospan = _body_top([ln for ln in lines if not spans_gutter(ln)])
    page_height = max((ln["bbox"][3] for ln in lines), default=0)

    def is_header(ln: dict) -> bool:
        x1, x2 = ln["bbox"][0], ln["bbox"][2]
        if not spans_gutter(ln):
            return False
        return (x2 - x1) >= page_width * _HEADER_MIN_WIDTH_FRAC or ln["bbox"][3] <= body_top

    def is_narrow_running_head(ln: dict) -> bool:
        """A running head too narrow for _HEADER_MIN_WIDTH_FRAC to catch.

        body_top_nospan alone is too permissive — on pages whose column content
        starts low it admits mid-page lines — so require the line to sit in the
        page's top band and still be wide enough to be a head rather than a
        stray short heading.
        """
        if is_header(ln) or not spans_gutter(ln):
            return False
        if (ln["bbox"][2] - ln["bbox"][0]) < page_width * _HEADER_MIN_NARROW_WIDTH_FRAC:
            return False
        return (ln["bbox"][3] <= body_top_nospan
                and ln["bbox"][1] <= page_height * _HEADER_TOP_BAND_FRAC)

    strict = [ln for ln in lines if is_header(ln)]
    narrow = [ln for ln in lines if is_narrow_running_head(ln)]
    # Only take the narrow hoists while the header group stays inside the guard
    # that already governs the partition downstream.  Pages whose hoist is
    # already collecting ordinary body lines (Green Book listing pages run 17%+)
    # are left exactly as they were rather than made worse.
    if narrow and (len(strict) + len(narrow)) / len(lines) > _PARTITION_MAX_HEADER_FRAC:
        narrow = []
    header = sorted(strict + narrow, key=lambda ln: ln["bbox"][1])
    header_ids = {id(ln) for ln in header}
    body = [ln for ln in lines if id(ln) not in header_ids]
    if not body:
        return None

    counts = Counter(col_index(ln["bbox"][0]) for ln in body)
    substantial = sorted(c for c, n in counts.items() if n / len(body) >= MIN_COLUMN_FRAC)
    if len(substantial) < 2:
        return None
    if sum(counts[c] for c in substantial) / len(body) < MIN_COLUMN_COVERAGE:
        return None
    columns = [
        sorted([ln for ln in body if col_index(ln["bbox"][0]) == c],
               key=lambda ln: ln["bbox"][1])
        for c in substantial
    ]
    return header, columns


def sort_by_reading_order(lines: list[dict], page_width: int) -> list[dict]:
    """
    Re-sort Surya lines into Gemini's reading order.

    Multi-column pages are resolved by :func:`plan_columns` (coverage-valley
    gutter detection plus header hoisting); everything else falls back to
    :func:`_legacy_reading_order`.
    """
    plan = plan_columns(lines, page_width)
    if plan is None:
        return _legacy_reading_order(lines, page_width)
    header, columns = plan
    return header + [ln for col in columns for ln in col]


def _legacy_reading_order(lines: list[dict], page_width: int) -> list[dict]:
    """
    Fallback reading order, used when :func:`plan_columns` cannot resolve the
    page into columns (single-column pages, ad spreads, sparse frontmatter).

    Re-sort Surya lines into correct reading order for multi-column pages.

    Default (row-major y-band sort): lines are grouped into 50 px horizontal
    bands (sorted top-to-bottom), and within each band sorted left-column-first.
    This correctly places centred page headings (e.g. state names) before
    the body-text columns they head.

    True two-column pages (column-major): when lines cluster into exactly two
    distinct columns and each column contains at least 20% of all lines, Gemini
    reads the entire left column top-to-bottom before the entire right column.
    In that case we emit left-column lines (sorted by y) followed by right-column
    lines (sorted by y) to match Gemini's reading order.

    Column breaks are detected in two stages:

    Stage 1 – consecutive x1 gap: looks for a gap > 8% of page width between
    adjacent sorted x1 values.  This handles the common case where the
    inter-column gutter is empty.  Also handles pages where a few bridge
    lines (ads, page numbers) reduce the max consecutive gap to ~8–10% of
    page width — lower than the old 10% threshold which missed these.

    Stage 2 – bimodal peak detection (fallback): when stage 1 finds no break
    or a degenerate break (< 10% of lines in the smaller "column", e.g. a
    lone page-number at extreme x1), this stage builds a histogram of x1
    values and detects two dense clusters separated by ≥ 20% of page width,
    each containing ≥ 15% of lines.  The column break is placed at the
    midpoint of the gap between the two peaks.  A bridge-sparsity guard
    (< 10% of lines in the inter-cluster zone) prevents this from running
    on pages with dense centered advertisement content that straddles both
    column margins — splitting that content across columns would confuse NW.

    Ad strip handling: Gemini marks advertisement blocks with
    ``=== ADVERTISEMENT ===`` delimiters, and those lines are excluded from
    the NW anchor set (see ``_find_anchors``).  Reordering Surya bboxes for
    ad strips is not attempted here — the thresholds needed to detect genuine
    vertical-margin strips reliably are too close to normal wrapped-line tails
    that appear in the same x zone.
    """
    if not lines or page_width <= 0:
        return lines

    x1_vals = sorted(line["bbox"][0] for line in lines)

    # Stage 1: Find column breaks via consecutive x1 gaps > 8% of page width.
    threshold = max(page_width * 0.08, 20)
    col_breaks: list[float] = []
    prev = x1_vals[0]
    for x in x1_vals[1:]:
        if x - prev > threshold:
            col_breaks.append((prev + x) / 2.0)
        prev = x

    # Stage 2: Bimodal peak detection fallback.  Runs when stage 1 found no
    # breaks, OR when its break is spurious — e.g. a page-number outlier at
    # high x1 creates a break that puts 99% of lines in one "column" and only
    # the page number in the other.  We detect this by checking whether the
    # smallest column produced by stage-1 would hold < 10% of lines.
    def _smallest_col_frac(breaks: list[float]) -> float:
        if not breaks:
            return 0.0
        hist: dict[int, int] = {}
        for ln in lines:
            ci = next(
                (j for j, b in enumerate(breaks) if ln["bbox"][0] < b), len(breaks)
            )
            hist[ci] = hist.get(ci, 0) + 1
        return min(hist.values()) / len(lines)

    if not col_breaks or _smallest_col_frac(col_breaks) < 0.10:
        _bin = max(page_width // 20, 30)  # ~5% of page width
        _hist: dict[int, int] = {}
        for _x in x1_vals:
            _b = (_x // _bin) * _bin
            _hist[_b] = _hist.get(_b, 0) + 1
        if len(_hist) >= 2:
            _sorted_peaks = sorted(_hist.items(), key=lambda t: t[1], reverse=True)
            (_p1x, _p1n), (_p2x, _p2n) = _sorted_peaks[0], _sorted_peaks[1]
            _lx, _rx = min(_p1x, _p2x), max(_p1x, _p2x)
            _gap = _rx - (_lx + _bin)
            _n = len(x1_vals)
            # Count lines in the "bridge" zone between the two peak clusters.
            # If the bridge is dense (≥ 10% of lines), applying column-major
            # sort would split the bridge content across both columns, confusing
            # NW alignment.  In that case, fall back to y-band sort instead.
            _bridge_n = sum(
                1 for _x in x1_vals if _lx + _bin <= _x < _rx
            )
            if (
                _p1n >= _n * 0.15
                and _p2n >= _n * 0.15
                and _gap >= page_width * 0.20
                and _bridge_n < _n * 0.10
            ):
                col_breaks = [(_lx + _bin + _rx) / 2.0]

    def col_index(x1: int) -> int:
        for i, boundary in enumerate(col_breaks):
            if x1 < boundary:
                return i
        return len(col_breaks)

    # N-column layout: Gemini reads column-major (entire column 0 top-to-bottom,
    # then column 1, etc.).  Detect when two or more columns each hold ≥ 10% of
    # lines and together account for ≥ 80% of lines.  The 10% per-column floor
    # (down from 20%) allows 4+ column layouts where 20% each would be impossible.
    # This tolerates spurious extra col_breaks caused by a few noise lines with
    # extreme x1 values by requiring ≥ 80% total coverage.
    if col_breaks:
        from collections import Counter as _Counter
        col_counts = _Counter(col_index(ln["bbox"][0]) for ln in lines)
        substantial = sorted(
            c for c, n in col_counts.items() if n / len(lines) >= 0.10
        )
        if len(substantial) >= 2:
            cols = [
                sorted(
                    [ln for ln in lines if col_index(ln["bbox"][0]) == c],
                    key=lambda ln: ln["bbox"][1],
                )
                for c in substantial
            ]
            if sum(len(col) for col in cols) / len(lines) >= 0.80:
                return [ln for col in cols for ln in col]

    return sorted(
        lines,
        key=lambda ln: (
            ln["bbox"][1] // _READING_ORDER_BAND,  # y-band (top → bottom)
            col_index(ln["bbox"][0]),               # column (left → right)
            ln["bbox"][1],                          # y within band
        ),
    )


# ---------------------------------------------------------------------------
# Needleman-Wunsch alignment
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _text_sim(a: str, b: str) -> int:
    """
    Integer similarity score for NW: 0..100.
    Positive = prefer alignment; negative = prefer gap (_NW_GAP = -40).
    Break-even with gap at ratio ≈ 0.4.
    """
    an = _normalize(a)
    bn = _normalize(b)
    if not an and not bn:
        return 50
    if not an or not bn:
        return -80  # strongly prefer gapping empty vs. non-empty
    ratio = difflib.SequenceMatcher(None, an, bn, autojunk=False).ratio()
    return round(ratio * 100)


def needleman_wunsch(
    seq_a: list,
    seq_b: list,
    sim_fn,
    gap: int = _NW_GAP,
) -> list[tuple[int | None, int | None]]:
    """
    Global sequence alignment via Needleman-Wunsch.

    Returns a list of (idx_a, idx_b) pairs; None in either position = gap.
    Uses a choice matrix for clean traceback without floating-point re-computation.
    """
    n, m = len(seq_a), len(seq_b)
    if n == 0 and m == 0:
        return []

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ch = [[""] * (m + 1) for _ in range(n + 1)]  # 'D'=diagonal, 'U'=up, 'L'=left

    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + gap
        ch[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + gap
        ch[0][j] = "L"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            scores = {
                "D": dp[i - 1][j - 1] + sim_fn(seq_a[i - 1], seq_b[j - 1]),
                "U": dp[i - 1][j] + gap,
                "L": dp[i][j - 1] + gap,
            }
            best = max(scores, key=scores.__getitem__)
            dp[i][j] = scores[best]
            ch[i][j] = best

    # Traceback
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        c = ch[i][j]
        if c == "D":
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif c == "U":
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


# ---------------------------------------------------------------------------
# IIIF manifest / canvas lookup
# ---------------------------------------------------------------------------

def _extract_image_id(image_name: str) -> str:
    """
    Extract the IIIF image ID from a filename.
        '0001_58030238.jpg'       → '58030238'
        '0001_58030238_left.jpg'  → '58030238'
    """
    stem = Path(image_name).stem
    for suffix in ("_left", "_right"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    parts = stem.split("_", 1)
    return parts[1] if len(parts) > 1 else stem


def load_canvas_info(
    manifest_path: Path, image_id: str
) -> tuple[str, int, int]:
    """
    Return (canvas_uri, canvas_width, canvas_height) for the canvas whose
    IIIF Image Service ID ends with image_id.
    Handles both IIIF Presentation v2 and v3.
    Returns ('', 0, 0) if not found or manifest is missing.
    """
    if not manifest_path.exists():
        return "", 0, 0
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for canvas in iiif_utils.iter_canvases(manifest):
            if canvas["image_id"] == image_id:
                return (
                    canvas["canvas_id"],
                    canvas["canvas_width"],
                    canvas["canvas_height"],
                )
    except Exception:  # noqa: BLE001
        pass
    return "", 0, 0


def _canvas_fragment(
    canvas_uri: str,
    bbox: list[int],
    img_w: int,
    img_h: int,
    canvas_w: int,
    canvas_h: int,
) -> str:
    """
    Build a IIIF xywh fragment string, scaling pixel coords to canvas space
    if the canvas and image dimensions differ.

    When called from align_image, canvas_w/canvas_h are the *natural* image
    dimensions (fetched from info.json), not the manifest canvas size.  Mirador
    maps annotation xywh directly to image pixel space, so outputting natural
    pixel coords is the correct target.

    Uses non-uniform (independent-axis) scaling — matching how Mirador/OSD
    renders a painting annotation that fills the full canvas.  For the common
    case where the pipeline download resolution equals the natural dimensions,
    sx = sy = 1 and no scaling occurs.
    """
    x1, y1, x2, y2 = bbox
    if canvas_w and img_w and (canvas_w != img_w or canvas_h != img_h):
        sx = canvas_w / img_w
        sy = canvas_h / img_h if img_h else sx
        x1 = round(x1 * sx)
        y1 = round(y1 * sy)
        x2 = round(x2 * sx)
        y2 = round(y2 * sy)
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    return f"{canvas_uri}#xywh={x1},{y1},{w},{h}"


# ---------------------------------------------------------------------------
# Word-level alignment helpers
# ---------------------------------------------------------------------------

# Legacy fallback — _build_word_aligned_lines now computes an adaptive
# tolerance (2.5× median line height, floor 50 px) instead of this constant.
_INTRA_LINE_Y_TOLERANCE = 100  # pixels


def _union_bbox(bboxes: list[list[int]]) -> list[int]:
    """Return the union bounding box of a collection of bboxes."""
    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    ]


def _y_center(bbox: list[int]) -> float:
    return (bbox[1] + bbox[3]) / 2.0


def _median(values: list[float]) -> float:
    vs = sorted(values)
    n = len(vs)
    if n % 2 == 1:
        return vs[n // 2]
    return (vs[n // 2 - 1] + vs[n // 2]) / 2.0


def _find_anchors(
    ocr_line_texts: list[str],
    gemini_lines: list[str],
    non_anchor_gem_indices: "set[int] | None" = None,
) -> list[tuple[int, int]]:
    """
    Find (ocr_line_idx, gem_line_idx) anchor pairs where a Gemini line is a
    near-verbatim match to an entire OCR line.

    City/state headings and category lines typically appear verbatim in both
    Gemini and the OCR source.  Committing those as anchors before the NW pass
    prevents the aligner from consuming them on wrong Gemini lines — the
    failure mode where, e.g., "CHERAW" entries mapped to CHARLESTON bounding
    boxes because the global NW preferred nearby wrong words over paying the gap
    cost to reach the real CHERAW OCR line at a later sequence position.

    ocr_line_texts: raw (un-normalised) text strings, one per OCR line.
    non_anchor_gem_indices: optional set of Gemini line indices that must not
        become anchors (e.g. lines inside ``=== ADVERTISEMENT ===`` blocks).
        Those lines are still included in the NW pass — they just cannot pin
        the alignment.

    Returns pairs in monotonically increasing order on both axes.  Each
    OCR line and each Gemini line appears in at most one anchor.
    """
    tess_line_texts = [_normalize(t) for t in ocr_line_texts]
    gem_norms = [_normalize(g) for g in gemini_lines]
    _non_anchor = non_anchor_gem_indices or set()

    # Lines whose normalised text appears more than once in the Gemini sequence
    # are ambiguous anchors: we cannot tell which Gemini occurrence corresponds
    # to which Surya line, so we skip them entirely.
    from collections import Counter
    gem_counts = Counter(n for n in gem_norms if len(n) >= _ANCHOR_MIN_LEN)

    anchors: list[tuple[int, int]] = []
    used_tess: set[int] = set()
    last_tess = -1

    for gi, gnorm in enumerate(gem_norms):
        if len(gnorm) < _ANCHOR_MIN_LEN:
            continue
        if gi in _non_anchor:  # inside an advertisement block — skip
            continue
        if gem_counts[gnorm] > 1:  # repeated line — skip to avoid mis-anchoring
            continue
        best_score = -1.0
        best_ti = -1
        for ti, tnorm in enumerate(tess_line_texts):
            if ti in used_tess or ti <= last_tess:
                continue
            if len(tnorm) < _ANCHOR_MIN_LEN:
                continue
            # Strategy 1: prefix match — one string is a clean prefix of the other
            # (e.g. "SELLERSVILLE oun" → normalized "sellersvilleoun" vs "sellersville").
            # Add a tiny bonus so prefix matches always beat sim-only matches.
            short, long_ = (tnorm, gnorm) if len(tnorm) <= len(gnorm) else (gnorm, tnorm)
            if long_.startswith(short) and (len(long_) - len(short)) <= _ANCHOR_MAX_SUFFIX:
                score = 1.0 - (len(long_) - len(short)) / max(len(long_), 1) + 0.01
                if score > best_score:
                    best_score = score
                    best_ti = ti
                continue  # no need to also compute sim for prefix matches
            # Strategy 2: high similarity for minor OCR noise within the string.
            # Threshold 0.92 rejects Tourist-Home-style false positives
            # ("mrsmayestouristhome" ↔ "mrsigraysontouristhome" scores only 0.83).
            sim = difflib.SequenceMatcher(None, tnorm, gnorm, autojunk=False).ratio()
            if sim >= _ANCHOR_SIM_HIGH and sim > best_score:
                best_score = sim
                best_ti = ti
        if best_ti >= 0:
            anchors.append((best_ti, gi))
            used_tess.add(best_ti)
            last_tess = best_ti

    return anchors


# ── Column-partitioned alignment ──────────────────────────────────────────
# Needleman-Wunsch is monotonic and cannot back up, so on a multi-column page a
# single mis-committed anchor is unrecoverable for the whole rest of the page.
# Aligning each column against its own slice of the Gemini text bounds that
# blast radius to one column.  The Gemini side carries no coordinates, so its
# cut points are located by matching each column's leading lines against the
# Gemini sequence; guessing them proportionally regresses badly on pages where
# the two engines disagree about per-column line counts.
_COLUMN_LOCATE_PROBES = 4      # leading lines of a column tried as locators
_PARTITION_SPAN_LO    = 0.5    # gemini-span : surya-group size sanity band
_PARTITION_SPAN_HI    = 2.0

# Guard 1 — when the hoisted header group is more than this fraction of the
# page, the hoist is collecting ordinary body lines rather than running heads.
_PARTITION_MAX_HEADER_FRAC = 0.10
# Guard 2 — when Surya reports this many more lines than Gemini, Gemini is
# reading ACROSS the columns and merging each visual row into one line (the
# same signature as possible_column_merge, at a lower threshold).  A
# column-major partition is then the wrong shape for the Gemini side.
_PARTITION_MAX_MERGE_RATIO = 1.5


def _locate_column_start(
    column: list[dict], gem_norms: list[str], lo: int, hi: int
) -> "int | None":
    """Index in the Gemini sequence where *column* begins, or None."""
    for offset, ln in enumerate(column[:_COLUMN_LOCATE_PROBES]):
        norm = _normalize(ln["text"])
        if len(norm) < _ANCHOR_MIN_LEN:
            continue
        best_gi, best_score = None, -1.0
        for gi in range(lo, hi):
            if len(gem_norms[gi]) < _ANCHOR_MIN_LEN:
                continue
            score = _text_sim_ratio(norm, gem_norms[gi])
            if score > best_score:
                best_score, best_gi = score, gi
        if best_gi is not None and best_score >= _ANCHOR_SIM_HIGH:
            cut = best_gi - offset
            if lo <= cut < hi:
                return cut
    return None


def _text_sim_ratio(a: str, b: str) -> float:
    """Prefix-tolerant similarity, matching the rules used by _find_anchors."""
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if long_.startswith(short) and (len(long_) - len(short)) <= _ANCHOR_MAX_SUFFIX:
        return 1.0 - (len(long_) - len(short)) / max(len(long_), 1) + 0.01
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _alignment_cost(lines: list[dict], unmatched: list[str]) -> float:
    """Cost of a candidate alignment: unboxed lines plus lines out of reading order.

    Selecting on unboxed count alone is not safe, and picks the wrong candidate
    on a real slice of this corpus. Whole-page Needleman-Wunsch on a two-column
    page happily binds text *across* the gutter — it boxes almost everything and
    puts much of it on the wrong line, which is the exact failure per-column
    alignment exists to prevent. Measured over 250 multi-column Green Book
    pages, a pure coverage rule chose whole-page on 42, and on 34 of those the
    whole-page result had more than four times the geometric disorder of the
    column result (mean inversion rate 0.182 against 0.042).

    So penalise disorder alongside coverage. :func:`inversion_rate` is the right
    second term because it is independent of the text-similarity objective NW
    maximises — a text score rewards NW's mistakes as readily as its successes,
    geometry does not. Scaling the rate by the line count converts it into the
    same unit as the unboxed count, so the two terms are commensurable.
    """
    inv = inversion_rate([bbox_centre(ln["bbox"]) for ln in lines if ln.get("bbox")])
    return len(unmatched) + inv * len(lines)


# Outlier reporting for unmatched rate.
#
# A page can lose 93% of its Gemini lines and still report needs_review=False:
# that flag keys on Surya's median *confidence*, and a detector returning two
# page-sized region blobs is perfectly confident about them. Three index pages of
# the 1869 Rowell volume aligned at 93/92/71% unmatched without a single warning.
#
# An absolute threshold cannot do this job. Measured across 50 collections on
# disk, median unmatched runs from 0.0% to 29.6% — manuscript material sits high
# by nature — so a global ">10% is bad" rule flags 71% of the copyright ledgers
# while a rule loose enough to spare them says nothing about Rowell.
#
# Nor does a multiple of the median: the Green Books have a low median (2.0%) and
# a heavy tail (p95 56%), so median x3 reports 1,846 of 5,788 pages. A third of a
# collection is not a set of outliers.
#
# So the cutoff is the volume's own 95th percentile, floored at _OUTLIER_FLOOR.
# That is proportional by construction — never more than 5% of pages — and the
# floor keeps a clean volume silent instead of reporting its best pages as its
# worst. Reported at the end of the run rather than written into the JSON:
# needs_review already drives the --review-alignment queue and should not be
# flooded.
#
#   collection            pages   median   p95     reported
#   Rowell 1869             330     0.5%   9.3%    14 (4%)
#   green_books_and_related 5788    2.0%  56.1%   289 (5%)
#   copyright_ledgers        211   20.0%  40.0%    10 (5%)
#   tulsa_1921               833     0.0%   8.7%    30 (4%)
_OUTLIER_PERCENTILE = 0.95
_OUTLIER_FLOOR      = 10.0   # a volume whose worst pages are under this is fine
_OUTLIER_MIN_PAGES  = 10     # below this a percentile means nothing
_OUTLIER_MAX_LIST   = 15


def _is_placeholder_canvas(aligned: dict) -> bool:
    """True when a page's boxes were scaled to a square fallback canvas.

    When info.json cannot be fetched, align_image falls back to the manifest's
    canvas size. On NYPL that can be a 2560x2560 placeholder, which puts every
    canvas_fragment in the wrong space. A per-page warning was the only signal,
    and it is one line among a run's pages: five 1958 Green Book pages
    (2026-10-20) went unnoticed until rescale_canvas_fragments.py found them.
    """
    w, h = aligned.get("canvas_width"), aligned.get("canvas_height")
    return bool(aligned.get("coords_from_fallback")) and bool(w) and w == h


def _report_placeholder_canvases(names: "list[str]", root: Path, log, slug: str = "") -> None:
    """Name the pages whose boxes sit in a placeholder canvas, and the repair."""
    if not names:
        return
    # Name the model: the tools default to the commonest slug under root, which
    # in a mixed-model collection is not the one these pages were aligned with.
    model_arg = f" --aligned-model {slug}" if slug else ""
    log(
        f"\n⚠  {len(names)} page(s) have boxes scaled to a square placeholder canvas "
        "(info.json could not be fetched). Their canvas_fragment coordinates are in "
        "the wrong space. Fix them in place, then rebind the entries:\n"
        f"  python tools/rescale_canvas_fragments.py {root}{model_arg}\n"
        f"  python tools/patch_canvas_fragments.py {root}{model_arg}"
    )
    for name in names[:_OUTLIER_MAX_LIST]:
        log(f"  {name}")
    if len(names) > _OUTLIER_MAX_LIST:
        log(f"  … and {len(names) - _OUTLIER_MAX_LIST} more")


def _report_unmatched_outliers(rates: "list[tuple[str, float]]", log) -> None:
    """Report the pages that left most Gemini text unboxed in this volume."""
    if len(rates) < _OUTLIER_MIN_PAGES:
        return
    ordered = sorted(r for _, r in rates)
    p95 = ordered[min(int(len(ordered) * _OUTLIER_PERCENTILE), len(ordered) - 1)]
    cutoff = max(p95, _OUTLIER_FLOOR)
    bad = sorted(((r, n) for n, r in rates if r > cutoff), reverse=True)
    if not bad:
        return
    median = ordered[len(ordered) // 2]
    log(
        f"\n⚠  {len(bad)} page(s) ({len(bad) / len(rates) * 100:.0f}% of aligned) "
        f"left the most Gemini text unboxed in this volume "
        f"(median {median:.1f}%, reporting above {cutoff:.1f}%).\n"
        "   A very high rate usually means Surya returned region blocks rather "
        "than text lines. To re-detect those pages: delete their *_surya.json "
        "and *_aligned.json, then run `pipeline ocr <dir> --blank-threshold 0.5`. "
        "Surya redoes only the deleted pages, Gemini skips pages already "
        "transcribed, and align fills in the gaps."
    )
    for rate, name in bad[:_OUTLIER_MAX_LIST]:
        log(f"  {rate:5.1f}%  {name}")
    if len(bad) > _OUTLIER_MAX_LIST:
        log(f"  … and {len(bad) - _OUTLIER_MAX_LIST} more")


def build_aligned_lines(
    sorted_surya_lines: list[dict],
    gemini_lines: list[str],
    fragment_fn,
    non_anchor_gem_indices: "set[int] | None" = None,
    column_groups: "list[list[dict]] | None" = None,
    fallback_order: "list[dict] | None" = None,
) -> tuple[list[dict], list[str]]:
    """
    Align Gemini text to Surya bboxes, per column when that is safe.

    *column_groups* is ``[header, col0, col1, ...]`` from :func:`plan_columns`.
    When either guard trips, or any column cannot be located in the Gemini
    sequence, the page reverts to a whole-page alignment over *fallback_order*
    (the pre-existing reading order) so behaviour is unchanged.

    Otherwise both alignments are computed and the one with the lower
    :func:`_alignment_cost` wins: unboxed lines plus geometric disorder. Not
    unboxed lines alone, which would prefer the whole-page alignment exactly
    where it boxes text across the gutter onto the wrong lines (see
    docs/evidence/2026-09-04-column-selection-criterion/). The static guards
    cannot catch every bad split: a page can
    look cleanly two-column to :func:`plan_columns`, pass the header and
    line-ratio checks, and still align far worse per column than as a whole —
    one 1947 Green Book page goes from 118 lines / 0 unmatched whole-page to
    88 / 24 per column, at a Surya:Gemini ratio of 119:118 that no ratio guard
    would flag. Measuring the outcome is cheap (alignment is CPU-bound and
    fast) and strictly better than predicting it.
    """
    if not column_groups or len(column_groups) < 2 or not gemini_lines:
        return _build_line_aligned_lines(
            sorted_surya_lines, gemini_lines, fragment_fn, non_anchor_gem_indices)

    def _revert() -> tuple[list[dict], list[str]]:
        base = fallback_order if fallback_order else sorted_surya_lines
        return _build_line_aligned_lines(
            base, gemini_lines, fragment_fn, non_anchor_gem_indices)

    n_surya  = sum(len(g) for g in column_groups)
    n_gemini = len(gemini_lines)
    if n_surya and len(column_groups[0]) / n_surya > _PARTITION_MAX_HEADER_FRAC:
        return _revert()
    if n_gemini and n_surya / n_gemini >= _PARTITION_MAX_MERGE_RATIO:
        return _revert()

    gem_norms = [_normalize(g) for g in gemini_lines]
    columns   = column_groups[1:]
    cuts: list[int] = []
    prev = 0
    for j, column in enumerate(columns):
        if j == 0:
            cut = _locate_column_start(column, gem_norms, 0, n_gemini) \
                  if column_groups[0] else 0
        else:
            cut = _locate_column_start(column, gem_norms, prev + 1, n_gemini)
        if cut is None or cut < prev:
            return _revert()
        cuts.append(cut)
        prev = cut

    bounds = [0] + cuts + [n_gemini]
    spans  = list(zip(bounds, bounds[1:]))
    # Sanity-check the *column* spans only.  The header group is deliberately
    # exempt: hoisted running heads and page numbers routinely do not
    # correspond one-to-one with Gemini's pre-column lines (Gemini merges
    # "ALABAMA-Continued 5" into one line, or drops a bare page number), so
    # holding it to a size ratio would revert pages whose columns are fine.
    for group, (a, b) in zip(column_groups[1:], spans[1:]):
        if not group:
            continue
        if b - a == 0 or not (_PARTITION_SPAN_LO <= (b - a) / len(group) <= _PARTITION_SPAN_HI):
            return _revert()

    result_lines: list[dict] = []
    unmatched: list[str] = []
    non_anchor = non_anchor_gem_indices or set()
    for group, (a, b) in zip(column_groups, spans):
        slice_ = gemini_lines[a:b]
        if not slice_:
            continue
        if not group:
            unmatched += [g for g in slice_ if len(g.strip()) > 8]
            continue
        local_non_anchor = {i - a for i in non_anchor if a <= i < b}
        lines_, um = _build_line_aligned_lines(
            group, slice_, fragment_fn, local_non_anchor)
        result_lines += lines_
        unmatched    += um
    whole_lines, whole_unmatched = _revert()
    if _alignment_cost(whole_lines, whole_unmatched) < _alignment_cost(result_lines, unmatched):
        return whole_lines, whole_unmatched
    return result_lines, unmatched


def _build_line_aligned_lines(
    sorted_surya_lines: list[dict],
    gemini_lines: list[str],
    fragment_fn,
    non_anchor_gem_indices: "set[int] | None" = None,
) -> tuple[list[dict], list[str]]:
    """
    Align Gemini text to Surya line bboxes using anchored Needleman-Wunsch
    at line granularity.

    Each Surya line is treated as a single unit and matched against one Gemini
    line.  The output confidence is "line".

    Anchoring works the same way as in _build_word_aligned_lines: city/state
    headings and category lines that appear near-verbatim in both sources are
    committed as fixed anchors before the NW pass, preventing drift across
    long pages.

    Returns (result_lines, unmatched_gemini).
    """
    if not sorted_surya_lines or not gemini_lines:
        return [], list(gemini_lines)

    surya_texts = [ln["text"] for ln in sorted_surya_lines]
    anchors = _find_anchors(surya_texts, gemini_lines, non_anchor_gem_indices)

    def _nw_lines(s_start: int, s_end: int, g_start: int, g_end: int):
        """NW over line-index slices; return pairs with absolute indices."""
        if s_start >= s_end or g_start >= g_end:
            return []
        pairs = needleman_wunsch(
            surya_texts[s_start:s_end],
            gemini_lines[g_start:g_end],
            _text_sim,
        )
        return [
            (si + s_start if si is not None else None,
             gi + g_start if gi is not None else None)
            for si, gi in pairs
        ]

    all_pairs: list[tuple[int | None, int | None]] = []
    prev_sl = 0
    prev_gl = 0
    for surya_li, gem_li in anchors:
        all_pairs.extend(_nw_lines(prev_sl, surya_li, prev_gl, gem_li))
        all_pairs.extend(_nw_lines(surya_li, surya_li + 1, gem_li, gem_li + 1))
        prev_sl = surya_li + 1
        prev_gl = gem_li + 1
    all_pairs.extend(_nw_lines(prev_sl, len(surya_texts), prev_gl, len(gemini_lines)))

    result_lines: list[dict] = []
    matched_gi: set[int] = set()
    matched_si: set[int] = set()

    for si, gi in all_pairs:
        if gi is None:
            continue  # Surya line with no Gemini counterpart
        if si is None:
            continue  # will be collected as unmatched below
        matched_gi.add(gi)
        matched_si.add(si)
        bbox = list(sorted_surya_lines[si]["bbox"])
        entry: dict = {
            "bbox": bbox,
            "canvas_fragment": fragment_fn(bbox),
            "confidence": "line",
            "gemini_text": gemini_lines[gi],
        }
        sc = sorted_surya_lines[si].get("surya_confidence")
        if sc is not None:
            entry["surya_confidence"] = sc
        result_lines.append(entry)

    # Any Gemini line not matched by a Surya line is unmatched.
    # Drop short fragments (≤8 chars) — these are typically edge-bleed noise
    # from adjacent pages that cause NER to hallucinate entries.
    unmatched_gemini = [
        gemini_lines[gi]
        for gi in range(len(gemini_lines))
        if gi not in matched_gi and len(gemini_lines[gi].strip()) > 8
    ]

    # ── Remaining-column passes ───────────────────────────────────────────
    # When sort_by_reading_order falls back to Y-band interleaving, the first
    # NW pass may consume only one column, leaving the others entirely
    # unmatched.  Loop: each iteration re-sorts unmatched Surya lines by
    # Y-centre (recovering one column's worth of order) and runs a more
    # permissive NW pass.  Terminates when either side is below the minimum
    # threshold, or when a pass produces no new matches (prevents infinite
    # loops on pages where remaining lines are simply unmatchable).
    while True:
        unmatched_si_list = [
            si for si in range(len(sorted_surya_lines)) if si not in matched_si
        ]
        if len(unmatched_si_list) < _PASS2_MIN_LINES or len(unmatched_gemini) < _PASS2_MIN_LINES:
            break

        rem_surya_indexed = sorted(
            ((si, sorted_surya_lines[si]) for si in unmatched_si_list),
            key=lambda pair: (pair[1]["bbox"][1] + pair[1]["bbox"][3]) / 2,
        )
        rem_orig_si = [si for si, _ in rem_surya_indexed]
        rem_surya   = [ln for _, ln in rem_surya_indexed]
        rem_texts   = [ln["text"] for ln in rem_surya]
        rem_gemini  = list(unmatched_gemini)

        rem_pairs = needleman_wunsch(rem_texts, rem_gemini, _text_sim, gap=_NW_GAP_PASS2)

        rem_matched_gi: set[int] = set()
        any_matched = False
        for si2, gi2 in rem_pairs:
            if si2 is None or gi2 is None:
                continue
            rem_matched_gi.add(gi2)
            matched_si.add(rem_orig_si[si2])
            any_matched = True
            bbox = list(rem_surya[si2]["bbox"])
            rem_entry: dict = {
                "bbox": bbox,
                "canvas_fragment": fragment_fn(bbox),
                "confidence": "line",
                "gemini_text": rem_gemini[gi2],
            }
            sc = rem_surya[si2].get("surya_confidence")
            if sc is not None:
                rem_entry["surya_confidence"] = sc
            result_lines.append(rem_entry)

        unmatched_gemini = [
            rem_gemini[gi2]
            for gi2 in range(len(rem_gemini))
            if gi2 not in rem_matched_gi and len(rem_gemini[gi2].strip()) > 8
        ]

        if not any_matched:
            break

    return result_lines, unmatched_gemini


# ---------------------------------------------------------------------------
# Canvas-fragment resolution (shared by NW align and line-crop fallback)
# ---------------------------------------------------------------------------

def resolve_fragment_fn(
    image_path: Path, img_w: int, img_h: int
) -> tuple["callable", dict]:
    """Build the canvas_fragment() closure and resolve canvas metadata for an image.

    Returns ``(fragment_fn, meta)`` where ``fragment_fn(bbox)`` maps a
    pixel-space bbox to a ``canvas_uri#xywh=…`` fragment string, and ``meta`` is
    a dict with keys ``canvas_uri``, ``canvas_width``, ``canvas_height``, and
    ``coords_from_fallback`` (all already coerced to ``value or None``).

    Used by :func:`align_image`; factored out so any alternative line source
    (e.g. a per-line crop OCR path) can reuse the identical scaling and emit
    canvas-space coordinates from the same Surya pixel bboxes.

    Resolution rules (unchanged from the original inline logic):

    * Natural image dimensions are fetched from the IIIF ``info.json`` so output
      coords land in image pixel space (Mirador maps ``xywh`` directly there).
    * A near-square ``info.json`` response for a clearly non-square downloaded
      image is treated as a server placeholder and replaced with the downloaded
      dimensions.
    * On ``info.json`` failure, fall back to the manifest canvas size (warning
      loudly if that too is square).
    * Split ``_left`` / ``_right`` images read their ``_split.json`` sidecar so
      crop coords are translated back to full-spread space before scaling.
    """
    stem = image_path.stem
    image_id = _extract_image_id(image_path.name)
    manifest_path = image_path.parent / "manifest.json"
    canvas_uri, canvas_w, canvas_h = load_canvas_info(manifest_path, image_id)

    # Fetch natural image dimensions so canvas_fragment outputs native pixel
    # coords (Mirador maps xywh directly to image pixel space).
    nat_w, nat_h = (0, 0)
    coords_from_fallback = False
    if canvas_uri:
        nat_w, nat_h = _get_natural_dims(canvas_uri)
    # Sanity-check: some NYPL images return a square placeholder (e.g.
    # 2560×2560) from info.json even though the actual image is portrait or
    # landscape.  Detect this by comparing the info.json aspect ratio to the
    # downloaded image's aspect ratio.  If info.json returned a nearly-square
    # result but the downloaded image is clearly non-square (ratio differs by
    # more than 15 %), treat it as a bad response and fall back to downloaded
    # image dimensions so coordinates land in the right place.
    if nat_w and nat_h and img_w and img_h:
        nat_ratio = nat_w / nat_h
        img_ratio = img_w / img_h
        _is_square = abs(nat_ratio - 1.0) < 0.02          # info.json ≈ square
        _img_non_square = abs(img_ratio - 1.0) > 0.15     # downloaded image is not
        if _is_square and _img_non_square:
            _log(
                f"  *** WARNING: {image_path.name}: info.json returned a square"
                f" ({nat_w}x{nat_h}) but the downloaded image is non-square"
                f" ({img_w}x{img_h}, ratio={img_ratio:.3f}). This is likely a"
                f" server-side placeholder. Falling back to downloaded image"
                f" dimensions for canvas coordinates."
            )
            nat_w, nat_h = img_w, img_h
            coords_from_fallback = True
    if not nat_w:
        nat_w, nat_h = canvas_w, canvas_h
        coords_from_fallback = True
        if canvas_w and canvas_w == canvas_h:
            _log(
                f"  *** WARNING: {image_path.name}: info.json fetch failed after retries."
                f" Falling back to manifest canvas size ({canvas_w}x{canvas_h}), which is"
                f" SQUARE — almost certainly a placeholder. Bounding-box coordinates will"
                f" be in the wrong space. Re-run --align-ocr --force once the network is"
                f" stable, or run tools/rescale_canvas_fragments.py to fix in place."
            )

    # For split images (_left / _right), read the sidecar to get the
    # x_offset that maps split-image coordinates back to full-spread
    # canvas coordinates before any canvas-vs-download scaling.
    split_x_offset = 0
    split_y_offset = 0
    full_img_w = img_w   # width of the full downloaded image pre-split
    full_img_h = img_h
    for _suffix in ("_left", "_right"):
        if stem.endswith(_suffix):
            _split_json = image_path.with_name(
                f"{stem[: -len(_suffix)]}_split.json"
            )
            if _split_json.exists():
                try:
                    _sidecar = json.loads(
                        _split_json.read_text(encoding="utf-8")
                    )
                    full_img_w = _sidecar.get("original_width", img_w)
                    full_img_h = _sidecar.get("original_height", img_h)
                    _side = _suffix.lstrip("_")
                    for _page in _sidecar.get("pages", []):
                        if _page.get("side") == _side:
                            split_x_offset = _page.get("x_offset", 0)
                            split_y_offset = _page.get("y_offset", 0)
                            break
                except Exception:
                    pass
            break

    def fragment(bbox: list[int]) -> str:
        if not canvas_uri:
            return ""
        # Translate split-image pixel coords to full-spread coords,
        # then scale to canvas space (handles download-resolution caps).
        offset_bbox = [
            bbox[0] + split_x_offset,
            bbox[1] + split_y_offset,
            bbox[2] + split_x_offset,
            bbox[3] + split_y_offset,
        ]
        return _canvas_fragment(
            canvas_uri, offset_bbox, full_img_w, full_img_h, nat_w, nat_h
        )

    meta = {
        "canvas_uri": canvas_uri or None,
        "canvas_width": nat_w or None,
        "canvas_height": nat_h or None,
        "coords_from_fallback": coords_from_fallback or None,
    }
    return fragment, meta


# ---------------------------------------------------------------------------
# Per-image alignment
# ---------------------------------------------------------------------------

def _preserve_manual_lines(
    out_path: "Path",
    result_lines: list[dict],
    unmatched_gemini: list[str],
) -> "tuple[list[dict], list[str], int]":
    """Carry hand-made alignments in *out_path* forward onto a fresh alignment.

    Manual lines are the only artifact in the pipeline that cannot be
    regenerated from the page image — Surya output, Gemini text, alignments and
    entries all can be. Re-aligning with ``--force`` rebuilds the page from
    scratch, so without this the write at the end of :func:`align_image` would
    silently discard every ``confidence: "manual"`` line a human placed via
    ``--review-alignment``.

    A manual line wins over any machine line that claims the same Surya bbox or
    the same Gemini text, and its text is dropped from *unmatched_gemini* so the
    page does not report it as unaligned. Returns
    ``(lines, unmatched_gemini, n_preserved)``.
    """
    if not out_path.exists():
        return result_lines, unmatched_gemini, 0
    try:
        prev = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # An unreadable existing file must never cost us the new alignment, but
        # it also must not be treated as "no manual work" — the caller logs the
        # preserved count, so returning 0 here is visible rather than silent.
        return result_lines, unmatched_gemini, 0

    manual = [ln for ln in prev.get("lines", []) if ln.get("confidence") == "manual"]
    if not manual:
        return result_lines, unmatched_gemini, 0

    claimed_bboxes = {tuple(ln["bbox"]) for ln in manual if ln.get("bbox")}
    claimed_texts  = {ln.get("gemini_text", "") for ln in manual if ln.get("gemini_text")}

    kept = [
        ln for ln in result_lines
        if tuple(ln.get("bbox", ())) not in claimed_bboxes
        and ln.get("gemini_text", "") not in claimed_texts
    ]
    kept.extend(manual)
    # Reading order: top-to-bottom, then left-to-right, matching the order the
    # machine lines already arrive in so a re-aligned page stays scannable.
    kept.sort(key=lambda ln: (ln.get("bbox", [0, 0])[1], ln.get("bbox", [0])[0]))

    remaining = [g for g in unmatched_gemini if g not in claimed_texts]
    return kept, remaining, len(manual)


def _filter_and_order(lines: list[dict], img_w: int, page_w: int):
    """Drop short and margin lines, then put the rest in reading order.

    Returns (lines, column_groups, fallback_order). When plan_columns() resolves
    the page, lines are the header and the substantial columns only (a minor
    column's lines are dropped), column_groups is [header, *columns] and
    fallback_order is the legacy order of every kept line. Otherwise lines are in
    the legacy order and the other two are None.
    """
    lines = filter_margin_lines(filter_short_lines(lines), img_w)
    column_plan = plan_columns(lines, page_w)
    if column_plan is None:
        return _legacy_reading_order(lines, page_w), None, None
    header, columns = column_plan
    return (header + [ln for col in columns for ln in col], [header] + columns,
            _legacy_reading_order(lines, page_w))


def align_image(
    image_path: Path,
    model: str,
    force: bool = False,
    quiet: bool = False,
    min_surya_confidence: float = 0.35,
    join_rows: bool = False,
) -> tuple[str, bool]:
    """
    Align Gemini OCR text and Surya bounding boxes for one image.

    *join_rows* joins side-by-side Surya pieces of one printed row that Gemini
    wrote as one line (utils/row_join.py), before the short- and margin-line
    filters, where it was measured.

    Returns (status, possible_column_merge) where status is one of
    'ok' / 'skipped' / 'missing' / 'failed' and possible_column_merge is True
    when the Surya:Gemini line-count ratio exceeds _MERGE_RATIO_THRESHOLD.
    """
    slug = model_slug(model)
    stem = image_path.stem
    gemini_txt  = image_path.parent / f"{stem}_{slug}.txt"
    surya_path  = image_path.parent / f"{stem}_surya.json"
    out_path    = image_path.parent / f"{stem}_{slug}_aligned.json"

    if out_path.exists() and not force:
        return "skipped", False

    use_surya = surya_path.exists()

    if not gemini_txt.exists() or not use_surya:
        return "missing", False

    try:
        # Parse OCR source ----------------------------------------------------
        surya_median_conf: "float | None" = None
        page_bbox, lines, surya_median_conf = parse_surya(
            surya_path, min_confidence=min_surya_confidence
        )
        lines = _expand_multiline_surya_lines(lines)

        # Gemini text ---------------------------------------------------------
        # Parse line-by-line, filtering delimiter markers but tracking which
        # content lines fall inside advertisement blocks.  Ad-block lines are
        # excluded from anchor selection (they often contain repeated text such
        # as city/state footers that would create false anchors) but are still
        # included in the NW pass so Surya ad bboxes can be consumed as gaps.
        gemini_text = gemini_txt.read_text(encoding="utf-8")
        gemini_lines: list[str] = []
        gemini_ad_indices: set[int] = set()
        _in_ad = False
        for _raw_ln in gemini_text.splitlines():
            _ln = _raw_ln.strip()
            if not _ln:
                continue
            if re.match(r"^=== .+ ===$", _ln):
                _in_ad = _ln.startswith("=== ADVERTISEMENT")
                continue
            if _in_ad:
                gemini_ad_indices.add(len(gemini_lines))
            gemini_lines.append(_ln)

        pieces = lines
        joined = join_rows and bool(gemini_lines)   # as measured: no Gemini text, no join
        if joined:
            lines = row_join.join_rows(lines, gemini_lines)

        img_w, img_h = page_bbox[2], page_bbox[3]
        page_w = img_w - page_bbox[0]

        # Resolve the page into columns once, here, where both the geometry and
        # the Gemini text are in scope.  build_aligned_lines needs both
        # to decide whether a column-partitioned alignment is safe.
        lines, column_groups, fallback_order = _filter_and_order(lines, img_w, page_w)

        # IIIF canvas info ----------------------------------------------------
        fragment, canvas_meta = resolve_fragment_fn(image_path, img_w, img_h)

        # NW alignment --------------------------------------------------------
        result_lines, unmatched_gemini = build_aligned_lines(
            lines, gemini_lines, fragment, gemini_ad_indices,
            column_groups=column_groups, fallback_order=fallback_order,
        )

        needs_review = (
            surya_median_conf is not None
            and surya_median_conf < _LOW_CONFIDENCE_PAGE_THRESHOLD
        )

        # Flag pages where Gemini may have merged two columns per line. Count
        # Surya's lines as they would be without the join, through the same
        # filters and column plan: where Gemini read across the columns, the
        # join merges exactly the boxes this ratio is meant to see.
        n_surya  = (len(_filter_and_order(pieces, img_w, page_w)[0])
                    if joined else len(lines))
        n_gemini = len(gemini_lines)
        ratio = n_surya / n_gemini if n_gemini >= _MERGE_MIN_LINES else 0.0
        possible_column_merge = (
            n_surya  >= _MERGE_MIN_LINES
            and _MERGE_RATIO_THRESHOLD < ratio <= _MERGE_RATIO_MAX
        )

        n_manual = 0
        if force:
            result_lines, unmatched_gemini, n_manual = _preserve_manual_lines(
                out_path, result_lines, unmatched_gemini
            )
            if n_manual and not quiet:
                _log(f"  {image_path.name}: preserved {n_manual} manual line(s)")

        result = {
            "image": image_path.name,
            "model": model,
            "canvas_uri": canvas_meta["canvas_uri"],
            "canvas_width": canvas_meta["canvas_width"],
            "canvas_height": canvas_meta["canvas_height"],
            "coords_from_fallback": canvas_meta["coords_from_fallback"],
            "surya_median_confidence": round(surya_median_conf, 4) if surya_median_conf is not None else None,
            "needs_review": needs_review,
            "possible_column_merge": possible_column_merge,
            "manual_lines_preserved": n_manual,
            "join_rows": joined,
            "lines": result_lines,
            "unmatched_gemini": unmatched_gemini,
        }
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return "ok", possible_column_merge

    except Exception as exc:  # noqa: BLE001
        if not quiet:
            _log(f"  Error aligning {image_path.name}: {exc}")
        return "failed", False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align Gemini OCR text with Surya line bboxes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "output_dir",
        help="Root images directory (e.g. output/greenbooks)",
    )
    parser.add_argument(
        "--model", "-m",
        default=None,
        metavar="MODEL",
        help=(
            "Gemini model name used to generate the .txt files "
            f"(default: {DEFAULT_OCR_MODEL}, auto-detected from output files if omitted)."
        ),
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=min(4, os.cpu_count() or 1),
        metavar="N",
        help="Parallel workers (default: 4)",
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Re-process images that already have an aligned JSON file",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress per-image progress output",
    )
    parser.add_argument(
        "--min-surya-confidence",
        type=float,
        default=0.35,
        metavar="THRESHOLD",
        help=(
            "Skip Surya lines whose detection confidence is below this threshold "
            "(0.0–1.0). Filters ghost detections and noisy lines before NW alignment. "
            "Default: 0.35. Set to 0.0 to keep all lines."
        ),
    )
    parser.add_argument(
        "--join-rows",
        action="store_true",
        help=(
            "Join side-by-side Surya boxes of one printed row (a house number and "
            "its name, a name and its address across a dot leader) when Gemini "
            "wrote them as one line. Off by default."
        ),
    )
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    if not output_root.exists():
        print(f"Error: directory not found: {output_root}", file=sys.stderr)
        sys.exit(1)

    if args.model is None:
        args.model = (
            get_ocr_model(output_root)
            # require_txt: the aligner's input is the OCR text, not the aligned
            # JSON. Without it, a directory holding an older model's alignments
            # resolves to that model and every page is skipped as "missing".
            or discover_ocr_slug(output_root, require_txt=True)
            or DEFAULT_OCR_MODEL
        )
        if not getattr(args, "quiet", False):
            print(f"  Auto-detected OCR model: {args.model}", file=sys.stderr)

    # Whatever route set the model — flag, pipeline_state.json, or discovery —
    # warn loudly when its .txt files are absent. Every page would report
    # "missing" and be skipped, which --quiet otherwise renders invisible: the
    # run exits 0 having written nothing.
    _slug = model_slug(args.model)
    if not any(output_root.glob(f"**/*_{_slug}.txt")):
        print(
            f"  *** WARNING: no *_{_slug}.txt files under {output_root} —"
            f" alignment needs the OCR text and will skip every page."
            f" Pass --model with a slug that has OCR text.",
            file=sys.stderr,
        )

    # Same split-aware image selection used across the pipeline
    all_jpgs = sorted(output_root.rglob("*.jpg"))
    images = []
    for p in all_jpgs:
        # Skip visualization output files
        if p.stem.endswith("_viz"):
            continue
        # Always include split output files
        if p.stem.endswith("_left") or p.stem.endswith("_right"):
            images.append(p)
            continue
        left = p.with_name(f"{p.stem}_left.jpg")
        right = p.with_name(f"{p.stem}_right.jpg")
        if left.exists() and right.exists():
            continue
        images.append(p)

    if not images:
        print(f"No .jpg files found under {output_root}", file=sys.stderr)
        sys.exit(0)

    total = len(images)
    if not args.quiet:
        print(
            f"Aligning {total} image(s) — model={args.model}, {args.workers} worker(s)…",
            file=sys.stderr,
        )

    counts = {"ok": 0, "skipped": 0, "missing": 0, "failed": 0}
    completed = 0
    flagged_merge: list[Path] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(align_image, img, args.model, args.force, args.quiet,
                            min_surya_confidence=args.min_surya_confidence,
                            join_rows=args.join_rows): img
            for img in images
        }
        for future in as_completed(futures):
            image_path = futures[future]
            completed += 1
            try:
                status, merge_flag = future.result()
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                merge_flag = False
                _log(f"Warning: exception for {image_path.name}: {exc}")

            counts[status] += 1
            if merge_flag:
                slug = model_slug(args.model)
                flagged_merge.append(
                    image_path.parent / f"{image_path.stem}_{slug}.txt"
                )

            if not args.quiet:
                slug = model_slug(args.model)
                out_name = f"{image_path.stem}_{slug}_aligned.json"
                if status == "skipped":
                    _log(f"[{completed:04d}/{total}] Skipped (exists): {out_name}")
                elif status == "ok":
                    suffix = " [merged-columns?]" if merge_flag else ""
                    _log(f"[{completed:04d}/{total}] Done:    {out_name}{suffix}")
                elif status == "missing":
                    _log(
                        f"[{completed:04d}/{total}] Missing: Surya JSON "
                        f"and/or Gemini txt for {image_path.name}"
                    )
                else:
                    _log(f"[{completed:04d}/{total}] FAILED:  {image_path.name}")

    if not args.quiet:
        parts = [f"{counts['ok']} aligned", f"{counts['skipped']} skipped"]
        if counts["missing"]:
            parts.append(
                f"{counts['missing']} missing (need both Surya JSON and Gemini txt)"
            )
        if counts["failed"]:
            parts.append(f"{counts['failed']} failed")
        print(f"\nDone. {total} image(s): {', '.join(parts)}.", file=sys.stderr)

    if flagged_merge and not args.quiet:
        pct = len(flagged_merge) / max(counts["ok"], 1) * 100
        print(
            f"\n⚠  {len(flagged_merge)} page(s) ({pct:.0f}% of aligned) may have "
            f"merged columns (Surya:Gemini line ratio {_MERGE_RATIO_THRESHOLD}–{_MERGE_RATIO_MAX}).\n"
            "Re-run Gemini OCR on these before extracting entries:",
            file=sys.stderr,
        )
        for p in sorted(flagged_merge):
            print(f"  {p}", file=sys.stderr)

    # Read back from disk rather than from this run's results, so pages
    # skipped as already-aligned are included: an outlier is an outlier
    # whichever run produced it. Placeholder canvases are reported even under
    # --quiet, since they leave every box on the page in the wrong place.
    _slug = model_slug(args.model)
    _rates: list[tuple[str, float]] = []
    _placeholder: list[str] = []
    for _f in sorted(output_root.rglob(f"*_{_slug}_aligned.json")):
        try:
            _d = json.loads(_f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if _is_placeholder_canvas(_d):
            _placeholder.append(_f.name)
        _m = len(_d.get("lines", []))
        _u = len(_d.get("unmatched_gemini", []) or [])
        if _m + _u:
            _rates.append((_f.name, _u / (_m + _u) * 100))
    _stderr = lambda msg: print(msg, file=sys.stderr)  # noqa: E731
    if not args.quiet:
        _report_unmatched_outliers(_rates, _stderr)
    _report_placeholder_canvases(_placeholder, output_root, _stderr, _slug)

    # Record the stage so a direct invocation updates pipeline_state.json the
    # same way an orchestrated run does (main.py is otherwise the only writer).
    # Gated on no failures, as the OCR stage is: main.py trusts this file, and
    # a run that aligned 1 page of 80 must not look like a finished one.
    if counts["ok"] and not counts["failed"]:
        record_stage(find_state_dir(output_root), "align_ocr")


if __name__ == "__main__":
    main()
