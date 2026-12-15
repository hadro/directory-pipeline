# Column separation and line placement: roadmap

**Created 2026-12-06.** This is a plan. Phase 1 (the row join) has since shipped
behind a flag, off by default (PR #20, 2026-12-15); the rest is not implemented yet. Phase 0, which is evidence only, is done except the labels (2026-12-08). It brings together
a read-only census of the 10,515 production `*_surya.json` pages, a page-anatomy pass over 15
rendered pages, a sweep of this repo's plans and evidence and of the sibling repos, and a
literature and model survey in which every external source was opened. Read
`docs/plans/gutter-hoist-fix.md` and the end of `docs/evidence/2026-11-17-indra-lines/README.md`
first. This plan starts where they stop.

The census scripts are in `docs/evidence/2026-12-06-column-census/`. Phase 0 reviewed them
on 2026-12-07 and recomputed §2.1–2.2 from one page set with `census_pages.py`, validated
against the real aligner. Two prototype bugs changed four §2.1 rows and the x1-gap count;
the rest reproduced. Still unreviewed: `gut.py` (the E1 hoist counts in §4.2) and
`anat.py` (§2.5; its PNG renders were not kept). Pass bars are anchored on committed evidence
wherever one exists. Phase 0's own results are in `docs/evidence/2026-12-07-phase0-baseline/`.

## 1. Bottom line

**The next step change is in the boxes, not the gutters.** Where the column path already
runs, it gains nothing on the gold panel: whole-page alignment 96.4%, the shipped selection
96.1% (`docs/evidence/2026-10-17-column-alignment-panel/`). The large measured residue is
elsewhere. Tulsa's street pages are 22.1% wrong boxes today. Tovey's boxes are 9.0% wrong
even re-aligned and re-bound on today's `main` (21.1% as first aligned). The dense Polk and
Queens pages place 0–79% of their gold lines. Measured fixes already
exist for the first two: the row join (Tulsa street pages, Surya, 15.3% → 8.3% with mask +
join) and the Indra-first cascade (Tovey's 1.0%, Tulsa street pages 3.0%). The gutter-hoist
fix moves about 450 lines. It matters, but less. The order:

1. Baseline: an error budget in entries (wrong + weak + unplaced, per collection and per `plan_columns()` branch), Indra mirrors for every collection a pass bar names, and about 150 hand-labelled column counts and gutter positions.
2. Ship `join_rows`, after measuring it without the picture mask.
3. Choose the line detector per collection: the cascade outside the Green Books (needs Q3).
4. Gutter-hoist option A, then one gutter bake-off, then split boxes that cross a confirmed gutter.
5. Dense pages: Surya on upscaled strips, then the other dense-page fixes, ranked by the error budget. Gemini pilots only after that.

Steps 1–4 need no Gemini and no GPU. The error budget can reorder steps 3–5.

## 2. Where the errors are now

### 2.1 How far the column path gets *(census, 2026-12-06)*

`plan_columns()` outcome on 10,515 production `*_surya.json` pages (41 collections with
Surya lines, chosen by `utils/collections.eval_collections`). Recomputed on 2026-12-07 by
`docs/evidence/2026-12-06-column-census/census_pages.py`: every page is classified, the Gemini
text is the one the aligner picks, and the branch agrees with the real `align_image()` on 278
of 278 stratified pages and all 1,191 pages where the column path runs
(`validate_census.py`). The first draft of this table came from a prototype that read the
alphabetically first `.txt` (Apple Vision on Lain-Healy 1897, Tesseract on 39 Green Book
pages) and tested for empty text before gutters, the reverse of the aligner. The README there
lists every change.

| outcome | pages |
|---|---|
| no gutter found (`column_breaks()` returns nothing) | 6,940 (66% of 10,515) |
| column path ran | 1,191 (2-col 790, 3-col 400, 4-col 1) |
| … of which `_alignment_cost` keeps the per-column result | **643** (548 ship whole-page) |
| Guard 1 (hoisted header group > 10%) | 1,055 |
| span check failed after a cut | 357 |
| Guard 2 fired (Surya:Gemini line ratio ≥ 1.5) | 411 |
| `_locate_column_start` failed | 284 |
| other: Gemini text empty 8, `plan_columns()` None 83, no lines after filters 30 | 121 |
| no Gemini `.txt` (incl. 39 Green Book pages with only Tesseract text) | 156 |

**Per-column alignment would ship on 643 pages, 6% of production**, if every page were
re-aligned with today's code (measured in memory). Many aligned files on disk predate it.

By collection (pages: ran / Guard 1 / Guard 2 / locate fail / span fail / no gutter):

| collection | pages | ran | G1 | G2 | locate | span | none |
|---|---|---|---|---|---|---|---|
| Tulsa 1921 | 834 | 4 | 186 | 58 | 61 | 14 | 510 |
| Tulsa 1922 | 933 | 6 | 233 | 75 | 73 | 8 | 505 |
| Green Books and related | 4,024 | 482 | 278 | 58 | 42 | 251 | 2,831 |
| Morticians | 520 | 404 | 12 | 0 | 50 | 29 | 17 |
| Hearne's Brooklyn | 584 | 4 | 20 | 6 | 2 | 6 | 540 |
| Lain's Brooklyn street | 276 | 21 | 11 | 100 | 5 | 5 | 133 |
| Lain-Healy 1897 | 100 | 4 | 4 | 37 | 24 | 2 | 28 |
| New Harlem Blue Book | 104 | 5 | 42 | 0 | 0 | 20 | 35 |
| Rowell 1869 | 378 | 16 | 83 | 4 | 0 | 2 | 241 |

Rows need not sum to the page count: the other branches and pages without Gemini text are in
`census_pages.out`.

The census Guard 1 count (1,055) and the hoist evidence's 997 count different things. The
997 are Guard 1 pages that **also** hoist a mid-page line
(`docs/evidence/2026-09-22-gutter-hoist/README.md`, "997 further pages hoist mid-page lines
**and** exceed" 10%), on a 10,406-page corpus. The census counts every page Guard 1 stops, on
10,515 pages. Every N4 and E1 pass bar below uses the committed hoist numbers (997 / 960 /
450 / 43), not the census.

Guard 2 is a ratio proxy, not a diagnosis. `_PARTITION_MAX_MERGE_RATIO` = 1.5 on the
Surya:Gemini line count (`pipeline/align_ocr.py` ~863) is read as "Gemini read across the
columns", but Surya over-segmenting a row raises the same ratio. It is separate from the
second pass's `_MERGE_RATIO_THRESHOLD` = 1.8 (capped at `_MERGE_RATIO_MAX` = 5.0, ~line 148). No census
of cause exists for the 411 pages.

### 2.2 Gutter placement *(census, provisional)*

Denominators differ by script. `midpoint.py`, `narrowprof.py` and `nobreaks.py` take pages
with ≥ 25 lines: 9,311, of which 3,271 have a gutter and 6,040 have none. `fine.py` also
applies the aligner's short- and margin-line filters and drops pages whose narrow-line
profile peaks below 4, leaving 5,465 no-gutter pages. Every figure below reproduces on
2026-12-07, except the x1-gap count, which was a bug. `census_pages.out` gives each with
its denominator, and on all 10,476 pages with lines as well. The gap-distance figures and
`fine.py`'s count come only from the prototypes, rerun unchanged.

- **The midpoint sits in ink.** Of 4,130 gutters on 3,271 pages, 3,070 are crossed at the
  valley midpoint by at least one narrow body line (under 30% of page width). 2,719 have a
  zero-coverage gap (≥ 6 px) within ±10% of page width. 1,660 of those 2,719 are crossed
  (9,507 crossings). The median distance from the midpoint to the centre of the gap is 3.0%
  of page width.
- **The profile is contaminated by wide lines.** Of the 9,311 pages, a profile built only from
  lines under 35% of page width finds a gutter on 1,933 where the full profile found none
  (Green Books +546, Tulsa 1921 +424, Tulsa 1922 +305, Rowell +203), and loses one on 311.
  This is a count of gutters found, not of real columns or placement. On a ragged
  single-column page, dropping the wide lines leaves short left-aligned lines and an empty
  right half, which can create a false gutter. Phase 0's labels measure that rate.
- **Upper bound on missed gutters.** 4,103 of the 5,465 `fine.py` pages have a near-empty
  gap in the central 60% once lines wider than 40% are excluded. Some are spreads, some real
  single columns. No page has been checked by eye.
- **Two detectors disagree.** 2,774 of the 6,040 no-gutter pages still get column-major order
  from `_legacy_reading_order`'s x1-gap detector (Tulsa 1921: 492 of 501). The first draft
  said 4,019, from a bug in the prototype `nobreaks.py`. Nothing yet says
  which one is right.
- **Hoist harm** (`docs/evidence/2026-09-22-gutter-hoist/`, committed): 1,676 pages hoist
  7,346 mid-page lines. A naive "keep in column" counterfactual gives 450 of them back their
  own text, loses 43, and boxes 453 more Gemini lines. 960 of the 997 Guard 1 pages with
  mid-page hoists would pass Guard 1. Not implemented.

### 2.3 Column start, Guard 2, and the gold panel

- `_locate_column_start` accepts a cut only if one of a column's first 4 Surya lines matches a
  Gemini line at similarity ≥ 0.92 (`pipeline/align_ocr.py` ~866–885). The comparison uses
  Surya's own text, which is weakest on dense small type.
- Gold panel (`docs/evidence/2026-10-17-column-alignment-panel/`): 39 pages, 1,766 lines.
  Whole-page alignment scores 96.4% and the shipped selection 96.1%. Without mb1931 and
  polk1917 the figures are 99.0% and 98.8%. The column path ran on 4 of 19 multi-column pages.
  Guard 1 stopped 9, and column-start location failed on 6, five of them 4–6-column pages.
  **The gold never reaches column 3**, and 80% of it is Surya-seeded.
- `inversion_rate` re-derives columns with a 12% x-gap rule. It sees only one column on 27 of
  80 Tulsa 1922 multi-column pages (`docs/evidence/2026-09-04-column-selection-criterion/`).

### 2.4 Segmentation on dense pages

From `docs/evidence/2026-10-17-column-alignment-panel/` and `docs/plans/release-0.3.md`
"After 0.3":

| page | gold placed | tall boxes | usable boxes per Gemini line | box-vs-Surya disagreement |
|---|---|---|---|---|
| polk1917* | 0 / 48 | 16 | 0.75 | 84.5% |
| queens1933 | 20 / 31 | 26 | 0.82 | 61.5% |
| polk1925 | 11 / 14 | 26 | 0.49 | 53.0% |
| clean pages | ~99% | 0–3 | ~0.9+ | < 5% |

\* The panel scores polk1917 (and mb1931) but flags them, because their Surya output is
partly region-level. Its 0 / 48 is real but not a clean measure of anything else, so no
experiment below uses polk1917 as its only pass-bar page.

The opposite failure also occurs: Lain 1897 p.0032 has 317 micro-boxes.

**Why Surya under-segments here, in part.** The detector checkpoint's
`preprocessor_config.json` sets its input to 1200 × 1200, and `prepare_image()`
(`surya/detection/__init__.py`) thumbnails each chunk to fit it. Pages are cut into chunks
only by height. The Polk pages are 1,800 px wide, so the detector sees them at two thirds of
their width: about 200 px per column on a six-column page. The same lever mattered for Indra
on the same pages. At its package default side, Indra finds a third of the Polk lines, and
"`--det-side 2048` matters most on small type" (historical-ocr-eval `docs/plan.md` ~l.1281).

From `docs/evidence/2026-11-17-indra-lines/` (all on the width-aware floor, PR #14, and the
PR #15 binder):

- Tulsa street pages, wrong boxes: 22.1% in production today, 15.3% on Surya with the shared
  setup, **8.3% with mask + join**, Indra 2.8%, cascade 3.0%. The README calls the join "the
  bigger fix", but **there is no join-only Tulsa run**. The files are `_width`,
  `_width_mask` and `_width_mask_join`. The mask costs Tulsa about 500 entries their boxes
  (display ads).
- Green Books: Surya 90.3% good boxes (1.7% wrong), 91.1% with **mask + join**. The cascade
  reaches 88.8%. What is left is partial boxes.
- Breweries: Tovey's boxes were 21.1% wrong as first aligned. Its aligned JSON was re-aligned
  on `main` on 2026-11-18, and the brewery-guides site was re-bound in place from it. The
  local entries were not re-bound, so the local disk now scores 14.5% wrong with 3,759
  entries unplaced. Re-aligned **and** re-bound in a scratch copy: 9.0% (1,568 of 17,489).
  Surya bound in memory: 8.6%. Indra: 1.0%
  (`docs/evidence/2026-12-07-phase0-baseline/brewery-realign/`). Tovey's is Surya's
  under-segmentation case, and the judge scores its tall boxes leniently. The join does
  nothing here: +0.2 points good (`entries_brewers_join.txt`).
- **The join can hurt a misaligned dense page.** polk1925 under Indra goes from 25 of 31 gold
  rows to 1 with the join, because the join moved the drift onto the gold rows. Surya's
  polk1925 under the join was not reported.
- Indra runs at a median 0.58–0.88 s/page on the M2, against about 61 s for Surya.

### 2.5 What the page images show *(anatomy pass, 2026-12-06)*

- **Lain street p.0272**: the computed gutter is at x=574. The printed vertical rule is at
  612–627, with whitespace on both sides. 9 long left-column lines (8%) are hoisted.
- **Polk 1917**: has five columns. All five gutters sit 75–100 preview px left of the real
  whitespace. A bold-caps guide word (EMPIRE ×5) heads each column, and its x1 is the
  column origin.
- **Polk 1925**: six columns, but only 3 gutters are found, so 4 columns are resolved. Boxes
  merge across the narrow gutters.
- **Go Guide p.0021**: an unsplit book spread (IDAHO | ILLINOIS with a road map). The gutter is
  at 1152 of 2049, inside the map. The book's real gutter is at about 939–1031.
  `detect_spreads.py` rejects the page before scanning, because its aspect ratio of 0.889 is
  below `MIN_ASPECT_RATIO` 1.15. A break falls in 1050–1250 px on 33 of the 260 Go Guide pages
  at 2049×2306, which is an upper bound.
- **Tulsa 1921 p.0100 left**: region boxes 3–4 lines tall, about 5 px between columns,
  `plan_columns()` returns None.
- **Tovey's p.0030**: no gutter, because it is a town | leader | brewery table. The problem is
  row segmentation, not columns.
- Rotated ad strips sit at the page edge (Tulsa 0305/0100, Polk 1925, Lain 1897). Hearne's
  1852 has ghost boxes from show-through. A naive rule that boxes with h/w > 1.5 are strips
  fires on 72% of sampled pages, so it is not selective.
- **Trow 1907**: one of its two gutters falls inside the middle column's text.

Reusable code already exists but is not wired into alignment. `pipeline/detect_columns.py`
finds gutters from the image's own ink (`find_gutters()` on the vertical dark-pixel
projection, with `row_margin_frac` stripping the top and bottom), for QA only.
`pipeline/split_spreads.py` is used on Tulsa only. `picture_mask.py` and `common.join_rows`
exist only in the Indra evidence folder.

## 3. Already tried or planned

| idea | status | evidence |
|---|---|---|
| Monotonic reading-order constraint in binding | **rejected**, 251 regressions | CLAUDE.md "Entry binding" |
| Recall-weighted binding score | **rejected** | same |
| Surya ≥ 0.20 | **rejected**, no line detector | `utils/surya_version.py` |
| Surya 2 detector | identical boxes to Surya 1 (146/146) | historical-ocr-eval `engines/probe_surya2.py` |
| `gemini-2.0-flash` | retired, 404 | `docs/plans/degenerate-page-reocr.md` |
| Width-aware line floor | merged, PR #14 | `docs/evidence/2026-11-17-indra-lines/` |
| Binder `street_name` / split-name fix | merged, PR #15 | CLAUDE.md |
| Inversion-aware `_alignment_cost` | shipped; rarely reached on city directories (CLAUDE.md). The 2026-09-04 "fails on city directories" table is a harness artifact, superseded by the 2026-10-17 panel | `docs/evidence/2026-09-04-column-selection-criterion/` (erratum), `docs/evidence/2026-10-17-column-alignment-panel/` |
| Indra as line detector, cascade with Surya | measured, "not ready" as one choice for all collections (Green Books trail) | `docs/evidence/2026-11-17-indra-lines/` |
| Surya detector + Indra recognizer | ties Surya; a speed play. Its strip split takes line height from Surya's p25 box, which fails on polk1933bk (5.7% clean) | historical-ocr-eval `docs/plan.md` §6, ~l.1274 |
| Row join (`utils/row_join.py`) | shipped behind `--join-rows`, off by default (PR #20). Mask off: Tulsa street pages 15.8% → 7.9% wrong, Green Books 90.8% good / 1.5% wrong, gold 96.3% (no margin), breweries in band on 11 of 12 volumes | `docs/evidence/2026-12-08-join-rows/` |
| Picture mask | measured, costs about 500 Tulsa entries; body-size variant not tried | Indra README "Next" #3 |
| Gutter-hoist option A ("band of its own") | planned, not started | `docs/plans/gutter-hoist-fix.md` |
| Option B (move the gutter), option C (bands) | deferred | same |
| Column-start location on dense pages | planned, not started | `docs/plans/release-0.3.md` "After 0.3" |
| Segmentation pre-check | planned, not started | same |
| No-gold box-vs-Surya fixture | tool exists; fixture not built | same; `tools/compare_alignments.py` |
| Line-crop Gemini OCR | tried, not promoted (≥100× tokens, inherits Surya faults) | `docs/comparison-htr-alto-pipeline.md` |
| Chandra region boxes | cannot replace Surya | memory: local Chandra backend |
| PaddleOCR-VL | hangs on Apple Silicon; 81.2 on Churro English print | historical-ocr-eval `docs/plan.md` |
| kraken blla | 167 of ~424 lines on polk1933bk | historical-ocr-eval `engines/probe_kraken.py` |
| YOLOv8 + DocLayNet | named, never run | `docs/plans/lorya-comparison.md` |
| Entry-as-card crops | planned spike, not started | `docs/plans/huggingface-uv-scripts.md` |
| Column / half-column tiles (LightOn) | sibling, internal and unreproduced: 93.4% gold exact vs Churro whole page 91.5% | city-directory-extraction `docs/PIPELINE.md` Engine 3 |
| `gutter_columns` (volume column count) | sibling, internal and unreproduced: right count on 60 of 63 pages | city-directory-extraction `data_prep/reocr_volumes.py` |
| Skew correction | sibling, internal and unreproduced: turned 3,547 of 7,917 pages, recovered 7 | same |
| Run alignment (1 line → 1–3 boxes) | sibling, internal and unreproduced: Churro 36/1, LightOn 58/12, against the sibling's earlier hybrid, not against NW | city-directory-extraction `data_prep/reocr_pair.py` |
| Left-edge clustering on line boxes | sibling: dropped 64% of a page | city-directory-extraction `docs/HANDOFF.md` |
| IA hOCR line boxes | eval repo: IoU 0.724 vs Surya; microfilm merges columns | historical-ocr-eval `docs/plan.md` |
| Jev for classification | assessed; no NER/OCR | `docs/plans/jev-evaluation.md` |
| Gemini native `box_2d` | **never tried** | — |

Housekeeping: CLAUDE.md points to `../green-books/docs/alignment-audit-2026-09-04.md`. That
file is not on green-books `main`. It is on the `alignment-rebind-csvs` branch (commit
2ea629b, 2026-10-20). Its "open decision" recommends **not** applying re-alignment data to
the green-books site: net +52 placements across 70,306 boxes for about 12,800 thumbnail
regenerations. Any republish in §5 has to clear that decision first.

## 4. Candidates

### 4.1 Do next (cheap, well evidenced)

**N1. Baseline instruments and an error budget.** Commit the census (§2.1–2.2) and reconcile
its denominators. Run `tools/indra_lines.py` (about 1 s/page on CPU) on every collection a
pass bar names: `entry_placement.py` scores only pages that have Surya lines, an Indra mirror
file and Gemini text (`compare_detectors.eligible_pages()`). *Done 2026-12-08:* every one of
the 10,515 census pages now has a mirror in `output/_indra_lines_2048_nosplit/`. But 8
collections (1,377 census pages: Hearne's Brooklyn 584, Lain street 276, Miller's 258, Harlem
104, the cycling-clubs handbook 104, Arkansas 27, the classified directory 20, the NY Herald 4)
have no `*_entries.json`. They hold 120 of the 411 Guard 2 pages, and no entry-level judge can
see them. For those, the judges are `compare_detectors.py`, the no-gold check and the Phase 0
labels, unless NER is run on them (a Q1 spend item). Then build the **error budget**: `entry_placement.py` wrong +
weak + unplaced entries, per collection, per census branch and per tall-box flag. Phases are
ranked by recoverable entries, not by how often a branch fires. Freeze the no-gold fixture
(`box_vs_surya.py` on about 150 non-panel Tulsa pages, per-page disagreement buckets).

**N2. Port `join_rows` into the production aligner.** Call it in `align_image()` before
`filter_short_lines()`/`filter_margin_lines()` (~line 1468), which is where the measured arm
joins (`common.py` `prepare()`), behind a flag. **Measure it
without the mask first**, on Tulsa street pages and the Green Books: every Tulsa and Green
Book number in hand is mask + join. Then set the pass bars from the join-only result. If
join-only falls short of mask + join on Tulsa, ship the join with the body-size mask variant
(Indra "Next" #3) instead. Known risk: the join moved drift onto gold rows on polk1925 under
Indra (25 of 31 → 1), so the dense pages are in the judge.

**N3. Re-align the brewery collections on `main` into a scratch copy.** No code and no Gemini
calls. *Done 2026-12-08:* re-aligned and re-bound, Tovey's is 9.0% wrong (1,568 of 17,489;
the bar of ≤ 9% passes by 6 entries) and the Brewers' Guide 3.0% (5.4% on disk). Today's
`main` reproduces Tovey's 2026-11-18 aligned files exactly (858 of 858). This is a baseline measurement,
not a publish. The brewery-guides site has hand fixes, and the aligner will change again in
Phases 1 and 3, so publish and re-bind once, after the last aligner change ships (Q6; the
Indra README says the same: "Do it once, after any aligner change that ships").

**N4. Gutter-hoist option A.** Hoist a mid-page line that crosses a gutter only when no line
from another column overlaps it vertically. Plan and tests: `docs/plans/gutter-hoist-fix.md`.
The rule adapts, from connected components to line boxes, the whitespace-cuts idea in
Shafait's dissertation, which gave the lowest error in its UW-III comparison (4.4% against
9.8% for plain whitespace analysis) [1]. That result is page-segmentation error on clean
journal pages. It supports the idea, not the size of the gain here. Option A is not the naive
counterfactual in the hoist evidence, so 450 fixed / 43 broken is the reference, not a
prediction.

**N5. Choose the line detector per collection (needs Q3).** Indra-first with Surya fallback
(the cascade, `common.cascade_pick`) is already measured ahead of Surya outside the Green
Books: NY gold 99.6% against 96.3%, Tulsa street pages 3.0% wrong against 8.3%, Tovey's 1.0%
against 8.6%, and 70–85 times faster. Tulsa 1921 meets the README's bar only with the
cascade, not with Indra alone, and polk1925 is worse with Indra, which the cascade avoids. The
Indra README's "not ready" verdict was for one detector across all collections. Its only
failed bar is the Green Books (88.8% good against 91.1%). So: the cascade for the collections
where it wins, Surya for the Green Books, chosen per collection in `pipeline_state.json`.
Indra's code is Apache-2.0, its weights a modified OpenRAIL-M licence (free for research and
personal use) [58]. This is the measured result the "Next" list in the Indra README stops
short of. It is not a new detector.

### 4.2 Experiments (CPU or Colab, no Gemini spend)

Each stop rule is stated as a share of the N1 error budget where it can be. "Wrong + weak"
means `entry_placement.py`'s wrong and weak bands together.

**E1. One gutter bake-off (replaces the separate gutter experiments).**
- Arms, all behind a flag in `plan_columns()`, not in `column_breaks()`, so `surya_detect`'s
  column report is unchanged:
  1. midpoint (today);
  2. whitespace edge: the midpoint of (p95 of x2 of lines left of the valley, p5 of x1 of lines
     right of it), keeping the old value if the two overlap or either side has fewer than 4
     lines;
  3. narrow or body-band profile: lines under 35% of page width, or only the middle 84% of text
     height (the sibling's `gutter_columns`);
  4. ink projection: `pipeline/detect_columns.find_gutters()` on the page image. It is the only
     arm that does not build on Surya's boxes, which bridge narrow gutters (polk1925). directoreadr
     cuts columns the same way, at ink dips clustered with mean shift [57];
  5. a per-volume column count (modal, ties to the larger) that snaps each gutter within 0.2
     column widths of the equal-width position. Word-crossing counts and the left-edge stripe
     test from `gutter_columns` do not port, because Surya gives lines, not words;
  6. two cheap add-ons, scored on whichever arm wins: snap to a printed vertical rule (a long,
     thin, dark run inside the valley, a standard separator cue [3][4]; Lain street p.0272 has
     one), and drop edge strips from the profile with a restricted rule (outer 8% of width,
     h > 25% of page height, h/w > 3).
- Score every arm first on the Phase 0 labels (gutter x and column count on about 150 pages).
  This is cheap and decides most of it. Pass bar: gutter within ±1 bin (3% of width) of the
  label on ≥ 90% of labelled gutters, right column count on ≥ 57 of 60 multi-column pages,
  and **false gutters on true single-column pages ≤ 2%**.
- Then run only the winner through `hoist_harm.py`, `entry_placement.py` and
  `compare_alignments.py`, on the residue after N4. Pass bar: wrong + weak down on the pages
  that change, no collection's wrong-box rate up more than 0.3 points, and the 43-line set the
  naive counterfactual broke not worse. Residual `mid_lines` is a secondary check, since
  `hoist_harm.py` scores noisily (0.6).
- The prototype (`gut.py`, 150 pages per collection, fixed seed; reviewed in Phase 0 but not
  rerun, and it builds plans from unfiltered lines, so they are not the aligner's) changed **hoist counts, not
  placement**: Green Book 367 → 145, Go Guide 439 → 276, Lain 1897 457 → 310, Tulsa 1921
  1,098 → 880, woods 361 → 292; Guard 1 trips on Green Book 10 → 4; pages planned as
  multi-column unchanged. Binding was not measured. These numbers do not rank arm 2 ahead of
  the others.
- Later variant, only if a residue traces to gutter position: gutters as maximal empty
  rectangles over the line boxes, ranked tall and narrow, as in Breuel and Baird [1][2]. It
  also gives each gutter a vertical extent, the first building block of option C's bands.

**E2. Split boxes that cross a confirmed gutter.**
- Mechanism: after the gutter is placed, cut any non-hoisted box that crosses it at the gutter
  x, or at the ink minimum within ±1 bin, and give each piece its column. Nothing does this
  today: the existing split (`align_ocr` splitting a region box by the newlines in Surya's
  recognizer text) and E4 cut horizontally, and `join_rows` joins.
- Integration: a few lines in `plan_columns()`, behind the same flag as E1.
- Measure: `entry_placement.py` on polk1925, Tulsa 1921 (p.0100 has about 5 px between
  columns) and the Green Books. Pass bar: wrong + weak down on polk1925 and Tulsa 1921, no rise
  on the Green Books.

**E3. Surya detection on upscaled strips (a new use of Surya).**
- Mechanism: cut the page into 2–3 overlapping vertical strips (or the column crops, once E1
  places the gutters), run Surya's detector on each so each strip fills the 1,200 px input,
  map boxes back and de-duplicate in the overlaps. Slicing before detection is a standard fix
  for small objects: SAHI raised AP by 5.1–6.8 points on three detectors with no retraining,
  on aerial images [56].
- Integration: a mirror directory written in the shape of `tools/indra_lines.py`, so the
  pipeline runs on it unchanged. Runs on MPS.
- Measure: polk1917, polk1925, polk1933bk, Tovey's, and queens1933 once it has Surya lines.
  Pass bar: tall boxes down ≥ 50%, `gold_panel.py` placed lines at least the cascade's on those
  pages, wrong + weak −20% relative. Compare against N5's cascade on the same pages: if the
  cascade already wins there, E3 only matters for the Green Books.

**E4. Segmentation pre-check, then split tall boxes at ink rows.**
- Mechanism: flag pages by tall boxes (> 2× the page's line pitch) and usable boxes per Gemini
  line. Cut flagged boxes at low-ink rows of the horizontal projection inside the box's x-range.
  **Take the line pitch from the ink row profile (peak spacing or autocorrelation inside the
  column) or from Indra's boxes, never from Surya's percentiles.** That is the defect
  historical-ocr-eval found in the hybrid's `strips()`: on polk1933bk the p25 Surya height is
  20 px against a true pitch near 13, and the strips came out 5.7% clean, 94% merged
  (`docs/plan.md` ~l.1274).
- Prior art: directoreadr's entry chop (horizontal ink rows clustered with mean shift, re-run
  at a higher threshold on blocks that do not separate) [57]. The local checkout
  (`../directoreadr/entryChop.py`, a sibling checkout) and both GitHub remotes carry no
  licence, so reimplement it. The sibling's `ink_cut()`. CombiSeg's histogram-plus-morphology
  line split, which fails on skew and assumes pre-segmented blocks [5].
- **Correction to an earlier note:** Indra has no confidence-gated tall-box split. Its
  `split_line` cuts horizontally and was turned off (`--no-split`). The confidence-gated strip
  cut exists only in historical-ocr-eval's Surya + Indra-recognizer hybrid, and it needs a
  reader.
- Integration: a step before `filter_short_lines()`/`plan_columns()` that writes a mirror
  directory. It needs page images.
- Measure: validate the pre-check against tall-box counts on the gold-panel pages (not against
  the box-vs-Surya disagreement flag, which reads weak Surya text as failure). Pass bar: ≥ 90%
  recall with < 15% extra flags. Then `entry_placement.py` on polk1925, queens1933, polk1933bk
  and Tovey's, plus `gold_panel.py`. Pass bar: wrong + weak down ≥ 20% relative on flagged
  pages, no regression > 0.5 points on Lain 1897, Tulsa or the Green Books, ≤ 2% of boxes cut
  on pages without tall boxes. Run only on what E3 and N5 leave.

**E5. Column guide-word seeds (Polk-style pages).**
- Mechanism: a row of N ≥ 3 short bold-caps boxes at similar y in the top band gives the
  column count and the x origins. It replaces valley detection on those pages and gives
  `_locate_column_start` a distinctive first token. Near-identical words (FREI / FREIT) can
  still mis-anchor.
- Evidence: 5 of 8 on-disk Polk pages carry such a row. polk1925's 6-vs-4 miss is the target.
- Measure: first count qualifying pages across Polk, Trow and Lain street, and stop if they
  hold < 3% of the error budget's wrong + unplaced entries. Then the 2026-10-17 panel and
  `entry_placement.py`. Pass bar: polk1925 resolves 6 columns, wrong + weak down on the
  qualifying pages (polk1917 reported, not the bar), and the rule does not fire on Tulsa or the
  Green Books.

**E6. Guard 2: split merged Gemini rows instead of reverting.**
- **Prerequisite, with a stop condition:** a census of cause on the 411 Guard 2 pages: Gemini
  read across the columns, or Surya over-segmented a row. Stop if fewer than half are
  cross-column reads.
- Mechanism: align row-major, then cut each Gemini line into per-column segments by matching
  it against the Surya text of the row's pieces, `join_rows` in reverse. The sibling's
  `split_merged_columns` did the equivalent on tesseract text and took merged lines on Smith
  1856 from 2,548 to 31 (internal, unreproduced). Split only where the row's pieces straddle a
  gutter.
- Measure: a prototype offline. For a controlled check, inject synthetic column interleaving
  into clean pages, using the perturbation and cascade-length protocol of [39]. Pass bar: on
  Guard 2 pages, wrong boxes down ≥ one third with unmatched lines not rising. Check Lain
  street (100 Guard 2 pages) and Tulsa 1922 separately.

**E7. Span-check failures: cause census, then a band split.**
- 357 pages fail the span check after a cut, 251 of them in the Green Books, the largest
  non-trivial bucket in the largest collection, and nothing explains it yet.
- First a cause census on the 251: the column count changes under a heading (a band), a picture
  or map, a spread, or a bad cut. If bands dominate, promote a minimal band split: cut the page
  at hoisted full-width headers, then run `column_breaks()` per band. That is the first slice
  of option C in `docs/plans/gutter-hoist-fix.md`.
- Judge: `hoist_harm.py` and `entry_placement.py` on the Green Books. Pass bar: span failures
  down by half, Green Books good ≥ the Phase 3 baseline.

**E8. Profile hygiene: spreads and pictures.**
- Go Guide spreads: add a portrait-aware path to `detect_spreads.py`, which today gates on
  aspect ratio. Sample 30 of the 260 candidate pages before building it. The Go Guide OCR was
  made with the retired `gemini-2.0-flash`, so a split page needs either a split of the
  existing text or new OCR (Q5).
- Picture mask in the profile: drop small boxes inside picture regions from the coverage
  profile only, not from alignment. This is the body-size refinement from Indra "Next" #3.
- Judges: `hoist_harm.py` and `entry_placement.py` on the Go Guide and the Green Books.

**E9. A learned region pass as header and picture mask, not as a line detector.**
- First arm: `docling-layout-heron` (RT-DETRv2, Apache-2.0, plain `transformers`) [10][11].
  Second arm: PP-DocLayoutV3 through its `transformers` safetensors port. Use that port, not the
  Paddle stack that hung on this Mac. It adds region reading order [12][13].
- Use the regions as the hoist allowlist (Section-header / Page-header / title) and as a
  picture mask. DocLayNet is built from modern documents [9], and nothing opened in this survey
  measures these models on historical directory columns. Expect merged or split text blocks on
  dense columns (an expectation, not a measurement), and do not use them for gutters.
- Licences: `hantian/yolo-doclaynet` weights are AGPL-3.0 [17]. DocLayout-YOLO's code is
  AGPL-3.0, while its DocLayNet weights on Hugging Face are tagged Apache-2.0, so using them
  still pulls in AGPL code [16]. The Lorya README, which prompted the idea, names neither
  DocLayNet nor a licence [20].
- If both arms fail: granite-docling-v2-2b, which writes block boxes on a 512 × 512 grid and
  runs on Apple silicon through MLX (the 500M card documents the same grid but only
  Transformers and vLLM) [14], then MinerU2.5-Pro stage 1 [15].
- Measure: Step 0, about 100 pages including the hoist set and dense pages, reporting region
  count and s/page. Stop at about 1 region per page or > 15 s/page on the M2. Step 1: run
  `hoist_harm.py` with the region rule **against N4**. Keep it only if it beats N4 by ≥ 5
  points of wrong-box rate, or lifts the Green Book good-box rate toward 91.1% as a picture mask.

**E10. Run alignment: one Gemini line covers 1–3 boxes.**
- Port the monotone DP in `reocr_pair.align()` as a flagged inner aligner in `_nw_lines`. In
  the first trial, do not change the aligned-JSON schema: split back onto per-line boxes. The
  sibling's gain (internal, unreproduced) was measured against its own earlier hybrid, not
  against 1:1 Needleman-Wunsch.
- Pass bar: wrong boxes −1 point on Tulsa or Tovey's, NY gold ≥ 96.3%, Green Books ≥ 91.1%
  good, and runtime < 1.5× on a 300-line page.

**E11. Entry roles from geometry (start vs run-over).**
- Mechanism: per column, take the modal left edge, a second margin seeded by name-led lines,
  and a per-volume indent calibrated with hysteresis (the sibling's `layout_roles()` and
  `calibrate_indent()`). Group a start line with the run-over lines below it, and give the entry
  the union box. Use the grouping as a soft extension of the name-only fallback, never as an
  ordering constraint. directoreadr concatenates multi-line entries by indentation the same way
  [57]. Indentation tokens carry most of the entry-separation signal in SODUCO's ablation:
  structural tokens alone 98.2%, text alone 96.4% [34].
- Pass bar: correct entry boxes +2 points on two indent-structured collections, wrong boxes
  not up more than 0.5 points, no change on the Green Books, false merges < 1%.

**E12. PP-OCRv6 text detection as a third line producer.**
- A new use of a model already explored: its recognizer was run in historical-ocr-eval and
  tied Surya, but its detector never ran. It is ONNX, Apache-2.0, and runs on CPU [27].
- Mechanism: a `tools/ppocr_lines.py` sibling of `indra_lines.py`, with the row join applied.
- Step 1, about 2 hours (estimate): compare box counts and median heights on the dense pages,
  and stop if it does not out-segment Surya. Pass bar: the same as Indra's (NY gold ≥ 99.6%,
  Tovey's ≤ 1.0% wrong, Green Books ≥ 91.1% good).

**E13. GutenOCR conditional detection to rescue `unplaced_entries`.**
- Query "where is <line_text>" and accept the answer only if it overlaps a Surya box or union
  of boxes. Conditional-detection F1 is 0.877 / 0.882 for 3B / 7B, on modern pages [26].
  Weights are `bevaya/GutenOCR-3B` / `-7B`, cc-by-nc-4.0.
- Run on Colab with about 300 unplaced entries. Pass bar: ≥ 90% of accepted rescues on the
  right printed line by hand check, ≥ 25% recovered, and a measured false-accept rate on
  entries that are already bound.

**E14 (last). A trained region detector on auto-labels.**
- A YOLO detector trained on few pages beats Kraken's region segmentation on small sets [18].
  American Stories trained YOLOv8m layout on 2,202 newspaper scans [19]. Neither result is on
  columns or directories.
- Only consider this if Phases 1–4 leave a residue. It needs 150–400 labelled pages (estimate)
  and must avoid labels from the binder it is meant to check.

### 4.3 Experiments that need Gemini spend (Josh's approval, Q1)

Cost, as an estimate: the recorded spend is $0.0057 a page for OCR and NER together, mostly
`gemini-3.1-flash-lite` on Flex, over 568 pages (`tools/report_cost.py output/ --by-model`,
2026-12-06). At that rate a 40-page pilot is well under a dollar. Tiles multiply the calls,
and a pilot on `gemini-3.8-flash` costs more; neither has been priced.

**P1. Column-break markers in the OCR prompt.** Ask the model to emit a sentinel line at each
column start and around full-width headings, then strip the markers before writing the `.txt`.
`_locate_column_start` would use the marker index when the marker count equals the gutter count.
The risk: the `[blank]` sentinel became a repetition attractor
(`docs/evidence/2026-09-02-ocr-token-burn/`), so `_output_issue()` must stay clean. Run on the
6 failing panel pages, the 4 completers and about 10 dense pages, on Flex. Pass bar: the
column path completes on ≥ 5 of 6 failing pages, wrong boxes −3 points on those pages, no new
degenerate pages, and stripped text identical on ≥ 98% of lines.

**P2. Column tiles.** Crop columns (later half-columns, cut at the whitest ink row) and OCR each
tile, so a Gemini line cannot cross a column. In the sibling, LightOn on half tiles reached
93.4% gold exact against Churro on whole pages at 91.5% (internal, unreproduced). That
comparison changed both the engine and the tiling, and Churro was worse on halves, so the
effect depends on the model. Arms: A, the existing whole-page text with no new calls; B,
column tiles; C, half tiles, only if B passes. Pass bar: wrong boxes −3 points (or −25%
relative) on the dense subset, gold line exact no worse than A by more than 0.5 points, seam
and edge loss ≤ 3%, reverts to whole-page halved, cost ≤ 1.3× A per page. It depends on E1: a
wrong gutter now cuts text.

**P3. Gemini `box_2d` entry and column boxes as a prior.** Gemini returns
`[ymin, xmin, ymax, xmax]` normalised to 0–1000 [21]. The only independent evidence on box
quality is one paper on 48 modern pages: Gemini 3.1 Flash-Lite gave good *line* boxes on
only 28 (58%), against 46 for Surya, often returning one box per paragraph. Its ink F1 (ink
covered by boxes and box area holding ink, a coverage measure, not placement) was 0.795
against Surya's 0.796 [22]. A directory entry is paragraph-sized, so ask for entry boxes and
column boxes in a separate call. Step 1 has no wiring: score the boxes against gold with
`entry_placement.py`. Pass bar: ≥ 85% of gold entries covered at IoU ≥ 0.5. Only then try a
soft bonus in `entry_binding.py` (dense-subset wrong boxes −2 points, refusals up ≤ 1 point).
Per-line Gemini boxes as a replacement for Surya + Needleman-Wunsch stay in Watch: the only
other benchmark is a vendor's, on forms [23].

**P4. LMDX-style line IDs in NER.** Give the model the aligned lines with IDs and have each
entry cite its lines. Drop citations whose text is not contained in the cited line. The entry's
box is then the union of its lines [25]. In LMDX's ablation, bare indices cost about 15 points
of F1, so use position tokens. The ID only helps when the aligned line is right, so this fixes
binder errors, not alignment errors. Free first step: bound the possible gain from existing
`unplaced_entries`, and stop if the gain is under 2% of entries.

### 4.4 Watch

- **Windowed or DP column-start search.** The premise is weak: the column path showed no gain
  where it already ran. Revisit after Phase 4.
- **Verbatim `line_text` in the default NER schema.** `line_text` already binds at F1 1.0.
  Free check on the morticians output before any paid NER run.
- **Gemini `box_2d` as a block-level gutter prior** [21]. P3 is the better-shaped version.
- **Skew estimation before the profile.** The sibling's `skew()`/`margin_skew()` rule turned
  3,547 of 7,917 pages and recovered 7 (internal, unreproduced). Only if a measurement of Surya
  box tilt shows ≥ 5% of city-directory pages over 0.5°. Per-band slanted gutters go with it.
- **IA hOCR line boxes as a free detector for archive.org volumes.** IoU 0.724 against Surya,
  and microfilm merges columns (historical-ocr-eval). IA sources only.
- **Left-edge tab-stop models** [6][7][8]. Tesseract's `tabfind.cpp` tunes these with
  `kAlignedFraction`, `kRaggedGutterMultiple` and `kMinEvaluatedTabs` [7]. Mostly redundant
  with N4 + E1, and fragile where wrapped indents are common.
- **Graph LM reading order over lines** [37]. GPU only, 93.5 s/page, and entries are not
  sentences.
- **Per-collection boundary rules at calibrate time (MUDIDI)** [36]. Cheap, prompt-only, and
  aimed at entry segmentation, not geometry.
- **SODUCO entry tagger** [34]. French weights with no licence. E11's heuristic first.
- **Orli** [28] and **kraken blla / dfine-kraken** [29]. bf16 / CUDA-leaning, trained for
  manuscripts. The Orli README's own base-model reading-order tau is 0.29. kraken itself is at
  7.3 on PyPI, past the "to become kraken 7.0" that dfine-kraken 0.4.4 describes.
- **Block-level VLM parsers**: dots.mocr [30], Infinity-Parser2 (its Flash model card warns of
  a "high probability of bounding box omission" on historical newspapers) [31], HunyuanOCR-1.5
  (its licence excludes the EU, UK and South Korea) [32], Nemotron Parse [33]. All give
  region-level output, the same slot E9 fills more cheaply.
- **Set-of-mark numbered boxes for Gemini** [24]. Evidence is on natural images. Marks
  occlude dense pages.
- **Cross-call disagreement as confidence** [40]. Doubles OCR cost and overlaps the
  box-vs-Surya check.
- **Linear-object detection for rules and leaders** [41]. Code not located.
- **Synthetic directory pages** [42]. Extend the ragged-right `_page()` test fixture first
  (that is gutter-hoist-fix step 1).
- **Newspaper layout sets** [43][44], **few-shot UNet++ line masks** [45], **silver labels from
  detector agreement**, and **FTD** [35] as a third external entry-box judge (see §6).

### 4.5 Considered and not a fit

- Entry-as-card with NuExtract3 [54]: needs entry segmentation first, so it is circular.
- Hungarian assignment in the binder: binding is a greedy global one-to-one assignment by
  descending score (`utils/entry_binding.py`). An optimal solve might differ, but it can also
  force second-best matches. Unmeasured, low expected value.
- Laypa [49]: detectron2 plus Java post-processing, installed through conda or Docker, and
  tested only on Ubuntu with an NVIDIA GPU. Apple silicon is not covered.
- Hi-SAM [48]: scene text, V100-only speeds.
- Voronoi / docstrum [53]: duplicates `hoist_harm.py`, and weak on lists.
- CTC transcript alignment [50]: handwriting, fixed-transcript assumption, duplicates the
  Surya-text check.
- Florence-2 [46] and Kosmos-2.5 [47]: no source opened evaluates either on dense or
  historical pages. The Florence-2-large card says its continued-pretrained checkpoint "might
  not be trained well", and the Kosmos-2.5 card warns of hallucination. Neither gives line
  boxes the slot needs that E9 or N5 does not already fill.
- MonkeyOCRv2-AS [52]: an encoder with no detection head.
- PP-DocLayoutV2 [55]: superseded by V3.
- HJDataset [51]: vertical Japanese, and the images are released only on request.
- AGPL YOLO + DocLayNet / DocLayout-YOLO [16][17]: region-only, and the code or weights are
  AGPL. Heron fills the slot.
- Left-edge clustering for edge-to-edge columns: dropped 64% of a page in the sibling.

## 5. Recommended sequence

Before any phase that re-aligns, back up `*_aligned.json` with tar, as was done for the
2026-09-04 alignment backup. Moving boxes changes `canvas_fragment`. Publishing waits until
the last aligner change has shipped (Phase 6).

For every arm, pin `entry_placement.py`'s reading layer to the baseline Surya and Indra lines,
so only the bound box changes. Otherwise an arm that swaps the lines (E3, E4) moves the
judge's idea of what is printed along with the treatment.

### Phase 0: baseline (no pipeline code)

- **Change:** review the saved scripts in `docs/evidence/2026-12-06-column-census/`, and
  recompute every §2.1–2.2 number from one page set. Run `tools/indra_lines.py` on every collection a pass bar names (N1). Build the error
  budget (N1). Freeze the Tulsa no-gold fixture. Label column count and gutter x-intervals on
  about 150 stratified pages (§6, Q2). Re-align and re-bind the breweries into a scratch copy
  (N3).
- **Files:** evidence folder only. Mirrors and scratch copies under `output/`.
- **Judge:** `entry_placement.py` on the breweries and every mirrored collection; the fixture.
- **Pass bar:** Tovey's wrong boxes ≤ 9% in the scratch copy. The error budget accounts for
  every scored entry once.
- **Cost:** CPU only, plus about an hour of labelling (estimate).
- **Rollback:** none needed; nothing in production changes.
- **Status (2026-12-08): done except the labels.** Results and commands:
  `docs/evidence/2026-12-07-phase0-baseline/README.md`.
  - Census recomputed and validated (§2.1–2.2 updated).
  - Indra mirrors for all 10,515 census pages.
  - The error budget, on 341,515 entries: 37,278 (10.9%) under today's `main`, against
    63,964 (18.7%) for the boxes on disk.
  - The fixture was rebuilt on pages where the gutter hoist fires, 173 pages across Tulsa,
    the Green Books and Morticians, rather than random Tulsa pages, because Tulsa holds only
    59 of the 450 lines option A would fix.
  - N3: Tovey's re-bound is 8.97%, so the bar passes by 6 entries.
  - The label page (175 pages, with Guard 2 and locate-fail strata added) is built and tested.
    It waits on Q2.
  - Found on the way: `tools/patch_canvas_fragments.py` keeps a refused entry's old box (375
    stale boxes on Tovey's). Local Tovey's entries were never re-bound after the 2026-11-18
    re-align.
- **What the budget says about the order.** By the measured arms, Phase 1 nets +4,439 entries
  and Phase 2 +9,445 (+15,099 with the join). But **re-aligning and re-binding every
  collection with today's `main` is worth 26,686**, more than both, and needs only the
  `patch_canvas_fragments.py` fix. That belongs in Phase 6. Upper bounds for Phases 3–4
  overlap, and are in `budget/README.md`. Most of the budget (53.5%) sits on no-gutter pages,
  which no gutter phase touches directly.
- **Which objective governs.** A phase's pass bar uses the good share and wrong + weak among
  placed entries. The budget (wrong + weak + unplaced) sizes and ranks. That follows the
  binder's rule that a confidently wrong box is worse than none (CLAUDE.md, "Entry binding").
  The two disagree only on the cascade on the Green Books, where it places more entries in
  narrower boxes.

### Phase 1: split rows (N2)

- **Change:** `join_rows` in production behind a flag. First run join-only (mask off) on Tulsa
  street pages, the Green Books, the breweries, the gold panel and the dense pages; decide from
  that whether the body-size mask goes with it.
- **Files:** a small `utils/` module that the evidence `common.py` also imports, called in
  `align_image()` **before** `filter_short_lines()` (~line 1468), as the measured arm does,
  with the Gemini-text parse hoisted above it. Add a `--join-rows` flag, default off, plus
  tests. `join_rows` needs the page's Gemini lines, which `align_image()` parses only after
`plan_columns()` today, so that parse moves up.
- **Judge:** `entry_placement.py` (Tulsa street pages, Green Books, breweries, polk1917,
  polk1925, polk1933bk); `gold_panel.py`; a spot check on Guard 2 pages for joins across a
  gutter.
- **Pass bar:** Tulsa street pages ≤ 9% wrong, as a share of placed entries. Green Books ≥
  90.3% good and ≤ 1.7% wrong (today's unmasked baseline; 91.1% is mask + join). Gold ≥ 96.3%.
  Breweries within ±0.5 points. No dense page loses gold rows.
- **Join-only, measured in Phase 0** (`surya_join` in the error budget, in memory):
  - Tulsa street pages: 15.8% → **7.9%** wrong, so the bar is met. That beats mask + join
    (8.3%), so **the mask need not ship with the join**.
  - Green Books: 90.8% good, 1.5% wrong, so the bar is met.
  - Overall: wrong + weak among placed falls from 8.7% to 7.3%, and good rises from 76.9% to
    78.6%.
  - Since run, mask off (2026-12-08): the gold panel scores 96.3% (96.4% without the join),
    so the bar is met with no margin; no dense page loses gold rows; the breweries are within
    ±0.5 points on 11 of 12 volumes, with Tovey's `1c3611d0` outside (11.31% → 11.91% wrong,
    15 entries net across 11 pages worse and 6 better). Commands and per-volume tables:
    `docs/evidence/2026-12-08-join-rows/`.
  - "22.1%" is the published boxes' wrong share over **all** street entries (4,835 of 21,902).
    Its run was never committed (`budget/README.md`).
- **Status (2026-12-15): shipped behind `--join-rows`, off by default** (PR #20). `join_rows`
  lives in `utils/row_join.py`, which the evidence `common.py` imports, so what ships and what
  was measured cannot drift; `align_image()` calls it after
  `_expand_multiline_surya_lines()`, before the short- and margin-line filters.
  `join_equivalence.py` compares production against the measured arm on all 10,359 census
  pages and finds them identical, flag off and on, so Phase 0's `surya_join` numbers are this
  code's numbers. `possible_column_merge` counts Surya's lines through the same filters and
  column plan as the flag-off path, so the join cannot flag pages for `--retry-merged` on its
  own. `tools/compare_alignments.py` refuses joined alignments (it looks boxes up in
  `*_surya.json`, where a joined box does not exist). The plumbing reaches `main.py`,
  `pipeline ocr`, `pipeline guided` and the Flask app. Open, deliberately unchanged because
  either change requires rerunning the budget and every judge: do not join one-word pieces
  across a wide gap (2 of the 24 widest-gap Guard 2 joins cross a gutter) and do not join onto
  a label that spans several rows (Tovey's `0063`).
- **Cost:** CPU.
- **Rollback:** flag off.

### Phase 2: line detector per collection (N5, needs Q3)

- **Change:** the cascade in the line stage for collections where it beats Surya, Surya for the
  Green Books; the choice recorded per collection in `pipeline_state.json`. This is "Next" #5
  of the Indra README, scoped per collection.
- **Files:** `tools/indra_lines.py` promoted to a pipeline stage, `common.cascade_pick` moved
  out of the evidence folder, `main.py` stage wiring.
- **Judge:** `entry_placement.py` per collection, against the Indra README's bar; `gold_panel.py`.
- **Pass bar:** per collection, wrong + weak no worse than Surya after Phase 1, and better on
  at least one of Tulsa street pages or Tovey's. The good share must not fall either.
  In Phase 0 the cascade lowered it on the Green Books (90.3% → 87.1%) even as it cut their
  budget, which is why they stay on Surya.
- **Cost:** CPU (Indra 0.6–0.9 s/page) plus Surya on fallback pages.
- **Rollback:** per-collection setting back to Surya.

### Phase 3: headers, gutters and gutter-crossing boxes (N4, E1, E2)

- **Change:** option A in `is_header()`, tests first. Then the E1 bake-off, behind a flag in
  `plan_columns()`. Then E2.
- **Files:** `pipeline/align_ocr.py`, `tests/test_column_partition.py`, and
  `utils/column_utils.py` only if a bake-off arm graduates.
- **Judge:** pytest; `hoist_harm.py`; the Phase 0 labels; the inversion harness on Guard 1 pages
  that switch path; the fixture; `entry_placement.py` and
  `audit_entry_bindings.py --resolve coverage` on every mirrored collection.
- **Pass bar (N4):** `fixed` ≥ 400 and `broken` ≤ 43, as `hoist_harm.py` defines them (the
  naive counterfactual's numbers; tighter only if option A's own run justifies it). Switching
  pages no worse on inversion and unmatched lines, or else Guard 1 stays on the old hoist set
  and that is recorded. No collection's wrong-box rate up > 0.3 points. **E1, E2:** as stated
  there.
- **Cost:** CPU.
- **Rollback:** revert the commit or turn the flag off; restore the backup.

### Phase 4: dense pages and the remaining branches

Each item ships alone, in the order the error budget gives, re-ranked after each. The
default order: E3 Surya on strips (mirror), E4 pre-check and ink-pitch split (mirror), E5
guide-word seeds, E6 Guard 2 row split after its cause census, E7 span-fail census and band
split, E8 Go Guide spreads.

- **Files:** `pipeline/align_ocr.py`, `utils/column_utils.py`, `pipeline/detect_spreads.py`,
  and new mirror tools.
- **Judge:** each experiment's own pass bar, plus the column metrics of §6 on the dense stratum.
- **Cost:** CPU; Surya on MPS for E3 and for queens1933 and Doggett, which have no local
  `*_surya.json`.
- **Rollback:** each item is behind a flag or in a mirror directory.

### Phase 5: Gemini pilots (needs Q1)

- **Change:** P1, then P2 arm B, then P3 step 1, and P4 only after its free check. 20–40 pages
  each on Flex, all on pages that still revert after Phase 4.
- **Judge:** as listed for each pilot.
- **Cost:** Gemini Flex; under a dollar per pilot at the recorded flash-lite rate (estimate,
  §4.3).
- **Rollback:** pilot outputs live in scratch copies. The production OCR is untouched.

### Phase 6: publish, then only if a residue remains

- **First, fix `tools/patch_canvas_fragments.py`'s refusal branch.** It must reset a refused
  entry to the bare canvas URI and write `unplaced_entries`, as `extract_entries.py` does, and
  needs a test that starts from a stale `#xywh` box. Without it, a re-bind keeps every
  refused entry's old box: 375 on Tovey's. Details in
  `docs/evidence/2026-12-07-phase0-baseline/brewery-realign/binder_gap.md`. Check whether the
  brewery-guides site's 2026-11-22 re-bind (`c2116d1`) left stale boxes the same way.
- **Publish once:** re-align and re-bind the published collections on the final `main`. Phase
  0 measured this step alone at 26,686 fewer budget entries across the scored collections,
  more than any phase. If the later phases stall, consider doing it early. Patch
  the brewery-guides site in place. Republishing green-books first needs a call on the open
  decision in `alignment-audit-2026-09-04.md` (green-books branch `alignment-rebind-csvs`),
  whose last measurement was +52 placements for about 12,800 thumbnail regenerations (Q6).
- **Residue:** E9 (region pass), E10 (run alignment), E11 (entry roles), E12 / E13
  (alternative producers and rescuers), E14 last. Each one is compared against the state after
  Phase 4, not against today's `main`.

## 6. Measurement

| judge | answers | blind spot |
|---|---|---|
| `docs/evidence/2026-11-17-indra-lines/entry_placement.py` | Is the entry's box on the printed text that names it? **The arbiter for anything that moves boxes.** | Lenient for tall multi-line boxes and same-surname neighbours, so Surya on Tovey's looks better than it is. **Scores only pages with an Indra mirror** (`compare_detectors.eligible_pages()`). Reads "what is printed" from detector lines, so the reading layer must be pinned across arms. |
| `gold_panel.py` (same folder) | Share of gold lines placed, for any detector | 39 pages, left columns only, never column 3, 80% Surya-seeded, unpublished |
| `docs/evidence/2026-10-17-column-alignment-panel/placement_panel.py` | The same panel with Surya boxes | Cannot score Indra. Cannot see lines Surya merged. polk1917 and mb1931 flagged (partly region-level Surya). |
| `box_vs_surya.py`, `tools/compare_alignments.py` | No gold: does the Gemini text at the box match Surya's own reading? | Self-referential. Weak Surya text reads as failure. Thresholds differ (0.5 vs 0.40). Unfair between detectors. |
| `docs/evidence/2026-09-22-gutter-hoist/hoist_harm.py` | Mid-page hoists and their cost | Noisy at 0.6. Ordinary column lines score only 68.7%. |
| Inversion harness (`docs/evidence/2026-09-04-column-selection-criterion/`) | Column path vs whole-page order | 12% gap rule sees one column on 27 of 80 Tulsa 1922 pages. Circular when it is also the selector. |
| `tools/audit_entry_bindings.py` | Refusals, `text_zero` | Compares against the Gemini text at the box, so a box on the wrong printed line passes. |
| `compare_detectors.py` | Clean / borderline / failing pages per detector | On Tulsa the same check both picks and judges. |
| Census (Phase 0) | Which `plan_columns()` branch each page takes | Not placement. `validate_census.py` measures the `_alignment_cost` pick in memory (643 of 1,191), not what is on disk. Branches come from Surya lines, so a collection switched to the cascade (Phase 2) needs its census re-run on the mirror lines before Phases 3–4 are re-ranked. |
| Error budget (Phase 0) | Where the wrong, weak and unplaced entries are, by collection and branch | Inherits `entry_placement.py`'s blind spots and its mirror requirement. |
| Column labels (Phase 0) | Is the gutter in the right place, is the column count right, how often does a single-column page get a false gutter? | Gutter x only; says nothing about boxes. |
| historical-ocr-eval: tresp%, fit%, `box_truth.py`, `detection_recall.py` | Trespass, box fit, unbiased region truth, missed lines | 10-region pilot. Surya detection recall never counted. |

**Minimum new gold for column order on 4–6-column pages.** Today no judge can score column 3
or higher. Start with the cheap labels; box lines by hand only if a later arm needs it.

1. **Column labels, Phase 0 (about an hour, estimate).** Column count and gutter x-intervals on
   about 150 thumbnails, stratified across: no gutter found, narrow-profile-only gutter,
   x1-gap disagreement, Guard 1, span fail, and about 30 dense 4–6-column pages (polk1917,
   polk1925, queens1933, polk1933bk, Trow; queens1933 has no Surya lines yet, and only 42
   dense-volume pages have them, so the dense stratum is drawn from those). This answers which gutter detector is right,
   measures false gutters on single-column pages, and serves as E1's 60-page column-count check.
2. **Column order from labels plus existing text.** Add `column_idx` (the label's interval that
   contains each gold box) and `order_in_col` (the gold transcription order, spot-checked) to
   the panel rows, and the same for the dense pages from their gold transcription order.
3. **Report three numbers, stratified by column count.** Column-assignment accuracy: the
   aligned box lies inside the gold column's x interval. Successor-edge accuracy, the line-level
   reading-order metric of [37]. Normalised order edit distance per page, the "Read Order Edit"
   form in [38]. Like the panel, these print counts and page names only.
4. **Hand-boxed lines (optional, 1–2 days for 10–15 pages, estimate).** Only if E3, E4 or P2
   need line-level truth beyond the panel. Follow `box_truth.py`'s rules: one box per printed
   line, never across a gutter, a wrapped line is two boxes.

Optional: FTD [35] as a third external judge with human-corrected entry boxes on unfamiliar
layouts. It drops entries that span columns, so it under-tests exactly the hoist cases.

## 7. Questions for Josh

1. **Gemini spend on Phase 5.** Which pilots are approved: P1 markers (~20 pages), P2 tiles
   (20–30 pages, up to 3 arms), P3 `box_2d` (~40 pages, separate calls), P4 NER line IDs (needs
   a prompt change)? At the recorded flash-lite Flex rate ($0.0057 a page for OCR and NER) each
   is under a dollar (estimate); tiles and a `gemini-3.8-flash` arm cost more. Without
   approval, Phase 5 is skipped.
2. **Labelling.** Will you label column count and gutter x on about 150 thumbnails (about an
   hour, estimate) for Phase 0? It decides the gutter bake-off and gives the first column-3+
   gold. Hand-boxing 10–15 dense pages (1–2 days, estimate) is a separate, later ask.
3. **Indra in production outside the Green Books.** Ship the cascade (Phase 2) for the
   collections where it is measured ahead of Surya? Its weights are a modified OpenRAIL-M
   licence: free for research and personal use, not to be used competitively with Datalab's API.
4. **Other licences** for research runs: AGPL (Ultralytics, DocLayout-YOLO code), cc-by-nc
   (GutenOCR), the Tencent community licence (excludes EU/UK/KR). The default assumed here is
   Apache/MIT only, plus Indra if Q3 is yes.
5. **Go Guide spreads.** If E8 splits them, is new Gemini OCR on those pages acceptable, since
   the originals came from the retired model? Or should the existing page text be split
   instead?
6. **Republishing.** Publish once after Phase 4 (the default here), or after each phase? And for
   green-books, what gain clears the audit's open decision, which last found +52 placements not
   worth about 12,800 thumbnail regenerations?

Default without a veto: a winning gutter rule stays a `plan_columns()` flag and does not change
`surya_detect`'s column-count report until it has run on every mirrored collection.

## 8. References

Only sources that were opened and supported the claim they are used for. Internal ideas cite
repo paths in the text.

1. F. Shafait. *Geometric Layout Analysis of Scanned Documents* (dissertation). TU Kaiserslautern, 2008. https://kluedo.ub.rptu.de/files/2008/shafait-dissertation.pdf. Used for: whitespace cuts, adapted to line boxes (N4); Baird sort key and empty rectangles (E1 variant); UW-III comparison.
2. T. M. Breuel. *Two Geometric Algorithms for Layout Analysis*. DAS 2002. https://static.aminer.org/pdf/PDF/000/140/219/two_geometric_algorithms_for_layout_analysis.pdf. Used for: maximal-empty-rectangle gutters and their evaluation rules (E1 variant).
3. T. Breuel et al. *ocropus-gpageseg* (DUP-ocropy, Apache-2.0, archived), 2014. https://raw.githubusercontent.com/ocropus-archive/DUP-ocropy/master/ocropus-gpageseg. Used for: column separators and black vertical rules (E1 add-on).
4. Palfray, Hébert, Nicolas, Tranouez, Paquet. *Logical segmentation for article extraction in digitized old newspapers*. arXiv, 2012. https://arxiv.org/abs/1210.0999. Used for: vertical separators as a layout cue (E1 add-on).
5. P. Schneider. *Combining Morphological and Histogram based Text Line Segmentation in the OCR Context*. J. Data Mining and Digital Humanities, 2021. https://arxiv.org/html/2103.08922v4. Used for: projection-based line split and its limits (E4).
6. R. Smith. *Hybrid Page Layout Analysis via Tab-Stop Detection*. ICDAR 2009. https://research.google/pubs/hybrid-page-layout-analysis-via-tab-stop-detection/. Used for: left-edge tab-stop models (Watch).
7. Tesseract contributors. `src/textord/tabfind.cpp` (Apache-2.0). https://raw.githubusercontent.com/tesseract-ocr/tesseract/main/src/textord/tabfind.cpp. Used for: `kAlignedFraction`, `kRaggedGutterMultiple`, `kMinEvaluatedTabs` (Watch).
8. NYU / NYPL Space/Time. *New York City Directories Extracted Persons Entries, 1850–1890, DetailedGuide*, and `nypl-spacetime/hocr-detect-columns` (MIT, 2017). https://archivefda.dlib.nyu.edu/bitstream/2451/61521/84/DetailedGuide.md. Used for: left-corner clustering and indent attachment (Watch).
9. Pfitzmann, Auer, Dolfi, Nassar, Staar. *DocLayNet: A Large Human-Annotated Dataset for Document-Layout Analysis*. arXiv, 2022. https://arxiv.org/abs/2206.01062. Used for: the 11-class label set and its modern-document sources (E9).
10. Livathinos, Auer, Nassar et al. *Advanced Layout Analysis Models for Docling*. arXiv, 2025. https://arxiv.org/abs/2509.11720. Used for: heron / egret models and CPU/Apple runtimes (E9).
11. docling-project. *docling-layout-heron* model card (Apache-2.0). Hugging Face, 2026. https://huggingface.co/docling-project/docling-layout-heron. Used for: first arm of E9.
12. PaddlePaddle. *PP-DocLayoutV3_safetensors* model card (Apache-2.0). Hugging Face, 2026. https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors. Used for: transformers-native region and order pass (E9).
13. Cui, Gao, Wang et al. *RT-DocLayout: Real-Time End-to-End Document Layout Analysis with Reading Order in the Wild*. arXiv, 2026. https://arxiv.org/abs/2606.23344. Used for: PP-DocLayoutV3 mechanism, 33M parameters (E9).
14. IBM Granite / Docling team. *granite-docling-v2-2b* model card and its `-mlx` port (Apache-2.0); *granite-docling-v2-500m* model card; technical report arXiv 2611.37727. Hugging Face, 2026. https://huggingface.co/ibm-granite/granite-docling-v2-2b, https://huggingface.co/ibm-granite/granite-docling-v2-2b-mlx, https://huggingface.co/ibm-granite/granite-docling-v2-500m. Used for: 512-grid block boxes and the MLX path (2b); the 500M's runtimes (E9 fallback).
15. Wang, He, Ouyang et al. *MinerU2.5-Pro: Pushing the Limits of Data-Centric Document Parsing at Scale*. arXiv, 2026, and model card. https://arxiv.org/abs/2604.04771. Used for: two-stage layout-then-crop fallback arm (E9).
16. Zhao, Kang, Wang, He. *DocLayout-YOLO*. arXiv, 2024. https://arxiv.org/abs/2410.12628; code AGPL-3.0, https://github.com/opendatalab/DocLayout-YOLO; DocLayNet weights tagged Apache-2.0, https://huggingface.co/juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained. Used for: licence split between code and weights (E9, not a fit).
17. hantian. *yolo-doclaynet* model card (AGPL-3.0). Hugging Face, 2026. https://huggingface.co/hantian/yolo-doclaynet. Used for: AGPL status of these YOLO DocLayNet checkpoints.
18. T. Clérice. *You Actually Look Twice At it (YALTAi)*. arXiv, 2022 / JDMDH 2023. https://arxiv.org/abs/2207.11230. Used for: few-shot YOLO region detection (E14).
19. Dell, Carlson, Bryan et al. *American Stories: A Large-Scale Structured Text Dataset of Historical U.S. Newspapers*. arXiv, 2023. https://arxiv.org/abs/2308.12477. Used for: YOLOv8m layout on historical newspapers (E14).
20. UNDP Serbia. *lorya_* README. GitHub, 2025–26. https://github.com/UNDP-Serbia/lorya_. Used for: origin of the region-detector idea; names no DocLayNet or licence.
21. Google. *Image understanding* (bounding boxes, `box_2d`), Gemini API docs, 2026. https://ai.google.dev/gemini-api/docs/image-understanding. Used for: box format only (P3, Watch).
22. Alsubhi, Alhusayni, Gharawi et al. *Evaluating Cloud and Self-Hosted OCR Systems for Arabic, English, and French Documents*. arXiv, 2026. https://arxiv.org/abs/2610.25235. Used for: Gemini 3.1 Flash-Lite box quality vs Surya, and the ink F1 definition (P3).
23. C. K. Loan (John Snow Labs). *BBox OCR Benchmark*. 2026. https://www.johnsnowlabs.com/bbox-ocr-benchmark-1-out-of-15-including-every-frontier-api/. Used for: per-line Gemini boxes evidence, forms only (P3).
24. Yang, Zhang, Li, Zou, Li, Gao. *Set-of-Mark Prompting Unleashes Extraordinary Visual Grounding in GPT-4V*. arXiv, 2023. https://arxiv.org/abs/2310.11441. Used for: numbered-box prompting (Watch).
25. Perot, Kang, Luisier et al. *LMDX: Language Model-based Document Information Extraction and Localization*. arXiv 2023 / ACL Findings 2024. https://arxiv.org/abs/2309.10952. Used for: line-ID grounding and containment check (P4).
26. Heidenreich, Elliott, Dinica, Getachew. *GutenOCR: A Grounded Vision-Language Front-End for Documents*. arXiv, 2026. https://arxiv.org/abs/2601.14490. Used for: conditional detection rescuer (E13).
27. PaddlePaddle. *PP-OCRv6_medium_det* model card and `_onnx` export (Apache-2.0). Hugging Face, 2026. https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det. Used for: third line producer (E12).
28. B. Kiessling. *End-to-End Text Line Detection and Ordering* (Orli). arXiv, 2026; repo `mittagessen/orli` (Apache-2.0). https://arxiv.org/abs/2606.04166. Used for: Watch.
29. B. Kiessling. *kraken* (Apache-2.0), GitHub 2026, https://github.com/mittagessen/kraken; *dfine-kraken* 0.4.4, PyPI, https://pypi.org/project/dfine-kraken/; kraken 7.3, https://pypi.org/project/kraken/. Used for: Watch.
30. rednote-hilab. *dots.mocr* model card (MIT) and *Multimodal OCR: Parse Anything from Documents*, arXiv 2603.13032, 2026. https://huggingface.co/dots-studio/dots.mocr. Used for: Watch.
31. Huang, Huang, Ren et al. *Infinity-Parser2 Technical Report*. arXiv, 2026, https://arxiv.org/abs/2607.07836; *Infinity-Parser2-Flash* model card (Apache-2.0), https://huggingface.co/infly/Infinity-Parser2-Flash. Used for: Watch (box omission on dense historical newspapers, from the model card).
32. Tencent. *HunyuanOCR-1.5: Making Lightweight OCR VLMs Faster and Better*. arXiv, 2026, https://arxiv.org/abs/2607.04884; *HunyuanOCR* model card and LICENSE, https://huggingface.co/tencent/HunyuanOCR, https://huggingface.co/tencent/HunyuanOCR/blob/main/LICENSE. Used for: Watch (licence territory, from the LICENSE).
33. NVIDIA. *NVIDIA Nemotron Parse 1.1*. arXiv, 2025. https://arxiv.org/abs/2511.20478. Used for: Watch.
34. Duménieu, Carlinet, Abadie, Chazalon. *Entry Separation using a Mixed Visual and Textual Language Model: Application to 19th century French Trade Directories*. arXiv, 2023. https://arxiv.org/abs/2302.08948. Used for: indentation tokens (E11, Watch).
35. Abadie et al. (SODUCO). *A Dataset of French Trade Directories from the 19th Century* (CC BY 4.0). Zenodo, 2022. https://zenodo.org/records/6394464. Used for: optional external entry-box judge (§6).
36. Setiawan, Khishigsuren, Agarwal, Pit, Mahmudi, Vylomova. *MUDIDI: A Two-Stage Framework for Multilingual Dictionary Digitization with Language Models*. arXiv, 2026. https://arxiv.org/html/2606.09435v1. Used for: per-collection parse rules (Watch).
37. Hakim, Gogawale, Ventura et al. *Reading Order Inference for Complex Document Layouts*. arXiv, 2026. https://arxiv.org/abs/2607.01018. Used for: successor-edge metric (§6); graph reading order (Watch).
38. opendatalab. *OmniDocBench* (code Apache-2.0, data research-only). CVPR 2025. https://github.com/opendatalab/OmniDocBench. Used for: Read Order Edit metric (§6).
39. J. R. Fonseca Cacho. *Word-Level Alignment of OCR and Ground Truth under Zoning and Reading-Order Errors*. arXiv, 2026; repo `SniperJF/zone-robust-ocr-align` (Apache-2.0). https://arxiv.org/abs/2611.13752. Used for: column-interleaving stress protocol (E6).
40. Archibald, Martinez. *Improving MLLM Historical Record Extraction with Test-Time Image Augmentations*. arXiv, 2025. https://arxiv.org/abs/2509.09722. Used for: Watch.
41. Bernet, Chazalon, Carlinet, Bourquelot, Puybareau. *Linear Object Detection in Document Images using Multiple Object Tracking*. ICDAR 2023. https://arxiv.org/abs/2305.16968. Used for: Watch.
42. Monnier, Aubry. *docExtractor: An off-the-shelf historical document element extraction*. ICFHR 2020. https://arxiv.org/abs/2012.08191. Used for: Watch (synthetic pages).
43. Schultze, Kerkfeld, Kuebart, Weber, Wolter. *Chronicling Germany: An Annotated Historical Newspaper Dataset*. arXiv, 2024. https://arxiv.org/abs/2401.16845. Used for: Watch.
44. NewsEye / READ. *BnF article segmentation training set* (CC BY 4.0). Zenodo, 2021. https://zenodo.org/records/4600636. Used for: Watch.
45. Sterzinger et al. *Few-Shot Connectivity-Aware Text Line Segmentation in Historical Documents*. ACPR 2025. https://arxiv.org/abs/2508.19162. Used for: Watch (code has no licence).
46. Xiao et al. *Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks*. arXiv, 2023, https://arxiv.org/abs/2311.06242; *Florence-2-large* model card (MIT), https://huggingface.co/microsoft/Florence-2-large. Used for: not a fit.
47. Lv, Huang, Chen et al. *KOSMOS-2.5: A Multimodal Literate Model*. arXiv, 2023, https://arxiv.org/abs/2309.11419; *kosmos-2.5* model card (MIT), https://huggingface.co/microsoft/kosmos-2.5. Used for: not a fit (hallucination warning).
48. Ye, Zhang, Liu et al. *Hi-SAM: Marrying Segment Anything Model for Hierarchical Text Segmentation*. IEEE TPAMI, 2024. https://arxiv.org/html/2401.17904v2. Used for: not a fit.
49. KNAW HuC. *Laypa* (MIT). GitHub, 2026. https://github.com/knaw-huc/laypa. Used for: not a fit (tested platforms, install route).
50. Peer, Scius-Bertrand, Fischer. *CTC Transcription Alignment of the Bullinger Letters*. arXiv, 2025. https://arxiv.org/html/2508.07904v1. Used for: not a fit.
51. Shen, Zhang, Dell. *A Large Dataset of Historical Japanese Documents with Complex Layouts* (HJDataset). arXiv, 2020, https://arxiv.org/abs/2004.08686; project page, https://dell-research-harvard.github.io/HJDataset/. Used for: not a fit (images on request, from the project page).
52. Yuliang-Liu. *MonkeyOCRv2* README. GitHub, 2026. https://github.com/Yuliang-Liu/MonkeyOCRv2. Used for: not a fit (encoder only, scene-text detection results).
53. Gardella, Ramirez. *Voronoi Diagrams for Page Segmentation*. IPOL, 2026. https://www.ipol.im/pub/art/2026/591/. Used for: not a fit.
54. NuMind. *NuExtract3* model card (Apache-2.0). Hugging Face, 2026. https://huggingface.co/numind/NuExtract3. Used for: not a fit (entry-as-card).
55. PaddlePaddle. *PP-DocLayoutV2* model card (Apache-2.0). Hugging Face, 2026. https://huggingface.co/PaddlePaddle/PP-DocLayoutV2. Used for: not a fit (superseded).
56. Akyon, Altinuc, Temizel. *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection* (SAHI). arXiv, 2022. https://arxiv.org/abs/2202.06934. Used for: slicing before detection (E3).
57. Bell, Marlow, Wombacher, Hitt, Parikh, Zsom, Frickel. *Automated data extraction from historical city directories: The rise and fall of mid-century gas stations in Providence, RI*. PLOS ONE, 2020. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0220219. Used for: directoreadr's column chop at ink dips and entry chop at ink rows, both clustered with mean shift, and indent-based entry concatenation (E1, E4, E11).
58. Datalab. *Indra OCR* README, License section (code Apache-2.0, weights modified OpenRAIL-M). GitHub, 2026. https://github.com/datalab-to/indra. Used for: Indra licence terms (N5, Q3).
