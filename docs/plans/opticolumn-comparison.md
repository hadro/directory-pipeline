# Review: what to borrow from the Opticolumn Toolkit

**Status:** Recommendations, with a TODO list at the end. No code written; nothing here is
committed to.

> **What this is:** a review of the [Opticolumn Toolkit](https://aweymo-ui.github.io/opticolumn-toolkit/)
> (Andrew Weymouth, University of Idaho Library; MIT licence) against this repo and the
> sibling [`city-directory-extraction`](../../../city-directory-extraction) repo. Created
> 2026-12-05.
>
> **Reviewed at** (shallow clones of `main`). The `opticolumns:` and `book_scan:` citations
> below are paths at these commits:
>
> - [`Scholarly-Projects/opticolumns`](https://github.com/Scholarly-Projects/opticolumns)
>   `d267bc9` (2026-10-05). The multi-column newspaper tool, and the source of nearly
>   everything worth taking.
> - [`Scholarly-Projects/opticolumn`](https://github.com/Scholarly-Projects/opticolumn)
>   `921aa02` (2026-10-21).
> - [`Scholarly-Projects/opticolumn_book_scan`](https://github.com/Scholarly-Projects/opticolumn_book_scan)
>   `1debd24` (2026-10-21).
> - [`aweymo-ui/opticolumn-toolkit`](https://github.com/aweymo-ui/opticolumn-toolkit)
>   `b929a40` (2026-11-09), the site's source.
> - The `surya-ocr==0.17.1` wheel from PyPI, for the claim in §1.
>
> **Sourcing caveat:** the writing session's network policy blocked the site itself
> (`aweymo-ui.github.io`), so its home page was read from `index.md` in the site repo.
> `opticolumn_editor` stays private until a 2026 grant ends. The journal article (Hastings and
> Weymouth, *Collections*, June 2026) and the OSF accuracy survey (osf.io/9f483) were not read,
> so the toolkit's accuracy claims below are quoted, not checked.

---

## TL;DR

**Don't adopt the toolkit.** It takes PDFs in and writes PDF/A out, it recognises text with
TrOCR, and this repo's OCR is already better than that. **Borrow three techniques from
`opticolumns/script.py`.** Each one lands on a problem this repo already has open.

| # | Recommendation | Repo | Tier | Touches |
|---|---|---|---|---|
| 1 | Surya line detection on column crops, for the pages it under-segments | pipeline | 1 | new `tools/` script, `run_surya_ocr.py`, a flag in `align_ocr.py` |
| 2 | A column-span rule and precedence order for the gutter hoist | pipeline | 1 | `plan_columns()`, `gutter-hoist-fix.md` |
| 3 | An ink-coverage audit | pipeline | 1 | new `tools/audit_ink_coverage.py` |
| 4 | Printed column rules as exact gutters | pipeline | 2 | `utils/column_utils.py` |
| 5 | Ink coverage per column over IA's word boxes, before GPU time | city-directory-extraction | 2 | `data_prep/reocr_books.py` |
| — | Deskew gate with an affine map back; a spine finder | pipeline | 3 | only if Lorya #9 goes ahead or spread detection misfires |

---

## What the toolkit is

Every tool reads PDFs from a folder `A` and writes PDF/A files with an invisible text layer to
`B`. `review.py` writes side-by-side JPEGs to `C`, and `report.py` writes an accuracy CSV to
`D`. Settings are module constants you edit. There are no tests, and
`opticolumns/legacy_drafts/` holds 20 earlier versions of the script. There is no IIIF, ALTO,
hOCR or PAGE support.

- **opticolumn**: Kraken BLLA segmentation and TrOCR, for handwriting and mixed material.
- **opticolumns**: newspapers. Per page (`process_page()`, `opticolumns:script.py:2724`):
  1. Flatten the paper tone and erase printed rules.
  2. Run Surya layout on overlapping tiles at about 100 DPI, and merge the tiles.
  3. Run Surya line detection on each region crop.
  4. Read with one TrOCR model. Read three probe lines per region first; on a low-confidence
     page, drop the regions whose probes fail.
  5. Order the regions with a column model and pairwise precedence rules.
  6. Run a coverage audit, and write one QA row per page to a CSV.
- **opticolumn_book_scan**: two-page spreads. It finds the spine, deskews each side, sharpens
  the zone near the spine, and relaxes confidence thresholds there.

**Claims:** "85–95% accuracy benchmarks"; and +41.66 percentage points of word-level accuracy
over the previous Adobe Acrobat text layer (1.96×), on a random 3,200-word survey in August 2026.
`report.py` measures accuracy by counting dictionary words, not against ground truth.

---

## 1. Surya line detection on column crops

**Opticolumns:** `collect_region_lines()` (`opticolumns:script.py:1591`) crops each text region
with 12 px of padding (`DET_PAD`). It runs `DetectionPredictor` on the crops and shifts the boxes
back into page coordinates.

**Here:** `pipeline/run_surya_ocr.py:129` runs detection on whole pages.

**Why it may matter.** The placement errors left after 0.3 sit on dense pages where Surya
under-segments (`docs/evidence/2026-11-17-indra-lines/`). On the 2026-10-17 panel, polk1917
placed 0 of 48 lines correctly, queens1933 20 of 31 and polk1925 11 of 14. On Tovey's, "many
Surya boxes span two to four printed rows."

Surya 0.17.1 shrinks wide pages before detecting lines:

- A page taller than `DETECTOR_IMAGE_CHUNK_HEIGHT` (1,400 px) is cut into chunks of the
  processor's input height (`surya/detection/util.py`, `split_image()`).
- `prepare_image()` (`surya/detection/__init__.py:50`) shrinks each chunk to fit the
  processor's fixed input size, then stretches it to that size.
- So any page wider than the input is scaled by input width ÷ page width, on both axes. The
  gap between tightly leaded rows shrinks with it.
- A column crop is narrower, so it is shrunk less or not at all. Crop a three-column page by
  column, and each row gets roughly three times the vertical resolution.

**That is a mechanism, not a measurement.** Tight leading may defeat the detector at any
resolution. The Indra work tried the same lever for Indra (`--det-long-side 2048`), but never
for Surya.

**Shape of the experiment.** Follow `tools/indra_lines.py`: write `*_surya.json` into a
mirror (`output/_surya_colcrop/`), so that align and the judges run unchanged.

- **Column x-ranges.** Take them from the existing `*_surya.json` via `column_breaks()`. On
  exactly the pages that need this, Surya's merged boxes may not leave a clean valley; fall back
  to `pipeline/detect_columns.py`'s pixel projection profile there.
- **Detection.** Run it per crop, map the boxes back, and drop duplicates where crops meet.
- **Recognition.** Run it on the mapped boxes against the full page.
  `RecognitionPredictor.__call__` takes `bboxes=` in 0.17.1, so text and confidence come back
  in page coordinates. Alignment matches on Surya's text, so boxes without text would weaken
  the anchors.

**Targeting.** The aligner already flags the opposite case: `possible_column_merge` when Surya
finds at least 1.8× Gemini's lines (`pipeline/align_ocr.py:141`). Under-segmentation is the
inverse, fewer Surya lines than Gemini lines, and nothing flags it. The aligner already computes
both counts (`align_ocr.py:1050`), so the flag costs nothing. It is also how to choose which
pages get re-detected.

---

## 2. The gutter hoist: a span rule and precedence order

**Here:** `plan_columns()` (`pipeline/align_ocr.py:333`) counts a line as gutter-crossing
whenever its x-extent contains a break (`spans_gutter()`, :354). `is_header()` (:374) then
hoists it if it is at least 30% of page width. Breaks sit at coverage-valley midpoints
(`utils/column_utils.py:32`), and ragged-right body lines reach past them.
`docs/plans/gutter-hoist-fix.md` has the measurements (7,346 mid-page lines hoisted on 1,676
pages below Guard 1, and 960 needless Guard-1 reverts) and three options.

**Opticolumns** has working code for two of those options, and for one the plan doesn't list:

- **A span rule, which the plan doesn't have.** In `ColumnModel.span()`
  (`opticolumns:script.py:2239`), a box's home column is the one its centre falls in. It
  occupies a neighbouring column only if it covers at least 40% of a column width of it
  (`COL_SPAN_MIN_OVERLAP`). In its own words: "Small bleed across a gutter, or a column edge
  drifting with skew, never adds a column." Applied here, a long ragged-right entry that pokes
  past the midpoint would stop counting as crossing at all, so the hoist would never consider
  it. A real page-spanning heading covers both columns and still counts.
- **Option A, "a band of its own".** `_precedence_graph()` (:2294), rule R2: a block in a left
  column is read before a block in a right column, unless a third block spanning both sits
  between them vertically. That is the geometric test the plan proposes for `is_header()`.
- **Option C, headings read in place.** `precedence_order()` (:2333) sorts topologically on
  those edges: a heap keyed on column and then y, which breaks cycles on skewed pages. A
  mid-page heading is read where it sits: the columns above it, then the heading, then the
  columns below. The plan calls option C "a much larger change", but the ordering is about 70
  lines. What it does **not** solve is the per-column alignment's slicing of the Gemini text,
  which would have to become per band. That part is still the large change.
- `order_violations()` (:2399) counts the precedence edges the final order breaks: a cheap
  per-page diagnostic.

**Caveats:**

- **0.40 was tuned on newspapers**, where the items are paragraphs. Here they are lines, so the
  value needs measuring. It is one constant, and `hoist_harm.py` measures it directly.
- **Column positions.** `detect_columns()` (:2259) clusters the centres of column-width
  layout regions. Line centres wobble on ragged-right pages, but directory entries share a
  flush-left start, so left edges are the likelier stable feature. Untested.
- **Size.** These are lines, not blocks: hundreds of items, so the pairwise graph is about 10⁵
  pairs a page. That is fine in numpy, as Opticolumns writes it.

---

## 3. An ink-coverage audit

**Opticolumns:** `audit_coverage()` (`opticolumns:script.py:2522`) reports how much ink is
left unexplained:

- **Ink:** the page reduced 8×; any pixel darker than grey 215, dilated by a 3×3 max filter.
- **Text area:** the extent of the text regions plus 40 px (`_text_area()`, :2511). Ink outside
  it does not count, which excludes the binding shadow, slivers of the facing page and scan
  borders.
- **Covered:** inside an OCR'd line box or a picture region, each padded by 6 px.
- **Left out on purpose:** boxes the legibility gate dropped, counted on their own.
- **Output:** the uncovered fraction, plus any band at least 150 px wide where half or more of
  the ink is uncovered. The page is flagged above 12% (`QA_MAX_UNCOVERED`). A debug image shows
  missed ink in red, ink left out on purpose in orange, and the area outside the text in grey.

**Here:** nothing measures ink. Every check starts from text that exists: the unmatched rate,
the Surya-versus-Gemini text at each bbox, `audit_entry_bindings.py`, and `entry_placement.py`.
Only `is_blank_page()` looks at pixels, and only to decide what to skip.

**What it would catch that nothing does now:**

- **A missing column.** Either neither Surya nor Gemini returned it, or Surya boxed it and
  Gemini skipped it (its boxes carry no `gemini_text`). So report two figures: ink under any
  Surya box, and ink under boxes that carry `gemini_text`.
- **Pages skipped as blank that have text.** They leave no `*_aligned.json`, so the audit must
  walk the images, not the aligned files. The 2026-10-16 blank-page fix found 1,142 such pages
  only after the fact.
- **The check crop-then-OCR would need.** `lorya-comparison.md` §2 says that path needs "a
  coverage check (detected region area vs. ink area)" before it could replace whole-page OCR.

**Keep deliberate drops apart from misses**, as Opticolumn does. `parse_surya()`
(`align_ocr.py:170`) drops Surya lines under 0.35 confidence on purpose. Read their boxes from
the raw `*_surya.json` and report that ink on its own line. Otherwise every deliberate drop
reads as a miss.

**Thresholds:** Opticolumn's values (grey 215 at 1/8 scale, a flag above 12%, bands of at least
150 px) were set for newspapers and are unmeasured here. They need a false-positive panel, as the
degenerate-output and blank-page thresholds had. The panel should include:

- illustrations and display ads. This repo has no picture regions;
  `docs/evidence/2026-11-17-indra-lines/picture_mask.py` is the nearest thing.
- dot leaders
- printed rules
- show-through
- microfilm borders

---

## 4. Printed column rules as exact gutters

**Opticolumns:** `remove_rules()` (`opticolumns:script.py:487`) finds the rules and erases
them from the OCR image:

- A pixel can belong to a rule if it is darker than grey 140.
- A rule is a dark run at least 6% of the page's height (vertical) or width (horizontal), and
  at most `max(4, 0.03 × DPI)` px thick. Anything thicker is a letter stroke or a photo.
- The vertical rules' x positions are kept as hard column separators.
- `_split_regions_at_rules()` (:1134) splits any region a rule runs through, when the rule runs
  alongside at least half the region's height and lies more than 40 px inside its edges.

**For here:** when a page has a vertical rule in a gutter, the rule's x is the gutter, exactly
and not as a valley midpoint. That is option B of the gutter-hoist plan (fix the gutter
position). It avoids the blast radius the plan worries about, because it changes ruled pages
only. The same positions could split a Surya box that fuses two columns across a narrow ruled
gutter.

**Unknowns:**

- How many production pages are ruled is unknown, so take a census first.
- Make thickness relative to the median line height. IIIF images don't share a DPI, while
  Opticolumn assumes 300 DPI renders.

**For the sibling repo:** OCR reads rule strokes as the lead marks `|`, `I` and `1`, which
`postprocess/resolve_dittos.py` pools as "column rule". Erasing rules before a future re-OCR
would remove those at the source. But it changes what ditto detection sees, so do it only with
a measurement, and only when a re-OCR is happening anyway.

---

## 5. city-directory-extraction: per-column ink coverage before GPU time

`reocr_books.py coverage` (`page_coverage()`, `data_prep/reocr_books.py:290`) estimates how much
of a page IA's OCR read, using the OCR itself: lines, over columns × text height ÷ line pitch.

**Its blind spot is documented.** `failed_leaves()` (:97) notes that "a page that lost one
column of two stays near 0.5", which is under the flag's threshold. Today those pages are found
only after the LightOn import, as model-only lines: 56 in the damaged tier, and 82 in the first
and abbyy8-clean tiers (measured 2026-10-29).

**What ink per column adds:** measured against IA's word boxes, it would flag a lost column
directly. It needs only the image and IA's word layer, so it runs before a LightOn run rather
than after the import.

---

## Not worth taking

- **TrOCR as the recogniser.** The default checkpoint in every tool is
  `microsoft/trocr-large-handwritten`, which is fine-tuned on IAM handwriting, even in the
  newspaper tool. The printed checkpoints are fine-tuned on SROIE receipts. TrOCR also generates
  text token by token, so the toolkit's "no LLM, no hallucination" premise doesn't hold.
  Opticolumns filters its own hallucinated lines ("1907", "0.000") with regexes under 0.60
  confidence (`HALLUCINATION_PATTERNS`, `opticolumns:script.py:134`). The project's own
  85–95% claim is below what Gemini and LightOn reach on this material.
- **`report.py`'s "true word" rate as an OCR metric.** It counts dictionary words, which
  breaks on directory text: names, abbreviations, occupations. Its rule that an unknown proper
  noun counts once it recurs is sensible, but the sibling repo's twin-edition references
  (`reocr_bench.py`) and gold panel already measure accuracy against the printed page.
- **The probe-and-gate legibility pass** (`recognise_page()`, :1977). The idea is sound: read
  three lines per region, judge the page, and skip illegible regions rather than emit garbage.
  That fits this repo's "refusing is a result". But it needs a line-level recogniser to probe
  with, and Gemini reads whole pages. Revisit only if crop-then-OCR (Lorya #2) lands.
- **Layout tiling** (`layout_tiles()`, :1225; `merge_tile_layouts()`, :1281). It serves Surya's
  layout model, and this repo uses none. If YOLO with DocLayNet (Lorya #1) lands, its
  tile-merging and stitching rules are worth reading.
- **PDF/A output with XMP provenance, and born-digital detection by page size.** There are no
  PDFs here. ALTO export already writes `OCRProcessing` metadata (`pipeline/export_alto.py:122`).

## Where this repo is ahead (don't converge)

- **Thresholds come with evidence and false-positive tests** (degenerate-output detection, the
  blank-page check). Opticolumn's constants are hand-set, and its history is the 20 drafts in
  `legacy_drafts/`.
- **Ground truth:** gold panels here and in the sibling repo, and twin-edition references.
  Opticolumn's accuracy figure is a spell-check count.
- **Provenance back to the source:** a IIIF canvas fragment on every row. Opticolumn's output is
  a text layer inside a PDF.
- **Refusal in entry binding:** no box rather than a confident wrong one.

## Keep in mind (no TODO)

- **Deskew.** `estimate_skew()` (`book_scan:script.py:481`) scores rotations by a projection
  profile over the page's centre, binarised with Otsu: ±5° in 0.5° steps, then 0.05° steps.
  It returns 0 unless the best angle beats 0° by 3% (`SKEW_MIN_GAIN`) and is at least 0.15°.
  `rotate_with_map()` (:519) keeps the affine back to the original image. If Lorya #9
  (preprocessing) goes ahead, take both: the gain gate avoids needless resampling, and the
  affine is what keeps `canvas_fragment` in canvas coordinates.
- **Spine finder.** `find_gutter()` (:565) tells a gutter shadow from text by the standard
  deviation down each pixel column: text varies, a shadow is uniform. Worth a look only if
  `detect_spreads.py` misfires on shadowed spreads.
- **Background flattening.** `_flatten_background()` (`opticolumns:script.py:409`): a max
  filter and a blur at 1/8 scale, then divide it out. A candidate if `is_blank_page()` ever
  trips on vignetted microfilm. Nothing says it does.

---

## TODOs

### 1. Surya on column crops (pipeline; needs local `output/` and a GPU)

- [ ] Print `DetectionPredictor().processor.size` under 0.17.1 and record it here. With each
      collection's page widths, compute the shrink factor (input width ÷ page width), to see
      which collections can gain at all.
- [ ] Add a `possible_under_segmentation` flag to the aligned JSON, beside
      `possible_column_merge`: Surya lines ÷ Gemini lines below a threshold, on pages with at
      least `_MERGE_MIN_LINES`. Set the threshold from the 2026-10-17 panel's dense pages
      against its clean ones, and pin it with tests on real page counts.
- [ ] Write `tools/surya_column_lines.py` on the `tools/indra_lines.py` pattern:
  - columns → crop with a margin → detect → map back → dedupe where crops meet
  - recognise with `bboxes=` against the full page
  - write `*_surya.json` into `output/_surya_colcrop/`
  - test the coordinate mapping.
- [ ] Judge against the bar the Indra run used, and record the results in
      `docs/evidence/<date>-surya-column-crops/`:
  - `gold_panel.py` on polk1917, queens1933 and polk1925, plus the unflagged gold pages for
    non-regression
  - `entry_placement.py` on Tovey's, Tulsa 1921 and the Green Books.
- [ ] If it wins on flagged pages only, wire it into `run_surya_ocr.py` as a re-detect pass for
      flagged pages. If it wins broadly, compare it with the Indra cascade before choosing.

### 2. Gutter hoist (pipeline; CPU only)

- [ ] First, the plan's step-1 tests (`docs/plans/gutter-hoist-fix.md` §1).
- [ ] Prototype the span rule in `spans_gutter()`. A line crosses only if it covers at least X
      of the neighbouring column's width, with column width taken from the break spacing.
      Sweep X from 0.2 to 0.5, starting at Opticolumn's 0.40, with `hoist_harm.py`.
- [ ] Compare three variants: the span rule alone, option A alone, and both. Record in the plan
      which ships and why.
- [ ] Later, for option C: port `_precedence_graph()` and `precedence_order()` as the ordering.
      The per-band slicing of the Gemini text is the remaining work.
- [ ] Optional: an `order_violations()`-style count per page in the aligned JSON.

### 3. Ink-coverage audit (pipeline; CPU only)

- [ ] Write `tools/audit_ink_coverage.py`. Walk page images, not aligned JSONs, so pages
      skipped as blank are included. Per page, write a CSV row with:
  - ink under any Surya box
  - ink under boxes with `gemini_text`
  - ink under boxes dropped below `parse_surya()`'s floor
  - ink left uncovered, and its uncovered x-bands.
- [ ] Run it on the gold-panel volumes and the 2026-10-16 blank-page census pages. Look at every
      page over the threshold.
- [ ] Build the false-positive panel as tests on real pages, as the degenerate-output and
      blank-page work did: illustrations, display ads, dot leaders, rules, show-through,
      microfilm borders.
- [ ] Decide whether it becomes an align-stage flag (like `needs_review`) or stays a tool. Put
      the evidence in `docs/evidence/<date>-ink-coverage/`.

### 4. Ruled gutters (pipeline)

- [ ] Census: run a vertical-rule finder over the production collections and count pages with
      a rule in a gutter. Port it from `remove_rules()`, with thickness relative to the median
      line height.
- [ ] Only if that share is material: on ruled pages, use the rules' x positions as the breaks
      in `column_breaks()`. Measure with `hoist_harm.py` and the inversion-rate harness in
      `docs/evidence/2026-09-04-column-selection-criterion/`.

### 5. Per-column ink coverage (city-directory-extraction)

- [ ] Add a per-column ink check beside `page_coverage()` in `data_prep/reocr_books.py`: ink in
      each column's x-range that no IA word box covers. Follow that repo's test rules: its
      `--self-test`, and `tools/mutate.py` before and after.
- [ ] Check it against the 138 pages `failed_leaves()` found (56 + 82): how many it flags
      before the import, and how many clean pages it flags by mistake.
