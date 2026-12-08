# Evidence — column-path census and gutter placement

**Date:** 2026-12-06, reviewed and made reproducible 2026-12-07 (roadmap Phase 0).

## The census: `census_pages.py`

One page set, one row per page: every `*_surya.json` under the collections
`utils.collections.eval_collections` keeps (10,515 pages in 41 collections on 2026-12-07; no
line-count floor, no page dropped). It writes `output/_phase0/census_pages.csv` (gitignored,
the file the error-budget, labelling and fixture lanes read), then prints the roadmap
§2.1–2.2 tables from that CSV alone, each with its denominator (`census_pages.out`).

```bash
./.venv/bin/python docs/evidence/2026-12-06-column-census/census_pages.py \
    > docs/evidence/2026-12-06-column-census/census_pages.out          # ~30 s, 4 workers
./.venv/bin/python docs/evidence/2026-12-06-column-census/census_pages.py --report   # tables only
./.venv/bin/python docs/evidence/2026-12-06-column-census/validate_census.py \
    > docs/evidence/2026-12-06-column-census/validate_census.out       # ~45 s
```

CSV columns: `page, collection, volume, n_lines, page_w, page_h, median_line_h, branch,
ncols, n_gutters_midpoint, gutter_xs, n_gutters_narrow, x1gap_column_major,
gutters_crossed, n_hoisted, n_tall_boxes`. The script's docstring defines each, the branch
order (the aligner's: `no_gemini`, `no_lines`, `no_gutter`, `plan_none`, `gemini_empty`,
`guard1`, `guard2`, `locate_fail`, `span_fail`, `ran`), and which code paths it calls and
which it replicates.

The Gemini text is the one `align_ocr.py` reads when pointed at the volume:
`get_ocr_model(volume)`, else `discover_ocr_slug(volume, require_txt=True)`. 10,353 of
the 10,359 classified pages have a `*_aligned.json` for that model. The other 6 have text
but were never aligned (5 in the 1786 New York directory, 1 Tulsa 1921 page).

**`validate_census.py`** runs the unmodified `align_image()` in memory on a stratified
sample and reads the branch off by observation: wrapped `plan_columns`/`column_breaks`/
`_locate_column_start`/`_alignment_cost`, and the guard constants swapped for float
subclasses that record each comparison made against them. It writes nothing:
`build_aligned_lines` raises after returning, which `align_image` catches before the
write, and `resolve_fragment_fn` is stubbed. **278 of 278 pages agree** (30 per branch, all
8 `gemini_empty`). Run over all 1,191 `ran` pages (`--only ran --per-branch 99999`,
`validate_census_ran.out`), all agree, and `_alignment_cost` keeps the per-column
alignment on **643** and the whole-page one on **548**. So "ran" overstates the pages that
ship per-column by 85%.

Blind spots: not placement. The narrow-profile and crossing columns keep the prototypes'
width cuts (35% and 30% of page width) so the numbers stay comparable; neither is a
measured choice. The midpoint gap-distance numbers (2,719 / 1,660 / 9,507 / 3.0%) and
`fine.py`'s 4,103 of 5,465 are outside the CSV. Rerun unchanged, the prototypes reproduce
them exactly.

## The prototypes (superseded, kept as they ran)

Written by research agents for `docs/plans/column-separation-roadmap.md` §2.1–2.2. Kept
so the roadmap's first numbers stay reproducible. Use `census_pages.py` instead.

| script | produced | review (2026-12-07) |
|---|---|---|
| `census.py` | branch per page (`census.out`) | **Text choice bug:** read `sorted(glob("{stem}_*.txt"))[0]`, the alphabetically first `.txt`. On Lain-Healy 1897 that is `_apple-vision.txt` (99 pages, 54 change branch; Guard 2 1 → 37). 39 Green Book pages with only `_tesseract.txt` were classified as if it were Gemini text. Broadway 1851 and London 1841 read the wrong Gemini model (no branch change). **Order:** tested empty Gemini text before the gutter. The aligner checks the plan first, so 44 of its 78 "Gemini empty" pages are no-gutter pages. Pages with no `.txt` (117) were dropped, not classified. Guard order and guard math match the code. |
| `nobreaks.py` | no-gutter pages that `_legacy_reading_order` orders column-major | **Bug:** compared the output with a `(band, 0, y)` sort, so a row-major page whose x1 breaks reorder lines inside a band counted as column-major: 4,019 of 6,040, against 2,774 when the function's own branch is read. Valley-depth and median-width stats are unused. |
| `narrowprof.py` | gutters found by a profile of lines under 35% of width | Matches; reproduces. Counts a gutter found, not a plan `plan_columns()` accepts. Only pages ≥ 25 lines. |
| `midpoint.py` | midpoint gutters crossed by narrow lines; distance to the nearest gap | Reproduces. "Gap-centre crossed" is 0 by construction, since the gap is found in the same narrow-line profile, so that comparison says nothing. Gap centre off by half a pixel. Only pages ≥ 25 lines. |
| `fine.py` | near-empty central gaps once lines > 40% of width are dropped | Reproduces. A third width cut (40%, against 30 and 35). The 8 px gap floor is absolute, not relative to page width. Drops 575 pages whose profile peaks below 4. `_legacy_reading_order` call unused. |
| `gut.py` | hoist counts under the whitespace-edge gutter arm (150 pages per collection) | Builds lines from the raw JSON: no multi-line split, no short-line or margin filter, so its plans are not the aligner's. Guard 1 is over all lines, not header + planned columns. Hoists include running heads, not only mid-page lines. Not rerun. |
| `anat.py` | page renders with boxes, gutters and hoists (§2.5); output not kept | `plan_columns` on raw lines (no 0.35 confidence floor, no filters), so the drawn gutters and hoists are not the aligner's. Writes to a cwd-relative `anatomy/`. Not rerun. |

All the prototypes swallow exceptions per page (`except Exception: return None`), so a
failing page silently leaves the denominator. None failed in the 2026-12-07 rerun.
`census_pages.py` has no such catch.

The page set includes 4 `*_surya.json` under Rowell's `logs/2026-11-13_indra/`, a log copy
rather than a volume (`no_gemini`). The old census counted them too.
