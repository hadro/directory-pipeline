# Column labels (Phase 0, roadmap section 6 item 1)

You label column count and gutter x-intervals on 175 pages. This answers which gutter
detector is right, how often a single-column page gets a false gutter, and gives the
column-count check for E1. The page shows no detector output, so the labels are unbiased.

## Open it

`docs/evidence/2026-12-07-phase0-baseline/labels/label.html`, straight from disk in Chrome
(`file://`). Images load from `output/` by relative path, so keep the repo layout. If images
do not load from disk, serve the repo and open it over HTTP instead (tested 2026-12-08 in
Chrome this way: count keys, drag to mark, click to remove, arrow keys, autosave):

    ./.venv/bin/python -m http.server 8765 --bind 127.0.0.1
    # http://127.0.0.1:8765/docs/evidence/2026-12-07-phase0-baseline/labels/label.html

Labels autosave per browser origin, so finish in the one you started in, or Export and Import.

## Keys

| key | does |
|---|---|
| 1-9 | column count (1 = no gutter) |
| drag across a gutter | mark whitespace between two columns (or click its left edge, then its right edge) |
| click a band | remove it (Backspace removes the last) |
| s | page is a spread (two facing pages); r | page is one column of long rows (Surya would need to split rows; for guard2 pages, i.e. Surya over-segmentation rather than a real multi-column page, label it 1 column and press r); x | not a text page, skip |
| arrows / Space | previous / next; n jumps to the next unlabelled page |
| note box | short note, Enter to return to the keys |

Mark the whitespace strip between columns, not the column text. A page with 3 columns
gets 2 bands. Progress (n of 175, labelled count) is in the top bar; work autosaves to
the browser's localStorage. Budget: about an hour (20-25 s a page, estimate).

## Save

Click **Export labels.json** and move the download to
`docs/evidence/2026-12-07-phase0-baseline/labels/labels.json`. **Import** restores from it.
x is in the image's natural pixels; `w`/`h` are recorded per page.

## Score

    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/labels/score_labels.py \
        docs/evidence/2026-12-07-phase0-baseline/labels/labels.json

Per stratum: column-count accuracy of `column_breaks()` and of the narrow-line profile,
share of midpoint gutters inside a labelled interval, false-gutter rate on pages labelled
1 column, labelled gutters nothing detected. `--self-test` runs a synthetic check.

## The sample

`sample.py` (seed 20261207) writes `pages.js`: 21 each of guard1, span_fail, x1gap
(no midpoint gutter, column-major read), narrow_only (narrow profile finds a gutter,
midpoint none) and no_gutter; 15 `ran` controls; 30 dense pages; 15 guard2 (Gemini read across columns, Tulsa is the worst cell of the error budget: 14.0% of it) and 10 locate_fail (8.5% of the budget). 175 pages. Guard 2 labels separate a real multi-column page from over-segmentation: label the true column count, and press r on one-column long-row pages.
Strata were appended after dense, so the seed draws the same pages for the seven older strata; only the ids (p001...) and page order changed because the shuffle now covers 175 pages (no labels existed yet). No collection
supplies over a third of a stratum where others can. Census strata need >= 25 lines.
`check_pages.py` verifies every image and `*_surya.json` resolves.

Dense pages come from volume directories, not the census: only 42 pages there have both an
image and Surya JSON (polk 1917 and 1925: 2 each; polk 1933-34: 27; Trow: 8 across
ia_trow_1907 and the nypl_trow volumes; nypl_polk_trow_1920_21: 2). **Queens 1933 (named in roadmap section 6) has no
`*_surya.json` anywhere** (`harvest_queens1933_*` hold 3 images and Gemini text only), so it
is absent. The 30 drawn: polk 1933-34 15, Trow 9, polk 1917 2, polk 1925 2, polk-Trow 1920-21 2.

The dense stratum pool is 42 pages, so 30 is 71% of it; Queens 1933 contributes none.
