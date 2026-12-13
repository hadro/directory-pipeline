# Brewery boxes on today's main (roadmap N3, Phase 0)

Run 2026-12-07 on branch `claude/column-separation-roadmap`. No pipeline code changed, no API
calls (`align_ocr.py` only fetches IIIF `info.json` for canvas size; `patch_canvas_fragments.py`
is offline). Everything was written under `output/_scratch_brewers_2026-12-07/`
(gitignored); the real volumes were not touched (aligned files still dated 2026-03-22
for the Brewers' Guide and 2026-11-18 for Tovey's, entries 2026-03-22 for both).

Scorer: `docs/evidence/2026-11-17-indra-lines/entry_placement.py`. The "published" row scores
each entry's own `canvas_fragment` against what is printed in that box; the other rows
re-align in memory and do not depend on what is on disk. Denominators are placed entries.

## Commands

    M=output/_indra_lines_2048_nosplit; S=output/_scratch_brewers_2026-12-07; E=docs/evidence/2026-11-17-indra-lines/entry_placement.py
    # 1. current disk
    ./.venv/bin/python $E output/brewers_guide_for_the_united_states_cana_*/ --mirror-root $M --ner-model gemini-3.1-flash-lite-preview > entries_brewers_guide_disk.txt
    ./.venv/bin/python $E output/tovey_s_official_brewers_and_maltsters_d_*/   --mirror-root $M --ner-model gemini-3.1-flash-lite-preview > entries_tovey_disk.txt
    # 2. scratch copy: json/txt/csv/state/manifest copied, images symlinked; then, per volume dir under $S:
    ./.venv/bin/python pipeline/align_ocr.py $S/<volume>/ --force      # model auto-detected (gemini-2.0-flash)
    ./.venv/bin/python tools/patch_canvas_fragments.py $S/<volume>/    # re-bind entries to the new aligned lines
    # 3. score the scratch copy (the Indra mirror is keyed by slug, so --output-root $S finds it)
    ./.venv/bin/python $E $S/brewers_guide_for_the_united_states_cana_*/ --output-root $S --mirror-root $M --ner-model gemini-3.1-flash-lite-preview > entries_brewers_guide_scratch.txt
    ./.venv/bin/python $E $S/tovey_s_official_brewers_and_maltsters_d_*/   --output-root $S --mirror-root $M --ner-model gemini-3.1-flash-lite-preview > entries_tovey_scratch.txt

(The exact align flags of the scratch run were not logged; the scratch `pipeline_state.json`
files were copied from the real volumes. The result is checked below by file comparison, not by
flag.) The Brewers' Guide and Tovey result files were regenerated from the commands above on
2026-12-07 and match the saved files byte for byte (Tovey's disk file was not regenerated).

## State table: wrong boxes, share of placed entries

| Configuration | Tovey's (10 vols, 17,967 entries) | Brewers' Guide (2 vols, 6,175 entries) |
|---|---|---|
| 11-17 `entries_brewers.txt` "published" (site-era boxes of the 03-22 extraction) | 21.1% (per roadmap; see note) | 5.4% |
| **Local disk now, "published"** (03-22 entries vs 11-18 / 03-22 aligned) | **14.5%** wrong, 9.3% weak, 3,759 unplaced of 17,967 | **5.4%** wrong, 2.4% weak, 121 unplaced |
| **Scratch, re-aligned + re-bound, "published"** | **9.0%** wrong, 6.1% weak, 478 unplaced | **3.0%** wrong, 1.4% weak, 82 unplaced |
| Surya in-memory (aligner's shipped path) | 8.6% | 2.7% |
| Indra / cascade | 1.0% / 1.0% | 0.3% / 0.6% |

Note: `entries_brewers.txt` is one run over both collections (811 pages, 24,142 entries): published 17.0%
wrong, surya 7.1%, indra 0.8%. The 21.1% Tovey's figure is from the brief (not re-derived here); it was
measured before the 11-18 re-align, so it is the pre-re-align state of the same 03-22 entries. The 14.5% in
the next row is the same entries against the now re-aligned lines. The Brewers' Guide 5.4% and the Tovey
Surya 8.6% / Indra 1.0% reproduce.

## Findings

1. **Today's main reproduces 11-18 for Tovey's.** All 858 re-aligned Tovey aligned JSON files in
   the scratch copy are identical (parsed JSON equality) to the files on disk dated 2026-11-18. So the
   aligner, binder and floor have not drifted, and the 11-18 alignment is current.
2. **Local Tovey's entries were NOT re-bound.** Every `*_entries.json` on disk is still dated
   2026-03-22; the local `canvas_fragment`s were bound to the old (pre-11-18) aligned lines. That is why
   local "published" is 14.5% wrong with 3,759 unplaced even though the aligned files are fresh. Only the
   site (`../brewery-guides`, commit c2116d1 "Re-bind Tovey's entry boxes to re-aligned lines") was re-bound
   (read-only check: that commit exists; the site's wrong rate was not re-measured here). The site holds a
   different extraction (2026-03-17), so its number is not this one.
3. **Re-binding local Tovey's gets 9.0% wrong** (1,568 of 17,489, 8.97%), against
   Surya-in-memory 8.6% (1,488 of 17,340) on identical lines. Against the Phase 0 bar "Tovey's
   wrong boxes <= 9%": **met by 6 entries**; weak adds 6.1%. **The gap is not the binder**
   (`binder_gap.md`): `tools/patch_canvas_fragments.py` leaves a refused entry's old box in place,
   and 149 of those stale boxes happen to equal a current line's fragment, so the judge counts
   them as placed (80 of them wrong). Another 225 stale boxes match no current line; the judge
   calls them unplaced, but the CSV still shows them (190 wrong). Counting every box a reader
   would see, the re-bound scratch copy is about 9.9% wrong. With the refusal branch fixed it
   would equal the in-memory 8.58%.
4. **The Brewers' Guide was never re-aligned.** All 316 aligned files differ from the scratch re-align.
   Re-aligning + re-binding takes wrong 5.4% -> 3.0% and unplaced 121 -> 82. Small collection, small gain.
5. Indra remains far ahead (Tovey 1.0% wrong, 75.4% good vs 64.9%), unchanged from 11-17.

## What the roadmap text should say

- **Section 1 / 2.4:** "brewery boxes" has three states, not one. Published site (Tovey's re-bound
  2026-11-18, c2116d1, roughly 8.6% wrong on its own extraction); **local disk (Tovey's aligned files are
  re-aligned but local entries still bound to the old alignment: 14.5% wrong, 3,759 unplaced; Brewers'
  Guide 5.4%)**; **re-aligned and re-bound on today's main (Tovey's 9.0%, Brewers' Guide 3.0%)**.
  Do not describe local Tovey's as "re-aligned, 8.6%": the 8.6% is the Surya score, not the bound entries.
- **N3:** the re-align step for Tovey's is already done and reproduces; what is outstanding locally is
  `patch_canvas_fragments.py` on the real Tovey volumes (offline, no API) and a full re-align + re-bind
  of the Brewers' Guide. Neither needs Gemini. Neither was done to the real volumes here (scratch only).
  **Fix the tool's refusal branch first** (`binder_gap.md`), or the re-bind keeps 375 stale boxes.
- Phase 0 pass bar: met by 6 entries (8.97%); state the count, not just "met".

## Blind spots

`entry_placement.py` judges a box by words printed inside it, so a neighbour with the same surname
scores "partial"/"good". Tall boxes (Tovey 6.5%) are lenient. The disk and scratch runs score
entries from the 03-22 extraction (`gemini-3.1-flash-lite-preview` files); the site's 03-17 extraction is not scored.
