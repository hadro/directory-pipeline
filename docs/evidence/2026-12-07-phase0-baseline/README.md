# Evidence: Phase 0 baseline for the column roadmap

**Run:** 2026-12-07 and 08, CPU only, no Gemini calls, no pipeline code changed.
**Plan:** `docs/plans/column-separation-roadmap.md` §5 Phase 0, N1–N3 and §6.

| folder | what | status |
|---|---|---|
| `budget/` | the error budget: every entry's box banded under five configurations, by collection, census branch and phase | done; `budget.out` |
| `brewery-realign/` | N3: the brewery collections re-aligned and re-bound in a scratch copy; the binder gap | done |
| `hoist-fixture/` | a frozen no-gold fixture (173 pages) for the gutter-hoist fix to move | frozen; check mode exits 0 |
| `labels/` | 175-page stratified sample, a labelling page, a scorer | **waiting for labels (Q2)** |
| `../2026-12-06-column-census/` | the census, reviewed and recomputed on one page set (`census_pages.py`), validated against the real aligner | done |

Inputs that live only in the gitignored `output/`: the Indra mirrors for all 10,515 census
pages (`output/_indra_lines_2048_nosplit/`, completed 2026-12-08), and `output/_phase0/` (the
census CSV, the per-entry budget CSVs, `ran_pick.csv`, `hoist_pages.csv`). Each README gives the
commands to regenerate them.

## What Phase 0 found

1. **Per-column alignment would ship on 643 pages** (6% of 10,515), not the 1,191 where the
   column path starts; `_alignment_cost` picks whole-page on the other 548.
2. **The budget is 37,278 of 341,515 scored entries (10.9%)** under today's `main`. Over half
   (53.5%) sits on pages where no gutter is found; pages that ship per-column hold 3.4%.
3. **The boxes on disk are much worse than today's code**: 63,964 budget entries (18.7%)
   against 37,278 re-aligned in memory. Re-aligning and re-binding is the largest single gain
   on the table, and needs no new code, but see 5.
4. **The measured arms rank:** the join (Phase 1) nets +4,439 entries and improves both
   objectives everywhere it was measured, Tulsa street pages 15.8% → 7.9% wrong (bar ≤ 9%) and
   the Green Books 90.3% → 90.8% good. The cascade (Phase 2) nets +9,445, and with the join
   +15,099, but lowers the good share on the Green Books (90.3% → 87.1%).
5. **`tools/patch_canvas_fragments.py` keeps a refused entry's old box.** After a re-align
   those boxes are stale: 375 on Tovey's. It must be fixed before anything is re-bound on disk.
6. **Local Tovey's entries were never re-bound** after the 2026-11-18 re-align (14.5% wrong,
   3,759 unplaced locally). Re-aligned and re-bound: 8.97%, the N3 bar met by 6 entries; with
   the binder fix, 8.58%.
7. **8 collections (1,377 census pages) have no entries**, including Hearne's, Lain street and
   Harlem, so no entry-level judge can see them.
8. Census corrections: Guard 2 411 (not 375), span fail 357 (not 383), and x1-gap column-major
   on 2,774 of 6,040 no-gutter pages (not 4,019; a prototype bug).

## Not done

- **The labels.** The page is built and tested; labelling (about an hour) is Josh's (Q2).
  `score_labels.py` scores today's gutter detectors against them.
- The gold panel and the dense pages under the join alone (`gold_panel.py --join-rows`), the
  rest of Phase 1's judge.
- E2 (boxes crossing a confirmed gutter) cannot be bounded until the labels exist.
- `gut.py` and `anat.py` (census prototypes) were reviewed, not rerun.
