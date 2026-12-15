# The row join in production (column roadmap, Phase 1), 2026-12-08

`join_rows` moved from `docs/evidence/2026-11-17-indra-lines/common.py` into
`utils/row_join.py`. `align_image()` calls it behind `--join-rows`, which is off by default.
It runs right after `_expand_multiline_surya_lines()`, before the short- and margin-line
filters, where the measured arm joined. `common.py` now imports it from `utils/`.

The Phase 0 error budget measured the join in memory (`surya_join`, roadmap Phase 1 and
`docs/evidence/2026-12-07-phase0-baseline/budget/`). This folder checks that production does
what was measured, and runs the judges Phase 0 left open. CPU only, no API calls, and no file
under `output/` was written.

## Results against the Phase 1 pass bar

| bar | result | |
|---|---|---|
| Tulsa street pages ≤ 9% wrong | 7.9% (Phase 0, carried over by 1) | met |
| Green Books ≥ 90.3% good, ≤ 1.7% wrong | 90.8%, 1.5% (Phase 0, carried over by 1) | met |
| gold ≥ 96.3% | 96.3% (1,743 of 1,810; 96.4% without the join) | met, with no margin |
| no dense page loses gold rows | none does | met |
| breweries within ±0.5 points per volume | 11 of 12; Tovey's `1c3611d0` is outside | **not met** |

### 1. Production equals the measured arm

`join_equivalence.py` runs the real `align_image()` on every census page, flag off and on.
It stops at `build_aligned_lines()` and compares that call's inputs with what the evidence
`prepare()` builds: the line order, the column groups, the fallback order, and the Gemini
lines and ad indices. The alignment is deterministic, so identical inputs mean identical
boxes.

- 10,359 of 10,359 pages identical, flag off and on (`equivalence.txt`; 152 skipped, with no
  Gemini text or no Surya lines).
- With the flag on, the join merges 80,558 pieces on 6,482 pages.

So every `surya_join` number from Phase 0 is this code's number.

### 2. Gold panel, mask off

`gold_base.txt` and `gold_join.txt`. The baseline reproduces the recorded 96.4% for Surya,
which confirms the configuration. Gold rows change on three pages only:

| page | Surya ok/wrong, without → with the join |
|---|---|
| lain1876/0021 | 72/1 → 73/0 |
| lain1876/0022 | 27/3 → 30/0 |
| trow1884/0022 | 15/0 → 9/6 |

On trow1884/0022 the join makes one merge, and it is correct: the running head
"QUI 1420 QUI". Joined, the head becomes a wide line across the gutter. It is hoisted as a
page header, the column path then completes (it did not before), wins on cost, and binds 6
gold rows wrongly. This is the column path's problem (roadmap Phase 3), surfaced by a good
join.

**Dense pages.** polk1917, polk1925 and polk1933si score the same under Surya and under the
cascade. polk1925 under Indra (25/6) is not part of this bar. polk1933bk cannot be scored,
because its Surya boxes are regions.

### 3. Breweries, per volume

`brewers_per_volume.txt`, made by `per_volume.py` from `entry_placement.py --csv`; pooled
tables are in `brewers_base.txt` and `brewers_join.txt`. Pooled, wrong goes from 7.1% to
7.0% and good from 68.4% to 68.6%.

Tovey's `1c3611d0` is outside the band:
- wrong: 11.31% → 11.91%;
- wrong + weak: 17.52% → 18.28%;
- net cost: 15 entries of 1,948, on 11 pages worse and 6 better.

The two worst pages show two causes:
- **0063:** a label printed in a brace beside several entries ("American Malting Co., 63rd
  st. and East River"). Each line of the label was joined onto the entry beside it. These
  joins are wrong.
- **0027:** a town and its entry across a dot leader ("Saint Genevieve ……. St. Genevieve
  Brewing…"). The join is right, but the entry's box now holds the town label too.

### 4. Guard 2 pages: joins across a gutter

`guard2_joins.py`; counts in `guard2_counts.txt`.
- On the 411 Guard 2 pages the join makes 20,303 merges, on 351 pages.
- 642 of them bridge a gap wider than 20% of the page.

60 crops were judged: the widest gap on each of 24 pages, plus 36 joins at random (seeded).
Two model reviewers judged them from crops; the two bad verdicts and two good ones were
checked by hand. Verdicts are in `guard2_sample.csv`.
- Random joins: 36 of 36 are one printed row (house numbers with names, dot leaders).
- Widest gaps: 22 of 24 are one row (dot leaders, ad footers, running heads). 2 cross a
  gutter:
  - a house number joined to a heading in the next column;
  - "Ave." joined to a map label.

  Both are one-word pieces across a wide gap.

## What is left to decide

Only the brewery bar fails, on one volume, by 0.10 points (wrong) and 0.26 points
(wrong + weak) beyond the band. The flag ships off either way. Two refinements would address
what was seen:
- do not join one-word pieces across a wide gap;
- do not join a line onto the next one when the left piece belongs to a label that spans
  several rows.

Either changes the measured arm, so the error budget, the gold panel and this folder's
judges would have to be rerun.

## Commands

    D=docs/evidence/2026-11-17-indra-lines; E=docs/evidence/2026-12-08-join-rows; M=output/_indra_lines_2048_nosplit
    ./.venv/bin/python $E/join_equivalence.py > $E/equivalence.txt                     # ~1 min
    ./.venv/bin/python $D/gold_panel.py --mirror-root $M > $E/gold_base.txt             # gold dir: ../city-directory-extraction/data
    ./.venv/bin/python $D/gold_panel.py --mirror-root $M --join-rows > $E/gold_join.txt
    for arm in base join; do f=""; [ $arm = join ] && f=--join-rows
      ./.venv/bin/python $D/entry_placement.py output/brewers_guide_for_the_united_states_cana_*/ \
        output/tovey_s_official_brewers_and_maltsters_d_*/ --mirror-root $M \
        --ner-model gemini-3.1-flash-lite-preview $f --csv /tmp/brew_$arm.csv > $E/brewers_$arm.txt
    done
    ./.venv/bin/python $E/per_volume.py /tmp/brew_base.csv /tmp/brew_join.csv > $E/brewers_per_volume.txt
    ./.venv/bin/python $E/guard2_joins.py /tmp/guard2 > $E/guard2_counts.txt             # crops in /tmp/guard2/crops

The census CSV (`output/_phase0/census_pages.csv`) and the Indra mirror are Phase 0's local
state; the roadmap branch's session handoff says how to regenerate them. These runs were made
from a worktree with `--output-root` pointing at the main checkout's `output/`.
