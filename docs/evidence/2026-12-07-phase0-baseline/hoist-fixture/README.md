# Gutter-hoist no-gold alignment fixture (roadmap N1, rebuilt 2026-12-08)

Replaces `tulsa-fixture/` (deleted; 149 random Guard 1 pages, shipped == whole on 148 of 149, so it
could not see the fix). The folder is renamed because it is no longer Tulsa-only.
173 pages frozen in `fixture.json`, seed 20261207. Script: `fixture.py` (read its docstring).

## Sample

Main stratum = pages with a mid-page hoisted header line: the set
`docs/evidence/2026-09-22-gutter-hoist/hoist_harm.py` counts. That script prints counts, not a page
list, so the list is regenerated read-only here: for a seeded shuffle of census pages
(`output/_phase0/census_pages.csv`) the fixture runs the same plan (`parse_surya`, expand, filters,
`plan_columns`) and keeps a page when a header line's top lies between the first column's top and
the last column's bottom. Parse uses `min_confidence=0.35` (as `placement_panel.prepare`), so the
set can differ slightly from the 2026-09-22 one. Each mid stratum is half `g1` (header share >
10%: Guard 1 reverts to whole-page today) and half `cols` (column path runs today).

| stratum | pages (g1 / cols) |
|---|---|
| mid/green_books | 55 (28 / 27) |
| mid/morticians | 39 (12 / 27) |
| mid/tulsa_1921 | 25 (13 / 12) |
| mid/tulsa_1922 | 25 (13 / 12) |
| other/guard2, locate_fail, span_fail, no_gutter, ran | 4, 4, 4, 12, 5 (non-mid pages, 4 collections pooled) |

Shortfalls: target ~200, got 173. Morticians has only 12 `g1` mid pages in the pool (wanted 28);
guard2, locate_fail, span_fail and ran are small in these collections or mostly mid pages.
Pages need a Gemini `.txt`, an `_aligned.json` and >= 5 Gemini lines.

## Measures and move rule

Per page, three alignments (`disk` = file on disk, `whole`, `shipped` = live `build_aligned_lines`):
share of bound lines whose Gemini text has head similarity < 0.5 with Surya's text in the box.
Buckets: clean <= 20%, borderline, failing > 50%. Scoring imported from
`2026-10-17-column-alignment-panel/`.

**A page moves when its bucket changes or its share shifts by more than 0.05.** Check prints a
transition table per stratum and alignment, lists moved pages, and exits non-zero when more pages
got worse than better in the `shipped` column.

## Blind spots

- Self-referential, not placement truth (a box can agree with its text on the wrong printed line).
- Small strata (other/* 4-12 pages): single-page moves are noise. Do not read per-collection `g1`
  vs `cols` splits as more than a few pages each.
- `disk` mixes old and new aligner code, and is scored on a different line subset (only lines
  whose box Surya also has), so do not read `disk` against `whole`/`shipped` as a clean comparison.
- `cols` means "not stopped by Guard 1", not "ships per-column": 56 of the 78 `cols` pages have
  shipped == whole (Guard 2 or `_alignment_cost` sent them whole-page). An adversarial check
  re-scored 40 frozen pages in 21 s with 0 mismatches, so the check likely takes ~2 minutes,
  not 10. A zero-move run on unchanged code shows the check is deterministic, not that it can
  see a change.
- **Evidence script, not a CI test**: needs the gitignored `output/` and the census CSV. A CI
  version needs a committed mini-corpus (the frozen pages' `_surya.json` and Gemini `.txt`, no
  images) and per-page strata taken from `fixture.json`, not the census.

## Frozen bucket counts (clean / borderline / failing)

| stratum | pages | disk | whole | shipped |
|---|---|---|---|---|
| mid/green_books | 55 | 47 / 5 / 3 | 47 / 5 / 3 | 47 / 5 / 3 |
| mid/morticians | 39 | 31 / 6 / 2 | 21 / 11 / 7 | 30 / 7 / 2 |
| mid/tulsa_1921 | 25 | 13 / 11 / 1 | 17 / 7 / 1 | 16 / 8 / 1 |
| mid/tulsa_1922 | 25 | 0 / 22 / 3 | 19 / 5 / 1 | 19 / 5 / 1 |
| other/guard2 | 4 | 2 / 1 / 1 | 2 / 1 / 1 | 2 / 1 / 1 |
| other/locate_fail | 4 | 2 / 0 / 2 | 2 / 0 / 2 | 2 / 0 / 2 |
| other/no_gutter | 12 | 5 / 5 / 2 | 5 / 7 / 0 | 5 / 7 / 0 |
| other/ran | 5 | 4 / 1 / 0 | 4 / 1 / 0 | 5 / 0 / 0 |
| other/span_fail | 4 | 2 / 1 / 1 | 2 / 1 / 1 | 2 / 1 / 1 |

Mean disagreement: disk 0.189, whole 0.176, shipped 0.150. shipped == whole (bucket and share) on
149 of 173 pages; the 24 that differ are `cols` and `ran` pages (22 of the 78 `cols` pages).
Where the 24 differ: Morticians `cols` 20 of 27, other/ran 2, Green Books `cols` 1, Tulsa 1921 `cols` 1.
All `g1` pages are shipped == whole (Guard 1 reverts them), which is exactly what the fix would
change. Green Books mid pages are 47 clean of 55 already, so there is little headroom on this
measure there; Morticians (whole 7 failing -> shipped 2) is where the column path visibly matters.

Check run on the frozen state: 0 moved pages, shipped better 0 / worse 0, exit 0.

## Commands

    F=docs/evidence/2026-12-07-phase0-baseline/hoist-fixture/fixture.py
    ./.venv/bin/python $F --list
    ./.venv/bin/python $F --freeze --only mid/green_books   # per stratum, each < 10 min; writes parts/
    ./.venv/bin/python $F --merge                           # parts/ -> fixture.json
    ./.venv/bin/python $F                                   # check, ~10 min; run in the background
