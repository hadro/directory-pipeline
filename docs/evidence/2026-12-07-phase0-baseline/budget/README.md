# The error budget (roadmap N1, Phase 0)

**What it is.** Every extracted entry on a scored page gets a band (good / partial / weak /
wrong / unplaced) for its box under five configurations, judged by
`docs/evidence/2026-11-17-indra-lines/entry_placement.py` (imported, not copied): the share of
the entry's identity words printed inside its box, as read by Surya's or Indra's lines,
whichever shares more. The **budget** is wrong + weak + unplaced under the baseline (`surya`).
The report counts it by collection, by census branch and by tall box. It ranks the roadmap
phases by the entries each can recover: measured where an arm exists, an upper bound where
none does yet.

## Result (2026-12-08, `budget.out`)

341,515 entries on 7,826 pages, 33 collections: every census page with an entries file, an
Indra mirror and Gemini text. **Budget: 37,278 entries (10.9%).**

| all collections | budget (share of all) | good / placed | wrong + weak / placed |
|---|---|---|---|
| `published` (boxes on disk today) | 63,964 (18.7%) | 72.3% | 13.2% |
| `surya` (today's `main`, the baseline) | **37,278 (10.9%)** | 76.9% | 8.7% |
| `surya_join` (Phase 1) | 32,839 (9.6%) | 78.6% | 7.3% |
| `cascade` (Phase 2) | 27,833 (8.1%) | 76.2% | 6.5% |
| `cascade_join` | 22,179 (6.5%) | 78.7% | 4.8% |

- **Re-aligning and re-binding with today's `main` is worth more than any new phase**: the
  boxes on disk carry 26,686 more budget entries than the same pages re-aligned in memory.
  Tulsa 1922 is the extreme (30.7% → 16.2%). It needs no new code, but before anything is
  re-bound on disk, `tools/patch_canvas_fragments.py` must stop keeping a refused entry's old
  box (`../brewery-realign/binder_gap.md`). Note that `published` counts a stale box that
  matches no current line as unplaced, so it *understates* what readers see.
- **By census branch** (baseline): no gutter 19,950 (53.5%), Guard 1 6,036 (16.2%), Guard 2
  4,872 (13.1%), locate fail 2,918 (7.8%), ran and shipped per-column 1,282 (3.4%), span fail
  1,195 (3.2%), ran but shipped whole-page 561 (1.5%), `plan_columns()` None 464 (1.2%).
- **Largest budgets**: Tulsa 1922 11,309, Tulsa 1921 9,035, Green Books 6,752, Tovey's
  3,170 (10 volumes), Rowell 2,179, Morticians 1,244, Hodges 1,213.
- **Measured arms** (recovered / lost / net): join +8,193 / −3,754 / **+4,439**; cascade
  +16,139 / −6,694 / **+9,445**; cascade + join +21,452 / −6,353 / **+15,099**. The join is
  52.7% of Morticians' budget and 35.1% of Rowell's; the cascade 58–90% of each Tovey volume's.
- **Upper bounds** (budget entries on pages a phase can touch; they overlap, do not add): N4
  15,613 (41.9%), E1 24,415 (65.5%), E2 superset 13,643 (36.6%), E6 4,872 (13.1%), E7 1,195
  (3.2%), E5 2,918 (7.8%), E3/E4 28,644 (76.8%, nearly uninformative, see below).
- **Street pages** (Tulsa 1921, 21,902 entries), wrong / placed: published 23.9%, baseline
  15.8%, join 7.9%, cascade 9.8%, cascade + join 3.2%.

Scripts: `error_budget.py` (`score` writes one CSV row per entry, `report` prints the tables),
`test_error_budget.py` (the aggregation), `validate_budget.py` (wiring against committed
results), `street_definitions.py` (what "Tulsa street pages" measured), `hoist_pages.py` (the
gutter-hoist page set, regenerated).

## Configurations

| config | box |
|---|---|
| `published` | the aligned line on disk that carries the entry's `canvas_fragment` (the box users see) |
| `surya` | Surya at the shipped width-aware floor, in-memory alignment, today's binder: **the baseline** |
| `surya_join` | the same plus `common.join_rows`: **Phase 1 (N2)** |
| `cascade` | Indra, or Surya where `common.cascade_pick` says so, both at the shipped floor: **Phase 2 (N5)** |
| `cascade_join` | the same plus `join_rows`: **Phase 2** |

The picture mask is off everywhere. The reading layer, the lines the judge reads "what is
printed" from, is the baseline Surya and Indra lines in every configuration.

## Two objectives, both printed

- **(a) The budget** (N1): wrong + weak + unplaced, as a share of all entries. Refusing an
  entry costs as much as boxing it wrongly.
- **(b) Phase 2's bar**: the good share and wrong + weak, both as shares of *placed* entries.

They disagree on the Green Books. Under the cascade the budget falls (6,752 → 5,717, 6.3% →
5.4%) because fewer entries are unplaced (3,448 → 2,076). But wrong + weak among placed rises
(3.2% → 3.5%) and good falls (90.3% → 87.1%): the cascade places more entries in narrower,
partial boxes. With the join the figures are 5,375 / 3.1% / 88.5%. Table (e) prints both
objectives per collection and configuration. The report does not pick. The roadmap (N1,
Phase 2) lets (b) govern a phase's pass bar, by the binder's own rule that a confidently
wrong box is worse than no box (CLAUDE.md, "Entry binding"), and uses (a) to size and rank.

## The tables (`budget.out`)

| | what |
|---|---|
| (a) | bands per collection × config, shares of placed, plus `tall` and **`uncertain`**: good or partial entries whose box is tall (> 2× the detector's median line height). The lenient band the budget hides: it counts such a box as right. Baseline: 2,371 entries (1.3% of good + partial), 784 of them on the Green Books, 550 on Tulsa 1921 |
| (b) | budget per collection × census branch. `ran` is split by the real `_alignment_cost` pick (`ran:per-column` / `ran:whole-page`, from `output/_phase0/ran_pick.csv`) |
| (c) | budget by the baseline box's tall flag |
| (d) | recoverable per collection: budget entries each arm boxes good or partial, and the baseline good/partial entries it loses |
| (e) | both objectives side by side |
| (f) | street pages |
| (g) | phases ranked by entries: measured arms, then upper bounds, plus a collection × target matrix |
| (h) | reconciliation |

**Reconciliation (h).** Every table's cells sum to the scored entries or to the budget. Each
configuration's budget + good + partial equals the entries. The branch-defined targets (E5,
E6, E7) equal their branch cells in (b). Every upper bound is checked to be a subset of its
collection's budget and entries. A failure raises, so a printed report has passed all of them.

## Tulsa street pages (table f)

Three numbers have been used for "Tulsa street pages". All three sit on the same pages: the
150 pages of `tulsa_1921` whose entries carry a `street_name` field (the street-directory
section, 21,902 entries, no page mixed). That is the set PR #15 and the Indra README name.
The report finds it by reading each scored page's entries file.

| reading | wrong / placed | wrong / all | source |
|---|---|---|---|
| published boxes (`canvas_fragment`) | 23.9% | **22.1%** (4,835 / 21,902) | table (f) |
| aligned JSON on disk, re-bound with today's binder | 22.6% | 20.9% | `street_definitions.out` |
| Surya at the old 15 px height-only floor (the 2026-11-17 `surya` row), today's binder | 22.7% | 20.9% | `street_definitions.out` |
| Surya, shipped width-aware floor (the budget's baseline) | **15.8%** | 14.7% | table (f), `street_definitions.out` |
| `surya_join` / `cascade` / `cascade_join` | 7.9% / 9.8% / 3.2% | 7.3% / 9.1% / 3.0% | table (f) |

- **22.1%** (roadmap §1, Indra README "today: 22.1%"): no committed file holds its run. PR #15
  describes it as the wrong share on the street section "in the published data and with this
  fix alike", judged on the aligned JSON on disk, so it is the pre-width-floor alignment (the
  boxes on disk) with the fixed binder. Today that reading gives 22.6–22.7% of placed entries,
  and the published boxes give exactly 22.1% of *all* entries. The decimal cannot be pinned
  from committed files. Its configuration can: the alignment on disk, before the width-aware
  floor.
- **15.3%** (Indra README, Surya column): Surya on the width-aware floor, fixed binder, no
  mask, no join, wrong / placed. The same configuration is the budget's `surya` and measures
  15.8% today. The README's other cells on these pages also sit 0.2–0.5 points from today's
  (cascade 9.5% vs 9.8%; cascade + mask + join 3.0% vs cascade_join 3.2%). The binder on
  `main` is the branch binder the README names (`utils/entry_binding.py` unchanged since
  `89cc05e`). The shipped floor applies the same rule as the README's `width_floor.py`
  wrapper. So the gap is unexplained: that run combined two branches in an uncommitted
  working tree, and no per-page CSV of it was committed.
- **15.8%** (the budget lane): wrong / placed on the `street_name` entries under the
  baseline. Same pages, same entries.

Phase 1's bar "≤ 9% wrong" is therefore read as wrong / placed on these 150 pages. Today:
`surya_join` 7.9%. That arm is the join without the mask, which is what N2 asks to be
measured first.

## Phases ranked (table g)

**Measured** (all 7,826 scored pages, budget 37,278):

| phase | arm | recovered | lost | net |
|---|---|---|---|---|
| 1 (N2) | `surya_join` | 8,193 | 3,754 | **+4,439** |
| 2 (N5) | `cascade` | 16,139 | 6,694 | **+9,445** |
| 2 (N5) | `cascade_join` | 21,452 | 6,353 | **+15,099** |

The Phase 2 rows include the Green Books, where the roadmap keeps Surya (there the cascade
recovers 2,387 and loses 1,352). Table (d) has the per-collection split.

**Upper bounds**: every baseline budget entry on the pages a phase can touch. A phase cannot
recover more than this, and will usually recover far less. The sets overlap, so do not add
them. Each row also prints how many of those entries `surya_join` (Phase 1) still leaves in the
budget, since later phases act on that residue.

| target | pages from | mapping (roadmap §4.2) |
|---|---|---|
| N4 | `output/_phase0/hoist_pages.csv`, `n_mid > 0` | Phase 3 option A: pages that hoist a mid-page line |
| E1 | census: `gutters_crossed > 0`, or `n_gutters_midpoint = 0` and `n_gutters_narrow > 0` | Phase 3 gutter bake-off |
| E2sup | census: `gutters_crossed > 0` | Phase 3 E2, **page superset only** |
| E6 | census branch `guard2` | Phase 4 Guard 2 row split (its cause census comes first) |
| E7 | census branch `span_fail` | Phase 4 span-fail band split |
| E5 | census branch `locate_fail` | Phase 4 column-start guide words |
| E3/E4 | census `n_tall_boxes > 0` | Phase 4 strips / tall-box split |
| E3-E5 | union of E5 and E3/E4 | Phase 4 dense pages |

- **E2 is not computable here.** It targets boxes that cross a *confirmed* gutter. The score
  CSV stores bands, not boxes, and no gutter is confirmed until the Phase 0 column labels
  are scored. E2sup is the page-level superset.
- **E3/E4 is nearly uninformative as a bound.** Any page with one tall Surya box qualifies:
  3,887 of 7,826 scored pages, 76.8% of the budget, and 9,030 of Tulsa 1921's 9,035. Table (c)
  gives the tighter per-entry view of which budget entries have a tall baseline box.
- **The hoist set was regenerated, not found.** The 2026-09-22 evidence saved no page list.
  `hoist_pages.py` re-applies `hoist_harm.py`'s mid-page test to today's code, geometry
  only, on every census page that hoists a line. It finds 2,715 pages: 1,670 past Guard 1
  (7,658 mid-page lines) and 1,045 that Guard 1 stops. The 2026-09-22 run found 1,676 (7,346)
  and 997, on commit `8740c4a`, 10,406 pages, the first `.txt` alphabetically and the 15 px
  floor (`hoist_pages.out`). N4 includes the Guard 1 pages, because option A is meant to
  let 960 of them through.

Upper bounds (budget entries; share of the 37,278 budget): N4 15,613 (41.9%), E1 24,415
(65.5%), E2sup 13,643 (36.6%), E6 4,872 (13.1%), E7 1,195 (3.2%), E5 2,918 (7.8%), E3/E4
28,644 (76.8%), E3-E5 28,969 (77.7%).

## The `ran` split (table b)

`docs/evidence/2026-12-06-column-census/validate_census.py --only ran --pick-csv` runs the real
`align_image()` in memory on all 1,191 census `ran` pages. It writes `(page, pick)` to
`output/_phase0/ran_pick.csv`: 643 per-column, 548 whole-page, the same as the earlier
`validate_census_ran.out`. Over all collections the `ran` budget is 1,282 entries on pages
that ship per-column and 561 on pages that ship whole-page.

## Blind spots

- **Lenient bands.** A tall box holding several printed lines, and a neighbour with the same
  surname, both score good or partial. Table (a)'s `uncertain` column counts the first. The
  second is not counted anywhere. Surya on Tovey's looks better than it is for this reason.
- **The judge reads "what is printed" from detector lines** (Surya's and Indra's), not from
  the image. A line both detectors miss or misread cannot be found.
- **Coverage.** Only pages with Surya lines, an Indra mirror file, Gemini text and an
  entries file are scored (`compare_detectors.eligible_pages()`). Entries without identity
  words are not scored.
- **Invisible collections.** 8 census collections, 1,377 pages, have no `*_entries.json` at
  all, so the budget cannot see them, whatever their mirrors:
  Hearne's Brooklyn (`hearnes_brooklyn_city_directory_for_hearnesbrooklync1852`, 584 pages),
  Lain's Brooklyn street directory (`lain_s_brooklyn_street_directory_and_buy_ldpd_11290437_000`, 276),
  Miller's New York as it is (`miller_s_new_york_as_it_is_or_stranger_s_16012298`, 258),
  Hand-book of cycling clubs (`hand_book_of_cycling_clubs_in_the_city_o_42045172`, 104),
  New Harlem Blue Book (`new_harlem_blue_book_e8de8ea0`, 104),
  Arkansas white and yellow pages (`arkansas_white_pages_and_yellow_pages_ca_usteledirec0`, 27),
  Classified directory of Negro business (`the_classified_directory_of_negro_busine_classifieddirect00bu`, 20),
  New York Herald 1847 (`the_new_york_herald_new_york_n_y_1840_19_sn83030313_1847_04_30_ed1`, 4).
  Lain street (100 Guard 2 pages) is one the roadmap's E6 names. Its Guard 2 pages are not
  in any E6 bound here.
- **Upper bounds are page-level.** They say which entries a phase could reach, not that it
  will.

## Validation (`validation.out`, `validate_budget.py`)

The per-entry CSVs, summed into `entry_placement.py`'s table, reproduce the committed results:

- Breweries, `surya`: exactly (24,142 entries, 68.4 / 19.7 / 4.9 / 7.1%).
- Green Books, `surya` and `cascade`, scoring the first entries file by name as the committed
  run did: exactly (106,792 entries; 90.3% / 87.1% good).
- Tulsa 1921 without the street entries (the committed run predates PR #15, which unplaced
  them): `surya` 62.9 / 28.5 / 4.1 / 4.5% against the committed 63.0 / 28.2 / 4.1 / 4.6%, and
  `cascade` 61.7 / 30.7 / 4.1 / 3.6% against 61.9 / 30.4 / 4.0 / 3.6%.
- Brewery `published` differs: Tovey's aligned JSON on disk was re-aligned after the committed
  run.
- An adversarial re-check recomputed the reconciliation independently and re-scored 16,426
  entries (Tulsa 1921 and one Green Book volume) with 0 mismatches. It could not reproduce
  the 22.1% street figure's stated origin; only the published-box reading matches it exactly.

## Commands

```bash
D=docs/evidence/2026-12-07-phase0-baseline/budget; O=output/_phase0/budget
M=output/_indra_lines_2048_nosplit
S() { ./.venv/bin/python $D/error_budget.py score --mirror-root $M --workers 5 "$@"; }

# 0. Inputs the report reads (already written; rerun only if the census changes)
./.venv/bin/python docs/evidence/2026-12-06-column-census/validate_census.py \
    --only ran --per-branch 99999 --workers 3 --pick-csv output/_phase0/ran_pick.csv \
    > docs/evidence/2026-12-06-column-census/validate_census_ran.out          # ~3 min
./.venv/bin/python $D/hoist_pages.py > $D/hoist_pages.out                    # ~5 s

# 1. Score, one CSV per chunk (each under 10 minutes). Chunks may be any partition:
#    an entry scored twice fails the report. The first nine are reconstructed from
#    their CSVs' page ranges; the rest are the commands as run.
S output/tulsa_1921/ --pages '0[01]*' --out $O/tulsa_1921_a.csv
S output/tulsa_1921/ --pages '0[23]*' --out $O/tulsa_1921_b.csv
S output/tulsa_1921/ --pages '04*'    --out $O/tulsa_1921_c.csv
#    gb_green_book_{1,2,3}.csv: output/green_books_and_related/the_green_book_9ea5d5b0/<uuid>/ in three
#    groups; gb_small.csv: the go_guide, n_h_a, travelers_guide, smith_s and hackley volumes;
#    gb_travelguide.csv: travelguide_634f3af0/*/; brewers.csv: the 12 brewery volumes
for g in '0[01]*' '0[23]*' '0[45]*' '0[67]*' '0[89]*'; do
  S output/tulsa_1922/ --pages "$g" --out "$O/tulsa_1922_${g:2:2}.csv"     # tulsa_1922_01.csv ... _89.csv (as run: ${g:1:2}, files renamed after)
done
S output/the_national_directory_of_morticians_nationaldirectornati/ --out $O/morticians.csv
S output/1869_geo_p_rowell_and_co_s_american_news_sn82007064_gdc_sn82007064_1869/ --out $O/rowell.csv
S output/woods_directory_73644404/ --out $O/woods.csv
S output/lain_healy_s_brooklyn_directory_for_the_1897BPL/ output/the_new_york_directory_for_1786_containi_96203733/ \
  output/the_negro_motorist_green_book_2016298176/ 'output/greenbook:88/' --out $O/misc_a.csv
S output/afro-american-travel-guide-195*/ output/b4affe50-7ca3-013f-af86-0242ac110002/ \
  output/broadway_in_1851_broadwayin185100dogg/ output/directory_of_the_grand_and_subordinate_l_74175569/ \
  output/gazetteer_of_surface_waters_of_iowa_unk82032541/ output/hodges_new_york_city_nurses_directory_19_101190998.nlm.nih.go/ \
  output/london-1841-booksellers/ output/louisburg_franklinton_wake_forest_phone_louisburgfrankli1924/ --out $O/misc_b.csv

# 2. Report over every chunk (~20 s per 200k entries)
./.venv/bin/python $D/error_budget.py report $O/*.csv --merged output/_phase0/budget_entries.csv > $D/budget.out

# Checks
./.venv/bin/python -m pytest $D/test_error_budget.py
./.venv/bin/python $D/validate_budget.py $O/*.csv --gb-first output/_phase0/budget_validation/gb_first.csv > $D/validation.out
./.venv/bin/python $D/street_definitions.py > $D/street_definitions.out     # ~2 min, 3 workers
```

`budget_partial.out` is the report over the first nine chunks only (Tulsa 1921, Green Books,
breweries: 200,655 entries, 5,126 pages), run before the rest finished.
