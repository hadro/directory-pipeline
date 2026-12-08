# Evidence — column-path census and gutter placement (unreviewed)

**Date:** 2026-12-06. **Status: prototype scripts, saved as they ran, not reviewed.** They
were written by research agents for `docs/plans/column-separation-roadmap.md` §2.1–2.2,
and copied here so the numbers there stay reproducible. Phase 0 of that plan reviews them
and recomputes every number from one page set; until then treat the numbers as provisional.

All are read-only over `output/` (the `*_surya.json` and Gemini `.txt` of the collections
`utils/collections.eval_collections` keeps) and print to stdout.

| script | produces |
|---|---|
| `census.py` | `plan_columns()` branch per page, by collection (`census.out`) |
| `nobreaks.py` | no-gutter pages that `_legacy_reading_order` still orders column-major |
| `narrowprof.py` | gutters found by a profile of lines under 35% of page width |
| `midpoint.py` | valley-midpoint gutters crossed by narrow body lines; distance to the nearest gap |
| `fine.py` | near-empty central gaps once wide lines are dropped (upper bound on missed gutters) |
| `gut.py` | hoist counts under the whitespace-edge gutter arm (150 pages per collection) |
| `anat.py` | page renders with Surya boxes, gutters and hoisted lines (§2.5); output not kept, 47 MB |

```bash
./.venv/bin/python docs/evidence/2026-12-06-column-census/census.py > /tmp/census.out
```
