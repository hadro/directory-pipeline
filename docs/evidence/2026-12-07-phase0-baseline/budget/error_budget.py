#!/usr/bin/env python3
"""The error budget (roadmap N1): where the wrong, weak and unplaced entry boxes are.

Measures, per entry, what entry_placement.py measures per page, so the entries can
be counted by collection, by census branch (output/_phase0/census_pages.csv) and by
tall box. The judge is entry_placement.py's, imported, not copied: Gemini text is
aligned onto Surya and Indra lines in memory, the page's entries are bound with the
shipped binder, and each entry is banded good / partial / weak / wrong / unplaced by
the share of its identity words printed inside its box (read by Surya and by Indra,
whichever shares more). A box over TALL x its detector's median line height is tall.

Configurations:

  published     the box on disk: the aligned line carrying the entry's canvas_fragment
  surya         Surya at the shipped (width-aware) floor: today's main, the BASELINE
  surya_join    the same, with common.join_rows
  cascade       Indra, or Surya where common.cascade_pick says so. Both detectors at
                the shipped floor, as the README's Tulsa and Green Book tables were
                (width_floor.py); entry_placement.py on main runs its cascade with
                the floor off, as the 2026-11-18 brewery run did
  cascade_join  the same, with common.join_rows (picture mask off everywhere)

The budget is wrong + weak + unplaced under the baseline. "Recoverable" is the part
of it that another configuration boxes good or partial.

Blind spots: entry_placement.py's. It is lenient for tall boxes and same-surname
neighbours; it scores only pages with Surya lines, an Indra mirror file, Gemini text
and entries; entries without identity words are not scored. The reading layer is
the baseline Surya and Indra lines in every configuration.

Each volume's entries file is the NER model its pipeline_state.json records, else the
model of the published explorer (entries_{model}_explorer.html in the volume or a
parent), else the only model present; --ner-model overrides ('*' = first by name,
entry_placement.py's default). The choice is printed.

The report also prints: the street-page row (pages whose entries carry street_name, the
set behind roadmap Phase 1's "Tulsa street pages" bar); both objectives side by side
(the budget, and Phase 2's good share and wrong + weak among placed); an 'uncertain'
column (tall boxes among good and partial entries); the census branch 'ran' split by
_alignment_cost's real pick (output/_phase0/ran_pick.csv, validate_census.py
--pick-csv); and phases ranked by entries: Phase 1 and 2 as measured arms, Phases 3-4 as
UPPER BOUNDS (budget entries on the pages each can touch, from the census CSV and
output/_phase0/hoist_pages.csv, hoist_pages.py). README.md says what each table means.

    D=docs/evidence/2026-12-07-phase0-baseline/budget M=output/_indra_lines_2048_nosplit
    ./.venv/bin/python $D/error_budget.py score output/tulsa_1921/ --mirror-root $M \\
        --out output/_phase0/budget/tulsa_1921.csv
    ./.venv/bin/python $D/error_budget.py report output/_phase0/budget/*.csv \\
        --merged output/_phase0/budget_entries.csv
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
JUDGE = REPO / "docs" / "evidence" / "2026-11-17-indra-lines"
sys.path.insert(0, str(JUDGE))
from common import TALL, cascade_pick, read_gemini  # noqa: E402
from compare_detectors import eligible_pages  # noqa: E402
from entry_placement import SHIPPED_FLOOR, aligned_on_disk, band, detector_boxes, printed_share  # noqa: E402

sys.path.insert(0, str(REPO))
import pipeline.align_ocr as A  # noqa: E402
from utils.entry_binding import identity_tokens  # noqa: E402
from utils.models import model_slug  # noqa: E402

CONFIGS = ("published", "surya", "surya_join", "cascade", "cascade_join")
BASE = "surya"
BANDS = ("good", "partial", "weak", "wrong", "unplaced")
BUDGET = ("weak", "wrong", "unplaced")
NOT_IN_CENSUS = "(not in census)"


# ── scoring ──────────────────────────────────────────────────────────────────

def ner_model_for(vol: Path, output_root: Path) -> tuple[str, str]:
    """(slug, why) for the entries files of the pages in *vol*."""
    present = {p.name for p in vol.glob("*_entries.json")}
    has = lambda s: any(n.endswith(f"_{s}_entries.json") for n in present)  # noqa: E731
    root = output_root.resolve()
    for d in [vol.resolve(), *vol.resolve().parents]:
        st = d / "pipeline_state.json"
        if st.exists():
            m = json.loads(st.read_text(encoding="utf-8")).get("ner_model")
            if m and has(model_slug(m)):
                return model_slug(m), f"pipeline_state.json in {d.relative_to(root)}"
        for h in sorted(d.glob("entries_*_explorer.html")):
            s = h.name[len("entries_"):-len("_explorer.html")]
            if has(s):
                return s, f"published explorer {h.relative_to(root)}"
        if d == root:
            break
    slugs = {n.rsplit("_", 2)[-2] for n in present}   # shortcut: assumes no "_" in a slug (true of every model in use)
    if len(slugs) == 1:
        return slugs.pop(), "the only model present"
    sys.exit(f"{vol}: entries from {sorted(slugs)} and nothing says which is published; pass --ner-model")


def score_page(job):
    """One row per scored entry of one page, plus the wiring count (as entry_placement)."""
    page, surya, indra, gem, ent_path = job
    entries = [(i, e) for i, e in enumerate(json.loads(ent_path.read_text(encoding="utf-8")).get("entries", []))
               if identity_tokens(e)]
    gl, ads = read_gemini(gem)
    if not entries or not gl:
        return [], (0, 0)
    idx, ents = [i for i, _ in entries], [e for _, e in entries]
    img = surya.parent / (surya.name[: -len("_surya.json")] + ".jpg")
    page_bbox, s_read, _ = A.parse_surya(surya, min_confidence=0.0)
    _, i_read, _ = A.parse_surya(indra, min_confidence=0.0)
    width = page_bbox[2]

    boxes, meds, pick = {}, {}, {}
    disk = aligned_on_disk(img, ents)
    on_disk = {(tuple(ln["bbox"]), ln.get("gemini_text", "")) for ln in disk}
    by_frag = {ln.get("canvas_fragment"): ln["bbox"] for ln in disk}
    boxes["published"] = [by_frag.get(e.get("canvas_fragment")) for e in ents]
    for join, sfx in ((False, ""), (True, "_join")):
        s_box, s_dis, s_med, bound = detector_boxes(surya, gl, ads, ents, width, SHIPPED_FLOOR, join=join)
        i_box, i_dis, i_med, _ = detector_boxes(indra, gl, ads, ents, width, SHIPPED_FLOOR, join=join)
        boxes["surya" + sfx], meds["surya" + sfx] = s_box, s_med
        pick[sfx] = cascade_pick(s_dis, i_dis)
        boxes["cascade" + sfx], meds["cascade" + sfx] = (s_box, s_med) if pick[sfx] == "surya" else (i_box, i_med)
        if not join:
            wiring = (len(set(bound) & on_disk), len(bound))
    meds["published"] = meds["surya"]

    rows = []
    for k, (i, e) in enumerate(entries):
        r = {"page": page, "collection": page.split("/", 1)[0], "entry": i,
             "pick": pick[""], "pick_join": pick["_join"]}
        for c in CONFIGS:
            b = boxes[c][k]
            r[f"{c}_band"] = band(None if b is None else printed_share(e, b, (s_read, i_read)))
            r[f"{c}_tall"] = int(bool(b and meds[c] and b[3] - b[1] > TALL * meds[c]))
        rows.append(r)
    return rows, wiring


def cmd_score(args):
    out_root = args.output_root.resolve()
    jobs, models = [], {}
    for vol in args.volumes:
        rel = vol.resolve().relative_to(out_root)
        mirror = args.mirror_root / rel
        for key, surya, indra, gem in eligible_pages(vol, mirror, None):
            if args.pages and not fnmatch.fnmatch(Path(key).name, args.pages):
                continue
            d = surya.parent
            if d not in models:
                models[d] = (args.ner_model, "--ner-model") if args.ner_model else ner_model_for(d, args.output_root)
            stem = surya.name[: -len("_surya.json")]
            ents = sorted(d.glob(f"{stem}_{models[d][0]}_entries.json"))
            if ents:
                page = (vol.resolve() / Path(*Path(key).parts[1:])).relative_to(out_root).as_posix()
                jobs.append((page, surya, indra, gem, ents[0]))
    for d, (m, why) in sorted(models.items()):
        print(f"  {d.resolve().relative_to(out_root)}: {m} ({why})", file=sys.stderr)
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        sys.exit("No page has Surya lines, Indra lines, Gemini text and entries.")

    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(score_page, jobs, chunksize=2))
    secs = time.time() - t0
    rows = [r for rr, _ in res for r in rr]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["page"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(jobs)} pages, {sum(bool(rr) for rr, _ in res)} with scored entries, {len(rows)} entries "
          f"-> {args.out}. {secs:.0f} s with {args.workers} workers ({secs / len(jobs) * 100:.0f} s per 100 pages).")
    print(f"Wiring: {sum(w[0] for _, w in res)} of {sum(w[1] for _, w in res)} lines of the in-memory "
          "Surya alignment are in the aligned JSON on disk.")


# ── aggregation ──────────────────────────────────────────────────────────────

AFTER_P1 = "surya_join"   # later phases act on what Phase 1 leaves


def split_ran(branch_of: dict[str, str], pick_of: dict[str, str]) -> dict[str, str]:
    """Census branch 'ran' -> 'ran:per-column' / 'ran:whole-page', by _alignment_cost's real pick."""
    missing = [p for p, b in branch_of.items() if b == "ran" and p not in pick_of]
    assert not missing, f"{len(missing)} ran pages have no pick, e.g. {missing[:3]}"
    return {p: f"ran:{pick_of[p]}" if b == "ran" else b for p, b in branch_of.items()}


TARGET_BRANCH = {"E6": "guard2", "E7": "span_fail", "E5": "locate_fail"}


def target_sets(census: list[dict], hoist_mid: set[str]) -> dict[str, set[str]]:
    """Pages each later phase can touch (upper bounds), from the census CSV and the hoist set.
    E2 (boxes crossing a confirmed gutter) is not here: the CSV keeps bands, not boxes."""
    n = lambda r, k: int(r[k])  # noqa: E731
    pages = lambda f: {r["page"] for r in census if f(r)}  # noqa: E731
    t = {"N4": set(hoist_mid),
         "E1": pages(lambda r: n(r, "gutters_crossed") > 0 or
                     (n(r, "n_gutters_midpoint") == 0 and n(r, "n_gutters_narrow") > 0)),
         "E2sup": pages(lambda r: n(r, "gutters_crossed") > 0),
         **{k: pages(lambda r, b=b: r["branch"] == b) for k, b in TARGET_BRANCH.items()},
         "E3/E4": pages(lambda r: n(r, "n_tall_boxes") > 0)}
    t["E3-E5"] = t["E5"] | t["E3/E4"]
    return t


TARGET_DESC = {
    "N4": "Phase 3 N4 option A: pages hoisting a mid-page line (hoist_pages.csv, n_mid > 0)",
    "E1": "Phase 3 E1 bake-off: a midpoint gutter crossed by a body line, or a narrow-profile-only gutter",
    "E2sup": "Phase 3 E2, page superset only: a midpoint gutter crossed by a body line",
    "E6": "Phase 4 E6: Guard 2 pages (needs its cause census first)",
    "E7": "Phase 4 E7: span_fail pages",
    "E5": "Phase 4 E5 (column start): locate_fail pages",
    "E3/E4": "Phase 4 E3/E4 (strips, tall-box split): pages with >= 1 tall Surya box (census n_tall_boxes)",
    "E3-E5": "Phase 4 E3-E5: union of the two rows above",
}


def aggregate(rows: list[dict], branch_of: dict[str, str], street: set[str] = frozenset(),
              targets: dict[str, set[str]] | None = None) -> dict:
    """Count every entry once into each table. Pure: test_error_budget.py checks it.
    *street*: pages of the street-page row; *targets*: phase name -> pages it can touch."""
    seen = Counter((r["page"], str(r["entry"])) for r in rows)
    dup = [k for k, n in seen.items() if n > 1]
    assert not dup, f"{len(dup)} entries appear twice, e.g. {dup[:3]}"
    targets = targets or {}
    t = {"n": len(rows), "bands": Counter(), "tall": Counter(), "by_coll": Counter(),
         "branch_all": Counter(), "budget": Counter(), "budget_tall": Counter(),
         "recover": Counter(), "lost": Counter(), "missing": set(), "pages": {r["page"] for r in rows},
         "uncertain": Counter(), "street": Counter(), "street_n": Counter(), "street_pages": set(),
         "targets": list(targets), "target_n": Counter(), "target_budget": Counter(),
         "target_resid": Counter(), "target_pages": Counter()}
    for name, pages in targets.items():
        t["target_pages"][name] = len(pages & t["pages"])
    for r in rows:
        coll = r["collection"]
        branch = branch_of.get(r["page"], NOT_IN_CENSUS)
        if branch == NOT_IN_CENSUS:
            t["missing"].add(r["page"])
        t["by_coll"][coll] += 1
        t["branch_all"][coll, branch] += 1
        is_street = r["page"] in street
        if is_street:
            t["street_n"][coll] += 1
            t["street_pages"].add(r["page"])
        for c in CONFIGS:
            b = r[f"{c}_band"]
            t["bands"][coll, c, b] += 1
            t["tall"][coll, c] += int(r[f"{c}_tall"])
            t["uncertain"][coll, c] += b in ("good", "partial") and bool(int(r[f"{c}_tall"]))
            if is_street:
                t["street"][coll, c, b] += 1
        in_budget = r[f"{BASE}_band"] in BUDGET
        for c in CONFIGS[2:]:
            ok = r[f"{c}_band"] in ("good", "partial")
            t["recover"][coll, c] += in_budget and ok
            t["lost"][coll, c] += (not in_budget) and not ok
        for name, pages in targets.items():
            if r["page"] in pages:
                t["target_n"][name, coll] += 1
                t["target_budget"][name, coll] += in_budget
                t["target_resid"][name, coll] += r[f"{AFTER_P1}_band"] in BUDGET
        if in_budget:
            t["budget"][coll, branch] += 1
            t["budget_tall"][coll, "unplaced" if r[f"{BASE}_band"] == "unplaced"
                             else "tall" if int(r[f"{BASE}_tall"]) else "not tall"] += 1
    return t


def reconcile(t: dict) -> list[str]:
    """Each table's cells sum to the entries scored (or to the budget). Raises if not."""
    n, colls = t["n"], list(t["by_coll"])
    budget = sum(t["budget"].values())
    sn = sum(t["street_n"].values())
    in_budget = lambda c, k: sum(t["bands"][k, c, b] for b in BUDGET)  # noqa: E731
    checks = [("entries by collection", sum(t["by_coll"].values()), n),
              ("entries by collection x branch", sum(t["branch_all"].values()), n),
              ("budget by collection x branch", budget, sum(in_budget(BASE, k) for k in colls)),
              ("budget by tall flag", sum(t["budget_tall"].values()), budget),
              (f"objectives: {BASE} budget per collection = budget by branch",
               sum(in_budget(BASE, k) for k in colls), budget)]
    checks += [(f"objectives: {c} budget + good + partial", sum(in_budget(c, k) + t["bands"][k, c, "good"]
                                                                + t["bands"][k, c, "partial"] for k in colls), n)
               for c in CONFIGS]
    checks += [(f"{c} bands", sum(t["bands"][k, c, b] for k in colls for b in BANDS), n) for c in CONFIGS]
    checks += [(f"street pages, {c} bands", sum(v for (k, cc, b), v in t["street"].items() if cc == c), sn)
               for c in CONFIGS]
    for c in CONFIGS:
        # 'uncertain' is a subset of good + partial, per collection
        over = [k for k in colls if t["uncertain"][k, c] > t["bands"][k, c, "good"] + t["bands"][k, c, "partial"]]
        assert not over, f"uncertain exceeds good + partial for {c} on {over}"
    for name in t["targets"]:
        for k in colls:   # an upper bound is a subset of its collection's entries and budget
            assert t["target_budget"][name, k] <= in_budget(BASE, k), (name, k)
            assert t["target_resid"][name, k] <= t["target_n"][name, k] <= t["by_coll"][k], (name, k)
        branch = TARGET_BRANCH.get(name)
        if branch:        # a branch-defined set must equal that branch's cells in table (b)
            checks.append((f"target {name} budget = branch {branch} in (b)",
                           sum(t["target_budget"][name, k] for k in colls),
                           sum(v for (k, br), v in t["budget"].items() if br == branch)))
            checks.append((f"target {name} entries = branch {branch} in (b)",
                           sum(t["target_n"][name, k] for k in colls),
                           sum(v for (k, br), v in t["branch_all"].items() if br == branch)))
    for name, got, want in checks:
        assert got == want, f"reconciliation failed: {name} sums to {got}, not {want}"
    return [f"{name}: {got} = {want}" for name, got, want in checks]


def pct(a, b):
    return f"{a / b * 100:5.1f}%" if b else "    -"


def report(t: dict) -> None:
    colls = sorted(t["by_coll"])
    budget = sum(t["budget"].values())
    print(f"{t['n']} entries scored on {len(t['pages'])} pages, {len(colls)} collections. "
          f"Budget (baseline {BASE}: wrong + weak + unplaced): {budget} entries ({pct(budget, t['n'])}).\n")

    print("(a) Bands per collection. Counts; shares are of placed entries, as entry_placement.py prints them.\n"
          "    'uncertain': good or partial entries whose box is tall (several printed lines), the lenient\n"
          "    band the budget hides; its share is of good + partial.")
    print(f"{'collection':50s}{'config':13s}{'entries':>8s}{'unplaced':>9s}"
          + "".join(f"{b:>15s}" for b in (*BANDS[:4], "tall", "uncertain")))
    for k in colls + ["ALL"]:
        sel = colls if k == "ALL" else [k]
        for c in CONFIGS:
            n = sum(t["by_coll"][kk] for kk in sel)
            bd = {b: sum(t["bands"][kk, c, b] for kk in sel) for b in BANDS}
            placed = n - bd["unplaced"]
            unc = sum(t["uncertain"][kk, c] for kk in sel)
            cells = [bd[b] for b in BANDS[:4]] + [sum(t["tall"][kk, c] for kk in sel)]
            print(f"{k:50s}{c:13s}{n:8d}{bd['unplaced']:9d}"
                  + "".join(f"{x:8d} {pct(x, placed)}" for x in cells)
                  + f"{unc:8d} {pct(unc, bd['good'] + bd['partial'])}")

    print(f"\n(b) Budget per collection x census branch. Share of the whole budget ({budget}); "
          "'entries' is every scored entry in the cell.")
    print(f"{'collection':50s}{'branch':16s}{'entries':>8s}{'budget':>8s}{'of cell':>8s}{'of budget':>10s}")
    for k, br in sorted(t["branch_all"]):
        b = t["budget"][k, br]
        print(f"{k:50s}{br:16s}{t['branch_all'][k, br]:8d}{b:8d}{pct(b, t['branch_all'][k, br]):>8s}"
              f"{pct(b, budget):>10s}")
    by_br = Counter()
    for (k, br), v in t["budget"].items():
        by_br[br] += v
    print("  all collections: " + ", ".join(f"{br} {v} ({pct(v, budget).strip()})" for br, v in by_br.most_common()))
    if t["missing"]:
        print(f"  {len(t['missing'])} scored pages are not in the census CSV (counted as '{NOT_IN_CENSUS}'): "
              + ", ".join(sorted(t["missing"])[:5]) + (" ..." if len(t["missing"]) > 5 else ""))
    else:
        print("  every scored page is in the census CSV.")

    print("\n(c) Budget by the baseline box's tall flag (unplaced entries have no box).")
    print(f"{'collection':50s}" + "".join(f"{x:>16s}" for x in ("tall", "not tall", "unplaced")))
    for k in colls + ["ALL"]:
        cells = [sum(v for (kk, f), v in t["budget_tall"].items() if f == x and k in ("ALL", kk))
                 for x in ("tall", "not tall", "unplaced")]
        print(f"{k:50s}" + "".join(f"{x:9d} {pct(x, sum(cells))}" for x in cells))

    print("\n(d) Recoverable: budget entries that another configuration boxes good or partial; "
          "'lost': baseline good/partial entries it puts in the budget.")
    print(f"{'collection':50s}{'budget':>8s}" + "".join(f"{c + ' rec/lost':>26s}" for c in CONFIGS[2:]))
    for k in colls + ["ALL"]:
        sel = colls if k == "ALL" else [k]
        b = sum(t["budget"][kk, br] for kk, br in t["budget"] if kk in sel)
        print(f"{k:50s}{b:8d}" + "".join(
            f"{sum(t['recover'][kk, c] for kk in sel):9d} {pct(sum(t['recover'][kk, c] for kk in sel), b)}"
            f" / {sum(t['lost'][kk, c] for kk in sel):7d}" for c in CONFIGS[2:]))

    print("\n(e) Both objectives, side by side; neither is picked here. Budget = wrong + weak + unplaced, a share\n"
          "    of all entries (N1). Phase 2's bar = good share and wrong + weak, shares of placed entries.")
    print(f"{'collection':50s}{'config':13s}{'budget':>15s}{'good/placed':>12s}{'(wr+wk)/placed':>15s}")
    for k in colls + ["ALL"]:
        sel = colls if k == "ALL" else [k]
        n = sum(t["by_coll"][kk] for kk in sel)
        for c in CONFIGS:
            bd = {b: sum(t["bands"][kk, c, b] for kk in sel) for b in BANDS}
            placed = n - bd["unplaced"]
            bud = sum(bd[b] for b in BUDGET)
            print(f"{k:50s}{c:13s}{bud:8d} {pct(bud, n)}{pct(bd['good'], placed):>12s}"
                  f"{pct(bd['wrong'] + bd['weak'], placed):>15s}")

    print("\n(f) Street pages: pages whose entries carry a street_name field (Tulsa 1921's street section is\n"
          "    150 pages, 21,902 entries). Counts, then wrong as a share of placed and of all entries.")
    print(f"{'collection':50s}{'config':13s}{'entries':>8s}" + "".join(f"{b:>9s}" for b in BANDS)
          + f"{'wrong/placed':>13s}{'wrong/all':>10s}")
    for k in sorted(t["street_n"]):
        n = t["street_n"][k]
        for c in CONFIGS:
            bd = {b: t["street"][k, c, b] for b in BANDS}
            print(f"{k:50s}{c:13s}{n:8d}" + "".join(f"{bd[b]:9d}" for b in BANDS)
                  + f"{pct(bd['wrong'], n - bd['unplaced']):>13s}{pct(bd['wrong'], n):>10s}")
    if not t["street_n"]:
        print("  no scored page carries street_name.")
    else:
        print(f"  {len(t['street_pages'])} street pages scored.")

    print(f"\n(g) Phases ranked by entries. MEASURED rows: budget entries the arm boxes good or partial, the\n"
          f"    baseline good/partial entries it loses to the budget, and the net. UPPER BOUND rows: every budget\n"
          f"    entry on the pages the phase can touch (the phase cannot recover more), and how many of them\n"
          f"    {AFTER_P1} (Phase 1) still leaves in the budget. Upper bounds overlap one another; do not add them.")
    print(f"{'phase':10s}{'kind':13s}{'pages':>7s}{'entries':>9s}{'budget/recov':>14s}{'of budget':>10s}"
          f"{'lost':>7s}{'net':>8s}{'left by ' + AFTER_P1:>22s}")
    arms = (("P1 N2", "surya_join"), ("P2 N5", "cascade"), ("P2 N5", "cascade_join"))
    for ph, c in arms:
        rec, lost = sum(t["recover"][k, c] for k in colls), sum(t["lost"][k, c] for k in colls)
        print(f"{ph:10s}{'measured':13s}{len(t['pages']):7d}{t['n']:9d}{rec:14d}{pct(rec, budget):>10s}"
              f"{lost:7d}{rec - lost:8d}{'':>22s}  {c}")
    for name in t["targets"]:
        tb = sum(t["target_budget"][name, k] for k in colls)
        tr = sum(t["target_resid"][name, k] for k in colls)
        print(f"{name:10s}{'upper bound':13s}{t['target_pages'][name]:7d}"
              f"{sum(t['target_n'][name, k] for k in colls):9d}{tb:14d}{pct(tb, budget):>10s}"
              f"{'':>7s}{'':>8s}{tr:22d}")
    print("  E2 (split boxes crossing a confirmed gutter): NOT COMPUTABLE here. The score CSV keeps each\n"
          "  entry's band, not its box, and no gutter is confirmed until the Phase 0 labels are scored.\n"
          "  E2sup is its page-level superset.")
    for name in t["targets"]:
        print(f"  {name:6s} {TARGET_DESC.get(name, name)}")
    if t["targets"]:
        print("\n  Upper-bound budget entries per collection (columns as above):")
        print(f"  {'collection':50s}{'budget':>8s}" + "".join(f"{nm:>8s}" for nm in t["targets"]))
        for k in colls:
            print(f"  {k:50s}{sum(t['budget'][kk, br] for kk, br in t['budget'] if kk == k):8d}"
                  + "".join(f"{t['target_budget'][nm, k]:8d}" for nm in t["targets"]))

    print("\n(h) Reconciliation: every scored entry counted exactly once in every table.")
    for line in reconcile(t):
        print("  " + line)


def street_pages(pages: set[str], output_root: Path) -> set[str]:
    """Scored pages whose entries file carries a street_name field (any NER model's file)."""
    out = set()
    for p in pages:
        img = output_root / p
        if any('"street_name"' in f.read_text(encoding="utf-8")
               for f in img.parent.glob(f"{img.stem}_*_entries.json")):
            out.add(p)
    return out


def cmd_report(args):
    rows = []
    for p in args.csvs:
        with open(p, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    with open(args.census, newline="", encoding="utf-8") as f:
        census = list(csv.DictReader(f))
    with open(args.ran_pick, newline="", encoding="utf-8") as f:
        pick_of = {r["page"]: r["pick"] for r in csv.DictReader(f)}
    with open(args.hoist, newline="", encoding="utf-8") as f:
        hoist_mid = {r["page"] for r in csv.DictReader(f) if int(r["n_mid"])}
    branch_of = split_ran({r["page"]: r["branch"] for r in census}, pick_of)
    street = street_pages({r["page"] for r in rows}, args.output_root)
    report(aggregate(rows, branch_of, street, target_sets(census, hoist_mid)))
    if args.merged:
        with open(args.merged, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{len(rows)} rows -> {args.merged}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="Score entries on some volumes; one CSV row per entry")
    s.add_argument("volumes", nargs="+", type=Path)
    s.add_argument("--mirror-root", type=Path, required=True)
    s.add_argument("--output-root", type=Path, default=REPO / "output")
    s.add_argument("--pages", metavar="GLOB", help="Only image filenames matching this glob")
    s.add_argument("--limit", type=int, help="Only the first N eligible pages (timing)")
    s.add_argument("--ner-model", metavar="SLUG", help="Score {stem}_{SLUG}_entries.json everywhere")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report", help="Print the budget tables from score CSVs")
    r.add_argument("csvs", nargs="+", type=Path)
    r.add_argument("--census", type=Path, default=REPO / "output" / "_phase0" / "census_pages.csv")
    r.add_argument("--merged", type=Path, help="Also write all rows to this one CSV")
    r.add_argument("--ran-pick", type=Path, default=REPO / "output" / "_phase0" / "ran_pick.csv",
                   help="(page, pick) per census 'ran' page (validate_census.py --pick-csv)")
    r.add_argument("--hoist", type=Path, default=REPO / "output" / "_phase0" / "hoist_pages.csv",
                   help="mid-page hoist pages (hoist_pages.py)")
    r.add_argument("--output-root", type=Path, default=REPO / "output", help="to find street_name entries")
    args = ap.parse_args()
    (cmd_score if args.cmd == "score" else cmd_report)(args)


if __name__ == "__main__":
    main()
