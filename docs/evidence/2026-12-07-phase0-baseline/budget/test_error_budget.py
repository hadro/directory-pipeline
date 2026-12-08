"""error_budget.aggregate counts each entry once, and the shares sum to 100%; the report's
ran split, target sets, street row and 'uncertain' column count what they say.

    ./.venv/bin/python -m pytest docs/evidence/2026-12-07-phase0-baseline/budget/test_error_budget.py
    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/budget/test_error_budget.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from error_budget import (AFTER_P1, BASE, CONFIGS, NOT_IN_CENSUS, aggregate, reconcile,  # noqa: E402
                          split_ran, target_sets)


def row(page, entry, base, other="good", tall=0, after_p1=None):
    r = {"page": page, "collection": page.split("/")[0], "entry": entry}
    for c in CONFIGS:
        r[f"{c}_band"], r[f"{c}_tall"] = (base, tall) if c == BASE else (other, 0)
    if after_p1:
        r[f"{AFTER_P1}_band"] = after_p1
    return r


ROWS = [
    row("a/1.jpg", 0, "good"), row("a/1.jpg", 1, "wrong", tall=1), row("a/1.jpg", 2, "unplaced"),
    row("a/2.jpg", 0, "weak", other="wrong"), row("a/2.jpg", 1, "partial", other="weak"),
    row("b/1.jpg", 0, "wrong"), row("b/1.jpg", 1, "good", tall=1),
    row("b/9.jpg", 0, "unplaced"),                          # page not in the census
]
CENSUS = {"a/1.jpg": "ran", "a/2.jpg": "guard1", "b/1.jpg": "no_gutter"}


def census_row(page, branch, crossed=0, mid=1, narrow=0, tall=0):
    return {"page": page, "branch": branch, "gutters_crossed": str(crossed), "n_gutters_midpoint": str(mid),
            "n_gutters_narrow": str(narrow), "n_tall_boxes": str(tall)}


def test_each_entry_counted_once():
    t = aggregate(ROWS, CENSUS)
    reconcile(t)                                             # raises if any table's sum is off
    assert t["n"] == 8 and sum(t["by_coll"].values()) == 8
    assert dict(t["budget"]) == {("a", "ran"): 2, ("a", "guard1"): 1, ("b", "no_gutter"): 1,
                                 ("b", NOT_IN_CENSUS): 1}
    assert t["missing"] == {"b/9.jpg"}
    assert dict(t["budget_tall"]) == {("a", "tall"): 1, ("a", "unplaced"): 1, ("a", "not tall"): 1,
                                      ("b", "not tall"): 1, ("b", "unplaced"): 1}
    # a/2 entry 0 is budget under every config: not recovered; a/2 entry 1 is lost.
    assert t["recover"]["a", "cascade"] == 2 and t["lost"]["a", "cascade"] == 1
    assert t["recover"]["b", "cascade"] == 2 and t["lost"]["b", "cascade"] == 0


def test_shares_sum_to_100():
    t = aggregate(ROWS, CENSUS)
    budget = sum(t["budget"].values())
    assert abs(sum(v / budget for v in t["budget"].values()) - 1) < 1e-12
    for c in CONFIGS:
        n = sum(v for (k, cc, b), v in t["bands"].items() if cc == c)
        assert n == t["n"]
        placed = n - sum(v for (k, cc, b), v in t["bands"].items() if cc == c and b == "unplaced")
        assert abs(sum(v / placed for (k, cc, b), v in t["bands"].items()
                       if cc == c and b != "unplaced") - 1) < 1e-12


def test_duplicate_entry_is_refused():
    try:
        aggregate(ROWS + [row("a/1.jpg", 0, "good")], CENSUS)
    except AssertionError as e:
        assert "twice" in str(e)
    else:
        raise AssertionError("a duplicated entry was counted")


def test_reconcile_catches_a_miscount():
    t = aggregate(ROWS, CENSUS)
    t["budget"]["a", "ran"] += 1
    try:
        reconcile(t)
    except AssertionError as e:
        assert "reconciliation failed" in str(e)
    else:
        raise AssertionError("a miscounted budget cell passed reconciliation")


def test_split_ran():
    br = split_ran(CENSUS, {"a/1.jpg": "whole-page"})
    assert br == {"a/1.jpg": "ran:whole-page", "a/2.jpg": "guard1", "b/1.jpg": "no_gutter"}
    t = aggregate(ROWS, br)
    reconcile(t)
    assert t["budget"]["a", "ran:whole-page"] == 2 and t["budget"]["a", "ran"] == 0
    try:
        split_ran(CENSUS, {})
    except AssertionError as e:
        assert "no pick" in str(e)
    else:
        raise AssertionError("a ran page without a pick was let through")


def test_uncertain_is_tall_good_or_partial_only():
    t = aggregate(ROWS, CENSUS)
    # BASE: a/1 entry 1 is tall but wrong (not uncertain); b/1 entry 1 is tall and good.
    assert t["uncertain"]["a", BASE] == 0 and t["uncertain"]["b", BASE] == 1
    assert all(t["uncertain"][k, c] == 0 for k in "ab" for c in CONFIGS if c != BASE)


def test_street_row():
    t = aggregate(ROWS, CENSUS, street={"a/1.jpg"})
    reconcile(t)
    assert t["street_n"] == {"a": 3} and t["street_pages"] == {"a/1.jpg"}
    assert {b: t["street"]["a", BASE, b] for b in ("good", "wrong", "unplaced")} == \
        {"good": 1, "wrong": 1, "unplaced": 1}


def test_target_sets_and_upper_bounds():
    census = [census_row("a/1.jpg", "ran", crossed=1, tall=2),
              census_row("a/2.jpg", "guard1", mid=0, narrow=1),
              census_row("b/1.jpg", "no_gutter", mid=0),
              census_row("c/1.jpg", "guard2"), census_row("c/2.jpg", "span_fail"),
              census_row("c/3.jpg", "locate_fail")]
    ts = target_sets(census, hoist_mid={"a/2.jpg"})
    assert ts["N4"] == {"a/2.jpg"}
    assert ts["E1"] == {"a/1.jpg", "a/2.jpg"} and ts["E2sup"] == {"a/1.jpg"}
    assert ts["E6"] == {"c/1.jpg"} and ts["E7"] == {"c/2.jpg"} and ts["E5"] == {"c/3.jpg"}
    assert ts["E3/E4"] == {"a/1.jpg"} and ts["E3-E5"] == {"a/1.jpg", "c/3.jpg"}

    rows = ROWS[:3] + [row("a/2.jpg", 0, "weak", after_p1="wrong"), row("a/2.jpg", 1, "partial")]
    t = aggregate(rows, CENSUS, targets=ts)
    reconcile(t)
    # E1 holds a/1 (2 budget entries, both fixed by Phase 1) and a/2 (1, still budget after it).
    assert t["target_n"]["E1", "a"] == 5 and t["target_budget"]["E1", "a"] == 3
    assert t["target_resid"]["E1", "a"] == 1
    assert t["target_pages"]["E1"] == 2 and t["target_pages"]["E6"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
