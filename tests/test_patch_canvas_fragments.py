"""Tests for tools/patch_canvas_fragments.py — the offline fragment repair path.

This is the tool that re-binds an already-extracted volume without spending any
Gemini calls, so it is the vehicle for repairing a corpus after a re-align. Two
things it got wrong are pinned here.
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.patch_canvas_fragments import patch_item_dir  # noqa: E402

CANVAS = "https://iiif.example.org/iiif/3/1234/full/!760,760/0/default.jpg"


def frag(x, y, w, h):
    return f"{CANVAS}#xywh={x},{y},{w},{h}"


def write_page(d: Path, stem: str, *, mode: str, entries: list[dict],
               lines: list[dict], aligned_slug="gemini-2.0-flash",
               ner_slug="gemini-3.1-flash-lite", canvas_width=2400):
    (d / f"{stem}_{aligned_slug}_aligned.json").write_text(json.dumps({
        "image": f"{stem}.jpg",
        "canvas_uri": CANVAS,
        "canvas_width": canvas_width,
        "canvas_height": 4000,
        "lines": lines,
    }), encoding="utf-8")
    (d / f"{stem}_{ner_slug}_entries.json").write_text(json.dumps({
        "image": f"{stem}.jpg", "mode": mode, "entries": entries,
    }), encoding="utf-8")


def read_entries(d: Path, stem: str, ner_slug="gemini-3.1-flash-lite"):
    return json.loads((d / f"{stem}_{ner_slug}_entries.json").read_text())["entries"]


class TestModeGate:
    """Two thirds of the corpus — and every Green Book volume — is `multimodal`.

    The mode records how the NER call was made, not where the boxes came from,
    so gating on it made this tool silently skip those pages and report success.
    """

    def _page(self, tmp_path, mode):
        write_page(
            tmp_path, "0001_1234", mode=mode,
            lines=[{"gemini_text": "Hotel Theresa-2090 7th Ave.",
                    "canvas_fragment": frag(100, 200, 900, 50)}],
            entries=[{"name": "Hotel Theresa", "address": "2090 7th Ave.",
                      "canvas_fragment": CANVAS}],
        )

    def test_multimodal_pages_are_patched(self, tmp_path):
        self._page(tmp_path, "multimodal")
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert stats["patched"] == 1
        assert stats["skipped"] == 0
        assert read_entries(tmp_path, "0001_1234")[0]["canvas_fragment"] == frag(100, 200, 900, 50)

    def test_text_only_pages_are_still_patched(self, tmp_path):
        self._page(tmp_path, "text-only")
        assert patch_item_dir(tmp_path, "gemini-2.0-flash")["patched"] == 1

    def test_unknown_mode_is_skipped(self, tmp_path):
        self._page(tmp_path, "something-else")
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert stats["patched"] == 0 and stats["skipped"] == 1


class TestSharedMatcher:
    """It used to keep its own copy of the matcher, with the same bugs."""

    def test_category_cannot_supply_a_box(self, tmp_path):
        write_page(
            tmp_path, "0002_1234", mode="multimodal",
            lines=[{"gemini_text": "BEAUTY PARLORS", "canvas_fragment": frag(700, 100, 400, 50)}],
            entries=[{"name": "The Parker House", "address": "627 Erie Ave.",
                      "category": "BEAUTY PARLORS", "canvas_fragment": CANVAS}],
        )
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert stats["patched"] == 0
        assert stats["unplaced"] == 1
        # not overwritten with a guess: it stays on the whole canvas
        assert read_entries(tmp_path, "0002_1234")[0]["canvas_fragment"] == CANVAS

    def test_two_entries_cannot_share_one_box(self, tmp_path):
        write_page(
            tmp_path, "0003_1234", mode="multimodal",
            lines=[{"gemini_text": "Grand Hotel-1 A St.", "canvas_fragment": frag(10, 10, 500, 40)}],
            entries=[{"name": "Grand Hotel", "address": "1 A St.", "canvas_fragment": CANVAS},
                     {"name": "Grand Hotel", "address": "1 A St.", "canvas_fragment": CANVAS}],
        )
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        got = [e["canvas_fragment"] for e in read_entries(tmp_path, "0003_1234")]
        assert got.count(frag(10, 10, 500, 40)) == 1

    def test_dry_run_writes_nothing(self, tmp_path):
        write_page(
            tmp_path, "0004_1234", mode="multimodal",
            lines=[{"gemini_text": "Hotel Theresa-2090 7th Ave.",
                    "canvas_fragment": frag(100, 200, 900, 50)}],
            entries=[{"name": "Hotel Theresa", "address": "2090 7th Ave.",
                      "canvas_fragment": CANVAS}],
        )
        assert patch_item_dir(tmp_path, "gemini-2.0-flash", dry_run=True)["patched"] == 1
        assert read_entries(tmp_path, "0004_1234")[0]["canvas_fragment"] == CANVAS


class TestRefusalAfterRealign:
    """A refused entry used to keep whatever box it had. After a re-align that box
    belongs to the old line set: 375 such stale boxes on Tovey's, most of them
    wrong. extract_entries.py resets a refused entry to the bare canvas URI; this
    tool must do the same and record the refusal for review."""

    def _page(self, tmp_path, stem="0005_1234"):
        write_page(
            tmp_path, stem, mode="aligned-patched",
            lines=[{"gemini_text": "Hotel Theresa-2090 7th Ave.",
                    "canvas_fragment": frag(100, 200, 900, 50)},
                   {"gemini_text": "BARBER SHOPS", "canvas_fragment": frag(700, 300, 400, 50)}],
            entries=[
                # placed: its box moves to the re-aligned line
                {"name": "Hotel Theresa", "address": "2090 7th Ave.",
                 "canvas_fragment": frag(1, 2, 3, 4)},
                # refused: no line carries this name, but it holds a box from before
                {"name": "The Parker House", "address": "627 Erie Ave.",
                 "canvas_fragment": frag(5, 6, 7, 8)},
            ],
        )

    def test_stale_box_on_a_refused_entry_is_reset_to_the_bare_uri(self, tmp_path):
        self._page(tmp_path)
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        got = read_entries(tmp_path, "0005_1234")
        assert got[1]["canvas_fragment"] == CANVAS
        assert stats["unplaced"] == 1 and stats["reset"] == 1

    def test_placed_entry_still_gets_its_new_fragment(self, tmp_path):
        self._page(tmp_path)
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert read_entries(tmp_path, "0005_1234")[0]["canvas_fragment"] == frag(100, 200, 900, 50)
        assert stats["patched"] == 1

    def test_unplaced_entries_are_written(self, tmp_path):
        self._page(tmp_path)
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        data = json.loads((tmp_path / "0005_1234_gemini-3.1-flash-lite_entries.json").read_text())
        assert [u["entry_index"] for u in data["unplaced_entries"]] == [1]
        assert data["order_violations"] == 0
        assert data["aligned_model"] == "gemini-2.0-flash"

    def test_queue_written_even_when_no_box_changes(self, tmp_path):
        """A page whose boxes are already right still needs its review queue."""
        self._page(tmp_path)
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        path = tmp_path / "0005_1234_gemini-3.1-flash-lite_entries.json"
        data = json.loads(path.read_text())
        del data["unplaced_entries"]
        path.write_text(json.dumps(data))
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert stats["patched"] == 0 and stats["reset"] == 0
        assert len(json.loads(path.read_text())["unplaced_entries"]) == 1

    def test_without_canvas_uri_the_old_fragment_is_stripped(self, tmp_path):
        self._page(tmp_path)
        aligned = tmp_path / "0005_1234_gemini-2.0-flash_aligned.json"
        data = json.loads(aligned.read_text())
        del data["canvas_uri"]
        aligned.write_text(json.dumps(data))
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert read_entries(tmp_path, "0005_1234")[1]["canvas_fragment"] == CANVAS

    def test_dry_run_resets_nothing(self, tmp_path):
        self._page(tmp_path)
        assert patch_item_dir(tmp_path, "gemini-2.0-flash", dry_run=True)["reset"] == 1
        got = read_entries(tmp_path, "0005_1234")
        assert got[1]["canvas_fragment"] == frag(5, 6, 7, 8)
        assert "unplaced_entries" not in json.loads(
            (tmp_path / "0005_1234_gemini-3.1-flash-lite_entries.json").read_text())


def write_csv(d: Path, ner_slug: str, rows: list[dict]):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (d / f"entries_{ner_slug}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(d: Path, ner_slug: str):
    with (d / f"entries_{ner_slug}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


class TestCsvSync:
    """The CSV is patched in place, never rebuilt from the cache files: it holds
    columns they lack (volume_section) and can lack rows they still hold."""

    LITE = "gemini-3.1-flash-lite"
    HOTEL = {"name": "Hotel Theresa", "address": "2090 7th Ave."}
    PARKER = {"name": "The Parker House", "address": "627 Erie Ave."}

    def _page(self, d, stem="0007_1234", ner=LITE, entries=None):
        write_page(d, stem, mode="multimodal", ner_slug=ner,
                   lines=[{"gemini_text": "Hotel Theresa-2090 7th Ave.",
                           "canvas_fragment": frag(100, 200, 900, 50)}],
                   entries=entries or [dict(self.HOTEL, image=f"{stem}.jpg",
                                            canvas_fragment=CANVAS)])

    def test_fragment_patched_in_place_and_other_columns_kept(self, tmp_path):
        self._page(tmp_path)
        write_csv(tmp_path, self.LITE, [dict(self.HOTEL, canvas_fragment=CANVAS,
                                             image="0007_1234.jpg", volume_section="listings")])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        rows = read_csv(tmp_path, self.LITE)
        assert stats["csv_rows"] == 1
        assert rows == [dict(self.HOTEL, canvas_fragment=frag(100, 200, 900, 50),
                             image="0007_1234.jpg", volume_section="listings")]

    def test_rows_removed_from_the_csv_stay_removed(self, tmp_path):
        """11 invented Green Book entries were dropped from a CSV but not its cache."""
        self._page(tmp_path, entries=[dict(self.HOTEL, image="0007_1234.jpg", canvas_fragment=CANVAS),
                                      dict(self.PARKER, image="0007_1234.jpg", canvas_fragment=CANVAS)])
        write_csv(tmp_path, self.LITE, [dict(self.HOTEL, canvas_fragment=CANVAS, image="0007_1234.jpg")])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert len(read_csv(tmp_path, self.LITE)) == 1
        assert stats["csv_missing"] == 1

    def test_no_csv_is_created(self, tmp_path):
        """A stray test run's model has caches but no CSV; a new CSV would change
        which model postprocess picks."""
        self._page(tmp_path)
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert not list(tmp_path.glob("*.csv"))

    def test_each_model_updates_only_its_own_csv(self, tmp_path):
        for ner in ("gemini-2.5-flash", "gemini-3.1-flash-lite-preview"):
            self._page(tmp_path, ner=ner)
            write_csv(tmp_path, ner, [dict(self.HOTEL, canvas_fragment=CANVAS, image="0007_1234.jpg")])
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        for ner in ("gemini-2.5-flash", "gemini-3.1-flash-lite-preview"):
            rows = read_csv(tmp_path, ner)
            assert [r["canvas_fragment"] for r in rows] == [frag(100, 200, 900, 50)]

    def test_a_reset_alone_reaches_the_csv(self, tmp_path):
        self._page(tmp_path, entries=[dict(self.PARKER, image="0007_1234.jpg",
                                           canvas_fragment=frag(5, 6, 7, 8))])
        write_csv(tmp_path, self.LITE, [dict(self.PARKER, canvas_fragment=frag(5, 6, 7, 8),
                                             image="0007_1234.jpg")])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert stats["patched"] == 0 and stats["reset"] == 1
        assert read_csv(tmp_path, self.LITE)[0]["canvas_fragment"] == CANVAS

    def test_dry_run_leaves_the_csv(self, tmp_path):
        self._page(tmp_path)
        write_csv(tmp_path, self.LITE, [dict(self.HOTEL, canvas_fragment=CANVAS, image="0007_1234.jpg")])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash", dry_run=True)
        assert read_csv(tmp_path, self.LITE)[0]["canvas_fragment"] == CANVAS
        # but it reports what the real run would change
        assert stats["csv_rows"] == 1

    def _two_lines(self, d, entries, stem="0007_1234"):
        write_page(d, stem, mode="multimodal", ner_slug=self.LITE,
                   lines=[{"gemini_text": "Hotel Theresa-2090 7th Ave.",
                           "canvas_fragment": frag(100, 200, 900, 50)},
                          {"gemini_text": "The Parker House-627 Erie Ave.",
                           "canvas_fragment": frag(100, 300, 900, 50)}],
                   entries=entries)

    def test_rows_pair_by_value_not_by_position(self, tmp_path):
        """The first entry's row was removed by hand: the remaining row is the
        second entry and must get the second entry's box."""
        self._two_lines(tmp_path, [dict(self.HOTEL, image="0007_1234.jpg", canvas_fragment=CANVAS),
                                   dict(self.PARKER, image="0007_1234.jpg", canvas_fragment=CANVAS)])
        write_csv(tmp_path, self.LITE, [dict(self.PARKER, canvas_fragment=CANVAS, image="0007_1234.jpg")])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert read_csv(tmp_path, self.LITE)[0]["canvas_fragment"] == frag(100, 300, 900, 50)
        assert stats["csv_missing"] == 1 and stats["csv_unmatched"] == 0

    def test_row_edited_after_extraction_still_gets_its_box(self, tmp_path):
        """fix_entries --inplace, a spreadsheet resave (False -> FALSE) or a hand fix
        changes a field the cache also holds; name and address still identify it."""
        self._two_lines(tmp_path, [
            dict(self.HOTEL, image="0007_1234.jpg", is_advertiser=False, volume_year="1925",
                 canvas_fragment=frag(5, 6, 7, 8)),
            dict(self.PARKER, image="0007_1234.jpg", is_advertiser=False, volume_year="1925",
                 canvas_fragment=frag(5, 6, 7, 8)),
        ])
        write_csv(tmp_path, self.LITE, [
            dict(self.PARKER, canvas_fragment=frag(5, 6, 7, 8), image="0007_1234.jpg",
                 is_advertiser="FALSE", volume_year="1911"),
            {"name": "HOTEL THERÉSA", "address": "2090 7th Ave", "canvas_fragment": frag(5, 6, 7, 8),
             "image": "0007_1234.jpg", "is_advertiser": "FALSE", "volume_year": "1911"},
        ])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        rows = read_csv(tmp_path, self.LITE)
        assert [r["canvas_fragment"] for r in rows] == [frag(100, 300, 900, 50), frag(100, 200, 900, 50)]
        assert rows[0]["volume_year"] == "1911"   # nothing else changes
        assert stats["csv_rows"] == 2 and stats["csv_unmatched"] == 0

    def test_a_row_matching_no_entry_is_reported_and_left(self, tmp_path):
        self._page(tmp_path)
        write_csv(tmp_path, self.LITE, [
            dict(self.HOTEL, canvas_fragment=CANVAS, image="0007_1234.jpg"),
            {"name": "Someone Else", "address": "1 A St.", "canvas_fragment": frag(5, 6, 7, 8),
             "image": "0007_1234.jpg"},
        ])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        rows = read_csv(tmp_path, self.LITE)
        assert rows[1]["canvas_fragment"] == frag(5, 6, 7, 8)
        assert stats["csv_unmatched"] == 1

    def test_rows_on_pages_not_bound_are_reported_separately(self, tmp_path):
        self._page(tmp_path)
        write_csv(tmp_path, self.LITE, [
            dict(self.HOTEL, canvas_fragment=CANVAS, image="0007_1234.jpg"),
            dict(self.PARKER, canvas_fragment=frag(5, 6, 7, 8), image="0099_1234.jpg"),
        ])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert stats["csv_unmatched"] == 0
        assert stats["csv_unbound"] == 1
        assert read_csv(tmp_path, self.LITE)[1]["canvas_fragment"] == frag(5, 6, 7, 8)

    def test_a_bom_csv_is_still_paired(self, tmp_path):
        """Excel's "CSV UTF-8" writes a UTF-8 BOM, which used to become part of
        the first column name and break both pairing tiers."""
        self._page(tmp_path)
        write_csv(tmp_path, self.LITE, [
            dict(self.HOTEL, canvas_fragment=CANVAS, image="0007_1234.jpg")])
        path = tmp_path / f"entries_{self.LITE}.csv"
        path.write_text("\ufeff" + path.read_text(encoding="utf-8"), encoding="utf-8")
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        rows = read_csv(tmp_path, self.LITE)
        assert rows[0]["canvas_fragment"] == frag(100, 200, 900, 50)
        assert stats["csv_rows"] == 1 and stats["csv_unmatched"] == 0

    def test_accent_folding_keeps_eszett(self, tmp_path):
        """Straße and Strasse must fold to the same identity key."""
        write_page(tmp_path, "0010_1234", mode="multimodal", ner_slug=self.LITE,
                   lines=[{"gemini_text": "Strasse Hotel-1 A St.",
                           "canvas_fragment": frag(100, 200, 900, 50)}],
                   entries=[{"name": "Strasse Hotel", "address": "1 A St.",
                             "image": "0010_1234.jpg", "is_advertiser": False,
                             "canvas_fragment": CANVAS}])
        write_csv(tmp_path, self.LITE, [
            {"name": "Straße Hotel", "address": "1 A St.", "canvas_fragment": CANVAS,
             "image": "0010_1234.jpg", "is_advertiser": "FALSE"}])
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert read_csv(tmp_path, self.LITE)[0]["canvas_fragment"] == frag(100, 200, 900, 50)
        assert stats["csv_rows"] == 1 and stats["csv_unmatched"] == 0

    def test_a_csv_without_the_expected_columns_is_reported(self, tmp_path):
        self._page(tmp_path)
        path = tmp_path / f"entries_{self.LITE}.csv"
        path.write_text("name,address\nHotel Theresa,2090 7th Ave.\n", encoding="utf-8")
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert stats["csv_bad_schema"] == 1 and stats["csv_missing"] == 0
        assert path.read_text(encoding="utf-8") == "name,address\nHotel Theresa,2090 7th Ave.\n"

    def test_second_run_is_a_no_op(self, tmp_path):
        self._page(tmp_path)
        write_csv(tmp_path, self.LITE, [
            dict(self.HOTEL, canvas_fragment=CANVAS, image="0007_1234.jpg")])
        first = patch_item_dir(tmp_path, "gemini-2.0-flash")
        cache = tmp_path / f"0007_1234_{self.LITE}_entries.json"
        csv_path = tmp_path / f"entries_{self.LITE}.csv"
        cache_text, csv_text = cache.read_text(encoding="utf-8"), csv_path.read_text(encoding="utf-8")
        second = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert first["csv_rows"] == 1
        assert second["csv_rows"] == 0 and second["patched"] == 0 and second["reset"] == 0
        assert cache.read_text(encoding="utf-8") == cache_text
        assert csv_path.read_text(encoding="utf-8") == csv_text

    def test_failed_cache_write_keeps_the_original(self, tmp_path, monkeypatch):
        """The cache is written atomically, like the CSV: a failure leaves no
        truncated file and no .tmp behind."""
        self._page(tmp_path)
        cache = tmp_path / f"0007_1234_{self.LITE}_entries.json"
        original = cache.read_text(encoding="utf-8")

        def boom(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr("tools.patch_canvas_fragments.os.replace", boom)
        try:
            patch_item_dir(tmp_path, "gemini-2.0-flash")
        except OSError:
            pass
        else:
            raise AssertionError("expected the simulated write failure")
        assert cache.read_text(encoding="utf-8") == original
        assert not list(tmp_path.glob("*.tmp"))

    def test_a_ragged_row_does_not_truncate_the_csv(self, tmp_path):
        """A hand-edited row with a stray trailing cell used to raise mid-write,
        after the file had been emptied."""
        self._page(tmp_path)
        path = tmp_path / f"entries_{self.LITE}.csv"
        path.write_text("name,address,canvas_fragment,image\n"
                        f'Hotel Theresa,2090 7th Ave.,"{CANVAS}",0007_1234.jpg\n'
                        f'Jones,,"{CANVAS}",0099_1234.jpg,stray\n', encoding="utf-8")
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        rows = read_csv(tmp_path, self.LITE)
        assert [r["name"] for r in rows] == ["Hotel Theresa", "Jones"]
        assert rows[0]["canvas_fragment"] == frag(100, 200, 900, 50)
        assert not list(tmp_path.glob("*.tmp"))


class TestPageMatching:
    def test_split_half_without_its_own_alignment_is_not_given_its_sibling(self, tmp_path):
        """0007_99_left and 0007_99_right share a 4-digit prefix; the old fallback
        bound the right half's entries against the left half's lines."""
        write_page(tmp_path, "0007_99_left", mode="multimodal",
                   lines=[{"gemini_text": "Grand Hotel-1 A St.", "canvas_fragment": frag(10, 10, 500, 40)}],
                   entries=[])
        (tmp_path / "0007_99_right_gemini-3.1-flash-lite_entries.json").write_text(json.dumps({
            "image": "0007_99_right.jpg", "mode": "multimodal",
            "entries": [{"name": "The Parker House", "address": "627 Erie Ave.",
                         "canvas_fragment": frag(1300, 400, 800, 50)}]}))
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert stats["no_match"] == 1 and stats["reset"] == 0
        assert read_entries(tmp_path, "0007_99_right")[0]["canvas_fragment"] == frag(1300, 400, 800, 50)

    def test_aligned_canvas_uri_wins_over_the_entrys_old_base(self, tmp_path):
        """Tovey's entries carry iiif.nypl.org bases, its aligned files the site's
        canvas URIs; extract_entries uses the aligned one."""
        old = "https://images.example.org/old/1234#xywh=5,6,7,8"
        write_page(tmp_path, "0008_1234", mode="multimodal",
                   lines=[{"gemini_text": "BARBER SHOPS", "canvas_fragment": frag(700, 300, 400, 50)}],
                   entries=[dict(TestCsvSync.PARKER, canvas_fragment=old)])
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert read_entries(tmp_path, "0008_1234")[0]["canvas_fragment"] == CANVAS

    def test_queue_only_rewrite_keeps_the_mode(self, tmp_path):
        """mode records how NER saw the page; only a moved box relabels it."""
        write_page(tmp_path, "0009_1234", mode="text-only",
                   lines=[{"gemini_text": "BARBER SHOPS", "canvas_fragment": frag(700, 300, 400, 50)}],
                   entries=[dict(TestCsvSync.PARKER, canvas_fragment=CANVAS)])
        patch_item_dir(tmp_path, "gemini-2.0-flash")
        data = json.loads((tmp_path / "0009_1234_gemini-3.1-flash-lite_entries.json").read_text())
        assert data["mode"] == "text-only"
        assert len(data["unplaced_entries"]) == 1


class TestCounters:
    def test_no_aligned_files_returns_every_key(self, tmp_path):
        """The caller sums these; a missing key was a KeyError."""
        stats = patch_item_dir(tmp_path, "gemini-2.0-flash")
        assert set(stats) == {"patched", "reset", "skipped", "no_match", "unplaced",
                              "csv_rows", "csv_unmatched", "csv_missing",
                              "csv_unbound", "csv_bad_schema"}
