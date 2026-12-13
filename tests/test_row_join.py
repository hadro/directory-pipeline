"""utils/row_join.py and align_ocr's --join-rows flag.

Surya boxes a house number apart from its name (Tulsa's street pages) and a name
apart from its address across a dot leader (the Green Book), while Gemini writes
the row as one line. The join merges such pieces; it must never merge across a
column gutter, and it ships off by default until the gold panel has judged it.
"""

import inspect
import sys

import pipeline.align_ocr as A
from utils.row_join import join_rows


def box(x0, y0, x1, y1, text):
    return {"bbox": [x0, y0, x1, y1], "text": text, "surya_confidence": 0.9}


def test_pieces_of_one_row_are_joined():
    lines = [box(500, 100, 900, 130, "Smith John lab"), box(100, 100, 180, 130, "1204")]
    out = join_rows(lines, ["1204 Smith John lab"])
    assert len(out) == 1
    assert out[0]["bbox"] == [100, 100, 900, 130]
    assert out[0]["text"] == "1204 Smith John lab"
    assert out[0]["surya_confidence"] == 0.9   # the first piece's other keys survive


def test_two_columns_on_one_row_are_not_joined():
    """Across a gutter the two pieces' words sit in different Gemini lines."""
    lines = [box(100, 100, 900, 130, "Smith John lab"), box(1300, 100, 2100, 130, "Jones Mary cook")]
    out = join_rows(lines, ["Smith John lab", "Jones Mary cook"])
    assert len(out) == 2


def test_rows_at_different_heights_are_not_joined():
    lines = [box(100, 100, 180, 130, "1204"), box(500, 200, 900, 230, "Smith John lab")]
    assert len(join_rows(lines, ["1204 Smith John lab"])) == 2


def test_a_box_between_stops_the_join():
    """Only the nearest box to the right is a candidate, so a piece is never
    joined over the top of another one."""
    lines = [box(100, 100, 180, 130, "1204"), box(250, 100, 400, 130, "Ross Ann"),
             box(500, 100, 900, 130, "Smith John lab")]
    assert len(join_rows(lines, ["1204 Smith John lab", "Ross Ann"])) == 3


def test_no_gemini_text_joins_nothing():
    lines = [box(100, 100, 180, 130, "1204"), box(500, 100, 900, 130, "Smith John lab")]
    assert len(join_rows(lines, [])) == 2


def test_join_is_off_by_default():
    assert inspect.signature(A.align_image).parameters["join_rows"].default is False


def _run_main(tmp_path, monkeypatch, *flags):
    (tmp_path / "0001_a.jpg").write_bytes(b"")
    (tmp_path / "0001_a_m.txt").write_text("x\n", encoding="utf-8")
    seen = {}

    def fake_align(image_path, *args, **kwargs):
        seen.update(kwargs)
        return "skipped", False

    monkeypatch.setattr(A, "align_image", fake_align)
    monkeypatch.setattr(sys, "argv", ["align_ocr.py", str(tmp_path), "--model", "m", "--quiet", *flags])
    A.main()
    return seen


def test_main_forwards_its_alignment_flags(tmp_path, monkeypatch):
    """--min-surya-confidence was parsed and then never passed to align_image."""
    seen = _run_main(tmp_path, monkeypatch, "--join-rows", "--min-surya-confidence", "0.5")
    assert seen == {"min_surya_confidence": 0.5, "join_rows": True}


def test_main_defaults(tmp_path, monkeypatch):
    seen = _run_main(tmp_path, monkeypatch)
    assert seen == {"min_surya_confidence": 0.35, "join_rows": False}


def _street_page(tmp_path, monkeypatch):
    """Twelve street-directory rows, each boxed by Surya as a house number and a
    name, and written by Gemini as one line."""
    import json
    rows = [(f"12{i:02d}", f"Smith{i} John lab") for i in range(12)]
    (tmp_path / "0001_a.jpg").write_bytes(b"")
    (tmp_path / "0001_a_m.txt").write_text("\n".join(f"{n} {s}" for n, s in rows), encoding="utf-8")
    lines = []
    for i, (n, s) in enumerate(rows):
        y = 100 + 50 * i
        lines += [{"bbox": [200, y, 280, y + 30], "text": n, "confidence": 0.9},
                  {"bbox": [500, y, 900, y + 30], "text": s, "confidence": 0.9}]
    (tmp_path / "0001_a_surya.json").write_text(
        json.dumps({"image_width": 2400, "image_height": 4000, "lines": lines}), encoding="utf-8")
    monkeypatch.setattr(A, "resolve_fragment_fn", lambda image_path, w, h: (
        lambda bbox: f"c#xywh={bbox[0]},{bbox[1]},{bbox[2] - bbox[0]},{bbox[3] - bbox[1]}",
        {"canvas_uri": "c", "canvas_width": w, "canvas_height": h, "coords_from_fallback": False}))
    return tmp_path / "0001_a.jpg"


def _aligned(img, **kw):
    import json
    assert A.align_image(img, "m", force=True, quiet=True, **kw) == ("ok", True)
    return json.loads(img.with_name("0001_a_m_aligned.json").read_text(encoding="utf-8"))


def test_align_image_joins_only_with_the_flag(tmp_path, monkeypatch):
    img = _street_page(tmp_path, monkeypatch)
    off = _aligned(img)
    assert off["join_rows"] is False
    assert [200, 100, 900, 130] not in [ln["bbox"] for ln in off["lines"]]
    on = _aligned(img, join_rows=True)
    assert on["join_rows"] is True
    assert sorted(ln["bbox"] for ln in on["lines"]) == [[200, 100 + 50 * i, 900, 130 + 50 * i]
                                                         for i in range(12)]


def test_merge_flag_counts_surya_lines_before_the_join(tmp_path, monkeypatch):
    """24 Surya boxes against 12 Gemini lines is the possible_column_merge ratio
    (_aligned asserts it). Joined, the page has 12 boxes; the flag must still see 24,
    or a page where Gemini read across the columns drops out of the re-OCR report."""
    img = _street_page(tmp_path, monkeypatch)
    assert _aligned(img, join_rows=True)["possible_column_merge"] is True
