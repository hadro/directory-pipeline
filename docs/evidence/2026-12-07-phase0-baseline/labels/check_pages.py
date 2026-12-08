#!/usr/bin/env python3
"""Check that every image in pages.js resolves from this folder, and that its *_surya.json exists.

    ./.venv/bin/python docs/evidence/2026-12-07-phase0-baseline/labels/check_pages.py
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
pages = json.loads((HERE / "pages.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
bad = [p["id"] for p in pages if not (HERE / p["image"]).is_file()
       or not (HERE / p["image"]).with_name(Path(p["image"]).stem + "_surya.json").is_file()]
assert len({p["id"] for p in pages}) == len(pages) and not bad, f"unresolved: {bad}"
print(len(pages), "pages, all images and surya files resolve;", dict(Counter(p["stratum"] for p in pages)))
