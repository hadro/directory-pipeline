#!/usr/bin/env python3
"""Patch canvas_fragment values in per-page entries cache files and the volume CSV.

Reads *_aligned.json files and matches each cached entry's text fields against
aligned lines to find the correct #xywh= canvas fragment — without making any
Gemini API calls.

Usage:
    python tools/patch_canvas_fragments.py output/my_volume/ --dry-run
    python tools/patch_canvas_fragments.py output/collection/ --aligned-model gemini-3.1-flash-lite

An entry no line matches confidently is reset to the bare canvas URI and listed
in the page's unplaced_entries, as extract_entries.py does: after a re-align its
old box belongs to a different line set. Collate them with
tools/collate_review_queue.py. Each existing entries_{model}.csv is patched in
place (canvas_fragment only); no CSV is created or rebuilt.

--aligned-model defaults to the model slug most common among the aligned files
under the directory. That reproduces the old gemini-2.0-flash default on the
Green Books collection root, and finds current runs' files too. Pass it
explicitly where a tree mixes models.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.entry_binding import bind_entries, order_violations, review_queue  # noqa: E402
from utils.models import DEFAULT_OCR_MODEL, discover_ocr_slug, model_slug  # noqa: E402


# cache filename: {page_stem}_{ner_slug}_entries.json
_CACHE_NAME = re.compile(r"_(gemini[-\w.]+)_entries\.json$")


def patch_item_dir(item_dir: Path, aligned_model_slug: str, dry_run: bool = False) -> dict:
    stats = {"patched": 0, "reset": 0, "skipped": 0, "no_match": 0, "unplaced": 0,
             "csv_rows": 0, "csv_missing": 0}
    aligned_suffix = f"_{aligned_model_slug}_aligned.json"
    aligned_files = sorted(item_dir.glob(f"*{aligned_suffix}"))
    if not aligned_files:
        return stats

    # Build map: page_stem → (aligned_lines, canvas_width, canvas_uri). The width
    # feeds the edge-bleed guard, which rejects the narrow sliver of the facing
    # page that spread scans leave at the extreme left or right edge.
    page_lines: dict[str, tuple[list[dict], int, str]] = {}
    for af in aligned_files:
        stem = af.name[: -len(aligned_suffix)]
        try:
            data = json.loads(af.read_text(encoding="utf-8"))
            page_lines[stem] = (data.get("lines", []), data.get("canvas_width") or 0,
                                data.get("canvas_uri") or "")
        except Exception:
            pass

    # Entries this run bound, per NER model, for that model's CSV.
    bound: dict[str, list[tuple[str, dict]]] = {}

    # Patch per-page cache files
    for cache_path in sorted(item_dir.glob("*_entries.json")):
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        # Every extraction mode is patchable: the mode records how the NER call
        # was made (with the page image or from text alone), not where the boxes
        # came from, and a page with no aligned data is already caught by the
        # no_match branch below. The old list omitted "multimodal", which is two
        # thirds of the corpus and every Green Book volume — this tool silently
        # skipped all of them and reported success.
        if data.get("mode") not in ("text-only", "multimodal", "aligned", "aligned-patched"):
            stats["skipped"] += 1
            continue

        # Page stem from the image field, else from the filename minus the NER
        # slug. No prefix fallback: split spreads share a prefix (0007_x_left /
        # _right), and borrowing the other half's lines refuses and resets every
        # entry on this one. On 2026-12-08 no entries file on disk needed it.
        image = data.get("image", "")
        page_stem = Path(image).stem if image else _CACHE_NAME.sub("", cache_path.name)
        page = page_lines.get(page_stem)
        if not page or not page[0]:
            stats["no_match"] += 1
            continue
        lines, canvas_width, canvas_uri = page

        # One call for the whole page, not one per entry: the assignment is
        # one-to-one, so the strongest agreement settles before a weaker claim
        # can take its line. Patching entry-by-entry let several entries share
        # a box.
        entries = data.get("entries", [])
        moved = False
        bindings = bind_entries(entries, lines, canvas_width=canvas_width)
        for entry, binding in zip(entries, bindings):
            if binding.line_index is None:
                # Same rule as extract_entries.py: no confident line means the
                # whole canvas, not the box the entry had. After a re-align that
                # old box belongs to a different line set and is usually wrong.
                stats["unplaced"] += 1
                old = entry.get("canvas_fragment") or ""
                bare = canvas_uri or old.split("#", 1)[0]
                if bare and old != bare:
                    entry["canvas_fragment"] = bare
                    moved = True
                    stats["reset"] += 1
                continue
            frag = lines[binding.line_index].get("canvas_fragment")
            if frag and frag != entry.get("canvas_fragment"):
                entry["canvas_fragment"] = frag
                moved = True
                stats["patched"] += 1

        # The review queue must describe these boxes, not the ones replaced.
        queue = review_queue(entries, lines, bindings)
        violations = order_violations(bindings)
        queue_changed = (data.get("unplaced_entries") != queue
                         or data.get("order_violations") != violations
                         or data.get("aligned_model") != aligned_model_slug)
        if queue_changed:
            data["unplaced_entries"] = queue
            data["order_violations"] = violations
            data["aligned_model"] = aligned_model_slug

        if (moved or queue_changed) and not dry_run:
            if moved:   # mode also records how NER saw the page; keep it unless a box moved
                data["mode"] = "aligned-patched"
            cache_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        m = _CACHE_NAME.search(cache_path.name)
        if m:
            bound.setdefault(m.group(1), []).extend((e.get("image") or image, e) for e in entries)

    if not dry_run:
        for ner_slug, pairs in bound.items():
            changed, missing = sync_csv(item_dir / f"entries_{ner_slug}.csv", pairs)
            stats["csv_rows"] += changed
            stats["csv_missing"] += missing
    return stats


def _cell(v) -> str:
    """A value as csv.DictWriter wrote it."""
    return "" if v is None else str(v)


def sync_csv(csv_path: Path, pairs: list[tuple[str, dict]]) -> tuple[int, int]:
    """Copy each bound entry's canvas_fragment onto its row of an existing CSV.

    Only that column changes. The CSV is not rebuilt from the cache files: it can
    hold columns they lack (extract_entries adds volume_section after writing
    them; later steps add others) and lack rows they still hold (removed by hand).
    A row is its entry when the image and every other field the entry carries
    match; duplicates pair up in order. Returns (rows changed, entries with no
    row); a volume with no CSV for this model gets none.
    """
    if not csv_path.exists():
        return 0, 0
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if "canvas_fragment" not in fieldnames or "image" not in fieldnames:
        return 0, len(pairs)

    by_image: dict[str, list[dict]] = {}
    for image, entry in pairs:
        by_image.setdefault(image, []).append(entry)

    changed = 0
    for row in rows:
        cands = by_image.get(row.get("image") or "", [])
        for i, entry in enumerate(cands):
            if all(row.get(k) == _cell(v) for k, v in entry.items()
                   if k not in ("canvas_fragment", "image")):
                del cands[i]
                frag = _cell(entry.get("canvas_fragment"))
                if row["canvas_fragment"] != frag:
                    row["canvas_fragment"] = frag
                    changed += 1
                break

    if changed:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return changed, sum(len(c) for c in by_image.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", help="Item dir or collection dir containing item subdirs")
    parser.add_argument("--aligned-model", default=None,
                        help="Model slug used in *_aligned.json filenames (default: the slug "
                             "most common among aligned files under output_dir)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would change without writing files")
    args = parser.parse_args()

    root = Path(args.output_dir)
    if not root.exists():
        print(f"Error: {root} does not exist", file=sys.stderr)
        sys.exit(1)

    aligned_slug = model_slug(
        args.aligned_model or discover_ocr_slug(root, recursive=True) or DEFAULT_OCR_MODEL
    )
    if not args.aligned_model:
        print(f"Aligned model: {aligned_slug} (most common on disk; --aligned-model to override)")

    # Collect item dirs: either root itself, or any subdir containing aligned files
    item_dirs: list[Path] = []
    if any(root.glob(f"*{aligned_slug}_aligned.json")):
        item_dirs = [root]
    else:
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and any(sub.glob(f"*{aligned_slug}_aligned.json")):
                item_dirs.append(sub)

    if not item_dirs:
        print(f"No item directories found under {root}", file=sys.stderr)
        sys.exit(1)

    total_patched = total_reset = total_no_match = total_unplaced = 0
    for item_dir in item_dirs:
        stats = patch_item_dir(item_dir, aligned_slug, dry_run=args.dry_run)
        label = item_dir.name
        print(f"{label}: patched={stats['patched']} unplaced={stats['unplaced']}"
              f" (reset to the bare canvas URI={stats['reset']})"
              f" no_match={stats['no_match']} skipped={stats['skipped']}"
              f" csv_rows_updated={stats['csv_rows']}"
              + (f" csv_entries_without_a_row={stats['csv_missing']}" if stats["csv_missing"] else ""))
        total_patched += stats["patched"]
        total_reset += stats["reset"]
        total_no_match += stats["no_match"]
        total_unplaced += stats["unplaced"]

    print(f"\nTotal: {total_patched} fragments patched, {total_unplaced} entries left"
          f" unplaced (no line matched strongly enough; {total_reset} of them changed"
          f" to the bare canvas URI), {total_no_match} pages with no aligned data")
    if args.dry_run:
        print("(dry run — no files written)")


if __name__ == "__main__":
    main()
