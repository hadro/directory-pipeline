# Why "published" and "surya" differ on the re-bound scratch copy (2026-12-08)

The question: on Tovey's scratch copy the aligned JSON equals the 11-18 files (858 of 858) and
`entry_placement.py`'s in-memory Surya alignment equals the lines on disk (wiring 23,891 of
23,891), yet entries re-bound on disk by `tools/patch_canvas_fragments.py` score 17,489 placed /
1,568 wrong (8.97%) and the same entries bound in memory score 17,340 placed / 1,488 wrong (8.58%).

## Answer

**The binder is not the difference. `patch_canvas_fragments.py` keeps the old box of every entry
the binder refuses.** Its `patch_item_dir` skips refused entries ("Leave whatever is there"), so
they keep the `canvas_fragment` the 2026-03-22 extraction bound against the *pre*-11-18
alignment. `extract_entries.py` does the opposite for the same refusal: it writes the bare canvas
URI. When such a stale fragment happens to equal the fragment of a current line (a Surya line
that did not move), the "published" judge counts the entry as placed.

## Method

A scratch script (not in the repo) ran, for every eligible page, four bindings and compared
them entry by entry: (1) the stored fragment looked up in the disk lines (the "published" judge);
(2) a replay of `patch_item_dir`: `bind_entries(all entries, disk lines, canvas_width=disk
canvas_width)`; (3) the same with only entries that have identity words; (4) `bind_entries` on
the disk lines reordered into in-memory order; and the judge's own `detector_boxes(surya)`.
Stale boxes were then banded by `printed_share` after scaling canvas `#xywh` to image pixels.

## Tovey's (579 pages, 17,967 entries with identity words)

| check | result |
|---|---|
| disk line set and order equal the in-memory lines | 579 of 579 pages |
| edge-bleed line sets differ (canvas width/canvas fragment vs image width/pixel fragment) | 0 pages |
| replay on disk lines (all entries) = in-memory binding | **17,967 of 17,967 entries** |
| entry filter (identity words only) changes a binding | 0 |
| line order changes a binding | 0 |
| stored fragment = replay | 17,818; the other **149** are refused by the binder and keep a 03-22 fragment that matches a current line |

The 149 stale-but-matching boxes band: wrong 80, weak 17, partial 22, good 30, on 85 pages (most:
13036980/0029_5131838 12, 59b1baf0/0050_5131773 7, 59b1baf0/0046_5131769 6, 1c3611d0/0018_5131905 5).
17,340 + 149 = 17,489 placed and 1,488 + 80 = 1,568 wrong: the gap is fully explained, and the
"published worse on 57 pages (97 entries)" line of `entries_tovey_scratch.txt` is these 80 + 17.

The judge also hides a second set. Of the 627 refused entries, **374 still carry an `#xywh` box**;
the 225 whose box matches no current line are counted "unplaced" though the CSV shows a box. By
what is printed in them: 190 wrong, 13 weak, 4 partial, 18 good. Counting every box the CSV
displays, re-bound Tovey's is 17,714 boxes / 1,758 wrong (**9.9%**), not 8.97%.

Across all 824 entry files of the real Tovey volumes (read only), the binder refuses 628 entries;
375 carry an `#xywh` box, 150 of which match a current line. The 03-22 entries files have no
`unplaced_entries` key and the patch tool does not add one, so `collate_review_queue.py` sees none
of the 628.

## Brewers' Guide scratch (232 pages, 6,175 entries)

Same picture. Replay = in-memory on 6,175 of 6,175 (one page has a different edge-bleed line
set, no entry affected). Stored = replay on 6,141; 34 stale boxes match a current line (wrong 16,
weak 1, partial 2, good 15), which is the whole 6,093 vs 6,059 placed gap and the "worse on 11
pages (17 entries)". 52 more stale boxes match no line (48 wrong).

## One Green Book volume, scratch re-bind (the_green_book 181520c0, 68 pages, 1,958 entries)

Copied to a scratch tree and re-bound there with `patch_canvas_fragments.py` (64 patched, 5
refused). Its aligned JSON dates from 2026-09-04 and does **not** match today's aligner (wiring
2,804 of 2,860; line sets differ on 39 of 68 pages), so in memory vs disk differs on 89 entries
for alignment reasons. On the 29 pages whose lines match, replay = in-memory on 769 of 769.
Stale boxes: 1 matching a current line (wrong), 2 matching none (both good). Scores: published
1,954 placed, 0.4% wrong; surya 1,921 placed, 0.4% wrong. The stale-box gap is negligible here
because the binder refuses only 5 entries.

## What this means

- **Which path is right:** the in-memory binding (= `extract_entries.py`'s policy). The binder
  is shared and behaves identically on identical lines. The patch tool's keep-the-old-box policy
  is a bug for re-binding after a re-align: the old box was chosen against lines that no longer
  exist, and 72% of Tovey's stale boxes are wrong (270 of 374).
- **Error budget, "published" vs "surya":** "published" mixes three things: alignment drift
  (disk lines vs today's aligner; the wiring line measures it), stale fragments from an older
  binding, and the binder. Only the first two can differ; the binder cannot. Stale boxes that
  match no current line are scored "unplaced", so "published" *understates* the wrong boxes a
  reader sees. Read a published-minus-surya gap as staleness plus drift, never as a binder effect.
- **Phase 6:** running `patch_canvas_fragments.py` on the real Tovey volumes as it stands would
  reproduce the scratch state: 8.97% by the judge, 9.9% by displayed boxes, 375 stale boxes, and no
  review queue. Fix the refusal branch first (or reset fragments to the canvas URI before
  patching); then re-bound Tovey's is the in-memory 8.58% with 627 entries routed to review.

## Blind spots

`entry_placement.py`'s (lenient for tall boxes and same-surname neighbours). Stale boxes off
the current lines are banded after scaling canvas `#xywh` by image width / `canvas_width`,
assuming the 03-22 fragments are in today's canvas space. The Green Book check is one volume.
