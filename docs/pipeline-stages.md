# Pipeline stage full reference

Detailed documentation for each stage in the directory-pipeline. See the [main README](../README.md) for an overview and quick start.

---

## Artifacts and naming conventions

Every stage communicates with the next through files in the output directory —
there is no other shared state. The filename patterns below are load-bearing:
downstream stages *discover* their inputs (and the model that produced them) by
parsing these names, so renaming files by hand will break auto-detection.

### Data flow

```
LoC / IA / IIIF URL
        │  (--loc-csv / --ia-csv / --iiif-csv)
        ▼
output/{slug}/{slug}.csv                     collection metadata, one row per item
        │  (--download)
        ▼
output/{slug}/[{item}/]                      one subdir per item (or flat for single items)
    {page:04d}_{image-id}.jpg  +  manifest.json
        │                │
        │ (--surya-ocr)  │ (--gemini-ocr)
        ▼                ▼
    {stem}_surya.json    {stem}_{ocr-model}.txt
        └───────┬────────┘
                │  (--align-ocr, then optional --review-alignment)
                ▼
    {stem}_{ocr-model}_aligned.json          line bboxes + corrected text
                │  (--extract-entries; falls back to bare .txt if no aligned JSON)
                ▼
    entries_{ner-model}.csv                  one row per extracted entry
        │             │            │
        │ (--explore) │ (--geocode)│ (postprocess: fix → combine)
        ▼             ▼            ▼
    …_explorer.html  entries_{m}_geocoded.csv   entries_{m}_fixed.csv → combined.csv
                      │  (--map)
                      ▼
                     entries_{m}_geocoded.html
```

`{stem}` is the image filename without extension: `{page:04d}_{image-id}`
(e.g. `0077_1897BPL%2F…`). Model slugs are the model name with `/` → `_`
(`utils/models.py: model_slug()`).

### Artifact reference

| File | Written by | Read by |
|---|---|---|
| `{slug}.csv` | source-CSV stages | `--download` |
| `manifest.json` (per item dir) | `--download`; or `tools/slice_manifest.py` for a page-range subset | align (canvas URIs/dims), explore, `combine_volumes` |
| `{page:04d}_{image-id}.jpg` | `--download` | all OCR stages, visualize, multimodal extract |
| `{stem}_surya.json` / `{stem}_surya.txt` | `--surya-ocr` | align / `compare_ocr` (`"surya"` token) |
| `{stem}_{ocr-model}.txt` | `--gemini-ocr` | align; extract (fallback when no aligned JSON) |
| `{stem}_{ocr-model}_aligned.json` | `--align-ocr`; updated by `--review-alignment` (`"confidence": "manual"`) | extract, visualize, `--export-alto`, `export_annotations`, `export_entry_boxes` |
| `{stem}_{ocr-model}.alto.xml` | `--export-alto` | Solr, IIIF Content Search, Mirador / Universal Viewer |
| `{stem}_{ner-model}_entries.json` (+ `…_entries_error.txt` on failure) | extract (per-page cache; from aligned JSON it also records `aligned_model` and `unplaced_entries`) | extract (resume + CSV assembly), `tools/collate_review_queue.py` |
| `extraction_context_{ner-model}.json` | extract (cross-page heading context) | extract (resume) |
| `entries_{ner-model}.csv` (gains `volume_section` when `sections.txt` exists) | extract | explore, geocode, map, `fix_entries`, `review_entries` |
| `entries_{m}_fixed.csv` / `combined.csv` | `pipeline postprocess` (`fix_entries` → `combine_volumes`) | explore |
| `entries_{m}_geocoded.csv` + `geocache.json` | `--geocode` | `--map` |
| `entries_{m}_geocoded.html` | `--map` | — (final artifact) |
| `<csv-stem>_explorer.html` | `--explore` | — (final artifact) |
| `{stem}_{ocr-model}_viz.jpg` | `--visualize` | — (QA artifact) |
| `selection.txt` | `--select-pages` browser UI (user downloads it into the volume dir) | `--generate-prompts` |
| `included_pages.txt` | `--select-pages` page-scoping UI | `--gemini-ocr`, extract (absent = process all pages) |
| `ocr_prompt.md` / `ner_prompt.md` | `--generate-prompts` | `--gemini-ocr` / extract (see lookup order in `prompts/README.md`) |
| `sections.txt` | written by hand | `--select-pages`, `--generate-prompts`, `--gemini-ocr`, extract (per-section prompt routing) |
| `spreads_report.csv` + `{stem}_split.json` | `--detect-spreads` / `--split-spreads` | align (translates bboxes back to full-spread coordinates) |
| `columns_report.csv` | `--detect-columns` or `--surya-detect` | manual QA |
| `pipeline_state.json` | `main.py` and the OCR/align/extract leaf scripts (each after a successful run) | every downstream script (model auto-detection) |

### OCR text conventions

Two conventions in `{stem}_{ocr-model}.txt` are **contracts the OCR prompt must
honour**, not stylistic choices — downstream stages parse them, and a prompt that
omits them silently disables the feature that consumes them.

| Convention | Emitted by | Consumed by |
|---|---|---|
| `=== ADVERTISEMENT ===` … `=== END ADVERTISEMENT ===` around each boxed display ad | the OCR prompt | align — lines inside the block are excluded from the anchor set (`_find_anchors(non_anchor_gem_indices=…)`) |
| `[illegible]` (span-scoped) / `[blank]` (whole page, emitted once) sentinel tokens | the OCR prompt | extract — copied verbatim into the affected field rather than guessed at |

The advertisement delimiters matter because ad copy routinely repeats a city or
state name ("ATHENS, ALABAMA" inside a boxed ad). Without the markers such a line
can be committed as an alignment anchor and pull the rest of the page out of
order — a single mis-committed anchor is unrecoverable for the remainder of that
page. Both `prompts/ocr_prompt.md` and the `--generate-prompts` meta-prompt
instruct on these, so generated and hand-written prompts agree; a prompt written
by hand for a new collection must include them too.

### Model auto-detection

Scripts that need to know which model produced existing files resolve it in this
order — which is why `--model` is rarely needed after the first run:

1. explicit `--model` / `--aligned-model` flag
2. `pipeline_state.json` (`ocr_model` / `ner_model` keys)
3. filename scan (`utils/models.py: discover_ocr_slug()` and per-script variants)
4. built-in defaults (`utils/models.py`)

`pipeline_state.json` schema:

```json
{
  "slug": "ldpd_11290437_000",
  "source_url": "https://…",
  "ocr_model": "gemini-3.1-flash-lite",
  "ner_model": "gemini-3.1-flash-lite",
  "stages_completed": ["download", "gemini_ocr", "extract_entries"],
  "last_run": "2026-06-10T14:22:00Z",
  "last_run_args": "extract_entries.py output/vol1 --mode multimodal --flex"
}
```

Written by `main.py` and by `run_gemini_ocr.py`, `align_ocr.py`, and
`extract_entries.py` — so re-running one stage directly keeps the file current
instead of leaving it describing an older run. A leaf script handed an item
directory walks up to the slug-level file `main.py` writes rather than starting
a second one beside the images (`pipeline/state.py: find_state_dir()`).

`stages_completed` is append-only and unordered: it records that a stage ran at
some point, not that its output is still current. `last_run_args` records the
invocation, since the rest of the schema captures what a stage used rather than
how it was called.

---

#### `sources/loc_collection_csv.py` — Export LoC metadata
Exports items from a Library of Congress collection or single item URL to the
same CSV schema. No API token required — the LoC JSON API is publicly accessible.
Paginates collections automatically and derives a readable filename slug from the
item title.

```bash
python -m sources.loc_collection_csv https://www.loc.gov/item/01015253/
python -m sources.loc_collection_csv https://www.loc.gov/collections/civil-war-maps/
```

#### `sources/ia_collection_csv.py` — Export Internet Archive metadata
Exports items from an Internet Archive collection or single item URL. Handles both
IA collections (lists of items) and individual item identifiers. Derives a slug
from the IA item title and identifier. No authentication required.

```bash
python -m sources.ia_collection_csv https://archive.org/details/ldpd_11290437_000/
python -m sources.ia_collection_csv https://archive.org/details/durstoldyorklibrary
```

Both source scripts produce the same CSV schema, which feeds into `pipeline/download_images.py`:

| Column | Description |
|---|---|
| `item_id` | Item identifier — used as the per-item image directory name |
| `item_title` | Human-readable title — used for progress display |
| `iiif_manifest_url` | IIIF Presentation manifest URL — used to download images |
| `microform` | `True` if the item is a microfilm/microform scan — used by `detect_spreads.py` |

#### `pipeline/download_images.py` — Download images
Fetches images from IIIF manifests. Two input modes:

**CSV mode** (default): reads a collection CSV and downloads every item's images.
```
output/{slug}/{item_id}/{page:04d}_{image_id}.jpg
```

**Manifest mode** (`--manifest URL`): downloads a single IIIF manifest directly — no CSV needed. Accepts any public IIIF Presentation v2 or v3 manifest URL.
```
output/{item_id}/{page:04d}_{image_id}.jpg
```

The IIIF manifest is cached alongside the images for downstream use by `align_ocr.py`.
Handles HTTP 429/503 and 5xx gateway errors with exponential backoff, retries a timed-out
request twice, and falls back to a smaller size on HTTP 403. Safe to re-run: a complete
existing file is skipped. An empty or truncated one, left by an interrupted run, is fetched
again at the width the rest of the volume used.

Images are written to a `.part` file and renamed into place only once they decode, so an
interrupted run cannot leave a partial image. A page that still cannot be fetched is
counted: the summary reports "N failed" and the stage exits non-zero, so `main.py` marks
it failed while later stages run on the pages that arrived. Re-run to fetch the rest.

**LoC-specific:** `www.loc.gov/item/{id}/manifest.json` endpoints are blocked by
Cloudflare for non-browser clients. The downloader automatically falls back to the
LoC item JSON API (`?fo=json`) to build a synthetic IIIF manifest (declaring
`tile.loc.gov` as the Image API 2 service it is), then downloads images from
`tile.loc.gov`. The requested download width is capped at the native
image resolution to avoid upscaling artifacts from the tile pyramid.

#### `tools/slice_manifest.py` — Extract one section of a large volume
Writes a synthetic manifest holding only a contiguous run of canvases, so `--download`
fetches that section instead of the whole volume. Aimed at multi-hundred-page
directories where a single section (one trade, one street range, one alphabetical
run) is the target.

Output goes to `output/{slug}/manifest.json` — the same path `download_images.py`
uses as its manifest cache and the same one `extract_entries.py` and
`explore_entries.py` read for canvas URIs and metadata. So a single file serves as
source, cache, and downstream reference, and `main.py` accepts it directly as a
source (local `.json` paths route to manifest mode).

Canvas `@id`/`id`, image service URLs, and dimensions are copied verbatim, so
`canvas_fragment` values in the resulting CSV still resolve against the source
repository's viewer. The `structures` array is dropped, since its ranges reference
canvases that are no longer present.

Select by canvas position (`--from`/`--to`, 1-based inclusive) or by a substring of
the canvas URI (`--from-id`/`--to-id`) — the latter is easier when you have
repository page URLs rather than page numbers, and note that printed page numbers
often differ from canvas positions. `--list` dumps every canvas with its id and label.

```bash
# By canvas-URI substring (e.g. CONTENTdm item ids taken from page URLs)
python tools/slice_manifest.py https://example.org/iiif/vol/manifest.json \
    --from-id 27074 --to-id 27077 --slug london-1841-booksellers

# By position, after finding the range with --list
python tools/slice_manifest.py https://example.org/iiif/vol/manifest.json --list
python tools/slice_manifest.py https://example.org/iiif/vol/manifest.json \
    --from 674 --to 677 --slug london-1841-booksellers

# Then run the pipeline against the sliced manifest
python main.py output/london-1841-booksellers/manifest.json \
    --slug london-1841-booksellers --download --gemini-ocr --extract-entries --explore
```

Pass `--slug` to `main.py` as well — without it the slug would be derived from the
filename stem (`manifest`).

#### `pipeline/detect_spreads.py` — Spread detection
Analyzes each image to determine whether it contains two facing pages (a spread
captured in a single microfilm frame) vs. a single page. Uses pixel-projection
analysis: finds the content boundary within the dark microfilm border, checks the
aspect ratio, then scans the central vertical band for a persistent gutter/seam.

Handles three physical gutter forms: dark shadow (spine), white gap (pages splaying
open), tonal boundary (dark cover beside white content). Outputs
`spreads_report.csv` — does not modify images.

If a collection CSV is available (via `--csv`), items flagged as microform get a
looser detection threshold.

#### `pipeline/split_spreads.py` — Split spreads
Reads `spreads_report.csv` and, for each spread, crops the image at the detected
gutter column into `{stem}_left.jpg` and `{stem}_right.jpg`. Also writes a
`{stem}_split.json` sidecar with the pixel offsets. Original images are untouched.

Run `--detect-spreads --split-spreads` before `--extract` or `--guided` on any
microfilm or bound-volume collection — OCR accuracy degrades significantly if
spread pages are not split first.

#### `pipeline/select_pages.py` — Page selector (interactive, two modes)
Generates a browser UI with two tabs. Opens the page in the default browser
automatically (pass `--no-open` to suppress).

**Tab 1 — Sample pages:** pick 4–10 representative pages for prompt calibration.
Saves `selection.txt`, consumed by `generate_prompt.py`.

**Tab 2 — Scope pages:** all pages start selected (green). Deselect pages to
exclude from OCR and entry extraction — useful for trimming frontmatter,
advertisements, and almanac-style sections that precede the actual directory
listings. Use the "Exclude first N" quick action for fast frontmatter trimming.
Saves `included_pages.txt`, consumed by `run_gemini_ocr.py` and
`extract_entries.py`. If absent, all pages are processed (backward compatible).

**Saving:** in server mode the Save buttons write files directly to `output/{slug}/`.
Press Ctrl+C when done. With `--no-open`, files are browser-downloaded instead.

```bash
python -m pipeline.select_pages output/the_travelers_guide_e088efa0/
python -m pipeline.select_pages output/the_travelers_guide_e088efa0/ --no-open
```

#### `pipeline/generate_prompt.py` — Volume-specific prompt generation
Sends selected sample page images to Gemini and generates two prompts tailored to
the specific volume's layout, typography, and entry format:

- `output/{slug}/ocr_prompt.md` — OCR transcription system prompt
- `output/{slug}/ner_prompt.md` — NER entry-extraction system prompt

Both prompts are **auto-discovered** by `run_gemini_ocr.py` and `extract_entries.py`
when they exist in the slug directory — no explicit `--prompt-file` flag needed.
Falls back to the global `prompts/ocr_prompt.md` / `prompts/ner_prompt.md` if no
volume-specific prompt is found.

Safe to re-run: if both output files already exist the script exits immediately
without calling the API. Pass `--force` to regenerate.

The NER meta-prompt instructs Gemini to define `page_context` fields and entry fields
appropriate to the document it sees. The only fixed requirement is the JSON response envelope:
`{"page_context": {...}, "entries": [...]}`. `extract_entries.py` infers CSV column
names dynamically from whatever fields the model returns, so **no code changes are needed for new collection types**.

Pass `--ner-template` to specify a reference prompt shown to Gemini as a structural
example (defaults to `prompts/ner_prompt.md`; use `prompts/examples/ner_prompt_greenbook.md`
for a richer directory-style example).

Requires a `selection.txt` file (from `--select-pages`). Pass `--ocr-only` or
`--ner-only` to generate a single prompt. Prints both prompts to stdout for
immediate review in addition to saving them.

```bash
# Generate both prompts (typical workflow):
python -m pipeline.generate_prompt output/the_travelers_guide_e088efa0/ \
    --selection output/the_travelers_guide_e088efa0/selection.txt

# Use the Green Book prompt as a structural reference:
python -m pipeline.generate_prompt output/the_travelers_guide_e088efa0/ \
    --selection output/the_travelers_guide_e088efa0/selection.txt \
    --ner-template prompts/examples/ner_prompt_greenbook.md

# OCR prompt only:
python -m pipeline.generate_prompt output/the_travelers_guide_e088efa0/ \
    --selection output/the_travelers_guide_e088efa0/selection.txt --ocr-only

# Use explicit page filenames instead of a selection file:
python -m pipeline.generate_prompt output/the_travelers_guide_e088efa0/ \
    --pages 0005_58019060.jpg 0012_58019067.jpg 0023_58019078.jpg 0041_58019096.jpg
```

#### `pipeline/surya_detect.py` — Surya column detection (preferred)
Runs Surya's neural text-line detection model on each image to count text columns
and detect gutter positions. Produces the same `columns_report.csv` format as
`detect_columns.py`, so the two detectors are interchangeable. Surya's neural approach is more robust than pixel-projection
on degraded microfilm scans and pages with irregular layouts.

#### `pipeline/detect_columns.py` — Pixel-projection column detection (legacy)
Uses a vertical pixel-projection profile (dark-pixel density per column) to count
text columns per image and detect gutter positions. Outputs `columns_report.csv`
with the column count and gutter x-positions for each image. Prefer
`--surya-detect` for new runs.

#### `pipeline/run_surya_ocr.py` — Surya OCR (preferred)
Runs Surya's recognition model on each image and saves:
- `{stem}_surya.json` — line-level bounding boxes with text and confidence scores
- `{stem}_surya.txt` — plain text (one line per Surya line)

Surya produces line-level bounding boxes rather than word-level, which aligns
more cleanly with Gemini's line-oriented output format. Handles multi-column
pages via the reading-order correction in `align_ocr.py`. Runs in batches
(default 4 images per batch; reduce with `--batch-size` if OOM). A corrupt image is
downloaded again before the batch runs, since one unreadable file fails the whole batch.

**`--blank-threshold F`** sets Surya's detector blank threshold (default: Surya's own,
0.35). Dense dot-leader indexes and rate tables can come back as a few page-sized region
blocks that alignment cannot use; ~0.5 recovers them, and above ~0.6 lines start to shatter.
`align_ocr` lists the pages that left most of their text unboxed, which is where to apply it.

#### `pipeline/run_gemini_ocr.py` — Gemini OCR
Sends each image to the Gemini API using a system prompt from `prompts/ocr_prompt.md`
(auto-discovered; see `--generate-prompts`) and saves the plain-text response as
`{stem}_{model_slug}.txt`. Retries rate limits and transient server errors with
backoff. Skips images whose output file already exists, except an empty file or an
`[OCR FAILED: …]` placeholder written by versions before 0.3, which are deleted and
retried. A corrupt image is downloaded again first.

**Blank pages.** `is_blank_page()` skips pages with no measurable ink before any API call,
because blank pages invite the model to invent text. A skipped page writes no `.txt`, so it
drops out of align and extract; the run summary counts it as "blank". The check was fixed
on 2026-10-16 after it skipped pages of small or grey type
(`docs/evidence/2026-10-16-blank-page/`). `--no-blank-skip` OCRs every page regardless.

**Output cap.** `--max-output-tokens N` (default 24576) bounds the cost of a page that
starts looping. A page cut off at the cap is written with a WARNING; raise the cap if dense
pages come back short. `0` disables it.

Split images (`_left.jpg`, `_right.jpg`) are preferred over the original spread
when both exist — the original is skipped to avoid redundant API calls on pages
that have already been split.

**Retry ladder.** A page goes up the ladder when its output is degenerate or empty for a
reason other than a clean finish:

- dot-leader runaways (`leader`, `spaced_leader`, `long_line`)
- loops (`repetition`, `template_loop`, `block_loop`)
- a RECITATION block, or any other block (a safety or content filter, a blocked prompt)

The rungs, in order:

1. Retries at temperatures `[0.1, 0.3, 0.7]`, with a no-leader instruction for leader
   failures. Loops skip this rung: in the measured logs it never rescued one. The first call
   already runs at 0.1 (`DEFAULT_OCR_TEMPERATURE`), so the first retry is a fresh draw at the
   same temperature.
2. A simple fallback prompt.
3. Escalation to the fallback model (`--fallback-model`, default `gemini-3.8-flash`).

Every attempt is kept and the best is written: clean output beats flawed, then the most
distinct lines. Retries are capped at an output length derived from what the page has
already produced. A page with no text after every rung is `failed`, which writes nothing,
keeps the stage from being recorded complete, and is retried on the next run. A clean finish
with no text is `empty`. The degenerate-output thresholds and their false-positive tests:
`docs/evidence/2026-09-02-ocr-token-burn/`.

**Auto-resolution for handwriting.** If the OCR prompt contains any of the keywords
`handwrit`, `manuscript`, or `cursive`, high-resolution image mode is enabled
automatically. Override explicitly with `--high-res`.

**Ditto mark expansion.** Pass `--expand-dittos` to append a ditto-expansion
instruction to the system prompt, directing the model to interpret `"` ditto marks
as repeating the value from the line above. Useful for directories that use ditto
marks to avoid repeating city names or categories.

**Flex inference (`--flex`).** Gemini's Flex inference tier
(`service_tier="flex"`) is approximately 50% cheaper than standard pricing, with
1–15 minute latency per request and best-effort availability. It is **on by
default** for both the `pipeline` CLI and `python main.py`; pass `--no-flex` when
you need real-time throughput. (Only direct invocation of
`python -m pipeline.run_gemini_ocr` keeps `--flex` opt-in.)

#### `pipeline/compare_ocr.py` — Model comparison
Calls multiple models (any mix of Gemini model names and the special token
`surya`) on each image and produces:
- `{stem}_comparison.html` — side-by-side panel view of each model's output
- `ocr_comparison_stats.csv` — character-level similarity stats across all images

Useful for evaluating which Gemini model performs best on a collection before
committing to a full extract or guided run.

#### `pipeline/align_ocr.py` — NW alignment
The core output stage. For each image that has both a Gemini `.txt` file and a
Surya `.json` file, aligns the two using
anchored [Needleman-Wunsch](https://en.wikipedia.org/wiki/Needleman%E2%80%93Wunsch_algorithm)
global sequence alignment and saves `{stem}_{model_slug}_aligned.json`.

**Approach:** Runs a single global NW pass over all Surya lines
and all Gemini tokens on a page. Before the NW pass, city/state headings and category
lines that appear verbatim in both sources are committed as fixed anchors. The NW
problem is then split into independent segments at those anchors, preventing
misalignment drift across long pages where OCR reading order diverges from Gemini's.

**Reading-order correction:** OCR on multi-column pages may read across columns
rather than down each column. Lines are re-sorted before alignment.

`plan_columns()` resolves the page into `(header, [column, ...])` for any number of
columns. Gutters are found from a *coverage profile*: the page is split into 32
vertical bins, each counting how many line bboxes cover it, and gutters appear as
valleys where coverage drops to 55% of the page peak. This survives the sparse
indented and wrapped lines that defeat a consecutive-x1-gap rule — the reason
three-column volumes were previously detected as two.

Lines crossing a gutter are hoisted ahead of the columns as page-spanning headers
only when they span ≥ 30% of page width or sit above the top of every non-first
column; below that they are ordinary wide body entries (common on narrow city-directory
pages where entries wrap mid-word) and hoisting them would corrupt the sequence.

When the page does not resolve into ≥ 2 substantial columns, alignment falls back to
`_legacy_reading_order()`: 50 px horizontal bands sorted left-column-first, with the
older two-stage x1-gap and bimodal-histogram column detection.

**Column-partitioned alignment:** NW is monotonic and cannot back up, so one
mis-committed anchor is unrecoverable for the remainder of the page. Each column is
therefore aligned against its own slice of the Gemini text, bounding that blast radius
to a single column. The Gemini side carries no coordinates, so its cut points are
*located* by matching each column's leading lines against the Gemini sequence
(`_locate_column_start`); guessing them proportionally regresses badly wherever the
two engines disagree about per-column line counts.

Partitioning reverts to whole-page alignment over the legacy reading order when:
- the hoisted header group exceeds 10% of the page's lines (the hoist is
  over-collecting body text), or
- Surya reports ≥ 1.5× as many lines as Gemini — the `possible_column_merge`
  signature, meaning Gemini read *across* the columns and merged each visual row into
  one line (common in city-directory street cross-reference tables), so a column-major
  partition is the wrong shape, or
- any column cannot be located in the Gemini sequence, or a column's Gemini span is
  outside 0.5–2.0× its Surya line count.

**Choosing between the candidates.** When the column path completes, the whole-page
alignment is computed too, and the one with the lower `_alignment_cost` wins: unboxed
Gemini lines plus the reading-order inversion rate scaled by line count. Unboxed count
alone would prefer the whole-page alignment exactly where it boxes text across the gutter
onto the wrong lines (`docs/evidence/2026-09-04-column-selection-criterion/`). On city
directories the column path rarely completes, so most of their pages align whole-page:

- two-column pages trip the header guard through the gutter-hoist over-collection
  (`docs/plans/gutter-hoist-fix.md`)
- dense pages fail to locate a column start

Measured in `docs/evidence/2026-10-17-column-alignment-panel/`.

**Running heads.** Headers narrower than 30% of the page (`OHIO—Continued` typically runs
24–30%) are also hoisted when they sit in the page's top 15% and above the columns, as long
as the header group stays inside the 10% guard.

**Row join (`--join-rows`, off by default).** Surya often boxes one printed row in pieces:
a house number apart from its name on a street page, a name apart from its address across a
dot leader. Gemini writes the row as one line, and alignment pairs one line with one box.
With the flag, side-by-side pieces on one row with no box between them are joined when at
least 75% of each piece's words fall in a single Gemini line (`utils/row_join.py`). This
happens before the short- and margin-line filters, where it was measured. On Tulsa's street
pages it cut wrong entry boxes from 15.8% to 7.9% (the Phase 0 error budget, PR #17;
first measured in `docs/evidence/2026-11-17-indra-lines/`). The output records
`"join_rows"`. `possible_column_merge` still counts Surya's lines as they would be without
the join (through the same filters and column plan), since a page where Gemini read across
the columns is exactly one the join would merge.
`tools/compare_alignments.py` looks each box up in `*_surya.json`, where a joined box does
not exist, so it cannot score a joined alignment, and refuses to.

**Unmatched-rate report.** After a run, the pages that left the most Gemini text unboxed
are listed, against the volume's own 95th percentile (floored at 10%). A page near 90%
usually means Surya returned region blocks; see `--blank-threshold` under
`run_surya_ocr.py`.

**Manual alignments survive `--force`.** Lines confirmed in `--review-alignment`
(`"confidence": "manual"`) win over any machine line claiming the same box, and the count
is recorded as `manual_lines_preserved`. The stage is recorded in `pipeline_state.json` only
when no page failed.

**Output JSON schema:**

```json
{
  "image": "0001_58030238.jpg",
  "model": "gemini-3.1-flash-lite",
  "canvas_uri": "https://...",
  "canvas_width": 3316,
  "canvas_height": 4513,
  "coords_from_fallback": false,
  "surya_median_confidence": 0.9312,
  "needs_review": false,
  "possible_column_merge": false,
  "manual_lines_preserved": 0,
  "join_rows": false,
  "lines": [
    {
      "bbox": [x1, y1, x2, y2],
      "canvas_fragment": "canvas_uri#xywh=x,y,w,h",
      "confidence": "line",
      "gemini_text": "corrected line text",
      "surya_confidence": 0.97
    }
  ],
  "unmatched_gemini": ["lines with no bbox match"]
}
```

IIIF canvas URIs are read from the `manifest.json` cached by
`download_images.py`. `canvas_width` and `canvas_height` reflect the **natural
image pixel dimensions** fetched from the IIIF Image API `info.json` — not the
dimensions declared in the manifest, which may differ (e.g. some manifests
declare 2560×2560 square canvases for portrait images). All `bbox` and
`canvas_fragment` coordinates are in this natural pixel space, which is required
for IIIF annotation tools and Mirador to place boxes correctly.

#### `pipeline/visualize_alignment.py` — Alignment visualization
Reads each `*_aligned.json` and draws color-coded bounding boxes on the source
image, saving `{stem}_{model_slug}_viz.jpg`:

- **Orange** — line-confidence boxes (one per matched Surya line)
- **Red** — unmatched Gemini lines (listed in the margin, no coordinates)

Visualization output files are automatically excluded from all OCR and alignment
stages (files ending in `_viz.jpg` are skipped).

#### `pipeline/review_alignment.py` — Interactive alignment review
A local Flask web UI for manually correcting pages where automatic alignment left
unmatched Gemini entries. Run after `--align-ocr` (and optionally `--visualize`)
to work through problematic pages before proceeding to `--extract-entries`.

**Workflow:**
1. The sidebar lists all pages in the images directory, sorted by unmatched-entry
   count. Filter by volume, search term, or minimum unmatched count.
2. Click a page to load it. Matched lines are overlaid in green.
3. The *Unmatched Gemini text* panel shows entries that have no bounding box.
4. Draw one or more bounding boxes over the regions containing those entries —
   each drag adds a box. Boxes are numbered on the canvas when multiple are drawn.
   Use *Undo last* to remove the most recent box.
5. Click *Run Surya on N boxes*. Surya re-runs OCR on each crop; all detected
   lines are merged top-to-bottom and Needleman-Wunsch-aligned against the
   unmatched entries.
6. The *Proposed matches* panel shows Surya → Gemini pairs with similarity scores.
   Pairs ≥ 40% are pre-checked in green. Uncheck or add as needed.
7. Click *Save accepted*. Matched pairs are written back to `*_aligned.json`
   with `"confidence": "manual"` and the page's unmatched count updates immediately.

**Keyboard navigation:** press ↑/↓ arrow keys to move between pages in the sidebar
(when focus is not in the search field). The selected page scrolls into view
automatically.

Surya models are pre-loaded at server startup (~30 s) so all subsequent
annotation requests are fast.

```bash
# Run standalone (recommended for iterative review):
python -m pipeline.review_alignment output/ --model gemini-3.1-flash-lite

# Or via the pipeline (blocks until Ctrl+C):
python main.py collections.txt --review-alignment --model gemini-3.1-flash-lite
```

#### `pipeline/extract_entries.py` — Entry extraction
Reads each `*_aligned.json` file and calls Gemini with the volume-specific NER
prompt (auto-discovered from `output/{slug}/ner_prompt.md`, falling back to
`prompts/ner_prompt.md`) to identify structured entries.

**Schema-agnostic:** entry fields are defined entirely by the NER prompt and inferred
dynamically from the model's output. The aggregate `entries_{model}.csv` columns
reflect exactly what the prompt asks for. Context is carried between pages using
whatever `page_context` fields the prompt defines. No code changes are needed for
a new collection type — only a new NER prompt.

For Green Book collections the typical fields are `establishment_name`, `raw_address`,
`city`, `state`, `category`, and `canvas_fragment`. For natural history volumes or
other document types the fields will match that volume's NER prompt.

Outputs a per-page `*_entries.json` sidecar and an aggregate `entries_{model}.csv`.

**Which OCR it reads.** It reads the aligned JSON when that exists. The OCR model is
auto-detected from the files present: when several models' alignments exist the one with
the best line coverage wins, and `--aligned-model` forces one. Without aligned JSON it
extracts from the raw `{stem}_{ocr-model}.txt`, and entries get no boxes. A page carrying
`=== ADVERTISEMENT ===` delimiters is read from its raw OCR text even when aligned, because
alignment strips the delimiters the advertisement prompts rely on.

**Boxes (entry binding).** `utils/entry_binding.py` matches each entry to an aligned line.
Only identity fields can supply a box: `line_text`, `name`, `subject`, `title`,
`caption`, anything ending `_name`, plus address-like fields. Set-level fields such as
`category`, `section_name` or `list_name` never can.

An entry with no confident match keeps the page-level `canvas_fragment` rather than a
guessed box. It is listed under `unplaced_entries` in the page's `*_entries.json`, with
its nearest miss. Each aligned page's sidecar also records `aligned_model`.
`tools/collate_review_queue.py` collates the refusals, and `tools/audit_entry_bindings.py`
measures placement.

**Sections.** When `sections.txt` exists, each entry gets a `volume_section` column naming
its structural section. It is kept separate from any `section` field the NER schema defines.

**Caching.** A page's `*_entries.json` is reused on re-runs unless its aligned JSON is
newer, so re-aligning a page re-extracts it automatically. `--force` re-runs every page,
and costs NER calls for all of them.

By default uses `gemini-3.1-flash-lite` (fast and cheap). Dense pages that exceed the
model's output token limit automatically fall back to `gemini-3.8-flash` (higher
output limit), and then to partial JSON recovery if needed. Previously failed pages
(where a `*_entries_error.txt` sidecar exists) are auto-retried without `--force`.

**`--mode multimodal`** sends the page image alongside the OCR text on every call.
This is worth enabling for materials where geographic or thematic section headings
appear mid-page, multi-column layouts are common, or any collection where state
or category context shifts frequently within a page — cases where a visual read of
the layout resolves ambiguity that OCR text alone cannot. The cost increase is small:
each page image is resized to ≤768 px (one tile, ~258 input tokens), adding about
$0.00006 per page at `gemini-3.1-flash-lite` standard rates (see `docs/costs.md`). The default text-only mode is adequate for
straightforward single-column materials.

**`--review-suspicious`** adds a targeted second-pass API call on pages where the
primary extraction produced entries with isolated geographic context changes, blank
name fields, or probable section headings mis-extracted as entries. The review call
always sends the page image regardless of `--mode`, so it gets visual context even on
text-only runs. Fires on roughly 5–15% of pages in practice.

#### `pipeline/geo/geocode_entries.py` — Geocoding
Reads an `entries_{model}.csv` (or an images directory containing one) and resolves
each entry to geographic coordinates:

- **Address-level** (requires `GOOGLE_MAPS_API_KEY`): calls the Google Maps Geocoding
  API for entries with a `raw_address`. Accurate to building level.
- **City-level fallback**: calls Nominatim with city + state for entries without an
  address, or when no Google API key is set.

Results are cached in `geocache.json` (keyed by query string) so re-runs only hit
the network for new queries. Writes `entries_{model}_geocoded.csv` with added
`lat`, `lon`, and `geocode_level` (`"address"` | `"city"` | `""`) columns.

```bash
GOOGLE_MAPS_API_KEY=... python -m pipeline.geo.geocode_entries \
    output/green_book_1962_9ab2e8f0/ --model gemini-3.1-flash-lite
```

#### `pipeline/geo/map_entries.py` — Interactive map
Reads a `entries_{model}_geocoded.csv` and generates a self-contained Leaflet HTML
map (`entries_{model}.html`) with:
- Clustered markers (MarkerCluster) color-coded by establishment category
- Sidebar with live search, state dropdown, and category checkboxes
- Live count of entries shown
- Source-scan thumbnails in map popups (when IIIF manifests are available)
- IIIF Content State deep-links that open a IIIF viewer directly to the correct page and region (when `--viewer-url` is supplied)

Entries geocoded at city level are jittered slightly to avoid stacking. Requires the
geocoded CSV from `geocode_entries.py`.

When IIIF manifests are present alongside the images (as cached by `download_images.py`),
each marker popup includes a thumbnail of the exact page region where the entry appears,
fetched directly from the source institution's IIIF image server. Pass `--output-dir`
to specify the output root if the CSV has been moved; by default the script searches
the CSV's parent directory for manifests.

**IIIF Content State deep-links.** Pass `--viewer-url` to embed a link in each popup
that opens a IIIF viewer directly at the correct page and zooms to the entry region.
The link encodes a [IIIF Content State 1.0](https://iiif.io/api/content-state/1.0/)
annotation as a Base64url `?iiif-content=` URL parameter. Any IIIF viewer that
supports Content State (including the demo self-hosted Mirador viewer at
`hadro.github.io/green-book-iiif-test`) will navigate directly to the right canvas
and scroll the entry into view.

Pass `--manifest-url` to specify the manifest explicitly; if omitted the script
derives it as `{viewer-url}/manifest.json`.

```bash
python -m pipeline.geo.map_entries output/green_book_1940_feb978b0/ --model gemini-3.1-flash-lite
python -m pipeline.geo.map_entries path/to/entries.csv --output-dir output/
python -m pipeline.geo.map_entries output/green_book_1947_xxx/ \
    --model gemini-3.1-flash-lite \
    --viewer-url https://hadro.github.io/green-book-iiif-test \
    --manifest-url https://hadro.github.io/green-book-iiif-test/manifest.json
```

#### `pipeline/export_alto.py` — ALTO v3 export (`--export-alto`)
Writes a sibling `{stem}_{ocr-model}.alto.xml` for each aligned JSON, in ALTO v3, the LoC
standard for OCR text with coordinates, so the output drops into Solr, IIIF Content Search,
Mirador and Universal Viewer without custom glue. Coordinates come from each line's
`canvas_fragment`, already in the natural-image pixel space viewers expect. Lines are split
into word boxes by proportional character width, which is good enough for search
highlighting; `--line-strings` emits one `String` per line instead. CPU only.

```bash
python main.py output/<vol>/ --export-alto
python -m pipeline.export_alto output/<vol>/ --force --line-strings
```

#### `pipeline/iiif/export_annotations.py` — IIIF Annotation Pages export
Converts `*_{model}_aligned.json` files to W3C Annotation Pages (JSON-LD), the
standard format for overlaying transcription text on IIIF images in viewers like
Mirador, Universal Viewer, and Clover.

Produces two annotation files per page:
- `*_{model}_annotations.json` — line-level transcription (`motivation: supplementing`),
  one annotation per aligned line with the Gemini-corrected text as the body and the
  IIIF `#xywh=` canvas fragment as the target
- `*_{model}_entry_annotations.json` — entry-level structured data
  (`motivation: describing`) when `*_{model}_entries.json` sidecars are present;
  body is `name — address, city, state` as plain text

Annotation pages are valid without server-hosted IDs (omit `--base-url` for
self-contained local files). Add `--base-url` to embed persistent URIs so viewers
can reload annotations from a known endpoint.

```bash
python -m pipeline.iiif.export_annotations output/green_book_1940_feb978b0/uuid/
python -m pipeline.iiif.export_annotations output/green_book_1940_feb978b0/uuid/ \
    --base-url https://example.org/annotations --model gemini-3.1-flash-lite
python -m pipeline.iiif.export_annotations output/green_book_1940_feb978b0/uuid/ \
    --no-entries   # line-level transcription only
```

#### `pipeline/iiif/export_entry_boxes.py` — IIIF colored bounding boxes
Reads `*_{model}_entries.json` files and produces `*_{model}_box_annotations.json`
— W3C Annotation Pages with colored rectangular overlays, one annotation per
entry. Color coding matches `analysis/visualize_entries.py`:

| Category | Color |
|---|---|
| Hotels / Motels | Blue |
| Tourist Homes | Teal |
| Restaurants / Bars | Red |
| Barber / Beauty | Purple |
| Service Stations | Amber |
| Other / Unknown | Grey |

Advertisements receive a stroke twice as thick as regular entries.

Each annotation uses a simple `FragmentSelector` (`#xywh=` canvas fragment) as its
target, which Mirador 3.3 and Universal Viewer handle most reliably. Coordinates are
converted to natural image pixel space at export time (see *IIIF canvas coordinate
space* under Key design decisions).

With `--update-manifest`, the script also:
1. Adds an `annotations` property to each canvas in `manifest.json` referencing its
   box annotation page, so IIIF viewers load the colored boxes automatically on open.
2. Corrects each canvas `width`/`height` in the manifest to the natural image
   dimensions (fetched from the IIIF image service `info.json`), which is required
   for Mirador to map annotation coordinates to the correct pixel positions.
   Requires `--base-url`. Original manifest is backed up as `manifest_bak.json`.

```bash
python -m pipeline.iiif.export_entry_boxes output/green_book_1947_xxx/uuid/
python -m pipeline.iiif.export_entry_boxes output/green_book_1947_xxx/uuid/ \
    --model gemini-3.1-flash-lite
python -m pipeline.iiif.export_entry_boxes output/green_book_1947_xxx/uuid/ \
    --base-url https://hadro.github.io/green-book-iiif-test/annotations \
    --update-manifest
```

#### `pipeline/iiif/build_ranges.py` — IIIF table of contents (directory collections)
Builds a IIIF Presentation API v3 `structures` array (Range hierarchy) from a
geocoded entries CSV, grouping entries by State → City → Category. Each range
node points to the first canvas where that group appears in document order.

Designed for directory-style collections with `state`, `city`, and `category`
fields. Outputs a standalone `ranges_{model}.json` that can be loaded by IIIF
viewers, or merged directly into `manifest.json` with `--update-manifest`.

```bash
python -m pipeline.iiif.build_ranges output/green_book_1947_4bea2040/uuid/
python -m pipeline.iiif.build_ranges output/green_book_1947_4bea2040/uuid/ \
    --model gemini-3.1-flash-lite --depth 2 --update-manifest \
    --base-url https://hadro.github.io/green-book-iiif-test
```

---

#### `pipeline/explore_entries.py` — Interactive data explorer
Reads an `entries_{model}.csv` (or an output directory containing one) and writes
a **self-contained HTML file** — no server or dependencies required. Open it in
any browser.

The explorer auto-introspects the CSV schema, so it works for any document type:

- **Facet filters** — auto-generated for low-cardinality fields (category, state, etc.); clicking a bar in a chart filters the table
- **Full-text search** across all fields
- **Page density strip** — entry count per canvas, showing document structure at a glance
- **Field fill-rate overview** — which columns have reliable data across the volume
- **Detail panel** — click any row to see all fields plus a live IIIF thumbnail of the source page region (when `manifest.json` files are present)
- **CSV export** — download the current filtered subset
- **Volume and section switches** — several CSVs or directories become one explorer with a volume selector; a volume with `sections.txt` (a `volume_section` column) also gets a section selector that narrows the table and facets to one section

No geocoding or alignment required; runs directly after `--extract-entries`.

**Thumbnails.** An entry whose `canvas_fragment` has `#xywh=` shows a crop of its line,
padded by `--context-lines N` lines above and below (default 3). An entry without one, from
an unaligned run or one the binder declined to place, shows the whole page;
`--full-page-thumbs` shows whole pages for every entry. A crop smaller than the display width
is requested at its own size: `max` from IIIF Image API 3 services, `full` from v2 ones,
since each version rejects the other's keyword. `--output-dir` (where `manifest.json` is
found) defaults to the CSV's parent directory. `--viewer-url` adds a "View in Mirador" link
for an explorer published beside a self-hosted IIIF viewer.

```bash
python -m pipeline.explore_entries output/green_book_1947_4bea2040/
python -m pipeline.explore_entries output/green_book_1947_4bea2040/ --out my_explorer.html
python -m pipeline.explore_entries output/green_book_1947_4bea2040/uuid/entries_gemini-3.1-flash-lite.csv
```

#### `tools/review_ocr.py` — OCR anomaly triage report
Compares each page's line count and average line length to a rolling window of
neighboring pages and flags pages that deviate significantly. Writes a
**self-contained HTML report** with per-page thumbnails for quick visual triage.

Flagged pages are not necessarily errors — title pages, ad pages, or other
non-directory content will also be flagged. The thumbnail lets you tell at a glance
whether a flag is a legitimate layout difference or an OCR problem worth investigating.

Useful as a fast sanity check before running `--extract-entries` on a new volume.

```bash
python tools/review_ocr.py output/my-collection/item_dir/
python tools/review_ocr.py output/my-collection/item_dir/ --model gemini-3.1-flash-lite
python tools/review_ocr.py output/my-collection/item_dir/ --threshold 0.5 --window 3
```

#### `analysis/visualize_entries.py` — Entry bounding box visualization
Reads each `*_entries.json` file and draws color-coded bounding boxes on the
corresponding image, saving `*_entries_viz.jpg`. Color assignment is driven by
category values present in the data — consistent across pages within a run. Pass
`--ner-prompt` to pre-seed all expected categories so colors stay stable even on
pages where a category is absent.

Entries with no spatial coordinates (`canvas_fragment` has no `#xywh`) are listed
in the right margin in their category color.

Distinct from `pipeline/visualize_alignment.py` (which shows the raw NW alignment
result) — this script shows the final extracted entry footprints.

```bash
python -m analysis.visualize_entries output/green_book_1947_4bea2040/uuid/
python -m analysis.visualize_entries output/green_book_1947_4bea2040/uuid/ \
    --ner-prompt output/green_book_1947_4bea2040/ner_prompt.md
python -m analysis.visualize_entries output/green_book_1947_4bea2040/ \
    --model gemini-3.1-flash-lite --force
```

#### `tools/patch_canvas_fragments.py` — Retroactive bounding box patching
Re-runs the canvas fragment matching logic against existing `*_aligned.json` files
and updates `*_entries.json` sidecars and the volume CSV — **without making any
Gemini API calls**. Useful when alignment has been improved (e.g. after a
`--review-alignment` session) and you want the entry coordinates updated to reflect
the better alignment without re-running the full extraction.

Uses the same three-strategy matching chain as `extract_entries.py` (exact →
substring → fuzzy).

```bash
python tools/patch_canvas_fragments.py output/my_volume/ \
    --aligned-model gemini-3.1-flash-lite
python tools/patch_canvas_fragments.py output/collection/ \
    --aligned-model gemini-3.1-flash-lite
```