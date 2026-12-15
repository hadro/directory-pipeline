<!-- Mirror of CLAUDE.md for Codex and other AGENTS.md readers. Keep the two
     identical: edit CLAUDE.md, then `cp CLAUDE.md AGENTS.md` and re-add this line. -->
# directory-pipeline

Extracts structured CSVs from digitized historical directories (city directories, phone books, Green Books) sourced from the Library of Congress, Internet Archive, and any public IIIF endpoint.

## Future direction: local open models

A strategy doc for replacing the Gemini OCR/NER steps with local open models (Chandra, NuExtract3, Qwen3.5, GLiNER) via Hugging Face uv-scripts — plus a cost comparison and a phased roadmap — lives at `docs/plans/huggingface-uv-scripts.md` (created 2026-06-15). Read it before starting any local-model backend work; implementation is deferred to a future session.

## Comparative review: UNDP Serbia's Lorya

A tiered review of what to borrow from [`UNDP-Serbia/lorya_`](https://github.com/UNDP-Serbia/lorya_) — a full-stack OCR platform (React/NestJS/Postgres + Python) for historical Serbian newspapers — lives at `docs/plans/lorya-comparison.md` (created 2026-09-15). Highest-value items: YOLOv8+DocLayNet layout detection as the missing `detect_sections` producer, crop-to-region before OCR, LiteLLM as a backend abstraction, a canonical JSON stdout envelope per stage, and an append-only `runs.jsonl` for provenance. Also lists where this repo is ahead and should not converge. Read it before starting section-detection or local-model work.

## Design review: the two-pass guard and model independence

An adversarial review of the pipeline's design against the goal of a modular toolkit that
is not tied to Gemini or any other model lives at `docs/plans/design-review.md`
(created 2026-12-09). It covers what the two-pass OCR guard actually checks, where Gemini
sits in the file contract, how OCR-D, PAGE, ALTO and recent tools handle the same
problems, three options for the future, and a staged migration. **Bottom line: the second
pass supplies boxes but never checks text.** The aligner pairs lines that disagree, then
discards Surya's reading. Unboxed Gemini lines still reach NER, and printed lines Gemini
skipped are dropped without a record. The default `pipeline run` has no second pass at
all. Gemini is in the data contract: `gemini_text`, nine filename patterns that require a
`gemini` prefix, and `google-genai` as a core dependency. The recommendation is to build
verification first, in this repo: a model-free verifier, run in shadow on files already on
disk, whose measured rates decide how much contract and packaging work follows. It also
names two live bugs, in `pipeline/iiif/export_annotations.py` and in the explorer's
re-binder, with cheap fixes. It cites `path:line` against PR #17's branch, so its roadmap
and Phase 0 references resolve once that merges. Nothing in it is decided. Read it before
changing alignment, artifact filenames or the `gemini_text` key, or before adding an OCR or
NER backend.

## Planned work: automatic section detection

A phased implementation plan for a `detect_sections` stage — auto-drafts `sections.txt` for multi-section city directories (alphabetical / street / classified / frontmatter) so per-section NER prompts route correctly — lives at `docs/plans/section-detection-plan.md` (created 2026-06-15). The consumer side (`utils/section_utils.py` + `extract_entries.py`) already exists; only the producer is missing. Read it before starting section-detection work; best implemented locally where the gitignored `output/` data is on disk.

## Deferred work: 21 degenerate Green Book pages

21 pages in `output/green_books_and_related/` have runaway Gemini OCR (`long_line` /
`block_loop` / `repetition`) and cannot be re-OCR'd with the model that produced the rest
of the collection — **`gemini-2.0-flash` was retired and returns 404 as of 2026-09-04**.
Fixing them needs per-page (not per-directory) alignment-model selection. Page list,
blocker detail and the two implementation options: `docs/plans/degenerate-page-reocr.md`
(created 2026-09-04). It waited on the re-align and entry-binder work, both in 0.3.

## Deferred work: mid-page body lines hoisted as headers

`plan_columns()` hoists any gutter-crossing line ≥30% of page width, wherever it sits, and
gutters sit at a coverage-valley midpoint, so long ragged-right entries qualify. That
mis-binds ~450 lines on 1,676 pages. It also trips Guard 1 on 960 more pages, which then
lose per-column alignment. Evidence: `docs/evidence/2026-09-22-gutter-hoist/`. The
suggested branch (a "band of its own" test in `is_header`), how to measure it, and the
rollout: `docs/plans/gutter-hoist-fix.md` (created 2026-09-23).

## Experiment: Indra OCR as the line detector

The placement errors left after 0.3 sit on dense pages where Surya under-segments, and
Surya can't be upgraded past 0.19 (0.24 dropped line detection). [Indra OCR](https://github.com/datalab-to/indra)
(Datalab, CPU, ONNX) returns lines in Surya's shape. `tools/indra_lines.py` writes its
lines as `*_surya.json` into a mirror under `output/_indra_lines/`, so the pipeline runs
on them unchanged. The judges (gold panel and no-gold), the pass bar, the commands and the
results: `docs/evidence/2026-11-17-indra-lines/` (run 2026-11-17). **Not ready.** Indra
first, Surya where Indra binds badly, wins on the New York gold panel (99.6% of lines
against 96.3%), on Tulsa 1921 and most clearly on the brewery directories (Tovey's wrong
entry boxes 8.6% → 1.0%), but **its entry boxes still trail Surya's on the Green
Books** (88.8% good against 91.1%, mostly narrower boxes), even with the evidence folder's
picture mask and row join. Nothing in the pipeline uses Indra. Found on the way: the
width-aware line floor (merged, PR #14), and the row join
(`common.join_rows`), which helps Surya too: Tulsa's street pages, 22% wrong boxes → 8%.
The published brewery boxes predate today's aligner: re-aligning on `main` alone takes
Tovey's from 21% wrong to 9%.

## Planned work: column separation and line placement roadmap

A research-backed, phased plan for the next step change in column separation and
entry→line placement lives at `docs/plans/column-separation-roadmap.md` (created
2026-12-06). It combines a census of which `plan_columns()` branch the 10,515 production
pages take, a page-image pass, the repo's own plans and evidence, and a cited literature
and model survey. **Bottom line: the next gain is in the boxes, not the gutters.** In order:
an error budget; `join_rows` into production; the Indra cascade per collection (not on the
Green Books); then gutter-hoist option A and a gutter bake-off; dense-page fixes; and only
then paid Gemini pilots (column markers, tiles, `box_2d`). Read the plan before any column,
gutter, line-detector or binder work.

**Phase 0 (the baseline) is done except the column labels** (results:
`docs/evidence/2026-12-07-phase0-baseline/`, 2026-12-08). The error budget scores 341,515
entries. Under today's `main` 10.9% are wrong, weak or unplaced. **The boxes on disk score
18.7%**, so re-aligning and re-binding on today's code is worth more than any new phase. The
join alone meets Phase 1's bars, with no picture mask needed. Per-column alignment ships on
only 643 of 10,515 pages. Indra mirrors now exist for every census page
(`output/_indra_lines_2048_nosplit/`). **To resume this work, start with
`docs/session-handoff-2026-12-08.md`** (gitignored, so it exists on Josh's machine only;
elsewhere, use the roadmap's Phase 0 Status block): the next tasks in order, the decisions waiting on
Josh, the local-only state and how to regenerate it, and the traps. Pipeline-code changes
from this roadmap go on their own branch off `main`, not on the roadmap branch.

## Evaluation: TypeSafe AI's Jev

An assessment of [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) — TypeSafe AI's non-generative "System One" model (launched 2026-09-15) that returns calibrated typed decisions (`Noul` / `Choice` / `Score`) instead of text — lives at `docs/plans/jev-evaluation.md` (created 2026-09-20). **Bottom line: Jev cannot do NER or OCR** (it does not generate text, and rejects unconstrained string fields), so it is not a replacement for `extract_entries.py`, the sibling repo's Qwen fine-tune, or anything in the Hugging Face plan. It *is* a candidate for the routing/gating layer: non-entry rejection before NER, `detect_sections` Phase 5 boundary adjudication, and the `_INFER_RULES` category residue. Read it before evaluating any classification-only model backend; nothing is committed to, and the doc proposes one measured shadow run before any wiring.

## Planned work: publication-ready data explorer

A prioritized plan for turning the auto-generated explorer into a deployable data publication — a site emitter (`.nojekyll`, `404.html`, `data/`, `datapackage.json`, Pages workflow), IIIF rights/attribution and pipeline provenance surfacing, an OCR-tolerant search index, table virtualization (the current 2,000-row cap makes later entries unreachable), all-volumes mode, and a map tab — lives at `docs/plans/explorer-improvements.md` (created 2026-08-23). Every proposal is gated on capability detection so the explorer stays source-agnostic. Read it before doing explorer work.

## Setup

```bash
uv sync                    # core deps
uv sync --extra gpu        # add Surya OCR
uv sync --extra geo        # add geocoding
uv sync --all-extras       # everything
```

Requires `.env` with `GEMINI_API_KEY` (and optionally `GOOGLE_MAPS_API_KEY`).

## Running the pipeline

`uv sync` creates and manages the project's virtual environment in `.venv/` — you don't create one yourself, and you don't need conda. It also installs the `pipeline` command *into that environment*, so reach it one of two ways:

```bash
uv run pipeline <subcommand> …     # no activation needed; works from a fresh terminal
source .venv/bin/activate          # or activate once, then run `pipeline` bare
```

Everything below is written in the bare form; prefix with `uv run` if you haven't activated. The same applies to the underlying `python main.py …` interface.

```bash
pipeline run    <URL>          # automated: download → OCR → extract → explore
pipeline guided <URL>          # human-in-loop: pauses for page selection + alignment review
pipeline ingest <URL>          # download only
pipeline calibrate <DIR>       # select sample pages + generate prompts (once per collection type)
pipeline ocr    <DIR>          # Surya OCR + Gemini OCR + align bboxes
pipeline extract <DIR>         # NER extraction + build explorer
pipeline review  <DIR>         # interactive Flask alignment review
pipeline geo     <DIR>         # geocode entries + build map (needs address fields)
pipeline postprocess <DIR>     # fix + combine + build explorer (post-extraction)
```

Run `pipeline <subcommand> --help` for per-subcommand flags.

The underlying `python main.py <URL> [--flags]` interface still works for advanced use.
Stages always execute in fixed order regardless of flag order. All stages are optional.

## Key stages

| Flag | What it does | Output |
|------|-------------|--------|
| `--download` | Fetch IIIF images | `output/{slug}/` images + `manifest.json` |
| `--surya-ocr` | Surya line-level bbox detection | `*_surya.json` |
| `--gemini-ocr` | Gemini text extraction | `*_{model}.txt` |
| `--align-ocr` | NW alignment of Gemini text to Surya bboxes | `*_aligned.json` |
| `--review-alignment` | Interactive Flask UI to fix bad alignments | updates `*_aligned.json` |
| `--export-alto` | Aligned OCR → ALTO v3 XML (Solr / IIIF Content Search) | `*.alto.xml` |
| `--extract-entries` | NER → structured entries | `entries_{model}.csv` |
| `--geocode` | Geocode entries | `*_geocoded.csv` |
| `--map` | Leaflet HTML map | `entries_*_geocoded.html` |
| `--select-pages` | Browser UI to pick sample pages (once per volume) | `selection.txt` |
| `--generate-prompts` | Gemini-generated OCR + NER prompts (once per collection type) | `ocr_prompt.md`, `ner_prompt.md` |

Full filename contract (who writes/reads every artifact, model auto-detection rules): see "Artifacts and naming conventions" in `docs/pipeline-stages.md`.

## Gemini OCR cost options

`--gemini-ocr` supports two cost-saving modes via the Gemini API:

- **`--flex`** — Flex inference (`service_tier="flex"`): ~50% cheaper than standard pricing, with 1–15 min latency per request. Best for large volumes where real-time throughput isn't needed. Flex is **on by default** everywhere (`pipeline run`/`guided`/`ocr`/`extract` and `python main.py`) — pass `--no-flex` for time-sensitive runs. Only direct invocation of the leaf scripts (`pipeline/run_gemini_ocr.py`, `pipeline/extract_entries.py`) keeps `--flex` opt-in.
- **Batch API** (not yet implemented) — Submit all pages as a single async job; 50% cheaper, up to 24-hour turnaround. Planned for future implementation.

Default model is `gemini-3.1-flash-lite` for both OCR and NER, with `gemini-3.8-flash` for
prompt generation and as the dense-page fallback (constants in
`utils/models.py`). For higher accuracy pass `--ocr-model gemini-3.8-flash`; do not reach
for `gemini-2.0-flash`, which is retired (see above).

OCR and its escalation call sample at `DEFAULT_OCR_TEMPERATURE` (0.1 from 0.3 on; it was
0.0). That value comes from run experience and has not been measured. The planned
0.0 / 0.1 / 1.0 comparison is under "After 0.3" in `docs/plans/release-0.3.md`. NER stays at
`DEFAULT_NER_TEMPERATURE` = 0.0 on purpose, so don't unify the two. Its comment in
`utils/models.py` says why, and what evidence would justify raising it.

**Changing a model default means checking `thinking_config_for()` in `utils/gemini.py`.**
These stages want thinking minimized, and how you ask for that changed mid-family. The
`thinking_budget=0` sentinel is rejected outright by `gemini-3.5-flash-lite` (a 400 on
every call — it took out the OCR and NER defaults entirely), while non-lite 3.x flash
models accept it and think anyway, billing thought tokens the caller believes it disabled.
3.x lite models take `thinking_level="minimal"`; non-lite 3.x take `"low"` as their real
floor. The measured table is in that function's docstring and pinned by
`tests/test_gemini.py`, which walks every constant in `utils/models.py` — so a bad bump
fails there rather than in production.

`--max-output-tokens` (default 24576) caps output per OCR call, bounding the cost of a page
that starts looping. Truncation is reported as a `WARNING` and the partial page is still
written, so raise it if dense pages come back short; `0` disables the cap.

## Degenerate-output detection

`_output_issue()` in `run_gemini_ocr.py` classifies a page and returns `(kind, message)` —
branch on `kind`, never on `message` (it embeds page content). Four failure modes:

| kind | what it catches |
|------|-----------------|
| `leader` / `spaced_leader` / `long_line` | dot-leader runaways |
| `repetition` | one identical line is ≥40% of the page |
| `template_loop` | ≥50 consecutive lines identical once digits collapse to `#`, covering ≥50% of the page — counting runaways where every line is distinct |
| `block_loop` | a page ≥200 lines with <35% distinct lines — a short block cycled for the whole page |

Thresholds are measured, not guessed: see `docs/evidence/2026-09-02-ocr-token-burn/` and
`tests/test_run_gemini_ocr.py`. The false-positive tests there are the important half —
hotel rate tables, street/house-number sections and statistical tables all repeat a digit
template legitimately, and a page wrongly flagged gets sent through a retry ladder that can
replace a clean transcription with a worse one.

Loop failures skip the temperature rungs (they never rescue a loop) and go straight to the
simple-prompt fallback. Every attempt is kept as a candidate and the best is chosen at the
end, ranked by distinct line count — raw length would systematically select the runaway.

## Blank pages

`is_blank_page()` (`utils/image_utils.py`) gates every Gemini OCR call. A page it skips
writes no `.txt` and drops out of align and extract without a trace, so it is tuned to keep any
page with ink. Until 2026-10-16 it measured a 512 px thumbnail at 0.5 × background and
skipped 1,142 pages that had text. The fixed rule (1,600 px, 0.75 ×, 0.1%) and its measurement:
`docs/evidence/2026-10-16-blank-page/`. `--no-blank-skip` OCRs every page regardless.

OCR written before the check existed (2026-06-11) can be text Gemini invented for a blank
page. 44 such pages were quarantined on 2026-10-17 under
`output/_quarantine/hallucinated-blank-pages-2026-10-17/`. Restoring the 2026-09-04 alignment
backup puts 50 of their files back unless you pass that folder's `exclude-from-restore.txt` to
`tar -X`.

## Surya and alignment

- `--surya-ocr` requires GPU or Apple Silicon; slow on CPU
- `surya-ocr` is capped `<0.20` in the `gpu` extra, and the cap is load-bearing. 0.20 removed `surya.foundation`, and 0.24 (Surya 2.5) replaced the line detector with a layout VLM that returns blocks, not lines. `uv.lock` is untracked, so without the cap a fresh `uv sync --extra gpu` installs a release `--surya-ocr` cannot import. Don't lift it without replacing line detection; see `utils/surya_version.py`. It also carries `python_version < '3.14'`: 0.17 caps Pillow below 11, which has no 3.14 build, and uv's single lock let that cap reach core installs (CI on 3.14 failed compiling Pillow). So Surya runs on Python 3.13 (`uv sync --python 3.13 --extra gpu`)
- `--align-ocr` uses Needleman-Wunsch with city/state headings as anchors; runs a second pass on unmatched lines to catch missed columns
- `--join-rows` (off by default) joins side-by-side Surya boxes of one printed row — a house
  number and its name, a name and its address across a dot leader — when Gemini wrote the row
  as one line, before the short- and margin-line filters (`utils/row_join.py`). Tulsa street
  pages 15.8% → 7.9% wrong boxes, Green Books 90.8% good / 1.5% wrong, gold 96.3% (no margin);
  one brewery volume falls outside its ±0.5 band. Evidence and the two open refinements:
  `docs/evidence/2026-12-08-join-rows/`. `tools/compare_alignments.py` refuses joined files.
- Multi-column pages are resolved by `plan_columns()` (coverage-valley gutter detection, any number of columns) and each column is aligned against its own slice of the Gemini text, so a bad anchor can no longer corrupt the rest of the page. Two guards revert to whole-page alignment: an over-large hoisted header group, and a Surya:Gemini line ratio that indicates Gemini read *across* the columns (common in city-directory cross-reference tables)
- When the column path completes, `_alignment_cost()` (unboxed lines + inversion rate) picks between it and whole-page. That is right where it runs: travel guides and national/business directories. **On city directories the column path rarely completes** (Guard 1 via the gutter hoist on two-column pages, no locatable column start on dense ones), so the rule rarely runs there. The 2026-09-04 evidence's "fails on city directories" table was a harness artifact; see its erratum and `docs/evidence/2026-10-17-column-alignment-panel/`
- A no-gold placement check: compare each aligned line's `gemini_text` with Surya's own text at the same bbox (`tools/compare_alignments.py` scores this between two alignments, with geometric metrics beside it). Pages where most bound lines disagree are mis-bound even when nearly everything is boxed, which the unmatched-rate outlier report cannot see
- `--review-alignment` is a Flask server — access via `localhost:5000` locally or ngrok/Colab proxy in Colab
- Aligned JSON confidence values: `"line"` (Surya), `"manual"` (user-confirmed via review UI)

## Entry binding (entry → aligned line)

`utils/entry_binding.py` decides which aligned line an extracted entry came from, and is
shared by `extract_entries.py` and `tools/patch_canvas_fragments.py` — they used to keep
separate copies and both copies had the same bug.

The rule that matters: **only identity fields may supply a box.** The old matcher fell
through to every string field over three characters, guarded by a denylist of four field
names. `category` was not on it, and in a Green Book a category value *is* the printed
section heading — 489 of ~900 attributable misplacements came from an entry matching its
own category to the heading line. A denylist cannot govern a vocabulary each collection's
NER prompt invents, so the guard is now an allowlist keyed on field *shape*: `line_text`,
`name`, `subject`, `title`, anything ending `_name`, plus address-like fields.

Three scoring decisions were measured rather than reasoned, and the two intuitive ones
lost — don't re-propose them without re-measuring:

- **Monotonic reading-order constraint** (entries arrive in reading order, so their lines
  should too): much worse, 251 regressions, refused bindings scoring a perfect 1.0. NER
  entry order does not reliably track aligned-line order. Reading order is reported by
  `order_violations()` as a diagnostic and never constrains the match.
- **Recall-weighted scoring** instead of token-set F1: worse on both axes.
- **What works**: F1 at floor 0.34, plus containment (a line carrying tariff notation
  shares every token of the name but scores 0.36), plus a name-only fallback for entries
  whose address wrapped to the next line.

Refusing is a result. An entry with no confident match gets no box rather than a best
guess — a confidently wrong box is the failure this exists to prevent. Refusals land in
`unplaced_entries` in each page's `*_entries.json`; collate them with
`tools/collate_review_queue.py`.

**`tools/patch_canvas_fragments.py` does not follow that rule yet.** A refused entry keeps
whatever `canvas_fragment` it had ("Leave whatever is there"), and no `unplaced_entries` is
written. After a re-align those are stale boxes: 375 on Tovey's, most of them wrong.
`extract_entries.py` resets them to the bare canvas URI. Fix the tool before re-binding
anything on disk: `docs/evidence/2026-12-07-phase0-baseline/brewery-realign/binder_gap.md`.

`tools/audit_entry_bindings.py` measures placement without ground truth and is the
before/after checkpoint for any change to alignment or binding. **Coverage is not
placement** — that distinction cost this project several wrong conclusions; unmatched-rate
cannot see whether a box landed on the right line. The audit has the same blind spot one
level up: it compares an entry with the *Gemini text* bound to its box, so a box that
alignment put on the wrong printed line passes. For a change that moves boxes (line
detector, aligner), judge boxes by what is printed in them:
`docs/evidence/2026-11-17-indra-lines/entry_placement.py`.

**Fixed 2026-11-18 (PR #15):** `identity_tokens()` took the first `*_name` field, and in
Tulsa 1921's street section that is `street_name`, the section heading, so the binder
refused all 21,902 of those entries. `street_name` is now never identity, and a split
`surname` + `given_name` binds by the full name. Re-binding Tulsa is safe again.

Cross-repo handoff for the 2026-09-04 audit and the outstanding policy decision:
`../green-books/docs/alignment-audit-2026-09-04.md`. That file is on green-books branch
`alignment-rebind-csvs`, not on `main`.

## Supported sources

| Source | How to use |
|--------|-----------|
| Library of Congress | Pass any `loc.gov` URL; `--loc-csv` exports metadata |
| Internet Archive | Pass any `archive.org` URL; `--ia-csv` exports metadata |
| Generic IIIF | Pass any IIIF manifest or collection URL directly; `--iiif-csv` exports metadata |
| CONTENTdm | Run `sources/build_contentdm_manifest.py` first to generate a IIIF manifest, then use as generic IIIF |
| Pre-built CSV | Pass a CSV path directly to `--download` |

## Calibrate once, run many

Run `--select-pages` and `--generate-prompts` once per collection type. For additional volumes in the same series, reuse with `--ner-prompt output/{first-slug}/ner_prompt.md`.

## Output schema

Every row in the CSV has a `canvas_fragment` column — a IIIF URI pointing back to the exact page (with `#xywh=` bounding box if alignment was run). The slug is auto-derived from collection metadata; override with `--slug`.

A volume with a `sections.txt` also gets a `volume_section` column: the structural section
each row came from, which drives the explorer's section switch. It is deliberately not
`section`, a name several NER schemas already use for their own field.

After each run, `pipeline_state.json` is written to `output/{slug}/` recording the model used, the stages completed, and the command line behind the most recent write (`last_run_args`). Both `main.py` and the OCR/align/extract leaf scripts write it, so re-running a single stage directly keeps it current. Downstream scripts (`align_ocr.py`, `fix_entries.py`) read it automatically — no `--model` flag needed.

## Library use

`pipeline/api.py` is the curated public surface for notebook/script use (IIIF manifest walking, model/file discovery, `parse_surya`, CSV post-processing, Gemini retry helpers). Anything not re-exported there is internal. Examples: docs/usage-examples.md §9 and `colab/library-cookbook.ipynb`.

## Post-extraction workflow

After `pipeline run` or `pipeline extract`, use:

```bash
pipeline postprocess output/<collection>/   # fix + combine volumes + build explorer
pipeline postprocess output/<vol>/ --no-combine   # single volume, no combine step
```

This runs `fix_entries.py` → `combine_volumes.py` → `explore_entries.py` in sequence.
The model slug is read from `pipeline_state.json` automatically — no `--model` flag needed.

## Analysis scripts (`analysis/`)

These scripts operate on already-extracted CSVs — they do not run pipeline stages (the evaluation harnesses `compare_extraction.py` and `review_entries.py` do call the Gemini API).

| Script | Purpose |
|--------|---------|
| `fix_entries.py` | Normalize, deduplicate, and patch per-volume CSVs. Key flags: `--all` (all volumes in collection), `--infer-categories` (keyword-based category assignment). Model is auto-detected from `pipeline_state.json`. |
| `combine_volumes.py` | Merge fixed per-volume CSVs into one combined CSV with `volume_title`, `volume_year` columns added from each `manifest.json`. |
| `compare_extraction.py` | Compare text-only vs multimodal NER extraction quality. |
| `visualize_entries.py` | Draw entry bounding boxes colored by category. |
| `review_entries.py` | Send extracted CSV to Gemini for systematic data-quality review. |
| `check_manifest_staleness.py` | Compare cached `manifest.json` against live IIIF manifests to detect canvas-count drift after collection updates. |

### Which collections count as evaluation data

`output/` holds production volumes beside source probes, five-page evidence
slices, backup directories and one-off genre experiments — 186 directories, 54 of
them production. Cross-collection analysis must not average them together: a
table in this repo once reported `_ocr_backups` (6,862 aligned files, zero
images) as a collection, and an alignment threshold was argued for partly on the
copyright ledgers, which are a pipeline test.

`utils/collections.py` resolves this from two files, split on whether a rule is
true for anyone or only for one working copy:

- **`analysis/collection_registry.txt`** (tracked) — rules whose directories the
  pipeline itself creates: `ia_*`/`nypl_*`/`loc_*` from `sources/`, `harvest_*`
  from the evidence harness, `_*` from backup tooling. These fire in a fresh
  clone.
- **`analysis/collection_registry.local.txt`** (gitignored, see the `.example`)
  — judgements about your own material: which volumes were manuscript tests,
  which genres you tried once. A local `include` overrides a shared `exclude`.

**Unregistered collections are kept.** Production is the norm and a new volume
must not vanish from an evaluation because nobody registered it; the tools print
what they excluded so the opposite mistake stays visible. `report_cost.py` and
`analyze_retry_ladder.py` take `--all-collections` to opt back in, and a path
naming one volume directly is always honoured.

The same split is the general rule for anything in this repo: **if a collection
name appears in the code, it is local; if the collection is an argument, it can
be shared.** That is also the test for when a script graduates from
`collections/` to `tools/`.

### Collection-specific scripts (`collections/` — local-only, not tracked in this repo)

Collection-specific scripts live under `collections/`, which is **gitignored** (a fresh clone will not have it):

- **`collections/greenbook/`** — Green Book explorer, visualization, geographic drift detection, and `model_eval.py` (NER quality metrics across models; depends on pandas + `detect_geographic_drift.py`, both local-only). Working notes and design docs in `collections/greenbook/docs/`.
- **`collections/tulsa/`** — Tulsa 1921 City Directory research: NYTimes comparison, Greenwood district geocoding and spatial analysis.

To extend for a new collection type, follow the pattern in `collections/greenbook/README.md`.

### Category inference (`fix_entries.py --infer-categories`)

Applies deterministic keyword rules (`_INFER_RULES`, ~line 292) to entries with ambiguous or empty categories. Only rewrites entries whose category is `""`, `"General"`, or `"Hotels - Motels - Tourist Homes - Restaurants"`. Does not force-assign a default for non-matching entries.

```bash
python analysis/fix_entries.py --all --infer-categories
```

## Repair tools (`tools/`)

One-off repair and triage utilities (not pipeline stages): `rescale_canvas_fragments.py`, `patch_canvas_fragments.py`, `review_ocr.py`, `slice_manifest.py`. See `tools/README.md`.

`slice_manifest.py` is the answer to "I only want one section of an 890-page volume": it writes a synthetic `output/{slug}/manifest.json` containing just the canvases you select, which `main.py` accepts directly as a source (local `.json` paths route to `download_images.py --manifest`). Because that path is also the downstream `manifest.json` lookup used by `extract_entries.py` and `explore_entries.py`, one file serves as source, download cache, and canvas-URI reference. Select by position (`--from`/`--to`) or canvas-URI substring (`--from-id`/`--to-id`); `--list` dumps every canvas with its id and label.

## Flask dashboard

`app.py` provides a local web UI for running pipeline stages without the CLI. Launch with:

```bash
python app.py
```

Accessible at `http://localhost:5001`. Stages are grouped by subcommand (ingest, calibrate, ocr, extract) and show completion status based on output files present.

## Companion repo: green-books

Published data and explorer UI live at `hadro.github.io/green-books` (repo: `github.com/hadro/green-books`). The pipeline produces CSVs and IIIF manifests; green-books consumes them. Key handoff artifacts: `green_book_entries_all.csv`, `image_to_volume.json`, per-volume `manifest.json` files under `manifests/`.

## Colab

For Surya OCR and alignment review on GPU: `colab/ocr-align-review.ipynb`
