# Design review: directory-pipeline, and a model-agnostic successor

**Created 2026-12-09.** Made from eleven code-reading lanes whose findings were each attacked by a separate refuting verifier, six fact-checked web research briefs, three strategic critics, a three-proposal design panel and a judge. This is a review, not a plan of record. Nothing in it is implemented. The main session re-checked the load-bearing code claims (the NW tie-break, the annotation-path bug, the explorer re-binder, the quarantine counts, the budget figures, the Tulsa omission) against the code and data. All access was read-only. No pipeline stage, test suite or paid API was run. Code is cited as `path:line` against the `claude/column-separation-roadmap` checkout of 2026-12-09. External sources are numbered and listed at the end.

The owner's goal, verbatim: "My goal is to have a modular set of scripts and tools that are useful to anyone interested in extracting structured data from things like city directories and other regular entry-like historical texts. Eventually, I want it to be totally agnostic of any particular model, and not dependent on Gemini for OCR or any other specific model for that matter. I want to keep the idea of having a two-pass OCR strategy to guard against hallucinations, but otherwise I am not married to any specific approach."

## 1. Bottom line

- **The two-pass bet is sound, but its value as a guard is unused.** Surya reads every page independently of Gemini, and its text is on disk (`pipeline/run_surya_ocr.py:225-229`). The aligner uses that text only to pair lines, then discards it (`pipeline/align_ocr.py:1167-1176`). No line, page or row records whether the two readings agreed.
- **Today the second pass supplies boxes. It does not check text.** Substituted or invented lines get boxes, because Needleman-Wunsch pairs by count and an empty detector box ties with two gaps, with the tie going to the pair (`align_ocr.py:130,596,629-634`). Printed lines the transcript dropped are thrown away (`:1161-1162`). Unboxed transcript lines over 8 characters go to NER (`pipeline/extract_entries.py:441-451`).
- **The omissions are real.** On one Tulsa 1921 page, Surya read "Noble Patrick (c), porter, rms 307 N" at confidence 0.997. The line is in neither the Gemini transcript nor the published CSV. In this volume "(c)" marks a Black resident (`output/tulsa_1921/ner_prompt.md`, `race_designation`), the population the Greenwood work exists to find, so an omission here is not a neutral error. One spread proves it happens; it is not a rate.
- **The default path has no second pass.** `pipeline run` runs download, Gemini OCR, NER and explore only (`main.py:1012-1013`). Surya and alignment are opt-in and need a GPU.
- **Gemini is in the data contract, not only the API calls.** The key `gemini_text` appears on 32 lines in 12 modules of `pipeline/`, `utils/`, `tools/` and `analysis/` (61 counting `tests/`). Nine filename patterns in seven files require a `gemini` prefix. `google-genai` is a core dependency (`pyproject.toml:13`). The one non-Gemini OCR backend built so far (Chandra, unmerged) had to import private helpers from the Gemini stage.
- **A silent bug ships today.** Entry-level IIIF annotations are not written whenever the NER model differs from the OCR model (`pipeline/iiif/export_annotations.py:124,149`).
- **The explorer re-boxes entries the binder refused**, matching on every non-ID field including `category` (`pipeline/explore_entries.py:421-470,745`). The repo measured that rule and rejected it.
- **Recommendation: verification first, in this repo.** Add a model-free verifier that records agreement, support and omission per line. Run it in shadow over files already on disk, and let its measured rates decide how much contract and packaging work follows. The judge scored this 39 of 45, against 37 each for evolving in place and for a new toolkit.
- **Bank the cheap wins this week:** T1 and T2 as pull requests, one filename module, the annotation fix, the explorer re-binder off by default, the placement judge moved into `tools/`, and a local re-bind on today's `main` (worth 26,686 budget entries per Phase 0).
- **Column roadmap:** continue the Phase 0 instruments, Phase 1 (`join_rows`) and gutter-hoist option A. Rewrite Phase 2 as a detector protocol. Pause E1, E3–E7 and the Phase 5 Gemini pilots, which tune `plan_columns()` on Surya 0.19 after Surya dropped line detection upstream.
- **Evaluation is the binding constraint.** The best placement judge only finds `_gemini*` transcripts and needs an Indra mirror. This repo has no field-level gold. The only hand gold is 39 unpublished, Surya-seeded New York pages.
- **Unmeasured:** how often hallucination and omission occur in production, and whether any CPU line detector reads dense columns well enough to verify them. The first milestone measures both before anything is built on them.

## 2. What the pipeline is, as built

Stages are leaf scripts run as subprocesses. They talk only through files beside each page image. The producing model is encoded in each filename. Page identity is a filename stem plus a cached IIIF `manifest.json`. Resume is by existence: a stage skips any page whose output exists (`pipeline/run_gemini_ocr.py:427`, `pipeline/align_ocr.py:1449`).

| Stage | Artifact | Depends on | How model-specific |
|---|---|---|---|
| Download (`pipeline/download_images.py`) | `NNNN_<image_id>.jpg`, `manifest.json` | IIIF manifest with an Image Service (`utils/iiif_utils.py:219`) | Model-free but IIIF-only. No folder, PDF or TIFF ingest. |
| Spread split (`pipeline/split_spreads.py`) | `_left`/`_right.jpg`, `_split.json` | images | Model-free. Halves known by filename suffix. |
| Blank gate (`utils/image_utils.py:38`) | none; a skip writes nothing | pixels | Model-free, but called only inside Gemini OCR (`run_gemini_ocr.py:455`). |
| Calibrate (`select_pages.py`, `generate_prompt.py`) | `ocr_prompt.md`, `ner_prompt.md` | Gemini | Gemini-only, and optional: a hand-written prompt works. |
| Geometry pass (`run_surya_ocr.py`) | `*_surya.json`: `lines[{bbox, text, confidence}]` | Surya `<0.20`, Python `<3.14`, GPU or Apple silicon | Surya by name and shape. No detector field. Indra plugs in only through a mirror directory. |
| Text pass (`run_gemini_ocr.py`, 975 lines) | `*_{slug}.txt` | `google.genai`, retry ladder | Hard-wired to Gemini response objects. Its quality detectors are provider-free. |
| Fusion (`align_ocr.py`, 1,768 lines) | `*_{slug}_aligned.json`: `lines[{bbox, canvas_fragment, gemini_text, surya_confidence}]`, `unmatched_gemini[]` | both passes, manifest, live `info.json` fetch (`:107-123`) | Algorithm model-free. Contract vendor-named. About 30 constants tuned on Gemini and Surya 0.19. Parses the OCR prompt's advertisement delimiters (`:1493-1504`). |
| NER (`extract_entries.py`) | `*_{ner}_entries.json`, `entries_{ner}.csv` | aligned text or raw `.txt`, `ner_prompt.md`, prior context | Gemini client called directly. Schema exists only as prompt prose. |
| Binding (`utils/entry_binding.py`) | `canvas_fragment`, `unplaced_entries` | entries, aligned `gemini_text` | Model-free. Field roles guessed from field names. |
| Post-process (`fix_entries`, `combine_volumes`, `explore_entries`) | fixed and combined CSVs, explorer | CSVs | Model-free. Green Book tables hard-coded. Explorer re-binds refused entries. |
| Export (`export_alto.py`, `pipeline/iiif/`) | ALTO, Web Annotation | aligned and entries files | Reads `gemini_text`. ALTO has one TextBlock per page. |
| Review (`review_alignment.py`) | edits aligned JSON in place | Surya, loaded at startup | Surya-specific. |
| State (`pipeline/state.py`) | `pipeline_state.json` | all stages | One `ocr_model`, one `ner_model` per directory. Cost keyed on Gemini usage fields. |

Several parts are strong and should survive any redesign: IIIF v2/v3 normalisation behind one dict contract; `canvas_fragment` as a real media-fragment back-link; a pure, tested binder that treats refusal as a result and documents its rejected alternatives (CLAUDE.md §Entry binding); provider-free degenerate-output detectors with measured thresholds and false-positive tests (`docs/evidence/2026-09-02-ocr-token-burn/`); a stage registry with exact-argv tests; cost reporting that says "unpriced" rather than guessing (`utils/models.py:117-129`); and an evidence culture that caught its own harness artifact (2026-09-04 erratum) and re-ranked its own plan (Phase 0).

## 3. The two-pass guard under attack

### 3.1 Steelman

On historical directories, a VLM reading the whole page is much more accurate than a line recogniser. Greif et al. measured Gemini 2.0 Flash at 1.27% CER on German directories, against 3.67% for Transkribus Print M1 and 30.2% for Tesseract [21]. The VLMs that emit boxes do so at block level, not printed-line level [11][12][14]. So pairing the best text source with a separate line detector is the right decomposition, and the only one that gives every entry a `#xywh` link. The fusion calls no models. The second reading comes from a different model family, so its errors are plausibly less correlated with the VLM's language-prior errors (unmeasured).

Several choices are defensible recall trade-offs. Keeping unboxed text protects real entries Surya under-segmented. Pairing low-similarity lines protects text Surya misread; Surya is the noisier reader ("Lldg" for "bldg" on the sampled Tulsa page). The blank gate (`run_gemini_ocr.py:444-456`) stops the worst invention. Every input a guard needs already exists: Surya's text, the per-pair similarity computed inside NW (`align_ocr.py:1136-1140`), and a no-gold agreement tool (`tools/compare_alignments.py`).

### 3.2 What the guard does today

| Guard | Catches | Where | Limit |
|---|---|---|---|
| Blank gate | invented text on blank pages | `run_gemini_ocr.py:444-456` | Gemini path only. A skip leaves no record. |
| Degenerate-output detectors | loops, runaway leaders | `run_gemini_ocr.py:260` | Not fluent invention. |
| NW pairing | surplus transcript lines, as `unmatched_gemini` | `align_ocr.py:1182-1187` | Count mismatch only. The lines still reach NER. |
| Sparse-page guard | near-empty pages | `extract_entries.py:824-834` | Fires only below 3 lines and 100 characters. |
| Binder refusal | entries that disagree with the transcript | `utils/entry_binding.py:267` | Compares with the same transcript NER read. |
| `flag_hallucinated`, `flag_unanchored` | repeated proprietors; unplaced rows with no address | `analysis/fix_entries.py:613-625,886-899` | Green Book field names. |
| `tools/compare_alignments.py` | Gemini text vs Surya text at each box | offline | Diagnostic; its docstring calls it "partly circular" and "blind to swaps". |

### 3.3 What it does not guarantee

The two-pass critic measured these; the judge and this review checked the code paths.

- **Substitutions and inventions get boxes.** With `_NW_GAP = -40`, any non-empty pair beats two gaps. Empty-versus-text scores -80, exactly two gaps, and `max()` keeps the first key, `D`, so the tie becomes a pair (`align_ocr.py:596,629-634`). The comment at `:596` says this will "strongly prefer gapping"; at gap -40 it does not. In synthetic runs, "Snowden Patrick clk 38 Elm" for "Snow Peter clk 3 Elm" was boxed with no signal. The 53 quarantined aligned files of known-invented blank pages hold 147 boxed invented lines, many on boxes where the detector read nothing (`output/_quarantine/hallucinated-blank-pages-2026-10-17/`). (The 53 alignment JSONs were built from the 44 pages' text; 11 pages had two. CLAUDE.md's 50 is the number of those files inside the 2026-09-04 backup archive, which a plain restore puts back. Source: the quarantine folder's README.)
- **Omissions are discarded.** A detector line with no partner hits a bare `continue` (`:1161-1162`). The critic found a second Tulsa case, "Norris Agnas A (Elisia)", on the facing page. A rule (unpaired, confidence ≥0.9, ≥4 tokens, under 34% bigram support in the transcript) flagged exactly these two of about 362 lines on the spread. "Unpaired" alone is not a signal: ad art, running heads and wrap fragments are unpaired too.
- **Unsupported text drives extraction.** NER gets every boxed line plus every unmatched line over 8 characters, with no status (`extract_entries.py:441-451`). The quarantined pages carried 58,960 unmatched lines, and 47 invented rows reached the 1963–64 text-only experiment CSV (quarantine README).
- **Whole-line similarity misses the errors that matter.** `_text_sim` is a `difflib` ratio over the whole line. "1408"→"1048" and "Norris"→"Morris" both score 96, above the 0.92 anchor threshold (`align_ocr.py:158-160`), so a corrupted line can become an anchor. This matches the research: named-entity errors barely move CER [15], and VLM errors stay fluent [16].
- **The diagnostics point the wrong way.** `_report_unmatched_outliers` tells the user to re-run Surya (`align_ocr.py:985-1005`), even for a wholly invented page. `needs_review` keys on Surya's own confidence. OCR model selection, `_aligned_slug_coverage`, scores `lines × (lines / (lines + unmatched))` (`extract_entries.py:142-163`), which rewards fluent substitution.

### 3.4 Verdict

The bet is right and the work to make it a guard is undone. What is missing is a verifier stage with a written, measurable contract, not a different fusion algorithm. The second reading is independent enough to verify against if the test has two tiers and is asymmetric.

Two tiers, because invention and misplacement are different questions. On the sampled pages, page-level token support was 0.0 on five quarantined invented pages and 1.0 on two Tulsa pages. A Green Book map page scored 1.0 on page support but 0.10 on agreement at its assigned boxes: real text, wrong boxes. Asymmetric, because Surya reads worse than Gemini: disagreement should flag or trigger a third reading, never override the transcript. Independence fails when the second engine is box-only, shares the first engine's family, was fed its output, or has had its pieces merged by `join_rows`; the verifier must read the original pieces.

### 3.5 Proposed contract

Engine A produces the transcript. Engine B produces line boxes with its own text, is from a different model family, and is not fed A's output. A lines are `supported`, `misplaced`, `unchecked` or `unsupported`. B lines are `covered`, `omitted` or `noise`. A page is `reject` when median support is below 0.5. The judge chose `supported` over the proposals' `verified`: agreement is measured after NW has maximised it, so it is an upper bound and cannot certify text.

- **G1 Conservation.** Every A line and every text-bearing B line gets exactly one status.
- **G2 A box means support.** No published box sits on an `unsupported` line.
- **G3 Invention.** All 44 quarantined pages are rejected with the blank gate off, and ≥95% of invented lines are `unsupported`. The fixture is 44 pages: their 44 OCR texts and the 53 alignment JSONs built from them (§3.3).
- **G4 Omission.** ≥90% of synthetic deletions appear as `omitted`, at ≥80% precision.
- **G5 Substitution.** ≥90% of synthetic digit and one-letter name swaps are flagged, with false flags ≤2% of numeric tokens on clean pages (1.7% on the sampled Tulsa spread).
- **G6 Loud degradation.** Every line is `unchecked` if B shares A's family, was fed A's output, has text for under half its boxes, or is absent. The last case covers today's `pipeline run`.
- **G7 Monotone downstream.** No entry has a better status than its lines. Statuses reach the CSV. The combined publication drops `unsupported` rows. Nothing overwrites A; LLM corrections are stored only as suggestions.

Thresholds are calibrated per collection on a fixture and recorded with the engine ids in each output.

## 4. Findings

Only findings that survived verification are listed, and duplicates are merged. Severity: **critical** blocks the stated goal; **major** is a gap with real cost now; **moderate** is real but bounded; **minor** is hygiene. "Partly" means a verifier confirmed the core and corrected a part; corrected severities are used.

### 4.1 The two-pass guard

Evidence is in §3. These merge ocr_text-1, alignment-1, orchestration-1, outputs-1, evaluation-1, siblings-2, plans-1, roadmap-4 and extraction-1 with the two-pass critic.

| Finding | Severity | Status |
|---|---|---|
| The second pass gives boxes, not a verdict. No agreement, support or status is stored or gated on. | critical for the goal; major as a defect | confirmed by one verifier; four downgraded it to major (§9) |
| The NW tie gives empty detector boxes to transcript lines; substitutions and inventions get boxes. | major | critic; code confirmed by the judge and this review |
| Unpaired detector lines are discarded; real entries are missing from the Tulsa CSV. | major | critic; Tulsa example re-checked here |
| Unboxed and invented text reaches NER; the binder checks entries against the same transcript. | major | partly: refusals are persisted, but not as a hallucination signal |
| Whole-line similarity misses digit and one-letter swaps; swapped lines can become anchors. | major | critic, synthetic tests |
| Outlier advice and OCR model selection treat the transcript as ground truth. | moderate | critic |
| The default `pipeline run` has no second pass. | critical for the goal | fitness critic; `main.py:1012-1013` confirmed |
| No written guard contract and no field for it; the aligner docstring calls the text "corrected" (`align_ocr.py:2-6`). | minor | confirmed (alignment-5) |

### 4.2 Model coupling and contracts

**No backend seam; the only second OCR backend copied the Gemini stage.** Critical for the goal (ocr_text-4 confirmed, plans-3 partly). Critical is for the owner's goal, not for a defect that breaks anything today. `run_gemini_ocr.py` imports `google.genai` at module top (`:31,35`), and the ladder reads Gemini objects directly (`finish_reason`, `prompt_feedback`, `RECITATION`, `:484-519`). On `origin/claude/local-ocr-city-directories-ey5741`, `pipeline/run_local_ocr.py:56-68` imports private helpers from that module, so the free local backend cannot import without the Gemini SDK. The branch widens `_TXT_RX` to a vendor allowlist (`gemini|chandra|apple`), misses the copies in `extract_entries.py`, and never calls `record_stage`. Meanwhile `docs/plans/huggingface-uv-scripts.md:93,353` says a new backend needs "zero downstream changes". Four plans (HF/uv-scripts, AWS adapter, LiteLLM via lorya, Jev) are unstarted, with no start trigger and no mention of the Chandra branch.

**Filenames carry identity, and their parsers disagree.** Major (ocr_text-5, orchestration-2, plans-2, extraction-2 partly). Nine patterns in seven files require `gemini`: `utils/models.py:145`, `pipeline/extract_entries.py:182,197`, `tools/collate_review_queue.py:39`, `tools/audit_entry_bindings.py:69-70`, `tools/patch_canvas_fragments.py:118`, `tools/review_ocr.py:43`, `pipeline/postprocess.py:39`. `_ALIGNED_RX` (`utils/models.py:141`) truncates any slug containing `_`, which `model_slug()` produces from every `org/model` name. Correction: these are fallbacks; an explicit `--model` or `pipeline_state.json` wins, so the gap falls on fresh or auto-discovered runs. The collate tool returns nothing for a non-Gemini slug, and the patch tool's CSV rebuild silently does nothing.

**The OCR prompt's conventions are parsed in two stages.** Moderate (alignment-3 partly; critic). The `=== ADVERTISEMENT ===` delimiters are a prompt convention. The aligner parses them (`align_ocr.py:1493-1504`), and NER bypasses the aligned JSON to re-read the raw `.txt` whenever they appear (`extract_entries.py:408-430`). The sentinels `[blank]` and `[illegible]` are a documented contract (`prompts/README.md` §Sentinel tokens) consumed in `analysis/fix_entries.py:590`. A different transcriber with different habits breaks advertisement handling silently: the pages lose their record boundaries and nothing reports it.

**Live bug: entry annotations vanish when NER and OCR models differ.** Major (critic; confirmed here). `export_annotations.py` builds the entries sidecar path from the aligned stem, which carries the OCR slug (`:124,149`). `extract_entries.py:799-803` writes it under the NER slug. It works only because both defaults are `gemini-3.1-flash-lite`.

**The aligned JSON is vendor-named, unversioned, id-less, and drops the second reading.** Major (outputs-2, siblings-1 partly; critic). There is no `schema_version`; a sampled production file lacks `manual_lines_preserved`, which today's writer emits. The binder computes `Binding.line_index` but persists only the fragment string (`extract_entries.py:900-903`), so tools join entries to lines by string equality, which breaks on any re-align. Every model swap changes what `gemini_text` means, and nothing in the file says so.

**The geometry contract is implicit and Surya-shaped.** Major (geometry-1/2/3 partly; geometry-4 and alignment-2 confirmed). NW and the anchors need detector text (`align_ocr.py:1129,1210`); a box-only detector's lines end up unmatched, visibly rather than silently. The 0.35 floor (`:170`) is on Surya's scale and can be overridden per run, not per detector. `*_surya.json` records no detector, version or threshold; Indra writes a `detector` object and a run log that nothing reads. Surya is imported in the runner (`run_surya_ocr.py:95-98`), `surya_detect.py` and the review UI, which loads it at startup (`review_alignment.py:81-90,480`). Upstream, Surya 2.5 replaced line detection with a block-level VLM [41].

**The entry schema lives in prose; three components guess field roles.** Major (siblings-5 partly; critic). The binder uses a name-shape allowlist plus a 30-entry `NEVER_IDENTITY` denylist that grew one incident at a time (`utils/entry_binding.py:69-104`). `pipeline/iiif/label_utils.py:17-56` parses `ner_prompt.md` and treats any field containing "name" as a name, so `street_name`, removed from identity by PR #15, is still a name for labels. `extract_entries._flag_suspicious` (`:580-642`) and `fix_entries._OWNER_FIELDS` (`:604-609`) hard-code Green Book fields. Schema-driven local extractors need the schema as data [29][30].

**The explorer re-binds what the binder refused.** Major (critic; consistent with the outputs-4 verifier). `_enrich_rows_with_annotations` (`pipeline/explore_entries.py:421-470`, applied at `:745`) runs on every row without `#xywh`, tokenises all non-ID fields including `category`, and accepts any annotation sharing two tokens. Its index (`:397-417`) gathers annotations from every model slug on disk, including `*_box_annotations.json`. CLAUDE.md records that category-to-heading matching caused 489 of about 900 misplacements. The audit tool cannot see this; it audits the CSV.

**Quality logic is generic but trapped in the Gemini module.** Moderate (ocr_text-3, ocr_text-6, siblings-3, plans-4 partly). `_output_issue`, `best()` and `_retry_cap` are pure text functions (`run_gemini_ocr.py:225-340`), reachable only through a module that imports genai. `_retry_cap` sizes later rungs from the best candidate, with a 2,048-token floor; after a low-distinct `block_loop`, a dense page over about 150 lines can be cut short. Truncation is checked only on the first call (`:517-519`), so a truncated retry can win `best()` and be written as `ok`. The floor is deliberate and pinned by `tests/test_cost_accounting.py`; the gap is that retry truncation is never recorded. Ladder constants (temperatures 0.1/0.3/0.7, 13 tokens per line, the 24,576 cap) were tuned only on Gemini.

### 4.3 Page identity and ingest

**Two numbering schemes disagree; the no-alignment fallback gives wrong canvas links.** Major (ingest-1 confirmed). `iter_canvases` numbers only canvases with an image service (`utils/iiif_utils.py:219`). The fallback in `extract_entries` maps pages by counting `.txt` prefixes (`:1130-1146`), so a blank-skipped page shifts every later page onto the wrong canvas. `_load_canvas_uris` indexes all raw canvases (`:205-222`). Whether this reached published data was not checked.

**Ingest is IIIF-only, JPEG-only, ordered by an `NNNN_` prefix.** Moderate (ingest-2 partly). A missing manifest degrades gracefully. `docs/plans/release-0.3.md` already sketches a 0.4 PDF source writing a synthetic manifest, as `tools/slice_manifest.py` does.

**Alignment's coordinate space depends on the network.** Moderate (ingest-3 partly). `_get_natural_dims` fetches `info.json` (`align_ocr.py:82-123`), falls back to canvas or downloaded dims, and records `coords_from_fallback`. Downloaded dims come from the Surya JSON, and canvas dims are stored per page; the dossier was wrong on both. The split-offset and `info.json` logic is duplicated in `review_alignment.py:96,331-363`.

**Split halves and blank skips are conventions, not records.** Minor (ingest-4 partly, ingest-5 confirmed, geometry-6 partly). A half is known only by its suffix, and "prefer halves" is copied in about six places. A blank skip is counted in the run summary (`run_gemini_ocr.py:861,920,939`) but persisted nowhere.

### 4.4 Extraction, binding and outputs

**NER input order depends on alignment.** Moderate (extraction-4 partly). Unmatched lines are appended at the end (`extract_entries.py:441-451`); raw in-order text is used only on pages with advertisement delimiters (`:409-438`). The docstring admits order is lost and kept the change narrow because raw and aligned text differ on 72% of pages. Nothing shows raw text gives better entries.

**Context back-fill has no provenance.** Minor to moderate (extraction-3 partly). In the aligned path, any truthy prior-page key an entry lacks is copied into it unmarked (`:864-869`), and stale headings carry past a failed page. Page-level `prior_context` is saved, so a later join could reconstruct it.

**Entries carry no line ids.** Moderate (extraction-5 partly). The binder reconstructs the line afterwards: greedy, one entry per line, token F1 at floor 0.34. The roadmap plans LMDX-style citation as P4 [31]. Phase 0 shows most box error is stale boxes and alignment, not the binder.

**Placement, support and model are not in the CSV.** Moderate (outputs-4 partly). A refused entry gets a bare canvas URI. `fix_entries` flags only rows that are both unplaced and address-less (`:886-899`); `combine_volumes` drops bare-canvas rows uncounted (`:285-291`). No bind score, confidence or model reaches a row.

**Collection logic is hard-coded into generic post-processing.** Moderate (outputs-3 partly). `combine_volumes.py:64,121,248` hard-codes Green Book and Travelguide columns and UUID overrides and drops unknown columns. `find_hallucinated_pages` reads proprietor fields only. `combine` is optional, and `flag_unanchored` is schema-independent.

**Interchange is thin, and corrections overwrite.** Minor (outputs-5 confirmed). ALTO has one TextBlock per page (`export_alto.py:139`), no WC, and the model name in `softwareVersion` (`:126`); the column plan is dropped. Annotations have no `generator` and positional ids. The review UI and patch tool rewrite JSON in place, which OCR-D forbids for inputs [1].

**Out of scope for this review: geocoding and the explorer's row cap.** Both limit "useful to anyone" but were not reviewed in depth. `pipeline/geo/geocode_entries.py:135` hard-codes the Nominatim user agent `greenbook-geocode/1.0`. The explorer's 2,000-row cap is real but visible, with a "Showing first 2,000 of N entries" row (outputs-6 partly); `docs/plans/explorer-improvements.md` plans virtualisation.

### 4.5 Provenance, state and cost

**Escalated text is saved under the primary model's slug.** Moderate (ocr_text-2 partly). The path is built from the primary model (`run_gemini_ocr.py:426`), escalated text is written there when it wins (`:600-618`), and only `args.model` is recorded (`:960-961`).

**Existence counts as done, with no input record.** Moderate (orchestration-3 partly). A changed prompt, detector or aligner leaves old outputs that look current. A model swap is the exception, since the slug is in the filename. Phase 0's gap between 18.7% on disk and 10.9% on `main` is the cost of boxes that predate today's aligner.

**State holds one model per role.** Minor to moderate (orchestration-4, orchestration-6 partly). `main.py:1278-1282` records `ocr_model` only for a stage named `gemini_ocr` and sets `ner_model` from `--ocr-model`. State is a read-merge-write with no lock (`pipeline/state.py:90-104`), which is hygiene, not a shown race. Cost is keyed `model|tier|reason` on Gemini `usage_metadata` (`utils/gemini.py:150-172`); a model missing from `MODEL_RATES` is reported as unpriced (`utils/models.py:117-125`, `tools/report_cost.py:103`).

### 4.6 Evaluation

**The best placement judge is not a tool and only sees Gemini transcripts.** Major (evaluation-3 confirmed; critic). `docs/evidence/2026-11-17-indra-lines/entry_placement.py` and `docs/evidence/2026-12-07-phase0-baseline/budget/error_budget.py` find pages through `pick_gemini`, which globs `_gemini*.txt` (`common.py:44-52`); neither has an OCR-model flag. The budget requires `--mirror-root` (`error_budget.py:482`) and defaults to local CSVs under `output/_phase0` (`:491-495`). The uncommitted T2 worktree edits `common.py`, so these dated snapshots are live code. CLAUDE.md names `tools/audit_entry_bindings.py` as the checkpoint, and it cannot see wrong-line alignment.

**No field-level gold; the hand gold is narrow.** Major for the goal (evaluation-2, evaluation-4, roadmap-3 partly). The budget scores whether identity words are printed in the box; a right box with a wrong field counts as good. `analysis/compare_extraction.py` reports counts and null rates, not accuracy, and imports genai (`:32-36`). The gold panel is 39 New York pages, left columns only, 80% Surya-seeded, unpublished, in a sibling repo. The no-gold proxies are independent of Surya's frame but uncalibrated outside New York. Q2's labelling hour targets gutters, not fields.

**Evidence and decision state are local.** Minor (roadmap-5, evaluation-5, plans-6 partly). The resume handoff is gitignored; T1 and T2 are uncommitted; census CSVs and mirrors exist on one machine. The 22.1% Tulsa figure has no committed run, though the budget README reconciles it with the reproducible 15.8% on a different denominator. The only committed fixture covers the gutter hoist.

**The model-agnostic bench sits in a sibling repo.** Minor (evaluation-6 partly). `historical-ocr-eval` already runs this pipeline's aligner on any engine's boxes and calls that its adoption gate. This repo has no acceptance checklist pointing to it.

### 4.7 Packaging, documentation and siblings

**An outsider's first hour fails in small ways.** Major in combination (orchestration-5 confirmed; critic). The wheel packages only `cli`, `pipeline`, `sources`, `utils`, `analysis` (`pyproject.toml:38`), while `cli/main.py:34` points at repo-root `main.py` and prompts are read relative to the repo, so a non-editable install cannot run `pipeline`. `pipeline/api.py:77-88` exports the Gemini client as public API. The README says Python 3.11+ (`README.md:17`), but the `gpu` extra excludes 3.14 (`pyproject.toml:74`) and `.python-version` is untracked, so a fresh machine can silently get no Surya. No demo runs without a key.

**Documentation has drifted.** Minor (plans-5, alignment-5 confirmed; outputs-6, extraction-6 partly). `docs/key-design-decisions.md` describes a replaced binder and column method. CLAUDE.md is the real architecture doc and opens with nine plan and experiment sections before Setup. AGENTS.md says to stay identical to CLAUDE.md but lacks the roadmap section. `docs/README.md` lists the Indra harness as "not run yet". Retired `gemini-2.0-flash` appears in examples (`export_alto.py:31`, `align_ocr.py:44-46`).

**Siblings are coupled by hand and mostly unlicensed.** Moderate (siblings-4, siblings-6 partly). Of five repos only this one has a LICENSE. `business-directory-extraction` ports code as pinned copies of `d0f4457`. The "hard-coded venv" in `city-directory-extraction/data_prep/sample_volumes.py:184-185` is generated worklist text, not a runtime dependency.

### 4.8 The column-separation roadmap

**The largest model-independent win comes last.** Moderate (roadmap-1 partly). Re-align and re-bind on today's `main` is worth 26,686 budget entries, more than Phase 1 (+4,439) and Phase 2 (+9,445) combined, yet sits in Phase 6. "Publish once" is a defensible reason to delay publishing; it is not a reason to delay a local baseline.

**Phases 3–4 tune code tied to one detector.** Moderate per the verifier, major per the fitness critic. E1 and E3–E7 act on `plan_columns()` branches computed from Surya boxes, and the roadmap concedes the census must be re-run for any collection moved to the cascade (§6). Their gains are overlapping upper bounds on the 6.5% residue left after cascade plus join (budget README). E3 also breaks the plan's own "no GPU" promise. Gutter-hoist option A is the exception: a designed bug fix of about 450 lines.

**Phase 2 promotes one detector instead of defining a seam.** Major (critic). It moves `tools/indra_lines.py` into a stage, making OpenRAIL-M weights a production dependency with Q3 open [42]. Per-collection choice is the right mechanism; it belongs behind an interface the budget scores.

**Phase 5 pilots are Gemini-only.** Minor (roadmap-6 partly). They are last and gated on Q1. P2 (tiles) and P4 (line ids) transfer to other backends.

## 5. How the field does it

**Stage contracts.** OCR-D, the closest GLAM precedent, is file-based: a declarative `ocrd-tool.json` per processor and a uniform CLI (`-I`, `-O`, `-g` pages, `-p`/`-P`, `--overwrite`) [1][2]. Input groups "must not be modified", and each step is a METS agent [3]. PAGE keeps alternative readings as `TextEquiv` ranked by `index` with `conf` [4]. ALTO 4.x links `processingStep` through `PROCESSINGREFS` and carries named entities through `TAGREFS` [5]. hOCR requires `ocr-system` metadata [6]. eScriptorium keeps named transcription versions [8]. Docling has a versioned typed document but provenance of only `page_no`, `bbox` and `charspan` [7]. None has an entry level, so the entry layer must be defined here and exported through standard carriers. Web Annotation has a `Software` generator but no confidence property in the part read [9]. IIIF Content Search 2.0 returns highlights by `TextQuoteSelector` [10].

**Grounded VLM OCR and hallucination.** dots.mocr, Chandra 2 and MinerU2.5-Pro return block-level boxes [11][12][14]. Gemini `box_2d` is `[ymin,xmin,ymax,xmax]` on 0–1000 with no published text-localisation accuracy [13]. On Uruguayan microfilm, VLMs beat traditional OCR on CER yet make fluent substitutions, and named-entity errors barely move CER [15]. On Greek editions, VLM errors stay fluent, decode-time fixes fail, and LLM post-correction only repairs after the fact [16]. Consensus Entropy, training-free agreement across VLMs, reports +42.1% F1 over VLM-as-judge [17]. No published paper formalises transcript-to-detector alignment as a guard; this repo's design is under-documented, not contradicted.

**Directory projects.** SoDUCo's Paris gold has 8,765 entries from 78 pages of 18 directories, projected onto three OCR engines, CC BY 4.0 [18]; a flat CamemBERT baseline loses about 2 F1 on OCR text, worst on numbers [19]. directoreadr was rule-based: 94.4% of 2,582 pages ran untouched and failures went to manual chopping [20]. Greif et al. found text-then-NER beats image-to-CSV, with sub-heading layouts the main failure [21]. A zoom-and-verify agent loop cost 1.97–9.35 times a single call and was significant in only 2 of 12 comparisons, both where the single call clearly failed [22]. On the American Medical Directory, a rule parser recovered about 97% of records and reconciling it with an LLM reached about 98% [23]. Almost nobody scores placement, and no published ditto method was found; both are from a limited survey.

**Backends and structured output.** An OpenAI-compatible client against any `base_url` reaches vLLM, Ollama and hosted APIs. LiteLLM adds `json_schema` across providers but not every model honours it natively [25]; its batch support covers Vertex, not the direct Gemini API, and batch cost tracking is Enterprise-only [24]. Ollama vision models accept a schema [26]. Anthropic's SDK and Gemini strip length constraints [27][28], so schemas should stay in the common subset with client-side validation. NuExtract3 (4B, Apache-2.0) scores 0.651 on NuMind's own benchmark but 37.8 on olmOCR "Old Scans" [29]. GLiNER2 runs on CPU with field specs [30]. LMDX discards values that are not substrings of their cited line, and localises reliably only at line level [31]. Constrained decoding raised small-model schema validity to 100% without closing the semantic gap [32].

**Orchestration and publication.** PEP 723 metadata plus `uv run` makes each backend one self-contained script [33][34]. DVC adds content-hash reruns over existing CLIs [35]. Frictionless `datapackage.json` requires only `resources`, with `sources` for attribution [36]; v2 was released 2024-06-26 [37]. A Process Run Crate can be generated later from a run log [38]. Dagster, OpenLineage and a database are not needed for per-record provenance.

**Models and licences.** Surya 2.5 has no line detector [41]. Indra is CPU/ONNX, returns Surya-shaped lines, and has modified OpenRAIL-M weights: free under $5M funding or revenue, no competing with Datalab [42]. Chandra's threshold is $2M [12]. kraken 7.2 (2026-11-20) is Apache-2.0, retrained BLLA on 11,200 pages and added entry-point plugins [43]. PaddleOCR PP-OCRv6 is Apache-2.0 on ONNX or OpenVINO [44]. DocLayout-YOLO is AGPL-3.0 [45]. CHURRO weights are research-licensed [39]. OmniDocBench is saturated near 97 and research-only [40].

| Borrow | Avoid |
|---|---|
| OCR-D's descriptor, uniform flags, "never modify inputs" | METS as the mandatory index |
| PAGE-style alternatives with `conf`, as named layers | Any interchange standard as the internal model |
| Per-step provenance (ALTO `processingStep`, W3C `generator`) | A VLM's own boxes as verification |
| Third-engine re-reads or consensus, on flagged lines only | Agent loops or N-way consensus by default |
| A rule parser beside the LLM extractor, reconciled | LLM post-correction that overwrites text |
| LMDX-style line citation with a substring check | Choosing models from vendor leaderboards |
| PEP 723 backend scripts; `runs.jsonl`; `datapackage.json` | AGPL or research-only weights as defaults |

## 6. Options for the future

**Evolve in place.** Keep the repo and layout. Replace the four implicit contracts (filename identity, `gemini_text`, prose schema, vendor-named stage) with versioned envelopes read through a `load_aligned()` shim, then add a verifier and a second backend per role. M1 is "contracts with no behaviour change", with identical CSV values on three volumes as its exit test.

**`entrykit`, a new toolkit.** Extract the model-free core into a separate package family with `pages.jsonl`, per-run layer directories, an `ek` CLI with OCR-D flags, and adapters as PEP 723 scripts. directory-pipeline becomes the first consumer and its stage code is retired. Best outsider story: a core with no torch and no genai, a 10-page PDF on CPU, field gold from SoDUCo and Greif. About 12 weeks to M3.

**Verification first.** Keep the two-pass shape and rename the roles: a transcriber (A) and an independent witness (B), both Readers with declared capabilities (`boxes ∈ {none, block, line}`, `has_text`, `family`). A model-free Verifier fuses them into lines with statuses. M1 runs the verifier in shadow over files on disk, with no model calls, and has a written falsifier: if unsupported lines are under 0.5% and omissions near zero, the guard stays in shadow and effort returns to boxes.

The judge's scores, with (a), (b) and (c) counted double (maximum 45):

| Proposal | (a) agnostic | (b) guard | (c) outsiders | (d) reuse | (e) risk/effort | (f) evaluable | Total |
|---|---|---|---|---|---|---|---|
| Evolve in place | 4 | 4 | 4 | 5 | 4 | 4 | 37 |
| `entrykit` toolkit | 5 | 4 | 5 | 3 | 2 | 4 | 37 |
| Verification first | 4 | 5 | 4 | 4 | 4 | 5 | 39 |

**Decision: verification first, in this repo, with Evolve's migration mechanics and the toolkit's packaging and evaluation bar.** All three converge on the same guard and roughly the same data model. Only verification first measures, before building, whether hallucination and omission are common enough to pay for the contract and packaging work. That protects a solo maintainer from building the socket before knowing what it must carry. Four earlier backend plans stalled, which is the risk Evolve's contract-first order and the toolkit's second repo both run.

The judge rejected, from the toolkit: the separate repo and retiring this repo's stages; the per-run storage layout; a new CLI; rebuilding the published sites, which carry hand fixes; a 99.9% equivalence gate that depends on local mirrors; and treating kraken and PaddleOCR as independent readers, since both are CTC recognisers likely to fail together on faded print. From Evolve: contracts-first M1, and default gating as soon as the fixture passes. From verification first: mandatory line-id citation at M2 (unmeasured), per-token provenance for every token, dropping the 8-character filter and `flag_hallucinated` before the verifier covers them, the Arbiter in the first three milestones, and the word `verified`.

Disagreements left open: whether two classical engines can be independent witnesses (the toolkit says yes, the judge no, nobody measured it); whether a long period of shims is worse than either end state (Evolve's warning); and whether the second pass joins `pipeline run` now (fitness critic) or at M3 with G6 labelling rows `unchecked` meanwhile (judge).

## 7. Recommended architecture

### 7.1 Data model

Files stay beside the images. A filename becomes a storage location that only `utils/artifacts.py` builds and parses; identity lives inside the file.

- **`pages.json`**, written once at ingest and backfilled from cached manifests: `page_id`, `canvas_uri`, image path and sha256, downloaded and native dims (so alignment stops fetching `info.json`), split parent, side and `x_offset`, blank flag and metrics.
- **Envelope** around every per-page layer: `{schema: "dp.<layer>/N", page_id, producer: {role, name, revision, family, params, prompt_sha256, code_version}, inputs: [{layer, sha256}]}`. A stage skips a page only when producer and inputs match; otherwise it reports `stale`.
- **Reading**, one per engine: `items[{bbox?, text, conf?}]`, `granularity`, `conf_scale`, `finish_reason`, `usage`. Today's `.txt` and `*_surya.json` are read through adapters.
- **Lines layer**, replacing the aligned JSON: per line `line_id` (`{page_id}:L{n}`), `bbox`, `bbox_source`, `text` (A, verbatim), `readings{A, B}` with B's original pieces even after `join_rows`, `agreement`, `support`, `status`, `token_conflicts[]`; plus `witness_lines[]` with verdicts, the page verdict and the column plan. `load_aligned()` reads `gemini_text` and `unmatched_gemini` as aliases indefinitely. Nothing is bulk-migrated.
- **Entries:** `entry_id`, `kind` (including `not_entry`), `fields`, `line_ids`, `bind{method: f1|cited|manual, score}`, `placement`, `text_support`.
- **`schema.yaml`** per collection, giving each field a role: `identity`, `address`, `context` or `inherited`.
- **`runs.jsonl`**, one row per stage call: hashes, model and revision, parameters, usage, finish reason, price-table version.
- **Manual edits** go into `lines.manual` and `entries.manual` layers. Nothing is edited in place.

Standards at the edges only: IIIF canvas plus `#xywh` as page identity; Web Annotation with `generator` and stable ids; ALTO 4.x with a TextBlock per column, WC from agreement and a `processingStep` per pass; CSV plus `datapackage.json`; PAGE-XML on request. hOCR, ALTO and PAGE are accepted as Reading inputs, which makes Internet Archive hOCR a free witness.

### 7.2 Contracts and backends

- **Reader** (plug-in, as A or B): `read(image | crop, hints) -> Reading`, declaring `boxes`, `has_text`, `conf_scale`, `family` and its own confidence floor. Geometry comes from a line-granularity Reading, preferably B's, so A never grounds itself. `utils/ocr_quality.py` wraps every A Reader with the provider-free detectors, `best()`, `_retry_cap`, the blank gate, and `finish_reason = length` as a failure. A Reader must emit one printed line per line, with advertisement blocks marked by the neutral line tag `block: ad`. A normalisation step converts the `===` convention for existing files, so neither the Verifier nor NER parses prompt conventions. `[blank]` and `[illegible]` stay as the documented sentinel contract.
- **Verifier** (model-free, `utils/verify.py`). Pairing reuses the anchors, NW, `plan_columns()`, `_alignment_cost()` and `join_rows`. Verification is a separate pass over the pairs.
- **Extractor** (plug-in): numbered lines with status and the schema in; records, refusals and usage out. `utils/entry_binding.py` stays primary until line citation beats it on the field panel.

Adding a backend means one adapter file registered under the `dp.readers` or `dp.extractors` entry-point group. Adapters with conflicting dependencies ship as PEP 723 uv scripts behind a subprocess protocol, which keeps Surya's `<0.20` and Python 3.13 pins out of the core. Adapters follow `historical-ocr-eval`'s rule: `None` when the adapter did not run, `[]` when it ran and found nothing. The design's acceptance test: the rebased Chandra adapter runs with google-genai uninstalled and changes nothing outside its own file.

Cost: `usage` stays in the Reading. `price_usage` returns `None` for unpriced models (`utils/models.py:117-125`), so `tools/report_cost.py` already reports "unpriced". A local backend records wall-clock seconds and device in `runs.jsonl` instead of dollars.

### 7.3 The two-pass guard

The guard implements §3.5 with four tests: page support (A's bigrams anywhere in B's page text; catches invention), local agreement (persisted `_text_sim`; catches misplacement), a token check (numeric and capitalised tokens supported within ±1 B line; catches substitution), and a reverse check (omitted B lines). Statuses flow down: NER input marks or excludes `unsupported` lines, behind a flag until shadow mode has measured rates; entries inherit the worst status of their lines; the CSV gains `text_support` and `placement`; the combined publication drops `unsupported` rows; omitted lines go to the review queue. Two diagnostics change. OCR model selection, `_aligned_slug_coverage` (`extract_entries.py:142-163`), scores `lines × support_rate` instead of rewarding boxed lines. The advice string in `_report_unmatched_outliers` (`align_ocr.py:985-1005`) becomes two messages, "witness failed" and "transcript unsupported". Arbitration re-reads only flagged crops with a third engine and keeps the losing readings as alternatives.

The NW tie fix ships after gating exists, measured separately. Making empty-versus-text strictly worse than two gaps moves invented text out of a box and into `unmatched_gemini`, which NER still reads today (`extract_entries.py:450`). It changes placement; on its own it guards nothing.

### 7.4 Evaluation harness

- **Placement judge.** Move `entry_placement.py` and `error_budget.py` into `tools/` with `--ocr-slug`, an optional reading-layer mirror, and no default dependence on `output/_phase0` or the sibling gold path. Point CLAUDE.md at them as the checkpoint for changes that move boxes.
- **Guard fixture.** Positives are the 44 quarantined pages (44 OCR texts, 53 alignment JSONs), run locally and never committed. Committed synthetic damage on about 20 openly licensed pages from Tulsa, the Green Books and New York: inserted and deleted lines, digit swaps, one-letter name swaps. Report recall and false-flag rate per collection, in CI.
- **Field gold.** When Josh labels gutters for Q2, also record field values for about 5 entries on each of about 10 pages across three collections, under a publishable licence. Add SoDUCo FTD [18] and the Greif pages [21] as external NER benchmarks.
- **Backend acceptance.** A new Reader or Extractor passes the guard fixture, reports budget and field scores beside the incumbent's, and is benched in `historical-ocr-eval`, which the README links.

### 7.5 Packaging and the outsider's journey

`pip install directory-pipeline` installs a core with no google-genai and no torch, tested in CI on Python 3.14. Extras: `gemini`, `openai` (any `base_url`), `surya` (Python 3.13, stated in the README), `indra` (prints the OpenRAIL-M terms), `kraken`, `paddle`, `geo`. `main.py` and `prompts/` move into the wheel. `pipeline ingest ./scans/` accepts a folder, PDF or TIFF and writes `pages.json` plus a synthetic manifest. `pipeline demo` runs a bundled open-licence fixture from cached layers, with no key and no network. Every run ends with one guard line: pages rejected, percentage of lines unsupported, omissions queued.

| Situation | Text pass (A) | Line reader (B) | Extractor | Caveat |
|---|---|---|---|---|
| API key, no GPU (default) | Gemini or any compatible API | Indra after Q3; else kraken or PP-OCRv6 | API model | CPU witnesses unmeasured on dense columns; kraken placed 167 of ~424 lines on `polk1933bk` (roadmap §3) |
| GPU, no key | olmOCR or PaddleOCR-VL via vLLM | Surya 0.19 or kraken | NuExtract3 or CDE's Qwen | No field gold yet to rank them |
| No GPU, no key | PP-OCRv6 recogniser | kraken | GLiNER2 or a rule parser | Two CTC engines count as one family until the fixture shows otherwise, so lines are `unchecked` |

### 7.6 Kept, rewritten, dropped

| Kept | Rewritten | Dropped or paused |
|---|---|---|
| NW, anchors, `plan_columns()`, `_alignment_cost()`, `utils/column_utils.py` | Nine `gemini` slug regexes in seven files, plus `_ALIGNED_RX` → `utils/artifacts.py` | Model slug as identity |
| `utils/entry_binding.py` and its measured decisions | Aligned JSON → lines layer behind `load_aligned()` | `gemini_text` as a written key (still read) |
| Degenerate-output detectors and blank gate (moved, unchanged) | `run_gemini_ocr.py` → Gemini Reader plus `ocr_quality.py` | Explorer's second binder as a default (`explore_entries.py:421-470`) |
| `iiif_utils`, `canvas_fragment`, stage registry, usage accounting | Review UI and patch tool write manual layers | New mirror directories (old ones stay readable) |
| T1, T2 (`join_rows`), gutter-hoist option A | Field roles from `schema.yaml` (minimal at M2, full at M4) | Stale sections of `key-design-decisions.md` |
| Phase 0 budget, judge, labels, hoist fixture | State → envelopes plus `runs.jsonl`; `===` delimiters → `block: ad` | Roadmap E1, E3–E7, P1, P3 (paused) |
| Evidence folders as dated snapshots | Green Book tables → collection config | Dead word-level helpers in `align_ocr.py` |

The 8-character filter and `flag_hallucinated` stay until the verifier is shown to cover them.

## 8. Migration path

**M0, this week, no new design.**
- Open PRs off `main` for T1 (patch-tool refusal) and T2 (`--join-rows`, default off).
- Land `utils/artifacts.py`. It replaces the nine `gemini` slug patterns (`utils/models.py:145`, `pipeline/extract_entries.py:182,197`, `tools/collate_review_queue.py:39`, `tools/audit_entry_bindings.py:69-70`, `tools/patch_canvas_fragments.py:118`, `tools/review_ocr.py:43`, `pipeline/postprocess.py:39`) and `_ALIGNED_RX` (`utils/models.py:141`). Tests cover a model named `org/model`, whose slug contains `_`, and a slug that itself contains `_`, such as `model_x`.
- Fix `export_annotations` to take `--ner-model`, with a test where OCR is `org/model_x` and NER is a different model.
- Put the explorer's second binder behind an opt-in flag, for example `--rebind-from-annotations`, off by default, so `_enrich_rows_with_annotations` (called at `explore_entries.py:745`) no longer runs unless asked.
- Promote the judge and budget into `tools/`.
- Re-align and re-bind locally as the new, unpublished baseline.

*Exit:* tests pass. `grep -rnE '\(gemini(\[|-\[)' --include=*.py pipeline utils tools analysis` returns nothing. A row the binder refused (bare canvas URI) stays bare in the explorer output, and the explorer reports per volume how many rows lost a box against the previous build. The promoted budget reproduces 10.9% ±0.1 points. The judge scores pages under a non-`gemini` slug.

**M1, verifier in shadow, about 3 weeks.** `verify()` writes a `dp.verify/1` sidecar from existing `*_surya.json` and aligned files, with no model calls. Build the guard fixture. Run shadow mode over the census and publish production rates. *Exit:* G3, G4 and G5 met, false-flag rate reported per collection. *Decision gate:* if unsupported lines are under 0.5% and omissions near zero, stop, keep the shadow report, and return effort to boxes. If clean-page false flags exceed 5% after windowing, the line is the wrong unit; plan crop re-reads before M2. Windowing means comparing A's line against B's text within ±1 B line of the paired box, then retrying the bigram test.

**M2, status reaches the data, about 3 weeks.** Write the lines layer behind the shim. Add NER gating behind a flag, `text_support` and `placement` columns, and `unsupported` drops in `combine`. Change `_aligned_slug_coverage` (`extract_entries.py:142-163`) to score `lines × support_rate`. Rewrite the advice string in `_report_unmatched_outliers` (`align_ocr.py:985-1005`) into two messages, "witness failed" and "transcript unsupported". Make the review UI write a manual layer. Feed a minimal `roles:` block to the binder, `label_utils` and `fix_entries`. Ship the NW tie fix, measured separately. Label the field panel. *Exit:* existing CSV columns identical on Tulsa 1921, one Green Book volume and Tovey's, except rows whose status changed, each diff explained; 100% of rows carry `text_support`; no boxed line is `unsupported`; a page with a fully invented transcript does not receive the "re-run Surya" advice; budget no more than 0.2 points worse than M0; field panel scored before and after.

**M3, a second engine per role, about 4 weeks.** Reader protocol, a Gemini adapter, and the rebased Chandra branch or an OpenAI-compatible adapter. Bench Indra, kraken and PP-OCRv6 as CPU witnesses with the judge and fixture. Indra becomes the default only after the Q3 licence decision, and only if, on the guard fixture and the judge, its wrong-box and false-flag rates are no worse than Surya's on all three reference collections. Today's evidence says it is not: on the Green Books its good share is 88.8% against Surya's 91.1% (CLAUDE.md §Experiment: Indra), so expect a per-collection choice. Move google-genai into an extra. `pipeline run` includes a B Reader or falls back to G6. *Exit:* on a fresh runner without google-genai, `pipeline demo` and a 10-page PDF complete; one Tulsa volume runs end to end without Gemini, with placement, guard and field scores beside Gemini's; the second adapter's diff touches only `backends/` and the extras list. Proposed pass bar for that run (this review's proposal, not the judge's, and not yet tested against data): placement good share within 2 points of the Gemini run on the same volume, and no more than 5% of lines `unsupported` on clean pages.

**M4.** Render the NER prompt from the full `schema.yaml` and remove `NEVER_IDENTITY` with the budget unchanged. Add the Extractor protocol (NuExtract3, GLiNER2, CDE's Qwen). Run the LMDX citation experiment against the F1 binder.

**The column-separation roadmap now:**

| Continue | Rewrite | Pause or stop |
|---|---|---|
| Phase 0 instruments, promoted into `tools/` | Phase 2 → Reader protocol: producer block per lines file, `cascade_pick` as selector, Indra behind Q3 | E1 bake-off and E3–E7; re-rank after M3 with the census re-run per detector, as roadmap §6 requires |
| Phase 1: `join_rows` into production, flagged | P2 (tiles) and P4 (line ids) → backend-neutral experiments after M2 | Phase 5 P1 (column markers) and P3 (`box_2d`), Gemini-only |
| Gutter-hoist option A, test-first on the hoist fixture | A status block putting the roadmap under this sequence | Publishing before M2: publish once after M2 (Q6), with `text_support` |
| T1 and the local re-bind baseline | `huggingface-uv-scripts.md:93,353` corrected | Spending Q2's whole hour on gutters: give part to field values |

## 9. What this review did not establish

**Refuted or corrected; do not repeat as fact.**
- The geometry-1 verifier said empty-text boxes "end up unmatched". The NW tie means they absorb transcript lines (`align_ocr.py:596,629-634`, confirmed). Its frequency in production is unmeasured.
- The research claim that M2 is best on OCR L1+L2 nested NER is refuted: M3 (94.4) beats M2 (94.1) [19]. The CARDINAL figure of 77.0 is unconfirmed; the OCR range is 69.5–82.7.
- Dossier claims the verifiers corrected: alignment does not assume downloaded size equals requested width; canvas dims are stored per page; the retry-cap floor is documented and tested; a hand-written OCR prompt works without Gemini; the Indra confidence-scale mismatch is documented; `columns_report.csv` shares `column_breaks` with the aligner; the explorer's row cap is visible; a PDF source is sketched in release-0.3; the sibling "hard-coded venv" is generated text; the AWS plan does anticipate shimming genai types.
- Counts that differ by scope: `gemini_text` is on 32 lines (34 occurrences) in the four non-test directories; verifiers reported 32, 40, 68 and 85 under different scopes and with `unmatched_gemini` included or not.

**Research claims not verified:** OCR-D core v3.13.3; Docling v2.156–2.157; the PAGE schema date; kraken beyond its changelog; Transkribus exports; LayoutParser; CHURRO's scores; olmOCR, DeepSeek-OCR and PaddleOCR-VL 1.5/1.6 figures; the olmOCR "old scans" leaderboard; the OmniDocBench "12% errors" audit; PereStruct; the repetition point attributed to arXiv 2502.14901; the Geometric Risk Controller; latent probes; BAML's figures; batch discounts; mlx-vlm schema support; the reported Prefect–Dagster agreement; CSVW; EffOCR; the NYU figures; OccCANINE.

**Nobody measured:** production rates of invention, substitution and omission (the evidence is one Tulsa spread, five sampled quarantined pages and synthetic tests); the verifier's false-flag rate beyond that spread; whether a CPU witness reads dense columns well enough to verify; whether two classical recognisers are independent; whether Surya's errors are in fact less correlated with Gemini's than another VLM's would be; what the NW tie fix does to placement; field-level NER accuracy of any backend, Gemini included; whether the canvas-shift bug (§4.3) reached published data; whether raw transcript order gives better entries; how many explorer rows would lose a box with the re-binder off; local backends' cost and speed on these collections; what PAGE or ALTO conversion loses. The M3 pass bar in §8 is a proposal with no measurement behind it.

**Reviewers disagreed on:** the severity of the two-pass gap (one verifier critical, four major; this review treats it as critical for the goal and major as a defect); whether Phases 3–4 have durable value (roadmap yes, fitness critic no, roadmap-2 verifier "moderate concern"); early re-bind versus "publish once" (resolved here as a local re-bind now, publishing after M2); how soon the second pass joins `pipeline run` (§6); and whether to unpair low-agreement lines or label them (the critic and judge chose labelling, because Surya is the noisier reader).

**Scope limits:** sibling repos were read through dossiers with spot checks; the T1 and T2 worktrees were not reviewed in depth; geocoding and the explorer UI were not reviewed; no tests were run; every measurement comes from one machine's gitignored `output/`.

## Sources

1. OCR-D CLI specification. https://ocr-d.de/en/spec/cli
2. OCR-D `ocrd-tool.json` specification. https://ocr-d.de/en/spec/ocrd_tool
3. OCR-D METS conventions. https://ocr-d.de/en/spec/mets
4. OCR-D PAGE conventions. https://ocr-d.de/en/spec/page
5. ALTO standard, Library of Congress. https://www.loc.gov/standards/alto/
6. hOCR 1.2 specification. https://kba.github.io/hocr-spec/1.2/
7. DoclingDocument reference. https://docling-project.github.io/docling/reference/docling_document/
8. eScriptorium export documentation. https://escriptorium.readthedocs.io/en/latest/export/
9. W3C Web Annotation Data Model. https://www.w3.org/TR/annotation-model/
10. IIIF Content Search API 2.0. https://iiif.io/api/search/2.0/
11. dots.ocr / dots.mocr. https://github.com/rednote-hilab/dots.ocr
12. Chandra OCR. https://github.com/datalab-to/chandra
13. Gemini image understanding. https://aistudio.google.com/docs/image-understanding
14. MinerU2.5-Pro, arXiv 2604.04771. https://arxiv.org/abs/2604.04771
15. VLM OCR on Uruguayan microfilm, arXiv 2607.24077. https://arxiv.org/abs/2607.24077
16. VLM OCR on Ancient Greek editions, arXiv 2605.27750. https://arxiv.org/abs/2605.27750
17. Consensus Entropy, arXiv 2504.11101. https://arxiv.org/abs/2504.11101
18. SoDUCo Paris trade directories gold set, Zenodo 6394464. https://zenodo.org/records/6394464
19. Nested NER on Paris directories, arXiv 2302.10204. https://arxiv.org/html/2302.10204
20. directoreadr, PLOS ONE 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7437912/
21. Greif et al., German directories, arXiv 2504.00414. https://arxiv.org/html/2504.00414
22. Agents in the Archive, arXiv 2612.11774. https://arxiv.org/abs/2612.11774
23. American Medical Directory panel, arXiv 2611.25218. https://arxiv.org/abs/2611.25218
24. LiteLLM batch API. https://docs.litellm.ai/docs/batches
25. LiteLLM JSON mode. https://docs.litellm.ai/docs/completion/json_mode
26. Ollama structured outputs. https://docs.ollama.com/capabilities/structured-outputs
27. Anthropic structured outputs. https://platform.claude.com/docs/en/build-with-claude/structured-outputs
28. Gemini structured output. https://aistudio.google.com/docs/structured-output
29. NuExtract3 model card. https://huggingface.co/numind/NuExtract3
30. GLiNER2. https://github.com/fastino-ai/GLiNER2
31. LMDX, arXiv 2309.10952. https://ar5iv.labs.arxiv.org/html/2309.10952
32. Constrained decoding and semantic accuracy, arXiv 2609.23742. https://arxiv.org/abs/2609.23742
33. PEP 723 inline script metadata. https://packaging.python.org/en/latest/specifications/inline-script-metadata/
34. uv scripts guide. https://docs.astral.sh/uv/guides/scripts/
35. DVC data pipelines. https://doc.dvc.org/start/data-pipelines/data-pipelines
36. Frictionless Data Package v1. https://specs.frictionlessdata.io/data-package/
37. Frictionless Data Package v2 release. https://frictionlessdata.io/blog/2024/06/26/datapackage-v2-release/
38. Workflow Run Crate. https://www.researchobject.org/workflow-run-crate/
39. CHURRO. https://github.com/stanford-oval/Churro
40. OmniDocBench README. https://raw.githubusercontent.com/opendatalab/OmniDocBench/main/README.md
41. Surya. https://github.com/datalab-to/surya
42. Indra OCR. https://github.com/datalab-to/indra
43. kraken changelog. https://kraken.re/7.0/changelog.html
44. PaddleOCR. https://github.com/PaddlePaddle/PaddleOCR
45. DocLayout-YOLO. https://github.com/opendatalab/DocLayout-YOLO
