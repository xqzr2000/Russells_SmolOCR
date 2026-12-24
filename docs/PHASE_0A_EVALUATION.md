# Phase 0A · CPU crop evaluation

Codex implemented and checked the harness on 2026-12-24 from [PR #11](https://github.com/xqzr2000/Russells_SmolOCR/pull/11), merged at [ad315514](https://github.com/xqzr2000/Russells_SmolOCR/commit/ad3155148eddb59faf9be4fdf21d5c4031caeb21). Russell approved the 65,539,013-byte annotation JSON for this check. GPU usage and Modal spend were zero. No page images, model weights, inference outputs or benchmark scores were obtained.

## Reproduce on CPU

From the repository root at this PR's head or the eventual merge SHA, use the committed lockfile. The dev group includes the evaluation extra. The standard suite uses synthetic fixtures and the small [fixed manifest](../results/phase0a-50.json).

```sh
uv sync --group dev
uv run pytest
uv run ruff check .
```

For the release check, use a separately authorized local copy of [OmniDocBench.json at v1_5](https://huggingface.co/datasets/opendatalab/OmniDocBench/blob/91fe284bbfacfa687959ae3eb00846ca852aa907/OmniDocBench.json). The script makes no network calls and prints no targets. Codex used the following path outside the checkout.

```sh
uv run python scripts/check_phase0a.py ../scratch/OmniDocBench.json
```

### Observed output

Linux CPU, Python 3.12.14, uv 0.13.9, pytest 9.2.0, Ruff 0.17.6, docling-core 2.109.0, apted 1.0.3, lxml 6.2.1 and Pillow 13.0.0. The default uv cache was read-only, so Codex set `UV_CACHE_DIR=/workspace/scratch/uv`. Final command summaries follow.

```text
Resolved 121 packages in 3ms
Checked 65 packages in 0.93ms
collected 58 items / 1 skipped
58 passed, 1 skipped in 1.40s
All checks passed!
Manifest SHA-256 d56752e4f1c47742ae9994d8daf4250da9f7d2a070a95143bfe89092eda708ad
Reference replays passed 50, single-cell perturbations passed 17
```

`uv run pytest -q -rs tests/test_connector.py` reported `SKIPPED [1] tests/test_connector.py:3: could not import 'torch': No module named 'torch'`. The connector requires the optional training stack. All evaluation tests ran. The replay uses each target as its own prediction, then adds one character to the first cell of each table to check the fractional penalty and unchanged structure score.

## What the fixed sample represents

The [v1.5 dataset card](https://huggingface.co/datasets/opendatalab/OmniDocBench/blob/91fe284bbfacfa687959ae3eb00846ca852aa907/README.md#copyright-statement) limits use to noncommercial research. Its default branch now contains a later release. The manifest pins revision `91fe284bbfacfa687959ae3eb00846ca852aa907` and annotation SHA-256 `90a4cf4628321cf53191bd20e0109b5935032feedc8c6e502a3fa46a9181a51c`. Redistribution of page or crop images and source text remains uncleared. Keep these local.

Codex checked all 1,355 page records. There is no release split field, so the entire snapshot is held out as test. The loader rejects duplicate pages, repeated element IDs on one page and mixed splits. It uses top-level `layout_dets` only, excludes ignored or untargeted elements and requires an English element label, falling back to English page metadata only when the label is absent. For example, the actual text label is `text_english`, while the card lists `text_en`. Both are supported.

| Source category | Label | Target | Eligible | Fixed |
| --- | --- | --- | ---: | ---: |
| text_block | text_english | text | 6,543 | 17 |
| table | table_en | html | 194 | 17 |
| equation_isolated | equation_en | latex | 982 | 16 |

Two of the 196 English table targets failed strict HTML parsing before selection. The manifest counts exclusions by reason. Codex chose seed 0 and allocated the two extra slots to text and tables. Within each type, sort by ascending SHA-256 of UTF-8 `0:<image_path>#<anno_id>` and take the quota. This selects 50 elements on 48 pages. This small feasibility sample cannot establish population accuracy.

`load_feasibility` checks both file digests and rebuilds the metadata and local targets. Target hashes cover exact UTF-8 strings before normalization. To regenerate independently, pass `feasibility_subset(annotations_path, image_hashes)` a filename-to-SHA-256 mapping from the [pinned image tree metadata](https://huggingface.co/api/datasets/opendatalab/OmniDocBench/tree/91fe284bbfacfa687959ae3eb00846ca852aa907/images). Follow the HTTP Link pagination and use each `path` without `images/` and its `lfs.oid`. Serialize with `json.dumps(manifest, sort_keys=True, indent=2) + "\n"`. The published sizes of the 48 unique pages total 70,777,376 bytes. Codex checked the hashes against metadata only. Real image bytes, dimensions and visual alignment remain unverified.

`load_crop` verifies the encoded page SHA-256 and pixel dimensions. It crops the axis-aligned envelope of the four polygon vertices, clips to the page, rejects zero area before rounding, floors left/top and ceils the exclusive right/bottom. Output is RGB without rotation, padding or rescaling. Keep model-specific transforms separate.

## Supply predictions in Phase 0B

After merge and Russell's separate authorization for downloads and A100-40GB use, pin the **exact merged SHA**. Use the [approved model list and run protocol](PHASE_0_2_PREPARATION_PLAN.md#phase-0b--baselines-on-colab-a100-40gb). Keep approved downloads under `/content`. Use the pinned revision for the 48 files under `images/`. Stop on any mismatch and preserve the error. Never resample.

```python
from smolocr.eval.crops import load_crop, load_feasibility
from smolocr.eval.evaluator import evaluate

manifest, targets = load_feasibility("/content/OmniDocBench.json", "results/phase0a-50.json")
# For each record, supply only the crop and task to the model adapter.
record = manifest["crops"][0]
image = load_crop("/content/images", record)
# Collect predictions for one model and one input mode before scoring.
report = evaluate(manifest, targets, predictions)
```

Supply a list of dictionaries. Each has the exact crop `id`, a decoded `raw` string and optionally `format` (default `auto`). For a failed attempt supply `id`, `error` and any available `raw`. Use plain `text`, `latex`, or one of `html`, `otsl`, `doctags` for tables. Preserve structural tokens. Keep prompts and actual decoding settings beside the report. Never send reference strings to the model.

`report["samples"]` follows manifest order and retains raw outputs, formats, converted HTML, scores and errors. Unknown or repeated prediction IDs and reference mismatches invalidate the join. Missing outputs and failed conversions count as failures with null scores. An empty string is a valid text or LaTeX prediction. `report["summary"]` gives totals, valid and failed counts, arithmetic means over valid samples only (null when none), and converted tables divided by all expected tables. Always show counts with means. Report incompatible runs separately.

### Format evidence and limits

- [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL/blob/967022274027de13da6925a6ea615ac60c298aa8/tokenizer_config.json) and [VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6/blob/806a2faf97cd343d5b5072a34f38bcb8dc3fe2be/tokenizer_config.json) register the six [PaddleX OTSL tokens](https://github.com/PaddlePaddle/PaddleX/blob/2528f2202d38959521b4a962d8756400d91c72a1/paddlex/inference/pipelines/paddleocr_vl/utils.py#L879). The [pipeline](https://github.com/PaddlePaddle/PaddleX/blob/2528f2202d38959521b4a962d8756400d91c72a1/paddlex/inference/pipelines/paddleocr_vl/pipeline.py#L751) can return HTML after conversion. Detect syntax on each output.
- [SmolDocling's instructions](https://huggingface.co/docling-project/SmolDocling-256M-preview/blob/015d2764e7052ac745834ae1e303a9aad99ee1f0/README.md#supported-instructions) include “Convert table to OTSL.” Codex observed that bare `<fcel>x<nl>` yielded zero tables through the installed DocTags loader. The converter validates raw OTSL, wraps it in `<otsl>`, calls `DocTagsDocument.from_doctags_and_image_pairs(..., images=None)`, `DoclingDocument.load_from_doctags` and `table.export_to_html(doc=doc)`, and checks cell content and span coverage.
- Support covers filled/empty cells, left/up/cross extensions, optional final row break, Docling header tokens and an isolated OTSL region with optional `<doctag>` wrapper and location quartets. Reject ragged OTSL, unanchored spans, raw `<` in cell text, arbitrary nested markup, multi-element pages, Markdown and ambiguous tables. Full-page DocTags need explicit alignment before comparison. Actual model outputs and SmolDocling crop versus page comparability remain open.

### Metric conventions

All scores are fractions. Lower is better for text and formula. Levenshtein edits divide by the longer string length, with two empty strings scoring zero. Text is exact Unicode including whitespace and case. Formula strips one matching pair of math delimiters and collapses whitespace. This is a **cleaned-LaTeX edit-distance fallback**. CDM is unavailable in this harness.

Higher is better for TEDS and TEDS-S. Require one explicitly closed HTML table with cells. Flatten row groups, map headers to cells, retain row order and positive spans, decode entities, flatten supported inline formatting and collapse whitespace. HTML parsing checks syntax and spans without reconstructing the entire visual grid. APTED uses unit insertion, deletion and tag/span change costs. Otherwise cell rename costs normalized text distance, or zero for TEDS-S. Similarity is one minus cost divided by the larger row-plus-cell count, floored at zero. These canonicalization choices support comparisons within this protocol. Leaderboard parity is unverified.
