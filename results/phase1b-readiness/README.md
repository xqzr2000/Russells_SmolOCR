# Phase 1B · What can we safely measure next?

**December 25, 2026 UTC.** Codex reviewed public metadata and terms against [Russell and ChatGPT’s plan](../../docs/PHASE_1B_RESEARCH_PLAN.md) at [cdc3d50](https://github.com/xqzr2000/Russells_SmolOCR/commit/cdc3d50ce535c8e3f8aefb5e36164a09ed67511a), merge of [PR #24](https://github.com/xqzr2000/Russells_SmolOCR/pull/24). **Zero of five sources is cleared for retrieval.** This is a readiness decision. Source quality, rights for particular works and actual overlap remain unknown.

[Evidence and mapping for each source](../../docs/DATA_SOURCE_LEDGER.md) · [Release inventory](releases.json) · [Fictional timing run](pairs.json) · [Tests](../../tests/test_source_readiness.py) · [Worked example](../../notebooks/README.md#could-the-model-have-seen-the-answer-before)

## What changed our decision

| Candidate | Evidence | What would resolve it |
| --- | --- | --- |
| FineWeb-Edu lines and blocks | The selected sample configuration lists 28.52 GB across 14 shards. Both tasks could reuse the same passage. | Identify a bounded set of permitted works, preserve parent IDs and offsets, separate the two task samples and verify text against the render. |
| olmOCR-mix-1025 | Single-page PDFs and model transcriptions, including markup. The metadata schema supplies no rendering DPI. | Trace the parent PDF, page and permission, decide the target format and verify the rasterization. |
| PubTabNet | IBM specifies CDLA Permissive for annotations. The linked archive says Sharing. The documentation and formatter also use different cell keys. | Resolve the grant, check article-specific terms and confirm the schema before a bounded export. |
| UniMER-1M | The card identifies several component datasets including separately supplied HME100K. | Require allowed component IDs, exclude HME100K and test image-to-equation indexing against approved examples. |

The [source ledger](../../docs/DATA_SOURCE_LEDGER.md) links the primary documents and distinguishes local use, training, derivatives, retention, transfers and publication. No upstream dataset bytes, model assets, Colab, GPU or Drive operations were needed. Additional Modal spend **USD 0**. Local CPU billing unmeasured.

## Full OmniDocBench exclusion plan

**Evidence today.** The [v1.5 card](https://huggingface.co/datasets/opendatalab/OmniDocBench/blob/91fe284bbfacfa687959ae3eb00846ca852aa907/README.md#copyright-statement) restricts use to noncommercial research. Keep the entire snapshot held out. The [published listing](https://huggingface.co/api/datasets/opendatalab/OmniDocBench/revision/91fe284bbfacfa687959ae3eb00846ca852aa907?blobs=true) contains 1,355 image entries totaling 1,190,209,678 bytes. Its annotation digest agrees with the [pinned constant](../../src/smolocr/eval/crops.py). We checked every reference in the [50-crop manifest](../phase0a-50.json). All 48 distinct page hashes matched the listing. The other 1,307 pages have no entry in that small manifest. No page bytes, crop fingerprints or full document families were verified in this review.

**Existing protection.** [Phase 1A](../../src/smolocr/data/dedupe.py) seeds IDs, page names and original file hashes from the frozen manifest when present. Optional pinned annotations add IDs and names. Optional fingerprint records add hashes. The [pipeline](../../src/smolocr/data/pipeline.py) also checks other splits and explicitly supplied prior builds. A valid extra row proves nothing about omitted pages. The pipeline always reports `benchmark_coverage=uncleared` and `training_cleared=false`.

**Required before any training decision.** The following is a plan for separately authorized work. No complete index exists yet.

1. **Freeze the reference inventory.** Pin `91fe284bbfacfa687959ae3eb00846ca852aa907`. Require annotation SHA-256 `90a4cf4628321cf53191bd20e0109b5935032feedc8c6e502a3fa46a9181a51c`. Reconcile annotation page IDs one to one against the pinned image listing, file digests, decoded dimensions and the 50 frozen references. Count missing, duplicate, changed and unreadable items. Keep all languages, categories, ignored regions and pages without a scorable target in the exclusion inventory.
2. **Protect pages and crops.** For every original page record the encoded SHA-256, canonical RGB hash with dimensions and 64-bit pHash. Enumerate all annotated regions, including nested regions with stable parent paths. For each usable polygon reproduce the [clipped floor/ceil envelope](../../docs/PHASE_0A_EVALUATION.md), retain coordinates and parent IDs, and hash lossless crop bytes, pixels and pHash. Log every unusable region as a coverage gap. Do not narrow exclusion to Phase 0's eligible English labels. Reconcile expected, generated and failed counts by page and type. Keep text and images private.
3. **Resolve document families before splitting.** Map benchmark and candidate records to a shared private registry of parent PDF digests, publication identifiers, canonical URLs and verified edition or crawl aliases. Namespace native IDs. Check original and transformed images and document identity before sampling or filtering. Treat missing parents, generic filename collisions and suspected aliases as unresolved. Hold out the whole family of a confirmed benchmark match, including siblings, derivative crops and rendered passages.
4. **Check across builds in both directions.** Include all sources, all splits and previous builds, including other stages. Compare raw file and pixel hashes before and after cropping or rendering, plus parent and region IDs. Exclude exact benchmark matches. Quarantine split conflicts, contradictory labels and near matches. Check text hashes, normalized passages and overlapping spans where authorized, since re-rendered text can evade pixel matching. An identical short answer alone cannot establish shared provenance. A later source can invalidate an earlier candidate, so recheck the combined inventory before release.
5. **Close the review queue.** For image similarity, start with ImageHash pHash size 8 and Hamming distance ≤4. This threshold is uncalibrated. Check missed matches with controlled resizing, cropping and re-encoding, then manually inspect candidate pairs and sample negatives. Preserve both IDs, distance, reason, reviewer, evidence and disposition. Never automatically label a near match a duplicate. Require zero unlisted pairs and no unresolved candidates. If necessary, partition or stream the **complete** pair list and reconcile the union. Do not discard pairs to fit a cap.
6. **Independently verify.** Version the manifest, renderer, transform rules, family map, index and review log. Recompute counts and hashes independently. Test known exact matches, sibling pages, re-encodings, missing references, near misses, cross-source collisions and stale builds. Any missing evidence keeps coverage uncleared. Even complete benchmark exclusion still needs separate rights, quality and Russell's explicit training decision.

## CPU stress check

The [offline probe](../../scripts/probe_review_pairs.py) uses the current `Index.consider` loop. It assigns distinct synthetic identities and pixel hashes to avoid early rejections. Its 64-bit values come from deterministic digests. They do not model actual image similarity. We used 9,074 simulated references for scale, taking 1,355 pages plus 6,543 text, 194 table and 982 formula regions from the [historical English eligibility counts](../../docs/PHASE_0A_EVALUATION.md). Full coverage would require more regions.

| Incoming items | Simulated references | Calculated comparisons | Observed wall seconds | Candidates logged / found |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 9,074 | 4,661,750 | 0.3384 | 0 / 0 |
| 5,000 | 9,074 | 57,867,500 | 4.8431 | 0 / 0 |
| 10,000 | 9,074 | 140,735,000 | 11.9769 | 0 / 0 |
| 142 identical perceptual hashes | 0 | 10,011 | 0.0072 | 10,000 / 10,011 |

Each new item compares with the protected set and earlier survivors. With **n** survivors and **b** references, that costs **n × b + n × (n − 1) ÷ 2** comparisons. The calculation assumes a single combined pass. It excludes comparisons among protected references. The measured times include synthetic record generation and indexing. Peak process RSS was 27,736 KiB on Linux. The probe omits decoding, pHash generation, I/O, family resolution and human review. It cannot establish pilot runtime or the real candidate rate.

The collision case exposed a different limit. The [current cap](../../src/smolocr/data/dedupe.py) left 11 pairs without details. The [summary](../../src/smolocr/data/pipeline.py) reports these as `unlisted_pairs`. Block clearance until all are recoverable for review. Retain exhaustive comparison as a control. Before expansion, rerun with the true reference count and representative density. If time or memory requires indexing, compare every returned pair and distance against an independent exhaustive reference on controlled subsets, including distances 4 and 5. An index alone cannot fix the output cap.

## Reproduce

On Debian 13 x86-64 with Python 3.12.14, uv 0.13.9, Pillow 13.0.0, pytest 9.2.0 and Ruff 0.17.6, from the repository root with locked dependencies available:

```bash
uv run --locked --extra data python scripts/probe_review_pairs.py
uv run --locked --extra data --extra review pytest -q -rs
uv run --locked ruff check .
uv run --locked --extra data python -c 'from PIL import ImageFont; from hashlib import sha256; font=ImageFont.load_default(size=20); print(font.getname(), sha256(font.font_bytes).hexdigest())'
```

The suite reported **184 passed, 1 skipped in 10.87s**. The optional connector test requires Torch. Ruff passed. Compare counts with [pairs.json](pairs.json). Timings and peak memory vary. Aileron Regular's installed subset SHA-256 was `69853909b940023570964e29cffe30da95aea8de3627736b5cd15ab30143169f`.

For a metadata replay, save each public `metadata_url` response from [releases.json](releases.json) in a local directory as `fwblobs.json`, `omblobs.json`, `pubhfblobs.json`, `uniblobs.json` and `benchblobs.json` respectively by key. Use only the JSON API responses. The [reader](../../scripts/check_source_metadata.py) checks repository and revision, groups selected paths, validates size and digest format and compares the frozen page references.

```bash
out=$(mktemp)
uv run --locked --extra data python scripts/check_source_metadata.py "$METADATA_DIR" > "$out"
cmp "$out" results/phase1b-readiness/releases.json
```

Set `METADATA_DIR` to that directory first. Each inventory hash covers [canonical JSON](../../src/smolocr/data/schema.py) mapping path to byte size and published LFS SHA-256. The page group retains an aggregate digest only. These are publisher metadata checks. Locally verified data-file hashes, actual archive layouts and full benchmark coverage remain outstanding.
