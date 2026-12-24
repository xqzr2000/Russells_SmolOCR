# Phase 1A — CPU dataset engineering before any training GPU

**Planning specification · December 24, 2026. No implementation or downloads are authorized by this document.** This is the technical contract for Codex’s next implementation PR. The [self-contained current agent handoff](../agent-handoff/HANDOFF.md) is the entry point and authoritative status. Before doing anything, check live `main`, [AGENTS.md](../AGENTS.md), open PRs, and whether Russell has approved the relevant data source. Our planned training architecture remains **SigLIP2 + SmolLM2-1.7B**; it has **not** been trained.

## Why Phase 1A comes before Phase 1B and the H100

The training budget assumes image tiling, target lengths, usable examples and data-loading costs that **have not been measured**. Reusing validated, deterministic prepared shards from Google Drive may save expensive H100 time, **provided** staging/import costs and dataset permissions are verified. Phase 1A builds a portable, testable pipeline on CPU. Phase 1B will acquire a separately approved, bounded **5,000–10,000-example real pilot** and measure those assumptions. Do not label Phase 1A synthetic fixture checks as a representative real-data pilot.

## Scope, non-goals and authority

**In scope, CPU-only:** deterministic source readers/adapters, strict validation, metadata and content hashes, train/benchmark isolation, configurable near-duplicate review, local Parquet metadata, efficiently packed image payloads, resumable output, versioned manifests and unit tests. Develop using synthetic or explicitly authorized small fixtures before requesting real inputs.

**Out of scope now:** bulk dataset retrieval; actual 5k–10k pilot; generating an entire training dataset; training a projector; running A100/L4/H100; dispatching `modal_apps/data_prep.py` (it provisions Modal CPU and remains unimplemented); updating benchmark results or consuming the H100 reserve. Dataset download permission, Drive upload permission and Colab GPU authorization are **separate operator decisions**.

## Source registry and license gate

**A dataset card’s broad license does not automatically clear every embedded image or third-party source.** Codex must record exact source, version/revision/commit, subset, desired split, publisher, verified download mechanism, stated dataset terms, any upstream document/image restrictions, attribution requirements, redistribution/storage limits, reviewer, reviewed date, and the decision `allowed_for_local_pilot` / `blocked` / `needs_review`. Treat unknown as **blocked** for downloads and Drive uploads. A named source below is only a candidate; no approval is implied.

| Source ID in existing plan | Purpose | Authoritative starting page | Critical validation |
| --- | --- | --- | --- |
| `synthetic_lines` | Stage 1 image–text alignment | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) for potential text inputs; local text rendering | Verify source text usage; render fonts/styles deterministically; record font and text provenance; do not commit unrelated licensed fonts |
| `synthetic_blocks` | Stage 2 text blocks | Same text-source review plus generated rendering code | Text/image alignment, clipping, legibility and source deduplication |
| `olmocr_pages` | Stage 2 natural-order document text | [allenai/olmOCR-mix-1025](https://huggingface.co/datasets/allenai/olmOCR-mix-1025) | Page+label alignment, PDF/rendering provenance, archive size and individual page rights; **no guessed 3k-token claim** |
| `pubtabnet` | Stage 2 HTML tables | [IBM PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet) | Image/HTML match, spans and valid HTML; check source-image terms independently |
| `unimer` | Stage 2 LaTeX formulas | [UniMERNet/UniMER-1M](https://github.com/opendatalab/UniMERNet) | Image/LaTeX match, split provenance; code license is not automatically image-dataset license |
| `omnidocbench_v1_5` | **Evaluation only**; benchmark contamination exclusion | [Pinned Phase 0A manifest and revision](PHASE_0A_EVALUATION.md) | Do not mix into training; benchmark card restricts use; hold out matching pages/content and flag uncertain overlaps |

**Explicitly excluded:** HME100K as stated in the existing plan; no automatic expansion to new data sources. Build the adapters, but return a clear `source_not_approved` error if the rights or required revision record is missing. Do not quietly substitute a current default branch for an older dataset revision.

## Codex implementation targets (proposed interfaces)

Keep environment-independent code in `src/smolocr/data/`, importable without Colab/Modal. Modules may be reorganized in the implementation PR **if equivalent contracts and tests are documented**:

- `schema.py`: typed validated `SampleRecord`, `BuildManifest`, source/license records, explicit rejection reasons and schema version.
- `sources.py` (or one adapter per source): interfaces for local `synthetic_lines`, `synthetic_blocks`, `olmocr_pages`, `pubtabnet`, `unimer`. **Adapters accept authorized local paths** and pinned metadata; no implicit downloads in imports, tests or a basic CLI.
- `render.py`: deterministic small CPU examples and fixture rendering with fixed seeds, fonts and dimensions. Record version, parameters and font source.
- `validate.py`: image open/decode, RGB normalization at declared stage, byte/dimension limits, UTF-8 target checks, task-specific target validators (reuse Phase 0A HTML/OTSL/LaTeX handling where appropriate) and classification of skipped/corrupt items.
- `dedupe.py`: exact SHA-256 of source bytes and canonicalized image content plus optional perceptual-hash candidate detection. Make distance/threshold configurable; output candidate pairs for manual review rather than unreviewed silent drops.
- `shards.py`: bounded local Parquet **metadata** shards and archive/image-payload shards with relative paths, atomic `.partial` → final writes, SHA-256, deterministic ordering and crash-safe resume.
- `manifest.py`: build/config/environment/source revisions, per-shard counts/bytes/hashes, errors/exclusions and split assignments, metadata schema version and integrity verification on re-load.
- `cli.py` (or scripts): `prepare`, `verify`, `summarize` (and a `--dry-run` mode); fail closed if rights/revision/inputs are missing. Keep CLI CPU-only with explicit `--input`, `--output`, `--seed`, `--max-examples`, `--source`, `--split` and `--license-ledger`.

Add `tests/test_data_*.py` with small **locally generated** fixtures. Add data dependencies through existing `smolocr[data]` extra and update the lockfile if required. Do not add a GPU dependency to CPU-only tooling.

### Required record schema (design contract)

One **manifest row per original sampled item**, including accepted and rejected item counts in aggregate. A stored/accepted sample should carry:

| Field | Requirement |
| --- | --- |
| `sample_id`, `source_id`, `source_revision`, `source_item_id` | Stable identity derived from pinned source ID/revision/native ID, **not** processing order or an unstable Python hash |
| `task`, `split`, `target_format` | `text`, `table`, `formula`; training/validation/held-out scope; plain text/HTML/LaTeX |
| `target` or target reference + `target_sha256` | Exact target bytes/hash; do not silently rewrite targets during validation |
| `image_relpath` and `image_sha256` | Relative within the prepared artifact; no absolute Colab/Drive paths; record raw image hash before transforms and, when emitted, output hash |
| `width`, `height`, `image_mode`, `preprocess_version` | Source and emitted image metadata for deterministic reload |
| `render_or_crop_metadata`, `source_file_sha256` | When applicable, bounds, DPI, layout, rendering options and original file checksum |
| `license_record_id`, `build_id`, `schema_version` | Traceable approval/evidence, immutable version and loader compatibility |

Never embed credentials, personal Drive addresses, unlicensed image bytes, sensitive content or large targets in Git. A **safe, tiny sample manifest** containing fictional labels may be committed. Do not rely on timestamp alone for identity; version by config hash + pinned inputs + code revision and keep creation time separately.

### Determinism, integrity and contamination tests

- Fixed source versions and fixture hashes; stable sampling by sorted IDs or seed-derived SHA-256 rank. A different file listing order must produce the **same accepted IDs and shard contents**.
- Idempotent rerun: same build ID/hashes, no duplicate rows. Abort rather than silently append when config/source hash differs. Interrupted shard writes stay uncommitted; resume from verified manifests only.
- Reject missing images, corrupt files, zero dimensions, invalid markup, empty/malformed targets, duplicate IDs, missing permissions, untracked source revisions and incompatible schema versions with **counted reasons**.
- Split leakage: exact ID, exact image/pixel hash and source-page/group checks across train/validation/test. Preserve the entire pinned OmniDocBench v1.5 test universe (or a verified comprehensive index), not just the 50 Phase 0A crops, as an exclusion target. Flag unindexed sources as **not cleared**, not safe.
- Perceptual hash finds **review candidates**, not certified identical content. Store algorithm/version, Hamming distance/threshold and reviewed disposition; use paired image/target checks for duplicates. Use perceptual hashing to detect near-duplicates with the benchmark, but never claim perfect contamination protection.
- Include explicit synthetic adversarial fixtures: corrupt PNG, empty LaTeX, malformed HTML, duplicate page/IDs, two splits with identical pixels, pHash collision candidate, out-of-range crop, resume after a simulated failure.
- Support `--verify` that reopens every shipped artifact, validates checksums/counts and rejects altered data before any later GPU training.

### Shard format, size and portability

Use a **portable, versioned pair** of Parquet metadata shards and packed image-payload archives (tar or another documented sequential-read bundle). A future loader must be able to stage archives **once** onto fast local SSD and read files with relative paths and hash verification. Avoid storing tens of thousands of loose files in Google Drive folders or reading each sample from a live Drive mount.

Record shard row count and byte size, compression and any per-archive index; propose a target around **hundreds of MiB per bundle** for review, but **measure** real I/O performance before fixing a universal chunk size. A Parquet-only alternative with image bytes requires an explicit size/access benchmark in the PR; do not assume a format is faster without measuring. Keep the dataset schema and path convention compatible across Colab CPU and future Modal workers.

## Google Drive as a *staging and cache* tier, not the training hot path

Russell has Google Drive access and wants to reuse licensed, processed data across Colab sessions to avoid H100 preprocessing. **This planning PR creates no Drive folder and uploads nothing.** After explicit source and storage permission, the Colab operator may use the *proposed* layout:

```text
MyDrive/
  smolocr_data/
    phase1/
      <source-id>/
        <pinned-revision>/
          <build-id>/
            manifest.json
            permissions.json
            integrity.sha256
            metadata/part-00000.parquet
            images/part-00000.tar[.zst]
            validation_summary.json
            README_BUILD.md
  smolocr_runs/
    <date>_<short-git-sha>/
      run-config.json
      log.txt
      checksums.sha256
      samples-summary.json
```

**Policy:** Download and preprocess on CPU under Colab `/content` or local workspace. Check usage/storage rights, output availability, storage quota and quota consumption. Validate all hashes *before* writing to Drive. Write an immutable build folder and copy the manifest **last** (or use a verified completion marker) so incomplete uploads are not mistaken for complete datasets. No replace-in-place. When reading a build, copy its bundled shards back to **local ephemeral disk**, verify hashes and decompress there. Drive should not be a per-sample filesystem during inference/training. Colab's [official FAQ](https://research.google.com/colaboratory/faq.html) explicitly warns that many small Drive operations can be slow or hit quotas.

**For a later Modal H100:** Google Drive is **not** automatically mounted inside Modal workers. A separately reviewed CPU-side transfer to an approved Modal Volume/object store or other accessible staging path will be needed, with a **measured transfer duration, storage cost and hash validation**. Check whether that overhead would erase H100 savings before allocating training time. Do not place API keys in Drive or Git. Do not store the source data or derivatives if the verified terms do not allow it.

**Artifact expiry:** Colab `/content` is ephemeral; a Drive dataset cache can be durable but subject to user quota and access. Record whether a build has actually been uploaded and independently verified, or is only planned. Do not announce successful uploads until inspected.

## GPU availability: A100 preferred, L4 fallback without silent substitutions

| Milestone | Preferred resource | If only an L4 is available | Authorization |
| --- | --- | --- | --- |
| **Phase 1A** code/fixtures | **CPU only** in Codespaces/Colab | **No GPU needed**; stay CPU-only rather than using L4 just because it is present | CPU fixture tests allowed; real downloads/storage still require permission |
| **Phase 1B** 5k–10k pilot, stats, shards | Colab CPU (A100 unnecessary for ordinary prep) | Continue on CPU; no L4 needed unless an exceptional model-dependent preprocessing task is separately approved | Russell approves sources/downloads and Drive |
| **Phase 2A** model wiring | CPU synthetic tensors; bounded loading after separate decision | L4 may support **limited** model load/forward or 360M checks only after verifying measured headroom; do not assume full 2.1B training | Separate GPU approval |
| **Phase 2B** training pilot | **A100-40GB** (preferred) | Offer a **smaller, separately approved** connector or 360M probe only if memory-safe, otherwise defer GPU work. Do not silently replace a full-model A100 pilot with L4 | Separate GPU approval, revised gates and evidence |
| **Later** H100 training | Modal H100 | L4/A100 cannot substitute for H100 cost-per-sample proof | Separate budget/probe PR and explicit approval |

**If GPU is allocated:** record actual type, VRAM, free disk/RAM, framework/runtime, Colab CU rate, model precision, batch size, activation/optimizer headroom, time and cleanup. The previous Colab L4 showed **22.03 GiB**, not A100-40GB. Stop if OOM; avoid changing resolution, labels, dataset split, learning objective or batch accumulation silently. A100-80GB requires evidence and separate approval. No GPU work is needed to complete Phase 1A.

## Tests, deliverables and review gate

**Deliver in a Codex PR** after Russell merges this plan:

1. Reusable `src/smolocr/data/` implementation + a documented CLI with **no implicit network, Drive or Modal operation**.
2. Synthetic fixtures and repeatable CPU pytest/Ruff runs, including reproducibility, deterministic manifests, corruption, split leakage, candidate near-duplicates, and recovery.
3. `docs/DATA_SOURCE_LEDGER.md` completed with **only verified** rights/revisions (and explicit unknowns). Source approvals remain Russell's; unknown sources stay blocked.
4. Example **small, local** build: annotated schema, manifest, accepted/rejected counts, checksums, verification command and representative CLI dry-run output. No actual training or population stats.
5. Updated handoff and learning log with tests, limits, evidence, proposed next operator task and changes requiring approval. Keep original `results/` and executed `notebooks/phase0b/` untouched. **Do not rewrite the main README story**; update progress only when a milestone has genuinely passed.

**Review commands to be implemented** (not evidence they already work):

```bash
uv sync --locked --group dev --extra data
uv run --locked --extra data pytest -q
uv run --locked ruff check .
# Example interface, to be created by Codex:
uv run --extra data python -m smolocr.data.cli prepare --source synthetic_lines --input tests/fixtures/data --output /tmp/smolocr_phase1a_demo --seed 0 --max-examples 20 --dry-run --license-ledger docs/DATA_SOURCE_LEDGER.md
uv run --extra data python -m smolocr.data.cli verify --output /tmp/smolocr_phase1a_demo
```

Use committed fixtures, not protected benchmark examples. The first command may require a refreshed lockfile if dependencies change. Show the actual commands/exit codes in the implementation PR.

**Gate 1A passes only if:** CPU data modules and test suite work; sample IDs/outputs are deterministic; errors and resume are tested; the archive can be verified on a separate local path; source/license unknowns are explicit and downloads are blocked by default; no uncontrolled external or paid-resource actions. A completed 1A does **not** mean the real 1B pilot is complete.

**Next after merge:** Russell authorizes named source revisions/quotas and an optional Drive staging path; the Colab agent runs the **CPU** 5k–10k pilot, records target/tiling percentiles and reviews at least 200 samples per task type *or marks the gate incomplete*; Codex audits the evidence before Phase 1 acceptance. [The pre-H100 plan](PHASE_0_2_PREPARATION_PLAN.md#phase-1--cpu-dataset-engineering-and-5k10k-pilot) contains the longer-run gate.

## Learning and recruiter presentation

The main README’s **“giving a language model eyes”** story is Russell’s chosen narrative and must not be rewritten by agents. Technical results belong in [results](../results/README.md); approachable concept explanations belong in [notebooks](../notebooks/README.md); detailed decisions, failures and engineering contracts belong here and in the [learning log](learning-log.md). Review and extend the educational material **collaboratively as work progresses**, not as a separate gate.
