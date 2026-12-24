# SmolOCR — current agent handoff (source of truth)

**Status as of December 24, 2026: Phase 0 initial feasibility accepted; Phase 1A CPU engineering is NEXT and NOT implemented.** This is the **complete assignment for the next agent**, not a prompt template. Russell can simply direct Codex to this file. Check live main, outstanding PRs and authorizations before work; do not use a stale SHA to execute experiments.

**Planning base reviewed:** `main` at [`c8777a8`](https://github.com/xqzr2000/Russells_SmolOCR/commit/c8777a82025921a219e3a07940927cd3c64c1c66) (merged [PR #16](https://github.com/xqzr2000/Russells_SmolOCR/pull/16)). The new Phase 1A planning PR must be **reviewed and merged by Russell before Codex treats it as approved implementation scope**. Agents should pin the actual resulting merged SHA for all subsequent work.

## First actions for the next agent — no separate handoff prompt needed

1. Open this file on **current `main`**, [AGENTS.md](../AGENTS.md), [Phase 1A implementation specification](../docs/PHASE_1A_DATA_ENGINEERING.md), [source/license ledger](../docs/DATA_SOURCE_LEDGER.md), and [Phase 0–2 readiness plan](../docs/PHASE_0_2_PREPARATION_PLAN.md). Check recent PRs, working branch and uncommitted changes.
2. Confirm Russell has **merged the Phase 1A planning PR**. If not, stop at planning review. **Do not merge it yourself.**
3. **Codex owns the next coding PR.** Implement and test CPU-only deterministic dataset ingestion, validation, source/license enforcement, deduplication, reproducible sharding, verified resume and local-file CLI. Start with synthetic or authorized tiny fixtures; **do not fetch external datasets, mount Drive, rent GPU or run a Modal app**.
4. Run locked CPU tests and verify the fixture build twice, including different source listing order, corruption and interruption. Preserve command output as PR evidence. Update this handoff and learning log in the implementation PR; return the PR for Russell to review, not merge.
5. After Russell merges the implementation, **Phase 1B is a separate decision**: Russell may approve exact data source revisions, number of samples, licensing/storage terms, CPU Colab operation and Google Drive staging before any real-data 5k–10k pilot. Colab agent assists execution; Codex independently reviews.

## Decisions and authorship (binding)

- **Russell** defines research questions, priorities, spending and data permissions; operates/approves Colab; reviews and merges PRs. He agreed Phase 0's L4 results suffice as **initial feasibility**, accepted Phase 1A CPU data engineering next, and will collaboratively refine educational materials while real work progresses.
- **ChatGPT** plans, explains and reviews; **Codex** implements/tests and independently verifies logged evidence; **Gemini-powered Colab agent** prepares/troubleshoots notebooks with Russell, not as sole verifier; **Claude** authored initial repository and earlier educational docs. [Who We Are and credit](README.md#who-we-are) explain provenance.
- The latest main README **“SmolOCR: giving a language model eyes”** is Russell's chosen project story. **Do not rewrite or shorten it**: preserve his Mario Ops → VLM learning motivation, model-hosting accessibility vs training cost, narrative voice and front-page layout. Update only verified progress after milestones, and only when needed. Keep detailed measurements in [results](../results/README.md), conceptual explanations in [notebooks](../notebooks/README.md), technical plans in `docs/`.
- **No H100 training or spending**, no Colab GPU/downloads, no dataset upload, no PR merge is authorized by this plan. Current planned H100 envelope: **USD 350**, reported Modal spend **USD 0**.

## Verified evidence inherited from Phase 0

| Item | Verified outcome | Record |
| --- | --- | --- |
| Phase 0A evaluator | Pinned OmniDocBench v1.5 `91fe284...`, **50 crops from 48 pages** (17 text, 17 table, 16 formula), stable manifest hash `d56752e4f1c47742ae9994d8daf4250da9f7d2a070a95143bfe89092eda708ad`; CPU conversions/metrics tested | [PR #12](https://github.com/xqzr2000/Russells_SmolOCR/pull/12), [method](../docs/PHASE_0A_EVALUATION.md), [manifest](../results/phase0a-50.json) |
| Phase 0B baseline | Russell ran **PaddleOCR-VL, PaddleOCR-VL-1.6, Qwen3.5-0.8B, SmolDocling-256M** on 50 shared crops, **200 predictions**. Codex replayed all saved reports and errors on CPU | [PR #14](https://github.com/xqzr2000/Russells_SmolOCR/pull/14), [review](../results/phase0b/README.md) |
| Known scoring pitfall | Originally **0/17 Qwen** and **0/17 SmolDocling** table conversions; bounded wrapper-cleanup diagnostic recovered **16/17** and **14/17** respectively. Four structural failures remain; **original** scores unchanged | [audit](../results/phase0b/audit.json) |
| CPU verification | Final Phase 0 review: **79 passed**, one optional Torch test skipped; Ruff passed. Original executed notebooks/checksums retained | [test/evidence report](../results/phase0b/README.md) |
| Colab resource | **L4 with 22.03 GiB** because planned A100 unavailable; estimated **2.612 CU** including duplicate inference run, excluding overhead; final billing unknown | [Phase 0B review](../results/phase0b/README.md) |
| H100 training | **No custom SmolOCR weights trained; Modal H100 USD 0/350** | [budget ledger](../docs/training-cost.md) |

Phase 0 is **accepted for initial feasibility only**, not an A100/H100 speed test, population-level benchmark, CDM/mathematical-equivalence score, or final SmolOCR evaluation. Keep benchmark samples **held out**.

## Why the next PR is data engineering, not training

`configs/stage1.yaml` plans **1M** synthetic lines to align a vision/text projector. `configs/stage2.yaml` proposes **500k synthetic blocks + 100k olmOCR pages + 400k PubTabNet tables + 400k UniMER formulas = 1.4M unique examples**, trained for two epochs (**2.8M example-passes**). These are *proposed quantities*, not available/approved prepared records. `docs/training-cost.md` uses unmeasured image tile and target length assumptions, particularly **~3,000 tokens for an olmOCR page**. Phase 1 exists to measure them and prevent wasted H100 spend.

## Codex Phase 1A implementation assignment — exact scope

**Create a review-only implementation PR** from an up-to-date merged main. All reusable code belongs under `src/smolocr/data/`, with CPU-only CLIs/scripts and test fixtures. The full schema, source registry and test contract are in [Phase 1A specification](../docs/PHASE_1A_DATA_ENGINEERING.md); the requirements below are mandatory:

| Component | Deliverable and evidence |
| --- | --- |
| Source adapters | Local-path, revision-pinned readers/renderers for `synthetic_lines`, `synthetic_blocks`, `olmocr_pages`, `pubtabnet`, `unimer`. Implement offline fixtures first; missing revision/rights **fail closed** |
| Record schema | Stable SHA-derived `sample_id`; source+revision+native ID; task/split/target; raw/emitted image hashes, source file hash; dimensions; target hash; relative payload paths; license record, transform versions and schema/build IDs |
| Validators | Decodability, nonempty targets, task-conformant markup, image dimensions, crop bounds when applicable, source-asset alignment, malformed input rejection and **counted** skip/failure reasons |
| Decontamination | Exact IDs, file/pixel hashes and group-level train/val/held-out checks; fixed OmniDocBench v1.5 **entire benchmark** excluded from training; configurable perceptual-hash *candidate review* with source and threshold recorded |
| Storage | Deterministically ordered Parquet metadata + efficiently packed image archive/payload; bounded shard sizes; atomic `.partial` writes, versioned manifest, SHA-256 list, no overwrite of immutable builds, offline `verify`, safe resume after crash |
| CLI | Explicit `prepare / verify / summarize / --dry-run`, `--source --input --output --seed --max-examples --split --license-ledger`; no implicit network, Drive, GPU or Modal calls |
| Tests | Synthetic local fixtures: fixed seed/order independence, source failure, corrupt image, invalid HTML, duplicate ID/image, split leakage, candidate pHash collision, partial-write recovery, changed input/config refusal, artifact tampering |
| Evidence | `uv sync --locked --group dev --extra data` (refresh `uv.lock` if necessary), `uv run --locked --extra data pytest -q`, `uv run --locked ruff check .`; include actual outputs and tiny verified sample build, counts, hashes and known gaps |

**No Phase 1A success claim from stubs alone.** `modal_apps/data_prep.py` is an unimplemented Modal entrypoint, not a safe CPU shortcut. Keep `src/smolocr/eval/` and Phase 0 outputs intact; do not download/commit unknown-rights images. The candidate dataset ledger [here](../docs/DATA_SOURCE_LEDGER.md) has **unverified** permissions by default—Codex documents its findings and Russell separately decides on any actual retrieval or Drive copy.

### Next source review and pilot after implementation (not authorized now)

Russell + Gemini-powered Colab agent select **exact source revisions**, validate licenses and origin of images, choose a bound of **5,000–10,000 actual examples** across authorized sources, and run a **CPU** pilot. Record counts per source/task, image width and height, tiling and visual-vector counts, target-token lengths, p50/p90/p95/p99/max, invalid and truncation rates, source/crop checksums, contamination candidates and **at least 200 inspected examples per task type** (or clearly mark the review incomplete). In particular test the unmeasured `olmocr_pages` token/cost assumption. Preserve original notebooks and archived logs. Codex replays/hashes evidence independently and opens a results PR. Do not escalate to GPU training based on unreviewed data.

## Drive workflow — durable approved preparation; local I/O on compute

**Russell has Google Drive available.** Its purpose in this project is an **optional persistent cache** for *approved, reusable, license-cleared* prepared dataset shards, made on CPU **before** H100 rental. We have **not** created/uploaded any dataset or folder through this planning update.

**Working location:** Codespaces/local CPU or Colab `/content` for source downloads (once approved), rendering, normalization and bundling. **Proposed persistent path** (not asserted to exist): `MyDrive/smolocr_data/phase1/<source>/<revision>/<build-id>/` with immutable `metadata/*.parquet`, `images/*.tar[.zst]`, `manifest.json`, `integrity.sha256`, `permissions.json`, `validation_summary.json`, plus a completion marker written **last** after verification. Save **small execution logs** under `MyDrive/smolocr_runs/<timestamp>_<short-sha>/`. No thousands of loose small image files on Drive.

**Reuse:** copy archive bundles from Drive to local ephemeral disk first; verify each SHA-256 and unpack locally. Avoid reading a sample at a time from `drive.mount()` (official [Colab Drive guidance](https://research.google.com/colaboratory/faq.html)). **Modal H100 cannot be assumed to mount Drive:** later stage/transfer approved bundles to a Modal-accessible Volume/object store/worker disk in a **separate approved CPU-side transfer**, measure bytes and transfer time/cost, then validate hashes again. Storage costs, quotas and actual performance must be measured; savings are a hypothesis until tested. Never cache content whose usage/storage rights remain unclear.

## A100-40GB versus L4 — no silent substitution

| Work | Plan | If only L4 allocated |
| --- | --- | --- |
| **Phase 1A CPU pipeline** | Use CPU **without allocating GPU** | **Proceed on CPU**; there is no reason to spend L4 time |
| **Phase 1B CPU data pilot** | Use Colab CPU and optional approved Drive staging | CPU continues; any GPU-dependent subprocess needs separate approval |
| **Phase 2A limited model checks** | CPU tests then optionally narrowly approved model-load checks | L4 may be useful for **small** forward-only tests or 360M checks if actual headroom permits; report limits |
| **Phase 2B projector/smoke pilot** | **A100-40GB preferred** after code/evidence approval | Request a **separate, smaller L4 scope** (e.g. connector-only/360M) *or wait for A100*; do not claim equivalent evidence |
| **H100** | Separate later timing-probe PR and budget authorization | Not authorized, not replaced by L4/A100 results |

The prior L4 had **22.03 GiB**. A full 2.1B training pipeline, activations and optimizer state may exceed L4 memory: never assume it fits. Any authorized GPU run must log exact device, VRAM, free RAM/disk, configuration, revisions, failure/OOM, wall-time/CU and shutdown; no hidden batch, resolution, precision or dataset changes. A100-80GB requires separate approval after measured memory evidence.

## Current gates, risks and standing prohibitions

- **0A, 0B:** Initial feasibility **accepted with limitations**. Original vs diagnostic results remain distinct.
- **1A:** **NOT IMPLEMENTED / NOT PASSED.** Unknown data licenses, no deterministic real-source processing or local build evidence yet.
- **1B:** **NOT EXECUTED.** No actual 5k–10k counts, token histograms, reviewed source rights or Drive cache.
- **2A/2B:** **NOT IMPLEMENTED / NOT VERIFIED.** Current connector/Modal scripts are partial, and `modal_apps/train.py` raises `NotImplementedError`.
- **H100 economic gate:** **NOT MEASURED**; USD 350 remains an envelope, not authorization. No direct Modal GPU launches.
- **Benchmark leakage:** The 50-crop Phase 0 manifest is not the full benchmark exclusion universe. An incomplete cross-dataset comparison must be recorded as **uncleared**, not zero overlaps.
- **Storage rights:** Separate rights for annotations, images, PDFs, derivatives and cloud storage. Unknown means blocked.

**After implementation**, Codex reports exactly which adapters/rights and tests really work, which remain stubs, sample counts and artifact hashes, CPU commands, open failures and recommended Phase 1B operator actions. Update this file and [learning log](../docs/learning-log.md) in the same PR. Do **not merge**. Russell decides whether to accept the code, approve any real downloads, use Drive, or authorize Colab work.

## Navigation

- [Project vision — preserve its narrative](../README.md)
- [Who We Are and collaboration process](README.md)
- [Phase 1A engineering contract](../docs/PHASE_1A_DATA_ENGINEERING.md)
- [Data-source license/authorization ledger](../docs/DATA_SOURCE_LEDGER.md)
- [Phase 0–2 master readiness plan](../docs/PHASE_0_2_PREPARATION_PLAN.md)
- [Phase 0 results](../results/README.md) and [original Colab notebooks](../notebooks/README.md)
- [Budget assumptions](../docs/training-cost.md), [original historic proposal](../docs/handoff.md), [learning log](../docs/learning-log.md)
