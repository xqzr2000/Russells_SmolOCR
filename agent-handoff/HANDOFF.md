# SmolOCR · Current handoff for the next agent

**December 24, 2026 UTC · Phase 0 initial feasibility accepted. Phase 1A CPU code and fixture checks complete for Russell’s review. Phase 1B has not run.** This is the single current assignment. Start with [AGENTS.md](../AGENTS.md) and this file on live `main`. [Roles](README.md) · [Engineering contract](../docs/PHASE_1A_DATA_ENGINEERING.md) · [CPU replay](../docs/phase1a-example/README.md) · [Permissions](../docs/DATA_SOURCE_LEDGER.md) · [Phase 0–2 plan](../docs/PHASE_0_2_PREPARATION_PLAN.md)

## First actions for Russell and the Gemini-powered Colab agent

1. Confirm Russell merged [Phase 1A implementation PR #18](https://github.com/xqzr2000/Russells_SmolOCR/pull/18). [PR #17](https://github.com/xqzr2000/Russells_SmolOCR/pull/17) at [e5f3812](https://github.com/xqzr2000/Russells_SmolOCR/commit/e5f3812de98a06929755a8c3075ef639f34e5fd3) was the **plan**. [72a2047](https://github.com/xqzr2000/Russells_SmolOCR/commit/72a2047648537ca81066b2d382aca8a55d92c447) identifies the CPU code tested here. Check live main, open PRs, branch and uncommitted work. Pin the actual merged main SHA, including after a squash. If the implementation or approvals are missing, stay in planning. Russell reviews and merges every PR.
2. **Start on CPU.** Prepare a new notebook for Russell, with data, model, Drive and GPU controls off. Keep the executed Phase 0 notebooks untouched. After Russell authorizes the Colab session, record operator, UTC time, SHA, Python, uv, RAM, disk, hardware, working directory, commands, costs and deviations. Use local ephemeral disk under `/content`. From the pinned checkout run the following fixture checks. The sync installs dependencies. No dataset or model download is needed.

   ```bash
   git rev-parse HEAD
   uv sync --locked --group dev --extra data
   uv run --locked --extra data pytest -q
   uv run --locked ruff check .
   bash scripts/check_phase1a.sh
   ```

   Expect three accepted lines, one duplicate and one blank rejection, two shards, identical files on reversed input and a verified local copy. Compare environments if hashes differ. Stop on failed checks, preserve the output and ask Codex to investigate. A successful fixture replay is the safe stopping point without new source approvals.
3. **Discuss the real pilot with Russell and ChatGPT.** Name the exact revisions, files, original publishers, subsets, splits, export mappings, license evidence for labels, fonts, pages, images and derivatives, download sizes, quotas, sample allocation, review process and storage policy. Obtain separate approval for actual retrieval, local processing, any tokenizer/model assets and any Drive copy. All real sources are currently blocked. Keep HME100K excluded. Review the [JSON permission format](../docs/DATA_SOURCE_LEDGER.md#local-cpu-approval-format). Never reuse fixture permission for real data.
4. **Phase 1B needs an approved protocol and additional work.** Codex can implement missing release-specific export/conversion and measurement code in a PR before execution. The local readers accept [normalized JSONL](../docs/phase1a-example/README.md#input-contract-for-a-later-authorized-export). The current summary reports pixels and characters. It cannot measure tokenizer lengths or visual vectors. Keep the full pinned OmniDocBench v1.5 snapshot held out. Check related documents across splits and sources, supply verified benchmark IDs and image fingerprints, review near matches and record any gaps as **uncleared**.
5. **Only after approval**, run the bounded 5,000–10,000-example CPU pilot below. Preserve the original notebook, failures, settings, evidence and hashes. Codex independently checks outputs and opens a results PR. Russell decides whether to accept Phase 1. No silent retries, substitutions or claims of real-data readiness.
6. **A100 or L4 comes later.** If Colab offers a GPU for data preparation, use a CPU runtime. Phase 2 first requires reviewed model wiring and safety checks, then Russell's separate hardware and spending decision. Prefer A100-40GB for an approved training pilot. With L4, pause for a smaller memory-safe plan or defer. Record the hardware actually supplied and use the cleanup rules below. H100 remains locked.

## What Codex checked in Phase 1A

[CPU log](../docs/phase1a-example/cpu-review.txt) · [Manifest](../docs/phase1a-example/manifest.json) · [Tests](../tests/test_data_pipeline.py) · [Ticket walkthrough](../notebooks/README.md#following-one-ticket-through-the-data-pipeline)

- 125 passed, including 46 data tests. One optional Torch connector test skipped. Ruff passed. Two builds from five fictional tickets matched byte for byte. Codex inspected all three accepted pictures and verified a separate copy against 12 checksums. Manifest SHA-256 `b9e040dfbc3955ba93c3e5d8f330142ca81df904784c295330c7f06819d5b18d`.
- Synthetic lines and blocks render printable ASCII. The other adapters read supplied page rasters with PDF provenance, PubTabNet HTML or structure/cells, and UniMER-1M image/LaTeX pairs. Tests used generated inputs only. Recovery, changed configuration, corrupt files, conflicting labels, split leakage and near matches have CPU tests. See the [replay guide](../docs/phase1a-example/README.md) for precise limits.
- Full v1.5 annotation and image comparisons have **not** run. The checked-in baseline covers 50 crops across 48 pages. Every build reports `training_cleared=false`. The pipeline cannot establish data rights or visual correctness by itself.
- Colab, Drive, real-source downloads, training and Modal were unused in Phase 1A. USD 0 paid compute. No GPU or data authorization is implied by merging the code.
- Continue the [learning log](../docs/learning-log.md) and [notebook guide](../notebooks/README.md) as each question comes up. Discuss the difference between characters and tokens with ChatGPT before estimating any training cost. Preserve Russell's main README narrative.

## Decisions and authorship (binding)

- **Russell** defines research questions, priorities, spending and data permissions; operates/approves Colab; reviews and merges PRs. He agreed Phase 0's L4 results suffice as **initial feasibility**, authorized Phase 1A CPU data engineering, and will collaboratively refine educational materials while real work progresses.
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

## What the real pilot needs to measure

`configs/stage1.yaml` plans **1M** synthetic lines to align a vision/text projector. `configs/stage2.yaml` proposes **500k synthetic blocks + 100k olmOCR pages + 400k PubTabNet tables + 400k UniMER formulas = 1.4M unique examples**, trained for two epochs (**2.8M example-passes**). These are *proposed quantities*, not available/approved prepared records. `docs/training-cost.md` uses unmeasured image tile and target length assumptions, particularly **~3,000 tokens for an olmOCR page**. Phase 1 exists to measure them and prevent wasted H100 spend.

## Phase 1B evidence to collect after approval

Russell + Gemini-powered Colab agent select **exact source revisions**, validate licenses and origin of images, choose a bound of **5,000–10,000 actual examples** across authorized sources, and run a **CPU** pilot. Record counts per source/task, image width and height, tiling and visual-vector counts, target-token lengths, p50/p90/p95/p99/max, invalid and truncation rates, source/crop checksums, contamination candidates and **at least 200 inspected examples per task type** (or clearly mark the review incomplete). In particular test the unmeasured `olmocr_pages` token/cost assumption. Preserve original notebooks and archived logs. Codex replays/hashes evidence independently and opens a results PR. Do not escalate to GPU training based on unreviewed data.

## Drive workflow — durable approved preparation; local I/O on compute

**Russell has Google Drive available.** Its purpose in this project is an **optional persistent cache** for *approved, reusable, license-cleared* prepared dataset shards, made on CPU **before** H100 rental. We have **not** created/uploaded any dataset or folder during Phase 1A.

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
- **1A** · Local CPU implementation and fixture evidence ready for review. Confirm merge on live main. External export compatibility and permissions remain open.
- **1B:** **NOT EXECUTED.** No actual 5k–10k counts, token histograms, reviewed source rights or Drive cache.
- **2A/2B:** **NOT IMPLEMENTED / NOT VERIFIED.** Current connector/Modal scripts are partial, and `modal_apps/train.py` raises `NotImplementedError`.
- **H100 economic gate:** **NOT MEASURED**; USD 350 remains an envelope, not authorization. No direct Modal GPU launches.
- **Benchmark leakage:** The 50-crop Phase 0 manifest is not the full benchmark exclusion universe. An incomplete cross-dataset comparison must be recorded as **uncleared**, not zero overlaps.
- **Storage rights:** Separate rights for annotations, images, PDFs, derivatives and cloud storage. Unknown means blocked.

For any approved GPU session, end with a guarded `CONFIRM_UNASSIGN = False` cell. Russell opts in to `runtime.unassign()`. Record shutdown status and actual costs or mark them unknown. Never run the Modal entrypoints for a CPU or Colab check.

## Navigation

- [Project vision — preserve its narrative](../README.md)
- [Who We Are and collaboration process](README.md)
- [Phase 1A engineering contract](../docs/PHASE_1A_DATA_ENGINEERING.md)
- [Data-source license/authorization ledger](../docs/DATA_SOURCE_LEDGER.md)
- [Phase 0–2 master readiness plan](../docs/PHASE_0_2_PREPARATION_PLAN.md)
- [Phase 0 results](../results/README.md) and [original Colab notebooks](../notebooks/README.md)
- [Budget assumptions](../docs/training-cost.md), [original historic proposal](../docs/handoff.md), [learning log](../docs/learning-log.md)
