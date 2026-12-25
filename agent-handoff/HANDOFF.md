# SmolOCR · Current handoff for the next agent

**December 25, 2026 UTC · Phase 1A CPU replay independently verified. Russell decides acceptance. Next task is Phase 1B planning.** No real pilot, Drive dataset staging, GPU run or training is authorized. Read [AGENTS.md](../AGENTS.md) and this file on live `main`. Check the working branch, uncommitted changes, merged reviews and open PRs before relying on any SHA below.

[Roles](README.md) · [Phase 1A replay review](../results/phase1a/README.md) · [Engineering contract](../docs/PHASE_1A_DATA_ENGINEERING.md) · [Local CLI](../docs/phase1a-example/README.md) · [Source ledger](../docs/DATA_SOURCE_LEDGER.md) · [Phase 0–2 plan](../docs/PHASE_0_2_PREPARATION_PLAN.md)

## What has been verified

- [PR #17](https://github.com/xqzr2000/Russells_SmolOCR/pull/17) defined the contract. [PR #18](https://github.com/xqzr2000/Russells_SmolOCR/pull/18) merged the implementation at [ef64747](https://github.com/xqzr2000/Russells_SmolOCR/commit/ef6474758bcf118a39d4df70511e03cf6025494a). Russell and the Gemini-powered Colab agent completed [the CPU replay](../notebooks/phase1a/03_SmolOCR_Phase1A_FixtureReplay_CPU.ipynb) at that commit. Preserve the original notebook and ZIP. Repeating that Colab session is unnecessary.
- Codex verified the four archived files and reran both Python 3.12.14 and 3.13.18 locally. Each had 125 passing tests and one optional Torch skip. Ruff passed. Five fictional tickets produced three accepted rows, one blank and one duplicate rejection. Both local builds reproduced all 12 checksums for their respective versions. Read the [digest explanation and commands](../results/phase1a/README.md) before investigating any future mismatch.
- The build ID includes the Python version. Use the exact reference environment for byte comparisons. For a second environment compare decoded records and image payloads, document differences and stop if unexplained. The notebook wrote small logs to Drive and left the runtime assigned at export. Later release and Colab cost are unknown. Reported Modal spend remains USD 0.
- No actual dataset rights, upstream export mappings, full benchmark exclusion, training readiness or real token distributions have been established. The [five local readers](../docs/phase1a-example/README.md#input-contract-for-a-later-authorized-export) expect reviewed JSONL and local assets. The current CLI counts characters. All builds remain `training_cleared=false`.

## First actions for Phase 1B

1. **Russell and ChatGPT** review the Phase 1A evidence and agree on a bounded CPU pilot protocol. [Results PR #19](https://github.com/xqzr2000/Russells_SmolOCR/pull/19) merged at [3f5bd6b](https://github.com/xqzr2000/Russells_SmolOCR/commit/3f5bd6bcac49e27115a858ddecb54254d8ab4fda). Prepare a separate plan PR covering the decisions below. Ask Russell about unresolved rights, quotas and resource choices. Never assume an approved source or dataset download.
2. **Codex** checks the proposal and prepares a separate measurement PR with offline tests once the scope is agreed. Verify release-specific conversions, pinned tokenizer asset hashes, prompt and special token handling, the exact tiling rule and sequence accounting. Use synthetic inputs until Russell approves specific assets. Preserve [the prior budget assumptions](../docs/training-cost.md) for comparison.
3. **Russell and the Colab agent** operate only the approved CPU notebook at the exact merged SHA after the plan and tooling are ready. Use local `/content` for processing. A fixture-only check may run straight through after setup. Keep source and model retrieval, external writes and paid compute separate and explicit. Never run a historical notebook as the pilot.
4. **Codex** independently replays the statistics and checks hashes, discrepancies and exclusions from the original notebook and logs. Submit a results PR for Russell. Update the [results](../results/README.md), [walkthrough](../notebooks/README.md), [learning log](../docs/learning-log.md) and this handoff together. For example, report how many approved pages exceed 4,096 positions and walk through one example showing where those positions went. Keep predictions and measurements separate.

### Decisions to put in the next plan

| Decision | Recommended scope | Stop or report incomplete when |
| --- | --- | --- |
| Sources and rights | Select exact revisions, file and sample caps, task quotas, splits and export mappings for 5,000–10,000 total attempts. Record terms, publisher, attribution, original image/PDF and derivative rights, and Russell’s explicit retrieval decision in the [ledger](../docs/DATA_SOURCE_LEDGER.md). Exclude HME100K. | A source is unpinned or rights are unclear. Leave it blocked and revisit the plan before substituting anything. |
| Measurement | Pin the [configured base tokenizer and preprocessing](../configs/model.yaml). Count prompt, tag, visual, target and boundary positions separately before truncation. Validate the proposed 256 vectors per 512-pixel tile and report overflows against 4,096 positions. Test the 3,000-token page assumption only with authorized olmOCR pages. | Only character counts or estimated lengths exist, or tokenizer/tiling behavior is unresolved. |
| Leakage | Keep all OmniDocBench v1.5 held out. Review the full pinned ID, image and crop index, related document groups and cross-source near matches. Use the CLI’s local benchmark and exclusion options after authorization. | Only the 50-crop subset is checked, fingerprint coverage is partial or candidates remain unresolved. Keep coverage **uncleared** and block training. |
| Inspection | Predefine a reproducible inspection sample spanning each source, length tails and difficult cases. Record visual quality, label alignment, markup errors and counts. | Fewer than 200 examples per task type are inspected or failures have no disposition. |
| Storage and cost | Default to local CPU disk. Decide quotas, time limit, logs, access, retention and optional cache permission separately. Measure bytes, elapsed transfer and retrieval integrity. | No clear storage rights, disk headroom, approval or checksum match. Do not copy a dataset to Drive. |

## Decisions and authorship (binding)

- **Russell** defines research questions, priorities, spending and data permissions; operates/approves Colab; reviews and merges PRs. He accepted Phase 0 for initial feasibility and authorized Phase 1A CPU data engineering.
- **Codex** implements, tests and verifies evidence. Codex writes both educational READMEs in each milestone PR with meaningful findings. Follow the [writing conventions](../docs/WRITING_CONVENTIONS.md) for readers with basic programming skills and limited ML experience, and for future employers looking for evidence of Russell’s decisions.
- **Russell** has final editorial authority. After several related merges or a completed phase, Russell and **ChatGPT** discuss progress, what Russell learned and the next research questions. ChatGPT leads research and planning and edits the guides and plan as needed. This post-merge review does not delay routine PRs.
- The **Gemini-powered Colab agent** prepares and troubleshoots notebooks with Russell. Codex checks the exported evidence independently. **Claude** authored the initial repository and earlier educational material. See [Who We Are](README.md#who-we-are).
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

**Russell has Google Drive available.** Its purpose in this project is an **optional persistent cache** for *approved, reusable, license-cleared* prepared dataset shards, made on CPU **before** H100 rental. The Phase 1A export shows only a small evidence archive under `MyDrive/smolocr_runs/phase1a_20261225T013059Z/`. Dataset cache creation and uploads remain unapproved.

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
- **1A** · CPU implementation merged. Colab replay and two local reproductions verified. Confirm Russell’s acceptance and the merged results review on live main.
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
- [Phase 0 and 1A results](../results/README.md) and [original Colab notebooks](../notebooks/README.md)
- [Budget assumptions](../docs/training-cost.md), [original historic proposal](../docs/handoff.md), [learning log](../docs/learning-log.md)
