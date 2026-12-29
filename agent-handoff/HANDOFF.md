# SmolOCR — Current complete agent handoff

## Current assignment · Replay the merged CPU changes and complete scoring CI

[PR #42](https://github.com/xqzr2000/Russells_SmolOCR/pull/42) merged at [32bc4d8](https://github.com/xqzr2000/Russells_SmolOCR/commit/32bc4d817d9276bb6c06187e403bdcda0c5a1951). Russell and the Colab agent completed the Step 1A CPU replay. Codex reviewed the [original run evidence, local reproduction and proposed next check](../docs/STEP2_PREFLIGHT_REVIEW.md). Pack B v2 had three L4 updates and a failed summary. Its formula label was mismatched. A direct one-image inference check remains open.

Russell merged [#43](https://github.com/xqzr2000/Russells_SmolOCR/pull/43) and [#44](https://github.com/xqzr2000/Russells_SmolOCR/pull/44). The combined revision is [249cbc3](https://github.com/xqzr2000/Russells_SmolOCR/commit/249cbc3089b30cfeba00b1ba4f9040acf367b7d3). The [December 29 evidence](../results/colab-2026-12-29/README.md) and [notebook guide](../notebooks/README.md#8-what-did-the-summary-leave-out) distinguish the original runs from the local repairs. Notebooks 06–08 are sanitized reading copies.

### Next discussion with ChatGPT

**Paused at Russell's request after the December 28 review; no new experiment is being started.** The most recent reviewed `main` was [`14f5f61`](https://github.com/xqzr2000/Russells_SmolOCR/commit/14f5f6159eab740c5a5a25258712e893bac53415), the merge of [PR #45](https://github.com/xqzr2000/Russells_SmolOCR/pull/45). This editorial checkpoint proposes [the learning guide's evidence ladder](../notebooks/README.md#9-from-running-code-to-evidence-of-learning); review and merge the documentation PR before treating its wording as accepted. Do not infer that any proposed experiment ran.

**When Russell says "Continue SmolOCR":** check live `main`, open PRs and this handoff first. Antigravity owns the **small read-only CPU scoring Actions CI** (demonstrate a deliberately failing scorer and the passing fix). In parallel, the Gemini Colab agent can reproduce the **corrected 1,200-example generator** on CPU at the exact merged SHA; Codex independently audits the exported manifest, task/family distributions, tag coverage, image hashes and discrepancies. If a verified tokenizer cache is unavailable, report the blocker rather than silently substituting byte-count simulation. Keep held-out answers private.

After the CI and CPU replay, Russell and ChatGPT will **discuss** a separate prompt-only inference protocol: one verified generated training image, no supplied answer, real joined model, batch one, one tile, at most 16 new tokens, **zero updates** and a proposed hard ten-minute session limit. Confirm approval for any *fresh* model asset retrieval and transfers; ordinary scoped Colab compute itself is already pre-approved. Save hardware, precision, actual repo/asset hashes, raw generated output, stop reason, latency, memory, usage and release confirmation. This is a **proposal, not approval of a new run or proof of OCR**.

**Only after successful inference and another reviewed plan:** consider a 32-example, correctly labeled overfit check with paired untrained/trained generations and visual controls (blank and mismatched images). Use a separately specified development set for familiar-template versus unseen-template checks; preserve the 200 generated held-out examples and OmniDocBench for later. A training loss from different examples is not a learning curve. No adapter-training run, full fine-tune, real-data acquisition or H100 allocation is authorized by this documentation update.

**Still blocked or unverified:** all five external data sources, complete benchmark isolation, near-duplicate review, GPU restart, joined-model prompt-only inference and actual OCR quality. Reported Modal H100 spend remains USD 0 of the USD 350 envelope.

### Colab-first standing execution decision (Russell, December 28, 2026)

- **Pre-approved compute:** Colab CPU, T4, L4 and A100 for scoped SmolOCR development, validation and bounded experiments; no further per-session Colab GPU approval questions. Each experiment still follows a merged plan, records actual runtime and GPU, and has explicit time/steps/sample/memory safeguards. Colab credits/usage are not unlimited; record actual use where available.
- **Availability fallback:** Prefer A100 for demanding full-size rehearsals; if unavailable, try L4, then T4, with *smaller memory-safe probes*, supported precision and clearly labeled limitations. CPU work can proceed regardless. An L4/T4 substitute does **not** satisfy an A100 full-size acceptance gate by assumption.
- **Efficiency/roles:** Use Colab (Gemini-assisted) for full tests, synthetic-data generation, model loading, training and resource measurements. Codex writes and debugs focused changes/tests, then independently reviews archived Colab evidence instead of repeatedly reproducing expensive execution with reasoning tokens. Keep a small automatic CPU CI regression check; retain Antigravity's targeted fixes and Claude's periodic review.
- **Unchanged gates:** PR #41 covers scoped CPU engineering and fixture checks only. No automatic model/tokenizer downloads, third-party datasets, Drive transfers, H100/Modal spend or full training outside the approved milestone. The earlier phrase “each L4/A100 session needs approval” is superseded **only for Colab compute**.

### Whose turn is it

| Turn | Who | Do this | Leave this in the repo |
| --- | --- | --- | --- |
| **1. Done** | **ChatGPT and Russell** | Plan merged in #41 | See the [plan](../docs/COLAB_FIRST_TRAINING_READINESS_PLAN.md) |
| **2. Local checks done** | **Codex** | Step 1A implementation and tiny CPU checks | [Evidence and replay commands](../docs/STEP1A_CPU.md) |
| **3. Merged** | **Russell** | Step 1A merged in #42 | See the SHA above |
| **3a. Reviewed** | **Colab agent, then Codex** | CPU replay and independent review complete | 265 passed, 18 skipped in Colab. Review the separate preflight fixes. |
| **4. On resume · pending** | **Antigravity** | Implement **1B small read-only CPU scoring CI** | Separate PR showing an intentional scorer failure then a pass; update handoff |
| **5. On resume · pending in parallel** | **Colab agent**, then Codex | Replay the [revised generator](../docs/STEP1C_FIXTURES.md) on Colab CPU with a verified cache. | Record the merged SHA, split, family and tag counts, manifest hash and deviations. Keep test targets sealed. |
| **6. Periodic review** | **Claude**, when Russell requests | Periodic review of current merged code and risk gates | Dated report under `agent-handoff/reviews/` |

### Step 1 status

The [runner](../src/smolocr/model/runner.py) updates only the adapter and spatial tags. All 17 preprocessing tests passed locally with the verified cache. The [revised generator](../src/smolocr/data/procedural.py) produced 1,200 accepted images locally. Colab GPU inference on merged code and OCR quality remain unverified.

### The order after step 1

The model work is the project. Statistics sits beside it, because we need to know whether a gap between scores is real or could be luck.

| Step | Model work | Compute | Move on when |
| --- | --- | --- | --- |
| 1 | GPU-ready code and a small automatic check | CPU, prefer Colab for larger suites | Both items above are done |
| 2 | Load the real weights and run one image | Colab A100/L4; T4 reduced probe if needed | Memory and speed measured on the actual hardware after separate weight-download approval |
| 3 | Overfit a few dozen generated examples, then train only adapter and tags | Colab A100/L4; bounded T4 fallback | It reads unseen generated images better than the untrained adapter |
| 4 | Rehearse full fine-tuning, 360M first, then 1.7B | Colab A100 preferred; L4/T4 can run *limited* rehearsal only | Full-size configuration survives stop/resume and fits on the hardware actually tested |
| 5 | Score SmolOCR on the same 50 images | Colab A100/L4; T4 if feasible | Gap to baselines reported with uncertainty and hardware recorded |
| 6 | Short H100 timing test, then a separate training decision | H100/Modal, locked | Russell separately approves cost |

**Statistics, any time before step 5.** Use [`scores.csv`](../results/phase0b/scores.csv), which has one row per image and model, and no model answers. Filter on `scoring`, because 50 answers appear twice. Start with one question: PaddleOCR-VL-1.6 averaged 0.9438 on tables and the older version 0.7873, on the same 17 tables. Is that gap real or could it be luck, and how many tables would settle it? Russell works through it first with ChatGPT explaining, and agents check the arithmetic afterwards.

T4 lacks native bf16 support, so keep it to small side jobs. Before step 4, verify the actual 360M tokenizer and model against the new width check ([review finding](reviews/2026-12-25-before-connecting-the-model.md#can-wait)).

### What Russell has decided

| Request | Status |
| --- | --- |
| Train the adapter first on simple images we generate ourselves | **Yes**, December 28, 2026. This settles the data choice, not a training run. Use text, tables and formulas we make, with no outside passages |
| Publish the per-image scores without model answers | **Yes**, December 28, 2026 |
| Local 6A cache, December 29, 2026 | Russell approved 12 pinned preprocessing files. Codex verified 2,140,703 bytes. |
| Download the pretrained weights, about 8.0 GB, before step 2 | Colab reported approval and retrieval for its earlier run. Confirm scope for fresh downloads and any transfer before the next protocol. |
| Colab CPU/T4/L4/A100 sessions | **Standing pre-approval**, December 28, 2026. No repeated session requests; runs remain bounded and evidence logged, with fallback A100 → L4 → T4 on availability |
| Model/dataset downloads and Drive transfers | **Separately gated** even when Colab compute is pre-approved |
| Any real data source or H100/Modal use | Not approved; H100/Modal requires an explicit separate spending decision |

Generated images can show that the model learns. They cannot show that it reads real documents.

### Step 1 original plan choices — progress versus approval

1. **Synthetic dataset:** the originally proposed 1,200-example split (800 train / 200 validation / 200 held-out) has been generated with the *revised* code **locally on CPU**: 1,200 accepted, 395 / 95 / 95 multi-tile across the splits, all nine tags reachable under the cap exercised. The first Colab generator was flawed; **the corrected version still needs independent Colab CPU replay**. See [dataset evidence](../docs/STEP1C_FIXTURES.md).
2. **Optimizers and bounds:** [Step 1A infrastructure](../docs/STEP1A_CPU.md) has a guarded CPU resume path. The earlier example learning rates (adapter AdamW `3e-4`, tag-row SGD `1e-3`) remain **provisional**, not approval for a GPU learning experiment. GPU stop/resume and OCR performance remain unverified.
3. **PR division:** 1A code merged in #42; 1C generator correction merged in #43; preprocessing repair merged in #44; reviewed notebook/results narrative merged in #45. **Step 1B scoring Actions CI remains open.** Keep the Colab operator's outputs separate from Codex's local verification. Russell reviews each PR before merging.

## Historical Step 1 connection record (PRs #37 and #38, merged)

The following records describe earlier decisions and limits at the dates shown. See the current assignment above for later evidence.

The order table in this record used an earlier numbering. Use the [current order](#the-order-after-step-1).

[PR #37](https://github.com/xqzr2000/Russells_SmolOCR/pull/37) merged at [3cc47be](https://github.com/xqzr2000/Russells_SmolOCR/commit/3cc47bef777cb8748e2c91077e75247a0f585746) and [PR #38](https://github.com/xqzr2000/Russells_SmolOCR/pull/38) merged at [006ead8](https://github.com/xqzr2000/Russells_SmolOCR/commit/006ead8). [Step 1 CPU evidence](../results/phase1b-connection/README.md) is accepted on `main`: **9/9 connection tests passed** (0 skipped, `torch 2.16.0+cpu`, `transformers 5.27.1`), **246/265 full CPU `pytest` passed** (19 expected offline/optional skips), **239/248 locked `uv` `pytest` passed** (9 skips), and **`ruff check .` passed**. **No Step 2+ plan, GPU run, or model-weight download is approved yet.**

**Team & documentation standing rules updated:** **Antigravity** (Google's coding agent, separate from the Colab agent) now joins the team for implementation, debugging, CPU/Colab-adjacent verification and PR/handoff work (see [AGENTS.md](../AGENTS.md) and [Who We Are](README.md#who-we-are)). **Protect Russell's narrative:** keep root `README.md` strictly progress-only (do not edit narrative), and **ask Russell questions first before updating `results/` or `notebooks/` subfolder READMEs**.

**Approved design decisions from the [merged plan](../docs/PHASE_1B_CPU_MODEL_CONNECTION_PLAN.md)**

- **A — Input-only spatial tags.** Initialize 65 distinct seeded tag rows at a scale comparable to base embeddings. Train the adapter and **only present tag rows**; retain original SmolLM2 base token embeddings and tied output head **frozen, untouched and 49,152-wide**, despite the tokenizer's 66 registered markers (49,218 IDs). Route all 65 tags through a separate **input-only** table; the remaining image marker is a visual placeholder. **No marker output classes** may be scored or generated. Text-loss gradients may reach present tag inputs *through the frozen decoder*, never through output-marker classes. Under the provisional four-local-tile cap, only nine distinct tag identities may arise across layouts; a one-tile image uses only the overview tag. Later adapter-training proposals must contain split images and report which tags actually trained.
- **B — Normalized spatial features.** Use SigLIP2's final post-layer-normalized `last_hidden_state`, **never pooler output**. Add trainable `LayerNorm(1152)` **before** the existing 2×2 patch merge and MLP. A quality benefit has **not** been established.

| Order | Work | Status and authorization |
| --- | --- | --- |
| **1-plan** | Russell reviews/merges the **documentation-only** CPU integration milestone plan | Merged in #37 (`3cc47be`) |
| **1-implement** | After plan merge, Codex implements findings 1–4 and Antigravity verifies connected small **random-weight** vision → adapter → decoder on local CPU (gradients, visual/tile sensitivity, generation, checkpoint parity, full tests and Ruff) | **Merged in #38 (`006ead8`).** Real-tokenizer parity and pretrained bytes remain open. USD 0 paid compute |
| **2** | Future pretrained-image check and memory measurement on L4 | **Not approved.** Separate exact download + compute approval, limits and merged Step 1 evidence required |
| **3** | Future small adapter-plus-tag training on our own split/tiled images | **Not approved.** Must report observed/updated tag IDs and receive separate approval |
| **4** | Future full fine-tuning rehearsal on A100-40GB | **Not approved** |
| **5** | Future short H100 throughput/pricing probe, then separate training decision | **H100 locked**; original gates and budget apply |

**Step 1 exit status:** all five user-requested deterministic CPU proofs passed and merged in #38: (1) gradients only to adapter and present tags and original SmolLM2 weights bitwise unchanged after a step; (2) distinct, scale-matched seeded tags; (3) image and two-tile swap change the output scores; (4) prompt-only generation without an answer; (5) adapter/tag-only checkpoint save/reload score parity. Numerical dtype and causal-loss risks were verified on CPU and `configs/phase1b-weights.json` records **metadata-only** expected pretrained weight filenames, sizes and SHA-256 without fetching files. Real-tokenizer parity (17 skipped 6A-cache tests) and pretrained weight downloads remain honestly flagged as open. Do not claim OCR accuracy from random weights.

**Strict prohibition:** No model-weight or tokenizer downloads, real data, Colab, GPU, Modal, spending, Drive transfers, training or new rights clearance are authorized until a new scoped plan is merged and Russell gives separate approval. Do not activate the future L4/A100 stages or change original model output-head weights. Read `AGENTS.md` and the merged plan at the exact current commit before any implementation.

**Still open alongside the CPU model connection:** fictional readability/legibility comparisons under downscaling and permissions/formats for all five blocked real data sources. Neither is approved for new source acquisition here. Phase 1B real-data PR 6 remains gated.

## Phase 1B PR 6B · CPU input contract merged in PR #33

[Planning PR #32](https://github.com/xqzr2000/Russells_SmolOCR/pull/32) merged at [5c58f44](https://github.com/xqzr2000/Russells_SmolOCR/commit/5c58f44c520bae28422095d8876dd6174cb98fca) after [PR #31](https://github.com/xqzr2000/Russells_SmolOCR/pull/31). Codex implemented Russell and ChatGPT’s [four decisions](../docs/PHASE_1B_PREPROCESSING_CONTRACT.md) at [863382e](https://github.com/xqzr2000/Russells_SmolOCR/commit/863382ebca60611c4acd1d963ff5d61bf67a5f48). [Results PR #33](https://github.com/xqzr2000/Russells_SmolOCR/pull/33) · [Evidence and replay](../results/phase1b-preprocessing/README.md) · [diagnostic](../results/phase1b-preprocessing/diagnostic.json) · [configuration](../configs/preprocessing.yaml) · [image tests](../tests/test_preprocessing.py) · [sequence tests](../tests/test_preprocessing_sequence.py).

- **Done on CPU.** Version 1 preserves aspect ratio under the 2,048 ceiling, pads on white and normalizes every tile. All 56 tiles in 16 fictional attempts matched the pinned SigLIP2 processor within 0.000001. The 2×2 MLP produced 256 positions per tile on numbered synthetic patches. No weights or learned features.
- **Budget finding.** The provisional four-local-tile setting plus one overview took 4,291 positions with 3,000 answer IDs. Two locals fit at 3,777 after halving both image dimensions. No automatic fallback. The four overflows, empty answer and reserved marker have explicit rejection records. No quality threshold or real distribution follows.
- **Labels.** Explicit BOS, registered image IDs, independently encoded task prefix with LF, separate answer IDs, EOS. Only answer and EOS enter the loss. Left and right padding and the one-position causal shift passed. A 4,096-position case fit and 4,097 was rejected intact.
- **Audit.** 75 focused passes with byte-identical replays of 6A and 6B. Broader environment 160 passes and six skips. Unverified here are the two PyArrow suites, optional marimo rendering and full locked tests and Ruff. Offline sync stopped on Pillow and grpclib. Claude [later ran both](reviews/2026-12-25-before-connecting-the-model.md#what-claude-ran) with network access. Zero new asset or dependency downloads, USD 0 paid compute. No real data, weights, training, Colab, Drive, WSL2 transfer, GPU or Modal.

**Next agent.** Verify live main, local changes and open PRs. Read [AGENTS.md](../AGENTS.md), this handoff, the [plan](../docs/PHASE_1B_RESEARCH_PLAN.md) and [source ledger](../docs/DATA_SOURCE_LEDGER.md). Follow the [current next step](#next-discussion-with-chatgpt), and implement only a merged milestone plan. No new downloads are authorized. Check rights, mapping, access limits and complete benchmark isolation before any separately approved execution. [Real-data PR 6](#exact-next-assignment--phase-1b-pr-6-is-gated), expansion, storage, transfers and training stay blocked.

## Phase 1B PR 6A · CPU evidence merged in PR #31

Russell and ChatGPT agreed on the [bounded assignment](../docs/PHASE_1B_CPU_PARITY_CHECK.md) merged in [PR #30](https://github.com/xqzr2000/Russells_SmolOCR/pull/30) at [126c4a6](https://github.com/xqzr2000/Russells_SmolOCR/commit/126c4a636cbbd4a180d0e8a78995ba1fbcde3cd7). [Results PR #31](https://github.com/xqzr2000/Russells_SmolOCR/pull/31) · [Implementation 8afcbbe](https://github.com/xqzr2000/Russells_SmolOCR/commit/8afcbbe19be9d50c58d831318c2def6af3e5fdb7) · [evidence and commands](../results/phase1b-parity/README.md) · [diagnostic](../results/phase1b-parity/diagnostic.json) · [tests](../tests/test_phase1b_parity.py).

- **Done on CPU.** Codex verified 12 files and registered 66 atomic markers on the base tokenizer. Fixed prompts took 3, 2 and 3 IDs. Some joined strings changed IDs. Two hash seeds reproduced the same report. The original [simulation](../results/phase1b-fixtures/README.md) remains unchanged.
- **6A finding.** The nanoVLM factory default and configuration produced one versus 17 tiles for a 512 square. The latter costs 4,369 positions at 256 placeholders plus one tag per tile. SigLIP2 and the tiled path used different scaling. The 4×4 upstream and 2×2 proposed projectors produced 64 and 256 positions on synthetic tensors. No pretrained visual embeddings. On seven tiles our explicit BOS/answer/EOS experiment fit 2,292 answer IDs. The collator discarded 2,293. The assembly and mask are diagnostic choices.
- **Audit.** 44 focused passes including offline replay. Broader environment 146 passed with five skips. Locked sync and Ruff could not run offline. PyArrow suites and optional marimo render remain unchecked here. [Transfer ledger](../results/phase1b-parity/transfer.json) records 92,645,136 file bytes, 94,093,627 including the Git pack. Additional paid compute USD 0. No weights, real-source or benchmark downloads, Drive, WSL2, Colab, GPU or Modal. No additional download authorization follows from this check.
- **Follow-up.** PR #32 settled the provisional CPU design. Keep the 6A observations and earlier simulation intact as separate controls.

[Who We Are](README.md#who-we-are) · [Phase 1A evidence](../results/phase1a/README.md) · [Source ledger](../docs/DATA_SOURCE_LEDGER.md) · [Model configuration](../configs/model.yaml) · [Educational guide](../notebooks/README.md)

## Verified history and limitations

- Phase 1B PR 5 ([GitHub #26](https://github.com/xqzr2000/Russells_SmolOCR/pull/26)) · Base [ecc67c2](https://github.com/xqzr2000/Russells_SmolOCR/commit/ecc67c2d258063f7ef1866420594570ac40a7bb7), merge of [PR #25](https://github.com/xqzr2000/Russells_SmolOCR/pull/25). [Implementation 8c2b106](https://github.com/xqzr2000/Russells_SmolOCR/commit/8c2b106a2eb628fac5e955a40b904c2cd0c5be0b) · [evidence and commands](../results/phase1b-pilot/README.md) · [tests](../tests/test_pilot.py). Codex measured 23 lengths in 25 fictional attempts, stored 22 diagnostic records, kept one overflow and listed 66 pending pairs. Pause after a rejection and resume reproduced 32 files. The separate collision control enumerated 10,011 pairs. Both local suites passed 213 tests with one optional Torch skip. Ruff lint passed. Additional Modal cost USD 0. No actual pilot, transfer or GPU run.

- Phase 1B PR 4 ([GitHub #25](https://github.com/xqzr2000/Russells_SmolOCR/pull/25)) · Base [cdc3d50](https://github.com/xqzr2000/Russells_SmolOCR/commit/cdc3d50ce535c8e3f8aefb5e36164a09ed67511a) merged [PR #24](https://github.com/xqzr2000/Russells_SmolOCR/pull/24). Check current main and open PRs again. [Ledger](../docs/DATA_SOURCE_LEDGER.md), [readiness evidence and reproduction](../results/phase1b-readiness/README.md), [tests](../tests/test_source_readiness.py). Public metadata only. 184 tests passed, one optional Torch skip, Ruff passed. Additional H100 spend USD 0.
- All five training sources are `needs_review`. The [inventory](../results/phase1b-readiness/releases.json) records candidate releases and publisher digests. No asset bytes were verified. FineWeb-Edu needs passage rights. olmOCR needs parent provenance, DPI and markup decisions. PubTabNet has conflicting license tags, ambiguous cell keys and an archive larger than 10 GiB. UniMER needs positive component proof excluding HME100K. Ask Russell about one exact source at a time only when the terms and bounded scope are clear.
- All 48 frozen page digests matched the 1,355-image listing. Full [benchmark exclusion](../results/phase1b-readiness/README.md#full-omnidocbench-exclusion-plan) remains unverified. A [fictional collision test](../results/phase1b-readiness/pairs.json) produced 10,011 pairs but only 10,000 details. Treat `unlisted_pairs > 0` as incomplete review. Compare all original and transformed records, families, splits and builds before any clearance.

- After [PR #23 merged](https://github.com/xqzr2000/Russells_SmolOCR/commit/f06c1c95623a050e02a4581c5ec94e36067fc99a), Russell requested SideKick’s [notebook organization](../marimo/README.md) and [commands](../justfile). Use `just label-app` locally or `just label-app-lan` on trusted home Wi-Fi. The notebook and CSS retain their original bytes. Local Chromium replay passed, 178 tests passed with one optional Torch skip, and Ruff passed. Russell later completed the physical iPhone check.

- Phase 1B PR 3 ([GitHub #23](https://github.com/xqzr2000/Russells_SmolOCR/pull/23)) · Based on [50b7d6c](https://github.com/xqzr2000/Russells_SmolOCR/commit/50b7d6cb88ff136e42dcf4b6818fa0804287b9c0), merge of [PR #22](https://github.com/xqzr2000/Russells_SmolOCR/pull/22). [App](../marimo/01_labeling.py), [SQLite history](../src/smolocr/review/store.py), [browser evidence and commands](../results/phase1b-review/README.md). A 390 × 844 Chromium touch session plus a fresh desktop session produced 26 scripted events covering 20 fictional cards and two blind repeats. A confirmed correction stayed quarantined. Full suite 170 passed, one optional Torch skip. Ruff passed. No GPU spend. Human consistency, Windows/WSL2 and iPhone Safari remain unverified.
- Base for the fixture work was [b29bd0f](https://github.com/xqzr2000/Russells_SmolOCR/commit/b29bd0f43d8c737572c4784a94c92f5f5a5d5a17), merge of [PR #21](https://github.com/xqzr2000/Russells_SmolOCR/pull/21) after [PR #20](https://github.com/xqzr2000/Russells_SmolOCR/pull/20). Verify the live merge SHA and open PRs before continuing.
- Phase 1B PR 2 ([GitHub #22](https://github.com/xqzr2000/Russells_SmolOCR/pull/22)) · [Meter](../src/smolocr/measurement.py), [tests](../tests/test_measurement.py) and [CPU evidence](../results/phase1b-fixtures/README.md). Eight fictional records replayed byte for byte. Seven measured, one blank rejected. A 3,000-position answer on seven tiles took 4,805 simulated positions. The [cost table](../docs/training-cost.md) instead uses 3,000 for the combined length. Keep both cases separate. Full suite 152 passed, one optional Torch skip, Ruff passed. Additional H100 cost USD 0.
- [Candidate revisions and Git blob IDs](../configs/phase1b-candidates.json) came from public metadata alone. Russell agreed to record nanoVLM `4e0c096` as a candidate and defer real image tags and start/end rules. The base SmolLM2 and SigLIP2 revisions are candidates too. The later [6A manifest](../results/phase1b-parity/assets.json) covers only the checked files. Keep the earlier labels simulated. Version 1 is the CPU proposal. Final integrated behavior remains unverified.
- [PR #17](https://github.com/xqzr2000/Russells_SmolOCR/pull/17) defined Phase 1A; [PR #18](https://github.com/xqzr2000/Russells_SmolOCR/pull/18) implemented an offline CPU data pipeline over **reviewed local JSONL exports** with five source adapters, hashes, duplicate candidates, validation, paired Parquet/tar shards and resume/verify. Actual upstream formats/rights are untested.
- Russell and Gemini-powered Colab agent ran the [original Phase 1A CPU notebook](../notebooks/phase1a/03_SmolOCR_Phase1A_FixtureReplay_CPU.ipynb) at merged `ef64747`. Codex independently reviewed in [PR #19](https://github.com/xqzr2000/Russells_SmolOCR/pull/19). Python 3.12.14 and 3.13.18 each passed **125 tests + one optional Torch skip**, Ruff and **12/12 per-environment artifact checksums**. Five fictional tickets: three kept, one blank and one duplicate rejected. Image content/targets agreed; different build IDs included Python version. The archived Colab ZIP omitted full shard bytes; identify replay limitations honestly. Colab still assigned at export, final billing unknown.
- Phase 0A: **50 fixed OmniDocBench v1.5 crops from 48 pages**, with 17 text, 17 table and 16 formula. Phase 0B: four published OCR baselines, **200 predictions on Colab L4 (22.03 GiB)**. Original Qwen and SmolDocling tables converted **0/17** each; separate diagnostic wrapper cleanup recovered **16/17** and **14/17** with four remaining structural failures. Codex independently replayed saved reports. Phase 0 accepted for **initial feasibility only**, not full quality or H100/A100 performance.
- **No SmolOCR weights trained.** Proposed H100 envelope USD 350; **reported Modal H100 spend USD 0**. Real source permissions, full benchmark isolation, actual tokenizer/tiling distributions, Drive storage and training readiness are **unverified**. Every real build stays `training_cleared=false`, `benchmark_coverage=uncleared`.

## Team and authorization

**Russell** decides objectives, source-specific retrieval, cloud storage, WSL2 data transfer and compute; operates Colab; reviews/merges each PR. **ChatGPT** researches and plans with Russell and periodically reviews learning. **Codex** implements/tests and independently audits saved evidence, drafts technical and educational PRs. **Gemini-powered Colab agent** prepares/troubleshoots notebooks Russell operates. **Claude** reviews all the work once in a while and reports findings to Russell; contributed initial repository and earlier educational work. Follow [writing rules](../docs/WRITING_CONVENTIONS.md): natural `we` collaboration, named credit, `I` only for Russell's personal adopted reflections. No direct main pushes or agent-driven merges.

## Agreed Phase 1B facts for the next agent

1. **Stages:** fictional CPU tools first, initial **up to 100 attempted examples/source × five sources = 500 total**, and only after Codex verification and Russell's **separate approval** a **5,000–10,000-attempt** pilot. An attempt includes a rejection; do not substitute for blocked sources. Initial CPU prep stops at **60 minutes aggregate wall-time** or **10 GiB peak temporary disk**. Preflight before downloading; separate limits/permissions needed for actual source acquisition and Drive storage.
2. **Five sources:** `synthetic_lines` and `synthetic_blocks` (FineWeb-Edu text), `olmocr_pages` (olmOCR-mix-1025), `pubtabnet` and `unimer` (UniMER-1M, no HME100K). All real source license/media rights, revisions and local export mappings require review and individual Russell authorizations. Consult [ledger](../docs/DATA_SOURCE_LEDGER.md).
3. **Tokenizer and vision:** pin **base** `HuggingFaceTB/SmolLM2-1.7B` tokenizer, nanoVLM/SigLIP2 processor and hashes; verify patch/tile/merge/global overview/order/tag behavior and whether helper's **256 visual vectors per 512px tile** is correct. Count prompt/special, image tags, visual vectors and target positions **before truncation**. Record 4096-position overflows and test ~3000 target tokens/page; no silent resizing or label trimming. Model/tokenizer/processor assets require separate approval even for CPU.
4. **Benchmark:** keep all OmniDocBench v1.5 held out, not only 50 frozen crops; full original pages/crops, document-group IDs, raw/pixel hashes and pHash candidate inspection. Unverified coverage means `uncleared`; train is blocked. Pairwise pHash is O(n²), so check scale.
5. **Sampling:** distinguish random representative cases from deliberately difficult diagnostic cases. Initial source quotas ~100 attempts. Expanded sample uses each source's minimum and a **Stage 2 mixture-weighted** remainder: 500k synthetic blocks, 100k olmOCR pages, 400k PubTabNet, 400k UniMER. **Stage 1 1M synthetic lines is analyzed separately.** Measure p50/p90/p95/p99/max by source and stratum, overflow and joint image/target lengths, yields, invalid/unknown counts and CPU wall/RAM/disk/shard/verify cost. No single unweighted summary of biased diagnostic samples.
6. **Quality:** manually inspect **≥200 unique examples per text/table/formula task** in expanded pilot or report incomplete, re-review **10% blind** with previous labels hidden; preserve sample/stratum/count/provenance. Keep invalid automatic rejects and suspicious candidate queues separate; inspect sampled rejects for overstrict rules. Original labels immutable; corrections are versioned proposals, quarantined until a later verification pass and rights/contamination checks.
7. **Human app:** following [SideKick app guide](https://github.com/xqzr2000/YouTube-SideKick/blob/main/docs/labeling-app-guide.md), test a separate Python/SQLite backend and thin marimo UI with **fictional** images before real data. iPhone Safari over password-protected **trusted home Wi-Fi** for one-tap quality judgments, desktop Windows11/WSL2 for text/HTML/LaTeX correction; proposed port **2719**, distinct from SideKick 2718. Keep local SQLite outside Git/Drive, avoid public-facing or sensitive unencrypted HTTP.
8. **Drive:** approved **prepared** Parquet/image archive bundles, manifest SHA256 and small logs may be cached after separate source/storage approval; no raw archive by default. Colab CPU prepares on `/content`; only rights-permitted bounded review data transferred to WSL2 after checksum verification. Drive isn't training hot path. Modal H100 cannot be assumed to read Drive; any later transfer and paid compute need new approval.
9. **Evidence/acceptance:** research may be complete with explicitly blocked sources or negative findings; a source is **training-cleared only after separate verified rights, quality/edits, complete held-out exclusion and Russell's explicit decision**. Stage 2 GPU/A100/L4 and Modal H100 remain separately gated, not part of Phase 1B.

## After merge · Russell’s device check

Use the [private setup and checklist](../marimo/README.md) on fictional examples only. Check login, portrait fit, zoom, reasons, undo, advancing, restart, hidden prior labels and desktop correction. Record device, iOS and issues. No LAN test was performed by Codex. Resolve issues before using real images. Keep local SQLite and credentials outside Git and Drive.

## Exact next assignment — Phase 1B PR 6 is gated

**This section covers the real-data pilot only.** The project's next step is the [current assignment](#next-discussion-with-chatgpt).

**First check for new decisions or evidence.** Read [AGENTS.md](../AGENTS.md), [the plan §B](../docs/PHASE_1B_RESEARCH_PLAN.md), [ledger](../docs/DATA_SOURCE_LEDGER.md), [readiness review](../results/phase1b-readiness/README.md) and [rehearsal](../results/phase1b-pilot/README.md) on current main. Verify open PRs and local changes. Check whether Russell has provided an original authorized run or approved a narrower scope since this handoff. No real input is authorized in this revision.

1. **If still blocked**, bring Russell and ChatGPT the unresolved decisions. Start with one source and one question at a time. Which exact subset can document original rights, identity, mapping and bounded access? Preserve the other blocked sources. Do not infer permission from a PR merge, start a session, repeat fixture work as pilot evidence or invent a results PR.
2. **Before real inputs**, Russell must separately approve exact source retrieval and local processing. Review 6A and 6B, resolve production integration and benchmark gaps, and consider the existing phone results per the plan. The [runner](../src/smolocr/pilot/runner.py) accepts generated cases only. A real pilot needs reviewed implementation work for the authorized local export, acquisition/expansion limits, genuine measurements, exclusions and safe resource controls before execution. Never substitute a real file into the fixture path. Review changes in a separate PR first. Storage and transfers need their own approvals.
3. **Only after separate execution approval**, Russell operates CPU Colab with the Gemini-powered Colab agent at an exact verified merged SHA. Check hardware, CU rate, time, temporary disk and all approved quotas. Preserve untouched notebook, outputs, failures, logs, hashes, counts, timing, resource and final billing/release evidence within the approved retention scope. Stop on uncertainty. A separately requested fixture-only rehearsal cannot stand in for the initial study.
4. **With original authorized evidence**, Codex independently checks the export against that revision and the approved plan. Recompute attempt counts including rejects, source/stage/stratum percentiles, joint lengths, overflow, pair completeness and integrity. Reconcile resource limits, costs and permissions. State missing bytes or evidence explicitly. Document blockers and recommend whether to expand. Update both guides, learning log, progress and this handoff in the results PR. Leave it unmerged for Russell.

**No automatic expansion.** A separate Russell decision is required for 5k–10k attempts. Training, cloud storage and H100 remain locked.

## Remaining milestone PR sequence

| # | Owner | Deliverable, stop condition |
| --- | --- | --- |
| **1** | Russell + ChatGPT | Research plan and handoff merged in #21 |
| **2** | Codex | Simulated CPU accounting and fixture evidence above |
| **3** | Codex | Fictional marimo/SQLite browser flow tested, Russell’s phone check done (19 of 20 matched) |
| **4** | Codex, Russell source approvals | Readiness reviewed, five sources blocked, full isolation planned |
| **5** | Codex, Gemini Colab support | Local guarded CPU fixtures verified, unexecuted notebook, real inputs disabled |
| **6A** | Codex, Russell reviewed | Pinned CPU components checked on fictional cases; PR #31 merged | 
| **6B** | Codex, Russell reviewed | CPU geometry, normalization, separate segments, 2×2 connector and shifted loss checked on fictional inputs in merged PR #33 |
| **Next** | ChatGPT and Russell plan | CPU connection merged in #38. The [current assignment](#next-discussion-with-chatgpt) follows, separate from the real-data items below |
| **6** | Russell Colab operator, Codex independent reviewer | Blocked until readiness and approval, then original evidence and audit |
| **7** | Separately approved team workflow | 5k–10k attempted expanded study and independent audit; may split implementation/results |

Codex maintains this one **self-contained handoff** after each milestone; Russell needn't relay a new prompt. During meaningful discovery PRs update [results](../results/README.md) (what we measured), [notebook guide](../notebooks/README.md) (concepts and worked examples), [learning log](../docs/learning-log.md) and current handoff together. Preserve original executed notebooks, artifacts and Russell's README narrative.

## Reproducibility and safety reminders

See the [Phase 1A checksums](../results/phase1a/README.md#reproduce-the-review) and [Phase 1B replay commands](../results/phase1b-fixtures/README.md#reproduce-locally). For the review app add `--extra review` to pytest. Codex should report actual `uv run --locked --extra data pytest -q` and `uv run --locked ruff check .` in new implementation PRs. Do not blindly re-execute archived Colab notebooks (they can trigger external files, Drive and GPU). All original experiment evidence remains unchanged.

For Phase 2 GPU work: Colab **A100 preferred** within an agreed bounded milestone under Russell's December 28 standing CPU/T4/L4/A100 compute approval. L4/T4 can support labeled smaller probes when availability or memory requires, **not** silently satisfy an A100 gate. New experiments outside the reviewed milestone, model/data retrieval and transfers require their separate decisions. **H100 remains locked** and `modal_apps/train.py` is unfinished. No model-performance claim is authorized by a Phase 1B CPU fixture test. Full phase gates and rights rules are in [the plan](../docs/PHASE_1B_RESEARCH_PLAN.md) and [AGENTS.md](../AGENTS.md).
