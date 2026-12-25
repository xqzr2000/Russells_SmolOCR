# Phase 1B — Staged CPU research and human review

**Planning proposal, December 25, 2026 UTC.** Russell and ChatGPT reviewed Phase 1A and agreed on the following research protocol. This document and its PR **do not authorize** new source/model-asset downloads, Google Drive storage or transfers, Colab execution, GPU use, or training. Russell must separately authorize each external source, action and experiment; he alone reviews and merges PRs.

[Full agent handoff](../agent-handoff/HANDOFF.md) · [Standing rules](../AGENTS.md) · [Source-permissions ledger](DATA_SOURCE_LEDGER.md) · [Phase 1A independent review](../results/phase1a/README.md) · [Model config](../configs/model.yaml) · [Budget assumptions](training-cost.md) · [Writing conventions](WRITING_CONVENTIONS.md)

## Research question and inherited evidence

Can the five intended OCR source types be legally used, processed and measured reproducibly on CPU, while validating actual image/token representation and label quality before spending H100 money?

Phase 1A implemented an offline CPU pipeline for reviewed local JSONL exports, deterministic sampling, exact and near-duplicate screening, validation, paired Parquet/tar shards, safe resume and integrity hashes. Russell and the Gemini-powered Colab agent ran a fictional five-ticket exercise. Codex independently rebuilt both Python versions: **125 passing tests, one optional Torch skip per version, 12/12 version-specific artifact digests, three kept examples and two rejections**. Target content and images agreed despite different metadata build IDs. The archived Colab ZIP omitted full shard payloads; do not overstate replay coverage.

**Unverified:** real-source licenses and export mapping, actual processor/tokenizer behavior, real token distributions, full held-out benchmark exclusions, Drive cache economics, and any trained SmolOCR checkpoint. Reported Modal H100 spend **USD 0 of proposed USD 350**.

## The 23 agreed planning decisions

| # | Decision | Agreed direction |
| --- | --- | --- |
| 1 | Protocol | Staged tools → small real pilot → conditional expansion |
| 2 | Sources | Examine all five planned source types |
| 3 | Initial quota | About 100 **attempts** per source, at most **500 combined** |
| 4 | Tokenization | Verify pinned actual SmolLM2 tokenizer and image preprocessing on CPU |
| 5 | Storage | Preserve approved **prepared** shards and evidence on Drive; raw archives not by default |
| 6 | Rights | Research and seek approval **one exact source at a time** |
| 7 | Overflow | Measure **original untruncated** images and targets before any optimization |
| 8 | Leakage | Strict, full OmniDocBench exclusion before training clearance |
| 9 | Inspection | Stratified review; at least **200 unique samples/task** in full pilot, else incomplete |
| 10 | Labeling | iPhone quick judgments, desktop text/HTML/LaTeX corrections |
| 11 | Networking | Password-protected, trusted **home Wi-Fi only** |
| 12 | App order | Build/test marimo on fictional examples **before** real pilot |
| 13 | Consistency | Fixed-seed **10% blind re-review** |
| 14 | Performance | Full CPU prep, memory, disk, checksums and separately authorized transfer measurements |
| 15 | PR model | Incremental PRs; one self-contained mutable agent handoff |
| 16 | Environment | Colab CPU prep + Windows 11/WSL2 marimo review |
| 17 | Corrections | Immutable originals; versioned correction proposals with separate verification |
| 18 | Scaling sample | Per-source minimums plus mixture-weighted remainder; diagnostic stratum separate |
| 19 | Bad records | Separate automatic rejects from suspicious human-review queues |
| 20 | Completion | Evidence-based **research** acceptance, not automatic training clearance |
| 21 | Initial limits | **500 attempted records; 60-minute total CPU-prep wall time; 10 GiB peak temporary disk** |
| 22 | Expansion | Independent evidence audit and Russell's **separate** authorization |
| 23 | Deliverables | Complete engineering + scientific results + educational walkthrough and evidence |

## A. Tools milestone — CPU and fictional fixtures only

**PR 2, real-token and vision-accounting tools.** Inspect [configs/model.yaml](../configs/model.yaml) and [existing layout arithmetic](../src/smolocr/model/tokens.py). Pin the intended **base** SmolLM2-1.7B tokenizer revision and SigLIP2/nanoVLM preprocessing revision, associated files, hashes and prompt/special token conventions. **Downloading tokenizer or processor assets still needs separate approval.** A synthetic/stub tokenizer can test the interface offline, but stub outputs must be labeled simulated.

Validate 512-pixel tile boundaries, 16-pixel patches, proposed 2×2 merge yielding 256 image vectors per tile, global overview, tile order, row/column tags and actual resize/aspect policy. Compare predictions against **actual pinned implementation** if approved assets exist; otherwise record parity **unverified**. Probe 512/513/1024-pixel widths, non-square documents and long pages.

Count each component **before truncation**: prompt, special/boundary tokens, tile tags, visual placeholders/vectors and target tokens. Record their sum, original/processed image size, total sequence length and overflow against **4096**. The illustrated 7×257 + 3000 = 4799 positions already exceeds the limit before prompt; the ~3000 answer-token/page assumption in [training-cost.md](training-cost.md) is not measured. Never silently change resizing, tiling or task format to force agreement. Full LM/vision model weights and GPU training are not needed to build the offline measurement interface.

**PR 3, SideKick-inspired review system.** Read [SideKick's labeling guide](https://github.com/xqzr2000/YouTube-SideKick/blob/main/docs/labeling-app-guide.md) and [WSL2 LAN setup](https://github.com/xqzr2000/YouTube-SideKick/blob/main/docs/setup-windows-wsl2.md#8-label-from-another-device-on-your-network-the-chromebook). Implement a **testable Python queue/SQLite backend** plus a thin, mobile-friendly **marimo UI**. Store the database outside the repo and outside Drive. On iPhone: image/target, zoom, one-tap correct/incorrect/uncertain/skip, reason, progress and undo. On desktop: original-vs-proposed label correction, proper HTML/LaTeX preview and a second verification pass.

Original source targets are immutable. Each judgment/correction records source/revision/build/sample ID, image and target digest, stratum, session, reviewer, timestamp, reason and state. Proposed corrections remain **quarantined**; never automatically alter prepared training shards. A blinded, reproducible 10% repeat queue hides prior labels and logs repeats separately; repeat labels do **not** add unique inspected examples. A second pass by one person is not a second independent annotator.

Implement fixture tests for queue stability, transaction/undo, restart, edits, conflicting corrections, no prior-label leaks in blind mode, safe HTML escaping/XSS, permissions, import/export hashes and a browser/mobile smoke. For Windows 11/WSL2, propose a separate port **2719**, distinct from SideKick's 2718, a password and local trusted Wi-Fi (mirrored networking/firewall when needed). No public port forwarding/tunneling. **Plain LAN HTTP is unencrypted:** do not serve sensitive/private or uncleared images over it. Russell tests the iPhone flow after merge, before real images.

**Tools gate:** reproducible CPU fixture tests and Ruff; specific real-vs-stub parity status; documented limitations. No real-data conclusions from simulated samples.

## B. Initial real-data pilot — separately approved

**PR 4 — source and leakage readiness.** Review all five intended adapters and source releases:

| Source | Candidate | Outstanding clearance |
| --- | --- | --- |
| `synthetic_lines` | FineWeb-Edu-derived rendered text; Stage 1 | Upstream text subset/revision and renderer/font rights |
| `synthetic_blocks` | FineWeb-Edu-derived text; Stage 2 | Same source/derivative rights, blocks and label alignment |
| `olmocr_pages` | olmOCR-mix-1025 | Exact PDF/image origin, release, page DPI and target extraction |
| `pubtabnet` | IBM PubTabNet | Image rights separate from table annotation license; HTML cell alignment |
| `unimer` | UniMER-1M | Original formula-image rights, LaTeX fidelity; **HME100K excluded** |
| **Held out** | OmniDocBench v1.5 | Never training; entire benchmark exclusion needed |

In [DATA_SOURCE_LEDGER.md](DATA_SOURCE_LEDGER.md), keep all real sources `needs_review` until precise revision/hash, terms, image/PDF origin, local processing/training/derivatives, attribution, Drive retention, WSL2 review-copy and publication rights are documented and Russell separately authorizes each operation. An annotation or code license alone cannot clear third-party images. No silent fallback source or dataset download.

Protect **all OmniDocBench v1.5**, not only the 50-crop Phase 0 manifest: pinned full annotations, original pages/crops, family IDs, raw/pixel hashes, cross-source/split checks and near-match pHash review. Missing full image coverage remains `benchmark_coverage=uncleared`, even if no matches are detected. pHash is a **candidate** signal, not a duplicate verdict. Current pairwise comparison is **O(n²)**: test time/memory at the planned scale and use an independently verified indexed alternative if required.

**PR 5 — gated Colab CPU notebook and measurement.** After individual source/retrieval approval and tool checks, use local `/content`, exact merged SHA, pinned assets and per-source samples. Initial pilot: up to ~100 **attempted** examples/source, **500 attempts total**; rejects count, blocked sources remain absent rather than secretly replaced. Pre-register stable seed, exact revision/split, representative **random** versus deliberately difficult diagnostic sample counts, and preserve that distinction in all reports.

Enforce **60-minute aggregate CPU preparation wall-time** and **10-GiB peak temporary disk usage** plus 500 attempted records as hard stops. Preflight source file sizes, available disk/RAM, expected download and transfer scope. These are prep limits, **not** authorizations or caps for source acquisition, Drive retention, phone labeling or subsequent larger runs. If the data cannot fit, halt and request revised approval; never auto-scale, retry without bound or allocate L4/A100.

For every eligible original example measure: source ID/revision/group/split, original file/image and target hashes, crop/transform, image dimensions and aspect ratio, tiles/overview/tags/visual vectors, prompt/boundary/target tokens, full untruncated positions, overflow, error/reject/near-duplicate dispositions and sampling stratum. Report **p50/p90/p95/p99/max** per source and stage, counts/yield, a joint long-image/long-target analysis and uncertainty of small samples. Record CPU step timings/throughput, peak RAM/disk, shard sizes, checksum duration and source rights status. **No truncation or image resizing to conceal overflows.**

**PR 6 — original results and independent replay.** Russell operates an explicitly approved CPU Colab run with Gemini-powered Colab agent; save original executed notebook, hashes, manifests, bounded logs and any rights-cleared review packages. Codex independently recomputes counts/statistics and verifies integrity, with explicit limits if retained evidence lacks source bytes. Report source-specific eligibility and critical blockers; only Russell decides expansion. Colab CPU execution is not automatically free and any CU/billing uncertainty must be reported separately from USD Modal spend.

## C. Expanded pilot — gated 5k–10k attempts

**PR 7** (split implementation and results PRs if necessary) occurs only after independently reviewed initial evidence and **separate Russell authorization**. Give each approved source a meaningful minimum; allocate remaining quota proportional to intended Stage 2 **500k synthetic blocks : 100k olmOCR pages : 400k PubTabNet : 400k UniMER**. Stage 1 **1M synthetic lines** is a separate analysis; never mix the two training stages into an unweighted average. Pre-register quotas/weights and keep difficult-case stratum separate from population estimates.

Visually inspect **≥200 unique examples per task type** (text, table, formula), or clearly mark that gate incomplete. Random and difficult-case inspection counts must be identifiable. Repeat **10% blindly**, preserve disagreements and optional kappa limitations; repeated labels do not increase unique reviewed counts. Keep technical rejects with audit reasons, suspicious duplicates/markup/contamination as human-review queues, and inspect a reproducible sample of auto-rejects for overstrict rules.

Any proposed label correction stays versioned, linked to an immutable original, requiring a separate verification pass and full rights/benchmark review before training candidate acceptance. Source membership and clearance remain individualized.

## Storage policy and evidence

Prepare on CPU/local disk, then **only after separate source-specific storage approval**, upload immutable **prepared** Parquet/image tar bundles, manifest, SHA-256, source license record, validation stats and small logs to proposed `MyDrive/smolocr_data/phase1/<source>/<revision>/<build-id>/` and `MyDrive/smolocr_runs/...`. No bulk raw downloads stored by default. Completion marker last after all hashes verified. For local review, copy only approved bounded bundles to WSL2 and verify hashes before import. The iPhone connects to the locally running app, **not** to Drive.

Never train by reading thousands of tiny items through mounted Drive. Modal H100 cannot be assumed to mount Drive; transferring to approved Modal-accessible storage is an entirely separate gated step. Measure transfer/rehydration times, bytes and integrity before claiming any saved H100 costs. **This plan authorizes no Drive operation.**

## Acceptance and stop conditions

| Gate | Evidence needed | If incomplete |
| --- | --- | --- |
| Fixture tools | Token/vision accounting with genuine pinned code or explicit unverified status; tested app/backend and phone setup | Do not pretend simulated tests verify real components |
| Initial-source eligibility | Exact source rights, version, reviewed permissions and a separately authorized scoped download | Block affected source only; no silent substitution |
| Initial study | Up to 500 attempts, full source-stratified statistics, measurements, quality/leakage findings, preserved artifacts and Codex audit | No expansion until Russell reviews |
| Expansion | Relevant sources cleared for scope, blockers resolved/excluded, reviewed evidence, new quotas and **separate approval** | Remain at initial pilot |
| Phase 1B research complete | Independently checked expanded measurements/limits, review counts and repeated labels, documented blockers | Research may be complete even if one source remains unusable |
| Source training clearance | Full original-image/derivative rights, complete held-out exclusion, human-quality/correction decisions and **explicit Russell training decision** | `training_cleared=false` |
| Phase 2 and H100 | Separate model-wiring, GPU smoke, memory, checkpoint and budget gates | GPU remains locked |

No universal quality pass percentage is invented before results. If verification is missing, label the result **incomplete/uncleared**, not zero defects. All original outputs and executed notebooks remain immutable.

## Seven milestone PRs — review, do not auto-merge

| # | PR purpose | Lead and reviewer |
| --- | --- | --- |
| **1** | This protocol and self-contained handoff | Russell + ChatGPT; Russell reviews |
| **2** | Tokenizer/processor/tiling CPU fixtures and actual parity where authorized | Codex; Russell reviews |
| **3** | marimo and SQLite with fictional data, iPhone/desktop workflow | Codex; Russell reviews and phone-smokes |
| **4** | Source/rights and full benchmark exclusions, adapters | Codex research/tooling; Russell individual approvals |
| **5** | Approved-source-bounded Colab CPU pilot tooling | Codex + Gemini-powered Colab agent; Russell operator |
| **6** | Initial pilot evidence and independent verification | Russell runs, Codex audits, Russell merges |
| **7** | Conditional larger pilot, independent review and readiness report | Separately approved; may split into more PRs |

A meaningful finding prompts Codex to update [results/README.md](../results/README.md) with evidence and [notebooks/README.md](../notebooks/README.md) with fundamental concepts, examples and tradeoffs; update [learning log](learning-log.md) and [current handoff](../agent-handoff/HANDOFF.md) simultaneously. The root [README](../README.md) is Russell's personal **"giving a language model eyes"** story: **progress-only edits unless he explicitly requests other changes**. Existing Phase 0/1A source files, original executed notebooks and results remain unchanged by this planning PR.

**After Russell merges this plan:** Codex starts **PR 2, fixture-only**, by reading the merged [complete agent handoff](../agent-handoff/HANDOFF.md) and checking live main. No pasted transfer prompt required.
