# SmolOCR — Phase 0–2 readiness plan before H100

**Status:** Approved direction for planning, not authorized execution. Written December 24, 2026 from `main` at `2d67d75` and the Colab agent's planning handoff. This document defines the proposed PR sequence and pass/fail gates; each execution or paid-resource action still requires Russell's explicit approval.

[Current handoff](../agent-handoff/HANDOFF.md) · [Who We Are](../agent-handoff/README.md#who-we-are) · [Budget assumptions](training-cost.md) · [Model definition](../configs/model.yaml) · [Original historical proposal](handoff.md)

## Objective and non-goals

Use CPU and already-available Colab resources to remove implementation, data, evaluation, reproducibility and memory risks **before renting any Modal H100**. A strong outcome is a tested end-to-end system and honest baseline/pilot evidence, **not** a claim that the final SmolOCR model has been trained. Preserve the original question: can a pretrained SmolLM2-1.7B plus SigLIP2 reach useful element-level OCR accuracy on a limited multimodal training budget?

**In scope:** English/Latin-script text blocks, tables and formulas on ground-truth document element crops; initial four published-model baselines; Stage 1 and 360M micro-probes; Stage 2 smoke validation.

**Out of scope until separate approval:** full Stage 1/2, a full ablation, H100 allocation, benchmark leaderboard claims, page detection/layout training, and the proposed [Phase 6 OCR verifier](verification-plan.md).

The existing `modal_apps/` scripts are *stubs decorated with H100 GPUs*; do not execute them as a workaround. Put reusable logic in `src/smolocr/`, with separate thin Colab/CLI and later Modal adapters.

## Sequence, ownership and acceptance

| Milestone | First owner / checker | Resource | Acceptance evidence |
| --- | --- | --- | --- |
| **0A Evaluation implementation** | Codex / ChatGPT reviews plan, Russell merges | Local/Codespaces/Colab CPU | Unit-tested conversions, crop manifest, evaluator + metrics on known fixtures |
| **0B External baseline feasibility** | Colab agent with Russell / Codex checks | Colab A100-40GB **only with approval** | Same fixed 50 crops per model; comparable scores or explicit incompatibility |
| **1A Dataset pipeline** | Codex / Russell merges | CPU | Small reproducible shards, provenance, licenses, de-dup/contamination checks |
| **1B Real pilot statistics** | Colab agent + Russell / Codex checks | Colab CPU (optional approved A100 if strictly required) | 5k–10k real sampled examples, tile and target-token histograms, reviewed samples |
| **2A Wiring, safety and training** | Codex / Russell merges | CPU + narrowly scoped model-loading validation | Model and special-token integration tests, config & budget guards, checkpoint restore |
| **2B Training pilots and smoke** | Colab agent + Russell / Codex checks | A100-40GB **only with approval** | Small 360M/projection pilots, bounded 2k-example overfit study, measured memory/timing, resumability |
| **Later H100 timing gate** | Separate plan and Russell approval | Modal H100; **not authorized here** | 15–20 min measured USD/1M sample-passes and re-costed training envelope |

At each gate: Codex documents tests and failures in a PR; Russell reviews and merges results; ChatGPT reviews what the evidence supports and recommends the next milestone. Stop on unresolved failures rather than silently replacing the protocol.

## Phase 0A — CPU evaluation harness

**Implement in a code PR:** `src/smolocr/eval/crops.py`, `converters.py`, TEDS/TEDS-S in `metrics.py`, evaluation adapters and tests. Use the public OmniDocBench **v1.5 ground-truth element boxes** to create a stable manifest. Record dataset revision, page/element IDs, type, bounding box, crop transform, source checksum, split, sampling seed and exclusion reasons. Keep a single immutable, balanced **50-crop feasibility subset** for the initial baselines; later scale to the planned `crops_per_type: 1000` only after validated results.

- Convert Paddle OCR table outputs (OTSL/other observed format) and SmolDocling DocTags/OTSL to a **canonical, tested HTML representation** before TEDS. Record format-detection and conversion failures rather than treating them as zeros without explanation.
- **Known-fixture tests:** empty/exact text and normalized edit distance; regular/merged-cell HTML; structural-only TEDS-S; equivalent format cases; malformed input with explicit error; crop bounding-box clipping, stable order, zero-size rejection, split leakage.
- Measure text with normalized edit distance (lower better), tables with TEDS/TEDS-S (higher better), formula with documented cleaned-LaTeX edit-distance fallback if the intended CDM dependency is not yet available. Never call fallback scores CDM.
- Run `uv sync --group dev`, `uv run pytest`, and `uv run ruff check .` for relevant code once implemented. Save actual output and versions; these commands are **planned tests**, not tests performed by this PR.

**Gate 0A:** stable crop manifest + executable evaluator with ground-truth fixture tests + traceable errors. No real-baseline scores are assumed.

## Phase 0B — Baselines on Colab A100-40GB

The Colab agent prepares a notebook **only after 0A merges and Russell approves its A100 session and downloads**. Pin exact merged main SHA; check GPU type, VRAM, free RAM/disk, actual CU rate, package/model revisions and available memory before loading weights.

Run the **same 50 fixed crops** with each external model, one model at a time using its supported preprocessing and prompt:
1. PaddleOCR-VL-0.9B (direct comparator).
2. PaddleOCR-VL-1.6 (stronger reference).
3. SmolDocling-256M-preview (explicitly test **element crop vs. full page**; if an input-mode difference makes the test incomparable, label it and preserve the attempted evidence).
4. Qwen3.5-0.8B (generalist reference).

Use greedy decoding with explicitly recorded model-specific prompt/format and a documented output cap (project target `max_new_tokens: 2048`; note deviations). Score per element type, record valid/failed count and format-conversion rate, capture actual latency/memory as observations, not comparable throughput claims unless conditions match. Keep the first successful notebook export unmodified and hand to Codex for independent score verification.

**Gate 0B:** reproducible predictions and computed scores on the shared manifest for all **compatible** baselines; non-comparable models explicitly reported, not quietly excluded. Full Phase 0 is not accepted merely because models can load. A100-80GB is an exception if real A100-40GB OOM/headroom evidence justifies it and Russell approves separately.

## Phase 1 — CPU dataset engineering and 5k–10k pilot

**Updated Phase 1B direction (December 25, 2026 UTC):** The staged [Phase 1B research plan](PHASE_1B_RESEARCH_PLAN.md) and [current complete handoff](../agent-handoff/HANDOFF.md) supersede the older general Phase 1B suggestions below. Russell and ChatGPT agreed on 23 choices: fictional CPU tokenizer/vision and marimo tests first; up to **500 attempted examples** (~100/source) with **60-minute CPU-preparation** and **10-GiB temporary disk** hard stops; full held-out benchmark safeguards; per-source rights and separate download approval; independent review before a separately authorized **5k–10k** expansion. The planning PR authorizes no data retrieval, Google Drive transfer or GPU. Source-specific training clearance is separate from completing research.


**Updated operational scope (December 24, 2026):** [the detailed Phase 1A CPU contract](PHASE_1A_DATA_ENGINEERING.md), [source-permissions ledger](DATA_SOURCE_LEDGER.md) and [self-contained agent handoff](../agent-handoff/HANDOFF.md) supersede this section where more specific. Phase 1A starts on CPU using **generated/approved fixtures only**, and its implementation does not authorize real downloads, GPU, Drive upload or Modal. Russell can approve an immutable **license-cleared prepared-shard cache** in Google Drive for Phase 1B; Colab CPUs preprocess locally under `/content`, then upload bundled, hashed, versioned shards. Never read thousands of examples individually from Drive during GPU training. For future Modal H100 work, arrange an approved, measured transfer to locally accessible storage rather than assuming mounted Drive. A100-40GB remains the intended Phase 2 training pilot; if only L4 is available, continue Phase 1 on CPU or request a **narrower** Phase 2 micro-probe, not a silent A100 replacement.


**Codex:** implement reproducible synthetic line/block rendering, download/conversion interfaces for `olmocr_pages`, PubTabNet and UniMER-1M, Parquet sharding with ID/hash/target/source metadata, validation and resumable bounded sampling. Keep training and benchmark sets disjoint and record perceptual-hash thresholds and collisions.

**Russell + Colab agent (CPU):** sample **5,000–10,000 real examples** across the intended data sources, rather than claiming a representative distribution from estimates. For every source collect count, image width/height, global/local tile count, number of visual vectors after 2×2 merge, text target-token length, total sequence length including prompt and tags, truncation/skip counts, missing/corrupt counts, and p50/p90/p95/p99/max. For `olmocr_pages` specifically test the current unmeasured assumption of approximately **3,000 tokens/page**, which strongly affects Stage 2 compute.

- Verify **actual access and license/usage restrictions** before downloading or publishing any example: FineWeb-Edu inputs used for synthetic text, OmniDocBench v1.5, olmOCR-mix-1025, PubTabNet source images, and UniMER (exclude HME100K as currently planned). Record dataset snapshot/revision; never infer that one component's license covers every file.
- Review **at least 200 labeled/converted samples per task type** (text, table, formula) or report a smaller inspected count as a failed/incomplete gate. Check visual quality, markup validity, target alignment, and test-data contamination. Do not commit full datasets or unclear-license images.
- Compare observed token/tiling distributions with `docs/training-cost.md`; preserve old estimates, write new measured assumptions and projected sample cost separately. Data prep on Colab CPU uses `/content` as the working area. With separate approval and verified storage rights, upload compact, hashed **prepared-data archive/Parquet bundles** to immutable Drive build folders for later reuse; keep small evidence/reports under `smolocr_runs`. Stage bundles back to local disk before loading; record end-to-end transfer/checksum overhead. If storage rights are unclear, do **not** upload data.

**Phase 1 gate:** running CPU pipeline + hashes + real distributions and review results + dataset access/license ledger + documented contamination check. An incomplete download/license review blocks scaling.

## Phase 2 — Model integration, bounded training and recovery

**Codex first, before any paid GPU work:**
- Check nanoVLM fork revision and **actual** modality-projector attribute (currently assumed `MP`), tokenizer special tokens `<|global_image|>`, `<|image|>`, and `<row_r_col_c>`, embedding resizing, base SmolLM2-1.7B vs. instruct behavior, correct 2×2 merge/256 vision vectors per 512 px tile, and sequence packing within 4,096 positions. Record tests on synthetic tensors *and* a real model-load smoke.
- Keep training/evaluation/data prep environment-independent in `src/smolocr/`, with CLI/Colab adapters and thin Modal wrappers. Avoid hardcoded `/root/` paths and H100-only execution paths.
- Complete config schema for `batch_size`, `grad_accum`, `bf16`, checkpointing, optimizer, packing, seeds, max tokens/passes, LR scale per module and finite stop conditions. Differentiate **unique examples, example-passes and optimizer steps**: `configs/smoke.yaml` currently shows `max_samples: 2000` and `epochs: 50`, whose guard semantics must be resolved before running.
- Add fail-closed launch budget estimates/limits, safe test doubles for CPU, checkpoint saving/reload including optimizer/scheduler/RNG/dataloader progress, offline resume tests and proper error propagation. A Modal function decorator alone is not a spending guard.

**After code merges and Russell approves A100 use:** begin with a very small deterministic projector-only Stage 1 pilot and a limited 360M micro-run for wiring/memory checks. Proceed to the planned **2,000-example overfit smoke study (up to 50 epochs)** only if resource, timeout, and stop limits are explicit. Record training/validation loss and any tendency to overfit; check grad flow/frozen scopes, 8-bit vs full optimizer memory, OOM behavior, timing, sequence-length percentiles, checkpoint restore and short held-out predictions. Do not silently claim near-zero loss if the run was stopped early.

**Phase 2 gate:** reproducible end-to-end forward/backward updates on intended modules, bounded training, valid checkpoint recovery, meaningful overfit/learning signal, model outputs that can be scored with Phase 0 tools, and real A100 resource/timing logs. A100-80GB is justified only by a documented memory blocker or comparative need and separately approved.

## H100 gate is **not** an A100 gate

The `USD 350` Modal envelope and `≤ USD 55 per 1M example-passes` target come from [the existing cost plan](training-cost.md) and are **planning assumptions**, not measured SmolOCR results. The source handoff budgets Stage 1, Stage 2, 360M ablation, smoke, baseline evaluation, data prep, and a reserve. Do not silently repurpose the USD 45 reserve or assume free Modal credit.

Only after Russell accepts *all* Phase 0 baseline, Phase 1 pilot and Phase 2 A100 smoke gates:
1. Recheck current Modal H100 + CPU/RAM/Volume prices, timeouts, Starter limits and available credits.
2. Propose **a separate PR** that pins GPU, maximum duration, dataset sample cap, config, checkpoint policy, cost hard stop and run evidence.
3. Get Russell's explicit approval for a **15–20 minute H100 probe**, then measure actual sample-passes/s, sequences, tile counts, utilization and resulting H100 **USD/1M**. Recompute every estimated training line using those measurements.
4. If cost exceeds `USD 55/1M`, reduce Stage 2 scope or stop for another decision; **do not start full training automatically**, even if the timing probe passes.

## Evidence and educational companion

- Read [the notebook guide](../notebooks/README.md) alongside `notebooks/README.md`. Teach image patches → SigLIP2 → 2×2 connector → visual-token placement → decoder, crop formats and scoring, data preparation, trainable scopes, A100 memory and costs, and test failures. Separate **worked CPU arithmetic** from **observed GPU results**.
- For each Colab run: exact merged main SHA, model/dataset revisions, UTC time, operator, CUDA/framework versions, actual GPU/VRAM and CU rate, config/seed/CLI, manifest checksum, training/eval sample counts, raw per-sample outputs, losses/scores, units, warnings, failures, deviations and shutdown/unassign status.
- Store small hashed run evidence under `MyDrive/smolocr_runs/<timestamp>_<short-sha>/` and, **when separately permitted**, immutable compact prepared-data bundles under `MyDrive/smolocr_data/phase1/` as specified in [Phase 1A](PHASE_1A_DATA_ENGINEERING.md). Original executed notebook is immutable; reviewed version is separate.
- Codex checks the outputs and reruns score computations on CPU as feasible. ChatGPT interprets accepted evidence in the next plan. Update [the current handoff](../agent-handoff/HANDOFF.md) and [learning log](learning-log.md) with actual findings.

## PR breakdown proposed to Codex

1. **This PR:** governance, roles, canonical handoff and educational Phase 0–2 plan; documentation-only, no experiments.
2. **Evaluation harness PR:** Phase 0A data manifest, converters, scoring and unit tests.
3. **Baseline execution PR:** approved Phase 0B original Colab notebook, scores, CPU review and limitations.
4. **Data-prep PR + pilot PR:** Phase 1 CPU implementation and reviewed pilot distributions.
5. **Training-core PR + smoke-results PR:** Phase 2 safe integration and approved A100 pilot evidence.
6. **Later separate budget PR:** H100 probe proposal, only if gates 0–2 are accepted.

These are proposed work units, not pre-approved runs. Russell can reprioritize or split PRs after reviewing each gate.
