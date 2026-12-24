# SmolOCR current handoff — Phase 0–2 preparation

**Phase 0A submitted for Russell's review · December 24, 2026.** Codex checked [merged PR #11](https://github.com/xqzr2000/Russells_SmolOCR/pull/11) at [ad3155148eddb59faf9be4fdf21d5c4031caeb21](https://github.com/xqzr2000/Russells_SmolOCR/commit/ad3155148eddb59faf9be4fdf21d5c4031caeb21). No other PRs were open at the start. Recheck live main and open PRs on resume. The Phase 0A branch is `codex/phase-0a-cpu-evaluation`. **No GPU or further download is authorized.**

[Who We Are](README.md#who-we-are) · [Standing rules](../AGENTS.md) · [Phase plan](../docs/PHASE_0_2_PREPARATION_PLAN.md) · [Original 2026 handoff](../docs/handoff.md) · [Cost ledger](../docs/training-cost.md)

## Decision recorded with Russell

1. Establish a Qwen4-style PR-first, independently reviewed collaboration workflow, with a detailed Phase 0–2 plan.
2. **ChatGPT** plans, educates and reviews; **Codex** implements, tests, verifies and opens implementation/results PRs; **the Gemini-powered Colab agent** prepares and assists with notebooks; **Russell** approves, runs and merges.
3. Start with **CPU**, use **Colab A100-40GB** after explicit approval, and request A100-80GB only after evidence of a memory need.
4. Make the existing `notebooks/companion.ipynb` an evolving **educational walkthrough**, with worked architecture examples, original execution records and independent review, modeled on Qwen4.
5. **No H100 launch, no merge, and no Colab GPU usage are authorized by this planning work.** The USD 350 H100 envelope remains unchanged and locked.

## Phase 0A evidence

- **Implemented by Codex** in `src/smolocr/eval/`. [Reproduction commands, scoring rules, upstream checks and Phase 0B API](../docs/PHASE_0A_EVALUATION.md) accompany the [fixed 50 IDs](../results/phase0a-50.json). Manifest SHA-256 `d56752e4f1c47742ae9994d8daf4250da9f7d2a070a95143bfe89092eda708ad`.
- **CPU checks** on Linux with Python 3.12.14. `uv sync --group dev` succeeded. `uv run pytest` reported 58 passed, 1 skipped (optional Torch connector). `uv run ruff check .` passed. The local release check passed 50 reference replays and 17 table perturbations.
- **Data** came from Russell's approved v1.5 annotation JSON and published LFS metadata only. The 17 text, 17 table and 16 formula boxes cover 48 pages. Research use only. No source text, weights or images committed. No paid compute, zero Modal spend.
- **Unverified** until separate approval and execution are real page checksums and dimensions, visual alignment, model outputs, latency, memory and crop/full-page comparability. No baseline or trained weights exist. CDM remains unavailable. Use the labeled LaTeX fallback.
- The H100-decorated Modal stubs remain off limits. Phase 1, Phase 2 and the optional Phase 6 verifier are outside this implementation.

## Work queue

| Order | Assigned next owner | Proposed deliverable | Acceptance gate |
| --- | --- | --- | --- |
| **P0-A** | Russell reviews Codex implementation | CPU harness and fixed ground-truth manifest submitted | Review the CPU evidence and approve or request changes |
| **P0-B** | Colab agent + Russell (after GPU approval); Codex reviews | A100-40GB baseline notebook on one shared 50-crop subset for four external models | Real predictions and per-type scores; explicit SmolDocling crop/full-page comparability and observed memory |
| **P1-A** | Codex | Environment-independent data-prep functions, licensing checks, sharding and contamination tests | CPU tests, deterministic sample IDs, documented source rights |
| **P1-B** | Colab agent + Russell (CPU); Codex reviews | 5k–10k pilot records, distribution estimates and representative samples | Real token/tile percentiles, especially olmOCR pages, and reviewed output samples |
| **P2-A** | Codex | nanoVLM/SmolLM2 wiring, checkpoint/token resizing, A100-compatible training core, budget guard, resume tests | Integration tests, no accidental Modal H100 dispatch; `max_samples` semantics explicit |
| **P2-B** | Colab agent + Russell (after GPU approval); Codex reviews | A100-40GB stage-1/projector pilot, optional 360M micro-run and 2k-example smoke study | Observable convergence/overfit, no hidden OOM, checkpoint/resume and actual A100 timings; note incomplete gates |
| **Later, not authorized** | Russell decides after review | 15–20 min Modal H100 probe and subsequent training plan | Measured H100 USD/1M samples, revised full-budget decision |

Sequence and detailed deliverables: [preparation plan](../docs/PHASE_0_2_PREPARATION_PLAN.md). Tasks can be subdivided into PRs; **do not merge code or publish a baseline without Russell's review**.

## Required run evidence and handoff payload

For any Colab study use the **exact SHA of merged `main`** targeted by the notebook (not this planning snapshot), plus:
- date and operator, agent contribution, resource authorization, Colab tier/actual GPU/VRAM, framework/CUDA versions, observed CU/resource usage and cleanup status;
- source/model/dataset revisions; exact commands/config, seeds, manifest hash, sample counts and holdout boundaries;
- raw per-sample predictions, converted scores, units and conversion errors; visible logs, deviations, failures and no silent replacements;
- local weights/datasets under `/content`; only small timestamped artifacts in `MyDrive/smolocr_runs/`; a hash/manifest for every archived artifact;
- an original executed notebook and, if needed, a separately identified reviewed edition.

Codex compares the recorded run with the **approved merged plan**, verifies offline computations and opens a results PR. ChatGPT interprets the checked results for the next decision; Russell accepts/rejects them.

## Current gates and blockers

- **Phase 0: NOT PASSED.** CPU implementation awaits review. Phase 0B predictions and evidence review remain outstanding.
- **Phase 1: NOT PASSED.** No sampled real token/tile distributions or checked data licenses.
- **Phase 2: NOT PASSED.** No integration, projector pilot or smoke evidence.
- **H100 economic gate: NOT MEASURED.** A100 validation cannot prove the projected H100 ceiling of `≤ USD 55 / 1M sample-passes`. The quoted `USD 4.75/H100-hour` is a December planning assumption, not a live quote. Verify current pricing and actual throughput at the separately approved H100 probe.

## Next handoff instructions

Russell reviews the Phase 0A implementation. After merge, Russell separately decides on the A100-40GB session and downloads for Phase 0B. The Colab agent must pin the exact **merged main SHA**, follow the [Phase 0B plan](../docs/PHASE_0_2_PREPARATION_PLAN.md#phase-0b--baselines-on-colab-a100-40gb) and use the [scoring API](../docs/PHASE_0A_EVALUATION.md#supply-predictions-in-phase-0b). Keep gates false by default. Verify the pinned annotation file, 48 approved source files and all 50 crops before inference. Stop on mismatches.

Run PaddleOCR-VL-0.9B, PaddleOCR-VL-1.6, SmolDocling-256M-preview and Qwen3.5-0.8B one at a time on the same IDs. Record greedy settings, prompt, token cap (target 2,048), format and failures. Keep SmolDocling page attempts separate from crop scores. Archive the original notebook and evidence listed above for Codex's independent CPU review. End with the guarded unassign cell and record actual release status.
