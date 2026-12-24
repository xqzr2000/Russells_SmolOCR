# SmolOCR current handoff — Phase 0–2 preparation

**Planning snapshot: December 24, 2026.** Reviewed `main` at `2d67d7525b2fdaa9354c5ed4a751b48acf010a24`; no open PRs were present at the time of review. Recheck both whenever a new session starts. **This document records a proposed workflow, not a completed GPU experiment or approval to spend.**

[Who We Are](README.md#who-we-are) · [Standing rules](../AGENTS.md) · [Phase plan](../docs/PHASE_0_2_PREPARATION_PLAN.md) · [Original 2026 handoff](../docs/handoff.md) · [Cost ledger](../docs/training-cost.md)

## Decision recorded with Russell

1. Establish a Qwen4-style PR-first, independently reviewed collaboration workflow, with a detailed Phase 0–2 plan.
2. **ChatGPT** plans, educates and reviews; **Codex** implements, tests, verifies and opens implementation/results PRs; **the Gemini-powered Colab agent** prepares and assists with notebooks; **Russell** approves, runs and merges.
3. Start with **CPU**, use **Colab A100-40GB** after explicit approval, and request A100-80GB only after evidence of a memory need.
4. Make the existing `notebooks/companion.ipynb` an evolving **educational walkthrough**, with worked architecture examples, original execution records and independent review, modeled on Qwen4.
5. **No H100 launch, no merge, and no Colab GPU usage are authorized by this planning work.** The USD 350 H100 envelope remains unchanged and locked.

## Verified at the planning snapshot

- Phase 0 scaffold exists; no trained weights or evaluation artifacts recorded in `results/`.
- `modal_apps/data_prep.py`, `modal_apps/train.py`, `modal_apps/eval.py`, `src/smolocr/eval/crops.py`, `converters.py`, and `teds()` in `metrics.py` contain `NotImplementedError`.
- `src/smolocr/model/connector.py` and tensor-layout helpers have initial code/tests; their integration with the actual pretrained models is not yet confirmed.
- Modal train/eval decorators currently request H100. **Do not call these entrypoints to try to get an A100.** Refactor shared logic first.
- `docs/handoff.md` is a historical plan; `docs/verification-plan.md` is an optional later Phase 6 study, out of current scope.
- The Colab agent's December handoff identified unknown licenses/access, token and tile distributions, evaluation conversion, nanoVLM integration, Modal limits and the H100 economic estimate. None have been verified by this PR.

## Work queue after Russell merges this PR

| Order | Assigned next owner | Proposed deliverable | Acceptance gate |
| --- | --- | --- | --- |
| **P0-A** | Codex | CPU evaluation harness: fixed OmniDocBench v1.5 crop manifest, converters, TEDS/TEDS-S, metric tests, small fixtures | Deterministic manifest, known-example tests and reproducible CPU run; no mock benchmark claims |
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

- **Phase 0: NOT PASSED.** Evaluation helpers and baseline runs missing.
- **Phase 1: NOT PASSED.** No sampled real token/tile distributions or checked data licenses.
- **Phase 2: NOT PASSED.** No integration, projector pilot or smoke evidence.
- **H100 economic gate: NOT MEASURED.** A100 validation cannot prove the projected H100 ceiling of `≤ USD 55 / 1M sample-passes`. The quoted `USD 4.75/H100-hour` is a December planning assumption, not a live quote. Verify current pricing and actual throughput at the separately approved H100 probe.

## Next handoff instructions

**First:** Russell reviews this planning PR. After merge, Codex should read `AGENTS.md`, this handoff and the Phase 0 task acceptance tests, then prepare a **Phase 0 CPU evaluation-harness PR**. No GPU is required for that PR. Do not claim a successful test until Codex actually runs it.

**Then:** After Russell accepts that code, the Colab agent prepares a *separately approved* A100 baseline notebook pinned to the latest merged SHA. Keep Phase 6 verification outside scope. Update this handoff in place whenever a PR changes the status.
