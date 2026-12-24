# SmolOCR current handoff — Phase 0–2 preparation

**Phase 0 initial feasibility accepted; documentation reorganized for recruiter review · December 24, 2026.** [PR #12](https://github.com/xqzr2000/Russells_SmolOCR/pull/12) merged the CPU harness at [2259a75](https://github.com/xqzr2000/Russells_SmolOCR/commit/2259a75653cf73296e7581aac14e358dea38dcb9), the actual Colab revision. The results branch `codex/phase-0b-baseline-review` starts at [a879dec](https://github.com/xqzr2000/Russells_SmolOCR/commit/a879dece23f15756820b0892c011df362487d557) after [PR #13](https://github.com/xqzr2000/Russells_SmolOCR/pull/13). Its evaluation code is unchanged. [PR #14](https://github.com/xqzr2000/Russells_SmolOCR/pull/14) merged the verified review; Russell accepted the **initial** L4 feasibility evidence with the separate wrapper diagnostic. A100 validation, CDM and larger-sample scoring remain open. Recheck live main and open PRs on resume.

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
- Russell’s Colab CPU run subsequently checked all 48 page files and 50 crops. Codex checked the recorded hashes and dimensions against the manifest. Independent review did not download page images.
- The H100-decorated Modal stubs remain off limits. Phase 1, Phase 2 and the optional Phase 6 verifier are outside this implementation.

## Phase 0B evidence

- Russell operated Colab with the Gemini-powered Colab agent. The [original exports](../notebooks/README.md#original-executed-colab-notebooks) retain active download and GPU flags. Read them as evidence. Avoid Run all.
- Codex verified both Drive exports (7 + 19 checksums), rebuilt the targets from the separately approved pinned annotation JSON and reproduced every saved score and error. See the [results and CPU replay commands](../results/phase0b/README.md) and [audit](../results/phase0b/audit.json).
- Both Paddle models converted 17/17 tables. Both Pass A models originally converted 0/17. An opt-in diagnostic recovered 16 Qwen and 14 SmolDocling tables and all 16 tagged SmolDocling formulas. Four table failures remain. Formula scores use cleaned-LaTeX NED. CDM and aligned page scoring remain open.
- The operator reports the planned A100 was unavailable. Actual hardware was L4, 22.03 GiB. Recorded intervals imply about 2.612 Colab CU including the duplicate run. Final billing is unknown. Modal H100 remains locked at USD 0 spent of USD 350.

## Work queue

| Order | Assigned next owner | Proposed deliverable | Acceptance gate |
| --- | --- | --- | --- |
| **P0-A** | Merged in PR #12 | Fixed CPU harness and manifest | Retain as the baseline scoring contract |
| **P0-B** | Accepted for initial feasibility | Four L4 baselines, CPU replay and separate wrapper diagnostic | L4 accepted as a documented deviation; wrapper removal is an opt-in diagnostic, not a retroactive rewrite; A100/large-sample/CDM remain open |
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

- **Phase 0 initial feasibility: ACCEPTED WITH LIMITATIONS.** The scoring replay passed. Russell accepted the L4 substitution as recorded evidence, not as A100 performance, and the strict wrapper removal as a **separate diagnostic**. Default raw-run scores are unchanged. Full scale benchmark readiness and CDM remain open.
- **Phase 1: NOT PASSED.** No sampled real token/tile distributions or checked data licenses.
- **Phase 2: NOT PASSED.** No integration, projector pilot or smoke evidence.
- **H100 economic gate: NOT MEASURED.** A100 validation cannot prove the projected H100 ceiling of `≤ USD 55 / 1M sample-passes`. The quoted `USD 4.75/H100-hour` is a December planning assumption, not a live quote. Verify current pricing and actual throughput at the separately approved H100 probe.

## Next handoff instructions

Russell has merged [results PR #14](https://github.com/xqzr2000/Russells_SmolOCR/pull/14) and accepted initial Phase 0 feasibility with stated limits. [The recruiter-facing project guide](../README.md), [results index](../results/README.md), and [visual learning guide](../notebooks/README.md) merged in [PR #15](https://github.com/xqzr2000/Russells_SmolOCR/pull/15). A follow-up PR rewrites the main README around Russell's motivation and the team of agents; no experiment or gate changes. Next: prepare **Phase 1A CPU data and licensing implementation** for review. No further downloads, Colab jobs or H100 runs are authorized by these results.
