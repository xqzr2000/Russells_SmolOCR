# SmolOCR companion notebook — learning path

[Main project](../README.md) · [Phase 0–2 plan](../docs/PHASE_0_2_PREPARATION_PLAN.md) · [Who We Are](../agent-handoff/README.md#who-we-are) · [Current handoff](../agent-handoff/HANDOFF.md)

The existing [`companion.ipynb`](companion.ipynb) is the starting **educational companion**. Its presence does **not** mean a baseline evaluation, a model training run, or an H100 experiment has already happened. We will preserve the notebook's development history while adding evidence-backed chapters as experiments are completed.

Our goal is the same as in the [Qwen4 walkthrough](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/tree/main/notebooks): let a recruiter or learner understand not only what worked, but **how and why**, including mistakes and limits. Do not require readers to rent an H100 to learn the underlying concepts.

## Phase 0B execution records

**Read only. Avoid Run all.** These are Russell’s original executed exports. They retain live download and GPU settings, and Pass B can overwrite results. The protobuf workaround bypasses a version check. Keep these files unchanged. For CPU replay use the [review instructions](../results/phase0b/README.md#reproduction).

1. [CPU data and crop checks](phase0b/01_SmolOCR_Phase0B1_DataCheck_CPU.ipynb)
2. [L4 Pass A, Qwen and SmolDocling](phase0b/02_SmolOCR_Phase0B2_Baselines_L4_PassA.ipynb)
3. [L4 Pass B, both Paddle models](phase0b/02_SmolOCR_Phase0B2_Baselines_L4_PassB.ipynb)

The [notebook hashes](../results/phase0b/notebooks.sha256) verify the original bytes. No new runtime or downloads are required to read the results.

## Proposed chapters and teaching goals

| Chapter | What a reader should learn | Low-cost demonstration / evidence |
| --- | --- | --- |
| **1. Images become tokens** | How 512px tiles, SigLIP2 patches, 2×2 merge, 256 visual vectors/tile, `<|image|>` slots and 1D positions combine with text | CPU shapes and by-hand tensor arithmetic; [image walkthrough](../docs/how-a-vlm-reads-an-image.md) |
| **2. OCR as structured generation** | Why fixed prompts for `OCR:`, `Table:`, `Formula:` lead to different output formats | Tiny examples of text, HTML/OTSL and LaTeX; known-answer converter/metric fixtures |
| **3. Evaluating fairly** | Why the same OmniDocBench ground-truth crops isolate recognition from layout; TEDS/TEDS-S vs text distance | CPU crop manifest, known metrics; later actual baseline predictions and comparability caveats |
| **4. Data and provenance** | Synthetic labels, real document sources, shard layout, near-duplicate leakage and license decisions | Pilot samples, checksum examples, measured visual-token/target-token distributions |
| **5. Two-stage training** | What projector-only alignment changes vs full-model SFT; why an untested data pipeline threatens cost | Frozen-module/gradient tests and 360M/1.7B micro-run evidence after approved A100 |
| **6. Budget and cloud execution** | Activation vs optimizer VRAM, A100 fitting, checkpoints, resume, tokens/sec vs USD/1M, safe spend gates | Observed Colab measurements; later separately approved H100 probe and cloud-walker journal |
| **7. Outcomes and limits** | Comparison with PaddleOCR-VL and SmolDocling, failed attempts, what the baseline does and does not establish | Later independently reviewed results, scored samples, and clear caveats |

Chapters are a **roadmap**, not a statement that all these lessons/tests currently exist. Keep the original notebook where appropriate; new executed experiments should generally get their **own numbered Colab notebooks**, linked from this guide. The exact file layout can be refined in an approved notebook PR.

## Notebook rules

1. Prepare a **CPU-only narrative and mini demonstrations first**; large model/dataset downloads and GPU cells are gated `False` until Russell approves.
2. Every real execution notebook checks out the **exact merged `main` commit SHA**, prints the actual environment and run parameters, and captures outputs and failures.
3. Put notebook **execution evidence** next to each major claim; link detailed raw evidence in `results/` and small timestamped Drive artifacts. Never fabricate timings or fill a results table from estimates.
4. Preserve the **original Colab export**. If Codex fixes or reproduces part of it, commit a separately named reviewed notebook with differences and the scope of independent verification.
5. Teach why we downloaded to Colab `/content` instead of using Google Drive as a model/dataset cache: ephemeral local working storage avoids the large Drive transfer and capacity burden. Drive is for small evidence only.
6. Every GPU notebook includes a safe, initially disabled `CONFIRM_UNASSIGN = False` cleanup cell. An executed notebook does not confer authority to start another GPU session.
7. Use [writing conventions](../docs/WRITING_CONVENTIONS.md) and identify who planned, executed, and checked an experiment.
