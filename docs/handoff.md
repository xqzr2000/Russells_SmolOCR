> **Note (Dec 5, 2026):** this is the original handoff, kept as written. The budget was later raised to USD 350 and re-costed at Modal's current H100 price; [training-cost.md](training-cost.md) supersedes §8.

# Handoff: SmolLM2-1.7B → PaddleOCR-VL-style document VLM

*Handoff written Dec 4, 2026, for a new repo and a new Claude Project. This file supersedes the earlier Llama-3.2-1B plan doc.*

Money is written as "USD 300", not with a dollar sign, so GitHub's math rendering doesn't treat two amounts on one line as a formula.

---

## 0. Handoff summary

**What this is.** A three-week, USD 300 project on Modal H100s: attach a vision encoder to SmolLM2-1.7B, train it in two stages on about 2.4M document samples, and measure how close it gets to PaddleOCR-VL-0.9B on the same OmniDocBench crops.

**Decisions already made**

| Date | Decision |
| --- | --- |
| Dec 4, 2026 | Post-train a pretrained LLM; don't pretrain a 1B from scratch (cost argument in §2). |
| Dec 4, 2026 | Backbone: SmolLM2-1.7B **base** (replaces Llama-3.2-1B: native nanoVLM support, Apache 2.0, FineWeb-Edu lineage). |
| Dec 4, 2026 | Framework: fork of nanoVLM, PyTorch, one H100 per run on Modal. |
| Dec 4, 2026 | Scope: text blocks, tables, formulas; English/Latin script; ground-truth crops; no layout model, no RL. |
| Dec 4, 2026 | Baselines: PaddleOCR-VL-0.9B (direct), PaddleOCR-VL-1.6 (ceiling), SmolDocling-256M (same lineage), Qwen3.5-0.8B (generalist). Granite-Docling V2 is excluded (§6). |
| Dec 4, 2026 | Ablation: SmolLM2-360M, same recipe, its own Stage 1, half the Stage 2 data. |

**Open decisions for Russell**

- [ ] Where this goes in the fall-2027 roadmap, with a start date. It is not in the Nov 23 roadmap (§3).
- [ ] Targets for the Predict cells, written down after Phase 2 measures throughput.

**Facts to verify in Phase 0 (from memory, not yet checked)**

- [ ] PubTabNet and UniMER-1M sizes and licences.
- [ ] SigLIP2 licence, and that nanoVLM loads SmolLM2-1.7B base with fixed task prompts.
- [ ] SmolDocling-256M's prompts for single-element crops (it was built for whole pages).
- [ ] ERNIE-4.5-0.3B's exact parameter count (about 0.36B, so SmolLM2-1.7B is about 5× larger).

**First three actions in the new repo**

1. Create the repo from the project template (§12): Codespace, uv, Modal app, spending limit.
2. Build the OmniDocBench crop list and the OTSL/DocTags → HTML converter.
3. Run the four baselines on 50 crops (Phase 0 gate).

---

## 1. Goal

Attach a vision encoder to SmolLM2-1.7B, train it for about USD 300 on Modal H100s, and measure how close it gets to PaddleOCR-VL-0.9B on the same document crops.

**The question the repo answers:** how much of PaddleOCR-VL's element-level accuracy can an open recipe reach with roughly a tenth of its training samples and a language model about five times larger?

**What "similar" means here.** The model does the same job as [PaddleOCR-VL-0.9B](https://arxiv.org/abs/2510.14528): read one cropped page element and write it out as text, an HTML table or LaTeX. It has the same build: a pretrained vision encoder, a new MLP projector, and a pretrained LLM, trained in two stages.

**Scope cuts (to fit USD 300):**

- No layout model. All models get ground-truth crops, so the comparison isolates recognition.
- Three element types: text blocks, tables, formulas. Charts are left out.
- English and Latin-script text only. PaddleOCR-VL covers 109 languages.
- No RL stage. [PaddleOCR-VL-1.6](https://huggingface.co/papers/2606.03264) adds continued pretraining, SFT and RL; this repo stops at SFT.

**Expected outcome:** it will not beat PaddleOCR-VL. The result is the size of the gap per element type and what it cost to get there.

## 2. Why a pretrained SmolLM2-1.7B, not a from-scratch 1B

The from-scratch LLM track (a 124M Llama-style model on FineWeb-Edu in CS336) raises the question: why not scale it up and use it as the backbone? The budget answers it.

SmolLM2-1.7B was trained on about 11 trillion tokens in a multi-stage curriculum. By the 6ND rule:

$$6 \times 1.71\text{B} \times 11\text{T} \approx 1.1\times10^{23}\ \text{FLOPs}$$

At about 3×10¹⁴ useful FLOP/s, that is roughly 100,000 H100-hours, or about USD 430k at Modal rates: about 1,400× this project's budget. The [SmolLM2 paper](https://arxiv.org/abs/2502.02737) gives its own estimate of about 1e23 FLOPs, or USD 250,000 of GPU compute, which confirms the order of magnitude.

Even a Chinchilla-optimal 1.7B (about 34B tokens) would take about 320 H100-hours, or USD 1,300: over four times the budget on the backbone alone. It would also have seen about 300× less data than SmolLM2. With a weak backbone, a bad eval score is ambiguous: broken projector, or an LLM that never knew the answer? A strong pretrained backbone removes that confound.

So the two tracks stay separate. The from-scratch LLM continues as its own learning project, with SmolLM2's published recipe as the measuring stick. This project borrows a finished checkpoint, and SmolLM2-1.7B is the from-scratch track's nearest fully open relative: Llama-style architecture, FineWeb-Edu data family, published recipe.

## 3. Where this fits in the roadmap

This project is not in the Nov 23 roadmap. It takes about three weeks and should start only after the "Now: finish and polish" items are done, or replace one of them on purpose.

- **Gap it fills:** supervised fine-tuning, which the roadmap lists as lower priority (A3 was RL only), plus a first multimodal model.
- **Link to the data agent:** a document-to-structured-data model is a tool the flagship data agent can call on DABStep's documents.
- **Employer-visible output:** a results table against a SOTA model, a cost breakdown, and a Modal journal for the cloud-walker notebook.

## 4. Model choices

The model is SmolLM2-1.7B (base) plus a SigLIP2-So400m encoder and a new 2-layer MLP projector, about 2.1B parameters in total, built on a fork of nanoVLM.

| Part | PaddleOCR-VL-0.9B | This repo |
| --- | --- | --- |
| Language model | ERNIE-4.5-0.3B, pretrained | SmolLM2-1.7B base, pretrained, text-only |
| Vision encoder | NaViT-style native resolution, initialized from Keye-VL | [SigLIP2](https://huggingface.co/docs/transformers/model_doc/siglip2)-So400m-patch16-512, pretrained |
| Image handling | Native resolution, any aspect ratio | 512 px tiles (nanoVLM image splitting) |
| Projector | 2-layer MLP with GELU, 2×2 merge, random init | Same: 2-layer MLP, 2×2 merge (256 tokens per tile), random init |
| Framework | PaddlePaddle | nanoVLM fork, PyTorch, run on Modal |

**Why SmolLM2-1.7B.** nanoVLM's decoder already implements the SmolLM2 architecture, so there is no porting work. It is Apache 2.0 and text-only: it has never seen images, which keeps the research question clean. Its recipe is fully published. [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) is a poor backbone for this test because it was trained on images from the start; it is a baseline instead.

**A useful reference point.** SmolLM2-1.7B + SigLIP-So400m is the skeleton of SmolVLM, built by the nanoVLM team. The [SmolVLM paper](https://arxiv.org/abs/2504.05299) gives reference hyperparameters for this pairing. One deliberate difference: SmolVLM-style models use a 4× pixel shuffle (64 tokens per 512 tile); this repo uses a 2×2 merge (256 tokens per tile), like Paddle, because dense text needs more visual tokens.

**Base vs instruct.** nanoVLM's released models use SmolLM2 *Instruct* checkpoints with a chat template. This repo uses the *base* model with fixed task prompts. Change the tokenizer/template config in Phase 0 and record the deviation in the README.

**Why SigLIP2-So400m.** SmolVLM's ablations found that larger language models gain more from a larger encoder, and a 1.7B LLM is large for this size class. SigLIP2 also has a NaFlex variant for native aspect ratio; it is the upgrade path if tiling hurts tables.

**Why nanoVLM.** The model and training loop fit in about 750 lines of PyTorch, it supports uv, and a 222M version [trains in about 6 hours on one H100](https://huggingface.co/lusxvr/nanoVLM-222M). Russell can read all of it.

**Fallbacks (stop rule: one session each):**

1. SmolLM2-1.7B too slow or over budget per 1M samples → SmolLM2-360M becomes the main run (the ablation's backbone).
2. So400m runs out of memory or is too slow → SigLIP2-Base-patch16-512, the encoder nanoVLM-450M uses.

**Licences.** SmolLM2 and nanoVLM are Apache 2.0. Confirm SigLIP2's licence in Phase 0 and record all of them in the README.

## 5. Training data

About 2.4M samples from open datasets plus synthetic text renders, against PaddleOCR-VL's 29M + 2.7M. The data pipeline is where most of Russell's own work goes, as it did for Paddle (public data plus synthesis).

| Task | Source | Samples | Target output | Stage |
| --- | --- | --- | --- | --- |
| Short text lines | Synthetic: FineWeb-Edu passages rendered with varied fonts, sizes, noise and blur | 1.0M | Plain text | 1 |
| Text blocks | Synthetic renders (as above, full paragraphs and columns) | 500k | Plain text | 2 |
| Full pages | [olmOCR-mix-1025](https://huggingface.co/datasets/allenai/olmOCR-mix-1025), real PDF pages with GPT-4.1 transcriptions | 100k | Markdown | 2 |
| Tables | PubTabNet (approx. 500k tables from papers) | 400k | HTML | 2 |
| Formulas | UniMER-1M (approx. 1M formula images) | 400k | LaTeX | 2 |

**Synthetic renders.** Reuse the FineWeb-Edu shards from CS336. Rendering text with known ground truth costs only CPU time, and it is the part of the recipe Russell designs himself. The backbone was pretrained on FineWeb-Edu text and now learns to read images of it.

**Contamination check.** OmniDocBench is the test set, so no test page may appear in training. Hash every training image (perceptual hash) and drop near-duplicates of OmniDocBench pages and crops. Report how many were dropped.

**Licences.** olmOCR-mix-1025 is ODC-BY. Check PubTabNet's and UniMER-1M's licences before download.

**Storage.** Pre-process on CPU into sharded parquet (image bytes + target text) on a Modal Volume, so GPU time is never spent decoding PDFs.

## 6. Training recipe

Two stages, the same shape as PaddleOCR-VL's, at about a tenth of the sample count.

| | Stage 1: alignment | Stage 2: instruction SFT |
| --- | --- | --- |
| Trains | Projector only (encoder and LLM frozen) | All parameters; encoder at 0.1× the LR |
| Data | 1.0M short synthetic text lines | 1.4M unique samples (text, pages, tables, formulas) |
| Epochs | 1 | 2 (2.8M sample-passes) |
| Starting LR | 1e-3, cosine | 1e-5, cosine, 3% warmup |
| Prompt | Fixed task prompt ("OCR:") | One prompt per task ("OCR:", "Table:", "Formula:") |
| Paddle's version | All parameters, 29M samples, LR 5e-5 → 5e-6 | All parameters, 2.7M samples × 2 epochs, LR 5e-6 → 5e-7 |

Paddle's figures are from its [technical report](https://arxiv.org/abs/2510.14528). The learning rates on the left are starting points for the smoke test, not tuned values.

**Why Stage 1 freezes everything but the projector.** Paddle had 29M samples to align with all weights moving. With 1M samples, a random projector's early gradients can damage the pretrained LLM, so the LLaVA-style freeze is safer.

**Run settings.** One H100 per run, bf16, gradient checkpointing, packed sequences up to 4,096 tokens (inside SmolLM2's context), tables longer than that dropped. Checkpoint to a Modal Volume every 30 minutes and resume on preemption. Save Stage 2 checkpoints at 25%, 50% and 100% for a learning curve at no extra cost.

## 7. Evaluation and comparison

All models read the same ground-truth crops from OmniDocBench v1.5, so the test measures recognition only. HunyuanOCR's report evaluated [cropped OmniDocBench tables and formulas](https://arxiv.org/abs/2511.19575) the same way.

**Test set.** Crop every text block, table and formula from the OmniDocBench v1.5 ground-truth boxes. Use all of them, or a fixed random 1,000 per type if inference gets slow. Commit the crop list.

**Metrics.**

- Text blocks: normalized edit distance (lower is better).
- Tables: TEDS and TEDS-S (structure only), on HTML.
- Formulas: CDM if it installs in one session, otherwise normalized edit distance on cleaned LaTeX.
- For every model: parameters, training samples, crops per second on one H100, and training cost where known.

**Output converters (Phase 0).** PaddleOCR-VL writes tables in OTSL, and SmolDocling writes DocTags with OTSL tables. Convert both to HTML before TEDS (docling-core can do it), and unit-test the converter on a few tables.

**Models compared.**

| Model | Params | Role |
| --- | --- | --- |
| This repo, Stage 1 only | ~2.1B | What alignment alone buys |
| This repo, Stage 2 (25%, 50%, 100%) | ~2.1B | The result, plus a learning curve |
| [PaddleOCR-VL-0.9B](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) (v1) | 0.9B | Direct comparison: the 29M-sample recipe this repo copies |
| [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | 0.9B | Ceiling: current best, with CPT, SFT and RL |
| [SmolDocling-256M](https://huggingface.co/docling-project/SmolDocling-256M-preview) | 0.26B | Same lineage, expert-trained: SmolLM2-135M + SigLIP-Base, 8× smaller |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 0.8B | Generalist small VLM, no OCR specialization |
| Ablation: SmolLM2-360M + same encoder | ~0.8B | Does backbone size matter? (Paddle chose 0.3B) |

Use each model's own task prompts, run all inference through vLLM or transformers on one H100, and fix the decoding settings (greedy, the same max tokens). SmolDocling was built for whole pages; if it does badly on crops in Phase 0, note it and give it page-level input cut to the same elements instead.

**Why SmolDocling-256M and not Granite-Docling V2 (2B).** Matching parameter count is the wrong weight class: this repo's multimodal part gets about 2.4M samples and USD 300, so a loss to an industrially trained 2B model would tell nothing new. Granite-Docling V2 is also not in the same lineage. It is built from a pruned Granite 4.0 1B and writes DocLang, so it would be a second ceiling (PaddleOCR-VL-1.6 already fills that role) and need another converter. SmolDocling-256M shares the SmolLM2 + SigLIP lineage at 8× smaller size: an expert-trained small model against a lightly trained large one. Either result answers a real question: does recipe beat backbone size in document OCR? SmolDocling's successor is granite-docling-258M; SmolDocling stays as the baseline because of the shared lineage.

*Supporting evidence (kept in the CS336 repo, not here):* the 124M model at 3B vs 10B tokens shows the same parameter count giving different capability. If the 3B point is a mid-run checkpoint of a cosine schedule, note that its learning rate hadn't decayed, so the comparison mixes more tokens with annealing.

**Results (filled in during Phase 4).**

| Model | Text edit distance ↓ | Table TEDS ↑ | Formula score ↑ | Crops/s | Training cost |
| --- | --- | --- | --- | --- | --- |
| This repo, Stage 2 | | | | | |
| Ablation, SmolLM2-360M | | | | | |
| PaddleOCR-VL-0.9B | | | | | |
| PaddleOCR-VL-1.6 | | | | | |
| SmolDocling-256M | | | | | |
| Qwen3.5-0.8B | | | | | |

**Headline chart for the README:** score against training samples (log scale) per element type, with this repo's learning curve next to Paddle's single point.

## 8. Budget

USD 300 buys about 72 H100-hours. Modal charges [about USD 3.95 an hour for an H100](https://dupple.com/learn/modal-pricing); a typical container's CPU and memory bring that to about USD 4.17.

| Line item | Planned cost (USD) |
| --- | --- |
| Smoke tests and throughput | 15 |
| Data prep (CPU only) | 10 |
| Stage 1 alignment (1M samples, frozen backbone) | 29 |
| Stage 2 SFT (2.8M sample-passes) | 140 |
| LLM-size ablation (own Stage 1 on 500k + Stage 2 on 1.4M passes) | 40 |
| Evaluation (6 models + ablation) | 15 |
| Reserve | 51 |
| **Total** | **300** |

**Planning rate: about USD 46 per 1M training samples** (estimate, from the 6ND rule). A one-tile sample is about 1,024 encoder patches and 450 LLM tokens; tables and pages need more tiles, so the average is set at 1.2e13 FLOPs.

$$\text{FLOPs/sample} \approx 6\,(0.4\text{B}\cdot 1024 + 1.71\text{B}\cdot 450) \approx 7\times10^{12}\ \text{(one tile)}$$

At 3e14 useful FLOP/s (about 30% of an H100's bf16 peak), 1M samples take about 11 hours, or about USD 46. Phase 2 replaces this with a measured rate from a batch that includes full pages and tables (multi-tile samples dominate the average).

**Ablation cost.** The 360M backbone cuts the one-tile cost to about 3.4e12 FLOPs, roughly half. It needs its own Stage 1 because its hidden size differs, so the projector can't be reused.

**Spending rules.**

- Set a Modal workspace spending limit at USD 300, if the plan offers one.
- Every training function takes a hard `max_samples` and a timeout, set in code before launch.
- If Phase 2 measures more than USD 46 per 1M, scale Stage 2's sample count down to hold its line at USD 140. Don't spend the reserve to keep the sample count.
- The USD 51 reserve is only touched after the evaluation results exist.

## 9. Phases and timeline

Six phases over about three weeks. Phases 0–2 cost about USD 25 and must pass their gates before the first real training run.

1. **Phase 0 · Setup** (days 1–2, about USD 0)
    - Repo from the template: Codespace, uv, Modal app, spending limit, OmniDocBench crop list.
    - nanoVLM config: SmolLM2-1.7B *base*, fixed task prompts, 2×2 merge (deviations recorded in the README).
    - OTSL/DocTags → HTML converter with unit tests.
    - Run PaddleOCR-VL-0.9B, PaddleOCR-VL-1.6, SmolDocling-256M and Qwen3.5-0.8B on 50 crops.
    - *Gate: the harness scores all four baselines, tables included.*
2. **Phase 1 · Data** (days 3–6, about USD 10 CPU)
    - Render synthetic text; convert olmOCR pages, PubTabNet and UniMER-1M into sharded parquet.
    - Hash-check against OmniDocBench; look over 200 samples per task in a viewer.
    - *Gate: no test-set matches left, and the samples look right.*
3. **Phase 2 · Smoke test** (day 7, about USD 15)
    - Overfit 2,000 samples with SmolLM2-1.7B loaded; measure samples per second on a mix with full pages and tables.
    - Recompute every budget line from the measured cost per 1M samples.
    - *Gate: loss near zero on the 2,000 samples, and measured cost at most USD 55 per 1M (above 46 → Stage 2 is scaled down).*
4. **Phase 3 · Training** (week 2, about USD 169)
    - Stage 1 alignment (1M samples) and a quick check that it reads short lines, then Stage 2 SFT.
    - *Gate: the 25%, 50% and 100% Stage 2 checkpoints are saved.*
5. **Phase 4 · Evaluate and ablate** (week 3, about USD 55)
    - Full crop evaluation of every model, the SmolLM2-360M ablation, the results table and chart.
6. **Phase 5 · Write-up** (week 3, USD 0)
    - README, filled-in companion notebook, public post, Modal journal for the cloud-walker notebook.

Each phase ends with a learning-log entry. A gate that fails sends the work back to the phase above it, never forward to training.

## 10. Companion notebook (one notebook, chapters)

One Colab-runnable notebook, per the project template. It loads committed predictions and scores, so it runs with no keys or GPUs. The concept material (patches, SigLIP, alignment, instruction tuning, dynamic resolution) goes in as short explanation cells inside these chapters rather than as separate tutorial notebooks.

Chapters: 1 Setup and baselines · 2 Data · 3 Stage 1 · 4 Stage 2 · 5 Evaluation and ablation.

**Predict (before the matching run cell):**

1. Stage 1 only: will the model produce anything usable on a table crop, or just plain text?
2. Which element type will have the largest gap to PaddleOCR-VL-0.9B, and by roughly how much?
3. Learning curve: will the score still be rising between the 50% and 100% Stage 2 checkpoints?
4. Will this repo's 2.1B model beat SmolDocling-256M, which is 8× smaller but expert-trained?
5. Ablation: will the 360M backbone lose more on tables or on text?

**Work it by hand:**

1. Vision tokens for a 1024×512 crop: two 512 tiles, 32×32 patches each, 2×2 merge.
2. The 6ND cost of Stage 2 for the measured tokens, checked against the Modal bill.
3. The 6ND cost of SmolLM2-1.7B's 11T-token pretraining (verifies §2).
4. Normalized edit distance between two short strings.
5. TEDS for a 2×2 table with one wrong cell.

**In my words:** two or three sentences closing each chapter, plus one paragraph answering the question in §1.

## 11. Risks, stop rules and finish line

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Throughput below plan | Phase 2 cost above USD 46 per 1M | Scale Stage 2 down to hold USD 140 |
| 1.7B backbone too expensive end-to-end | Recomputed budget over USD 300 even after scaling | SmolLM2-360M becomes the main run |
| Base model mishandles task prompts | Garbage continuations in the smoke test | SmolLM2-1.7B-Instruct with its chat template |
| Out of memory on long tables | OOM on table batches | Drop tables over 4,096 tokens; smaller encoder |
| SmolDocling fails on crops | Empty or page-style output on crops | Page-level input cut to the same elements; note it |
| Converter errors skew TEDS | Unit tests fail on known tables | Fix before any baseline numbers are recorded |
| Test pages leak into training | Hash matches with OmniDocBench | Drop them; report the count |
| CDM won't install | Rendering errors | Edit distance on cleaned LaTeX |
| Preemption mid-run | Container restarts | Resume from the last 30-minute checkpoint |

**Finish line:**

- [ ] Results table filled for all models, with the learning curve
- [ ] Total Modal spend at or under USD 300, with the bill in the README
- [ ] README with results, limits and licences
- [ ] Companion notebook with every blank cell filled in and committed
- [ ] One short public post in Russell's words about one finding
- [ ] Modal journal added to the cloud-walker notebook

## 12. Working rules and repo layout (from the project template)

- **Environment:** GitHub Codespaces with `.devcontainer/` and uv (`pyproject.toml` + `uv.lock`). Modal only when needed, driven from the Codespace. Keys in Codespaces secrets, never in files.
- **Division of work:** the coding agent writes code and tests as small PRs. Russell owns the decisions and checks, and asks at least one "why is it done this way?" before each merge.
- **Stop rule:** if plumbing isn't working after one session, take the fallback and move on.
- **Learning log:** one entry per session, about 15 lines: what ran, what was found, what changed.

```text
├── README.md                 # results, limits, licences, cost
├── docs/
│   ├── handoff.md            # this file
│   ├── learning-log.md
│   ├── training-cost.md      # budget vs actual, per phase
│   └── modal-runbook.md      # setup, volumes, checkpoints, resume
├── notebooks/
│   └── companion.ipynb       # the one notebook, five chapters
├── src/
│   ├── data/                 # renderers, converters, sharding, hash check
│   ├── model/                # nanoVLM fork changes
│   └── eval/                 # crops, metrics, OTSL/DocTags → HTML
├── modal/                    # Modal apps: train, eval
└── results/                  # committed predictions and scores
```

## 13. Sources

- [PaddleOCR-VL technical report](https://arxiv.org/abs/2510.14528): architecture, initialization, two-stage recipe (Table 1)
- [PaddleOCR-VL-1.6 report](https://huggingface.co/papers/2606.03264) and [model card](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6)
- [SmolLM2 paper](https://arxiv.org/abs/2502.02737) and [SmolLM2-1.7B model card](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B): 11T tokens, about 1e23 FLOPs
- [SmolVLM paper](https://arxiv.org/abs/2504.05299): encoder size versus LLM size
- [SmolDocling paper](https://arxiv.org/abs/2503.11576) and [model card](https://huggingface.co/docling-project/SmolDocling-256M-preview)
- [Granite-Docling V2 2B model card](https://huggingface.co/ibm-granite/granite-docling-v2-2b): excluded baseline
- [nanoVLM repository](https://github.com/huggingface/nanoVLM), [nanoVLM-222M model card](https://huggingface.co/lusxvr/nanoVLM-222M), [blog post](https://huggingface.co/blog/nanovlm)
- [SigLIP2 in transformers](https://huggingface.co/docs/transformers/model_doc/siglip2): NaFlex variant
- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [olmOCR-mix-1025 dataset card](https://huggingface.co/datasets/allenai/olmOCR-mix-1025)
- [HunyuanOCR technical report](https://arxiv.org/abs/2511.19575): element-level crop evaluation on OmniDocBench
- [Modal pricing summary, Nov 2026](https://dupple.com/learn/modal-pricing): H100 rate and CPU/memory surcharge
