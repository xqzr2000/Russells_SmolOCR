# SmolOCR

**An open, budget-limited recipe for a document OCR vision-language model:** SigLIP2 vision encoder + SmolLM2-1.7B, trained on Modal H100s for at most USD 350, and measured against PaddleOCR-VL on the same document crops.

> **Phase 0B under review.** Russell ran four external baselines on 50 crops using a Colab L4. Codex reproduced all 200 scores and errors on CPU. [See the results and conversion failures](results/phase0b/README.md). SmolOCR training has yet to begin. Modal spend remains USD 0 of USD 350.

**Current collaboration and pre-H100 plan:** [Who We Are and agent workflow](agent-handoff/README.md) · [current handoff](agent-handoff/HANDOFF.md) · [Phase 0–2 preparation and acceptance gates](docs/PHASE_0_2_PREPARATION_PLAN.md) · [companion notebook learning path](notebooks/README.md). **The USD 350 Modal budget is still a planning envelope, not spending authorization.**

## The question

We live in an unusual moment for AI: excellent models are open-weight and a download away, but the compute to train them is still scarce.

**Running a frontier-scale open model at home is now possible.** Meta's [Muse Spark Open](https://huggingface.co/blog/meta-muse-spark-open) is an 816B-parameter mixture-of-experts model with about 42B parameters active per token. Meta says its 4-bit build runs on [two M5 Ultra Mac Studios with 512 GB each](https://www.digitalapplied.com/blog/meta-muse-spark-open-open-weights-licence-hardware), linked over Thunderbolt 5. At [USD 22,299 per machine](https://www.techrepublic.com/article/news-apple-mac-studio-512gb-ram-price-specs/), that is about USD 45,000 of desktop hardware: expensive, but something one person can buy, plug in and run on a desk.

**Training is a different story.** Even H100s, no longer NVIDIA's newest GPUs, are hard for one person to own. They usually come as eight GPUs in one server. A [DGX H100](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) is an 8U, 130 kg rack unit that draws up to 10.2 kW, and a used 8×H100 node is [valued at about USD 195,000](https://www.amcompute.com/gpu-server-values/h100). It needs data-centre power, cooling and specialists to keep it running. NVIDIA rates each system's fan noise at [about 99 dB of acoustic power](https://docs.nvidia.com/dgx-superpod/design-guides/dgx-superpod-data-center-design-h100/latest/sound.html) and plans hearing protection for the people who work near it. It is not a basement machine. For this project, the only practical way to get H100 time is to rent it by the second on Modal.

So for an individual, the scarce resource is not weights but training: the samples and tokens you can afford to push through a model. That leads to this project's question:

> **When weights are free and training is expensive, how does a larger model with light task training compare with a smaller model trained professionally on far more data?**

Concretely: **how much of PaddleOCR-VL's element-level accuracy can an open recipe reach with less than a tenth of its training samples and a language model about five times larger?**

| | Baidu's PaddleOCR-VL-0.9B | Russell's SmolOCR |
| --- | --- | --- |
| Language model | ERNIE-4.5-0.3B (about 0.36B) | SmolLM2-1.7B (1.71B), about 5× larger |
| Whole model | 0.9B | about 2.1B |
| Document training samples | about 31.7M (29M + 2.7M), by an industrial team | about 2.4M (1.0M + 1.4M), on USD 350 of rented H100s |

"Light training" here means the document training. SmolLM2-1.7B itself is fully pretrained (11T tokens), and that is the part open weights give away for free. What one person can afford only in small amounts is the multimodal, OCR-specific training on top of it.

The model does the same job as [PaddleOCR-VL-0.9B](https://arxiv.org/abs/2510.14528): read one cropped page element (a text block, a table or a formula) and write it out as plain text, an HTML table or LaTeX. It is not expected to beat PaddleOCR-VL. The result is the size of the gap per element type, and what it cost to get there. [SmolDocling-256M](#baseline-choice-why-smoldocling-256m-not-granite-docling-v2-2b) asks the same question from the other side: a model 8× smaller than SmolOCR, trained by experts.

This is a learning project: my first multimodal model, supervised fine-tuning for long structured output, and a cloud training budget run end to end with every cost written down.

## Where this project comes from: CS336 and CMU 11-768

SmolOCR is part of a longer learning path, and two earlier repositories hold the work it builds on:

- **[Stanford-CS336-Llama-Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation):** language models trained from random weights in three tracks (22.7M, 124.7M and 1.38B parameters), fine-tuned on SST-5 sentiment classification and, at 1.38B, into a chat model, following [Stanford CS336](https://cs336.stanford.edu/) and [CMU 11-711](https://cmu-l3.github.io/anlp-fall2025/).
- **[cmu-11-768-assignment-3](https://github.com/xqzr2000/cmu-11-768-assignment-3):** reinforcement-learning post-training of Qwen3.5-4B on rented Modal H100s, for CMU 11-768.

Both have the code, notebooks, logs and results behind everything summarised here.

### What CS336 already taught me

| Track | Model | Result |
| --- | --- | --- |
| 1 · Learn | 22.7M Transformer on TinyStories, Colab T4 | 327.68M tokens, validation loss 1.41 |
| 2 · Practice | 124.7M Llama-style model on FineWeb-Edu, Colab L4 | 10.0B tokens, validation loss 2.984, **31.19% HellaSwag against 29.65% for OpenAI's GPT-2 124M**; fine-tuned on SST-5 sentiment, **52.2% test accuracy**, level with GPT-2 124M |
| 3 · Challenge | 1.38B model on 6.93B ClimbMix tokens, 8×H100 on Modal | **DCLM CORE 0.2584, level with GPT-2 XL's 0.2565** (one run, inside the spread of identical runs); SFT and DPO chat models [released on Hugging Face](https://huggingface.co/xqzr200/Llama-CS336-Track3-1.4B-SFT); USD 156.10. Completed December 20, 2026 |

Along the way I built and debugged:

- **Model internals:** a byte-level BPE tokenizer, a decoder-only Transformer, causal attention, RoPE, RMSNorm, SwiGLU and grouped-query attention.
- **Pretraining from random weights:** AdamW, warmup–stable–decay schedules, bf16 and FP16 mixed precision, gradient accumulation.
- **Experiment design:** learning-rate sweeps, held-out validation, branching a run to compare decay points, and evaluating against an outside model on HellaSwag.
- **Fine-tuning and evaluating a pretrained model:** SST-5 sentiment classification with four methods (zero-shot prompting, a linear probe, LoRA and full fine-tuning) on three models, learning rates chosen on a dev split, 3 seeds, test results read only for the chosen settings, and a [released classifier](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1) whose 51.58% test accuracy a script reproduces on a CPU.
- **Training systems and reproducibility:** throughput and memory probes, reusable token caches, resumable checkpoints, and releases with a script that reproduces their validation loss on a CPU.
- **A 1B-scale run on rented H100s (Track 3):** multi-GPU training on an 8×H100 Modal node with Muon and AdamW, DCLM CORE evaluation, chat SFT and DPO with ChatCORE, a cost cap per phase, and a Hugging Face release whose chat notebook reproduces the transcripts word for word.

### What CMU 11-768 already taught me: post-training on H100s

In one week I implemented the missing training code of the course's ScottyRL starter and post-trained [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) with a rank-32 LoRA adapter, using reinforcement learning on two agent tasks. Training ran through SkyRL on Modal H100s: vLLM sampled rollouts and Megatron updated the adapter.

| Task | Result |
| --- | --- |
| Number Search (6 runs: REINFORCE, GRPO with groups of 2 and 8, sync vs async, importance weighting) | sync GRPO with groups of 8 went from 35.5% to 99.0% success in 50 steps; async took 24.6 minutes against 49.0 for sync |
| TextCraft (async GRPO, stopped at step 41 of 50) | Per-attempt success 6.5% for the base model, 53.5% with the adapter (pass@4: 14% to 68%) |
| Cost | About USD 262 of Modal spend for the week |

Along the way I learned:

- **RL post-training:** REINFORCE and GRPO advantages, token-level masks and log probabilities, sync vs async rollouts, staleness and importance weighting, LoRA on a pretrained model.
- **Running paid GPU jobs on Modal:** workspace spend limits, detached runs that keep going with the Codespace closed, checkpoint-aware retries, a silence watchdog for stalled requests, and serving adapters through vLLM for evaluation.

SmolOCR reuses those Modal habits from day one rather than learning them again.

### Track 3 finished, and why SmolOCR still uses SmolLM2-1.7B

On December 6 I paused Track 3 and planned to put its money here instead. On December 19 I restarted it under its own USD 300 limit, and on December 20 it finished. A 1.38B model trained from random weights reached GPT-2 XL's DCLM CORE score, and SFT and DPO turned it into a chat model, for USD 156.10 in all. The [CS336 README](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/README.md#3-track-3-a-gpt-2-xl-level-model) and [learning log](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/Learning-Progress.md) record both decisions. **SmolOCR's plan and its separate USD 350 budget are unchanged.**

Track 3 didn't change the choice of backbone. The reasons still hold now that the model exists:

- **My 1.38B model saw 6.93B tokens. SmolLM2-1.7B saw 11T**, about 1e23 FLOPs or USD 250,000 of compute on 256 H100s ([SmolLM2 paper](https://arxiv.org/abs/2502.02737)), roughly 1,600 times more tokens. Track 2 already showed what tokens are worth at a fixed size (see [Baseline choice](#baseline-choice-why-smoldocling-256m-not-granite-docling-v2-2b)), and Track 3's chat transcripts show a fluent model that still gets basic facts wrong.
- **SmolOCR needs a strong backbone.** If a home-trained backbone read documents badly, I couldn't tell a broken projector from an LLM that never knew the answer. A strong pretrained backbone removes that confound.

The original plan, [docs/handoff.md](docs/handoff.md), is kept as written, so you can see how the reasoning and the decisions developed.

### What SmolOCR teaches that neither CS336 nor my RL work did

- **Multimodal modelling:** images as patches, SigLIP2 as a vision encoder, tiling for high-resolution pages, and a projector that maps vision features into an LLM's embedding space.
- **How a VLM reads an image, at the level of tensor shapes:** I first assumed a vision model describes the image in text and the LLM reasons over that text. It doesn't: image patches become vectors that sit in the LLM's input sequence next to the text, with no text in between. My study notes, [docs/how-a-vlm-reads-an-image.md](docs/how-a-vlm-reads-an-image.md), trace one crop from pixels to the LLM's positions, and compare how SmolOCR and PaddleOCR-VL give the LLM spatial position.
- **Choosing what to train, part by part:** CS336 trained every weight from random init, and 11-768 kept Qwen frozen behind a LoRA adapter. Here a new projector is trained against a frozen encoder and LLM, then all 2.1B parameters are unfrozen with per-module learning rates.
- **Supervised fine-tuning for structured generation:** 11-768 learned from a binary reward on episodes the model generated itself, CS336's SST-5 experiment fine-tuned a classifier (one hidden state, a new head, five labels), and Track 3's chat SFT taught short conversational replies. Here the model learns to *write* what it reads in an image, with a token-level cross-entropy loss over long text, HTML and LaTeX targets, full-parameter rather than LoRA, in my own PyTorch training loop (a nanoVLM fork) instead of SkyRL and Megatron behind an API.
- **Building a supervised dataset from scratch:** the RL tasks came with ready-made environments, and SST-5 is a ready-made labelled dataset. Here I render synthetic text with known ground truth, convert PDFs, tables and formulas into image–target pairs, and check training data for test-set contamination.
- **Structured outputs and their metrics:** plain text, HTML tables and LaTeX, scored with edit distance, TEDS and output converters rather than validation loss.
- **Benchmarking against the state of the art:** running other teams' models with their own prompts on the same crops, and reporting the gap honestly.

What it won't teach, because Track 3 already did: my own multi-GPU distributed training on 8×H100s, the Muon optimizer, and pretraining-scale evaluation with DCLM CORE. (In 11-768, SkyRL handled the multi-GPU part.)

## Architecture

```text
 image crop ──► 512 px tiles ──► SigLIP2-So400m ──► 2×2 patch merge ──► MLP projector ──► SmolLM2-1.7B base ──► text / HTML / LaTeX
               (+1 global tile)   (1,024 patches      (256 tokens         (4,608 → 2,048,     (prompt: "OCR:",
                                   per tile)           per tile)           GELU, 2,048)        "Table:", "Formula:")
```

| Part | PaddleOCR-VL-0.9B | SmolOCR |
| --- | --- | --- |
| Language model | ERNIE-4.5-0.3B | [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B) base, text-only, Apache 2.0 |
| Vision encoder | NaViT-style, native resolution | [SigLIP2-So400m-patch16-512](https://huggingface.co/google/siglip2-so400m-patch16-512), Apache 2.0 |
| Image handling | Native resolution | 512 px tiles plus a global tile ([nanoVLM](https://github.com/huggingface/nanoVLM) splitting) |
| Projector | 2-layer MLP, 2×2 merge | Same, random init (about 14M parameters) |
| Total | 0.9B | about 2.1B |
| Framework | PaddlePaddle | nanoVLM fork, PyTorch, one H100 per run on Modal |

**Why a pretrained backbone, not one trained from scratch?** A backbone I could train at this budget would be far weaker than SmolLM2-1.7B, which I can download for free, and a weak backbone would make a bad OCR score ambiguous. The full reasoning, and the earlier work behind it, is in [Where this project comes from](#where-this-project-comes-from-cs336-and-cmu-11-768).

**Deliberate deviations from nanoVLM's defaults** (filled in as they are made): base checkpoint instead of Instruct, fixed task prompts instead of a chat template, 2×2 merge (256 tokens per tile) instead of a 4× pixel shuffle (64 tokens), and a Stage 1 freeze of the encoder and LLM.

## Training recipe

| | Stage 1: alignment | Stage 2: instruction SFT |
| --- | --- | --- |
| Trains | Projector only | All parameters; encoder at 0.1× LR |
| Data | 1.0M synthetic text lines, 1 epoch | 1.4M samples, 2 epochs (2.8M sample-passes) |
| Learning rate | 1e-3, cosine | 1e-5, cosine, 3% warmup |

Stage 2 mix: 500k synthetic text blocks, 100k [olmOCR-mix-1025](https://huggingface.co/datasets/allenai/olmOCR-mix-1025) pages, 400k [PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet) tables, 400k [UniMER-1M](https://huggingface.co/datasets/wanderkid/UniMER_Dataset) formulas. Every training image is perceptual-hashed against the OmniDocBench test set and near-duplicates are dropped.

**Ablation:** SmolLM2-360M with the same encoder, its own Stage 1 on 500k lines, and Stage 2 on 1.4M passes. Does backbone size matter for document OCR?

## Evaluation

All models read the same ground-truth crops from OmniDocBench v1.5, so the test isolates recognition from layout.

| Metric | Element |
| --- | --- |
| Normalized edit distance ↓ | Text blocks |
| TEDS and TEDS-S ↑ | Tables (HTML) |
| CDM, or edit distance on cleaned LaTeX ↑ | Formulas |

Models compared: SmolOCR (Stage 1; Stage 2 at 25%, 50%, 100%), the SmolLM2-360M ablation, [PaddleOCR-VL-0.9B](https://huggingface.co/PaddlePaddle/PaddleOCR-VL), [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) (ceiling), [SmolDocling-256M](https://huggingface.co/docling-project/SmolDocling-256M-preview) (same lineage, 8× smaller) and [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (generalist).

### Baseline choice: why SmolDocling-256M, not Granite-Docling V2 (2B)

> *"Pick someone your own size." But size means training, not just parameters.*

The obvious opponent for a ~2.1B document model would be [Granite-Docling V2](https://huggingface.co/ibm-granite/granite-docling-v2-2b): about 2.2B parameters, built from a SigLIP2 encoder and a 1.46B Granite 4.0 decoder, so almost the same shape as SmolOCR. But it was trained by an industrial team on far more document data than this project's USD 350 buys. Losing to it would tell nothing new. It also writes DocLang, which would need yet another converter, and PaddleOCR-VL-1.6 already fills the "ceiling" role.

The lesson from CS336, and from compute-optimal scaling ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)), is that parameter count alone doesn't set a model's capability: the training behind it, above all the number of tokens, matters at least as much. A model's real weight class is set by both.

My own 124M model shows this. Both models below are branches of one training run, with the same architecture, tokenizer and FineWeb-Edu data. They share the first 2.5B tokens, and each finished with its own learning-rate decay, so neither is an unfinished mid-run checkpoint.

| | 124M at 3B tokens | 124M at 10B tokens | Change |
| --- | ---: | ---: | ---: |
| Training tokens | 3.0B | 10.0B | 3.3× |
| Validation loss, full FineWeb-Edu split ↓ | 3.126 | 2.984 | −0.142 |
| HellaSwag acc_norm, 10,042 examples ↑ | 28.62% | 31.19% | +2.6 points |
| Factual probes, top-1 (30 probes) ↑ | 67% | 73% | +2 probes |

*Source: [CS336 checkpoint comparison](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/README.md#checkpoint-comparison) and model releases ([3B](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1), [10B](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1)). The probe set is small, so treat that row as a hint, not a measurement.*

Same parameters, same data distribution, 3.3× the tokens: the gap between these two columns is capability that parameter count can't see. That is why [SmolDocling-256M](https://huggingface.co/docling-project/SmolDocling-256M-preview) is the more informative opponent. It comes from the same lineage (SmolLM2-135M with a SigLIP encoder, built by IBM and Hugging Face on SmolVLM), it was trained by experts specifically for documents, and it is 8× smaller. Either outcome answers a real question: **does an expert recipe beat backbone size in document OCR?**

### Results

*Filled in during Phase 4.*

| Model | Text edit distance ↓ | Table TEDS ↑ | Formula score ↑ | Crops/s | Training cost |
| --- | --- | --- | --- | --- | --- |
| SmolOCR, Stage 2 | | | | | |
| Ablation, SmolLM2-360M | | | | | |
| PaddleOCR-VL-0.9B | | | | | |
| PaddleOCR-VL-1.6 | | | | | |
| SmolDocling-256M | | | | | |
| Qwen3.5-0.8B | | | | | |

## Budget

USD 350 in total, on Modal H100s at a planning rate of USD 4.75 per H100-hour (USD 4.29 GPU plus CPU and memory). Full detail in [docs/training-cost.md](docs/training-cost.md).

| Line | H100-hours (est.) | Planned (USD) | Actual (USD) |
| --- | --- | --- | --- |
| Phase 2 smoke test and throughput | 3 | 15 | |
| Data prep (CPU only) | 0 | 10 | |
| Stage 1 alignment | 2.6 | 15 | |
| Stage 2 SFT | 32 | 180 | |
| Ablation (SmolLM2-360M) | 12.3 | 65 | |
| Evaluation | 4 | 20 | |
| Reserve (only after results exist) | | 45 | |
| **Total** | **about 54** | **350** | |

Every training function takes a hard `max_samples` and a timeout, set in code before launch. If Stage 2 runs over its line, the recipe is scaled down; the reserve is not spent to keep the sample count.

## Roadmap

| Phase | What | Gate | Budget |
| --- | --- | --- | --- |
| 0 · Setup | Repo, Modal app, OmniDocBench crop list, OTSL/DocTags → HTML converter, 4 baselines on 50 crops | Harness scores all baselines, tables included | USD 0 |
| 1 · Data | Synthetic renderer, sharded parquet for all sources, contamination check | No test-set matches; 200 samples per task look right | USD 10 |
| 2 · Smoke test | Overfit 2,000 samples; measure cost per 1M samples | Loss near zero; cost at most USD 55 per 1M | USD 15 |
| 3 · Training | Stage 1, then Stage 2 | 25%, 50%, 100% checkpoints saved | USD 195 |
| 4 · Evaluate | All models on all crops, ablation, results chart | Results table filled | USD 85 |
| 5 · Write-up | README results, companion notebook, cloud-walker notebook (the Modal spend and lessons, from the journal), public post | Finish line met | USD 0 |

## Repository layout

```text
├── AGENTS.md            # standing collaboration and experiment rules
├── agent-handoff/       # contributor roles and single current handoff
├── configs/            # YAML run configs: model, stage 1, stage 2, ablation, eval
├── docs/
│   ├── PHASE_0_2_PREPARATION_PLAN.md  # CPU/A100 readiness gates
│   ├── WRITING_CONVENTIONS.md # narrative and authorship rules
│   ├── handoff.md      # the original project plan, kept as written: how the reasoning started
│   ├── training-cost.md# budget plan vs actual spend
│   ├── modal-runbook.md# Modal setup, volumes, checkpoints, resume
│   ├── how-a-vlm-reads-an-image.md # study notes: image → patches → vectors → LLM positions
│   └── learning-log.md # one entry per working session
├── modal_apps/         # Modal entry points: data prep, train, eval
├── notebooks/          # the companion notebook (five chapters) and the cloud-walker notebook
├── results/            # committed predictions and scores
├── src/smolocr/
│   ├── data/           # renderer, converters, sharding, hash check
│   ├── model/          # nanoVLM fork changes, vision-token math
│   ├── train/          # stage configs, budget guard
│   └── eval/           # crops, metrics, OTSL/DocTags → HTML
└── tests/
```

## Getting started

```bash
uv sync                 # create the environment
uv run pytest           # run the unit tests (no GPU needed)
uv run modal setup      # once: authenticate with Modal
uv run modal run modal_apps/train.py --config configs/smoke.yaml   # Phase 2, not yet implemented
```

Keys (Modal, Hugging Face) live in Codespaces secrets or Modal secrets, never in files.

## Licences

This repository's code is Apache 2.0. Upstream components: SmolLM2 and nanoVLM (Apache 2.0), SigLIP2 (Apache 2.0), olmOCR-mix-1025 (ODC-BY), PubTabNet (annotations CDLA-Permissive-1.0, images under PMC Open Access terms), UniMER-1M (Apache 2.0, HME100K subset excluded). FineWeb-Edu and OmniDocBench licences are checked in Phase 0.

## Sources

[My CS336 repository](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) · [My CMU 11-768 Assignment 3 repository](https://github.com/xqzr2000/cmu-11-768-assignment-3) · [PaddleOCR-VL report](https://arxiv.org/abs/2510.14528) · [PaddleOCR-VL-1.6 report](https://huggingface.co/papers/2606.03264) · [SmolLM2 paper](https://arxiv.org/abs/2502.02737) · [SmolVLM paper](https://arxiv.org/abs/2504.05299) · [SmolDocling paper](https://arxiv.org/abs/2503.11576) · [nanoVLM](https://github.com/huggingface/nanoVLM) · [Granite-Docling V2](https://huggingface.co/ibm-granite/granite-docling-v2-2b) · [Chinchilla paper](https://arxiv.org/abs/2203.15556) · [HunyuanOCR report](https://arxiv.org/abs/2511.19575) · [Modal pricing](https://modal.com/pricing)
