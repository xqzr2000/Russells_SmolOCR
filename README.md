# SmolOCR

**An open, budget-limited recipe for a document OCR vision-language model:** SigLIP2 vision encoder + SmolLM2-1.7B, trained on Modal H100s for at most USD 350, and measured against PaddleOCR-VL on the same document crops.

> Status: **Phase 0, setup.** No model has been trained yet. Every number below is a plan or an estimate until the Phase 2 smoke test measures real throughput.

## The question

How much of PaddleOCR-VL's element-level accuracy can an open recipe reach with roughly a tenth of its training samples and a language model about five times larger?

The model does the same job as [PaddleOCR-VL-0.9B](https://arxiv.org/abs/2510.14528): read one cropped page element (a text block, a table or a formula) and write it out as plain text, an HTML table or LaTeX. It is not expected to beat PaddleOCR-VL. The result is the size of the gap per element type, and what it cost to get there.

This is a learning project: supervised fine-tuning, a first multimodal model, and a cloud training budget run end to end with every cost written down.

## Where this project comes from: CS336 and a paused pretraining run

SmolOCR is the second half of a longer learning path. The first half is **[Stanford-CS336-Llama-Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation)**, where I trained language models from random weights, following [Stanford CS336](https://cs336.stanford.edu/) and [CMU 11-711](https://cmu-l3.github.io/anlp-fall2025/). That repository has the code, notebooks, training curves and checksummed model releases behind everything summarised here.

### What CS336 already taught me

| Track | Model | Result |
| --- | --- | --- |
| 1 · Learn | 22.7M Transformer on TinyStories, Colab T4 | 327.68M tokens, validation loss 1.41 |
| 2 · Practice | 124.7M Llama-style model on FineWeb-Edu, Colab L4 | 10.0B tokens, validation loss 2.984, **31.19% HellaSwag against 29.65% for OpenAI's GPT-2 124M** |
| 3 · Challenge | ~1–1.4B model on 8×H100, targeting GPT-2 XL's DCLM CORE score | **Paused before its first paid run** (see below) |

Along the way I built and debugged:

- **Model internals:** a byte-level BPE tokenizer, a decoder-only Transformer, causal attention, RoPE, RMSNorm, SwiGLU and grouped-query attention.
- **Pretraining from random weights:** AdamW, warmup–stable–decay schedules, bf16 and FP16 mixed precision, gradient accumulation.
- **Experiment design:** learning-rate sweeps, held-out validation, branching a run to compare decay points, and evaluating against an outside model on HellaSwag.
- **Training systems and reproducibility:** throughput and memory probes, reusable token caches, resumable checkpoints, and releases with a script that reproduces their validation loss on a CPU.

### Why Track 3 is paused, and the money goes here instead

Track 3 was planned as a ~1–1.4B pretraining run on 8–15B FineWeb-Edu tokens, estimated at USD 180–290 on Modal. I'd love to pretrain at that scale on H100s, but it is more than I can afford right now, and the result would teach me less per dollar than this project:

- **It would be a severely under-trained SmolLM2-1.7B.** SmolLM2-1.7B was trained on 11T tokens, about 1e23 FLOPs or USD 250,000 of compute on 256 H100s ([SmolLM2 paper](https://arxiv.org/abs/2502.02737)). A 1.4B model on 10B tokens would see roughly a thousand times fewer tokens. Track 2 already showed what tokens are worth at a fixed size (see [Baseline choice](#baseline-choice-why-smoldocling-256m-not-granite-docling-v2-2b)), so I know roughly where such a run would land: a fluent model that is far weaker than the open checkpoint I can download for free.
- **A weak backbone makes a VLM result ambiguous.** If a home-trained 1.4B backbone read documents badly, I couldn't tell a broken projector from an LLM that never knew the answer. A strong pretrained backbone removes that confound.

So Track 3 is paused, not dropped, and resumes when there is budget for it. SmolOCR has its own budget of USD 350, kept separate from Track 3's estimate.

### What SmolOCR teaches that a 1.5B pretraining run would not

- **Multimodal modelling:** images as patches, SigLIP2 as a vision encoder, tiling for high-resolution pages, and a projector that maps vision features into an LLM's embedding space.
- **Transfer learning on someone else's checkpoint:** loading a pretrained LLM and encoder, freezing them for alignment, then unfreezing with per-module learning rates. CS336 only ever trained from random weights.
- **Supervised fine-tuning:** my first post-training run, with fixed task prompts. In CS336 it was only an optional step after Track 3.
- **Building a supervised dataset:** rendering synthetic text with known ground truth, converting PDFs, tables and formulas into image–target pairs, and checking training data for test-set contamination.
- **Structured outputs and their metrics:** plain text, HTML tables and LaTeX, scored with edit distance, TEDS and output converters rather than validation loss.
- **Benchmarking against the state of the art:** running other teams' models with their own prompts on the same crops, and reporting the gap honestly.

What it won't teach, and what Track 3 still owns: multi-GPU distributed training, the Muon optimizer, and pretraining-scale evaluation such as DCLM CORE.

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

**Why a pretrained backbone, not one trained from scratch?** A home-trained backbone at this budget would be a severely under-trained SmolLM2-1.7B, and a weak backbone would make a bad OCR score ambiguous. The full reasoning, and the CS336 work behind it, is in [Where this project comes from](#where-this-project-comes-from-cs336-and-a-paused-pretraining-run).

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
| 5 · Write-up | README results, companion notebook, public post | Finish line met | USD 0 |

## Repository layout

```text
├── configs/            # YAML run configs: model, stage 1, stage 2, ablation, eval
├── docs/
│   ├── handoff.md      # the original project plan
│   ├── training-cost.md# budget plan vs actual spend
│   ├── modal-runbook.md# Modal setup, volumes, checkpoints, resume
│   └── learning-log.md # one entry per working session
├── modal_apps/         # Modal entry points: data prep, train, eval
├── notebooks/          # the companion notebook (five chapters)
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

[My CS336 repository](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) · [PaddleOCR-VL report](https://arxiv.org/abs/2510.14528) · [PaddleOCR-VL-1.6 report](https://huggingface.co/papers/2606.03264) · [SmolLM2 paper](https://arxiv.org/abs/2502.02737) · [SmolVLM paper](https://arxiv.org/abs/2504.05299) · [SmolDocling paper](https://arxiv.org/abs/2503.11576) · [nanoVLM](https://github.com/huggingface/nanoVLM) · [Granite-Docling V2](https://huggingface.co/ibm-granite/granite-docling-v2-2b) · [Chinchilla paper](https://arxiv.org/abs/2203.15556) · [HunyuanOCR report](https://arxiv.org/abs/2511.19575) · [Modal pricing](https://modal.com/pricing)
