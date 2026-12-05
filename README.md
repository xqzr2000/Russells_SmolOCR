# SmolOCR

**An open, budget-limited recipe for a document OCR vision-language model:** SigLIP2 vision encoder + SmolLM2-1.7B, trained on Modal H100s for at most USD 350, and measured against PaddleOCR-VL on the same document crops.

> Status: **Phase 0, setup.** No model has been trained yet. Every number below is a plan or an estimate until the Phase 2 smoke test measures real throughput.

## The question

How much of PaddleOCR-VL's element-level accuracy can an open recipe reach with roughly a tenth of its training samples and a language model about five times larger?

The model does the same job as [PaddleOCR-VL-0.9B](https://arxiv.org/abs/2510.14528): read one cropped page element (a text block, a table or a formula) and write it out as plain text, an HTML table or LaTeX. It is not expected to beat PaddleOCR-VL. The result is the size of the gap per element type, and what it cost to get there.

This is a learning project: supervised fine-tuning, a first multimodal model, and a cloud training budget run end to end with every cost written down.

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

**Why a pretrained backbone, not one trained from scratch?** SmolLM2-1.7B saw about 11T tokens, roughly 1e23 FLOPs or about USD 250k of compute. Even a Chinchilla-sized 1.7B would cost several times this whole budget, and a weak backbone would make a bad score ambiguous. See [docs/handoff.md §2](docs/handoff.md).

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

[PaddleOCR-VL report](https://arxiv.org/abs/2510.14528) · [PaddleOCR-VL-1.6 report](https://huggingface.co/papers/2606.03264) · [SmolLM2 paper](https://arxiv.org/abs/2502.02737) · [SmolVLM paper](https://arxiv.org/abs/2504.05299) · [SmolDocling paper](https://arxiv.org/abs/2503.11576) · [nanoVLM](https://github.com/huggingface/nanoVLM) · [HunyuanOCR report](https://arxiv.org/abs/2511.19575) · [Modal pricing](https://modal.com/pricing)
