# SmolOCR — Can we teach an open language model to read documents on a limited budget?

**A learning-led, evidence-backed vision-language model project.** We are exploring whether a pretrained SmolLM2-1.7B language model and SigLIP2 vision encoder can learn to transcribe document **text, tables, and formulas** on a planned **USD 350 H100 training budget**. The comparison is with professionally trained document models, particularly PaddleOCR-VL.

> **Current state — December 24, 2026:** Phase 0A evaluation tooling and the Phase 0B four-model baseline study are complete at **initial feasibility** scope. Russell ran the baseline models on a Colab **L4** (not the planned A100); Codex independently replayed their saved outputs on CPU. **Our own SmolOCR model has not been trained. No Modal H100 has been rented; reported Modal spend is USD 0 / USD 350.** Phase 1 dataset engineering and Phase 2 integration remain ahead. [Read the evidence](results/README.md).

## Start here — choose your reading path

| If you have… | Read | What you will get |
| --- | --- | --- |
| **3 minutes** | This page, especially [the progress](#what-weve-done) and [key discovery](#what-surprised-us) | The problem, actual accomplishments and next steps |
| **10 minutes** | [Results and discoveries](results/README.md) | What we measured, the evaluation bug we uncovered, and the limitations |
| **20 minutes** | [Learning through the project](notebooks/README.md) | An approachable explanation of image patches, visual tokens, structured OCR, and how we evaluate it |
| **Engineering depth** | [Phase 0A evaluator](docs/PHASE_0A_EVALUATION.md), [Phase 0B audit](results/phase0b/README.md), [pre-H100 plan](docs/PHASE_0_2_PREPARATION_PLAN.md) | Code contracts, reproduction steps, test results, and decision gates |
| **The complete backstory** | [Original detailed research narrative](docs/PROJECT_BACKGROUND.md) | Architecture, budget assumptions, model choices, CS336 background and references |

**You do not need a GPU to read this repository.** The recorded Colab notebooks can be opened without executing them. Do **not** click *Run all*: the original exports contain active download/GPU settings and may overwrite stored artifacts.

## The question

Open-weight language models are relatively easy to obtain. **Training a new vision-language system on high-quality document data is not.** Can we use a larger, already pretrained language model with comparatively limited document-specific training to get useful OCR performance, and honestly quantify the gap from specialized industrial models?

OCR means *optical character recognition*: reading letters and symbols from images. Here we also want **structure**—tables as HTML, and formulas as LaTeX. We deliberately start with known document-element crops, not the harder problem of locating every element on a full page.

Our intended model is:

```text
document crop → 512px image tiles → SigLIP2 → 2×2 patch merge → MLP projector
                                                             ↓
                                                  SmolLM2-1.7B → text / HTML / LaTeX
```

This is a **planned architecture**, not an already validated trained system. [Walk through the tensors and why we chose this design](notebooks/README.md#2-how-our-proposed-model-would-read-an-image).

## What we've done

| Step | What happened | Evidence | Status |
| --- | --- | --- | --- |
| **Planning and collaboration** | Defined PR-first approvals, distinct human/agent roles, cost safeguards and review gates | [Plan PR #11](https://github.com/xqzr2000/Russells_SmolOCR/pull/11), [Who We Are](agent-handoff/README.md#who-we-are) | Done |
| **Phase 0A — measurement tools** | Built CPU crop selection, format conversion and scoring; pinned **50 OmniDocBench v1.5 crops**: 17 text, 17 tables, 16 formulas | [Implementation PR #12](https://github.com/xqzr2000/Russells_SmolOCR/pull/12), [CPU evaluator](docs/PHASE_0A_EVALUATION.md) | Done |
| **Phase 0B — external baselines** | Ran **four published models** on the same 50 crops on Colab L4; replayed all **200** saved outputs on CPU; diagnosed output-wrapper failures | [Review PR #14](https://github.com/xqzr2000/Russells_SmolOCR/pull/14), [results](results/README.md) | Initial feasibility accepted; A100 performance unmeasured |
| **Phase 1 — data engineering** | Build/inspect a reproducible sample pipeline and measure real image/token distributions | [Preparation plan](docs/PHASE_0_2_PREPARATION_PLAN.md#phase-1--cpu-dataset-engineering-and-5k10k-pilot) | Not started |
| **Phase 2 — training readiness** | Integrate model, train projector micro-pilots, check memory, checkpoint recovery and sample-cost assumptions | [Preparation plan](docs/PHASE_0_2_PREPARATION_PLAN.md#phase-2--model-integration-bounded-training-and-recovery) | Not started |
| **H100 training** | Separate, explicitly approved future decision after readiness and cost measurements | [Budget assumptions](docs/training-cost.md) | Not authorized |

## What surprised us

**An apparent benchmark failure was mostly a format mismatch.** Qwen3.5-0.8B and SmolDocling-256M initially scored **0/17 valid table conversions** each. Qwen put its HTML in Markdown fences; SmolDocling emitted additional special tokens. A strictly bounded, **separate diagnostic** could score **16/17** Qwen tables and **14/17** SmolDocling tables. **Four table predictions remained invalid.** We kept the original scores intact, rather than silently rewriting the results.

The stronger lesson is methodological: a conversion error is **not** the same as an OCR failure, and a valid table format is **not** proof that the content is accurate. Report **both coverage and quality**, keep raw outputs, and independently check the scoring implementation.

See the [full results story](results/README.md), including the successful Paddle baselines, formula limitations and small-sample cautions.

## Why this project is a learning exercise

After building text-only models in [Stanford CS336](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) and practicing GPU post-training in [CMU 11-768](https://github.com/xqzr2000/cmu-11-768-assignment-3), this project asks a new question: how does an LLM **receive visual information and learn to generate structured documents**? We are studying the image encoder, projected embeddings, tile/context trade-offs, dataset integrity and scientific evaluation—not just trying to make a notebook run.

[The illustrated learning guide](notebooks/README.md) introduces each concept when it becomes useful in this project. [The detailed project background](docs/PROJECT_BACKGROUND.md) retains the prior model-selection arguments, training schedule, budget and references.

## Who We Are

We are Russell and AI collaborators. **Russell** chooses the questions, budgets and approvals, operates the Colab experiments and reviews merges. **ChatGPT** helps plan, explain and review; **Codex** implemented and tested the evaluator and independently audited Phase 0B; **the Gemini-powered Colab agent** helped prepare and troubleshoot notebooks; **Claude** created the original repo skeleton and contributed prior documentation. Agents wrote substantial code and prose. We distinguish who ran experiments from who reviewed them and do not attribute agent-generated implementation to Russell alone.

The [full collaboration record](agent-handoff/README.md#who-we-are) explains our plan → approve → implement → execute → independent review → merge workflow, inspired by the [Qwen4 case study](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100).

## Explore the repository

| Location | Purpose |
| --- | --- |
| [notebooks/README.md](notebooks/README.md) | Beginner-friendly conceptual walkthrough and links to **original executed notebooks** |
| [results/README.md](results/README.md) | Accessible results, discoveries and evidence index |
| [results/phase0b](results/phase0b/README.md) | Detailed scores, errors, hardware record and offline replay instructions |
| [src/smolocr](src/smolocr) and [tests](tests) | Implemented evaluation modules and tests; model/training code remains partial |
| [docs](docs) | Research background, [image-to-token deep dive](docs/how-a-vlm-reads-an-image.md), [learning log](docs/learning-log.md), and plans |
| [agent-handoff](agent-handoff/HANDOFF.md) | Current status, roles, gates and next-agent instructions |
| [configs](configs) and [modal_apps](modal_apps) | **Proposed** training configuration and currently incomplete Modal entrypoints; do not execute as training recipes |

## Next checkpoint and boundaries

**Next proposed work:** Phase 1 CPU dataset engineering, provenance/license checks and a representative 5,000–10,000-example pilot. We need actual visual-token and target-length distributions before estimating training throughput responsibly.

**Not claimed:** trained SmolOCR weights, production OCR accuracy, statistical leaderboard rank, mathematical-equivalence formula scores, A100/H100 speed, or actual H100 training cost. OmniDocBench source images and raw predictions are not redistributed in GitHub; the benchmark's source terms require attention. Each future compute/download action requires Russell's separate approval.

[Read the next handoff](agent-handoff/HANDOFF.md) · [Read the detailed budget](docs/training-cost.md) · [Browse the original research proposal](docs/PROJECT_BACKGROUND.md)
