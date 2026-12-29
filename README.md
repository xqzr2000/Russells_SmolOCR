# SmolOCR: giving a language model eyes

**SmolLM2 can write, but it cannot see. We are giving it eyes: a pretrained vision encoder, and a small adapter we train to connect the two.**

This is my first multimodal project. The goal is a vision-language model (VLM) that looks at a picture of a paragraph, a table or a formula and writes it out as text, HTML or LaTeX.

![Animated example of the goal: a picture of a small fruit table is cut into patches, passes through the SigLIP2 vision encoder, a small adapter and the SmolLM2 language model, and comes out as an HTML table.](docs/assets/image-to-table.svg)

> **Where we are on December 29, 2026** · We tested four published models on 50 images, [checked 1,200 generated examples and reviewed three L4 updates](results/colab-2026-12-29/README.md). SmolOCR has no OCR score yet. The USD 350 H100 budget remains unspent.

**Short on time?** Read [why I started](#why-i-started-this) and [what we found](#what-we-have-done-so-far), about three minutes together. Then pick the part closest to your work:

| If you care about… | Go to |
| --- | --- |
| **Data analysis:** a surprising result, and how we checked it | [Results and discoveries](results/README.md) |
| **Working with agents:** roles, handoffs and independent review | [How we collaborate](agent-handoff/README.md) |
| **Machine learning:** how an image becomes something an LLM can use | [Illustrated learning guide](notebooks/README.md) |
| **The full reasoning:** model choices, budget and references | [Project background](docs/PROJECT_BACKGROUND.md) |

## Why I started this

It began with Super Mario. In [Mario Ops](https://github.com/xqzr2000/Mario_Ops), I built a harness that let GPT-6.3 Astra, a general-purpose vision model, play the game from screenshots. I gave it in-game notes so it could remember what it had learned, and I was sure those notes were why it reached the flag.

Then I ran controlled games, and they said otherwise. Turning the notes off made no measurable difference. Changing the model did: Astra reached the flag in 5 of 9 games, and two smaller vision models in 0 of 12 ([the full results](https://github.com/xqzr2000/Mario_Ops/blob/main/Mario_OpenAI/README.md#21-more-games-is-it-the-notes-or-the-model)). My harness worked, but it was not the main reason. The model's own ability was.

That left me with a question I couldn't answer. I had trained language models from random weights, so I had a good idea of how they handle text. But I thought a vision model first described an image in words, or as JSON, and then reasoned over that description. It doesn't have to. In the kind of VLM we are building, pieces of the image enter the language model directly as vectors, with no caption in between.

So how do a vision model and a language model come to share one space? I didn't know, and the best way I know to understand something is to train one and learn along the way. That is this project.

## How it sees

A VLM like ours has three parts:

| Part | What we use | Its job |
| --- | --- | --- |
| **The eyes** | SigLIP2, a pretrained vision encoder | Cuts the image into small patches and turns each one into a vector that describes what is there |
| **The bridge** | A small adapter, starting from random weights | Translates those vectors into the space the language model works in |
| **The writer** | SmolLM2-1.7B, a pretrained language model | Reads the translated vectors next to the instruction, and writes the answer |

The plan is to train the adapter on its own first, then fine-tune all three parts together at a lower learning rate. The [learning guide](notebooks/README.md#2-how-our-proposed-model-would-read-an-image) follows one image through every step, and my [study notes](docs/how-a-vlm-reads-an-image.md) go down to the tensor shapes.

## The question

Excellent open models are now a free download. The computing power to train them is still scarce, and for one person the practical way to get H100s is to rent them. So the project asks:

> **When weights are free and training is expensive, how close can a larger language model with light document training get to a smaller model trained by an expert team on far more data?**

| | PaddleOCR-VL-0.9B | SmolOCR (planned) |
| --- | --- | --- |
| Built by | An industrial team at Baidu | Russell working with a team of agents |
| Language model | about 0.36B parameters | 1.71B parameters, about 5× larger |
| Document training samples | about 31.7M | about 2.4M |

We don't expect to beat PaddleOCR-VL. The result we want is an honest measure of the gap, and what it cost us to get there.

## What we have done so far

We built the measuring tools before the model. An OCR score is only useful if we can trust it.

1. **We built the scoring tools.** They pick a fixed set of 50 document images (17 text blocks, 17 tables and 16 formulas) and score every model by the same rules. [How scoring works](docs/PHASE_0A_EVALUATION.md)
2. **We tested four published models.** I ran them on a Colab L4 GPU, and Codex recalculated the scores of all 200 saved outputs on a CPU. They matched. [Full results](results/README.md)

### What surprised us

Two of the four models, Qwen3.5-0.8B and SmolDocling-256M, scored **0 out of 17** on tables. That looked like a complete failure to read them.

Codex didn't stop at the score. It went back to the raw outputs and found that most of the tables were there, wrapped in extra formatting that our scoring tool rejected. With only that outer wrapping removed, **16 of 17** Qwen tables and **14 of 17** SmolDocling tables could be scored. The other four were really broken, and we left them that way. We kept the original scores and reported the second set beside them.

What I take from it: **when a result looks surprising, check the measurement before blaming the model.** A table that can be scored can still be wrong, so we report how many were scorable and how accurate they were.

*This is a small test of 50 images, not a ranking of these models.*

## Who we are

**We are Russell working with a team of agents.** Each of us has a clear responsibility, and the agents bring experience I could not have on my own. They write most of the code, so please don't read this as a showcase of my coding. It shows how I work: I choose the question, set the budget, question the results and make the final decisions, and I answer for them.

| Team member | Responsibility |
| --- | --- |
| **Russell** | Owns the project: chooses the questions, approves spending, runs the Colab experiments, and reviews and merges every change |
| **ChatGPT** | Plans milestones, explains concepts and reviews the evidence |
| **Codex** | Builds and tests the scoring code, and independently checks the results |
| **Antigravity** (Google's coding agent) | Implements, debugs, runs CPU checks and updates PRs and handoffs directly via GitHub (separate from the Colab agent) |
| **Colab agent** (powered by Gemini) | Prepares the Colab notebooks and helps troubleshoot them |
| **Claude** | Reviews all the work once in a while. Set up the repository and its first plans, and writes documentation and study notes |

Our work moves in one direction: **plan → approve → build → run → independent review → merge.** Whoever ran an experiment is never the only one to check it. [How we collaborate](agent-handoff/README.md) records who did what, what went wrong and what we changed.

## Where this fits in my learning

| Project | What it taught me |
| --- | --- |
| [Stanford CS336 adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) | How language models work, by training three from random weights. The largest, at 1.38B parameters, scored level with GPT-2 XL on DCLM CORE and cost USD 156.10 |
| [CMU 11-768, assignment 3](https://github.com/xqzr2000/cmu-11-768-assignment-3) | How to improve a pretrained model with reinforcement learning on rented H100s |
| [Mario Ops](https://github.com/xqzr2000/Mario_Ops) | How to test whether my harness or the model deserves the credit |
| **SmolOCR** | How a language model learns to see |

These are independent learning projects, not official course enrolment.

## What comes next

| Phase | What we will do | Status |
| --- | --- | --- |
| **0 · Measure** | Build the scoring tools and test four published models | Done as a first, small-scale study |
| **1 · Data** | Check licences, build the training data pipeline and inspect a pilot of 5,000 to 10,000 samples | [CPU replay](results/phase1a/README.md), [simulated lengths](results/phase1b-fixtures/README.md), [CPU components](results/phase1b-parity/README.md), [preprocessing and loss](results/phase1b-preprocessing/README.md), [random-weight CPU connection](results/phase1b-connection/README.md), [review app](results/phase1b-review/README.md) and [pilot safeguards](results/phase1b-pilot/README.md) checked. [Five sources await clearance](results/phase1b-readiness/README.md) |
| **2 · Rehearse** | Connect the three parts and test training on a small scale | [Three updates recorded](results/colab-2026-12-29/README.md#08--three-updates-and-a-fourth-row). The notebook failed and independent generation remains open. |
| **3 · Train** | Train on H100s, only after the rehearsal and a separate budget decision | Not approved yet |
| **4 · Compare** | Score SmolOCR against the published models and report the gap | Not started |

Details are in the [Phase 0–2 plan](docs/PHASE_0_2_PREPARATION_PLAN.md), the [training budget](docs/training-cost.md) and the [current handoff](agent-handoff/HANDOFF.md).

## Explore the repository

| Location | What is there |
| --- | --- |
| [results](results/README.md) | Scores, discoveries and the [independent review](results/phase0b/README.md) |
| [notebooks](notebooks/README.md) | The learning guide and the original Colab notebooks. Please read them rather than run them: they contain live download and GPU settings |
| [docs](docs) | Plans, study notes, [learning log](docs/learning-log.md) and [project background](docs/PROJECT_BACKGROUND.md) |
| [agent-handoff](agent-handoff/README.md) | How the team works, and the current status |
| [src/smolocr](src/smolocr) and [tests](tests) | The scoring code and its tests. The model and training code is still partial |
| [configs](configs) and [modal_apps](modal_apps) | Proposed training settings, not yet ready to run |

You don't need a GPU to read anything here, or to run the tests: `uv sync --group dev`, then `uv run pytest`. The benchmark's images are not included, because we don't have clearance to share them. The code is licensed under [Apache 2.0](LICENSE).
