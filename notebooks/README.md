# Learning through SmolOCR — a visual guide to the project

[Project overview](../README.md) · [Results and discoveries](../results/README.md) · [Technical image-to-token notes](../docs/how-a-vlm-reads-an-image.md) · [Original run evidence](#original-executed-colab-notebooks)

**Audience:** recruiters and curious readers who know what an image and a language model are, but have never built an OCR system. This is a **readable study guide**, not a notebook you must execute.

We explain concepts **when we meet them during our actual project**. We have implemented the evaluation framework and run external model baselines, but **the proposed SmolOCR architecture has not yet been trained or tested end-to-end**. Throughout this guide, *measured* means backed by our saved experiments; *planned* means a design or future test.

| Phase | Why we did it | Where it stands |
| --- | --- | --- |
| [0A · Scoring](../docs/PHASE_0A_EVALUATION.md) | Give every model the same exam | Fixed 50 crops from 48 pages |
| [0B · Baselines](../results/phase0b/README.md) | See what published models can already read | Four L4 runs, 200 predictions reviewed |
| [1A · Preparation](../results/phase1a/README.md) | Make it possible to rebuild the same examples | CPU replay checked in two Python environments |
| [1B and 2 · Pilot and rehearsal](../agent-handoff/HANDOFF.md) | Find out what fits in memory and what training might cost | Real data and model tests await approval |

## 1. What are we trying to read?

OCR stands for **optical character recognition**: turning photographed or scanned writing into text. For this project, we want three different output types:

| Image of… | Desired output | What makes it hard |
| --- | --- | --- |
| A paragraph or text block | Plain text | A single missing character matters |
| A table | **HTML** that preserves rows, columns, spans **and** cell text | The words may be right while the structure is wrong |
| A mathematical formula | **LaTeX** markup | Symbols, grouping, superscripts and subscripts matter |

To keep the first experiment focused, we start with **ground-truth element crops**: someone has already marked the correct location of each text block, table or formula. Finding those boxes on an entire page is a **different task**, not one we claim to solve here.

**What we actually did:** pinned 50 crops from OmniDocBench v1.5 (17 text, 17 tables and 16 formulas) and compared four published models on those exact items. [See the real experiments](../results/README.md).

## 2. How our proposed model would read an image

Our design joins two pretrained systems: a **vision encoder** to understand pixels and a **language model** to generate the answer. A small trainable **projector** bridges their vector spaces.

![Proposed SmolOCR image-to-text pipeline. The stages highlight in sequence; labels remain readable without animation.](assets/vision-flow.svg)

*Conceptual diagram of the proposed pipeline, **not** a depiction of a completed trained system. The animation shows processing order, not measured latency or an independently verified implementation.*

### A worked example: one 512 × 512 image tile

**Step A — Image patches.** SigLIP2's patch size is 16 × 16 pixels. A 512 × 512 tile forms a grid of **32 × 32 = 1,024 patches**. The patch embedding width in our chosen encoder is **1,152**.

**Step B — Visual embeddings.** Each patch becomes a *vector*—a list of learned numerical features. These are often called **visual tokens**, but unlike text token IDs they do **not** come from a fixed vocabulary lookup. A vision Transformer (SigLIP2) lets patches exchange visual and spatial information.

**Step C — 2 × 2 merge.** We group four neighboring patch vectors. Each group contains **4 × 1,152 = 4,608 numbers**. There are **16 × 16 = 256 groups** per tile.

**Step D — Project into language space.** The proposed two-layer MLP maps every 4,608-wide group to the **2,048-wide** embedding space of SmolLM2-1.7B. The output is **256 visual vectors**, each now the width expected by the LLM. This is the connector already represented in [source code](../src/smolocr/model/connector.py), **not** evidence of a trained connector.

**Step E — Combine image vectors and text.** The language-model input contains places reserved for image information, alongside an instruction such as “OCR:”. The model's input embeddings at those reserved positions are replaced by the 256 projected vectors. They are **not** first translated into a textual description.

**Step F — Generate an answer.** The LLM processes the combined sequence and predicts ordinary **text tokens**. The answer can be plain text, HTML, or LaTeX depending on the task. The decoder saves key and value vectors for earlier positions in a **KV cache**. Each new token can consult those saved image and text features without recomputing them.

#### Count the sequence positions by hand

For a **1024 × 512** crop, nanoVLM-style preprocessing uses one downscaled **global** tile and two **local** 512-pixel tiles. This is an illustrative calculation for the *proposed* configuration:

| Part | Visual vectors | Text/tag positions |
| --- | ---: | ---: |
| Global overview tile | 256 | 1 global-image tag |
| First local tile | 256 | 1 row/column tag |
| Second local tile | 256 | 1 row/column tag |
| **Before the task instruction** | **768** | **3** |

That is **771 sequence positions before the instruction**, within the LLM's 4,096-position context budget. The task prompt and generated answer also consume positions. This is why **image resolution, tiling and context length** must be planned together. Actual image layout and limits will need verification on the integrated Phase 2 model.

For the exact position order and code pointers, see [How a VLM reads an image](../docs/how-a-vlm-reads-an-image.md).

### What about position?

A language model must know whether one word comes before another. A vision encoder must also preserve which patch is above, below or beside another.

- **Inside SigLIP2**, learned spatial position embeddings distinguish locations in the patch grid.
- **Inside the proposed SmolLM2 language model**, **rotary position embeddings (RoPE)** rotate parts of each query and key vector by angles that depend on sequence position. Comparing them gives attention a cue about how far apart two positions are. Tile tags can add coarse spatial information.
- Other models make different decisions: Qwen2-VL introduced multimodal position encoding, and PaddleOCR-VL uses 3D-RoPE for spatial information. This is a **design comparison**, not a result we measured.

An important conceptual distinction: for this architecture, the vision encoder does **not** automatically write a caption and then hand it to a text-only LLM. Such a caption could omit a table cell or minus sign. Instead the model passes feature vectors onward and lets its language component attend to them.

## 3. Why evaluating OCR is harder than counting correct words

We needed a CPU evaluation system **before** training. Different target formats require different measurement rules.

**Plain text: normalized edit distance (NED).** Imagine the reference is “CAT” and the prediction is “CUT”. They differ by a single substitution. Divide by the length of the longer string. Both have three characters, so the distance is 1/3. **Smaller is better.** Our evaluator has defined normalization and edge-case rules; this toy example explains the basic idea, not every implementation detail.

**HTML tables: tree-edit similarity (TEDS).** Imagine a two-column table where every value is correct, but both columns have been placed in one cell. Text matching may look encouraging; TEDS sees that the table's tree structure is wrong. **Higher is better, up to 1.0.**

**Structure-only TEDS-S.** If the cells and spans match but one number is incorrect, structure-only similarity can remain high while content-sensitive TEDS decreases. The two scores answer different questions.

**Formulas: cleaned-LaTeX NED.** We compared the characters of normalized LaTeX strings. Different LaTeX strings can express the same mathematical idea, so this is **not** a proof of mathematical equivalence. A different metric, **Character Detection Matching (CDM)**, compares the characters and their positions in rendered formulas. Phase 0B used only the string comparison.

Every score also has a **validity gate**: can the prediction be converted into the expected format? Report the number converted and the quality score separately. See the [actual metric conventions and results](../results/README.md).

## 4. The failure that taught us the most

We expected the published models to give us useful baseline comparisons. They did—but the first scoring pass reported **0/17 valid tables** for Qwen3.5-0.8B **and** SmolDocling-256M.

That looked like both models had completely failed at tables. When we examined the saved predictions:

1. **Qwen** had generated HTML **wrapped in Markdown fences**. The parser expected an HTML table at the beginning, so it rejected the wrapped output.
2. **SmolDocling** returned specialized OTSL/DocTags regions with extra special tokens. Some of the content was valid after carefully removing the allowed outer wrappers.
3. **Codex** replayed all saved predictions on CPU and built an **optional diagnostic**. We did **not** alter the original evaluator or change the raw model outputs.

Here is a simplified example. The arrows show what reaches the parser after a complete wrapper is removed. The ellipses stand for unchanged table content.

~~~~text
Qwen          ```html\n<table>…</table>\n```  →  <table>…</table>
SmolDocling   <otsl>…</otsl><end_of_utterance>  →  <otsl>…</otsl>
Incomplete    <otsl>…                           →  still rejected
~~~~

After that diagnostic, **16/17 Qwen** and **14/17 SmolDocling** tables were scorable. **Four remained structurally invalid.** A successful parse is not necessarily correct OCR: some valid tables still had poor content scores.

**Lesson for general engineering:** inspect the data contract between components before blaming either component. The raw model response, the conversion procedure, and the metric are different stages; each can fail independently.

[Original-vs-diagnostic score tables and failure evidence](../results/phase0b/README.md).

## 5. Why we used CPU and a Colab L4 before H100

A big model-training run is expensive. Several early questions cost almost nothing to answer:

- Can our code read the benchmark annotation format and reproduce the same 50 crop IDs?
- Do valid and intentionally broken HTML/OTSL examples produce predictable scores?
- Can we independently replay model outputs without loading their weights?
- Does the planned sequence length have room for all the image vectors **and** the answer?

On December 24, 2026, Russell and the Colab agent ran the external models on an **L4 with 22.03 GiB of VRAM**. The planned A100-40GB was unavailable. CPU checks let Codex replay the scoring without renting another GPU. A100 speed and H100 cost still need measurements on those machines.

Our rule is **evidence before expenditure**. The H100 training envelope remains **USD 350**, with **USD 0 in reported Modal spend**. The Phase 1/2 work will measure actual sample sizes, memory and throughput before any separately authorized H100 job.

## 6. How we prepare clean training data (Phase 1A)

### Following one ticket through the data pipeline

Imagine a tiny picture that says **Window seat 12A**. The picture is the input. The exact string `Window seat 12A` is the **target**, the answer we want the model to learn. Together they make one supervised example.

Codex built a [five-line exercise](../tests/fixtures/data/lines.jsonl) on CPU. A renderer drew each usable string into a picture. Before reading the last column, try deciding which tickets to keep.

| Ticket | Target | What happened with seed 0 |
| --- | --- | --- |
| 01 | Train 17 leaves at noon | Kept, 230 × 39 pixels |
| 02 | Platform 4 | Kept, 117 × 40 pixels |
| 03 | Window seat 12A | Kept, 182 × 39 pixels |
| 04 | Platform 4 | Same picture and answer as 02, counted once |
| 05 | A space | Rejected because there is no visible answer |

**Why check more than the filename?** Tickets 02 and 04 have different names. They draw the same pixels. A hash is a compact fingerprint. Three checks answer different questions.

- **File hash** · Are the saved bytes identical?
- **Pixel hash** · Do the decoded pictures match even if the PNG compression changed?
- **Perceptual hash** · Are they similar enough to inspect? Two gray pictures in a test had the same perceptual hash despite different pixels. They stayed in the review queue.

**What if a label says “Platform 7” under a picture of “Platform 4”?** A first attempt kept whichever label came first in a repeatable ordering. Changing the seed could change the answer. When identical pixels have conflicting labels, the pipeline now sets both aside. A human can compare the original records. A single consistently wrong label can still pass these checks.

**Why keep whole pages together?** Suppose the training set contains one crop of a page and the test set contains an overlapping crop. A high score might come from memorizing the same words. This is *leakage*. A shared page or document ID lets us hold out the whole group. The 50 crops used for the first comparison cover only part of the benchmark, so training clearance remains open.

**Where do the three pictures go?** A *shard* is a manageable piece of a larger dataset. This exercise limits each shard to two rows, so the three examples need two shards. Each has a Parquet file (a table with answers, IDs and sizes) and a tar file (the pictures packed together). A manifest lists the pieces and checksums. Reversing the five synthetic lines produced exactly the same files within each environment. After a simulated crash, the tests checked the finished pieces before continuing.

**Why did Colab get a different checksum?** The project records the Python version in the build ID. Moving from 3.12.14 to 3.13.18 changed that ID in each table row. The two metadata files grew by four bytes in total. Codex rebuilt both versions and compared the pictures and labels directly. They matched. [See the two-environment check](../results/phase1a/README.md).

**Try estimating the space needed.** The middle ticket length was 15 characters. If a model has 4,096 positions, how many tickets fit? To answer, we still need the tokenizer's counts, the visual vectors, prompt and formatting tokens for each example. The [worked image example](#2-how-our-proposed-model-would-read-an-image) explains where those positions go. Phase 1B will measure them on approved real inputs.

[Try the CPU exercise and inspect the evidence](../docs/phase1a-example/README.md)

## 7. What comes later: train the bridge, then the whole model

This section is **the plan**, not a completed result.

**Stage 1 — alignment.** Hold the pretrained vision encoder and language model fixed; train only the new projector so the vision features become useful to the LLM. The current proposal uses synthetic text data and supervised target tokens.

**Stage 2 — task adaptation.** Unfreeze the system, tune it carefully on text/table/formula examples, and use a smaller learning rate for the vision encoder. The objective is to improve long, structured, image-conditioned generation. We have not validated this training loop or trained weights yet.

Before either full stage, Phase 1 will check dataset permissions, hashes, duplicates, contamination and *real* target-token lengths. Phase 2 will test model wiring, memory and checkpoint recovery with bounded pilots.

[Detailed execution gates](../docs/PHASE_0_2_PREPARATION_PLAN.md) · [Historical full proposal and budget assumptions](../docs/PROJECT_BACKGROUND.md).

## Original executed Colab notebooks

**Read only — do not click “Run all.”** The December 24 Phase 0B exports have active download and GPU settings. One includes a protobuf workaround. The December 25 CPU replay installs dependencies, mounts Drive and writes logs by default. Preserve the original outputs. [Phase 0B hashes](../results/phase0b/notebooks.sha256) · [Phase 1A hashes](../results/phase1a/originals.sha256)

| Executed record | What it shows |
| --- | --- |
| [CPU data verification and crop checks](phase0b/01_SmolOCR_Phase0B1_DataCheck_CPU.ipynb) | Real page file hashes, crops, dimensions and initial checks |
| [L4 Pass A — Qwen and SmolDocling](phase0b/02_SmolOCR_Phase0B2_Baselines_L4_PassA.ipynb) | Original model outputs and the wrapper-format problem |
| [L4 Pass B — PaddleOCR-VL baselines](phase0b/02_SmolOCR_Phase0B2_Baselines_L4_PassB.ipynb) | Two Paddle model runs and the recorded environment deviation |
| [Phase 1A · CPU ticket replay](phase1a/03_SmolOCR_Phase1A_FixtureReplay_CPU.ipynb) | Five synthetic lines, two shards and the [checksum investigation](../results/phase1a/README.md) |

The separately archived raw predictions are required for a full Phase 0B CPU replay. The notebook files alone are a useful record, not a replacement for the [audit and reproduction instructions](../results/phase0b/README.md#reproduction).

### Further reading

- [What positions, patches and visual embeddings actually mean (deep dive)](../docs/how-a-vlm-reads-an-image.md)
- [The independent evaluation and conversion audit](../results/phase0b/README.md)
- [What we learned session by session](../docs/learning-log.md)
- [Who We Are — contributions, review and evidence rules](../agent-handoff/README.md#who-we-are)

**Documentation note:** the former `companion.ipynb` was a planned educational placeholder, not an executed experiment. Its concepts are now taught here; the **four executed notebooks** are retained without modification.
