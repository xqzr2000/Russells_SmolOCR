# Learning through SmolOCR — a visual guide to the project

[Project overview](../README.md) · [Results and discoveries](../results/README.md) · [Technical image-to-token notes](../docs/how-a-vlm-reads-an-image.md) · [Original run evidence](#original-executed-colab-notebooks)

A ticket shows **Seat 12A**. An OCR model writes **Seat 12B** in the correct column. How much credit should it get? A passenger would notice the wrong seat. A program checking only the layout could award full marks.

That small example connects three questions we faced while building SmolOCR. [How does a picture fit into a language model?](#count-the-sequence-positions-by-hand) [What does a score miss?](#one-wrong-cell) [Can we trust the examples we train on?](#following-one-ticket-through-the-data-pipeline)

You can follow the examples with basic programming knowledge. The numbers below come from either a saved run or a clearly labeled calculation. The [December 29 notebooks](#8-what-did-the-summary-leave-out) show why three GPU updates still leave the central question open. The [evidence-of-learning walkthrough](#9-from-running-code-to-evidence-of-learning) sets out what it would take to show that the model actually reads a new image.

| Phase | Why we did it | Where it stands |
| --- | --- | --- |
| [0A · Scoring](../docs/PHASE_0A_EVALUATION.md) | Give every model the same exam | Fixed 50 crops from 48 pages |
| [0B · Baselines](../results/phase0b/README.md) | See what published models can already read | Four L4 runs, 200 predictions reviewed |
| [1A · Preparation](../results/phase1a/README.md) | Make it possible to rebuild the same examples | CPU replay checked in two Python environments |
| [1B · Input contract](../results/phase1b-preprocessing/README.md) | Test how an image and answer enter the loss calculation | Padding, normalized pixels and next-token alignment checked on CPU |
| [1B · CPU components](../results/phase1b-parity/README.md) | Check what actually reaches the sequence | Token IDs, processed tiles and synthetic connector shapes verified on fictional inputs |
| [1B · Counting positions](../results/phase1b-fixtures/README.md) | Check what uses space before cutting an answer short | CPU simulation on eight fictional examples |
| [1B · Human review](../results/phase1b-review/README.md) | Catch a wrong label without losing the original | Fictional browser flow tested, Russell's iPhone check done |
| [1B · Source review](../results/phase1b-readiness/README.md) | Trace rights and protect the test set | Five candidates reviewed, none cleared |
| [1B · Guarded rehearsal](#which-examples-count) | Keep failures in the sample after restarting | 25 fictional attempts, 32 files reproduced |
| [06 · CPU restart](colab-2026-12-29/06_SmolOCR_Step1A_CPU_Replay_reviewed.ipynb) | Resume a tiny run in a new process | Checkpoint matched and the runner reached step three |
| [07 · Generated images](colab-2026-12-29/07_SmolOCR_PackA_Phase1Complete_CPU_reviewed.ipynb) | Check variety inside each task | A clean run concealed two missing formula families |
| [08 · L4 preflight](colab-2026-12-29/08_SmolOCR_PackB_Step2_Preflight_GPU_v2_reviewed.ipynb) | Connect the pretrained models | Three updates recorded, summary failed, independent generation still open |

## 1. What are we trying to read?

**Optical character recognition (OCR)** turns a picture of writing into a machine-readable answer. The useful answer depends on what the reader wants to do next.

| Image of… | Desired output | What makes it hard |
| --- | --- | --- |
| A paragraph or text block | Plain text | A single missing character matters |
| A table | **HTML** that preserves rows, columns, spans **and** cell text | The words may be right while the structure is wrong |
| A mathematical formula | **LaTeX** markup | Symbols, grouping, superscripts and subscripts matter |

In the first experiment, a human annotation already gave us the rectangle around each item. We cut that rectangle out of the page and gave the resulting *crop* to each model. This separates reading a table from finding it among other objects on a page.

Russell tested four published models on [the same 50 crops](../results/README.md), including 17 text blocks, 17 tables and 16 formulas. Codex replayed the scoring from the saved answers. A system that reads these crops well could still miss a table on a whole page.

## 2. How our proposed model would read an image

A language model normally receives a sequence of tokens, pieces of text such as words or word fragments. Each token becomes a list of numbers called a *vector*. We want the model to receive vectors describing parts of the picture alongside the text of the instruction.

The proposed **vision encoder** turns pixels into features. Its vectors have a different width from the ones the **language model** accepts. A small trainable network, the **projector**, learns to translate between them.

![Proposed SmolOCR image-to-text pipeline. The stages highlight in sequence; labels remain readable without animation.](assets/vision-flow.svg)

*The animation illustrates the proposed order of operations. Its speed is illustrative.*

### A worked example: one 512 × 512 image tile

**Step A — Image patches.** SigLIP2's patch size is 16 × 16 pixels. A 512 × 512 tile forms a grid of **32 × 32 = 1,024 patches**. The patch embedding width in our chosen encoder is **1,152**.

**Step B — Visual embeddings.** SigLIP2 represents each patch as a vector of 1,152 numbers. Its attention layers let patches exchange information. The shape of a mark in one patch may make more sense when the model can see the neighboring letters.

**Step C — 2 × 2 merge.** Group four adjacent vectors into one longer list. The group contains **4 × 1,152 = 4,608 numbers**. The 32 × 32 grid becomes **16 × 16 = 256 groups**. This cuts the number of positions the language model must process by a factor of four. The projector now has to preserve enough detail to distinguish a small A from a B.

**Step D — Projection.** The [connector](../src/smolocr/model/connector.py) has two learned layers that map each group of 4,608 numbers to the 2,048 numbers SmolLM2 expects. Matching the widths solves a programming problem. Learning which numbers carry the meaning of a letter requires training.

**Step E — Input.** Reserve 256 positions for the picture. Replace those placeholders with the projected vectors. The model also gets a short text instruction such as `OCR:`. It can consult the image features directly, including a mark that a written caption might omit.

**Step F — Generation.** The language model predicts the answer one text token at a time. A **KV cache** stores key and value vectors for earlier positions. When the model writes the next token, it can consult those saved features without recalculating the entire prompt.

#### Count the sequence positions by hand

Each image vector or text token takes one place in a sequence. Our [proposed configuration](../configs/model.yaml) allows 4,096 places. For a **1,024 × 512** crop that stays at its original size, the layout adds a small overview of the entire picture to two detailed local tiles. A tag identifies each tile. The overview adds context at the cost of space for the answer.

| Part | Visual vectors | Text/tag positions |
| --- | ---: | ---: |
| Global overview tile | 256 | 1 global-image tag |
| First local tile | 256 | 1 row/column tag |
| Second local tile | 256 | 1 row/column tag |
| **Before the task instruction** | **768** | **3** |

The image uses **768 + 3 = 771** positions. That leaves **4,096 − 771 = 3,325** for the instruction, answer and any other required tokens.

**Try changing the image size.** These examples call the [layout helper](../src/smolocr/model/tokens.py) on CPU. They assume a two-token prompt and a 100-token answer, as in the [unit test](../tests/test_tokens.py). You can run the Python snippets from the repository root after `uv sync --locked --group dev` with `uv run --locked python`. No weights or dataset are needed.

```python
from smolocr.model.tokens import sequence_length

for width in (512, 513, 1024):
    print(width, sequence_length(width, 512, prompt_tokens=2, target_tokens=100))
# 512 359
# 513 873
# 1024 873
```

**Why does one extra pixel cost 514 positions?** At 512 pixels wide, one tile already shows the entire picture. At 513, the helper splits the image into two local tiles and adds the overview. The two additional tiles each use 256 vectors and a tag. This step change makes it worth measuring how many real pages fall just above a tile boundary.

### What does 3,000 count?

Imagine a 1,024 × 1,536 page with six local tiles and an overview. Someone says it needs 3,000 tokens. Will it fit? We have to ask **whether that number includes the image**.

The [cost table](../docs/training-cost.md) estimates 3,000 positions for the whole sequence. The [research plan](../docs/PHASE_1B_RESEARCH_PLAN.md) also considers a 3,000-token answer. We kept the picture fixed and built two fictional examples to see how that distinction affects the answer.

A tokenizer turns text into pieces the model can look up. Our [CPU simulation](../src/smolocr/measurement.py) uses a deliberately simple rule that we can check by hand. Each UTF-8 byte counts once. The three letters and colon in `OCR:` take four positions. The single character `é` takes two bytes. The [next experiment](#how-can-one-square-become-17-tiles) measures how the base tokenizer combines letters into pieces. We also reserve one fictional start and one end position.

```text
                         7 tiles × 257       OCR:       answer       end
                              ↓                 ↓          ↓          ↓
3,000 total      start 1 + 1,799             + 4      + 1,195      + 1 = 3,000
3,000 in answer  start 1 + 1,799             + 4      + 3,000      + 1 = 4,805
```

The first case leaves **1,096** positions free. In the second, image and answer alone use 4,799 positions. The prompt and boundaries bring the excess to **709**. If we kept only the first 4,096 positions, the training example would lose the end of its answer. Shrinking the page might save space but also hide small print.

**Try the edge case.** How many answer positions fit exactly on this page? Subtract 1,799, four and two from 4,096. That leaves **2,291**. One more answer position would overflow. The [tests](../tests/test_measurement.py) check this boundary on a smaller image. The [saved results](../results/phase1b-fixtures/README.md) show why we plan to measure picture and answer lengths together on each real example.

[More on tensor shapes and position order](../docs/how-a-vlm-reads-an-image.md)

### How can one square become 17 tiles?

Start with a picture exactly 512 pixels wide and 512 high. That is already the size of one tile. Now read the word **maximum** two ways. Is 2,048 a ceiling, or a size we want every picture to reach? Codex tried both settings on CPU with the same picture.

```text
512 × 512  ── keep at 512 ──────────►  one tile serves as the overview

           ┌─ enlarge to 2,048 ─────►  overview first, then locals in this order
           │                            01  02  03  04
512 × 512 ─┘                            05  06  07  08
                                        09  10  11  12
                                        13  14  15  16
```

The [processor](../scripts/check_phase1b.py) returned a tensor shaped `[17, 3, 512, 512]` on the second path. Read that as 17 pictures, three color channels, then height and width. A **patch** is smaller than a tile. A 512 square contains 32 × 32 patches of 16 pixels each. The connector groups neighboring patches. Change the group size and the same 17 pictures use very different amounts of space.

| Group size | Groups along each side | Positions per tile with one tag | 17 tiles |
| --- | ---: | ---: | ---: |
| 4 × 4 upstream | 32 ÷ 4 = 8 | 8² + 1 = 65 | 1,105 |
| 2 × 2 proposed | 32 ÷ 2 = 16 | 16² + 1 = 257 | 4,369 |

The second choice already exceeds 4,096 by **273**. We checked the grouping by giving each patch a number. The first group of four was 0, 1, 32 and 33. The jump from 1 to 32 takes us to the next row. The [connector](../src/smolocr/model/connector.py) produced the predicted shape. Only a future evaluation could tell us whether keeping those extra positions helps read small print.

**Try the one-pixel change again.** Even with enlargement to the maximum turned off, a 513 × 512 image grew to 1,024 × 1,024. The processor rounds the long side up to a tile boundary, scales the short side by the same factor, then rounds that side up too. The short side now needs two tiles. Four locals plus an overview explains why we measured five where the padding simulation predicted three.

**Where does the answer start?** The old page label had 3,000 copies of A. The tokenizer often combined eight into one piece, leaving 375 IDs. Repeating a space followed by A gave us one ID per repetition. With seven tiles, the measured three IDs for `OCR:` and two deliberately added boundaries, the answer has **4,096 − 7 × 257 − 3 − 2 = 2,292** positions. The [collator tests](../tests/test_phase1b_parity.py) kept that case and dropped the entire example with one extra ID.

Even an extra space can change what a token represents. Encoding `OCR: ` and `AB` separately ends in IDs 216 and 5431. Encoding `OCR: AB` at once replaces the two with 17683. A program that hides the prompt from the training score by counting its tokens separately could hide the answer too. That is why the [report](../results/phase1b-parity/README.md) keeps the assembled IDs, the label mask and the joining experiment together.

### Which position predicts the first answer token?

Suppose the answer to a fictional crop is `1+2`. During training the answer appears in the input. How do we keep the model from getting credit for copying the character it can already see?

Russell and ChatGPT chose a [fixed sequence](../configs/preprocessing.yaml). Start with one 512 square. We keep it at its original size. Smaller pictures get white padding on the right and bottom. Each color channel goes from a byte to a number near −1 for black or +1 for white. The proposed connector gives one tile 256 places in the sequence. A tag identifies the tile.

The tokenizer gives `OCR:\n` four IDs. The fourth represents an actual newline. We encode that prefix and the answer separately. Here are the positions, starting at zero.

```text
position   0       1       2…257     258…260   261    262   263   264   265
input      BOS     tag     image     OCR:       LF      1     +     2    EOS
label      ignore  ignore  ignore    ignore    ignore   1     +     2    EOS
predicts                                       1        +     2    EOS    —
```

The **label** row marks which tokens should count toward the score. The **predicts** row shows where to read the scores for them. The language model looks back at the input up to the current position. Its output at the newline, position 261, has to predict the first answer token at 262. At 264 it has seen the full answer and should predict the end. The [loss function](../src/smolocr/preprocessing/loss.py) makes this one-position shift exactly once.

**Try breaking it.** Codex gave the expected next token a high score at each of those four positions and ran a second, shorter example beside it. Lower loss means the assigned scores agree better with the labels. With the intended alignment the loss was **0.0209**. Moving the high scores one position late gave **6.7336**. These are deliberately constructed scores. No model learned arithmetic here.

**Why keep an attention mask?** The shorter example needs two extra positions in this batch. Padding, the beginning marker and the end marker all use ID 0. A rule that ignores every zero would also discard the end of the answer. Instead we keep the original lengths, ignore only the padded positions for attention, and supervise the answer and its final zero. The [tests](../tests/test_preprocessing_sequence.py) move the padding from one side to the other.

**Why encode the answer separately?** If the answer starts with another newline followed by a space and A, joining the text first combines the two newlines into ID 1116. We need the first newline hidden from the loss and the second one scored. The [assembler](../src/smolocr/preprocessing/sequence.py) keeps them as two copies of ID 198 with different labels.

**Try a larger image.** Four local tiles plus an overview use 5 × 257 = 1,285 positions. Subtract those, the four prefix tokens and two boundaries from 4,096. That leaves **2,805** answer positions. The [CPU experiment](../results/phase1b-preprocessing/README.md) shows exactly what happened when the answer needed 3,000. Shrinking the page further can make the numbers fit while losing fine detail.

### What about position?

A table cell has neighbors above and beside it. A language model receives a single sequence. How does the model keep track of both arrangements?

- **On the page**, SigLIP2 learns spatial position embeddings that distinguish patch locations. Tile tags add coarse row and column information.
- **In the sequence**, the proposed SmolLM2 uses rotary position embeddings (RoPE). An attention layer compares a *query* (what the current position is looking for) with *keys* (what other positions can offer). Rotating parts of those vectors according to position lets the comparison reflect relative distance.

## 3. Why evaluating OCR is harder than counting correct words

**Plain text.** Changing `CAT` to `CUT` takes one substitution. The evaluator divides the number of edits by the longer string's length, giving a *normalized edit distance* (NED) of **1/3**. A perfect match has distance zero.

### One wrong cell

Now give the [table scorer](../src/smolocr/eval/metrics.py) a fictional two-cell ticket. Predict the scores before running the code. The two answers have the same shape.

| Field | Reference | Prediction |
| --- | --- | --- |
| Label | Seat | Seat |
| Value | 12A | 12B |

```python
from smolocr.eval.metrics import teds

reference = "<table><tr><td>Seat</td><td>12A</td></tr></table>"
prediction = reference.replace("12A", "12B")
print(round(teds(prediction, reference), 4))        # 0.8889
print(teds(prediction, reference, structure_only=True))  # 1.0
```

The HTML describes a small tree. Under the table there is one row (`tr`) with two cells (`td`). **Tree-edit similarity (TEDS)** measures how much must change to make the two trees agree. Higher is better.

1. Replacing the A in `12A` costs one edit across three characters, or **1/3**.
2. Our scorer divides that cost by the three nodes below the table root, giving **1/9**.
3. Subtracting from one gives **8/9 ≈ 0.8889**. Structure-only TEDS-S ignores the text, so the matching row and cells earn **1.0**.

A reader who needs the seat assignment cares about the single wrong letter. For that use, we could also measure exact matches on seat values. That would require a new evaluation rule and labeled fields.

**Formulas.** Two LaTeX strings can render the same formula. Phase 0B compared cleaned strings using NED. Character Detection Matching (CDM) compares the characters and their positions in rendered formulas. We did not compute CDM or establish mathematical equivalence.

## 4. The failure that taught us the most

The first evaluator reported **0 of 17 scorable tables** for both Qwen3.5-0.8B and SmolDocling-256M. Before asking a model to try again, it helps to trace one answer through the program.

A *parser* reads text and turns it into a structure the scorer understands. Qwen put its HTML inside Markdown code fences. SmolDocling used a compact table notation called OTSL, followed in many cases by a token marking the end of its reply. The parser expected the table on its own.

Here is a simplified example. The arrows show what reaches the parser after a complete wrapper is removed. The ellipses stand for unchanged table content.

~~~~text
Qwen          ```html\n<table>…</table>\n```  →  <table>…</table>
SmolDocling   <otsl>…</otsl><end_of_utterance>  →  <otsl>…</otsl>
Incomplete    <otsl>…                           →  still rejected
~~~~

Codex tested [a separate wrapper-removal function](../src/smolocr/eval/phase0b.py) on the saved answers. The [tests](../tests/test_phase0b.py) include two tables in one response and a truncated fence. Guessing which table to use or inventing missing cells could make a model look better than its output justified.

The check made **16/17 Qwen** and **14/17 SmolDocling** tables scorable. Four still failed. On one crop both models passed the parser, yet the scores were only **0.1750** and **0.3250**. As the seat example shows, reading the structure is only the first step toward getting the content right.

[See which 13 tables all four models could score](../results/README.md#why-only-13-tables-were-comparable)

## 5. Why we used CPU and a Colab L4 before H100

On December 24, 2026, the planned A100-40GB was unavailable. Russell used a Colab L4 with 22.03 GiB of video memory to run the four external models with the Colab agent. Was another GPU run worth the cost?

For the parser question, replaying the saved strings on CPU was a better control. The answers stayed exactly the same while the parser changed. A new generation could introduce another variable. Codex [reproduced all four original reports](../results/phase0b/README.md#evidence-and-limitations) before trying the diagnostic.

For a hardware question, the answer changes. Only a run on the proposed device can establish its actual throughput. Russell accepted the L4 evidence for initial feasibility. The [USD 350 H100 budget](../docs/training-cost.md) remains unspent, and the training cost is still an estimate.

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

**What if a label says “Platform 7” under a picture of “Platform 4”?** A first attempt kept whichever label came first in a repeatable ordering. Changing the seed could change the answer. The [duplicate check](../src/smolocr/data/dedupe.py) now sets every conflicting copy aside. A [regression test](../tests/test_data_pipeline.py) repeats this check with three seeds. A human can compare the original records. A single consistently wrong label can still pass these checks.

**Why keep whole pages together?** Suppose the training set contains one crop of a page and the test set contains an overlapping crop. A high score might come from memorizing the same words. This is *leakage*. A shared page or document ID lets us hold out the whole group. The 50 crops used for the first comparison cover only part of the benchmark, so training clearance remains open.

**Where do the three pictures go?** A *shard* is a manageable piece of a larger dataset. This exercise limits each shard to two rows, so the three examples need two shards. The [shard writer](../src/smolocr/data/shards.py) pairs a Parquet file (a table with answers, IDs and sizes) with a tar file (the pictures packed together). A manifest lists the pieces and checksums. Reversing the five synthetic lines produced exactly the same files within each environment. After a simulated crash, the tests checked the finished pieces before continuing.

**Why did Colab get a different checksum?** The project records the Python version in the build ID. Moving from 3.12.14 to 3.13.18 changed that ID in each table row. The two metadata files grew by four bytes in total. Codex rebuilt both versions and compared the pictures and labels directly. They matched. [See the two-environment check](../results/phase1a/README.md).

**What would you measure next?** The middle ticket length was 15 characters. Dividing 4,096 by 15 ignores both the image and how a tokenizer splits text. For Phase 1B we need a per-example count of image vectors, tags, prompts and answer tokens. The [tile calculation](#count-the-sequence-positions-by-hand) shows why a single average can hide pages that overflow.

[Try the CPU exercise and inspect the evidence](../docs/phase1a-example/README.md)

### Why keep a wrong answer?

A table in a picture says **34 pens**. The supplied answer says **35**. Both are valid numbers, and either one passes a basic HTML check. If we train with 35, we reward the model for copying the wrong number. If we immediately replace 35 with 34, how will we know whether the original source had a problem or a reviewer misread the image?

![The fictional table reads 34. The locked label says 35. The proposed edit previews 34.](../results/phase1b-review/desk.png)

We split the decision into three actions. On the phone, mark the label incorrect and choose a reason. On desktop, compare the original with a proposed correction. In a separate pass, look at the image again and confirm or return the proposal. **Quarantine** means even a confirmed change stays separate from training data until the remaining checks pass.

The [SQLite code](../src/smolocr/review/store.py) keeps an ordered history. A mistaken tap and its undo leave two entries. To reconstruct the current answer, we follow the entries in order. If two open tabs try to save different edits, the second attempt gets a conflict record. We can still inspect both proposals.

**Why did 26 events count as 20 examples?** The [browser exercise](../scripts/check_review_browser.py) recorded a tap and undo, 20 judgments, two blind repeats, a proposal and its confirmation. The repeats ask the same reviewer to judge a card again without seeing the earlier choice. A disagreement can reveal an ambiguous question. Counting that card twice would exaggerate our coverage. In a real study we would also separate difficult cases from randomly sampled ones.

[Try the fictional exercise](../marimo/README.md) · [Inspect the browser results](../results/phase1b-review/README.md) · [Test the failure cases](../tests/test_review.py)

### Could the model have seen the answer before?

Imagine using the same invoice twice. We train on a full page and later test the model on just the total. The two image files have different bytes and different dimensions. A perfect score might tell us that the model remembers this invoice. We want to know whether it can read a new one.

We need several checks because each answers a different question.

| If we change the invoice… | What can still connect the copies? |
| --- | --- |
| Rename the file | A SHA-256 digest of the file bytes |
| Save it with different lossless compression | A digest of the decoded RGB pixels and dimensions |
| Resize it slightly | A perceptual hash can flag a similar appearance for a person to inspect |
| Crop out just the total | A shared document ID, a known crop or a link back to the parent page |

A **perceptual hash** is a short description of appearance. Our [comparison code](../src/smolocr/data/dedupe.py) counts how many of 64 bits differ. Four or fewer differences put the pair on a review list. Lookalike forms may collide, and a tight crop may escape the test. That is why we also trace the document family.

**Try four pictures.** Compare A with B, C and D. Compare B with C and D. Only C with D remains. That gives 3 + 2 + 1 = 6 comparisons. For 142 pictures the same rule gives 142 × 141 ÷ 2 = **10,011**. We forced every fictional pair to match in a [CPU exercise](../scripts/probe_review_pairs.py). The review file stopped at 10,000. Even if we cleared every visible pair, 11 would remain unknown. The [regression test](../tests/test_source_readiness.py) checks that count.

**A different kind of evidence matters before training.** A source may allow us to use a database while the author of an individual work retains rights to its contents. Even a locally rendered line can reproduce someone’s writing. We record permission for the text, the font and the intended use separately. [See the source decisions](../docs/DATA_SOURCE_LEDGER.md) and [how we plan to cover the entire benchmark](../results/phase1b-readiness/README.md).

### Which examples count?

Imagine drawing two tickets. The first has a blank label. The second is readable. If we keep drawing until we get two readable tickets, how many attempts did we use? At least three. Saving only the two successes would make a source look easier to use than it was.

Our [fictional rehearsal](../results/phase1b-pilot/README.md) saved a row for each attempt. Read the three counts from top to bottom.

```text
25 attempted   → 2 labels failed before we could measure length
23 measured    → 1 image repeated a previous example
22 stored      → 1 still exceeds the simulated sequence limit
```

The last line includes the long page. It used seven tiles and 3,000 answer positions. We kept all 4,805 positions in the count. A stored diagnostic example can still be unsuitable for training.

**Choose the denominator to match the question.** How many attempts reached a shard? 22 ÷ 25. How many reported lengths overflowed? 1 ÷ 23. We designed that overflow ourselves. Neither fraction predicts the outcome on real documents. If a source supplies no examples, its yield stays unknown. The [all-rejected test](../tests/test_pilot.py) shows the difference between no observations and one failure in one attempt.

**What does p95 mean with just two pages?** A stratum is a group selected in the same way. We kept random draws separate from cases chosen to stress a boundary. The two deliberately difficult pages measured 3,005 and 4,805 positions. Our [nearest-rank calculation](../src/smolocr/pilot/report.py) rounds 0.95 × 2 up to rank 2. The 90th, 95th and 99th percentiles all point to the same page. More decimal places cannot tell us how common long pages are.

**Try a restart.** The [ninth row](../results/phase1b-pilot/rows.jsonl) has the blank label. At the pause, eight lengths existed and nine attempts were spent. The [supervisor](../src/smolocr/pilot/runner.py) verified the saved hashes and elapsed time before allowing 16 more attempts. Counting only valid labels would have allowed an extra draw. [Compare both receipts](../results/phase1b-pilot/README.md#local-cost-and-reproducibility) or inspect the [guarded notebook](phase1b/04_SmolOCR_Phase1B_Guarded_CPU.ipynb) without running it.

## 7. Why train the projector first?

The proposed first stage freezes the vision encoder and language model. Their weights stay fixed while training updates the projector. That keeps the first learning question narrow. Can the new connector teach the language model to use the image features?

In the proposed second stage, training would update all three parts, using a smaller learning rate for the vision encoder. This gives the system more flexibility to adapt to tables and formulas. It also requires memory for more gradients and optimizer state. A small pilot will need to check memory, training progress, checkpoint recovery and whether answers improve on held-out examples.

The [CPU rehearsal](../results/phase1b-pilot/README.md) used fictional examples. In the later L4 check, only the adapter and the input tags could change. Real source permissions, benchmark isolation and OCR quality remain open.

[Detailed execution gates](../docs/PHASE_0_2_PREPARATION_PLAN.md) · [Historical full proposal and budget assumptions](../docs/PROJECT_BACKGROUND.md).

### Why can a model read a tile tag but never write one?

Think of the overview tag as a location cue. The [input code](../src/smolocr/model/connection.py) gives it a separate learned vector. The output layer still has exactly 49,152 choices, so none of the 66 image markers can appear in the answer. A prediction error can travel backward through frozen decoder operations to the tag that helped make the prediction.

SigLIP2 keeps one vector per patch after its final normalization. Pooling would erase the grid. The adapter applies its own learned normalization before grouping four neighboring patches. At the line break after `OCR:`, the decoder predicts the first answer token. During training we score only the positions predicting the answer and its end. During generation we stop the prompt at that line break and ask for one prediction. [See the random-weight CPU checks and results](../results/phase1b-connection/README.md).

## 8. What did the summary leave out?

Earlier, a table score of zero sent us back to the saved answers. In December we had two new reasons to go back to the records. One notebook said **COMPLETE**. Another said **FAIL**.

### How can every formula be a sum?

Look at [notebook 07](colab-2026-12-29/07_SmolOCR_PackA_Phase1Complete_CPU_reviewed.ipynb), cell 4. The pictures are different sizes. What stays the same?

![Four generated training images with one, three, three and five tiles. Each contains a summation.](../results/colab-2026-12-29/pack-a/contact_formula.png)

**Try it by hand.** Imagine two lists. The first holds three tasks. The second holds three ways to write a training formula. In Python, `i % 3` gives the remainder after dividing by three. The prototype used that remainder twice.

| Remainder | Task at that index | Training formula at the same index |
| ---: | --- | --- |
| 0 | Text | Linear equation |
| 1 | Table | Fraction |
| 2 | Formula | Sum |

Which formula would example 11 receive? Divide 11 by 3. The remainder is 2, so the generator chooses a formula. It uses 2 again to pick a sum. Try examples 2, 5 or 8. Can you reach the fraction?

The four previews gave us a clue. The arithmetic explains **all 266 training formulas**. More images or a different random seed would still select sums. We needed to change how templates were chosen. The [revised generator](../src/smolocr/data/procedural.py) rotates the choices within a task. The [revised counts](../results/colab-2026-12-29/review/step1c-summary.json) show 89 linear equations, 89 fractions and 88 sums. The [tests](../tests/test_step1c_synthetic.py) now check that each split reaches every intended family.

### Why did three updates produce four records?

In [notebook 06](colab-2026-12-29/06_SmolOCR_Step1A_CPU_Replay_reviewed.ipynb), the runner saved its state after one update. A second process restored that checkpoint and finished two more updates. A log has to record events such as pausing and stopping as well as the updates themselves.

Now open [notebook 08](colab-2026-12-29/08_SmolOCR_PackB_Step2_Preflight_GPU_v2_reviewed.ipynb). Cell 9 shows zero peak memory. In cell 7, the program had already saved [four rows](../results/colab-2026-12-29/pack-b-v2/smoke_metrics.jsonl). Here are the last two with most fields removed and the loss rounded.

```json
{"step": 3, "examples": 3, "train_loss": 7.950718, "peak_reserved": 6375342080}
{"step": 3, "examples": 3, "stop_reason": "max_steps"}
```

**Predict the error.** If you keep every row containing `step`, then ask each one for `train_loss`, what happens on the last row?

Python raises `KeyError` because the stop event has no loss. The summary still had its initial zeros. The update row gives us a way to check the memory claim ourselves. Divide 6,375,342,080 bytes by 1,073,741,824 bytes per GiB. That gives **5.94 GiB reserved**. The [review script](../scripts/review_preflight.py) checks the counters against the final update and keeps the notebook's original failure visible.

### What would count as reading?

One training image literally said **Formula**. Its answer was `\frac{1}{2}`. Even a perfect reader of the printed word would disagree with that label. During an update, the model receives the correct preceding answer tokens and we measure how well it predicts each next token. During independent generation, it must continue from its own earlier predictions.

The [proposed check](../docs/STEP2_PREFLIGHT_REVIEW.md#proposed-next-colab-check) supplies one image and the task prompt and withholds the answer. That would show whether generation works. To measure learning, we would also need a comparison with the untrained adapter on correctly labeled examples.

[Follow the evidence from all three notebooks](../results/colab-2026-12-29/README.md) · [Compare the prototype and corrected run](../results/colab-2026-12-29/README.md#07--four-layouts-one-formula-family)


## 9. From running code to evidence of learning

Three claims sound similar but require different tests:

| Claim | Minimum evidence | SmolOCR today |
| --- | --- | --- |
| **The training machinery runs.** | A valid forward/backward update, bounded memory, correct gradients and a recoverable checkpoint | Tiny CPU checkpoint replay worked; the December 29 L4 log shows three updates, although its overall notebook failed. |
| **The joined model can generate.** | A real image enters the actual vision encoder and frozen decoder; the prompt ends before the answer; the model emits tokens without a reference target | **Not yet established.** The L4 run used a temporary vision wrapper and teacher-forced loss. |
| **The model learned to use the image.** | On correctly paired images, a trained adapter improves over the same untrained adapter under paired decoding, with visual-dependence checks | **Not yet measured.** Three losses on different samples are not a learning curve. |

The key distinction is between **execution**, **generation** and **learning**. A notebook can pass its tests while the model still cannot read a new crop.

### Why teacher-forced loss is not the same as reading

Suppose a picture contains **Seat 12A** and the desired answer is `Seat 12A`. At training time, a *teacher-forced* decoder is given the correct preceding answer tokens. At each answer position, it predicts the **next** token, and the loss compares its prediction with the reference. This gives a useful gradient without requiring the model to generate the whole answer first. The image and instruction are still part of the input, but earlier reference answer tokens provide additional context.

At inference time, the reference answer must **not** enter the prompt. We send the image plus an instruction ending at `OCR:`, then feed each newly generated answer token back into the model. An early error can affect later predictions. This is why [shifted next-token loss](../src/smolocr/model/connection.py), [bounded generation](../src/smolocr/model/runner.py) and the saved [L4 event log](../results/colab-2026-12-29/pack-b-v2/smoke_metrics.jsonl) answer different questions.

| Moment | The decoder sees | What we can conclude |
| --- | --- | --- |
| Teacher-forced update | Image, instruction and correct earlier answer tokens | Whether it assigns probability to the reference next token and can update the adapter |
| Prompt-only generation | Image, instruction and its **own** earlier generated tokens | Whether the complete system can produce an answer independently |
| Paired before/after evaluation | The same images and prompts under identical generation settings | Whether the updated adapter improves predictions; further controls test why |

**Try the distinction:** If the reference says `Seat 12A` but the image actually says `Formula`, a training update can still calculate a finite loss. That is not evidence of correct OCR. Notebook [08](colab-2026-12-29/08_SmolOCR_PackB_Step2_Preflight_GPU_v2_reviewed.ipynb) included just such a mismatched image/target. The review preserved that limitation instead of treating the three reported losses as progress. [Read the original event-by-event audit](../results/colab-2026-12-29/README.md#08--three-updates-and-a-fourth-row).

### A generated dataset can pass counts and still teach shortcuts

The original Pack A generated **1,200** accepted examples and looked balanced across text, tables and formulas, but every one of its **266 training formulas** was a sum. The corrected local CPU generator kept the same overall task totals (**401 / 401 / 398**) and made the training formula families **89 linear / 89 fraction / 88 sum**. Under the four-local-tile cap, **nine of the 65 registered spatial tags** appeared in the revised dataset. Appearance is not proof that a tag received a gradient.

| Revised generated split | Accepted | Multi-tile | Approximate multi-tile share |
| --- | ---: | ---: | ---: |
| Train | 800 | 395 | 49.4% |
| Validation | 200 | 95 | 47.5% |
| Held-out test | 200 | 95 | 47.5% |

The largest saved assembled sequence had **1,469 positions**, below the 4,096-position budget. These are **local CPU findings**, not an independent Colab replay, an accuracy score or clearance to use external data. [Original and revised counts](../results/colab-2026-12-29/README.md#07--four-layouts-one-formula-family) · [Generator specification and limits](../docs/STEP1C_FIXTURES.md) · [Saved revised summary](../results/colab-2026-12-29/review/step1c-summary.json).

A second subtlety: the generator deliberately gives training, validation and test **different template families**. That can be useful for seeing whether the model transfers to an unfamiliar layout, but it mixes two questions: *can it read a different example of a familiar pattern?* and *can it read a new pattern?* A future experiment should measure both, using a separately planned **development-only same-family holdout** as well as a distinct unseen-family comparison. Do **not** repurpose the existing 200-example held-out test to tune that design.

The audit also has boundaries. Exact image/target checks cannot exclude **near-duplicates**. Sample IDs not matching the 50 published benchmark IDs cannot prove all benchmark pages are isolated. The source ledger still blocks real-data training. The full revised 1,200-image run has not been independently reproduced on Colab.

### How we would test the next claim, one gate at a time

The following is a **learning plan, not an executed experiment or a new authorization**. Finish the current CPU replay and scoring CI first; review an inference protocol and any required new downloads before running it.

1. **One image, no reference answer.** On the actual joined model, generate at most 16 new tokens from one correctly paired generated *training* image, with batch one, one local tile, zero optimizer steps and the [proposed ten-minute session cap](../docs/STEP2_PREFLIGHT_REVIEW.md#proposed-next-colab-check). Capture the raw generated text, stopping reason, GPU/precision, latency, peak memory and release status. Even nonsense output could establish that independent generation *runs*; it would not establish OCR.
2. **Small overfit, after a separate plan.** Fix 32 verified training image/answer pairs. Compare the adapter before and after bounded updates on exactly the same prompts, with frozen vision and language backbones. Save the per-step *teacher-forced* loss **and** actual generated strings. A descending loss is suggestive but cannot replace the generated predictions.
3. **Ask whether pixels matter.** Keeping the same prompt and decoding settings, compare a correctly matched image with a blank image and a deliberately *shuffled* image. The latter pairs one image with another example's target: predictions that ignore this change could be exploiting language or template priors. These are diagnostic controls, not a guarantee that the model has learned OCR.
4. **Evaluate outside the memorized 32.** Use a separately specified development split to compare familiar versus unseen templates. Preserve the 200 held-out generated examples for a later agreed test. Do not touch OmniDocBench's held-out pages during model tuning.

What should we record in the comparison? For text, keep **exact match** and **character error rate (CER)** beside the raw prediction. If the reference is `Seat 12A` and a hypothetical model writes `Seat 12B`, one substitution across eight reference characters gives CER = **1 / 8 = 12.5%** and exact match = **false**. That is a *calculation*, not a measured SmolOCR result. For tables, correctness also depends on HTML cell structure and content; for formulas, valid LaTeX and mathematical structure matter. A low text-edit distance alone does not guarantee a usable answer. [Why we need task-specific scoring](#3-why-evaluating-ocr-is-harder-than-counting-correct-words).

To make the evidence auditable, each future experiment should preserve the **exact merged commit**, approved asset digests, sample identities and split, paired before/after predictions, decoding settings and seed, per-example metrics, failure/stop events, resource counters, and checkpoint metadata. Keep held-out answers and private assets out of Git. Note whether Codex independently reviewed the original Colab export or only a sanitized summary.

**Where we stop today.** We have credible evidence of CPU replay, a corrected synthetic generator and three L4 optimizer updates. We do **not** yet have independent inference, demonstrated visual learning, a full GPU resume, cleared real training data or an H100 training run. That distinction is the starting point for the [next discussion](../agent-handoff/HANDOFF.md#next-discussion-with-chatgpt).

## Original executed Colab notebooks

**Read only — do not click “Run all.”** The December 24 Phase 0B exports have active download and GPU settings. One includes a protobuf workaround. The December 25 CPU replay installs dependencies, mounts Drive and writes logs by default. Preserve the original outputs. [Phase 0B hashes](../results/phase0b/notebooks.sha256) · [Phase 1A hashes](../results/phase1a/originals.sha256)

| Executed record | What it shows |
| --- | --- |
| [CPU data verification and crop checks](phase0b/01_SmolOCR_Phase0B1_DataCheck_CPU.ipynb) | Real page file hashes, crops, dimensions and initial checks |
| [L4 Pass A — Qwen and SmolDocling](phase0b/02_SmolOCR_Phase0B2_Baselines_L4_PassA.ipynb) | Original model outputs and the wrapper-format problem |
| [L4 Pass B — PaddleOCR-VL baselines](phase0b/02_SmolOCR_Phase0B2_Baselines_L4_PassB.ipynb) | Two Paddle model runs and the recorded environment deviation |
| [Phase 1A · CPU ticket replay](phase1a/03_SmolOCR_Phase1A_FixtureReplay_CPU.ipynb) | Five synthetic lines, two shards and the [checksum investigation](../results/phase1a/README.md) |

The separately archived raw predictions are required for a full Phase 0B CPU replay. The notebook files alone are a useful record, not a replacement for the [audit and reproduction instructions](../results/phase0b/README.md#reproduction).

### December 29 reading copies

The three notebooks below preserve the recorded outputs and execution counts. The historical code is commented out for inspection. Running these copies would clear the saved outputs. [Original file hashes](../results/colab-2026-12-29/originals.sha256) · [Sanitization and verification](../results/colab-2026-12-29/README.md#verify-the-archive)

| Reviewed copy | Start here |
| --- | --- |
| [06 · CPU restart](colab-2026-12-29/06_SmolOCR_Step1A_CPU_Replay_reviewed.ipynb) | Cells 3–4 compare the saved checkpoint with the one actually restored. |
| [07 · Pack A](colab-2026-12-29/07_SmolOCR_PackA_Phase1Complete_CPU_reviewed.ipynb) | Cells 3–4 show the template selection and original previews. |
| [08 · Pack B v2](colab-2026-12-29/08_SmolOCR_PackB_Step2_Preflight_GPU_v2_reviewed.ipynb) | Cells 5, 7 and 9 distinguish the failed test, the saved GPU events and the broken summary. |

### Further reading

- [What positions, patches and visual embeddings actually mean (deep dive)](../docs/how-a-vlm-reads-an-image.md)
- [The independent evaluation and conversion audit](../results/phase0b/README.md)
- [What we learned session by session](../docs/learning-log.md)
- [Who We Are — contributions, review and evidence rules](../agent-handoff/README.md#who-we-are)

**Documentation note:** the former `companion.ipynb` was a planned educational placeholder, not an executed experiment. Its concepts are now taught here; the four earlier executed notebooks remain unchanged alongside the three reviewed copies.
