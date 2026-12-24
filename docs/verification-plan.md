# Plan: SmolOCR as an OCR verifier

After the main build, turn SmolOCR from a model that **writes** a page element into one that **checks** someone else's conversion of it. Given a crop of a table, chart, formula or text block and a candidate conversion (for example PaddleOCR's markdown), the verifier answers: is this faithful, and if not, what kind of mistake is it?

**Status:** proposed, December 11, 2026. Nothing here has run. It starts only after the main build's Phase 4 results exist (see [Where this fits](#where-this-fits)). Every cost below is an estimate from the same 6ND rate as [training-cost.md](training-cost.md), to be replaced by a measured rate in Phase V2.

Money is written as "USD 60", not with a dollar sign, so GitHub's math rendering doesn't treat two amounts on one line as a formula.

## Why do this

1. **Checking is easier than converting.** SmolOCR is not expected to beat PaddleOCR-VL at writing tables out ([README](../README.md#the-question)). But deciding whether a given table matches an image needs less than producing it from nothing: the candidate is already there, and the model only has to notice where it disagrees with the picture. A small model can be useful at the easier job.
2. **It answers a real question.** When PaddleOCR turns a scanned PDF into markdown, nobody knows which tables or charts came out wrong without checking every one by eye. A verifier that flags the few suspicious elements turns "review everything" into "review these five".
3. **It reuses the SST-5 recipe.** [CS336's SST-5 experiment](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/SST5-Plan.md) turned a next-token model into a five-way classifier with a head on its last hidden state, and compared zero-shot prompting, a linear probe, LoRA and full fine-tuning with settings chosen on dev and test read once. The same design carries over, on a multimodal model and a harder input.
4. **It teaches what the main build doesn't:** building a labelled dataset of errors, measuring a detector by recall and false alarms rather than by accuracy, and the gap between synthetic training data and real mistakes.

## The task

**Input:** one cropped page element (image) and one candidate conversion of it (text, a markdown or HTML table, LaTeX, or a table of chart values).

**Output:** one of five labels, the same count as SST-5:

| Label | Meaning | Examples |
| --- | --- | --- |
| 0 · Faithful | Every value and the structure match the image. Formatting the target format allows doesn't count | Extra spaces, `1,000` vs `1000`, markdown vs HTML table syntax, `\frac{a}{b}` vs `{a \over b}` |
| 1 · Missing content | Something in the image is absent from the candidate | A dropped row, column, cell, line, footnote or chart series |
| 2 · Wrong value | Content is present but changed | `8` read as `3`, a lost minus sign or decimal point, a wrong unit, a misspelt word |
| 3 · Broken structure | The values are right but sit in the wrong places | Shifted or merged cells, a row split in two, a transposed table, a header detached from its column |
| 4 · Made-up content | The candidate holds something the image doesn't | A repeated or invented row, a chart value that isn't plotted |

A real conversion can have several mistakes at once. Synthetic training pairs get one corruption each, so their labels stay single-class. The real test set is labelled multi-label, and its **main metric is binary**: faithful or not. Error type is a secondary result.

**Scope.** The same element-level design as the main build: one crop at a time, not whole pages. A page-level tool is a thin wrapper on top (see [Deliverables](#deliverables)). English and Latin script only, as in the main build.

**Charts are new territory.** The main build leaves charts out ([handoff §1](handoff.md#1-goal)), so SmolOCR will never have read one. The verifier has to learn charts from its own training data, and they are expected to be its weakest element type (see [Hypotheses](#hypotheses-written-before-any-run)).

## How a reader becomes a checker

The same move as SST-5: read the whole input, then put a new linear layer on the hidden state at the last real token.

```text
 crop ──► SigLIP2 ──► projector ──► [vision tokens] "Check:" <candidate conversion> <end>
                                                                                  │
                                         hidden state at the last real token (2,048 numbers)
                                                                                  │
                                                   new linear layer: 2,048 → 5 scores
                                                                                  │
                                    softmax → [0.08, 0.04, 0.81, 0.05, 0.02] → wrong value
```

- **Why the last token works here too.** SmolLM2 is causal, so only the last position has seen both the image and the whole candidate. That is where a mismatch can show.
- **Last real token, not last position.** Batches are padded on the right, as in SST-5, so the code picks each example's own end position.
- **The head** has 2,048 × 5 + 5 = 10,245 parameters (SmolLM2-1.7B's hidden size; 960 × 5 + 5 for the 360M ablation) and starts random. Cross-entropy over the 5 classes.
- **A new task prompt,** `Check:`, beside the main build's `OCR:`, `Table:` and `Formula:`.
- **Candidates are normalized first.** SmolOCR learned tables as HTML, so Paddle's markdown tables are converted to HTML before the model sees them, with the converters from Phase 0. Markdown tables can't express merged cells; whether a lost span counts as an error is an [open question](#open-questions).

### SST-5 next to the verifier

| | SST-5 (CS336) | Verifier (this plan) |
| --- | --- | --- |
| Base model | 124.7M, text only, never trained for the task | SmolOCR, about 2.1B, trained to write elements, not to judge them |
| Input | One sentence | One crop plus one candidate conversion |
| Labels | 5 sentiment levels, noisy and ordered | 5 error classes, unordered |
| Training data | 8,544 labelled sentences, given | Synthetic pairs made in Phase V1, plus real model errors |
| Head | 768 → 5 | 2,048 → 5 |
| Main metric | Accuracy | Error recall at a fixed false-alarm rate, on real conversions |

## Four methods, plus rules

As in SST-5, every method runs on the same data, and every choice is made on dev.

| Method | What gets trained | What it tells you |
| --- | --- | --- |
| **Zero-shot: likelihood** | Nothing | Whether SmolOCR already finds the candidate unlikely for this image |
| **Zero-shot: transcribe and diff** | Nothing | Whether "run a second OCR and compare" is enough |
| **Linear probe** | Only the new head | How much "this doesn't match" the frozen hidden states already hold |
| **LoRA** | Low-rank additions to attention, plus the head | Whether a small fraction of the parameters is enough |
| **Full fine-tuning** | Every weight, plus the head | The best SmolOCR can do; the easiest to overfit to synthetic errors |

**Zero-shot: likelihood.** Feed the crop and the candidate with the matching task prompt (`Table:` for a table) and read SmolOCR's probability of each candidate token. A faithful candidate should look like something SmolOCR would have written; a changed digit should be a sharp drop. The score is the lowest per-token log probability (or the mean of the lowest few), with a threshold set on dev. This is SST-5's answer-word scoring, and it also points at *where* the problem is, for free.

**Zero-shot: transcribe and diff.** SmolOCR writes its own conversion, and the candidate is flagged when the two disagree by more than a threshold (TEDS for tables, normalized edit distance for text and formulas, from `smolocr.eval.metrics`). The same check with **PaddleOCR-VL-1.6** as the second reader is the **outside reference**, the role GPT-2 124M played in SST-5: the verifier is only worth building if it beats "ask a stronger OCR and compare".

**Linear probe.** SmolOCR is frozen, so each pair's last-token hidden state is computed once and saved (200k pairs × 2,048 floats is about 1.6 GB in fp32). Features standardized with the training split's statistics, then the head trains for up to 100 epochs in seconds on a CPU, as in SST-5's second run.

**LoRA.** The same rank-8 module on the query and value projections, applied to the language model only; the encoder and projector stay frozen.

**Full fine-tuning.** Every weight, encoder at 0.1× the learning rate, as in Stage 2.

### Cheap checks first

Some mistakes need no model. A rules layer runs before the model, and results are reported three ways: rules alone, model alone, and both (flag if either flags).

| Check | Catches | Element |
| --- | --- | --- |
| Every row has the same number of cells, after spans | Broken structure, missing cells | Tables |
| A row or column labelled Total, Sum or similar adds up, within rounding | Wrong values | Tables |
| Percentages in a column or a pie add up to about 100 | Wrong or missing values | Tables, charts |
| Duplicate rows, or a row repeated more than twice | Made-up content | Tables, text |
| Numbers parse; units in one column agree | Wrong values | Tables |
| LaTeX compiles; brackets balance | Wrong values, broken structure | Formulas |
| Values printed on the chart (data labels, axis ticks) match the extracted values, read with SmolOCR's own `OCR:` prompt | Wrong values | Charts |
| Re-plot the extracted values and compare with the crop | Wrong or missing series | Charts |

The last check is the uncertain one: a re-plot won't share the original's style, so a pixel comparison may not work. It is tried on synthetic charts first, where the answer is known, and kept only if it beats chance there.

## Data

### Synthetic pairs: known truth, corrupted on purpose

Take crops whose correct conversion is known, and make wrong copies of that conversion. Each class gets thousands of examples at almost no cost.

| Source | Elements | Already in the main build? |
| --- | --- | --- |
| [PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet) | Tables, HTML ground truth | Yes, Stage 2 |
| Synthetic renderer | Text blocks, plus tables rendered from known values in varied styles | Text yes; table styles new |
| [UniMER-1M](https://huggingface.co/datasets/wanderkid/UniMER_Dataset) | Formulas, LaTeX ground truth | Yes, Stage 2 |
| New chart renderer (matplotlib) | Bar, line and pie charts from random tables, some with data labels and some without | No, new |

Every crop goes through the main build's scan augmentation (blur, skew, noise, JPEG), so the image side looks like a scan.

**Corruptions, per class.** Each corruption is a small, tested function, and its parameters are logged so every pair can be rebuilt.

- *Missing:* drop a row, column, cell, line, footnote or chart series.
- *Wrong value:* the confusions OCR actually makes (`0`/`O`, `1`/`l`/`7`, `5`/`S`, `8`/`3`/`B`), a dropped minus sign or decimal point, a digit added or lost, a wrong unit, a misspelt word.
- *Broken structure:* shift a row's cells by one, merge or split cells, swap two columns, transpose, detach a header.
- *Made-up:* repeat a row, add a plausible invented row or chart point, continue a text block past its end.
- *Faithful, on purpose:* reformat without changing content (whitespace, thousands separators, markdown vs HTML, equivalent LaTeX). Without these "hard faithful" pairs the model learns to flag any formatting difference, which would make it useless on Paddle's markdown.

**Balance.** 40% faithful, 15% for each error class in training. Real conversions are mostly faithful, so the decision threshold is set on the real dev split, not on the synthetic one.

**Size (planning figure).** About 200k training pairs (100k tables, 40k text blocks, 40k formulas, 20k charts), plus 20k synthetic dev and 20k synthetic test. Phase V2 may shrink this if the cost per pair is higher than estimated.

**Splits by source, not by pair.** One source table with three different corruptions must sit in one split. Otherwise the model can memorize the table and the test measures nothing.

### Natural errors: real models' real mistakes

Synthetic corruptions are guesses about what goes wrong. Real errors are cheap to get too: run real OCR models on training crops with known truth, and compare.

- Models: PaddleOCR-VL-0.9B, and SmolOCR's own **25% and 50% Stage 2 checkpoints**, which the main build already saves and which will make plenty of honest mistakes.
- Auto-label: TEDS or edit distance against the ground truth separates "matches" from "doesn't". The error *type* is guessed by rules (cell count changed → structure or missing; same shape, different cells → wrong value), and a sample of 200 is checked by hand to measure how often the guess is right.
- About 30k natural pairs join the training set; their share is a setting chosen on the real dev split.

### The real test set: the part that decides credibility

Synthetic test accuracy only shows the model learned the corruptions. The question that matters is **how many of PaddleOCR's real mistakes it catches, and how often it raises a false alarm.**

Two parts:

1. **OmniDocBench pages (auto-labelled, then checked).** Run PaddleOCR on OmniDocBench v1.5 pages and compare each element with the benchmark's ground truth. Every disagreement is checked by hand, because a TEDS below 1 is sometimes only formatting. OmniDocBench is already the main build's test set and is never used for training, so this adds no leak. It gives hundreds of real Paddle conversions with little labelling.
2. **Scanned pages (hand-labelled).** About 300 genuinely scanned pages with tables and charts, from sources whose licence allows a committed copy (to be chosen in Phase V0). Run PaddleOCR on each, then label every table, chart and formula by hand, with the five labels as multi-label tags and the location of each error. Stylized charts and infographics, the "artistic" cases, go here.

Both parts are split once into **real dev** (about a third: threshold choice, the share of natural errors, prompt wording) and **real test** (read once, at the end). Every page is perceptual-hashed against the training crops with the main build's contamination check.

**Is it big enough?** Paddle may get most tables right, so errors are what's scarce. If about 10% of elements are wrong, 500 test elements hold about 50 errors, which measures recall within roughly ±7 points (one standard error). The labelling pass counts the errors early; if there are too few, more pages are added before any model is scored. Those numbers are estimates until the first 50 pages are labelled.

**Label noise.** As SST-5 showed, the line between neighbouring labels is fuzzy. 10% of elements are labelled twice, a week apart, and the agreement rate is reported beside the results.

A short labelling guide (what counts as each class, with one example of each) is written before labelling starts and committed with the labels.

## How the experiment runs

### Settings chosen fairly

The SST-5 procedure, adapted to a larger model:

1. For each trained method, try 3 learning rates with 1 seed on a **50k-pair subset** for 1 epoch, and pick the rate with the best synthetic-dev macro-F1. (SST-5 swept on the full data; here the subset keeps the grid affordable.)
2. Train 3 seeds at that rate on the full 200k pairs for 1 epoch, checking synthetic dev every 25k pairs and keeping the best checkpoint.
3. Set each run's decision threshold on **real dev**: the lowest "not faithful" score that keeps false alarms at or below 5%.
4. Read **real test** once per chosen method, at the end. Test predictions are written to a sealed file during training and opened only then, as in SST-5.

| Method | Learning rates | Epochs |
| --- | --- | ---: |
| Linear probe | 3e-4, 1e-3, 3e-3 | up to 100 (saved, standardized features) |
| LoRA (rank 8, alpha 16) | 1e-4, 3e-4, 1e-3 | 1 |
| Full fine-tuning | 3e-6, 1e-5, 3e-5 | 1 |

One epoch, not SST-5's four or five, because 200k pairs is more than 20 times SST-5's training set and every extra epoch costs real money. A second epoch is tried only if dev is still rising at the end of the first.

The same edge rule as SST-5: if the best rate sits at an end of its grid and beats its neighbour, the next rate beyond it is tried, up to twice.

### Metrics

| Metric | On | Why |
| --- | --- | --- |
| **Error recall at 5% false alarms** (main) | Real test | Of Paddle's real mistakes, how many get flagged, at a false-alarm rate a reviewer would tolerate |
| False-alarm rate at that threshold | Real test | Checks the threshold carried over from dev |
| AUROC and average precision | Real test | Threshold-free view of the same trade-off |
| Review saved | Real test | Share of elements a person must look at to catch 90% of the errors, against 100% today |
| Macro-F1 over the 5 classes, confusion matrix | Synthetic test, real test | Whether it names the mistake correctly |
| All of the above per element type | Both | Tables, charts, formulas and text behave differently |

### Models

| Model | Role |
| --- | --- |
| SmolOCR, Stage 2 (100%) | The verifier |
| SmolOCR ablation, SmolLM2-360M | Optional: does backbone size matter for checking, as it was asked for reading? |
| PaddleOCR-VL-1.6, transcribe and diff | Outside reference: a stronger reader used as a checker |
| Rules alone | The no-model floor |

## Hypotheses, written before any run

- On synthetic test, full fine-tuning ≥ LoRA > linear probe > zero-shot, as in SST-5.
- **The probe's gap to fine-tuning is larger than in SST-5.** SmolOCR learned to write, not to compare, so "this cell is wrong" may not be readable from its frozen hidden states until the model is trained for it.
- Real-test recall is clearly below synthetic-test recall, and adding natural errors to training narrows the gap.
- The rules catch most broken structure and missing rows on their own. The model adds most on single wrong values and made-up content.
- Wrong values that change one digit are the hardest class, and most type confusions are between wrong value and made-up content.
- Charts are the weakest element type, because the main build never trained on them.
- Transcribe-and-diff with PaddleOCR-VL-1.6 is a strong baseline on recall. The verifier's edge, if any, is fewer false alarms, because it was trained to ignore formatting differences.
- Likelihood zero-shot does better than chance and points at the wrong cell, but raises too many false alarms on unusual but correct text.

## Where this fits

The verifier is **Phase 6**, after the main build's Phase 5 write-up. Nothing in Phases 0–5 changes, apart from one habit the main build already has: keep the 25% and 50% Stage 2 checkpoints, because they become error generators here.

| Phase | What | Gate | Cost (est.) |
| --- | --- | --- | --- |
| V0 · Setup | Labelling guide; choose and license the scanned pages; confirm Paddle's output gives a box per element; `Check:` prompt; candidate normalization | 50 real pages labelled; error count projected | USD 2 |
| V1 · Data | Corruption functions with unit tests; chart renderer; 200k synthetic pairs; 30k natural pairs; contamination check | 200 pairs per class look right; no test-page matches | USD 10 |
| V2 · Smoke test | Overfit 2,000 pairs; measure cost per 1k pairs; recompute every line below | Near-perfect on the 2,000; measured cost within 1.5× of plan | USD 5 |
| V3 · Train | Zero-shot, probe, LoRA, full fine-tuning; rules layer | Every method has a dev-chosen setting and threshold | USD 75 |
| V4 · Evaluate | Real test once; per-type results; outside reference | Results table filled | USD 3 |
| V5 · Write-up | README section, companion notebook chapter 6, verifier release | Finish line met | USD 0 |

**Fallback.** If Phase 4 shows SmolOCR reads tables poorly (for example, table TEDS far below PaddleOCR-VL-0.9B's), the verifier may still work, because checking is easier. The linear probe in V3 is the first sign. If even LoRA can't beat the rules on synthetic dev, the same recipe can be tried on PaddleOCR-VL-0.9B as the backbone. That changes the project's story from "my model checks theirs" to "a checker built from an open OCR model", so it is Russell's call.

## Budget

**Separate from the main build's USD 350.** The main build's USD 45 reserve is used only after its own results exist ([training-cost.md](training-cost.md#spending-rules)) and is not assumed here. Estimates use the same planning rate (USD 4.75 per H100-hour, 30% of bf16 peak), with a checker pair costing about the same as a Stage 2 table sample (about 12.8e12 FLOPs to train): **about USD 10 per 200k pairs per full fine-tuning epoch**, about two thirds of that for LoRA (no weight gradients for the frozen weights), and about a third for the probe's one forward pass.

| Line | Estimate (USD) | In the minimum scope? |
| --- | ---: | :---: |
| V0 · Paddle on about 300 scanned pages and OmniDocBench | 2 | yes |
| V1 · Natural errors: three models on about 30k training crops (generation speed taken from Phase 4's crops/s) | 10 | yes |
| V2 · Smoke test and throughput | 5 | yes |
| Linear probe: one forward pass over train, dev and test | 5 | yes |
| LoRA: 3-rate grid on 50k, then 3 seeds on 200k | 28 | yes |
| Full fine-tuning: 3-rate grid on 50k, then 3 seeds on 200k | 38 | |
| Zero-shot: likelihood and transcribe-and-diff, on dev and test | 3 | yes |
| Outside reference: PaddleOCR-VL-1.6 transcribe-and-diff | 3 | yes |
| Reserve, used only after results exist | 15 | |
| **Total, core scope** | **about 110** | |
| Optional: the same on the SmolLM2-360M ablation | about 35 | |

**Minimum scope, about USD 60:** everything marked "yes". It answers the main question, whether a trained checker beats rules and a second OCR, without full fine-tuning. Full fine-tuning and the 360M ablation are added only if the minimum scope's results justify them.

The same spending rules as the main build: a hard `max_samples` and timeout on every function, and if V2 measures more than 1.5× the planned cost, the pair count is scaled down rather than the reserve spent.

**Not in the dollar figures:** the hand labelling, which is the most expensive part in time. Its size is set in V0 once the first 50 pages show how long a page takes.

## Deliverables

- **`smolocr.verify`:** corruption functions, the rules layer, candidate normalization and the classifier head, with unit tests.
- **A page-level command:** given a PDF and PaddleOCR's output, crop each element from Paddle's own layout boxes, check it, and write a short report: which elements look wrong, the likely error type, the score, and for the likelihood method the lowest-scoring tokens.
- **The real test set and labelling guide,** committed where the page licences allow, with the agreement rate.
- **A verifier release** with a CPU check that reproduces its real-test numbers, as the CS336 SST-5 release does.
- **Companion notebook chapter 6,** with Predict cells written before the runs.

Proposed layout, following the main build's ([project background](PROJECT_BACKGROUND.md#repository-layout)):

```text
├── configs/verify_*.yaml       # data mix, methods, grids
├── docs/verification-plan.md   # this file
├── modal_apps/verify.py        # data prep, training, evaluation
├── results/verify/             # predictions, thresholds, scores
├── src/smolocr/verify/
│   ├── corrupt.py              # one function per corruption, logged parameters
│   ├── rules.py                # the no-model checks
│   ├── charts.py               # chart renderer and re-plot check
│   ├── align.py                # Paddle output → per-element crops
│   └── head.py                 # last-real-token pooling and the 2,048 → 5 head
└── tests/test_verify_*.py
```

## Open questions

- [ ] **Charts:** keep them in the verifier although the main build never trained on them, or add a small chart set to Stage 2 so SmolOCR has read some first? The second costs main-build budget.
- [ ] **What counts as faithful for markdown tables,** which can't express merged cells? Proposal: a lost span is "broken structure" only when it changes which header a value belongs to.
- [ ] **Which PaddleOCR pipeline is checked:** PaddleOCR-VL's own page pipeline, or PP-StructureV3? Phase V0 confirms which one gives a layout box and a content block per element.
- [ ] **Does OmniDocBench annotate chart data?** If not, charts appear only in the scanned set and the synthetic set.
- [ ] **Which scanned pages,** and under what licence they can be committed.
- [ ] **A separate budget** of about USD 60 (minimum) or USD 110 (core), or none until the main build is done?
- [ ] **Error location:** report only the label, or also which row or cell? The likelihood method gives a location for free; a trained locator is a stretch goal.

[README](../README.md) · [Original plan](handoff.md) · [Training cost](training-cost.md) · [CS336 SST-5 plan](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/SST5-Plan.md)
