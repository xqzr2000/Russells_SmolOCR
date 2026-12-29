# SmolOCR · Results and discoveries

[Project](../README.md) · [Illustrated guide](../notebooks/README.md) · [Evidence index](#where-the-evidence-lives) · [Who did what](../agent-handoff/README.md#who-we-are)

**Two models returned 34 table predictions. The evaluator could score none of them.** Removing the outer formatting from saved answers made **30 of 34** scorable on CPU. This check needed no new model predictions.

That distinction matters for the [question behind SmolOCR](../README.md#the-question). To measure how close a model trained on a limited budget can get to a published one, we first need to know when the scoring tool itself gets in the way. The scores below belong to four published models. SmolOCR's [first three GPU updates](#december-29--what-did-the-summaries-miss) tested whether the pieces could work together. We still have no OCR score for SmolOCR.

## The questions we asked

| Question | Evidence | Decision |
| --- | --- | --- |
| Could the models face the same test? | [50 fixed crops from 48 pages](phase0a-50.json) | Freeze the inputs and publish the selection method. |
| Did two models really miss every table? | [30 of 34 predictions became scorable](#why-only-13-tables-were-comparable) | Report conversion counts alongside scores. Preserve the original results. |
| Was another GPU run necessary? | [CPU replay reproduced all four saved reports](phase0b/README.md#evidence-and-limitations) | Russell accepted the L4 run for initial feasibility. A100 timing remains open. |
| Did a different checksum mean the examples changed? | [Two Python versions, identical pictures and labels](#what-changed-between-builds) | Check the records and the build settings before deciding whether to accept a replay. |
| Will a 3,000-token page fit? | [Two simulated totals of 3,000 and 4,805](phase1b-fixtures/README.md) | Record answer length and complete sequence length separately. |
| Can we resume review in another browser session? | [A fresh browser session reopened the same local ledger](phase1b-review/README.md) | Keep the original label and verify each proposal separately. |
| Can we start collecting training examples? | [Five sources reviewed, zero cleared](phase1b-readiness/README.md) | Resolve rights, mapping and benchmark gaps before acquisition. |
| Can a small picture fill the entire context? | [One square gave either 1 or 17 tiles](phase1b-parity/README.md) | Choose a resize policy before setting any length filter. |
| Can a cap of four local tiles guarantee a fit? | [The page still exceeded the limit by 195 positions](phase1b-preprocessing/README.md) | Check the whole sequence after applying a documented policy. |
| Does a rejected example use up an attempt? | [A pause on a blank ninth example preserved all 25 attempts](phase1b-pilot/README.md) | Keep attempts, measured lengths and stored records separate. |
| Could 1,200 accepted images still leave out two kinds of formulas? | [All 266 training formulas were sums](colab-2026-12-29/README.md#07--four-layouts-one-formula-family) | Count families within each task and split. |
| Did the L4 crash before any updates? | [Three loss records and a stop event](colab-2026-12-29/README.md#08--three-updates-and-a-fourth-row) | Report the updates and the failed notebook separately. |

Russell chose the research question and budget, operated Colab with the Gemini-powered Colab agent and reviewed the evidence. ChatGPT worked with Russell on the research plan. Codex implemented the evaluator and data pipeline, checked the saved outputs independently and wrote this analysis.

## Phase 0A — Build the measuring instrument first

A *crop* is a rectangle cut from a document page. Giving every model the same rectangle isolates its ability to read the contents. Finding the right rectangle on a full page remains a separate problem.

The dataset's default version had changed, and two English table references failed parsing. Codex pinned OmniDocBench v1.5 and excluded the malformed references before selection. The [manifest](phase0a-50.json) records the IDs, boxes and checksums of **17 text blocks, 17 tables and 16 formulas**. Those 50 inputs went to each of four models, giving **200 predictions**.

| Output | What we score | Direction | Important limit |
| --- | --- | --- | --- |
| Text | Normalized edit distance (NED), character edits divided by the longer string’s length | **Lower** is better | Differences in normalization and extra text matter |
| HTML table | Tree-edit similarity (TEDS), including structure **and** cell contents | **Higher** is better (up to 1) | Only valid canonical table outputs are scored |
| Table structure | TEDS-S, structural similarity without penalizing cell-text mismatches | **Higher** is better (up to 1) | A structurally perfect table can still have wrong numbers |
| Formula | Cleaned-LaTeX NED | **Lower** is better | Different LaTeX can express the same formula |

[Selection method and exclusion counts](../docs/PHASE_0A_EVALUATION.md) · [Evaluator implementation](https://github.com/xqzr2000/Russells_SmolOCR/pull/12) · [Worked scoring example](../notebooks/README.md#one-wrong-cell)

## Phase 0B — Four published models, same 50 crops

Russell ran the published models on a Colab L4 on December 24, 2026. Each used its own [prompt and preprocessing settings](phase0b/audit.json). With only 16 or 17 examples per task, the results describe these crops. A claim about general model quality would need a larger sample.

### Original saved outputs — independently reproduced

| External model | Text NED ↓ | Tables converted | Table TEDS ↑ | Structure TEDS-S ↑ | Formulas scorable | Formula NED ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PaddleOCR-VL-1.6 | 0.0401 | **17/17** | **0.9438** | **0.9978** | 16/16 | **0.2905** |
| PaddleOCR-VL (0.9B) | **0.0376** | **17/17** | 0.7873 | 0.9081 | 16/16 | 0.3717 |
| Qwen3.5-0.8B | 0.0551 | 0/17 | — | — | 16/16 | 0.4408 |
| SmolDocling-256M-preview (crops) | 0.4916 | 0/17 | — | — | 0/16 | — |

On these crops, PaddleOCR-VL had the lowest text error (0.0376). PaddleOCR-VL-1.6 had the highest table similarity (0.9438) and lowest formula string error (0.2905). SmolDocling normally processes full pages, so this crop experiment tests only one use of that model.

A dash means **no valid score**. The means include only scorable outputs. A model with zero converted tables has no table mean. Giving it a numeric zero would hide the difference between a rejected format and a successfully parsed but inaccurate answer.

### The surprising discovery — did two models really fail all their tables?

There were two plausible explanations for the identical 0/17 counts. The models might have produced broken tables, or the parser might have rejected extra text around valid tables. The parser is the code that turns a string into a table. The saved strings let us test the second explanation on CPU while holding the predictions fixed.

- **Qwen** put the HTML inside Markdown code fences. The original reader expected the table first.
- **SmolDocling** used a table notation called OTSL. Sixteen outputs had a closing table tag followed by an end-of-utterance token. One region was incomplete.
- **Codex** wrote [a separate diagnostic](../src/smolocr/eval/phase0b.py) to strip only the recognized outer formatting. The [regression tests](../tests/test_phase0b.py) keep ambiguous cases and malformed tables from quietly passing.

| Separate diagnostic | Tables converted | TEDS on valid tables ↑ | TEDS-S on valid tables ↑ |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | **16/17** | 0.7685 | 0.8732 |
| SmolDocling-256M-preview | **14/17** | 0.7288 | 0.8154 |

SmolDocling's 16 tagged formulas also became scorable after removing complete wrappers. Their cleaned-LaTeX NED was **0.4196**. This measures string similarity. Mathematical equivalence remains unknown.

### Why only 13 tables were comparable

Each column below tracks the same source crop in the two prediction files. Both Paddle models already converted all 17 tables.

![After wrapper removal, Qwen failed on line 34 and SmolDocling failed on 22, 23 and 31. Thirteen columns have two successful conversions.](assets/table-coverage.svg)

**Read down line 25.** Both tables parsed. Their content-sensitive similarity scores were only **0.1750** for Qwen and **0.3250** for SmolDocling. This is why counting conversions alone can mislead. [Per-prediction scores and errors](phase0b/audit.json)

**The four remaining failures.** Qwen put text outside a cell. SmolDocling produced uneven rows, an unfinished table and an invalid cell. The diagnostic left all four as [recorded failures](phase0b/README.md#remaining-table-errors). Because they occurred on different crops, **17 − 1 − 3 = 13** tables were scorable by every model.

### A fairer comparison, with a warning

Taking only those 13 tables gives every model the same set of inputs for the mean TEDS comparison.

| PaddleOCR-VL-1.6 | PaddleOCR-VL | Qwen3.5-0.8B | SmolDocling-256M |
| ---: | ---: | ---: | ---: |
| 0.9537 | 0.7761 | 0.7496 | 0.7120 |

The subset changes the question. Qwen averaged 0.7685 over its 16 valid tables and 0.7496 over the shared 13. The predictions stayed fixed. Changing which tables entered the average changed the answer. Keep the 17-table coverage counts beside this comparison.

### Conditions, reproducibility and limits

| Recorded condition | What we actually know |
| --- | --- |
| Hardware | Colab **NVIDIA L4, 22.03 GiB**. The planned A100-40GB was unavailable. |
| Four saved model passes | PaddleOCR-VL-1.6 **680.34 s**, PaddleOCR-VL **816.71 s**, Qwen3.5 **576.32 s**, SmolDocling **444.75 s** |
| Estimated Colab compute | About **2.612 compute units** including a duplicate Paddle run, before idle time and setup. Final billing is unknown. |
| Paid Modal H100 | **USD 0 of the USD 350 planned envelope** |
| Independent review | Codex replayed all **200 saved predictions**. Reports matched. The [notebook hashes](phase0b/notebooks.sha256) preserve the record. |
| Known deviations | Planned A100 unavailable, different Transformers versions, a protobuf validation workaround and a duplicate Paddle run |
| Still open | A100 and H100 performance, matched full-page scoring, rendered formula comparison and SmolOCR training |

**Read the original notebooks without running them.** Their saved settings can trigger downloads and GPU work. Raw prediction archives, pages and annotation files remain outside GitHub because of evidence-size and source-rights constraints. The review script requires those original external archives for a full replay.

## Phase 1A · Can another machine rebuild the same examples?

On December 25, Russell ran the [five-ticket exercise](../notebooks/README.md#following-one-ticket-through-the-data-pipeline) on Colab CPU. Three examples passed. The pipeline rejected a blank label and a duplicate picture. Reversing the input order reproduced identical files. Yet the Colab checksum differed from the earlier local one.

### What changed between builds

A checksum is a fingerprint of the bytes in a file. It flags a change without telling us which part changed. Codex rebuilt the examples under both Python versions and compared the results at three levels.

| Check | Python 3.12.14 | Python 3.13.18 |
| --- | ---: | ---: |
| Shard files, including metadata | 41,536 bytes | 41,540 bytes |
| Artifact hashes matching the corresponding saved baseline | 12/12 | 12/12 |
| Local test suite | 125 passed, 1 optional skip | 125 passed, 1 optional skip |

Each local image archive matched its counterpart across builds, and all three rows matched except for the build ID. That ID includes the Python version. Storing the new ID added two bytes to each compressed metadata file. The [independent review](phase1a/README.md) explains how Codex reproduced both checksums and what the original ZIP contained.

**Decision.** Use a matching environment to reproduce exact bytes. When checking portability, compare the records themselves and investigate any remaining difference. This check covers a small synthetic example. The right to use real documents and the risk of overlap with the evaluation set remain unresolved.

## Phase 1B · When one pixel costs 514 positions

Codex ran [eight fictional examples](phase1b-fixtures/measurements.jsonl) on CPU. We kept the answer `AB` and height of 512 pixels fixed. At 512 pixels wide the simulated sequence used **265 positions**. At 513 pixels it needed **779**. Doubling the original width to 1,024 still gave **779**. Crossing the first tile boundary added a second local tile and an overview, each costing 257 positions.

On the same seven-tile page, a simulated 3,000-position **total** fit. A 3,000-position **answer** took the total to **4,805**, exceeding the limit by **709**. We preserved the full count. A blank label was rejected separately. Two runs produced identical files.

**Decision.** Keep both lengths in each record. The [cost estimate](../docs/training-cost.md) uses a combined length. The longer answer is a deliberate stress test. The [next CPU check](phase1b-parity/README.md) replaces the byte count with token IDs. Real distributions remain unknown.

[Work through the numbers](../notebooks/README.md#what-does-3000-count) · [Implementation](../src/smolocr/measurement.py) · [Tests](../tests/test_measurement.py)

## Phase 1B · Can we correct a label and still audit it?

The first table said **34 pens** in the picture and **35** in the label. Codex ran an automated [browser exercise](phase1b-review/README.md) with 20 fictional cards. A touch-sized Chromium window saved judgments to SQLite. A fresh desktop session reopened the same history, proposed 34 and confirmed the change in a separate view. The original stayed at 35. The proposal stayed quarantined.

We checked both the screen and the database. An early button looked ready but saved nothing. After fixing the callback, the browser test checked the event count after every original decision. **26 logged actions covered 20 unique cards**, including two blind repeats. The clicks were scripted. They tell us nothing about human agreement or the quality of a real dataset.

[Why keep a wrong answer?](../notebooks/README.md#why-keep-a-wrong-answer) · [App](../marimo/01_labeling.py) · [Backend tests](../tests/test_review.py)

## Phase 1B · What does a dataset license cover?

Suppose we want a picture of a table and the HTML describing its cells. Who can authorize both? [IBM's PubTabNet license](https://github.com/ibm-aur-nlp/PubTabNet/blob/8ffde9024bd331f5a61c3c549fdf30dd3c3e43a5/LICENSE.md) covers the annotations and directs us to the original articles for image rights. Its linked archive also lists a different license for the data. Codex checked the public terms and metadata for all five intended sources. **All five remain on hold.** The [ledger](../docs/DATA_SOURCE_LEDGER.md) lists the evidence needed to change each decision.

We also checked whether our original exam was protected. All 48 page hashes behind the 50 frozen crops matched the published listing of 1,355 pages. This checks the references we already had. The remaining 1,307 pages and the relationships between documents still need coverage.

**A test of the review queue exposed a second risk.** With 142 fictional fingerprints deliberately set equal, our code found 10,011 pairs and saved details for 10,000. The count told us 11 were missing. We need all of them available for review before claiming the training set is clear.

[Read the evidence](phase1b-readiness/README.md) · [Work through the comparison](../notebooks/README.md#could-the-model-have-seen-the-answer-before) · [CPU probe](../scripts/probe_review_pairs.py) · [Tests](../tests/test_source_readiness.py)

## Phase 1B · Why did 25 attempts produce 23 lengths and 22 records?

Codex ran a fictional CPU rehearsal. A blank label and malformed HTML failed before counting. A duplicate image passed the length check, then failed screening. A 4,805-position page exceeded the simulated limit and stayed intact for analysis. Dropping it would have hidden the only overflow.

We paused a second run just after the blank label. After resuming, **32 files matched** the uninterrupted run, including the four shard files. The complete pair log also survived. The 66 similarity candidates still need judgment. No real sources entered either run.

[Reproduce the run](phase1b-pilot/README.md) · [Count the attempts](../notebooks/README.md#which-examples-count) · [CPU safeguards](../src/smolocr/pilot/runner.py) · [Tests](../tests/test_pilot.py)

## Phase 1B · Can the image overflow before the first word?

**Yes, under one combination of settings.** Codex passed the same fictional 512 × 512 square through two settings of the pinned nanoVLM image processor. The function default kept one tile. Enabling the configuration's resize-to-maximum flag produced a 2,048 square with 16 local tiles and one overview. With our proposed 256 placeholders plus a tag per tile, that consumes **4,369 positions**. The limit is 4,096. nanoVLM's own 64-placeholder setting uses 1,105.

The [CPU check](phase1b-parity/README.md) verified both output shapes using numbered synthetic patches. It also found that the base SmolLM2 tokenizer split the image markers into pieces. All 66 became single IDs after registration. The old 3,000-letter answer took only **375 tokens**. A new answer constructed to have 3,000 tokens needed 4,804 total positions on seven tiles under explicit start and end rules. The pinned collator dropped the entire example.

Russell and ChatGPT then [chose a common input contract](../docs/PHASE_1B_PREPROCESSING_CONTRACT.md) for resizing, pixel normalization, merge size and answer boundaries. The [observations](phase1b-parity/diagnostic.json) cover fictional inputs and individual components. Pretrained image vectors, the final training sequence and real overflow rates remain unverified.

[Work through the square](../notebooks/README.md#how-can-one-square-become-17-tiles) · [Implementation](../scripts/check_phase1b.py) · [Tests](../tests/test_phase1b_parity.py)

## Phase 1B · How much space did four local tiles save?

Codex kept the same fictional portrait page and 3,000 answer tokens across three CPU checks. Six local tiles plus an overview took **4,805 positions** including the text. Limiting the page to four local tiles saved **514** positions. The resulting **4,291** still exceeded the limit. A separate two-tile setting fit at **3,777**, but reduced the page from 1,024 × 1,536 to 512 × 768. We have yet to measure whether small characters remain legible.

The new policy kept a 512 square at one tile. All 56 tiles across 16 attempts matched the pinned processor's normalization within 0.000001. The [loss test](../tests/test_preprocessing_sequence.py) checked the first answer token, every following token and the end marker with padding on either side. Exactly 4,096 positions fit. At 4,097 we retained the full diagnostic and rejected the example before batching.

**Keep four as a fixture setting.** The code never changes the image in response to answer length. Real filtering rules need evidence about both fit and legibility. These checks used generated pictures, the base tokenizer and synthetic tensors. They establish no OCR accuracy or source clearance.

[Results and reproduction](phase1b-preprocessing/README.md) · [CPU modules](../src/smolocr/preprocessing/) · [Image tests](../tests/test_preprocessing.py) · [Follow one prediction](../notebooks/README.md#which-position-predicts-the-first-answer-token)

## Phase 1B · Can we ask for text without supplying an answer?

Codex built the joined random-weight CPU path and ran the first four stand-in checks: splitting a fictional image into two local tiles added 514 positions (one tag and 256 vectors per tile), and both prompts ended cleanly at the task prefix. Antigravity fixed a padding-side test fixture and one Ruff `B023` warning in `tests/test_connection.py` and verified all nine CPU checks with tiny random weights (`torch 2.16.0+cpu`, `transformers 5.27.1`).

Changing image color shifted next-token scores by **0.3127** and swapping two local tiles shifted them by **0.0016**. In both `fp32` and `bf16`, gradients updated only the adapter and present tag rows while every original vision and decoder weight stayed bitwise identical, prompt-only generation scored only the final position over the 49,152 base tokens, and reloading the adapter/tag checkpoint reproduced identical scores. Full `pytest` (246 passed, 19 expected offline/optional skips) and Ruff passed. This earlier check used random weights. The [December 29 review](colab-2026-12-29/README.md) covers the real tokenizer and the first L4 run with pretrained weights.

[Results and reproduction](phase1b-connection/README.md) · [Connection module](../src/smolocr/model/connection.py) · [Connection tests](../tests/test_connection.py) · [How input-only tags work](../notebooks/README.md#why-can-a-model-read-a-tile-tag-but-never-write-one)

## December 29 · What did the summaries miss?

**The clean run hid a bug.** The Colab generator accepted 1,200 images. It produced 401 text examples, 401 tables and 398 formulas. Those counts looked balanced. Then we checked the [formula preview](colab-2026-12-29/pack-a/contact_formula.png). Every picture showed a sum. The same counter chose both the task and its template, so **all 266 training formulas** were sums. After [the fix](../src/smolocr/data/procedural.py), a local CPU run produced **89 linear equations, 89 fractions and 88 sums**. The overall totals stayed the same.

**The failed run preserved useful evidence.** The L4 summary showed no losses and zero peak memory. The [saved log](colab-2026-12-29/pack-b-v2/smoke_metrics.jsonl) showed three updates and **5.94 GiB** peak reserved memory. The fourth row said why the run stopped. The summary code tried to read a loss from that row and crashed.

One genuine preprocessing failure remained. The [CPU repair](../docs/STEP2_PREFLIGHT_REVIEW.md) brought the check from 16/17 to 17/17. It also left an important question open. The L4 run used a different input at each step and one incorrect label. Can SmolOCR produce an answer when we give it only a picture and a task?

[Inspect all three runs](colab-2026-12-29/README.md) · [Find both bugs by hand](../notebooks/README.md#8-what-did-the-summary-leave-out)

## Where the evidence lives

| Item | Purpose |
| --- | --- |
| [Phase 0A method and CPU commands](../docs/PHASE_0A_EVALUATION.md) | Manifest selection, ground-truth conversion and evaluation semantics |
| [Pinned 50-crop manifest](phase0a-50.json) | Immutable IDs, hashes and crop metadata |
| [Phase 0B independent review](phase0b/README.md) | Model revisions, timings, detailed failures, verification and replay commands |
| [Phase 0B machine-readable audit](phase0b/audit.json) | Original reports and separated diagnostic findings |
| [Phase 1A replay](phase1a/README.md) | Original ZIP, two CPU repeats, digest explanation and reproduction commands |
| [Phase 1B simulation](phase1b-fixtures/README.md) | Counts by component, CPU resources, replay commands and limits on interpretation |
| [Phase 1B review app](phase1b-review/README.md) | Mobile and desktop screenshots, audit checks and browser commands |
| [Phase 1B source review](phase1b-readiness/README.md) | Published hashes, mapping gaps, full benchmark exclusion plan and fictional comparison costs |
| [Phase 1B CPU components](phase1b-parity/README.md) | Pinned hashes, token IDs, tensor checksums, synthetic projector shapes and collator limits |
| [Phase 1B input contract](phase1b-preprocessing/README.md) | Per-task cap comparisons, tile hashes, full answer counts, rejection reasons and next-token controls |
| [Phase 1B CPU model connection](phase1b-connection/README.md) | Random-weight CPU forward/backward, tag isolation, visual sensitivity, prompt-only generation and checkpoint reload checks |
| [Phase 1B guarded rehearsal](phase1b-pilot/README.md) | Fictional attempts, percentiles, CPU limits, resume receipts and full pair log |
| [Executed Colab notebooks](../notebooks/README.md#original-executed-colab-notebooks) | Original CPU and L4 records for inspection only |
| [December 29 Colab evidence](colab-2026-12-29/README.md) | Reviewed copies of notebooks 06–08, source hashes, CPU replay, Pack A, Pack B v2 and the independent checks |
| [Learning log](../docs/learning-log.md) | What changed, what went wrong and what we learned |
| [Phase 0–2 plan](../docs/PHASE_0_2_PREPARATION_PLAN.md) | Future gates; planned activities are not results |

## What comes next

The revised generator needs an independent Colab CPU replay at the merged revision. The scoring workflow also needs a GitHub Actions check. The [proposed next model check](../docs/STEP2_PREFLIGHT_REVIEW.md#proposed-next-colab-check) asks for one answer from a generated training image with no reference text in the prompt. The 200 held-out examples stay sealed. The [five real sources](phase1b-readiness/README.md) still need clearance.
