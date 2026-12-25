# SmolOCR — Results and discoveries

[Start with the project](../README.md) · [Learn the concepts](../notebooks/README.md) · [Full Phase 0A method](../docs/PHASE_0A_EVALUATION.md) · [Independent Phase 0B audit](phase0b/README.md)

> **What has been measured:** A CPU evaluation harness and four **external** OCR model baselines, not the accuracy of a trained SmolOCR model. Russell ran the models on Colab **L4** on December 24, 2026; Codex independently replayed the saved predictions on CPU. The initial 50-crop feasibility gate is accepted with limitations. A100 performance, larger-sample accuracy, and the future H100 economic gate are unmeasured.

## The questions we asked

1. **Can we measure OCR consistently?** The same crop and ground-truth reference must lead to the same score, regardless of the model that generated the prediction.
2. **What can published models already do?** We need realistic comparison points **before** training our own model.
3. **When the evaluator reports failure, did the model actually fail?** A poorly handled output format can make a useful prediction unscorable.

## Phase 0A — Build the measuring instrument first

**Problem.** Text, tables and formulas cannot be compared with one naive string-matching rule. A table can preserve its rows and columns while misspelling a value. Two LaTeX strings may differ even when the formulas are mathematically equivalent.

**What we built.** Codex pinned OmniDocBench v1.5, created a deterministic sample manifest, implemented crop checks and format converters, and added CPU tests. The fixed feasibility subset has **50 element crops from 48 pages**: **17 text blocks**, **17 tables** and **16 formulas**. The pinned manifest prevents models from being tested on subtly different inputs.

| Output | What we score | Direction | Important limit |
| --- | --- | --- | --- |
| Text | Normalized edit distance (NED), how many character edits are needed relative to reference | **Lower** is better | Differences in normalization and extra text matter |
| HTML table | Tree-edit similarity (TEDS), including structure **and** cell contents | **Higher** is better (up to 1) | Only valid canonical table outputs are scored |
| Table structure | TEDS-S, structural similarity without penalizing cell-text mismatches | **Higher** is better (up to 1) | A structurally perfect table can still have wrong numbers |
| Formula | Cleaned-LaTeX NED | **Lower** is better | This is **not** mathematical equivalence or CDM |

**Evidence.** The initial Phase 0A check reported **58 passed, 1 skipped** (optional Torch connector); the final locked Phase 0B review reported **79 passing tests** and one optional Torch skip. The fixed manifest and source revisions are in [the Phase 0A method](../docs/PHASE_0A_EVALUATION.md); [PR #12](https://github.com/xqzr2000/Russells_SmolOCR/pull/12) contains the implementation.

**Lesson.** Make the measurement process reproducible before interpreting model performance. A successful fixture test validates the scoring code on known cases; it is not evidence that any model can read documents.

## Phase 0B — Four published models, same 50 crops

The models saw the same IDs, but used their own documented prompt and preprocessing conventions. **These are feasibility numbers, not population estimates or a ranking of the models in general.**

### Original saved outputs — independently reproduced

| External model | Text NED ↓ | Tables converted | Table TEDS ↑ | Structure TEDS-S ↑ | Formulas scorable | Formula NED ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PaddleOCR-VL-1.6 | 0.0401 | **17/17** | **0.9438** | **0.9978** | 16/16 | **0.2905** |
| PaddleOCR-VL (0.9B) | **0.0376** | **17/17** | 0.7873 | 0.9081 | 16/16 | 0.3717 |
| Qwen3.5-0.8B | 0.0551 | 0/17 | — | — | 16/16 | 0.4408 |
| SmolDocling-256M-preview (crops) | 0.4916 | 0/17 | — | — | 0/16 | — |

**How to read this table:** a dash means the evaluator had **no valid score**, not that it measured zero accuracy. TEDS and formula means are calculated only on scorable outputs. A lower text NED is better, unlike TEDS. SmolDocling's element-crop mode is not necessarily representative of its intended full-page workflow.

### The surprising discovery — did two models really fail all their tables?

Both Qwen and SmolDocling appeared to convert **0/17** tables. Inspecting the raw emissions revealed that many contained valid structures **inside additional wrappers**:

- **Qwen** enclosed its HTML tables in Markdown code fences, which the original parser rejected at the first character.
- **SmolDocling** emitted OTSL table regions with trailing special tokens and formulas wrapped in tags.
- Codex wrote an **opt-in, strictly bounded diagnostic** that removed only well-formed *outer* wrappers. The original evaluator and recorded results were **not changed**.

| Diagnostic, not original baseline | Tables converted | TEDS on valid tables ↑ | TEDS-S on valid tables ↑ |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | **16/17** | 0.7685 | 0.8732 |
| SmolDocling-256M-preview | **14/17** | 0.7288 | 0.8154 |

SmolDocling's 16 tagged formulas also became scorable after strict wrapper removal, with cleaned-LaTeX **NED 0.4196**. That does not establish mathematical correctness.

**Four tables still failed.** One Qwen output placed text directly in a table row instead of cells; SmolDocling produced ragged rows, an incomplete region and invalid OTSL cell content in three others. We did **not** invent missing cells or repair broken tables to improve scores.

**Lesson.** Separate **valid output coverage** from **content accuracy**. Removing a fence can reveal a meaningful output, but converting an output does not guarantee it is correct: some successfully converted tables still had very low TEDS. The [audit](phase0b/README.md#remaining-table-errors) preserves each failure.

### A fairer comparison, with a warning

On the **13 tables scorable by all four models after diagnostic cleanup**, mean TEDS was:

| PaddleOCR-VL-1.6 | PaddleOCR-VL | Qwen3.5-0.8B | SmolDocling-256M |
| ---: | ---: | ---: | ---: |
| 0.9537 | 0.7761 | 0.7496 | 0.7120 |

This comparison uses the same 13 samples, **but excludes all failures by construction**; it must be shown alongside the full conversion counts. We cannot generalize from just 13 or 17 tables.

### Conditions, reproducibility and limits

| Recorded condition | What we actually know |
| --- | --- |
| Hardware | NVIDIA Colab **L4, 22.03 GiB**; planned A100-40GB was unavailable |
| Four saved model passes | PaddleOCR-VL-1.6 **680.34 s**; PaddleOCR-VL **816.71 s**; Qwen3.5 **576.32 s**; SmolDocling **444.75 s** |
| Estimated Colab compute | About **2.612 CU** including a duplicate Paddle run, **before** idle/setup; final billing unknown |
| Paid Modal H100 | **USD 0 of the USD 350 planned envelope** |
| Independent review | All **200 saved predictions** replayed; original reports matched; original notebooks retained with hashes |
| Known deviations | L4 rather than A100; different Transformers versions; a protobuf validation workaround; a duplicate Paddle run |
| What was **not** done | A100/H100 benchmarks, formal statistical confidence intervals, full-page matched scoring, CDM mathematical equivalence, any SmolOCR training |

The original notebooks contain live download/GPU settings; **read, do not Run all**. Raw prediction archives, pages and annotation files remain outside GitHub because of evidence-size and source-rights constraints. The review script requires those original external archives for a full replay.

## Phase 1A · Can another machine rebuild the same examples?

Russell replayed five fictional tickets on Colab CPU. Three passed, one was blank and one duplicated another picture. Codex independently ran the fixture with Python 3.12.14 and 3.13.18. Each matched its own manifest and all 12 artifact hashes. Across versions the image archives and labels agreed. The changed build ID explains the four extra bytes in the Parquet metadata. [Read the replay review](phase1a/README.md).

## Where the evidence lives

| Item | Purpose |
| --- | --- |
| [Phase 0A method and CPU commands](../docs/PHASE_0A_EVALUATION.md) | Manifest selection, ground-truth conversion and evaluation semantics |
| [Pinned 50-crop manifest](phase0a-50.json) | Immutable IDs, hashes and crop metadata |
| [Phase 0B independent review](phase0b/README.md) | Model revisions, timings, detailed failures, verification and replay commands |
| [Phase 0B machine-readable audit](phase0b/audit.json) | Original reports and separated diagnostic findings |
| [Phase 1A replay](phase1a/README.md) | Original ZIP, two CPU repeats, digest explanation and reproduction commands |
| [Executed Colab notebooks](../notebooks/README.md#original-executed-colab-notebooks) | Original CPU and L4 records; do not re-execute casually |
| [Learning log](../docs/learning-log.md) | What changed, what went wrong and what we learned |
| [Phase 0–2 plan](../docs/PHASE_0_2_PREPARATION_PLAN.md) | Future gates; planned activities are not results |

## What comes next

Phase 1B needs licensed source revisions, a full benchmark exclusion review and measured token and tile distributions from an approved pilot. Phase 2 will address full model wiring and bounded training smoke tests. An H100 probe still requires a separate decision.

**Our guiding practice:** keep predictions separate from measured observations, diagnostics separate from original scores, and claims proportional to the evidence.
