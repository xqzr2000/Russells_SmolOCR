# SmolOCR Phase 0B · Independent CPU review

**All four saved reports reproduced exactly.** Both Pass A table results of 0/17 primarily reflect output formatting. Removing only complete wrappers made 30 of 34 tables scorable. Four predictions still violate the table grammar. The original scores remain the record of the Colab runs.

**Decision.** Russell ran the [Colab agent’s notebooks](../../notebooks/README.md#original-executed-colab-notebooks) on December 24, 2026. Codex checked the exports and implemented [an opt-in diagnostic](../../src/smolocr/eval/phase0b.py) with [regression tests](../../tests/test_phase0b.py). The default evaluator is unchanged. Russell accepted the L4 results for initial feasibility. Future comparisons need an explicit decision on wrapper handling.

## Original scores reproduced from raw predictions

Each model received the same 17 text, 17 table and 16 formula crops. Lower normalized edit distance (NED) is better. Higher TEDS and structure-only TEDS-S are better. A dash means no valid samples. The evaluator averages valid scores and records failures separately. Formula NED uses **cleaned LaTeX**. CDM was never computed.

| Model | Text NED | Tables converted | TEDS | TEDS-S | Formulas valid | Formula NED |
|---|---:|---:|---:|---:|---:|---:|
| PaddleOCR-VL-1.6 | 0.0401 | 17/17 | 0.9438 | 0.9978 | 16/16 | 0.2905 |
| PaddleOCR-VL | 0.0376 | 17/17 | 0.7873 | 0.9081 | 16/16 | 0.3717 |
| Qwen3.5-0.8B | 0.0551 | 0/17 | — | — | 16/16 | 0.4408 |
| SmolDocling-256M-preview, crops | 0.4916 | 0/17 | — | — | 0/16 | — |

All models had 17/17 scorable text strings. SmolDocling text includes mixed prose, OCR tags, formula tags and repetition. Its text NED measures the entire emitted string. This review leaves text unchanged.

## Diagnostic replay with strict wrapper removal

| Pass A model | Tables converted | TEDS | TEDS-S | Formula result |
|---|---:|---:|---:|---|
| Qwen3.5-0.8B | 16/17 | 0.7685 | 0.8732 | Unchanged |
| SmolDocling-256M-preview | 14/17 | 0.7288 | 0.8154 | 16/16 scorable, NED 0.4196 |

- **Qwen** returned all 17 HTML tables inside Markdown HTML fences. The pinned format detector checks the opening characters and rejected every fence. Removing one complete outer fence exposed the HTML.
- **SmolDocling** used `skip_special_tokens=False`. Sixteen outputs contained a closed `<otsl>` region followed by `<end_of_utterance>`. The converter already accepts location tags but requires an isolated region ending at `</otsl>`. Removing the trailing token on those 16 exposed two additional errors. The seventeenth region was incomplete.
- **Formulas** all had one complete `<formula>` wrapper, a full-crop location quartet and a trailing utterance token. The evaluator rejects tagged formula input. Extracting the nonempty inner string preserved math symbols and made all 16 scorable. This tests formatting and character similarity. It does not establish mathematical equivalence.

### Remaining table errors

Line numbers are one-based in each model's `raw_predictions.jsonl`. Full IDs, errors and scores appear in [audit.json](audit.json).

| Model | Line | Evidence |
|---|---:|---|
| Qwen | 34 | Boston Globe #482 has text directly inside `<tr>` without cell tags. |
| SmolDocling | 22 | SciHub #11 has a 15-column first row and a 14-column second row, followed by extensive repetition. |
| SmolDocling | 23 | LEP slide #1 ends in repeated glyphs without `</otsl>`. A token-limit stop is possible. No finish reason was saved. |
| SmolDocling | 31 | Colony table #23 contains `<fcel><ecel>`. The first marker requires nonempty content. |

Keep these as failures. Do not invent cells, pad rows, close incomplete regions or extract an arbitrary table from a page. The synthetic tests cover these failures, extra prose, multiple regions and malformed wrappers.

**Same-table comparison.** On the 13 tables scorable by all four after cleanup, TEDS was 0.9537 for PaddleOCR-VL-1.6, 0.7761 for PaddleOCR-VL, 0.7496 for Qwen and 0.7120 for SmolDocling. This subset excludes failures by construction. Report it alongside coverage. For example, both Pass A outputs on line 25 converted but achieved TEDS of only 0.1750 and 0.3250 respectively.

## Separate five-page probe

The LEP slide whose crop failed on line 23 produced one convertible table in full-page mode. Assuming a 0–500 coordinate scale, its predicted box overlaps the manifest box at IoU 0.9701. That is one useful lead for testing input mode. The three formula pages contained 0, 1 and 7 tagged formula regions. Before scoring pages, map locations to source pixels, match regions one-to-one by page, type and a predefined overlap rule, and record missing or ambiguous matches. No page output was substituted for a crop.

## Colab execution

Both passes used Python 3.13.18, PyTorch 2.14.1+cu130 and CUDA 13.0. Times cover model loading and inference as recorded. See [audit.json](audit.json) for full model revisions, prompts, decoding settings and component times.

| Model | Pass | Revision | Elapsed seconds | Peak allocated GiB | Peak reserved GiB |
|---|---|---|---:|---:|---:|
| PaddleOCR-VL-1.6 | B | `806a2faf97cd` | 680.34 | 2.25 | 21.54 |
| PaddleOCR-VL | B | `967022274027` | 816.71 | 2.56 | 21.16 |
| Qwen3.5-0.8B | A | `2fc06364715b` | 576.32 | 2.02 | 2.27 |
| SmolDocling-256M-preview, crops | A | `015d2764e705` | 444.75 | 2.13 | 2.22 |

The separate page probe took 1.58 seconds to load and 90.41 seconds for inference. Peak allocated memory was 1.02 GiB.

### Reading the original notebook records

- **CPU data check.** The [CPU export](../../notebooks/phase0b/01_SmolOCR_Phase0B1_DataCheck_CPU.ipynb) reports 67.50 MiB for 48 verified images. The running kernel needed the checkout’s `src` directory on `sys.path` after the editable install. The crop loop explicitly checked RGB mode. [Pass A](../../notebooks/phase0b/02_SmolOCR_Phase0B2_Baselines_L4_PassA.ipynb) documents the import issue and refreshes the path.
- **Hardware.** The L4 snapshots show 235.68 GiB total disk, with 235.57 GiB free for Pass A and 235.41 GiB for Pass B. The later handoff reports 53.0 GB host RAM. The saved hardware snapshots omit that figure, so it remains unverified.
- **Warnings.** Qwen logged the `torch_dtype` deprecation and slower fallback kernels because `causal_conv1d` and `flash-linear-attention` were missing. Paddle logged the dtype deprecation and `smart_resize: height=26 < factor=28, reset height=factor`. The processor adjusted a short input. The logs do not isolate any effect on accuracy.
- **Duplicate run.** In the [Pass B JSON](../../notebooks/phase0b/02_SmolOCR_Phase0B2_Baselines_L4_PassB.ipynb), zero-based cell 13 (execution 14) bypassed protobuf validation and directly called PaddleOCR-VL. Cell 14 (execution 15) ran the same model through the normal gate. The separate PaddleOCR-VL-1.6 run follows.
- **Why some cost fields are empty.** Pass A recorded no CU/hour rate. Its two `estimated_cu` values remain `null` in the original [audit](audit.json). Pass B recorded 2.73 CU/hour and estimates of 0.6193 and 0.5159 CU. The combined estimate below applies the operator’s rate retrospectively. Missing estimates never count as zero.

## Evidence and limitations

- Verified 7/7 CPU and 19/19 combined ZIP entries against their respective SHA-256 lists. The combined archive includes one Pass A and two Pass B environment snapshots. All three executed notebooks were read without execution or edits.
- The CPU log records 60 tests passed in 6.37 seconds. All 50 saved crop dimensions and boxes and 48 recorded page hashes agree with the pinned manifest. Source page bytes were outside this review. Only the approved 65,539,013-byte annotation JSON was fetched from the dataset.
- Rebuilt the 50 references with `load_feasibility` and ran the pinned `evaluate` on all 200 raw records. Each entire report matched, including raw strings, formats, errors, HTML where present and individual scores. Both combined summaries and all four run metadata summaries agreed. This verifies scoring independently of GPU generation.
- Both passes ran on **Colab NVIDIA L4, 22.03 GiB**. Pass A's stage label says A100 in error. The planned A100-40GB was unavailable per the operator. These timings cannot establish A100 or H100 performance. Both passes used greedy decoding with a 2,048-token cap. Pass A used Transformers 5.24.1 with Qwen slow-path warnings. Pass B used 4.57.6. Its manual retry disabled protobuf runtime version validation (reported gencode 7.36.1 and runtime 6.33.6) and invoked PaddleOCR-VL outside the normal gate. Pin compatible packages before repeating that run.
- Pass B executed PaddleOCR-VL twice. The notebook prints identical summaries. Only the later 816.71-second run survives as raw artifacts, so prediction identity across runs cannot be verified. Reserved memory includes allocator caching. Measure headroom before increasing batch size.
- At the operator's 2.73 CU/hour, the four saved runs plus probe took 2,610.11 seconds, about 1.979 CU. Including the earlier 834.79-second run gives about 2.612 CU before setup and idle time. These are estimates. The operator reports runtime release after export. The notebooks have shutdown disabled at export. **Modal H100 spend is reported as USD 0 of USD 350.** This CPU review launched no GPU or Modal job.

## Reproduction

The Colab runs used [2259a75653cf73296e7581aac14e358dea38dcb9](https://github.com/xqzr2000/Russells_SmolOCR/tree/2259a75653cf73296e7581aac14e358dea38dcb9). Codex first replayed with Python 3.12.14, docling-core 2.110.0, apted 1.1.0, lxml 6.2.1 and Pillow 13.0.0. Repeating with this repository’s lockfile (docling-core 2.109.0 and apted 1.0.3) gave the same results. The locked CPU suite passed 79 tests with one optional Torch module skipped. Ruff excludes the immutable notebook exports to preserve their bytes.

Run from the root of the checkout containing [check_phase0b.py](../../scripts/check_phase0b.py). The replay reads local files without contacting Colab, Modal or the dataset service. It requires the operator’s original zipped folders from `MyDrive/smolocr_runs/` and the approved annotation file. Set `EVIDENCE` to their local directory. Predictions, annotations and images remain outside Git. The script checks each archive against the committed [CPU](phase0b_20261224T084134Z.sha256) and [combined](phase0b_20261224T090641Z.sha256) manifests before comparing complete reports and summaries.

```bash
uv sync --locked --group dev
uv run --locked pytest -q -rs
uv run --locked ruff check .
sha256sum -c results/phase0b/notebooks.sha256
uv run --locked python scripts/check_phase0b.py \
  "$EVIDENCE/phase0b_20261224T084134Z.zip" \
  "$EVIDENCE/phase0b_20261224T090641Z.zip" \
  "$EVIDENCE/OmniDocBench.json" > replay-output.json
cmp results/phase0b/audit.json replay-output.json
```

- Dataset revision `91fe284bbfacfa687959ae3eb00846ca852aa907`
- Annotation SHA-256 `90a4cf4628321cf53191bd20e0109b5935032feedc8c6e502a3fa46a9181a51c`
- Manifest SHA-256 `d56752e4f1c47742ae9994d8daf4250da9f7d2a070a95143bfe89092eda708ad`
