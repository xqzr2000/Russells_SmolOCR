# OCR tools, data and prior work

A survey of OCR and document-parsing tools, training data, benchmarks and work on checking OCR output, gathered for SmolOCR's main build and for its [verifier plan](verification-plan.md).

**As of:** December 11, 2026. Every link was opened on that day. Model and dataset sizes and licences come from their own cards or papers, and scores are the authors' own unless noted.

Money is written as "USD 2", not with a dollar sign, as in the other docs.

The closest prior work to the SmolOCR verifier is DOCR-Inspector, a 7B model that judges an element crop plus its parsed output (December 2025). The verifier plan still adds something real: it covers charts, it is about 3× smaller, and it checks PaddleOCR specifically. For the main build, LightOnOCR-2-1B is the best reference, because its design is almost the same as SmolOCR's: a pretrained vision encoder, a random-init MLP projector with a 2×2 merge, and a small pretrained decoder.

Items already in the [README](../README.md) plan (olmOCR-mix-1025, PubTabNet, UniMER-1M, TEDS, OmniDocBench crops) are only mentioned where something new turned up.

## What to read first

1. [DOCR-Inspector paper](https://arxiv.org/html/2512.10619v1): the verifier's nearest neighbour. Same input (crop plus parsed output), a Good/Bad verdict plus error types, synthetic error injection, and an 882-case human-labelled test set. Read its error taxonomy and data recipe before writing `corrupt.py`.
2. [LightOnOCR-2 paper](https://arxiv.org/html/2601.14251): a 1B model built the way SmolOCR is planned. Its data clean-up list (loop filtering, blank pages, end token, deduplication) is cheap to copy into Phase 1.
3. [olmOCR 2 paper](https://arxiv.org/html/2510.19817v1): scores OCR with binary unit tests (table cell positions, math rendering, reading order) and builds them for about USD 0.12 a page. A ready template for the verifier's rules layer.
4. [SynthChartNet](https://huggingface.co/datasets/docling-project/SynthChartNet) plus the RMS metric in the [DePlot paper](https://arxiv.org/pdf/2212.10505): the fastest way to fill the chart gap, with data and a metric.
5. [Do VLMs Read or Rewrite?](https://arxiv.org/pdf/2607.21617): VLM OCR silently corrects typos that are really in the image. The verifier's five labels don't name this failure yet.

## The field at a glance

Open models of 1B or less now lead the main benchmarks, and PaddleOCR-VL-1.6 is still the one to beat.

### Open document VLMs

| Model | Size | Released | Weights licence | Why it matters for SmolOCR |
| --- | --- | --- | --- | --- |
| [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | 0.9B (card also says 1.0B) | May 2026 | Apache 2.0 | The ceiling baseline. 96.33 on OmniDocBench v1.6. The [report](https://arxiv.org/abs/2606.03264) credits mining the previous model's weak regions and RL, not more data. Adds chart and seal recognition |
| [GLM-OCR](https://arxiv.org/html/2603.10910v2) | 0.9B (0.4B CogViT + 0.5B GLM) | paper v2 March 2026 | not confirmed | 94.62 on OmniDocBench v1.5. Its RL rewards are SmolOCR's metrics: edit distance, CDM and TEDS. Uses multi-token prediction for about 50% more speed |
| [LightOnOCR-2-1B](https://arxiv.org/html/2601.14251) | about 1B | January 2026 | Apache 2.0 | Closest design to SmolOCR. 83.2 on olmOCR-Bench, 5.71 pages/s on one H100. Labels distilled from Qwen3-VL-235B |
| [HunyuanOCR](https://huggingface.co/papers/2511.19575) | about 1B | November 2025 | not confirmed | One model for spotting, parsing, extraction and translation; already cited in the README |
| [MinerU2.5](https://arxiv.org/abs/2509.22186v2) | 1.2B | September 2025 | not confirmed | Layout on a downsampled page, then recognition on native-resolution crops: the same crop-first idea as SmolOCR's evaluation |
| [dots.ocr](https://arxiv.org/html/2512.02498v4) | about 2.9B (encoder trained from scratch + Qwen2.5-1.5B) | 2025 | not confirmed | Three-stage data engine: big-teacher labels, a 7B auto-labeller, then 15,000+ human corrections. 79.1 on olmOCR-Bench |
| [DeepSeek-OCR 2](https://arxiv.org/html/2601.20552) | 3B MoE decoder, about 0.5B active | January 2026 | not confirmed | Reorders visual tokens by content before the decoder; 256 to 1,120 tokens a page, against SmolOCR's fixed 256 a tile |
| [Granite-Docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M) | about 0.3B (SigLIP2-base + 165M Granite) | September 2025 | Apache 2.0 | Converts charts to tables, trained on SynthChartNet. Same SigLIP2 family as SmolOCR's encoder. Succeeded by Granite Docling V2 (2B and 500M) |
| [olmOCR-2-7B](https://github.com/allenai/olmocr) | 7B (Qwen2.5-VL-7B) | October 2025 | Apache 2.0 | 82.4 on olmOCR-Bench after RL with unit-test rewards; rewrote about 59% of scrambled words in the FaithC4 test |
| [Chandra 2](https://github.com/datalab-to/chandra) | not stated | March 2026 | modified OpenRAIL-M, commercial limits | 85.8 on olmOCR-Bench, the top open-weight score there; outputs Markdown, HTML and JSON with layout |

### Pipelines and toolkits

| Tool | Licence | Why it matters for SmolOCR |
| --- | --- | --- |
| [PaddleOCR 3.7](https://github.com/PaddlePaddle/PaddleOCR) (PP-StructureV3, PP-Chart2Table, PaddleOCR-VL pipeline) | Apache 2.0 | The tool the verifier checks. Its README says PP-StructureV3 gives finer coordinates than the VL series, which bears on the verifier plan's open question about which pipeline to check. PP-Chart2Table means Paddle does emit chart tables to check |
| [Docling](https://github.com/DS4SD/docling) (IBM) | MIT (code) | Runs Granite-Docling; outputs Markdown, HTML, JSON and DocTags. Reference for the DocTags/OTSL to HTML converter |
| [Marker with Surya 2.5](https://github.com/datalab-to/marker) (Datalab) | code Apache 2.0, weights OpenRAIL-M variant | 83.7 on olmOCR-Bench in its vLLM mode (vendor harness). An optional LLM pass fixes tables, a cheap pattern for a second reader |

### Commercial services

Only Landing AI, Azure and Textract return confidence scores a verifier could be compared against, and none publishes how well those scores predict errors.

| Service | What it returns | Note for the verifier |
| --- | --- | --- |
| [Landing AI ADE, Gen2](https://www.landing.ai/blog/introducing-agentic-document-extraction-gen2) (September 2026) | Blocks, HTML tables with a box per cell; DPT-3 Verity adds a confidence score and a box per word | The commercial version of what the verifier does. DPT-3 Pro labels figures by type (chart, diagram) and keeps generated chart descriptions apart from transcribed text. Priced by output characters |
| [Mistral OCR 3](https://mistral.ai/news/mistral-ocr-3) (December 2025) | Markdown with HTML tables using colspan and rowspan | USD 2 per 1,000 pages, USD 1 in batch; closed weights |
| [Azure Document Intelligence layout v4.0](https://learn.microsoft.com/azure/ai-services/document-intelligence/concept-layout) | Confidence per word, polygons for cells and figures, Markdown with HTML tables | Word confidence only; none documented for cells |
| [Amazon Textract](https://docs.aws.amazon.com/textract/latest/dg/API_Block.html) | A 0 to 100 confidence field on blocks | The docs don't say which block types fill it |
| [Google Document AI Gemini layout parser](https://docs.cloud.google.com/document-ai/docs/layout-parse-chunk) | Layout tree, tables, text descriptions of figures and charts | No confidence or boxes documented |

## How small OCR models were trained on modest compute

The recipe that works at 1B is: distil labels from a big model, clean the targets hard, train at high resolution, then average checkpoints. None of the papers below reports total GPU-hours for its own run.

- **Same design as SmolOCR.** LightOnOCR-2 uses a native-resolution ViT from Mistral-Small-3.1, a random-init 2-layer GELU MLP projector with a 2×2 merge, and a pretrained Qwen3 decoder. That is nearly SmolOCR's projector plan.
- **Big-teacher labels.** LightOnOCR-2 labelled 43M pages with Qwen3-VL-235B; a stronger teacher improved math and cut formatting artifacts. dots.ocr used Qwen2.5-VL-72B, then a 7B student as auto-labeller. olmOCR-mix pages are already VLM-labelled, so SmolOCR inherits this.
- **Clean targets.** LightOnOCR-2 normalized code fences and watermarks, filtered looping outputs, deduplicated, added blank-page targets and required a proper end token. Looping outputs fell from 1.14% to 0.50% after RL.
- **Resolution.** LightOnOCR-2 gained on small text and dense math by raising the longest edge from 1,024 to 1,540 px.
- **Free gains after training.** Averaging the last 5 checkpoints and merging task variants improved LightOnOCR-2 at no training cost. SmolOCR already saves 25%, 50% and 100% Stage 2 checkpoints, so averaging the last few is cheap to try.
- **RL with metric rewards.** GLM-OCR (edit distance, CDM, TEDS), olmOCR 2 and LightOnOCR-2 (unit tests) and PaddleOCR-VL-1.6 all finish with GRPO-style RL. It is outside the USD 350 build, but it follows straight on from the CMU 11-768 GRPO work.
- **Train where the model is weak.** PaddleOCR-VL-1.6 mined its predecessor's error regions instead of adding more data. The 25% and 50% checkpoints could point at weak spots the same way.
- **Small runs are possible.** [nanoVLM](https://github.com/huggingface/nanoVLM)'s 222M model trained in about 6 hours on one H100. Its September 2025 update added image splitting and multi-node training.
- **Running baselines cheaply.** Hugging Face's [open OCR models guide](https://huggingface.co/blog/ocr-open-models) estimates about USD 178 per million pages for olmOCR-2 with vLLM on an H100 at USD 2.69 an hour. The [VLM-OCR recipes post](https://huggingface.co/blog/florentgbelidji/vlm-ocr-recipes-gpu-infra) shows a batch pipeline (extract, describe figures, assemble) at up to 100 pages a minute on one GPU.

## Training data

Two permissive chart datasets now exist, which makes charts affordable for the verifier and, if chosen, a small slice of Stage 2.

| Dataset | What it holds | Size | Licence | Use in SmolOCR |
| --- | --- | --- | --- | --- |
| [SynthChartNet](https://huggingface.co/datasets/docling-project/SynthChartNet) | Line, bar, pie and stacked-bar charts (Matplotlib, Seaborn, Pyecharts) with OTSL table targets | 1.98M, 70 GB | CDLA-Permissive-2.0 | Chart pairs for the verifier, or a chart slice of Stage 2. OTSL already fits the converter |
| [ChartNet](https://huggingface.co/datasets/ibm-granite/ChartNet) `core_permissive` (IBM) | 24 chart types, each with image, plotting code, CSV data and a summary | about 2.5M | CDLA-Permissive-2.0 (other subsets bar commercial use) | The plotting code makes the verifier's re-plot check testable on known answers |
| [PubTables-1M, OTSL version](https://huggingface.co/datasets/ds4sd/PubTables-1M_OTSL) | Tables with OTSL and PubTabNet-style HTML | card is inconsistent (100k to 10M) | listed as "other" | More table styles than PubTabNet; check terms first |
| [FineVision](https://huggingface.co/papers/2510.17269) | 24M samples from 200+ sources, deduplicated and decontaminated against 66 benchmarks | 24M | per subset | A pre-cleaned source of OCR and chart subsets |
| [SynthDoG](https://github.com/clovaai/donut) (Donut) | Synthetic document generator with text ground truth | generator | MIT | A starting point for the text renderer |
| [DOCRcaseBench](https://github.com/ZZZZZQT/DOCR-Inspector) | 882 human-labelled crop and parse cases from 6 models on OmniDocBench, with error types | 882 | CC BY-NC-SA 4.0 | An extra real test set for the verifier. Non-commercial. Its 212k training set is not released yet |
| [OCR-Quality](https://arxiv.org/pdf/2510.21774) | 1,000 pages of Qwen2.5-VL-72B output with a 1 to 4 human quality score | 1,000 | not yet specified | Page-level check of any quality score |
| [FaithC4](https://arxiv.org/pdf/2607.21617) | 1,455 rendered pages with deliberate typos in English, Chinese and Korean | 1,455 | released, licence not checked | Tests whether a model reads or rewrites |

## Benchmarks and metrics

OmniDocBench has no chart annotations and is for non-commercial research only, so the verifier's chart test data has to come from elsewhere.

| Benchmark or metric | What it measures | Note for SmolOCR |
| --- | --- | --- |
| [OmniDocBench](https://github.com/opendatalab/OmniDocBench) v1.5, v1.6, v1.7 | 1,651 pages; text edit distance, TEDS, CDM, plus element-level tasks | v1.6 (April 2026) added 296 harder pages and a 3× faster CDM. PaddleOCR-VL-1.6 reports on v1.6, so for SmolOCR's v1.5 crops use numbers run in this repo |
| [olmOCR-Bench](https://github.com/allenai/olmocr) | 7,000+ binary unit tests on 1,400 documents | Tests ignore harmless formatting differences, as the verifier's "faithful" label must |
| RMS, from [DePlot](https://arxiv.org/pdf/2212.10505) | Chart-to-table F1 over (row, column, value) entries, relative numeric error, also tries the transpose | Agrees with human judgments far better than the older RNSS (r = 0.87 against 0.46). A way to auto-label chart errors |
| SCRM, from ChartX ([scorer repo](https://github.com/graph2table/graph2table-chartx-evaluation)) | AP at strict, slight and high tolerance | Tolerance tiers fit "wrong value" versus rounding |
| [ChartArena](https://huggingface.co/papers/2606.01348) (June 2026) | 2,400 charts in 8 families, digital, printed and hand-drawn; any output format scored as triples | Radar and hand-drawn charts are hardest. A real chart test set |
| [ExChart-Bench](https://exchart.github.io/) (CHI 2026) | 3,600 charts with data labels removed | Models rebuild structure well but miss values, which matches the verifier's hypothesis about charts |
| [ChartAnchor](https://arxiv.org/html/2512.01017v2) | 8,068 chart, table and code triples, 30 types | A high parse rate doesn't mean correct data |
| [SCORE](https://arxiv.org/html/2509.19345v1) (Unstructured) | Separates content found from content added | Splits "missing" from "made-up" without a model |

## Prior work on checking OCR output

There are two approaches: train a judge, or score agreement and uncertainty without training. The verifier plan tests both, and these papers give a baseline for each.

| Work | Approach | Result | Lesson for the verifier |
| --- | --- | --- | --- |
| [DOCR-Inspector](https://arxiv.org/html/2512.10619v1) (December 2025) | Qwen2.5-VL-7B, SFT then GRPO; crop plus parse in, Good/Bad plus error types out, for text, tables and equations; 212k synthetic and curated cases | Case F1 96.4 text, 86.4 table, 85.4 equation, against 88.5, 82.0 and 77.2 for Gemini 2.5 Pro | Cite it and state what's new. It combined 2 to 4 errors per case, which argues for some multi-error training pairs |
| [Latent representation probes](https://arxiv.org/html/2511.19806v1) (Google and UW, November 2025) | MLP probes on hidden states and attention to abstain on OCR errors | 0.750 abstention accuracy against 0.669 for token probability (Qwen2.5-VL-7B) | The error signal peaked in middle layers (about 15 to 20 in Qwen). The plan's probe reads only the final layer |
| [Consensus Entropy](https://arxiv.org/html/2504.11101v3) (CVPR 2026) | Agreement among several VLM readers, no training | F1 48 to 51 against 36 to 40 for a VLM judge, on 1,000 pages | A third zero-shot baseline: agreement of Paddle, SmolOCR and one more reader |
| [VIG-TUQ](https://arxiv.org/html/2605.27136) (September 2026) | Token entropy weighted by how much each token depends on the image | Best token-level AUROC on VQA sets; not tested on OCR | A cheap upgrade to the likelihood method |
| [DocOCR-Eval](https://arxiv.org/html/2607.16203) | An MLLM corrects the OCR; engines are scored by how much changed | Engine rankings match ground truth closely (NDCG about 0.97) | Ranks engines, not elements |
| [Uncertainty in table structure recognition](https://arxiv.org/html/2407.01731v1) (2024) | Five models under test-time augmentation; cell confidence is their agreement | High-confidence cells are mostly right | Agreement under augmentation as a structure-error signal |
| [Do VLMs Read or Rewrite?](https://arxiv.org/pdf/2607.21617) (Amazon, 2026) | Pages with deliberate typos | olmOCR-2-7B rewrote about 59% of scrambled words, Gemini-3-Flash none; words of 4 to 6 letters were most at risk | Add a corruption where the candidate fixes a typo that is in the image |

## Suggestions for the verifier plan

1. **Positioning:** cite DOCR-Inspector and say what SmolOCR adds: charts, a 2B model, PaddleOCR as the tool checked, and the probe, LoRA and full fine-tuning comparison.
2. **Chart data in OmniDocBench:** it has none, which answers that open question. Chart training pairs can come from SynthChartNet or ChartNet; real chart tests from ChartArena, ExChart-Bench and the scanned set.
3. **Licences of test sets:** OmniDocBench and DOCRcaseBench are non-commercial. Commit labels and page ids, not page images.
4. **Which Paddle pipeline:** PP-StructureV3 gives finer coordinates, and PP-Chart2Table gives chart tables. Phase V0 still has to confirm the per-element boxes.
5. **Auto-labelling chart errors:** score candidate chart tables with RMS or ChartArena-style triples at a tolerance, the way the plan uses TEDS for tables.
6. **Probe more than one layer:** add middle layers to the linear probe, since that is where the error signal peaked in the probing paper.
7. **Two more baselines:** consensus across readers, and image-weighted token entropy alongside the plain likelihood score.
8. **A sixth corruption:** "silent correction", where the candidate fixes a typo that the image really has. It is made-up content in the taxonomy, but it needs its own generator.
9. **Rules layer:** borrow olmOCR-Bench's test types (cell relative position, text presence and absence, rendered-math comparison, repetition check).

## Takeaways for the main build

- LightOnOCR-2 shows the planned projector design works at 1B, so a working SmolOCR is a realistic target.
- Copy LightOnOCR-2's clean-up list into Phase 1: loop filtering, deduplication, blank-page targets and a required end token.
- Try averaging the last few Stage 2 checkpoints before evaluation; it costs no training.
- A small SynthChartNet slice in Stage 2 would let SmolOCR read charts before the verifier needs them. That is the budget call already listed in the verifier plan's open questions.

## Not confirmed

- Weight licences for GLM-OCR, HunyuanOCR, DeepSeek-OCR 2, MinerU2.5 and dots.ocr: check each model card before use.
- Total training compute for LightOnOCR-2 and olmOCR 2; neither paper reports GPU-hours.
- Whether the PaddleOCR-VL pipeline returns a box per element.
- Vendor-reported scores (Chandra, Marker, Landing AI, Mistral) have not been checked independently.
- [Uncertainty-aware scientific table extraction](https://arxiv.org/abs/2507.02009) looked relevant but wasn't read.

[README](../README.md) · [Verifier plan](verification-plan.md) · [Original plan](handoff.md) · [Training cost](training-cost.md)
