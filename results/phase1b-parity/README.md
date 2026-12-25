# Phase 1B · When the picture alone fills the context

**December 25, 2026 UTC · CPU component check, fictional inputs.** A 512 × 512 image produced one tile or 17 depending on a single resize flag. The second path needs **4,369 positions before the prompt** with our proposed connector. The limit is 4,096. Decide the resize and normalization rules before setting a filter for training examples.

Russell approved the [bounded check](../../docs/PHASE_1B_CPU_PARITY_CHECK.md) planned with ChatGPT. Codex implemented and ran it on [126c4a6](https://github.com/xqzr2000/Russells_SmolOCR/commit/126c4a636cbbd4a180d0e8a78995ba1fbcde3cd7), the merge of [PR #30](https://github.com/xqzr2000/Russells_SmolOCR/pull/30). [Implementation 8afcbbe](https://github.com/xqzr2000/Russells_SmolOCR/commit/8afcbbe19be9d50c58d831318c2def6af3e5fdb7) · [Diagnostic JSON](diagnostic.json) · [Asset identities](assets.json) · [Transfer account](transfer.json) · [Checksums](checksums.sha256) · [Tests](../../tests/test_phase1b_parity.py) · [Worked example](../../notebooks/README.md#how-can-one-square-become-17-tiles)

## What entered the image processor?

Codex reused the [marked fictional images and simulation](../../src/smolocr/measurement.py). The [replay](../../scripts/check_phase1b.py) ran the pinned [processor factory](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/data/processors.py) with a 2,048 maximum and 512 tile size. Its function default is `resize_to_max_side_len=False`. The [upstream configuration](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/models/config.py) sets it to `True`. We passed both explicitly defined policies through the same checks. [SmolOCR](../../configs/model.yaml) has yet to choose one.

| Original W × H | Simulated tiles | Function default · resized W × H · tiles | Config flag · resized W × H · tiles |
| --- | ---: | --- | --- |
| 511 × 512 | 1 | 512 × 512 · 1 | 2048 × 2048 · 17 |
| 512 × 512 | 1 | 512 × 512 · 1 | 2048 × 2048 · 17 |
| 513 × 512 or 512 × 513 | 3 | 1024 × 1024 · 5 | 2048 × 2048 · 17 |
| 1024 × 512 | 3 | 1024 × 512 · 3 | 2048 × 1024 · 9 |
| 1024 × 1536 | 7 | 1024 × 1536 · 7 | 1536 × 2048 · 13 |
| 280 × 96 | 1 | 512 × 512 · 1 | 2048 × 1024 · 9 |
| 4096 × 32 | 9 | 2048 × 512 · 5 | 2048 × 512 · 5 |
| 32 × 4096 | 9 | 512 × 2048 · 5 | 512 × 2048 · 5 |

- **Observed on CPU.** The [custom transforms](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/data/custom_transforms.py) matched bicubic PIL resizing, conversion to floats in [0, 1], then a bilinear square overview first when split, followed by row-major locals. We compared every tensor with direct slices. A second page with six distinct marks produced seven distinct tile hashes. All six local RGB hashes matched the simulation in order. Only the overview differed. The simulation fits a nearest-neighbor thumbnail on white. No extra crop or white padding occurred in the custom path.
- **Separate SigLIP2 check.** The local `SiglipImageProcessor` matched bilinear resizing to one 512 square, rescaling by 1/255 and normalization with mean and standard deviation 0.5 per channel (absolute tolerance 0.000001). For the 512 square the top-left black pixel was −1 in each channel versus 0 from nanoVLM. Each tensor digest covers contiguous little-endian float32 bytes in tile, channel, height, width order. The report stores shapes separately. Where tile counts differ, `matching_rgb_indices` compares only common indices.
- **Source inspection.** The SigLIP2 vision JSON specifies width 1,152 and image size 512. It omits `patch_size`. We used 16 from the pinned variant name, upstream defaults and project configuration. The [VLM source](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/models/vision_language_model.py) replaces image-token positions with flattened projector output. We inspected that file only. The encoder input contract and replacement remain unverified.

## What entered the tokenizer?

| Input | Base IDs | IDs after registration |
| --- | --- | --- |
| `OCR:` | 7524, 66, 42 | same |
| `Table:` | 8852, 42 | same |
| `Formula:` | 8132, 3773, 42 | same |
| `<\|image\|>` | 44, 108, 5028, 108, 46 | 49152 |
| `<\|global_image\|>` | 44, 108, 13906, 79, 5028, 108, 46 | 49153 |
| `<row_1_col_1>` | 44, 720, 79, 33, 79, 2283, 79, 33, 46 | 49154 |

The base tokenizer loaded separately because the upstream helper caches by name alone. Passing `VLMConfig.vlm_extra_tokens` through that helper grew the vocabulary from 49,152 to 49,218. All 66 markers were atomic even when repeated. Row and column tags cover 1–8. A forced ninth row failed at `r9c1`. The diagnostic rejects a reserved marker inside a label and retains the blank rejection.

BOS, EOS and unknown share ID 0. Base PAD is unset. The helper sets PAD to EOS. Neither tested tokenizer had a chat template. nanoVLM supplies one in its VLM constructor, which we did not invoke. We used the project's fixed prompts. Toggling `add_special_tokens` left all probes unchanged. Joining strings did change IDs in three probes. For example, the colon ending `Formula:` and the backslash starting `\frac{x^2}{2}` became one token, 19199. Splitting the resulting IDs at the standalone prompt length would misplace the start of the answer.

## How many positions survive?

**Observed synthetic shapes.** Each projector received 1,024 numbered patch vectors. Hooks checked all groups before projection. The first 2 × 2 group contained patch indices 0, 1, 32 and 33.

| Implementation | Merge | Width into projection | Output per tile |
| --- | --- | ---: | --- |
| [Upstream linear layer](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/models/modality_projector.py) | 4 × 4 | 12,288 | 64 × 960 |
| Same implementation with SmolOCR widths, factor and placeholder count | 2 × 2 | 4,608 | 256 × 2,048 |
| [SmolOCR two-layer connector](../../src/smolocr/model/connector.py) | 2 × 2 | 4,608 | 256 × 2,048 |

The number of visual vectors is **inferred from shape**. We ran synthetic tensors through locally initialized layers. No pretrained embeddings were produced. Matching groups and dimensions leave learned values and OCR quality unknown. We checked actual image strings and IDs for both placeholder counts against the [layout helper](../../src/smolocr/model/tokens.py) on **resized** dimensions.

**Hypothetical assembly, actual collator.** We concatenated one explicit BOS, the encoded image string, separate prompt and answer IDs, then one EOS. No chat, separator or truncation. Each placeholder consumes one position. The report stores every pre-filter input and label as lossless `[ID, repetitions]` runs. Labels mask the prefix with −100 and retain the answer and EOS. We supplied one record at a time with an empty image list to the [VQA collator](https://github.com/huggingface/nanoVLM/blob/4e0c0961846135c2217f95e54cb4c2d66eb55e42/data/collators.py). It left-padded shorter inputs, masked padded labels and discarded entire overlength records. We did not test downstream shifting or training loss.

| 1024 × 1536 page | Tags | Placeholders | Prompt + boundaries | Answer | Total | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Original 1,195 letters A | 7 | 1792 | 3 + 2 | 151 | 1955 | yes |
| Original 3,000 letters A | 7 | 1792 | 3 + 2 | 375 | 2179 | yes |
| Constructed 3,000 total | 7 | 1792 | 3 + 2 | 1196 | 3000 | yes |
| Last three boundary probes | 7 | 1792 | 3 + 2 | 2291 / 2292 / 2293 | 4095 / 4096 / 4097 | yes / yes / no |
| Constructed 3,000 answer | 7 | 1792 | 3 + 2 | 3000 | 4804 | no |
| Resize to maximum, 256 per tile | 13 | 3328 | 3 + 2 | 3000 | 6346 | no |
| Resize to maximum, 64 per tile | 13 | 832 | 3 + 2 | 3000 | 3850 | yes |

The [old control](../phase1b-fixtures/README.md) counted every byte and reported 3,000 and 4,805. To control actual answer length we repeated a space followed by A (ID 330). The 3,000-answer case exceeds the limit by 708 on seven tiles. The [cost assumption](../../docs/training-cost.md) uses the combined length. None of these cases estimates an overflow rate.

## Reproduce offline

From the repository root, use a local cache with the relative names in [assets.json](assets.json) and an existing CPU environment matching `runtime` in the diagnostic. Codex used Debian 13 x86-64, system Python 3.13.5, pytest 9.2.0 and uv 0.13.9. The code checks both the manifest digest and every asset before executing the reviewed modules in a private temporary copy. The VLM and any additional cache contents stay outside the import path.

```bash
set -eu
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
export SMOLOCR_PARITY_CACHE=/absolute/path/to/assets
sha256sum -c results/phase1b-fixtures/checksums.sha256
sha256sum -c results/phase1b-parity/checksums.sha256
python3 -m scripts.phase1b_assets "$SMOLOCR_PARITY_CACHE"
PYTHONHASHSEED=1 python3 -m scripts.check_phase1b "$SMOLOCR_PARITY_CACHE" > replay.json
cmp replay.json results/phase1b-parity/diagnostic.json
python3 -m pytest -q -rs tests/test_{phase1b_parity,connector,measurement,tokens}.py
```

The test repeats the check with hash seed 42 and compares stdout byte for byte. [CPU log](cpu.log) · [Broader regression log](regression.log). Runtime versions are included in the comparison. Changes to versions or tensor math warrant investigation.

## Download and test audit

The [allowlist](../../scripts/phase1b_assets.py) uses [three fixed revisions](../../configs/phase1b-candidates.json). Codex preflighted the Hugging Face resolve headers and GitHub raw lengths. The additional projector blob ID came from the pinned GitHub Contents API ETag. All 12 sizes and Git objects matched. The JSON tokenizer sufficed without separate merges and vocabulary. Only the reviewed source files needed for this check ran.

| Downloaded payload | Bytes |
| --- | ---: |
| Pinned tokenizer, configs and Python source | 2,140,703 |
| 38 CPU and test dependency archives | 90,001,769 |
| Package metadata, including unsuccessful Ruff lookup page | 502,664 |
| **Recorded payload total** | **92,645,136** |
| Including the fresh repository Git pack of 1,448,491 bytes | **94,093,627** |

The [ledger](transfer.json) counts file bodies, excluding protocol overhead. The limit was 100,000,000 bytes. We checked Debian package sizes and publisher hashes, PyPI release metadata and locked wheel sizes and hashes before retrieval. The `safetensors` wheel is the Transformers library dependency. No weights, datasets, benchmark pages, Drive, WSL2, Colab, GPUs or Modal. Additional paid compute USD 0. Caches remained outside Git.

The fetch option is separate from the offline replay. Only with an authorized remaining budget, a fresh destination outside Git and existing httpx, use `python3 -m scripts.phase1b_assets "$NEW_CACHE" --approved-fetch-after-bytes "$ALREADY_USED"`. Count all earlier downloads including dependencies. It preflights every file before a GET, stops on changed metadata and never installs dependencies. The recorded run used a staging script before this reusable command was written. We tested its preflight offline and avoided a second download.

- **CPU setup.** The lock's Linux Torch wheel alone exceeded the cap. We used Debian's CPU build in a user-local directory. With the exact cached packages in the ledger, unpack each Debian archive with `dpkg-deb -x "$file" "$work/local"`. Add `$work/local/usr/lib/x86_64-linux-gnu` and `$work/local/usr/lib` to `LD_LIBRARY_PATH`, and `$work/local/usr/lib/python3/dist-packages` to `PYTHONPATH`. Install the cached CPU wheels with `uv pip install --offline --no-deps --target "$work/wheels" --python /usr/bin/python3 "$work"/cpu/*.whl` and prepend that target to `PYTHONPATH`. Use a writable `UV_CACHE_DIR`. The first installation hit a read-only cache and the first Torch import missed the second library path. Existing OS libraries were reused. This was a component environment outside the project lock.
- **Regression limits.** With `UV_OFFLINE=1`, `uv run --locked --extra data pytest -q` and `uv run --locked ruff check .` both stopped at sync (missing urllib3 and attrs respectively). The initial 3.13 broad run had 120 passes, two skips and 20 failures from missing Docling and marimo. For the broader check Codex used Python 3.12.14 with the pure Python wheels including Docling, via `uv pip install --offline --no-deps --target ../scratch/evaluation ../scratch/cpu/*-none-any.whl` and `PYTHONPATH=src:../scratch/evaluation python ../scratch/evaluation/bin/pytest -q -rs`. **146 passed, five skips** and one anyio warning. The **44 focused passes** on 3.13 include the connector and local replay skipped on 3.12. Counts overlap. PyArrow pipeline and pilot suites, the optional marimo render, full locked validation and Ruff remain unverified.

**Next decision.** Russell and ChatGPT should review image geometry, input scaling, token boundaries and filtering before selecting one bounded source for rights and mapping review. All five sources remain blocked. Phase 1B PR 6, expansion, storage, transfers and GPU work still require separate decisions.
