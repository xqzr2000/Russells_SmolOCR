# Phase 1B · A tile cap still leaves some answers too long

**December 25, 2026 UTC · Offline CPU checks on fictional inputs.** Four local tiles plus an overview left **2,805** positions for the answer on our text page. A controlled 3,000-token answer overflowed by 195. The code kept every token in the diagnostic and refused to batch the example. A separate two-tile experiment fit after reducing both original dimensions by half. We have no evidence that small text survives that reduction.

Russell and ChatGPT agreed on the [contract](../../docs/PHASE_1B_PREPROCESSING_CONTRACT.md) in [PR #32](https://github.com/xqzr2000/Russells_SmolOCR/pull/32). Codex implemented and tested it from merged [5c58f44](https://github.com/xqzr2000/Russells_SmolOCR/commit/5c58f44c520bae28422095d8876dd6174cb98fca). [Implementation 863382e](https://github.com/xqzr2000/Russells_SmolOCR/commit/863382ebca60611c4acd1d963ff5d61bf67a5f48) · [Diagnostic](diagnostic.json) · [Configuration](../../configs/preprocessing.yaml) · [Replay script](../../scripts/check_preprocessing.py) · [Checksums](checksums.sha256) · [Worked example](../../notebooks/README.md#which-position-predicts-the-first-answer-token)

## Observed on CPU

The [16 attempts](diagnostic.json) include repeated inputs with different policies. Ten fit, four exceeded 4,096, one had an empty label and one contained a reserved marker. All 14 valid labels have complete counts and input and label hashes. Rejections retain the original answer and a reason. These deliberately chosen cases cannot estimate rates for any source.

### Measure after resizing

Each row below uses the same 1,024 × 1,536 picture and 3,000 repetitions of a space followed by A (one ID per repetition). One image slot costs 256 placeholders plus one tag. The text prefix uses four positions including the newline. BOS and EOS use two more.

| Local cap | Content W × H | Scale | Locals + overview | Image positions | Complete length | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| None | 1024 × 1536 | 1 | 6 + 1 | 1,799 | 4,805 | 709 over |
| 4 | 683 × 1024 | 2/3 | 4 + 1 | 1,285 | 4,291 | 195 over |
| 2 | 512 × 768 | 1/2 | 2 + 1 | 771 | 3,777 | 319 free |

The [image module](../../src/smolocr/preprocessing/images.py) chooses geometry before seeing the answer. For each allowed column count it checks the tallest rectangle that fits the cap. It takes the largest uniform scale that fits any such rectangle, the 2,048 ceiling and the original size. Dimensions round to nearest pixel with ties up and a minimum of one. The scale is recorded as a fraction. Four is the provisional fixture setting for each task independently. A null cap retains the side ceiling. There is no retry with a smaller image on overflow.

The selected RGB content sits at the upper left. Padding on the right and bottom is white. One tile serves as its own global view. For a split, we fit the selected content onto a white 512 square for the overview, then emit every 512-square local crop in row order. Resize operations use PIL bilinear interpolation. The 683-wide page gets 341 white columns on the local canvas. Its overview holds 342 × 512 pixels of content. A 4,096 × 32 line shrank to 2,048 × 16. A one-pixel-wide strip remained one pixel wide. Any reduction flags possible loss of detail.

| Original | [PR #31](../phase1b-parity/README.md) factory default / forced maximum | Version 1 |
| --- | --- | --- |
| 512 square | 1 / 17 tiles | 1 at original resolution |
| 513 × 512 | 5 / 17 tiles | 3 with the last source column preserved |
| 280 × 96 formula | 1 / 9 tiles | 1 with white padding and original content size |

PR #31 measured nanoVLM's bicubic content resize and bilinear square overview. Here bilinear resizing preserves the content aspect ratio up to pixel rounding. The original upstream measurements remain the control. An uncapped 2,048 square still produced 17 tiles and overflowed. Avoiding forced enlargement alone cannot guarantee a fit.

### Check every pixel path

Across the 16 attempts, all **56 emitted tiles** went through one RGB rescale by 1/255, then per-channel subtraction of 0.5 and division by 0.5. We passed the same finished tiles to the local pinned SigLIP2 processor. Maximum absolute difference was **1.1921 × 10⁻⁷** within a 10⁻⁶ tolerance. The [image tests](../../tests/test_preprocessing.py) separately check bilinear resizing, black, white, mid-gray, channel order, padding, tile reconstruction and edge pixels. The pinned processor compares normalization on the same geometry. It does not choose our grid.

Hashes distinguish original, resized and padded RGB bytes, each tile and the contiguous little-endian float32 tensor in tile, channel, height, width order. RGB hashes include the dimensions as in the earlier fixtures. Local boxes use exclusive right and bottom edges. The configuration hash in each record includes any task cap override.

### Check positions and loss

The [assembler](../../src/smolocr/preprocessing/sequence.py) verified the 66 atomic IDs from 49152 to 49217 on the cached base tokenizer. It disabled automatic specials and chat. Each prefix is encoded as one segment including a literal LF. The answer is encoded independently.

| Prefix | IDs |
| --- | --- |
| `OCR:\n` | 7524, 66, 42, 198 |
| `Table:\n` | 8852, 42, 198 |
| `Formula:\n` | 8132, 3773, 42, 198 |

For an answer starting with LF then space and A, separate encoding retained both newline IDs. Joining the strings combined them into ID 1116. On the seven-tile page the extra prefix token explains the change from 4,804 in PR #31 to 4,805 here. The earlier [byte simulation](../phase1b-fixtures/README.md) also reached 4,805 using different counting rules.

The [batch and loss code](../../src/smolocr/preprocessing/loss.py) masks everything except answer and EOS with −100. Both left and right padding excluded PAD from attention and labels while preserving the attended BOS and supervised EOS, all sharing ID 0. One tile plus 3,833 answer IDs fit exactly. Adding one ID produced a complete 4,097-position rejection. The [sequence tests](../../tests/test_preprocessing_sequence.py) check actual IDs, padding, overflow, reserved markers and per-example vector counts.

We placed fixed scores for the known next IDs of `1+2` and `1` in a 64-class test tensor. Each correct score was 8, all others 0. The expected loss per prediction was `log(1 + 63 × exp(−8))`. The new causal loss gave **0.020914** with either padding side and **6.733570** with peaks one step late. This tests alignment through the new loss function without a trained decoder.

### What remains inferred or open

A numbered synthetic 1,024 × 1,152 patch grid passed through the existing [two-layer connector](../../src/smolocr/model/connector.py). We verified all 256 groups of width 4,608, then inserted the 256 × 2,048 output at exactly the placeholder positions. A separate test refused swapped vector counts even when the batch total matched. The expected encoder geometry follows the 16-pixel patch assumption. The upstream 4×4 linear projection remains the separate 64-position control. Pretrained features, integrated VLM behavior, OCR quality, legibility and real distributions remain unverified.

## Replay offline

Use the existing [PR #31 CPU environment and cache](../phase1b-parity/README.md#reproduce-offline) from the repository root. No dependency sync or asset retrieval is part of this replay. The script verifies all 12 cached files before using only the tokenizer and vision JSON. Codex also checked the SHA-256 and sizes of all 38 previously cached dependency archives against the [6A ledger](../phase1b-parity/transfer.json). Missing dependencies require separate authorization before retrieval.

```bash
set -eu
export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export SMOLOCR_PREPROCESSING_CACHE=/absolute/path/to/existing/assets
export SMOLOCR_PARITY_CACHE="$SMOLOCR_PREPROCESSING_CACHE"
sha256sum -c results/phase1b-fixtures/checksums.sha256
sha256sum -c results/phase1b-parity/checksums.sha256
sha256sum -c results/phase1b-preprocessing/checksums.sha256
PYTHONHASHSEED=1 /usr/bin/python3 -m scripts.check_preprocessing "$SMOLOCR_PREPROCESSING_CACHE" > replay.json
cmp replay.json results/phase1b-preprocessing/diagnostic.json
/usr/bin/python3 -m pytest -q -rs tests/test_{preprocessing,preprocessing_sequence,phase1b_parity,connector,measurement,tokens}.py
```

- [Focused CPU log](focused.log) · **75 passed** on Debian 13 x86-64, Python 3.13.5 and pytest 9.2.0. The diagnostic records library versions. Hash seed 42 reproduced the seed 1 report byte for byte. The prior parity replay and both earlier checksum lists also passed.
- [Broader regression log](regression.log) · **160 passed, six skipped** on Python 3.12.14 using `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src:../scratch/evaluation python ../scratch/evaluation/bin/pytest -q -rs` with the earlier evaluation environment. Counts overlap. The focused run covered the skipped Torch connector, new sequence tests and parity replay. The two PyArrow suites and optional marimo check remain unverified.
- [Locked attempts](locked.log) · With uv 0.13.9 offline, `uv run --locked --extra data pytest -q` stopped at uncached Pillow 13.0.0. `uv run --locked ruff check .` stopped at uncached grpclib 0.4.9. Both exited 1 during sync. Neither full locked validation nor Ruff ran.

No new assets or dependencies downloaded. No weights, datasets, benchmark pages, training, GPU, Modal, Colab, Drive or WSL2 transfer. Additional paid compute USD 0. All sources remain blocked and benchmark isolation is incomplete. After merge Russell and ChatGPT may choose one bounded source for permission and format review. Acquisition and pilot execution need separate approval.
