# Review before connecting the model

**December 25, 2026 · Claude · CPU only.** Reviewed `main` at [1144cb0](https://github.com/xqzr2000/Russells_SmolOCR/commit/1144cb0), with no open PRs.

**Outcome.** Connecting SigLIP2, the adapter and SmolLM2 is the right next step. Start with a CPU-only PR, because findings 1 to 4 would stop an L4 session. The preprocessing, tile order, label masking and loss shift look correct.

[All reviews](README.md) · [Next step](../HANDOFF.md#next-discussion-with-chatgpt) · [Input contract](../../docs/PHASE_1B_PREPROCESSING_CONTRACT.md)

## Fix before an L4 session

| # | Finding | Evidence | Done when | Fixed in |
| --- | --- | --- | --- | --- |
| 1 | **The parts are not joined.** No code runs image, SigLIP2, adapter and SmolLM2 together. [`Assembler.assemble`](../../src/smolocr/preprocessing/sequence.py) rejects an empty answer, so there is no prompt-only input for generation | Read from the code. An empty answer returned `empty_target` | A small randomly initialized model runs a forward pass, a finite loss and a backward pass on CPU, and generates from a prompt with no answer | Open |
| 2 | **The vocabulary must grow from 49,152 to 49,218.** Our 66 markers use IDs 49152 to 49217 | Tested. Embedding lookup raised `IndexError` before resizing. After `resize_token_embeddings(49218)` the original rows were unchanged and the output head stayed tied | Resizing happens before the first lookup and a test covers it | Open |
| 3 | **Number formats clash.** [`insert_visual`](../../src/smolocr/preprocessing/loss.py) cannot write fp32 adapter output into bf16 embeddings. `causal_loss` keeps bf16 scores in bf16 | Tested. The first raised `RuntimeError` without autocast and ran with it. On synthetic low-loss scores, bf16 gave 0.0156 and fp32 gave 0.0121 | Tests cover a bf16 backbone with an fp32 adapter, and the loss converts scores to fp32 | Open |
| 4 | **The weight files are not pinned.** [`phase1b-candidates.json`](../../configs/phase1b-candidates.json) pins model revisions and small config and tokenizer files, with no weight files | Read from the file. Download size is calculated below | Weight file names, sizes and SHA-256 are listed before Russell is asked to approve the download | Open |

Two related points for the same PR:

- `causal_loss` already shifts by one position. Pass it raw scores, and do not also pass `labels` to a decoder that shifts them.
- Compute scores only where an answer token is predicted. At 4,096 positions the full fp32 score table takes 0.75 GiB per example before gradients.

## Decide before training the adapter

These are open questions for Russell and ChatGPT.

- **A. How should the tile tags start?** Transformers' default resize gives new tokens nearly the same vector. In a test with random weights, the 65 tags had a cosine similarity above 0.999999 with each other. Adapter-only training freezes them, so the model could barely tell tile positions apart. Options include distinct starting vectors, or also training those 65 rows. We have not tested this with the real weights.
- **B. Should the adapter normalize its input?** The [connector](../../src/smolocr/model/connector.py) says "as in PaddleOCR-VL". The PaddleOCR-VL projector in Transformers 5.26.0 has a LayerNorm before the merge, and ours has none. Add it, or record why not and correct the comment. Also choose which SigLIP2 output feeds the adapter, for example the final normalized layer.

## Can wait

- The preprocessing [`Policy`](../../src/smolocr/preprocessing/__init__.py) rejects the 360M ablation, because it requires SmolLM2-1.7B and width 2,048. Fix this before any 360M pilot.
- [`model.yaml`](../../configs/model.yaml) has prompts without the final newline. [`preprocessing.yaml`](../../configs/preprocessing.yaml) has it. Stage configs point only to the first. Keep one source.
- [`stage2.yaml`](../../configs/stage2.yaml) and the [cost plan](../../docs/training-cost.md) assume up to six tiles plus an overview per page. The provisional cap is four.
- The 6A and 6B evidence used Transformers 4.50.3 and Torch 2.6.0. The lock file has 5.26.0 and 2.15.0. Replay the saved checks in the locked environment.
- No automatic tests run on PRs.

## Will it fit?

**Calculated from the published model shapes, not measured on a GPU.** The first L4 run should measure these figures.

| Quantity | Value |
| --- | ---: |
| SmolLM2-1.7B with 66 added tokens | 1,711,511,552 weights |
| SigLIP2 vision encoder, without its unused pooling head | 413,534,448 weights |
| Adapter | 13,635,584 weights |
| **Total** | **2,138,681,584 weights** |
| All weights in bf16 | 4.0 GiB |
| Adapter-only training, extra memory per example at 290 / 870 / 4,096 positions | 0.59 / 1.76 / 8.28 GiB |
| Full fine-tuning in fp32 with standard AdamW, before activations | 31.9 GiB |
| Expected download: full SigLIP2 checkpoint 4.55 GB, SmolLM2 3.42 GB | about 8.0 GB |

- **L4, about 22 GiB.** Enough for the connection check and small-batch adapter training. Not enough for full fine-tuning with standard AdamW.
- **A100-40GB.** Full fine-tuning should fit only with very small batches, gradient checkpointing and accumulation.
- **Keep fp32 copies of weights that train.** At the Stage 2 learning rate, adding 0.00001 to a bf16 weight of 0.02 left it unchanged.

## What Claude ran

- `uv sync --locked --all-extras`, then the full suite on Python 3.13: **238 passed, 18 skipped.** Ruff passed. This covers the locked run Codex could not do offline. All 18 skips need the verified tokenizer cache, which is not in Git.
- The checksum lists for the fixture, parity, pilot, preprocessing and review evidence all matched.
- Claude tested the skipped path with a stand-in tokenizer of the same vocabulary size, and one-layer vision and two-layer language models with random weights. The assembler, normalization (maximum difference 1.19 × 10⁻⁷) and loss ran under Transformers 5.26.0. With everything but the adapter frozen, only the adapter received gradients.
- **Not tested:** the real tokenizer in the locked environment, pretrained weights, GPU memory or speed, and OCR quality. The throwaway scripts are not in the repository. Codex should turn findings 1 to 3 into tests.
- No model or dataset downloads and no paid compute. Python packages were installed from the lock file.
