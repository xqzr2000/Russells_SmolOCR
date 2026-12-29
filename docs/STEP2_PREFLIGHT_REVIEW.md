# Colab preflight review · December 29, 2026 UTC

**Decision proposed for review.** Accept the CPU restart evidence. Keep the pretrained inference gate open. The original L4 run recorded three optimizer updates and failed overall. It did not measure OCR accuracy, uninterrupted GPU resume or the cost of training.

## What was checked

Russell operated Colab with the Gemini Colab agent. The exported notebooks 06–08 identify [PR #42](https://github.com/xqzr2000/Russells_SmolOCR/pull/42) at [32bc4d8](https://github.com/xqzr2000/Russells_SmolOCR/commit/32bc4d817d9276bb6c06187e403bdcda0c5a1951). Codex read the exports and reran local CPU checks. The original notebooks and Drive paths remain private. [Sanitized notebooks and reviewed evidence](../results/colab-2026-12-29/README.md) preserve the run records.

- **Step 1A.** Notebook 06 shows 265 passes, 18 offline skips, Ruff clean, a matching pause/restore hash and termination at step three. Its separate Drive bundle was absent. A local CPU repeat reproduced all training losses and differed by at most 0.000001 on validation. The two processes shared checkpoint SHA-256 `4f898091518dc874525cfda77bc332004c0392939c1fa01fa87e6dd280ebf5bb` in the combined check. Compare hashes within each run.
- **Pack A.** Ten of ten listed files verified. See [generator review #43](https://github.com/xqzr2000/Russells_SmolOCR/pull/43). The scoring workflow is a prototype. In an isolated copy of #42, changing normalized edit distance from division by the longer length to division by that length plus one failed four of 85 tests. The unchanged scorer passed 85/85. A real Actions check is still due.
- **Pack B.** The first ZIP was an empty directory. All eight v2 entries matched their SHA-256 list. The two reported revisions, sizes and hashes match [the repository inventory](../configs/phase1b-weights.json), totaling 7,969,109,832 bytes. No weights or checkpoint were included for independent rehashing. The GPU was an L4 with 22.03 GiB, bf16 frozen weights, fp32 trainables, batch and accumulation one, PyTorch 2.14.1+cu130 and Transformers 5.24.1. Colab units and successful release are unverified. Modal spend remains USD 0.

## Why the L4 summary failed

The [offline reader](../scripts/review_preflight.py) validates three updates followed by a stop event. Run it against the extracted v2 directory after checking SHA256SUMS. It preserves the original FAIL and CRASH fields.

| Step | Cumulative tiles | Supervised tokens | Loss | Peak reserved bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 8 | 3.648890 | 5,007,998,976 |
| 2 | 2 | 12 | 7.305770 | 5,096,079,360 |
| 3 | 5 | 16 | 7.950718 | 6,375,342,080 |

The final event also has a step number. Cell 7 included it in the loss list, then raised `KeyError: train_loss` after writing the log. The stop record reports 6.210 s and `max_steps`. The checkout comes from the matching actual and pinned fields in environment.json. A reused variable put the vision weight digest in summary.json instead.

Notebook order shows that comparisons of the saved adapter and tag tensors, absent frozen gradients and sums of the first parameter of each backbone ran before the log write. Those sums cannot establish equality of all frozen tensors. The notebook used a temporary vision wrapper. One image displayed the word “Formula” while its target was a fraction. No prompt-only inference was recorded. These three losses on different inputs cannot establish learning.

## CPU repairs and reproduction

1. On unmodified #42 the verified preprocessing cache reproduced 16 passes and one failure. A 17-tile audit case needs 4,373 prompt positions and 4,389 total. Assembly now records overflow, batching refuses the example and prompt-only generation still fails before decoding.
2. LayerNorm erased the old constant patch IDs. Distinct channel peaks preserve row and column identity in both diagnostics. The reference explicitly uses PIL so installing torchvision cannot switch the resize algorithm. Both tests verify the installed runtime fields separately and compare all other diagnostic bytes to the untouched originals.
3. The fixed-resolution vision configuration takes NCHW pixels. The NaFlex path retains its HWC patches and masks. Tiny CPU tests compare the fixed path directly with the encoder and check gradients. Unknown vision types fail closed. The 360M policy accepts only its configured width of 960. Actual 360M tokenizer and weights remain untested.

Russell approved the 12 pinned preprocessing files for this check. The existing fetcher verified all 2,140,703 bytes. No GPU or pretrained weight retrieval here. Local Linux CPU used Python 3.12.14, torch 2.15.0+cpu, Transformers 5.26.0, torchvision 0.29.2+cpu, tokenizers 0.23.3, Pillow 13.0.0 and NumPy 2.5.5. Train dependencies used a CPU wheel outside the full lock.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export SMOLOCR_PREPROCESSING_CACHE=/path/to/verified-6a
python scripts/phase1b_assets.py "$SMOLOCR_PREPROCESSING_CACHE"
python -m pytest -q -rs --tb=short
ruff check .
python scripts/check_step1a.py configs/step1a-tiny.json --pause-after 1
python scripts/check_step1a.py configs/step1a-tiny.json --resume
python scripts/review_preflight.py /path/to/extracted-packB-v2
```

With #43, 292 passed in 40.43 seconds, including all 17 preprocessing checks. Ruff passed. An initial test copy without Git metadata failed six checkout checks. The rerun used a real Git worktree. The sole skip was the older 6A replay, which uses a different cache variable. Pillow 13 changed the 32×4096 image hashes and Transformers 5 changed the tokenizer class name. In a separate environment with Pillow 11.1.0, Transformers 4.50.3, tokenizers 0.21.4 and huggingface-hub 0.30.2, all ten 6A tests passed in 14.95 seconds. Plugin autoload was disabled because the modern hub plugin was unavailable there.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 SMOLOCR_PARITY_CACHE="$SMOLOCR_PREPROCESSING_CACHE" \
  python -m pytest -q tests/test_phase1b_parity.py
```

## Proposed next Colab check

After review, CI and CPU replay at a merged SHA, agree on a **single-image inference** protocol before a learning experiment. Confirm permission for any fresh asset retrieval or transfer. Use a generated train image, no reference answer in the prompt, the direct fixed model, batch one, one tile, up to 16 new tokens, zero optimizer steps and a hard 10-minute session cap. Record exact checkout and asset hashes separately, free and peak memory, precision, generation stop reason, latency, compute units and release status. Stop on mismatch, nonfinite scores, OOM or timeout without retry. A successful run establishes that generation works. Plan a separate 32-example overfit experiment with an untrained comparison only after that. No held-out scoring, full training or Modal launch is authorized here.
