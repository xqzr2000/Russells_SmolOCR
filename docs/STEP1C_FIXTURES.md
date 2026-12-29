# Step 1C · Generated OCR fixtures

## What changed after Pack A

Russell and the Colab agent ran notebook 07 on [PR #42](https://github.com/xqzr2000/Russells_SmolOCR/pull/42) at `32bc4d817d9276bb6c06187e403bdcda0c5a1951` with a temporary generator. Codex checked all ten Pack A checksums. The archive includes summary statistics and three contact sheets. The full manifest and 1,200 images stayed on the runtime. The original 12-item replay at seed 777 matched locally, with manifest SHA-256 `151ef7d16899b88407947cc187b68297b1fffc192394397e22e461c66e8a6df7`.

The prototype selected tasks and families using the same index modulo three. Every training formula was a sum, and all training text came from the lab family. Only validation tables had merged cells. The [renderer](../src/smolocr/data/procedural.py) now rotates families within each task and varies cell merging independently. It fits each line to the available width. Its formulas use plain visual notation such as a slash for a fraction with a matching LaTeX target. This leaves typeset math for later.

The [generator](../src/smolocr/data/synthetic.py) uses the merged tiler and assembler. It labels every source as procedural, checks for exact target, family and PNG overlap across splits, and rejects downscaling, blank renders and overflows. A 1×4 or 4×1 local grid exercises four tag rows the prototype missed. Registration alone says nothing about gradient updates.

## Local CPU check · December 29, 2026 UTC

Codex used Python 3.12.14, Pillow 13.0.0, NumPy 2.5.5, Transformers 5.26.0 and the approved 2,140,703-byte local 6A cache. The run took 59.38 seconds and wrote 21,189,442 bytes. All 1,200 PNG hashes, dimensions, modes and split checks passed. Maximum length was 1,469 positions including EOS. Each split exercised the nine reachable tags. No paid compute, external dataset or model weights.

| Split | Accepted | Multi-tile | Rejected |
| --- | ---: | ---: | ---: |
| Train | 800 | 395 | 0 |
| Validation | 200 | 95 | 0 |
| Held-out test | 200 | 95 | 0 |

The new manifest SHA-256 is `e80124e88e7ee4fe5720c559a8889fa77d0675dcdf6484fa5e7368284865e1c2`. Counts were 401 text, 401 table and 398 formula. Train formula counts were 89 linear, 89 fractions and 88 sums. No sample ID overlapped the 50 published benchmark IDs. The public scores lack image and answer bytes for a content comparison. Near-duplicate and benchmark isolation remain unverified. Held-out answers are excluded from manifest text. Their hashes and deterministic specs allow later reconstruction.

## Replay after merge

Use a fresh directory on local ephemeral disk. Use an already verified cache for measured token counts. Omitting `--cache` selects simulated UTF-8 bytes. Keep the two manifests separate. The generator stops at 1,200 attempts, 10 GiB or one hour, and flushes each completed row. The outer timeout also bounds setup and in-flight work.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_step1c_synthetic.py
timeout 3600 python -m scripts.generate_step1c_synthetic --out-dir step1c-run \
  --cache "$SMOLOCR_PREPROCESSING_CACHE" > step1c-summary.json
sha256sum step1c-run/manifest.jsonl
```

All six [generator tests](../tests/test_step1c_synthetic.py) and Ruff passed locally. The standalone branch inherited the uncapped-square replay failure from #42. The [combined CPU check](../results/colab-2026-12-29/review/combined-cpu.log) passed after #44 fixed it. Repeat on Colab CPU at an exact merged SHA before accepting this version. No training, new downloads or transfers are enabled here.
