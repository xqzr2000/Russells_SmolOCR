# Step 1 · CPU connection verified on random weights

Codex implemented the Step 1 CPU path at [f4e12d6](https://github.com/xqzr2000/Russells_SmolOCR/commit/f4e12d62fab4ff9aabd00073dc36869a3f4bdeac) against [PR #37](https://github.com/xqzr2000/Russells_SmolOCR/pull/37) and ran the four stand-in checks on Python 3.12.14, CPU only (five model tests, locked `pytest` and Ruff were blocked in Codex's sandbox by missing Torch/Transformers and a read-only `uv` cache). Russell and ChatGPT chose the design.

With Russell's authorization to install CPU-only dependencies locally (zero GPU, zero paid compute, zero model downloads), Antigravity verified the joined random-weight path on Python 3.12.16 (`torch 2.16.0+cpu`, `transformers 5.27.1`, `pytest 9.2.0`, `ruff 0.17.6` locked / `0.17.8` CPU venv), fixed two test-only issues at [b9bc10a](https://github.com/xqzr2000/Russells_SmolOCR/commit/b9bc10ab2e46b21668d7aefe7662b5f2274442f4), and re-verified the patch against a clean checkout of `b1e0577`. **All nine random-weight CPU checks, full `pytest`, and Ruff passed.**

## Reproduce from the repository root

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_connection.py -v
pytest -q
uv run --locked --extra data pytest -q
uv run --locked ruff check .
```

## Baseline issues caught and fixed in tests

No production code under `src/smolocr/` changed after `f4e12d6`. On unmodified `b1e0577`:

1. `test_causal_scores` errored on `side="left"` with `ValueError: inconsistent image policy` at `src/smolocr/preprocessing/sequence.py:57` because `fixture()` hardcoded `Policy.load()` (`padding_side="right"`). Fixed in [tests/test_connection.py](../../tests/test_connection.py) by passing `model.policy` into `fixture()`.
2. `uv run --locked ruff check .` failed with `B023` (unbound loop variable `shapes` in the `lm_head` forward pre-hook lambda at line 193). Fixed by binding `log=shapes` in the lambda signature.

## Verified random-weight CPU evidence

The [connection](../../src/smolocr/model/connection.py) uses a 32 × 32 patch grid, tiny vision width 16 and decoder width 32 in tests (while asserting production widths 1,152 and 2,048 and 256 vectors per tile). Seed 7 initializes the random backbones; seed 11 draws 65 normal tag vectors scaled by the base embedding RMS; `torch.set_num_threads(1)` keeps CPU runs deterministic. The adapter applies learned `LayerNorm` (epsilon `1e-5`), merges 2 × 2 neighboring patches and projects 256 vectors per tile. **All numbers below are random-weight / fictional CPU wiring checks, not OCR accuracy or production memory/throughput estimates.**

| Check | Result on CPU (`torch 2.16.0+cpu`, `transformers 5.27.1`) |
| --- | --- |
| **Stand-in prompt, tags, targets, inventory** (4 tests) | Passed. Single/split prompts used 263 and 777 positions; 9 tag IDs reachable across allowed rectangles; all 66 marker targets and empty targets rejected; 4,096 fit and 4,097 overflowed; inventory matched both pinned revisions and aggregate bytes. |
| **Patch-grid boundary guard** (`test_boundaries`) | Passed. Invalid patch counts (15 and 25) raised `ValueError`. |
| **Tag initialization** (`test_initialization`) | Passed. Same-seed bitwise reproducible; seed 12 differed; max absolute pairwise cosine `0.606798` (< 0.9); RMS ratio to base embeddings `0.998827` (within `0.9–1.1`). |
| **Gradient isolation, optimizer & checkpoint round-trip** (`test_steps`) | Passed for both `fp32` and `bf16` (split and single tile). Only adapter params and present tag rows received nonzero gradients and updated (`[0, 1, 2]` on split; `[0]` on single); unused tag rows had zero gradient and remained unchanged; every original `vision.*` and `lm.*` weight stayed bitwise identical with `grad is None`; tied `lm_head` identity held. Adapter/tag-only checkpoint reloaded into fresh seeded backbones with bitwise-identical `next_scores` and rejected mismatched `vision`, `markers`, `backbone_seed` or `policy` metadata. |
| **Causal scores & prompt-only generation** (`test_causal_scores`) | Passed for both `left` and `right` padding. `lm_head` scored only the 5 supervised positions `(5, 32)` during training and `(1, 32)` during prompt-only generation; `next_scores` matched training logits at offsets 0 and 3; `generate_one` returned a valid base token `< 49152`; mismatched tile counts raised `ValueError`. |
| **Image & tile sensitivity** (`test_sensitivity`) | Passed. Deterministic repeat matched identically; red vs green image shifted max score by `0.312741`; swapping the two local tiles while keeping tag order fixed shifted max score by `0.001619` (both > `1e-6`). |

### Preserved step losses and gradient norms (fictional inputs, seed 7/11)

| Backbone dtype | Split | Loss | `adapter.norm.weight` grad norm | `adapter.proj.0.weight` grad norm | `adapter.proj.2.weight` grad norm | Active tag row grad norms |
| --- | --- | --- | --- | --- | --- | --- |
| `torch.float32` | `True` (3 tiles) | `10.827435` | `0.019760` | `0.231678` | `0.181139` | `[0.002038, 0.002289, 0.002053]` |
| `torch.float32` | `False` (1 tile) | `10.824513` | `0.029723` | `0.370054` | `0.240228` | `[0.005027]` |
| `torch.bfloat16` | `True` (3 tiles) | `10.827336` | `0.019770` | `0.231992` | `0.181321` | `[0.002040, 0.002292, 0.002057]` |
| `torch.bfloat16` | `False` (1 tile) | `10.824692` | `0.029735` | `0.370743` | `0.240871` | `[0.005047]` |

## Full suite, lint and open boundaries

- **Connection suite (`test_connection.py`, CPU `torch`/`transformers`):** **9 passed, 0 skipped, 0 failed** (5.91s on clean checkout).
- **Full `pytest -q` (CPU `torch`/`transformers`):** **246 passed, 19 skipped, 0 failed** (21.43s on clean checkout). Skips: 17 in `tests/test_preprocessing_sequence.py` (`requires verified offline 6A cache`), 1 in `tests/test_phase1b_parity.py:166` (`needs reviewed local files`), 1 in `tests/test_review.py:194` (optional `marimo` extra not installed; note that invoking `python -m pytest` from repo root shadows `marimo` with the local `marimo/` directory, so use the `pytest` entrypoint).
- **Locked `uv run --locked --extra data pytest -q` (no `torch`):** **239 passed, 9 skipped, 0 failed** (15.31s).
- **Lint (`uv run --locked ruff check .`):** **All checks passed!** (0 errors).
- **Open boundaries:** Real SmolLM2 tokenizer parity remains open (no offline 6A tokenizer cache downloaded). The [metadata inventory](../../configs/phase1b-weights.json) records both Hugging Face LFS digests and `7,969,109,832` expected bytes across two single-file revisions with no shard index; these are **metadata-expected, not bytes-verified**, and retrieval requires separate approval. USD 0 additional spend; no GPU or Colab execution.
