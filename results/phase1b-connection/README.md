# Step 1 · CPU connection review in progress

Codex checked [f4e12d6](https://github.com/xqzr2000/Russells_SmolOCR/commit/f4e12d62fab4ff9aabd00073dc36869a3f4bdeac) against [PR #37](https://github.com/xqzr2000/Russells_SmolOCR/pull/37) on Python 3.12.14, CPU only. Russell and ChatGPT chose the design. **The joined model remains unverified.**

## Reproduce from the repository root

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_connection.py -v
export UV_NO_SYNC=1 UV_OFFLINE=1 UV_CACHE_DIR=/workspace/cache
uv run --locked --extra data pytest -q
uv run --locked ruff check .
```

Four [stand-in checks](../../tests/test_connection.py) passed. With a byte tokenizer the single and split prompts occupied 263 and 777 positions. Nine tag IDs were reachable across allowed rectangles. All 66 marker targets and the empty answer were rejected. Exactly 4,096 positions fit and 4,097 overflowed. The inventory matched both pinned revisions and the aggregate size.

The model class skipped at setup with `No module named 'torch'`, leaving five tests unrun. Transformers and the verified tokenizer cache were unavailable too. The first uv attempts hit a read-only cache. With the writable cache above both commands failed to spawn their executables (`No such file or directory` for pytest and ruff). No installs, model payloads, Colab execution or paid compute. USD 0 additional spend.

## What remains to measure

The [connection](../../src/smolocr/model/connection.py) uses a 32 × 32 patch grid, tiny vision width 16 and decoder width 32 in tests. Seed 7 initializes the random backbones. Seed 11 draws 65 normal vectors scaled by the base embedding RMS. Tests require an RMS ratio within 10% and maximum absolute pairwise cosine below 0.9. The adapter normalizes each patch with learned scale and bias (epsilon 0.00001), merges 2 × 2 neighbors and projects 256 vectors per tile. Production widths would be 1,152 and 2,048.

Require nine passing tests with no skips. Preserve fp32 and bf16 losses, gradients, image and swap differences, original tensor comparisons and exact reload checks. A stand-in run leaves real tokenizer parity open. No memory or accuracy estimate follows from this work.

The [metadata inventory](../../configs/phase1b-weights.json) records both Hugging Face LFS digests and 7,969,109,832 expected bytes. Each pinned tree lists one weight file and no shard index. File contents remain unverified. Retrieval requires separate approval.
