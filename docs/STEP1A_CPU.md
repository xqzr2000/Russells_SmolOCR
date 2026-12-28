# Step 1A · Tiny CPU restart check

Codex ran the [merged plan](COLAB_FIRST_TRAINING_READINESS_PLAN.md) checks locally on Linux CPU, based on [be05260](https://github.com/xqzr2000/Russells_SmolOCR/commit/be05260d06dbfea926541e08cf3b7de5b36b8d0f). The input is a pair of color-block images and a third validation image with arbitrary short answers. The fixtures contain no printed text. Loss here only checks the wiring.

## Local evidence

December 28, 2026, 23:31 UTC. Python 3.12.14, torch 2.15.0+cpu, Transformers 5.26.0, NumPy 2.6.0, Pillow 13.0.0, pytest 9.2.0 and Ruff 0.17.8. Local CPU packages were installed separately from the full lock. No GPU, dataset, tokenizer or model asset retrieval, Drive, Colab or Modal use. Paid compute USD 0.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python -m pytest -q -rs tests/{test_step1a,test_connection,test_connector,test_phase0b,test_phase0b_scores,test_evaluator,test_metrics,test_preprocessing_sequence}.py --tb=short
ruff check .
```

73 passed, 17 skipped, 0 failed in 11.92 seconds. All skips require the verified offline 6A tokenizer cache. Ruff passed. The nine existing connection checks also passed before editing. The first run of the new tests failed on a string inside NumPy RNG metadata because the tensor assertion helper cannot compare strings. The test now checks the NumPy tuple directly.

[Restart test](../tests/test_step1a.py) uses backbone and sampler seed 7, tag seed 11 and one CPU thread. It compares three uninterrupted updates against one update followed by two after restore. Adapter and tag tensors, AdamW and SGD state, RNG state, order, counters and next scores agree at zero tolerance. The frozen weights and inactive rows stayed fixed. An interrupted write left the prior checkpoint readable. CPU fp16 and bf16 backbone probes retained fp32 trainable gradients.

## Replay in a fresh checkout

After merge, use a fresh Colab CPU runtime at the exact merge SHA. Record that SHA and environment. Keep the executed notebook, original output, timestamps and hashes for independent review. No model or data downloads. Run the locked tests once and retain any failures or skips.

```bash
git rev-parse HEAD
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
uv run --locked --extra train --extra data --extra review pytest -q -rs
uv run --locked ruff check .
uv run --locked --extra train python scripts/check_step1a.py configs/step1a-tiny.json --pause-after 1
uv run --locked --extra train python scripts/check_step1a.py configs/step1a-tiny.json --resume
```

The local CLI used the same two Python commands without the uv prefix. The first process saved step 1 in 0.157 s. The second restored the same SHA-256 (`e4654671291737f01d9f47829bb5ddede1502029ecae65ed8ae799aef9b04d9c`) and reached the step limit in 0.291 s cumulative runner time. Compare restored and saved hashes within a replay. Timing and serialized file hashes may differ between runs.

| Step | Examples | Supervised tokens | Tiles | Train loss | Validation loss |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 3 | 3 | 10.832832 | 10.670652 |
| 2 | 2 | 5 | 4 | 10.701485 | 10.670383 |
| 3 | 3 | 7 | 5 | 10.698615 | 10.670065 |

## Operating limits

- [Configuration](../configs/step1a-tiny.json) caps training at three example passes, three updates and 120 seconds. The validation image is evaluated separately after each update. Only full accumulation groups run. The clock is cooperative, checked between batches and before updates. Setup, an in-flight operation and final checkpoint I/O can extend elapsed time. Use an external timeout for a strict process limit.
- Start with an unused checkpoint path. Keep the same configuration and revisions on resume. The runner trusts the caller's revision identifiers and also fingerprints the ordered prepared examples. It stores only trainables, optimizer and replay state. No scheduler, loss scaler or generation cache is enabled. Use local trusted checkpoints. An exception ends the run without retry. Discard that runner and recover only from the last complete snapshot.
- Use `runner.generate(image)` for bounded greedy inference. The image carries the task. Newly emitted EOS counts toward the budget and is omitted from text. The CLI exercises the training path only.
- Single-device placement is required. GPU performance, CUDA replay, pretrained behavior, the complete locked suite and independent Colab evidence remain unverified. The [handoff](../agent-handoff/HANDOFF.md) tracks the remaining gates.
