# Phase 1B · How much room is left for the answer?

**December 25, 2026 UTC · Offline CPU simulation.** Russell and ChatGPT planned this check in [PR #21](https://github.com/xqzr2000/Russells_SmolOCR/pull/21), merged at [b29bd0f](https://github.com/xqzr2000/Russells_SmolOCR/commit/b29bd0f43d8c737572c4784a94c92f5f5a5d5a17). Codex implemented and ran it. Russell chose to keep nanoVLM as a candidate pending verification. The eight deliberately chosen fixtures test the arithmetic. They cannot tell us how often real pages overflow.

[Worked example](../../notebooks/README.md#what-does-3000-count) · [Inputs](../../tests/fixtures/phase1b.jsonl) · [Output](measurements.jsonl) · [Code](../../src/smolocr/measurement.py) · [Tests](../../tests/test_measurement.py) · [Checksums](checksums.sha256)

## What happened

One position holds one text token or one image vector. The [configuration](../../configs/model.yaml) allows 4,096 positions. Each row below uses **simulated** text and image components. The two page cases share the same generated pixels. We changed only the length of the answer.

| Fixture | Width × height | Vectors | Tags | Prompt | Start + end | Answer | Total | Excess |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| edge | 512 × 512 | 256 | 1 | 4 | 2 | 2 | 265 | 0 |
| one-more | 513 × 512 | 768 | 3 | 4 | 2 | 2 | 779 | 0 |
| wide | 1,024 × 512 | 768 | 3 | 4 | 2 | 2 | 779 | 0 |
| tall | 512 × 513 | 768 | 3 | 6 | 2 | 34 | 813 | 0 |
| formula | 280 × 96 | 256 | 1 | 8 | 2 | 5 | 272 | 0 |
| combined-3000 | 1,024 × 1,536 | 1,792 | 7 | 4 | 2 | 1,195 | 3,000 | 0 |
| answer-3000 | 1,024 × 1,536 | 1,792 | 7 | 4 | 2 | 3,000 | 4,805 | 709 |

The eighth fixture, `blank`, failed validation with `empty_target`. We keep its identity and set `positions` to null. Counting it as a short answer would distort a future distribution.

**Why two page cases?** The [cost table](../../docs/training-cost.md) labels 3,000 as visual plus text positions. The [plan](../../docs/PHASE_1B_RESEARCH_PLAN.md) also asks about an answer of that length. We constructed both cases. In an early fixture the first sum came to 2,900. Correcting the repeated letters also changed the other answer to 3,100 by mistake. A test on the second answer caught it. We now check both totals and the answer length separately. Neither case measures real token lengths or revises the budget.

## What the tool counts

From the repository root, import `Fixture` and `FixtureMeter` from `smolocr.measurement`. The CLI applies `FixtureMeter().measure(fixture)` to each local JSON line. Each input provides a source family, sample name, integer width and height (1–4,096 pixels per side) and fictional target text. The upper bound limits fixture allocation. Unsupported dimensions, malformed input and repeated identities fail the command. Discard partial stdout on failure.

- **Identity.** Each `smolocr.measurement.v1` row has `mode=simulated`, split `fixture`, diagnostic stratum, stage, task and a sample ID derived from the family, revision `fiction-v1` and sample name. The family selects the task and stage. No source was sampled. SHA-256 covers the canonical input, UTF-8 target when encodable, generated PNG, RGB pixels and each tile. Identical original pixels share a group ID.
- **Image.** We draw a marked rectangle, preserve local pixels and pad on the right and bottom to a 512-pixel grid. Processed dimensions describe that canvas. The global tile comes first. A split adds a whole-image overview scaled to fit using nearest-neighbor sampling, then local tiles in row order. A single tile serves as its own global view. We record the unpadded global content dimensions. The [layout helper](../../src/smolocr/model/tokens.py) assigns one tag and (512 ÷ 16 ÷ 2)² = 256 visual positions per tile. The vectors would occupy the placeholder slots once.
- **Text.** Each UTF-8 byte counts once. We count prompt and target separately, add one fictional start and one end, and assume no other separators. `positions.total` sums all five components before any length check. Exactly 4,096 fits. The tool retains the entire count on overflow. [Phase 1A validation](../../src/smolocr/data/validate.py) rejects invalid labels, including targets over 256 KiB, without trimming.
- **Limits.** Each row keeps `training_cleared=false`, `benchmark_coverage=uncleared` and both parity fields `unverified`. No actual token IDs, vision embeddings, model performance or training costs were measured.

## What is pinned

The [metadata record](../../configs/phase1b-candidates.json) lists candidate commits and per-file Git blob IDs from public repository metadata on December 25. The sources were the Hugging Face file listings for [base SmolLM2](https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-1.7B?blobs=true) and [SigLIP2](https://huggingface.co/api/models/google/siglip2-so400m-patch16-512?blobs=true), and the [nanoVLM Git tree](https://api.github.com/repos/huggingface/nanoVLM/git/trees/4e0c0961846135c2217f95e54cb4c2d66eb55e42?recursive=1). The IDs identify upstream Git objects. We have no local asset SHA-256 values. The report hashes the metadata record, local configuration and implementation separately. No model, processor, tokenizer, dataset or upstream source files were retrieved.

**Before a real comparison**, Russell needs to approve the specific assets and confirm the intended fork. Verify downloaded bytes and record SHA-256. Check whether image tags are added vocabulary entries or split into pieces, whether start/end tokens are inserted, and whether encoding the joined sequence changes counts at text boundaries. Compare resize, aspect ratio, padding, tile order and vector counts against pinned preprocessing. Record any differences as unresolved. Keep this simulation as a control.

## Reproduce locally

Use a checkout with the locked dependencies already cached. From the repository root run the following commands on Linux.

```bash
set -e
export UV_OFFLINE=1
out=$(mktemp -d)
for seed in 1 42; do
  PYTHONHASHSEED=$seed uv run --locked --extra data python -m smolocr.measurement \
    tests/fixtures/phase1b.jsonl > "$out/$seed.jsonl"
done
cmp "$out/1.jsonl" "$out/42.jsonl"
cmp "$out/1.jsonl" results/phase1b-fixtures/measurements.jsonl
sha256sum -c results/phase1b-fixtures/checksums.sha256
uv run --locked --extra data pytest -q
uv run --locked ruff check .
```

Debian 13 x86-64, Python 3.12.14, uv 0.13.9, Pillow 13.0.0, PyYAML 6.0.4, lxml 6.2.1, ImageHash 4.3.2, PyArrow 26.0.1, pytest 9.2.0 and Ruff 0.17.6. Exact PNG and implementation hashes depend on the environment and file bytes.

| Command | Result | Wall seconds | CPU seconds | Max RSS KiB |
| --- | --- | ---: | ---: | ---: |
| CLI, seed 1 | 8 rows | 0.772 | 0.914 | 66,940 |
| CLI, seed 42 | Identical bytes | 0.630 | 0.779 | 66,800 |
| pytest | 152 passed, 1 skipped in 6.32s | 7.577 | 6.975 | 249,496 |
| Ruff | All checks passed! | 0.054 | 0.052 | 19,072 |

Each command exited 0. The optional connector test skipped because Torch was absent. The measurement tests block DNS and socket connections. We timed each uv invocation with Python's monotonic clock and collected user + system CPU time and maximum resident memory via Linux `wait4`. Each export occupied 19,844 bytes. Peak temporary disk and local CPU billing were unmeasured. No Colab, Drive, GPU or Modal use. Additional H100 spend **USD 0**.
