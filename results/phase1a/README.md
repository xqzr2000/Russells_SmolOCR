# Phase 1A · Same OCR examples, different build IDs

**Codex recommends accepting the CPU fixture replay.** Russell ran the Gemini-assisted Colab notebook on December 25, 2026 UTC at [ef64747](https://github.com/xqzr2000/Russells_SmolOCR/commit/ef6474758bcf118a39d4df70511e03cf6025494a), the merge of [PR #18](https://github.com/xqzr2000/Russells_SmolOCR/pull/18). Codex independently rebuilt the five fictional tickets on Linux with **both exact Python versions**. Each environment reproduced its own manifest and all 12 recorded artifact hashes. The images and labels agreed across versions.

[Original notebook](../../notebooks/phase1a/03_SmolOCR_Phase1A_FixtureReplay_CPU.ipynb) · [Original ZIP](phase1a_20261225T013059Z.zip) · [Original file checksums](originals.sha256) · [Implementation evidence](../../docs/phase1a-example/README.md) · [Ticket walkthrough](../../notebooks/README.md#following-one-ticket-through-the-data-pipeline)

## What changed and why

The [builder](../../src/smolocr/data/pipeline.py) hashes its configuration to identify a build. The configuration includes the Python version. A sample ID identifies a source item, while the build ID identifies the preparation process. The same sample can therefore appear in two builds with different IDs.

| Evidence | Reference and [local repeat](local-3.12.14.txt) | Colab and [local repeat](local-3.13.18.txt) |
| --- | --- | --- |
| Python | 3.12.14 | 3.13.18 |
| Paired shard bytes | 41,536 | 41,540 |
| Build ID | `1fdf69389da5e89cc6c2c9e812ebccec7fc07709cffa98f4555d6bee85dfe8df` | `f95b5186d5c03f3724f696143f48fb3ea972532571046a03a7442da6727b69ab` |
| Manifest SHA-256 | `b9e040dfbc3955ba93c3e5d8f330142ca81df904784c295330c7f06819d5b18d` | `239735189f5cf592ffc9581ab70f0bb89c6ace83b6ae2549f34355d2ef4d7081` |
| Integrity list SHA-256 | `fcd7c348c1fe0c0691aafe401075df5d1ba2cc9573f7ab9be6776ef0f1e16142` | `8ddd8614f608ae313ae65d6a906418afa0a48252268677743b60451eecd8d6a7` |

The supplied handoff omitted a zero in the Colab integrity digest (`…43b6451…` should read `…43b60451…`). The notebook, ZIP checksum list, archived summary, hash of the archived file and fresh Python 3.13.18 build all agree on the value above. Both originals remain unchanged.

- **Same across Python versions.** The serialized configs differed only at `environment.python`. Both list Linux x86_64, identical source code hash, ImageHash 4.3.2, lxml 6.2.1, NumPy 2.5.5, Pillow 13.0.0, PyArrow 26.0.1 and SciPy 1.18.1. Compare the uv replay environment with the reference. The interactive Colab kernel lists different versions for some packages and the notebook metadata has a stale Python 3.12.0 label.
- **Same data.** Each build sampled five fictional lines, kept three, rejected one blank and one duplicate, found zero near-match candidates and wrote shards of two rows and one row. Both local runs produced identical files when input order was reversed. Between local environments the audit and both image archives matched byte for byte. All fields of all three decoded rows matched except `build_id`.
- **Different metadata.** Each Parquet file grew by two bytes. The two receipts, `build.json` and manifest also changed. As a separate check, Codex substituted only the recorded Python version in the reference configuration, recomputed the ID and reserialized the reference rows and receipts in memory. This reproduced the Colab manifest and integrity list. The fresh two-interpreter builds independently confirm the result.

For a byte comparison, pin the matching Python patch, code, platform and dependencies. For portability, keep both baselines and require an explanation for every change. A mismatch in images, targets, membership, rejection reasons or unexplained configuration fields should stop review.

## What the original export establishes

All six code cells have sequential execution counts and saved stream outputs. The notebook reports a CPU-only runtime, 12.67 GiB host RAM and 225.73 of 225.83 GiB disk free. Its field names use GB, but the code divides by powers of 1024. Colab used uv 0.13.17. Codex used uv 0.13.9 for both local builds.

| Colab command | Exit | Wall time | Recorded outcome |
| --- | ---: | ---: | --- |
| `uv run --locked --extra data pytest -q` | 0 | 10.66 s | 125 passed, 1 skipped in 9.08 s |
| `uv run --locked ruff check .` | 0 | 0.04 s | Passed |
| `bash scripts/check_phase1a.sh` | 0 | 6.65 s | Reversal, local copy, verification and 12 checksum checks passed |

Both local suites also passed 125 tests and identified the single skip as the optional Torch connector. The Colab log uses quiet output and omits its skip reason.

Russell's notebook mounted Drive to save four small files and their checksum list. All four hashes verified. The ZIP contains only `summary.json`, `command_logs.txt`, `manifest.json`, `integrity.sha256` and `SHA256SUMS`. It omits the actual Colab shard payloads. The comparison above uses newly generated local payloads against the recorded hashes. The last cell held the runtime with `CONFIRM_UNASSIGN=False`. Later release and final Colab billing are unverified. Reported Modal spending remains USD 0.

**Scope.** This checks the CPU pipeline on a tiny synthetic fixture. Real data rights, export mappings, tokenizer and tiling measurements, full OmniDocBench exclusion and the 200-per-task inspection are open. Both runs report `benchmark_coverage=uncleared` and `training_cleared=false`. [Phase 1B planning handoff](../../agent-handoff/HANDOFF.md).

## Reproduce the review

Run from the repository root on Linux x86_64 with the reviewed pipeline. The sync can install Python and dependencies. The replay and comparison run offline. Keep the original notebook closed during verification because it contains a live Drive write.

```bash
set -euo pipefail
sha256sum -c results/phase1a/originals.sha256
work=$(mktemp -d)
for version in 3.12.14 3.13.18; do
  export UV_PYTHON="$version" UV_PROJECT_ENVIRONMENT="$work/venv-$version"
  uv sync --locked --group dev --extra data
  uv run --offline --locked --extra data pytest -q -rs
  bash scripts/check_phase1a.sh | tee "$work/$version.log"
  demo=$(sed -n 's/^Local demo directory is //p' "$work/$version.log")
  cp -R "$demo/copy" "$work/build-$version"
done
uv run --offline --locked --extra data python scripts/review_phase1a.py \
  "$work/build-3.12.14" "$work/build-3.13.18"
uv run --offline --locked ruff check .
```

The [comparison script](../../scripts/review_phase1a.py) checks the frozen notebook and ZIP, reads the archive without extraction, verifies each full local build, compares against its own archived baseline and checks decoded rows. The local logs above include ephemeral paths from the original review. Use your own temporary directories when repeating it.
