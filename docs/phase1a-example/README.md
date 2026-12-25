# Phase 1A · Reproduce a tiny OCR dataset on CPU

Codex ran the [merged plan](https://github.com/xqzr2000/Russells_SmolOCR/pull/17) fixture checks at [72a2047](https://github.com/xqzr2000/Russells_SmolOCR/commit/72a2047648537ca81066b2d382aca8a55d92c447) on December 24, 2026 UTC. The inputs were [five fictional lines](../../tests/fixtures/data/lines.jsonl). No external dataset, weights, Colab, Drive, GPU or Modal use. Paid compute cost was USD 0. [Learning walkthrough](../../notebooks/README.md#following-one-ticket-through-the-data-pipeline) · [Next operator](../../agent-handoff/HANDOFF.md)

## Reproduce

Run from the checkout root on Linux. The sync installs Python dependencies. The last command runs offline, creates a fresh temporary directory and prints its location. The examples in the [planning contract](../PHASE_1A_DATA_ENGINEERING.md) were proposals. Use the JSON permission record and explicit split below.

```bash
uv sync --locked --group dev --extra data
uv run --locked --extra data pytest -q
uv run --locked ruff check .
bash scripts/check_phase1a.sh
```

[Command outputs and exit codes](cpu-review.txt) · [Reproduction script](../../scripts/check_phase1a.sh) · [Manifest](manifest.json) · [Per-item audit](audit.json) · [Checksums](integrity.sha256)

All four commands exited 0. Linux x86_64, Python 3.12.14, uv 0.13.9, Pillow 13.0.0, PyArrow 26.0.1 and ImageHash 4.3.2. The first sync hit a read-only default cache. Codex set `UV_CACHE_DIR=/tmp/smolocr-cache` and `UV_LINK_MODE=copy` for the recorded review. The first full suite found a conflict-resolution problem (114 passed, one failed, one skipped). Keeping the first label for identical pixels made the choice depend on rank. The revised pipeline quarantines all contradictory copies. **Final suite · 125 passed, one optional Torch connector test skipped.** All 46 data tests ran. Ruff passed.

| Check | Observed |
| --- | --- |
| Dry run, then two builds in opposite input orders | 5 sampled, 3 accepted, 1 duplicate image and 1 blank target rejected. Zero candidate pairs in this fixture |
| Storage | Two Parquet/tar pairs with 2 and 1 rows. Combined shard files occupied 41,536 bytes |
| Reproducibility | Recursive comparison found identical files. A separate copied directory passed the verifier and all 12 checksum checks |
| Build ID | `1fdf69389da5e89cc6c2c9e812ebccec7fc07709cffa98f4555d6bee85dfe8df` |
| Manifest SHA-256 | `b9e040dfbc3955ba93c3e5d8f330142ca81df904784c295330c7f06819d5b18d` |
| Integrity list SHA-256 | `fcd7c348c1fe0c0691aafe401075df5d1ba2cc9573f7ab9be6776ef0f1e16142` |

Codex opened each emitted PNG and compared its visible text with its target. All three matched. The files here are a small evidence excerpt. Use the generated build directory for verification. The local path in the log was ephemeral. Hashes can change with code, libraries or platform. Compare two runs under the same conditions.

## Use the CLI directly

```bash
work=$(mktemp -d)
fixture=tests/fixtures/data
cli=(uv run --locked --extra data python -m smolocr.data.cli)
args=(--source synthetic_lines --input "$fixture" --output "$work/tickets"
      --license-ledger "$fixture/permissions.json" --seed 0 --split train
      --max-examples 20 --shard-rows 2)
"${cli[@]}" prepare "${args[@]}" --dry-run
"${cli[@]}" prepare "${args[@]}"
"${cli[@]}" verify --output "$work/tickets"
"${cli[@]}" summarize --output "$work/tickets"
```

`--dry-run` validates and counts without writing. It reports zero **written** shards. Both read commands fully verify the build. Summaries give nearest-rank p50/p90/p95/p99/max for width, height and Unicode character count. A tokenizer can split one word into several tokens. These character counts cannot resolve the 3,000-token page assumption.

## Input contract for a later authorized export

Supply one local JSONL file or a directory of top-level `*.jsonl` files for one source and revision. Use one object per line with `source`, `revision`, native string `id`, document or family `group`, `split` and `target`. Use the same group key across related exports. Allowed split names are `train`, `validation`, `test` and `held-out`. Each non-synthetic row also needs a relative `image` under the index directory and its encoded `image_sha256`. Optional `crop` is [left, top, right, bottom] with exclusive right/bottom. See [fixture tests](../../tests/test_data_pipeline.py) for working examples.

| Adapter | Accepted local form and limits |
| --- | --- |
| synthetic_lines, synthetic_blocks | Printable ASCII, with LF for blocks. Fixed Pillow default font, 20 px, margin 12, spacing 6. Seed controls sampling. No web text retrieval or custom fonts |
| olmocr_pages | Pre-rendered PNG/JPEG with 1-based `page`, positive `dpi` and original `pdf_sha256`. The supplied PDF provenance requires human verification. No PDF acquisition or extraction |
| pubtabnet | Exact HTML target or a PubTabNet `html` object with structure tokens and aligned cell tokens. Conversion wraps the table and escapes cell text. The parser checks tag nesting and rectangular span coverage |
| unimer | `subset` must be `UniMER-1M`. Pair an image with LaTeX. Reject blank labels, unbalanced braces and obvious HTML. No TeX execution or mathematical equivalence claims. HME100K remains excluded |

These adapters expect local exports. Native upstream packaging, mapping to the reviewed export, visual correctness and real throughput still need validation per release. The [ledger](../DATA_SOURCE_LEDGER.md) keeps all real sources blocked. A reviewed JSON permission file must bind the exact export before any build. Missing permissions, invalid JSON, ambiguous keys or mixed revisions abort the build. Item failures such as missing images and invalid crops appear in the audit. Supported images are single-frame opaque PNG/JPEG up to 32 MiB and 16 million pixels. Targets are at most 256 KiB. Read rejection counts even if verification succeeds. An all-rejected input can produce a valid zero-shard audit.

## How the build works

1. [Input and provenance](../../src/smolocr/data/sources.py) · Sort canonical records before computing the index digest. The license record pins this digest, which serves as the synthetic source checksum. For a supplied image, record its original file checksum. The build ID covers the input and asset digests, permission, code content, environment, exclusion inputs and parameters. Record the checkout SHA and UTC time separately in the run log.
2. [Screening](../../src/smolocr/data/pipeline.py) · Choose the lowest SHA-256 ranks of [seed, sample ID] within the requested split. The cap counts attempts, including failures. The full local index is read and its assets hashed. Keep that export bounded. Check other supplied splits before selection. Keep fingerprints in memory, then render or read accepted items again to bound image memory.
3. [Leakage](../../src/smolocr/data/dedupe.py) · Check native IDs, document groups, raw images, full-page and crop pixels. Pass `--exclude-build PATH` repeatedly for other verified local builds. The checkout includes only the 50-crop Phase 0 manifest. For authorized local copies, `--benchmark-annotations PATH` checks the pinned **entire** v1.5 annotation digest and indexes page names and element IDs. `--benchmark-index PATH` adds JSONL entries with `revision`, `id`, `group`, `raw` (encoded SHA-256), `pixels` (see [pixel_hash](../../src/smolocr/data/validate.py)) and `phash` (16 lowercase hex digits). Coverage remains **uncleared** until an independent audit of the full benchmark, including images. Never train on OmniDocBench.
4. [Near matches](../../src/smolocr/data/dedupe.py) · Compare 64-bit ImageHash pHash values. `--phash-threshold` defaults to four differing bits. Review pairs in `candidates.json` with the source IDs and targets before any use. The pairwise scan is quadratic. After 10,000 listed pairs, the report counts unlisted pairs. Any unlisted pairs, unresolved matches or other-split errors leave review incomplete.
5. [Storage](../../src/smolocr/data/shards.py) · Each accepted [record](../../src/smolocr/data/schema.py) stores identity, target, hashes, dimensions, mode, transform, license and build. `image_relpath` joins the archive path to the internal PNG member. The default limits are 1,024 rows per Parquet/tar pair and 256 MiB per tar including padding. An oversized member is rejected. Parquet uses Zstandard. Measure real I/O before tuning these defaults.
6. [Recovery](../../src/smolocr/data/manifest.py) · Use a new output path on local Linux disk. After interruption, repeat the exact command. A directory lock limits concurrent writers. Committed pairs in the sibling `.partial` directory must match receipts and regenerated rows. Rebuild unfinished pairs, reopen every member and write `COMPLETE` last before renaming the directory. Completed builds are verified and reused. Changed inputs or options require a new path. Preserve damaged outputs for investigation. Checksums detect accidental changes. Keep the expected integrity hash in a separate trusted log to detect wholesale replacement.

The [tests](../../tests/test_data_pipeline.py) interrupt a Parquet write, completion marker and directory publication. They also corrupt a committed checkpoint and alter final files. The preflight and emission passes repeat on resume, while verified shard files are reused. No distributed locking, remote staging or production-scale recovery was tested.
