# Phase 1B · Does a rejection spend an attempt?

**Yes.** Codex stopped a local CPU rehearsal on a blank ninth example, then resumed it. The [resumed run](resumed.json) finished with the same 25 attempts, 23 measured lengths, 22 stored examples and **32 matching file hashes** as the [uninterrupted run](receipt.json). The three rejected items stayed in the audit. There was no replacement draw.

**December 25, 2026 UTC** · [Implementation 8c2b106](https://github.com/xqzr2000/Russells_SmolOCR/commit/8c2b106a2eb628fac5e955a40b904c2cd0c5be0b) based on [ecc67c2](https://github.com/xqzr2000/Russells_SmolOCR/commit/ecc67c2d258063f7ef1866420594570ac40a7bb7), merge of [PR #25](https://github.com/xqzr2000/Russells_SmolOCR/pull/25). [Research plan](../../docs/PHASE_1B_RESEARCH_PLAN.md) · [Worked example](../../notebooks/README.md#which-examples-count) · [Tests](../../tests/test_pilot.py) · [Unexecuted notebook](../../notebooks/phase1b/04_SmolOCR_Phase1B_Guarded_CPU.ipynb)

**Five real sources blocked. Zero authorized attempts.** The [preflight record](plan.json) lists candidate revisions and published byte counts from the [readiness review](../phase1b-readiness/README.md). No input, acquisition, extraction or transfer path exists for those candidates. Their yield and defect rates remain unknown. No external samples or model assets, Drive, Colab, GPU or Modal use. Additional Modal cost **USD 0**. Local CPU billing unmeasured.

## Trace the counts

The [fixture schedule](../../src/smolocr/pilot/plan.py) uses seed 17. For each family we ranked 100 invented IDs by a digest of seed, family and ID, then took three without replacement. Two deliberately chosen diagnostics followed. These are engineering test cases. The pictures contain geometric marks and their labels exercise validators. They cannot teach OCR or measure its accuracy.

| Stage and fictional family | Random kept / attempts | Diagnostic kept / attempts | Diagnostic outcome |
| --- | ---: | ---: | --- |
| 1 · synthetic_lines | 3/3 | 2/2 | Width 512 to 513 adds 514 positions |
| 2 · synthetic_blocks | 3/3 | 1/2 | Blank target rejected before counting |
| 2 · olmocr_pages | 3/3 | 2/2 | One overflow retained at full length |
| 2 · pubtabnet | 3/3 | 1/2 | Invalid HTML rejected before counting |
| 2 · unimer | 3/3 | 1/2 | Both lengths counted, repeated image rejected |

[All 25 rows](rows.jsonl) preserve identity, group, hashes, layout, full component counts when measurable, stratum and disposition. For generated fixtures the original record is the canonical fixture JSON and the original image is the generated PNG. The group key is a pixel digest. Real document families require independent provenance. The [meter](../../src/smolocr/measurement.py) uses bytes for tokens and a simulated grid. No actual tokenizer, image tags or processor parity has been verified.

The [summary](summary.json) reports each source within its stage and stratum separately. The [statistics](../../src/smolocr/pilot/report.py) use nearest ranks on measurable attempts before duplicate screening. The joint counts separate one tile from multiple tiles, and answers below 3,000 simulated positions from those at or above it. This diagnostic boundary comes from the page-length hypothesis. With just two page diagnostics, p50 is 3,005 and p90, p95, p99 and max all pick 4,805. One exceeds 4,096 by 709. We cannot estimate population tails from these cases.

**Review remains open.** We compared all 300 unordered image pairs across the 25 attempts, including rejects. The [66 candidates](pairs.jsonl) at pHash distance ≤4 touch 22 attempts. A similar diagonal pattern creates many matches. No one judged those pairs. The [collision control](../../tests/test_pilot.py) enumerates all 10,011 pairs of 142 identical fingerprints, including 11 beyond the [older preview cap](../phase1b-readiness/README.md#cpu-stress-check). The pilot keeps every pair. Phase 1A behavior is unchanged. Only the 50 frozen IDs and associated page metadata seed the benchmark check. No full page and region index, document families, cross-build or other-split coverage exists here. Training stays blocked.

## Stops and recovery

- [Preflight](../../src/smolocr/pilot/plan.py) requires the exact five fixture scopes, split, mapping, rights and zero external bytes. Quotas can be zero. Each source allows at most 100 attempts across both strata, at most 500 overall. The Linux check requires 512 MiB available memory and estimates disk needs including a worst-case pair count. This memory floor is a fixture precaution, with no evidence yet for real inputs.
- The [supervisor](../../src/smolocr/pilot/runner.py) locks a new local directory. A subprocess timeout enforces the remaining 3,600-second preparation allowance. The clock includes preflight, worker startup, measurement, screening, packing and file hashing through preparation, excluding idle pauses and final receipt publication. An append-only writer checks free space and the 10 GiB limit before every write, including the receipt. It reserves filesystem blocks for buffered output and directory growth. Use dedicated local storage. This measures the pilot directory only, without an OS-wide quota.
- Only a deliberate, verified pause permits continuation. A changed plan, damaged file, timeout or abrupt stop blocks reuse. Preserve failed output for investigation. No automated retries. The tests include a sleeping subprocess stopped by a one-second deadline, an exhausted cumulative clock, insufficient RAM and a refused write. The 500-item boundary was checked by scheduling only.
- The [worker](../../src/smolocr/pilot/_worker.py) buffers at most 20 kept fixtures per diagnostic Parquet/tar pair. It checks image and label hashes and reads back file hashes. The tests independently reopen every member and compare the retained rows, labels and PNG digests. These diagnostic shards include pending pairs and overflow cases. They have no training clearance.

## Local cost and reproducibility

The uninterrupted [receipt](receipt.json) recorded **1.733 s** for 25 attempts (14.42 attempts/s). Measurement took 0.735 s, screening and reporting 0.0054 s, packing 0.336 s and worker checksum verification 0.00086 s. Startup, preflight and supervisor overhead also contribute to elapsed time. Linux peak resident memory was 149,684 KiB for the worker and 69,240 KiB for the supervisor. The peaks may occur at different times. Shards occupied 107,172 file bytes. The directory used 331,776 allocated bytes before the receipt and 335,872 including it. No transfer was timed.

Run from a Linux checkout on local disk. For exact build-dependent bytes use the implementation commit above and the [recorded environment](plan.json), Debian 13 x86-64, Python 3.12.14, uv 0.13.9, Pillow 13.0.0 and PyArrow 26.0.1. The evidence directory arrived in a later commit. Check its hashes on the PR or merged branch.

```bash
(cd results/phase1b-pilot && sha256sum -c checksums.sha256)
work=$(mktemp -d)
uv run --locked --extra data python -m smolocr.pilot "$work/full"
uv run --locked --extra data python -m smolocr.pilot "$work/full" --fixtures
uv run --locked --extra data python -m smolocr.pilot "$work/full" --verify
uv run --locked --extra data python - "$work" <<'PY'
from pathlib import Path
import sys
from smolocr.pilot.runner import run, verify
base = Path(sys.argv[1])
a, b = base / "full", base / "resume"
run(b, pause_after=9)
run(b, resume=True)
first, second = verify(a)["files"], verify(b)["files"]
names = set(first) - {"plan.json"}
assert len(names) == 32 and all(first[k] == second[k] for k in names)
PY
uv run --locked --extra data pytest -q -rs
uv run --locked --extra data --extra review pytest -q -rs
uv run --locked ruff check .
```

All 25 attempt files, four shard files, row and pair logs and summary matched. The two plans differed only in free disk and available RAM. The saved excerpts omit the individual attempt files and shard payloads. Use a new full build for the directory verifier. The build ID includes the Git revision, so later commits change row and Parquet hashes. Compare the summary and pairs first. The [checksums](checksums.sha256) protect the saved excerpts against accidental edits.

Both full suites reported **213 passed and one optional Torch skip**, in 19.60 s and 18.75 s respectively. Ruff lint passed. Formatting checks passed on the new Python files and notebook. A repository-wide formatting check flagged existing Markdown examples in the image guide and notebook guide. They remain unchanged.

During development the worker changed the dictionary it needed to hash when rebuilding typed scopes. Copying the plan before conversion fixed serialization. A timeout test also intercepted Git's untimed call. It now targets timed work and a separate test exercises a real child timeout. The CLI run and verification prints had different JSON key orders. Their parsed receipts agreed.

**Next decision.** The notebook defaults off. It expects a clean preconfigured local checkout, the separately confirmed merged SHA matching both HEAD and the local origin/main ref, and Russell’s CPU authorization and rate note. An offline ref can be stale. Check GitHub first. The notebook can rehearse only generated fixtures. A real pilot needs source-specific permissions, a reviewed bounded input path, genuine component checks, the phone test and a new execution decision. [Current handoff](../../agent-handoff/HANDOFF.md)
