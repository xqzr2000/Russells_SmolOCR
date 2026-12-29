# What the Colab summaries missed

[Results](../README.md) · [Work through the two bugs](../../notebooks/README.md#8-what-did-the-summary-leave-out) · [Colab handoff](phase1-step2-handoff.md) · [Source hashes](originals.sha256)

On December 29, Russell and the Gemini Colab agent ran notebooks 06–08 at [32bc4d8](https://github.com/xqzr2000/Russells_SmolOCR/commit/32bc4d817d9276bb6c06187e403bdcda0c5a1951). The CPU generator reported a clean run. The GPU notebook reported a crash. **Both summaries left out something important.** Codex checked the exported records and tested the later fixes on CPU. [PR #43](https://github.com/xqzr2000/Russells_SmolOCR/pull/43) and [PR #44](https://github.com/xqzr2000/Russells_SmolOCR/pull/44) merged after these Colab runs.

| Record | What to inspect | What it establishes |
| --- | --- | --- |
| [06 · CPU restart](../../notebooks/colab-2026-12-29/06_SmolOCR_Step1A_CPU_Replay_reviewed.ipynb) | [Save, pause, restore and stop events](step1a-events.jsonl) | A second process restored the same checkpoint and reached update three. |
| [07 · Pack A](../../notebooks/colab-2026-12-29/07_SmolOCR_PackA_Phase1Complete_CPU_reviewed.ipynb) | [Prototype statistics](pack-a/step1c_manifest_stats.json) and [revised counts](review/step1c-summary.json) | The number of task examples stayed fixed while their content changed. |
| [08 · Pack B v2](../../notebooks/colab-2026-12-29/08_SmolOCR_PackB_Step2_Preflight_GPU_v2_reviewed.ipynb) | [Failed summary](pack-b-v2/summary.json), [four events](pack-b-v2/smoke_metrics.jsonl) and [independent reading](review/step2-reviewed.json) | The L4 completed three updates. The notebook failed. SmolOCR accuracy remains unknown. |

## 06 · What a checksum can tell us

The CPU run passed 265 tests, skipped 18 offline checks and passed Ruff. Compare the first and third rows of the [event log](step1a-events.jsonl). Both contain the same SHA-256 beginning `d2ff04e4`. That tells us the second process picked up the right checkpoint. To see whether the interruption changed training, the [CPU restart test](../../tests/test_step1a.py) compares the resumed result with three uninterrupted updates, including optimizer state and next-token scores. These tiny models saw colored blocks.

## 07 · Four layouts, one formula family

![The prototype's four training previews use different page shapes. Every expression begins with SUM.](pack-a/contact_formula.png)

The preview suggests a question. Did the selection of four pictures just happen to pick four sums? The [prototype source in Pack A](pack-a.zip) settles it. Every third training example was a formula. The same remainder that picked a formula also picked its template. That made a different family impossible.

| Check | Colab prototype, notebook 07 | Revised generator, local CPU |
| --- | ---: | ---: |
| Accepted / attempted | 1,200 / 1,200 | 1,200 / 1,200 |
| Text / table / formula, all splits | 401 / 401 / 398 | 401 / 401 / 398 |
| Linear / fraction / sum, training only | 0 / 0 / 266 | 89 / 89 / 88 |
| Training / validation / test examples with multiple tiles | 396 / 99 / 99 | 395 / 95 / 95 |
| Distinct spatial tags seen | 5 | 9 |
| Length measurement | Simulated UTF-8 bytes for text | Verified base tokenizer |

The original family counts follow from the prototype's indexing over 800 training examples. The full original manifest was absent. The revised counts come from [the local run](review/step1c-summary.json). The new [generator](../../src/smolocr/data/procedural.py) rotates families within a task, varies merged cells independently and includes long strips of four local tiles. Nine of the 65 registered tags are reachable under the current cap. A tag appearing in an image does not show that training updated it.

See the [text](pack-a/contact_text.png) and [table](pack-a/contact_table.png) previews, [generator tests](../../tests/test_step1c_synthetic.py) and [reproduction notes](../../docs/STEP1C_FIXTURES.md). Independent Colab replay of the revision is pending. Exact split checks do not rule out near-duplicates or establish benchmark isolation.

## 08 · Three updates and a fourth row

The [summary](pack-b-v2/summary.json) reports `CRASH`, no losses and zero peak memory. Cell 7 had already written the following [records](pack-b-v2/smoke_metrics.jsonl). Counts and time are cumulative.

| Event | Step | Tiles | Supervised tokens | Loss | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Update | 1 | 1 | 8 | 3.648890 | 0.879 |
| Update | 2 | 2 | 12 | 7.305770 | 2.649 |
| Update | 3 | 5 | 16 | 7.950718 | 4.551 |
| Stop at the step limit | 3 | 5 | 16 | — | 6.210 |

The fourth row repeats the last step number. The notebook tried to read a loss from it, raised `KeyError: train_loss` and left the memory fields at their defaults. The measured peaks were **5.72 GiB allocated and 5.94 GiB reserved** on an [NVIDIA L4](pack-b-v2/gpu_profile.json). The checkout in [environment.json](pack-b-v2/environment.json) matches notebook 08, cell 3. The summary's `repo_sha` accidentally holds the vision weights' digest.

There was also a genuine [preprocessing failure](pack-b-v2/tokenizer_parity.log). A 17-tile prompt exceeded the 4,096-position budget before an answer could begin. The code now logs the rejected example while keeping it out of generation and training. The local CPU review passed all 17 preprocessing tests. See the [preflight review](../../docs/STEP2_PREFLIGHT_REVIEW.md), [combined suite](review/combined-cpu.log) and [separate historical replay](review/historical-cpu.log).

**Did the model learn to read?** Each step used a different input. One crop displayed the word “Formula” while its target was a fraction. The notebook used a temporary vision wrapper and supplied answers to compute loss. It never asked the model to generate an answer from an image alone. Neither the three losses nor the peak memory answers the OCR question.

## Verify the archive

The [sanitized Pack A](pack-a.zip) and [sanitized Pack B v2](pack-b-v2.zip) contain the run files and historical patch proposals. The first Pack B ZIP held only an empty directory. Its name and hash are in [the seven-file inventory](originals.sha256). The separate notebook 06 Drive bundle was unavailable. The public event excerpt comes from its saved output.

Codex verified 10/10 Pack A and 8/8 Pack B v2 checksums before redaction. The public copies omit private storage paths, widget state, environment dumps and launch instructions. Historical source is commented out. The two long Python strings in notebook 07 are preserved in the Pack A patch. The handoff is an edited account of the export. Earlier notebooks and original private files remain unchanged. No weight, checkpoint, prepared dataset or held-out prediction is distributed.

From the repository root, verify the **published** bytes and recalculate the L4 event summary with the Python standard library.

```bash
dir=results/colab-2026-12-29
sha256sum -c "$dir/published.sha256"
python scripts/review_preflight.py "$dir/pack-b-v2" | diff -u "$dir/review/step2-reviewed.json" -
```

The private hashes identify the source exports. Each public ZIP has its own checksums for the files inside. Colab compute units and successful runtime release remain unverified. Reported Modal spend was USD 0.
