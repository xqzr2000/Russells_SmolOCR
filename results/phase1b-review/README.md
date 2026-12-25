# Phase 1B · Can we fix a label without losing its history?

**December 25, 2026 UTC.** Codex built and tested the [fictional review app](../../marimo/01_labeling.py) on CPU following [PR #22](https://github.com/xqzr2000/Russells_SmolOCR/pull/22), merged at [50b7d6c](https://github.com/xqzr2000/Russells_SmolOCR/commit/50b7d6cb88ff136e42dcf4b6818fa0804287b9c0). Russell and ChatGPT chose this workflow in the [Phase 1B plan](../../docs/PHASE_1B_RESEARCH_PLAN.md). Russell ran [the iPhone check](#russells-iphone-check) on December 24, 2026, Pacific time.

[Try it locally](../../marimo/README.md) · [Worked example](../../notebooks/README.md#why-keep-a-wrong-answer) · [Queue and transactions](../../src/smolocr/review/store.py) · [UI](../../src/smolocr/review/ui.py) · [Checksums](checksums.sha256)

## One wrong number, two sessions

The [generator](../../src/smolocr/review/fixtures.py) draws four examples per source family. Each set includes upright and tilted cards. The names identify simulated groups only. No upstream text or images were sampled.

The [browser script](../../scripts/check_review_browser.py) logged in over loopback, filtered by source and group, zoomed a picture and saved a reason. It checked the SQLite record after a tap, undid the tap, and checked the record count after each original judgment. The formula screenshot shows the next challenge. The picture ends in 81 and the answer ends in 82.

<img src="phone.png" alt="Chromium touch viewport with a fictional equation, four voting buttons and undo" width="320">

After the repeats, the script closed the mobile browser context. A new desktop context authenticated separately and found the judgments in the same database. It tried invalid HTML, checked that saving was unavailable, and proposed changing a table cell from 35 to 34. A second view confirmed that exact proposal. The original stayed at 35. The final event referenced the proposal and recorded `confirmed_quarantined`. [See the desktop comparison](desk.png).

| Scripted action | Events | New unique judgments retained |
| --- | ---: | ---: |
| First tap and undo | 2 | 0 |
| First pass | 20 | 20 |
| Blind repeats of 10% | 2 | 0 |
| Proposal and confirmation | 2 | 0 |
| **Total** | **26** | **20** |

The test intentionally clicks prescribed buttons, including Correct on some incorrect answers. It exercises the workflow. It provides no estimate of accuracy, human agreement, speed or source quality. The real inspection gate of 200 unique examples per task remains open.

## Why we checked the database as well as the screen

An early button rendered but the click left no event. The marimo registry keeps weak references, so the app now retains each control while its card is live. After that change the event appeared but the old card stayed visible. Allowing the reactive cell to respond to its own state update fixed the advance. A screenshot alone would have missed both failures.

A storage test also uncovered an empty sandbox `.git` directory above temporary storage. We now check for a repository HEAD or worktree pointer. The [18 tests](../../tests/test_review.py) include permissions, deterministic order, skips and blind repeats, undo across sessions, conflicting edits, restricted markup and backup integrity. A changed event hash late in a restore rolls back earlier inserts. Neither confirmed proposals nor backups confer training rights.

## Reproduce

The [original manifest at the PR #23 merge](https://github.com/xqzr2000/Russells_SmolOCR/blob/f06c1c95623a050e02a4581c5ec94e36067fc99a/results/phase1b-review/checksums.sha256) records the earlier paths. The current manifest tracks the relocated notebook and stylesheet and the browser script’s updated launch path. The notebook, stylesheet, backend and screenshots retain their original hashes.

Use Linux with uv, Python 3.12, a local Chromium executable and Playwright's Python package. Run from the repository root with port 2719 free. The browser script uses the checkout's `.venv/bin/marimo` and an isolated temporary directory. It creates a random password, starts the app on 127.0.0.1 and stops it afterward. Use an empty output directory for fresh screenshots. The saved PNGs record this run and may differ across browsers.

```bash
uv sync --locked --extra data --extra review
uv run --locked --extra data --extra review pytest -q -rs
uv run --locked ruff check .
sha256sum -c results/phase1b-review/checksums.sha256
# Use a Python with Playwright installed and chromium on PATH.
python -u scripts/check_review_browser.py --screenshots "$(mktemp -d)"
```

We used Python 3.12.14 on Debian 13 x86-64, uv 0.13.9, marimo 0.26.1, SQLite 3.53.1, Pillow 13.0.0, lxml 6.2.1, pytest 9.2.0, Ruff 0.17.6, Playwright 1.62.0 and Chromium 156.0.8078.79. The test used a 390 × 844 touch viewport and a fresh 1280 × 960 desktop context. The capture command used `--screenshots results/phase1b-review`.

| Check | Result | Wall seconds | CPU seconds | Max RSS KiB |
| --- | --- | ---: | ---: | ---: |
| Browser | 26 events, 36,864 database bytes | 25.676 | 22.783 | 147,112 |
| pytest with data and review | 170 passed, 1 optional Torch skip in 9.88s | 11.238 | 10.595 | 249,564 |
| Ruff | All checks passed! | 0.056 | 0.054 | 19,712 |

All exited 0. We measured wall time with Python's monotonic clock and collected CPU time and max RSS via Linux `wait4`. Max RSS represents the largest individual process. Peak combined memory, peak temporary disk and local CPU billing were unmeasured. No real source or model assets, Colab, Drive or GPU use. Additional H100 spend **USD 0**.

## Russell's iPhone check

**December 24, 2026, Pacific time (December 25, 04:25 to 04:42 UTC).** Russell reviewed the 20 fictional cards on his iPhone over home Wi-Fi. He shared the app's backup export, which stays outside Git because it holds reviewer history. Two of [his screenshots](../../marimo/README.md#what-a-review-looks-like) are in the marimo guide.

The [fixture generator](../../src/smolocr/review/fixtures.py) makes the label wrong by one on two of each source's four cards, so every card has a known answer. Claude scored the export against that answer.

| What the export shows | Count |
| --- | ---: |
| Original judgments, no skips or undos | 20 |
| Matched the known answer | 19 |
| Wrong labels caught | 9 of 10 |
| Correct labels marked Incorrect | 0 of 10 |
| Blind repeats that agreed with the first pass | 2 of 2 |
| Proposed corrections, each giving the number in the image | 9 of 9 |
| Proposals confirmed in a Verification pass | 1 of 9 |

**The one miss** was the tilted table card `pubtabnet-2`. The image shows 81 pens and the label says 82. It was marked Correct two seconds after the previous card. Neither blind repeat drew this card, so the repeat could not catch it.

**What else the export shows.** The first 20 judgments took about six and a half minutes. The judgments, both repeats and the first proposal came from one session recorded as `local-reviewer`. The other eight proposals came from a second session recorded as `Russell`, so `SMOLOCR_REVIEWER` was set only for the second. Every event stayed quarantined with `training_cleared` false.

This is one reviewer on fictional cards with an answer key, so it checks that the workflow runs on a real phone. It does not measure real label quality or agreement between people. The device model, iOS version and whether the second session ran on WSL2 were not recorded. Eight proposals still wait for a Verification pass.
