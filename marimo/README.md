# marimo notebooks · Review fictional OCR labels on a phone and desktop

[Browser evidence](../results/phase1b-review/README.md) · [Learning guide](../notebooks/README.md#why-keep-a-wrong-answer) · [App](01_labeling.py) · [Queue](../src/smolocr/review/store.py) · [Tests](../tests/test_review.py)

This folder holds SmolOCR's local [marimo](https://marimo.io) notebooks. Today it has one: a review app where a person checks whether an OCR label matches its image. This page explains what marimo is, why we use it and how to run the app.

| Notebook | What it shows | Run |
| --- | --- | --- |
| [`01_labeling.py`](01_labeling.py) | NB01 · Judge fictional OCR labels, repeat a blind sample and verify proposed corrections | `just label-app` |

- **On this computer** run `just label-app`. Sign in at `http://127.0.0.1:2719` with the password shown in your terminal. [Details](#start-on-your-computer).
- **On your phone** follow the [WSL2 setup](#try-iphone-safari-after-merge), then run `just label-app-lan` on the PC. Use the printed address on trusted home Wi-Fi. HTTP is unencrypted. Use fictional data only.
- **To edit locally** run `just nb` or `just nb marimo/01_labeling.py`. Stop the running app with Ctrl+C before switching modes.

**Scope** · One reviewer, 20 locally drawn examples, no real documents. Python and SQLite run on one machine. The phone is a browser. Each tab has a session ID and all tabs share the same queue. Use one active tab at a time.

## What is marimo?

marimo is an open-source notebook for Python. Three ideas matter here.

- **A notebook is a plain `.py` file.** Git diffs, Ruff and code review work on it like any other Python file.
- **Cells react to each other.** When a value changes, such as a button press or a dropdown choice, every cell that reads that value runs again. No hidden state is left over from running cells out of order.
- **The same file runs as an app.** `marimo edit` opens the notebook with its code for development. `marimo run` serves only the interface in a browser, so the notebook becomes a small web app. `just nb` uses the first and `just label-app` uses the second.

[SideKick's labeling guide](https://github.com/xqzr2000/YouTube-SideKick/blob/main/docs/labeling-app-guide.md#marimo-in-five-ideas) explains the reactive model in five ideas, with a 150-line example app.

## Why we use it

- **SideKick already proved the pattern.** Russell's [YouTube SideKick](https://github.com/xqzr2000/YouTube-SideKick) project labels its data in a marimo app. The [Phase 1B plan](../docs/PHASE_1B_RESEARCH_PLAN.md) asked us to reuse that pattern: a tested Python and SQLite backend with a thin, mobile-friendly marimo interface. Decision 12 in that plan was to build and test it on fictional examples before any real pilot.
- **The app lives next to the code.** SideKick's guide points out that a marimo notebook is a Python program with an interface, so there is no separate frontend to write or keep in sync. In SmolOCR the decisions sit in [`store.py`](../src/smolocr/review/store.py) and [`ui.py`](../src/smolocr/review/ui.py), and the notebook only lays out cards and buttons.
- **A phone can review over home Wi-Fi.** Because marimo serves a browser page, one command shares it with a password on the home network. The plan calls for quick judgments on an iPhone and text, HTML and LaTeX corrections on a Windows 11 desktop.
- **A small custom app fits the job.** SideKick's guide notes that tools like Label Studio, Prodigy and Argilla suit large teams and standard tasks, while a small app suits private data and a queue that follows your own evaluation. SmolOCR's plan needs blind repeats, locked originals and quarantined corrections. That these would be harder in a ready-made tool is our reading, not a recorded decision.
- **The same folder and commands across projects.** In [PR #24](https://github.com/xqzr2000/Russells_SmolOCR/pull/24) Russell chose SideKick's conventions: notebooks in `marimo/`, numbered entry points and `just` recipes.

Building the app taught us two things about marimo itself. A button needs a live Python reference or its click is lost, and a cell does not rerun after its own state update. [The browser results](../results/phase1b-review/README.md#why-we-checked-the-database-as-well-as-the-screen) explain both fixes.

## What a review looks like

Russell took these two screenshots during his [iPhone check](../results/phase1b-review/README.md#russells-iphone-check) on December 24, 2026. Each card shows the image on top and the label under "Does this match the image?". The counter shows how many cards are judged.

<table>
  <tr>
    <td width="50%"><img src="assets/review-formula-correct.png" alt="SmolOCR review card on a phone. The image shows y = x squared + 12 and the label reads y = x^2 + 12. Buttons for Correct, Incorrect, Uncertain, Skip and Undo." width="300"></td>
    <td width="50%"><img src="assets/review-text-wrong-label.png" alt="SmolOCR review card on a phone. The image reads Studio inventory, Shelf 34, Ink refills. The label reads Shelf 35." width="300"></td>
  </tr>
  <tr>
    <td><b>A label that matches.</b> The image and the rendered label both read y = x² + 12, so the answer is Correct. This is card 8 of 20.</td>
    <td><b>A label that is wrong.</b> The image says Shelf 34, but the label says Shelf 35. Tap Incorrect, then propose 34 later on desktop. The <a href="../src/smolocr/review/fixtures.py">fixture generator</a> adds one to the label on two of each source's four cards on purpose.</td>
  </tr>
</table>

Both numbers in the second card look valid, and a format check would pass either one. That is why a person compares the label with the picture. [Why keep a wrong answer?](../notebooks/README.md#why-keep-a-wrong-answer) walks through the same mistake on a table.

## Start on your computer

On Linux or Windows 11 WSL2, install [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/man/en/). If you already have uv, `uv tool install rust-just` provides the `just` command. Run from the repository root. The [recipes](../justfile) use the locked `review` extra for marimo, Pillow and lxml.

```bash
export SMOLOCR_REVIEW_DIR="$HOME/.local/state/smolocr/fiction-v1"
export SMOLOCR_REVIEWER="Russell"
just label-app
```

The exports are optional. The folder shown is the default. Set the reviewer to your name or leave it unset for `local-reviewer`. Open `http://127.0.0.1:2719` and use the password shown in the interactive terminal. Press Ctrl+C to stop. The local and LAN commands share the same database. If you previously chose a custom folder, keep using that path. No migration is needed.

Like [SideKick](https://github.com/xqzr2000/YouTube-SideKick/tree/main/marimo), the [launcher](../src/smolocr/review/launch.py) creates a password on first use and reuses it. It honors an existing private `password` file in the review directory. To rotate the password, stop the server and move that file to a private backup location before restarting. Keep passwords out of logs and screenshots.

Use a directory on the Linux filesystem outside Git, Drive and shared or synced folders. The directory needs mode 0700 and the database and password file need mode 0600. The app checks Git roots, common Drive names, ownership and permissions. It cannot detect every sync mount. A new empty private directory starts a separate exercise. Keep old ledgers if the build changes.

Use `just nb` only for notebook development. Use only the run commands for reviewing on a phone.

## Try iPhone Safari after merge

**Only on password-protected, trusted home Wi-Fi.** HTTP is unencrypted, including the password and session. Use only these fictional cards. No public tunnels, port forwarding, personal documents or real pilot samples. Keep SideKick on its own port 2718.

1. Follow [SideKick's WSL2 instructions](https://github.com/xqzr2000/YouTube-SideKick/blob/main/docs/setup-windows-wsl2.md#8-label-from-another-device-on-your-network-the-chromebook) for mirrored networking on supported Windows 11 systems. Add `networkingMode=mirrored` under `[wsl2]` in `%UserProfile%\.wslconfig`. Save work before `wsl --shutdown` in PowerShell. Reopen WSL, return to the checkout and repeat the local setup.
2. Stop the loopback server. Find the PC's private Wi-Fi IPv4 address with `ipconfig` in PowerShell. In WSL use `ip -4 addr` to check the address is available. If a Hyper-V rule is needed, use an administrator PowerShell window and limit the source to the phone's current Wi-Fi IP from Settings → Wi-Fi → ⓘ. Replace the example IP.

```powershell
New-NetFirewallHyperVRule -Name "SmolOCRReview" -DisplayName "SmolOCR fictional review" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 2719 -RemoteAddresses 192.168.1.42 -Action Allow
```

3. In the same WSL shell, start the LAN app. The launcher looks up the local route and binds one private IPv4 address on port 2719. If WSL or a VPN selects the wrong interface, stop the app and set the PC’s actual Wi-Fi address explicitly.

```bash
just label-app-lan
# Alternative with an explicit PC address
SMOLOCR_LAN_IP=192.168.1.23 just label-app-lan
```

4. Enter the entire URL in Safari, e.g. `http://192.168.1.23:2719`. Log in. Check portrait fit, zoom and pan, reason selection, one-tap save, undo, advance and resume. Check that the blind pass hides earlier choices. Close the phone tab and open the same URL on desktop for corrections. Record device, iOS version and any issues. Keep passwords and addresses out of the report.
5. Stop with Ctrl+C. If you created the rule, remove it with `Remove-NetFirewallHyperVRule -Name "SmolOCRReview"` in administrator PowerShell. If access fails, check the two addresses, port, firewall, Wi-Fi isolation and mirrored mode. Keep the firewall enabled.

## How the queue works

- **Review.** Compare the image and answer. Tap the picture to zoom. Open Source for markup. Optionally select a reason before tapping Correct, Incorrect, Uncertain or Skip. Otherwise the action is the reason. Skip advances without adding a unique inspection. Undo reverses the latest vote in this session and pass, even if you switch filters. A new pass locks the previous one.
- **Filters.** Each of five source families has two examples in each of the fictional random and difficult groups. Those groups demonstrate sampling categories. They carry no evidence about the actual sources. A filter changes which pending card appears next. Clear filters to finish the whole queue.
- **Blind repeat.** After all originals, the backend sorts judged IDs by a fixed seeded hash and selects 10%, rounded to the nearest whole card with halves rounded up. Twenty judged cards give two repeats. Fewer than five give none. Earlier decisions, reasons and edit controls are hidden. The same reviewer can still remember a card. The repeat measures consistency, and contributes zero new unique examples.
- **Corrections.** After repeats, select a card and compare the locked original, your edit and its live preview. Save a proposal. Use the Verification tab for a separate pass. Confirm or return it for revision. Confirmed proposals remain quarantined. No action updates training shards. Simultaneous stale votes fail. Competing proposals are logged as conflicts and leave the active proposal intact. Refresh a stale tab.
- **Preview limits.** Text is escaped. HTML accepts bare table, tr, th and td elements with plain text and regenerates the markup. Simple LaTeX arithmetic supports powers and subscripts, such as `x^{2}`. Commands and links are excluded. Check the source too. A rendered preview cannot establish semantic accuracy.

## Verify a local backup

With `SMOLOCR_REVIEW_DIR` exported as above, this optional check exports the event history, then replays it into a new private test directory. The receiving build must reproduce the same fictional image and label hashes. For later restores, keep the expected SHA-256 separately. A checksum detects changes relative to a trusted copy. It cannot authenticate the sender.

```bash
.venv/bin/python - <<'PY'
import os
import tempfile
from pathlib import Path
from smolocr.data.schema import sha
from smolocr.review.store import Review

root = Path(os.environ["SMOLOCR_REVIEW_DIR"])
raw = Review(root).export()
expected = sha(raw)
backup = root / f"{expected}.json"
with backup.open("xb") as stream:
    stream.write(raw)
with tempfile.TemporaryDirectory(dir=root) as folder:
    copy = Review(folder)
    copy.restore(backup.read_bytes(), expected)
    assert copy.export() == raw
print("Verified", expected)
PY
```

Run this once per new export. An existing file is protected against overwrite. Restores require an empty destination. The export contains reviewer history and proposed text. Keep it local and private.

The [Colab notebooks and learning guide](../notebooks/README.md) stay in `notebooks/`.
