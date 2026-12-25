# Review fictional OCR labels on a phone and desktop

[Browser evidence](../results/phase1b-review/README.md) · [Learning guide](../notebooks/README.md#why-keep-a-wrong-answer) · [App](../apps/review.py) · [Queue](../src/smolocr/review/store.py) · [Tests](../tests/test_review.py)

**Scope** · One reviewer, 20 locally drawn examples, no real documents. The app follows [SideKick's labeling pattern](https://github.com/xqzr2000/YouTube-SideKick/blob/main/docs/labeling-app-guide.md). Python and SQLite run on one machine. The phone is a browser. Each tab has a session ID and all tabs share the same queue. Use one active tab at a time.

## Start on your computer

In Linux or Windows 11 WSL2, use the merged checkout and uv. The `review` extra installs marimo, Pillow and lxml. Choose a private directory on the Linux filesystem outside Git, Drive and shared or synced folders. The app checks Git roots, common Drive names, ownership and permissions. It cannot detect every sync mount.

```bash
uv sync --locked --extra review
umask 077
export SMOLOCR_REVIEW_DIR="$HOME/.local/state/smolocr/fiction-v1"
export SMOLOCR_REVIEWER="Russell"
mkdir -p "$SMOLOCR_REVIEW_DIR"
password_file="$SMOLOCR_REVIEW_DIR/password"
.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(18))' > "$password_file"
cat "$password_file"
.venv/bin/marimo -q run apps/review.py --headless --host 127.0.0.1 --port 2719 \
  --token --token-password-file "$password_file"
```

Keep the printed password private. This creates a new random password each time you run the block. Open `http://127.0.0.1:2719` and sign in. Use **run** mode and keep the token enabled. Stop with Ctrl+C. The private directory needs mode 0700 and the database mode 0600. Restarting with the same directory resumes the saved queue. A new empty private directory starts a separate exercise. Keep old ledgers if the build changes.

## Try iPhone Safari after merge

**Only on password-protected, trusted home Wi-Fi.** HTTP is unencrypted, including the password and session. Use only these fictional cards. No public tunnels, port forwarding, personal documents or real pilot samples. Keep SideKick on its own port 2718.

1. Follow [SideKick's WSL2 instructions](https://github.com/xqzr2000/YouTube-SideKick/blob/main/docs/setup-windows-wsl2.md#8-label-from-another-device-on-your-network-the-chromebook) for mirrored networking on supported Windows 11 systems. Add `networkingMode=mirrored` under `[wsl2]` in `%UserProfile%\.wslconfig`. Save work before `wsl --shutdown` in PowerShell. Reopen WSL, return to the checkout and repeat the local setup.
2. Stop the loopback server. Find the PC's private Wi-Fi IPv4 address with `ipconfig` in PowerShell. In WSL use `ip -4 addr` to check the address is available. If a Hyper-V rule is needed, use an administrator PowerShell window and limit the source to the phone's current Wi-Fi IP from Settings → Wi-Fi → ⓘ. Replace the example IP.

```powershell
New-NetFirewallHyperVRule -Name "SmolOCRReview" -DisplayName "SmolOCR fictional review" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 2719 -RemoteAddresses 192.168.1.42 -Action Allow
```

3. From the same WSL shell, bind only to the PC's private address. Substitute the actual address below. Check the printed port is available before starting.

```bash
.venv/bin/marimo -q run apps/review.py --headless --host 192.168.1.23 --port 2719 \
  --token --token-password-file "$password_file"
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

The following optional check exports the event history, then replays it into a new private test directory. The receiving build must reproduce the same fictional image and label hashes. For later restores, keep the expected SHA-256 separately. A checksum detects changes relative to a trusted copy. It cannot authenticate the sender.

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
