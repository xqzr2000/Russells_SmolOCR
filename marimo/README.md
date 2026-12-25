# marimo notebooks

SmolOCR's local [marimo](https://marimo.io) notebooks are plain Python files. Run these [just](https://just.systems) commands from the repository root with uv installed.

| Notebook | What it shows | Run |
| --- | --- | --- |
| [`01_labeling.py`](01_labeling.py) | NB01 · Judge fictional OCR labels, repeat a blind sample and verify proposed corrections | `just label-app` |

- **On this computer** run `just label-app`. Sign in at `http://127.0.0.1:2719` with the password shown in your terminal.
- **On your phone** follow the [WSL2 setup](../docs/review-app.md#try-iphone-safari-after-merge), then run `just label-app-lan` on the PC. Use the printed address on trusted home Wi-Fi. HTTP is unencrypted. Use fictional data only.
- **To edit locally** run `just nb` or `just nb marimo/01_labeling.py`. Stop the running app with Ctrl+C before switching modes.

Both review commands share the existing local SQLite history. The [review guide](../docs/review-app.md) covers passwords, storage and backups. The [Colab notebooks and learning guide](../notebooks/README.md) stay in `notebooks/`.
