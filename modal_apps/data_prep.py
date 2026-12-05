"""CPU-only data prep: render synthetic text and convert olmOCR, PubTabNet and UniMER to shards.

uv run modal run modal_apps/data_prep.py --source synthetic_lines --n 1000
"""

from __future__ import annotations

import modal
from common import APP_NAME, DATA_DIR, VOLUMES, hf_secret, image

app = modal.App(f"{APP_NAME}-data", image=image)


@app.function(cpu=8, memory=16384, timeout=6 * 3600, volumes=VOLUMES, secrets=[hf_secret])
def prepare(source: str, n: int) -> str:
    # TODO Phase 1: render or download, perceptual-hash against OmniDocBench, write parquet shards.
    raise NotImplementedError(f"data prep for {source} into {DATA_DIR}")


@app.local_entrypoint()
def main(source: str, n: int = 1000):
    print(prepare.remote(source, n))
