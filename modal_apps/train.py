"""Training entry point: smoke test, Stage 1, Stage 2 and the ablation, chosen by config.

    uv run modal run modal_apps/train.py --config configs/smoke.yaml

Rules: one H100, no region pinning, a hard timeout and max_samples, checkpoints every 30 minutes.
"""

from __future__ import annotations

import modal
from common import APP_NAME, CKPT_DIR, VOLUMES, hf_secret, image

app = modal.App(f"{APP_NAME}-train", image=image)


@app.function(gpu="H100", timeout=24 * 3600, volumes=VOLUMES, secrets=[hf_secret])
def train(config_path: str) -> dict:
    from smolocr.config import load_config

    cfg = load_config(f"/root/{config_path}")
    # TODO Phase 2: budget guard -> build model -> data loader -> loop with 30-minute checkpoints
    # to f"{CKPT_DIR}/{cfg['name']}", resume from latest.pt, stop at cfg["max_samples"].
    raise NotImplementedError(f"training loop for {cfg['name']} (checkpoints in {CKPT_DIR})")


@app.local_entrypoint()
def main(config: str = "configs/smoke.yaml"):
    print(train.remote(config))
