"""Evaluation entry point: run one model on the committed OmniDocBench crop list and score it.

uv run modal run modal_apps/eval.py --model PaddlePaddle/PaddleOCR-VL --limit 50
"""

from __future__ import annotations

import modal
from common import APP_NAME, VOLUMES, hf_secret, image

app = modal.App(f"{APP_NAME}-eval", image=image)


@app.function(gpu="H100", timeout=4 * 3600, volumes=VOLUMES, secrets=[hf_secret])
def evaluate(model: str, limit: int | None = None) -> dict:
    # TODO Phase 0: load crops, run greedy decoding with the model's own prompts, convert tables
    # to HTML, score with smolocr.eval.metrics, write predictions and scores to results/.
    raise NotImplementedError(f"eval for {model}")


@app.local_entrypoint()
def main(model: str, limit: int = 50):
    print(evaluate.remote(model, limit))
