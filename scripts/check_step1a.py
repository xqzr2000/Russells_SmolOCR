"""Tiny CPU-only replay entrypoint for local or Colab use."""

import argparse
import json
from pathlib import Path

import torch

from smolocr.data.schema import digest
from smolocr.model.runner import Limits, Revisions, Runner
from smolocr.model.tiny import build, fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-after", type=int)
    args = parser.parse_args()
    cfg = Limits(**json.loads(args.config.read_text()))
    torch.set_num_threads(1)
    model = build(torch.float32)
    train = [(fixture(True), "ab"), (fixture(), "c")]
    validation = [(fixture(color="green"), "d")]
    manifest = digest([(i.audit["f32_sha256"], a) for i, a in train + validation])
    revisions = Revisions("tiny-siglip2-7", "tiny-llama-7", "byte-fixture-v1", manifest)
    runner = Runner(model, train, validation, cfg, revisions)
    runner.run(
        resume=args.resume,
        pause_after=args.pause_after,
        emit=lambda record: print(json.dumps(record), flush=True),
    )


if __name__ == "__main__":
    main()
