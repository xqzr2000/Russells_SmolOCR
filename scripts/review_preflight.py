"""Summarize the original three-update Colab preflight without rewriting its verdict."""

import argparse
import json
import math
import re
from pathlib import Path


def review(folder):
    environment = json.loads((folder / "environment.json").read_bytes())
    original = json.loads((folder / "summary.json").read_bytes())
    commit = environment["actual_sha"]
    if commit != environment["pinned_sha"] or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("unverified checkout")
    events = [
        json.loads(line) for line in (folder / "smoke_metrics.jsonl").read_bytes().splitlines()
    ]
    if len(events) != 4:
        raise ValueError("expected three updates and a terminal record")
    *updates, stop = events
    if stop.get("stop_reason") != "max_steps" or "train_loss" in stop:
        raise ValueError("missing terminal record")
    for step, event in enumerate(updates, start=1):
        loss = event.get("train_loss")
        if (
            event.get("step") != step
            or event.get("examples") != step
            or "stop_reason" in event
            or type(loss) not in (float, int)
            or not math.isfinite(loss)
        ):
            raise ValueError(f"bad update {step}")
    if any(stop[k] != updates[-1][k] for k in ("step", "examples", "tokens", "tiles")):
        raise ValueError("counter mismatch")
    return {
        "checkout": commit,
        "summary_sha_matches": original["repo_sha"] == commit,
        "original_status": original["overall_status"],
        "original_smoke_status": original["smoke_pass_3_steps"]["status"],
        "train_losses": [r["train_loss"] for r in updates],
        "peak_allocated_bytes": max(r["peak_allocated"] for r in updates),
        "peak_reserved_bytes": max(r["peak_reserved"] for r in updates),
        "last_checkpoint_reported_sha256": updates[-1]["saved"]["sha256"],
        "stop": stop,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(review(parser.parse_args().folder), indent=2, allow_nan=False))
