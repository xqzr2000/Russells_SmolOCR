"""Export per-image Phase 0B scores without any model output text. No network or inference.

Reads the unzipped private run folder, after checking it against the committed SHA-256 list,
and the committed audit. Prediction text never reaches the output: only listed columns are written.

    uv run python scripts/export_phase0b_scores.py RUN_FOLDER results/phase0b/scores.csv
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "phase0b_20261224T090641Z"
FIELDS = "model image_id task scoring scorable ned teds teds_s failure".split()


def row(model, image_id, task, scoring, error, scores):
    scores = scores or {}
    text = task == "text_block"
    return {
        "model": model,
        "image_id": image_id,
        "task": "text" if text else task,
        "scoring": scoring,
        "scorable": int(error is None),
        "ned": scores.get("normalized_edit_distance" if text else "latex_normalized_edit_distance"),
        "teds": scores.get("teds"),
        "teds_s": scores.get("teds_s"),
        "failure": error or "",
    }


def verify(folder):
    for line in (ROOT / f"results/phase0b/{RUN}.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")


def export(folder):
    audit = json.loads((ROOT / "results/phase0b/audit.json").read_text(encoding="utf-8"))
    for model in audit["original"]:
        report = json.loads((folder / model / "report.json").read_text(encoding="utf-8"))
        for r in report["samples"]:
            yield row(model, r["id"], r["type"], "original", r["error"], r["scores"])
    for r in audit["pass_a_details"]:
        yield row(
            r["model"], r["id"], r["task"], "wrapper_removed",
            r["diagnostic_error"], r["diagnostic_scores"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    verify(args.run_folder)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(export(args.run_folder))


if __name__ == "__main__":
    main()
