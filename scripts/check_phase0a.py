"""Offline self-check on local v1.5 annotations. Prints no reference content."""

import argparse
import math
from pathlib import Path

from lxml import etree

from smolocr.eval.crops import MANIFEST_SHA256, load_feasibility
from smolocr.eval.evaluator import evaluate
from smolocr.eval.metrics import teds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    fixed = Path(__file__).resolve().parents[1] / "results/phase0a-50.json"
    manifest, targets = load_feasibility(args.annotations, fixed)
    replay = [{"id": key, "raw": value} for key, value in targets.items()]
    report = evaluate(manifest, targets, replay)
    if report["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("Manifest hash mismatch")

    tables = 0
    for row in report["samples"]:
        perfect = 1.0 if row["type"] == "table" else 0.0
        if row["error"] or any(v != perfect for v in row["scores"].values()):
            raise ValueError(f"Reference replay failed for {row['id']}")
        if row["type"] != "table":
            continue
        # Adding one character to one cell has a known fractional edit cost.
        root = etree.fromstring(row["html"].encode())
        cell = root.find("tr/td")
        cell.text = "z" + (cell.text or "")
        changed = etree.tostring(root, encoding="unicode")
        size = len(root.findall("tr")) + len(root.findall("tr/td"))
        expected = 1 - 1 / (len(cell.text) * size)
        if not math.isclose(teds(changed, row["html"]), expected) or (
            teds(changed, row["html"], structure_only=True) != 1
        ):
            raise ValueError(f"Table perturbation failed for {row['id']}")
        tables += 1
    print("Manifest SHA-256", report["manifest_sha256"])
    print(f"Reference replays passed {len(replay)}, single-cell perturbations passed {tables}")


if __name__ == "__main__":
    main()
