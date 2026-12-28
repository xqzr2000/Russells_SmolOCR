"""The public per-image table must reproduce the audited results and carry no output text."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = json.loads((ROOT / "results/phase0b/audit.json").read_text(encoding="utf-8"))
with (ROOT / "results/phase0b/scores.csv").open(newline="", encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))

FAILURES = {
    "",
    "Expected one isolated <otsl> DocTags table",
    "Ragged OTSL rows",
    "Text outside table cells",
    "Unsupported markup or invalid content after <fcel>",
    "Unsupported table format",
    "Unsupported tagged output for formula",
}


def select(model, task, scoring):
    return [
        r for r in ROWS if (r["model"], r["task"], r["scoring"]) == (model, task, scoring)
    ]


def mean(rows, column):
    values = [float(r[column]) for r in rows if r["scorable"] == "1"]
    return pytest.approx(fmean(values)) if values else None


def test_rows_cover_the_fixed_crops_without_output_text():
    crops = json.loads((ROOT / "results/phase0a-50.json").read_text(encoding="utf-8"))["crops"]
    assert list(ROWS[0]) == "model image_id task scoring scorable ned teds teds_s failure".split()
    assert Counter(r["scoring"] for r in ROWS) == {"original": 200, "wrapper_removed": 50}
    assert {r["failure"] for r in ROWS} == FAILURES
    for model in AUDIT["original"]:
        original = [r for r in ROWS if r["model"] == model and r["scoring"] == "original"]
        assert Counter((r["image_id"], r["task"]) for r in original) == Counter(
            (c["id"], c["type"].removesuffix("_block")) for c in crops
        )


@pytest.mark.parametrize("model", AUDIT["original"])
def test_original_means_match_audit(model):
    expected = AUDIT["original"][model]
    for task in ("text", "table", "formula"):
        rows = select(model, task, "original")
        assert sum(r["scorable"] == "1" for r in rows) == expected[f"{task}_valid"]
    assert expected["text_ned_lower_better"] == mean(select(model, "text", "original"), "ned")
    tables = select(model, "table", "original")
    assert expected["table_teds_higher_better"] == mean(tables, "teds")
    assert expected["table_teds_s_higher_better"] == mean(tables, "teds_s")
    formulas = select(model, "formula", "original")
    assert expected["formula_latex_ned_fallback"] == mean(formulas, "ned")


def test_wrapper_removed_means_match_audit():
    for model, tasks in AUDIT["diagnostic"].items():
        for task, expected in tasks.items():
            rows = select(model, task, "wrapper_removed")
            assert sum(r["scorable"] == "1" for r in rows) == expected["valid"]
            for metric, value in expected["mean"].items():
                assert value == mean(rows, metric if metric.startswith("teds") else "ned")
