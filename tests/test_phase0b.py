"""Synthetic regression cases for the opt-in Phase 0B replay."""

import hashlib

import pytest

from smolocr.eval.evaluator import evaluate
from smolocr.eval.phase0b import unwrap_v1

QWEN = "qwen3_5_0_8b"
SMOL = "smoldocling_256m_crop"
HTML = "<table><tr><td>A</td></tr></table>"
LOC = "<loc_0><loc_0><loc_500><loc_500>"
END = "<end_of_utterance>"
FENCE = f"```html\n{HTML}\n```"
TABLE = f"<otsl>{LOC}<fcel>A<nl></otsl>{END}"
FORMULA = f"<formula>{LOC}a < b</formula>{END}"


def score(task, target, raw):
    crop = {
        "type": task,
        "id": "sample",
        "target_sha256": hashlib.sha256(target.encode()).hexdigest(),
    }
    return evaluate({"crops": [crop]}, {"sample": target}, [{"id": "sample", "raw": raw}])[
        "samples"
    ][0]


@pytest.mark.parametrize(
    "model,task,raw,target",
    [
        (QWEN, "table", FENCE, HTML),
        (SMOL, "table", TABLE, HTML),
        (SMOL, "formula", FORMULA, "a < b"),
    ],
)
def test_replay_does_not_change_baseline(model, task, raw, target):
    original = score(task, target, raw)
    assert original["error"] and original["raw"] == raw
    adapted = unwrap_v1(model, task, " " + raw + "\n")
    assert unwrap_v1(model, task, adapted) == adapted
    scores = score(task, target, adapted)["scores"]
    if task == "table":
        assert scores == {"teds": 1, "teds_s": 1}
    else:
        assert scores == {"latex_normalized_edit_distance": 0}


@pytest.mark.parametrize(
    "model,task,raw",
    [
        (QWEN, "table", "Answer " + FENCE),
        (QWEN, "table", FENCE + FENCE),
        (QWEN, "table", FENCE.replace(HTML, HTML + HTML)),
        (QWEN, "table", FENCE[:-1]),
        (SMOL, "table", TABLE + " trailing text"),
        (SMOL, "table", TABLE.removesuffix(END) + TABLE),
        (SMOL, "table", TABLE + END),
        (SMOL, "formula", FORMULA.replace("a < b", " ")),
        (SMOL, "formula", FORMULA.replace(LOC, "")),
        (SMOL, "formula", FORMULA.replace("a < b", "<text>x</text>")),
        (SMOL, "formula", FORMULA.removesuffix(END) + FORMULA),
        (SMOL, "text_block", FORMULA),
        (QWEN, "formula", FORMULA),
        ("paddleocr_vl", "table", FENCE),
    ],
)
def test_ambiguous_or_out_of_scope_output_is_unchanged(model, task, raw):
    assert unwrap_v1(model, task, raw) == raw


@pytest.mark.parametrize(
    "model,raw,reason",
    [
        (QWEN, FENCE.replace("<td>A</td>", "A"), "Text outside table cells"),
        (SMOL, TABLE.replace("<nl>", "<nl><fcel>B<ecel><nl>"), "Ragged OTSL rows"),
        (SMOL, TABLE.split("</otsl>")[0], "Expected one isolated"),
        (SMOL, TABLE.replace("<fcel>A", "<fcel><ecel>"), "invalid content after <fcel>"),
    ],
)
def test_structural_failures_stay_visible(model, raw, reason):
    sample = score("table", HTML, unwrap_v1(model, "table", raw))
    assert reason in sample["error"]
    assert sample["scores"] is None
