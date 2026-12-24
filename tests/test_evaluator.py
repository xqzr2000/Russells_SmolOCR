import hashlib
import json

import pytest

from smolocr.eval.evaluator import clean_latex, evaluate

TARGETS = {
    "text_block": "abc",
    "table": "<table><tr><td>cat</td></tr></table>",
    "formula": r"\[ x + y \]",
}
MANIFEST = {
    "crops": [
        {"id": k, "type": k, "target_sha256": hashlib.sha256(v.encode()).hexdigest()}
        for k, v in TARGETS.items()
    ]
}


def test_score_in_manifest_order():
    preds = [
        {"id": "formula", "raw": "$$x  + y$$"},
        {"id": "table", "raw": "<fcel>cut<nl>"},
        {"id": "text_block", "raw": "abd"},
    ]
    result = evaluate(MANIFEST, TARGETS, preds)
    text, table, formula = result["samples"]
    assert text["scores"] == {"normalized_edit_distance": 1 / 3}
    assert formula["scores"] == {"latex_normalized_edit_distance": 0}
    assert table["scores"]["teds"] == pytest.approx(1 - 1 / 6)
    assert table["scores"]["teds_s"] == 1.0
    assert table["raw"] == preds[1]["raw"]
    assert table["html"] == TARGETS["table"].replace("cat", "cut")
    assert table["format"] == "otsl"
    assert result["summary"]["table"]["conversion_rate"] == 1
    assert json.loads(json.dumps(result)) == result


def test_failures_are_visible():
    result = evaluate(
        MANIFEST,
        TARGETS,
        [
            {"id": "table", "raw": "<fcel>A<nl><lcel>"},
            {"id": "formula", "error": "OOM"},
        ],
    )
    text, table, formula = result["samples"]
    assert text["error"] == "Missing prediction"
    assert table["format"] == "otsl" and table["error"]
    assert formula["error"] == "OOM"
    assert result["summary"]["table"] == {
        "total": 1,
        "valid": 0,
        "failed": 1,
        "conversion_rate": 0,
        "converted": 0,
        "mean": {"teds": None, "teds_s": None},
    }


def test_unsupported_and_empty():
    result = evaluate(
        MANIFEST,
        TARGETS,
        [
            {"id": "table", "raw": "|cat|"},
            {"id": "text_block", "raw": ""},
            {"id": "formula", "format": "doctags", "raw": "<formula>x</formula>"},
        ],
    )
    assert result["summary"]["text_block"]["mean"]["normalized_edit_distance"] == 1
    assert "Unsupported" in result["samples"][1]["error"]
    assert result["summary"]["formula"]["failed"] == 1
    assert clean_latex(r"\( \frac{a}{b} \)") == r"\frac{a}{b}"


def test_ambiguous_runs_raise():
    with pytest.raises(ValueError, match="checksum"):
        evaluate(MANIFEST, dict(TARGETS, table="edited"), [])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(MANIFEST, TARGETS, [{"id": "table"}] * 2)
    with pytest.raises(ValueError, match="Unknown"):
        evaluate(MANIFEST, TARGETS, [{"id": "missing"}])


def test_mixed_coverage_means_and_tagged_formula():
    crops = [*MANIFEST["crops"], dict(MANIFEST["crops"][1], id="second")]
    result = evaluate(
        {"crops": crops},
        dict(TARGETS, second=TARGETS["table"]),
        [
            {"id": "table", "raw": TARGETS["table"]},
            {"id": "second", "raw": "<otsl>bad</otsl>"},
            {"id": "formula", "raw": "<formula>x</formula>"},
        ],
    )
    summary = result["summary"]["table"]
    assert summary["valid"] == summary["failed"] == 1
    assert summary["conversion_rate"] == 0.5
    assert summary["mean"] == {"teds": 1, "teds_s": 1}
    assert result["summary"]["formula"]["failed"] == 1
