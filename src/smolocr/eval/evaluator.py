"""Score a single run against a manifest. Inputs and results are JSON-compatible."""

from __future__ import annotations

import hashlib
import json
from statistics import fmean

from smolocr.eval.converters import detect_table_format, table_to_html
from smolocr.eval.crops import ELEMENT_TYPES
from smolocr.eval.metrics import normalized_edit_distance, teds

_METRICS = {
    "text_block": ("normalized_edit_distance",),
    "table": ("teds", "teds_s"),
    "formula": ("latex_normalized_edit_distance",),
}


def clean_latex(value: str) -> str:
    """Remove one matching math delimiter pair and collapse whitespace. No CDM."""
    value = value.strip()
    for start, end in [("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")]:
        if value.startswith(start) and value.endswith(end) and len(value) >= len(start + end):
            value = value[len(start) : -len(end)]
            break
    return " ".join(value.split())


def _score(row, target):
    task, raw = row["type"], row["raw"]
    if not isinstance(raw, str):
        raise ValueError("Expected a prediction string")
    if not isinstance(row["format"], str):
        raise ValueError("Expected a format string")
    if task == "table":
        if row["format"] == "auto":
            row["format"] = detect_table_format(raw)
        html = row["html"] = table_to_html(raw, row["format"])
        return {"teds": teds(html, target), "teds_s": teds(html, target, structure_only=True)}
    expected = "text" if task == "text_block" else "latex"
    if row["format"] == "auto" and raw.lstrip().startswith(
        ("<doctag>", "<otsl>", "<formula>", "<text>")
    ):
        raise ValueError(f"Unsupported tagged output for {task}")
    if row["format"] not in ("auto", expected):
        raise ValueError(f"Expected {expected} output")
    row["format"] = expected
    if task == "formula":
        raw, target = clean_latex(raw), clean_latex(target)
    return {_METRICS[task][0]: normalized_edit_distance(raw, target)}


def _summary(rows, task):
    group = [row for row in rows if row["type"] == task]
    valid = [row["scores"] for row in group if row["error"] is None]
    result = {
        "total": len(group),
        "valid": len(valid),
        "failed": len(group) - len(valid),
        "mean": {
            key: fmean(scores[key] for scores in valid) if valid else None for key in _METRICS[task]
        },
    }
    if task == "table":
        converted = sum("html" in row for row in group)
        result["converted"] = converted
        result["conversion_rate"] = converted / len(group) if group else None
    return result


def evaluate(manifest: dict, references: dict[str, str], predictions: list[dict]) -> dict:
    """Join by id, reject ambiguous runs, retain raw predictions and individual errors.

    Inputs are the two outputs of load_feasibility or build_manifest, plus a list of
    {id, raw, format?} or {id, error} records. Missing predictions are failures.
    """
    crops = manifest["crops"]
    ids = {c["id"] for c in crops}
    if not crops or len(ids) != len(crops) or references.keys() != ids:
        raise ValueError("Expected one reference per unique crop ID")
    by_id = {}
    for pred in predictions:
        key = pred["id"]
        if key not in ids or key in by_id:
            raise ValueError(f"Unknown or duplicate prediction ID: {key}")
        by_id[key] = pred

    rows = []
    for crop in crops:
        key = crop["id"]
        target = references[key]
        if hashlib.sha256(target.encode()).hexdigest() != crop["target_sha256"]:
            raise ValueError(f"Reference checksum mismatch: {key}")
        pred = by_id.get(key, {"error": "Missing prediction"})
        row = {
            "id": key,
            "type": crop["type"],
            "raw": pred.get("raw"),
            "format": pred.get("format", "auto"),
            "error": pred.get("error"),
            "scores": None,
        }
        if row["error"] is None:
            try:
                row["scores"] = _score(row, target)
            except ValueError as exc:
                row["error"] = str(exc)
        rows.append(row)

    encoded = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    return {
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "summary": {task: _summary(rows, task) for task in ELEMENT_TYPES},
        "samples": rows,
    }
