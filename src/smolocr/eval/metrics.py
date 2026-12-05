"""Metrics: normalized edit distance (text, formula fallback) and TEDS (tables)."""

from __future__ import annotations


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, O(len(a) * len(b)) time, O(len(b)) memory."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalized_edit_distance(pred: str, gt: str) -> float:
    """Edit distance divided by the longer string's length: 0 is perfect, 1 is all wrong."""
    denom = max(len(pred), len(gt))
    return 0.0 if denom == 0 else edit_distance(pred, gt) / denom


def teds(pred_html: str, gt_html: str, structure_only: bool = False) -> float:
    """TEDS (tree-edit-distance similarity) on HTML tables. Phase 0: wrap the reference code."""
    raise NotImplementedError("Phase 0: TEDS / TEDS-S")
