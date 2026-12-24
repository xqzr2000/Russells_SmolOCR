"""Metrics: normalized edit distance (text, formula fallback) and TEDS (tables)."""

from __future__ import annotations

from functools import lru_cache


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
    """Ordered tree similarity on canonical tables. Invalid input raises ValueError.

    Unit insert/delete and tag/span changes. Otherwise cell rename costs normalized
    edit distance (zero for TEDS-S). Normalize by the larger descendant count.
    """
    # Keep plain edit distance available without installing the evaluation extra.
    from apted import APTED, Config
    from apted.helpers import Tree
    from lxml import etree

    from smolocr.eval.tables import parse_table

    # APTED tests node truthiness. Wrap lxml elements since leaves can test false.
    def tree(node):
        return Tree(node, *(tree(child) for child in node))

    cell_distance = lru_cache(maxsize=32768)(normalized_edit_distance)

    class TableCosts(Config):
        valuecls = float

        def rename(self, left, right):
            left, right = left.name, right.name
            if left.tag != right.tag or left.attrib != right.attrib:
                return 1.0
            if structure_only or left.text == right.text:
                return 0.0
            return cell_distance(left.text, right.text)

    pred, gt = parse_table(pred_html), parse_table(gt_html)
    if structure_only:
        for table in (pred, gt):
            for cell in table.iter("td"):
                cell.text = ""
    if etree.tostring(pred) == etree.tostring(gt):
        return 1.0
    size = max(sum(1 for _ in table.iterdescendants()) for table in (pred, gt))
    cost = APTED(tree(pred), tree(gt), TableCosts()).compute_edit_distance()
    return max(0.0, 1 - cost / size)
