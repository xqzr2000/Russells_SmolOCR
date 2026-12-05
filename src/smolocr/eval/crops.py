"""Build the OmniDocBench v1.5 crop list from ground-truth boxes (text blocks, tables, formulas).

The list is committed to results/ so every model reads exactly the same crops.
"""

from __future__ import annotations

ELEMENT_TYPES = ("text_block", "table", "formula")


def build_crop_list(annotations_path: str, per_type: int | None = 1000, seed: int = 0):
    raise NotImplementedError("Phase 0: crop list")
