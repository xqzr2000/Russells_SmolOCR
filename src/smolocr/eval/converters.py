"""Convert model table outputs to HTML before TEDS.

PaddleOCR-VL writes OTSL; SmolDocling writes DocTags with OTSL tables. docling-core can convert
both. Unit-test on known tables before any baseline number is recorded.
"""

from __future__ import annotations


def otsl_to_html(otsl: str) -> str:
    raise NotImplementedError("Phase 0: OTSL -> HTML")


def doctags_to_html(doctags: str) -> str:
    raise NotImplementedError("Phase 0: DocTags -> HTML")
