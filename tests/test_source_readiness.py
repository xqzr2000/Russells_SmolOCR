"""Offline safety checks for the Phase 1B review. No upstream samples."""

import json
import runpy
from pathlib import Path

import pytest

from smolocr.data.dedupe import MAX_PAIRS
from smolocr.data.schema import Rejected, digest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/phase1b-readiness"
metadata = runpy.run_path(str(ROOT / "scripts/check_source_metadata.py"))
probe = runpy.run_path(str(ROOT / "scripts/probe_review_pairs.py"))["probe"]


def test_inventory_rejects_ambiguous_or_incomplete_records():
    row = dict(rfilename="file", size=1, lfs=dict(size=1, sha256="1" * 64))
    for records in (
        [],
        [row, row],
        [{**row, "size": 3}],
        [{**row, "lfs": dict(size=1, sha256="x")}],
    ):
        with pytest.raises(ValueError):
            metadata["inventory"](records, "file")


def test_revision_mismatch_stops_report(tmp_path):
    (tmp_path / "fwblobs.json").write_text('{"id":"HuggingFaceFW/fineweb-edu","sha":"main"}')
    with pytest.raises(ValueError, match="Wrong release"):
        metadata["report"](tmp_path)


def test_frozen_metadata_check_catches_changed_page():
    crops = json.loads((ROOT / "results/phase0a-50.json").read_bytes())["crops"]
    pages = {"images/" + r["image_path"]: [1, r["image_sha256"]] for r in crops}
    assert metadata["compare_frozen"](pages) == 48
    pages[next(iter(pages))][1] = "0" * 64
    with pytest.raises(ValueError, match="Page digest"):
        metadata["compare_frozen"](pages)


def test_release_receipt():
    report = json.loads((RESULTS / "releases.json").read_bytes())
    assert report["status"] == "metadata_only"
    assert report["benchmark_coverage"] == "uncleared"
    assert report["training_cleared"] is False
    for key, (repo, sha, patterns) in metadata["RELEASES"].items():
        release = report["releases"][key]
        assert f"/{repo}/revision/{sha}?" in release["metadata_url"]
        for pattern in patterns:
            group = release["groups"][pattern]
            if pattern == "images/*":
                assert group["frozen_pages_matching_metadata"] == 48
                assert group["files"] == 1355
                continue
            files = group["path_to_size_and_published_sha256"]
            assert group["inventory_sha256"] == digest(files)
            assert group["bytes"] == sum(value[0] for value in files.values())
            assert group["files"] == len(files)


def test_review_queue_limit():
    case = probe(142, 0, collision=True)
    assert case["comparisons"] == case["candidates"] == 10011
    assert case["retained"] == MAX_PAIRS == 10000
    assert case["unlisted"] == 11
    assert probe(3, 2)["comparisons"] == 9


def test_pubtabnet_documentation_variants():
    pytest.importorskip("imagehash")
    from smolocr.data.sources import table_target

    structure = {"tokens": ["<tr>", "<td>", "</td>", "</tr>"]}
    cells = [{"tokens": ["A", "&", "B"]}]
    with pytest.raises(Rejected, match="invalid_html"):
        table_target({"html": {"structure": structure, "cell": cells}})
    assert table_target({"html": {"structure": structure, "cells": cells}}) == (
        "<table><tr><td>A&amp;B</td></tr></table>"
    )
