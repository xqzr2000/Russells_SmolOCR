"""Check public reading copies and saved metrics without running archived cells."""

import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/colab-2026-12-29"


def test_archive_integrity():
    for line in (RUN / "published.sha256").read_text().splitlines():
        checksum, name = line.split("  ")
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum, name
    for folder, count in (("pack-a", 10), ("pack-b-v2", 8)):
        with ZipFile(RUN / f"{folder}.zip") as archive:
            rows = archive.read(f"{folder}/SHA256SUMS").decode().splitlines()
            assert len(rows) == count and len(archive.namelist()) == count + 1
            for row in rows:
                checksum, name = row.split("  ")
                raw = archive.read(f"{folder}/{name}")
                assert hashlib.sha256(raw).hexdigest() == checksum
                copy = RUN / folder / name
                if copy.exists():
                    assert copy.read_bytes() == raw


def test_reading_copies_keep_outputs_without_launching_anything():
    copies = sorted((ROOT / "notebooks" / RUN.name).glob("*.ipynb"))
    assert [p.name[:2] for p in copies] == ["06", "07", "08"]
    for path, count in zip(copies, (7, 6, 9), strict=True):
        notebook = json.loads(path.read_bytes())
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        if path.name.startswith("08"):
            guard = cells.pop()
            assert ast.unparse(ast.parse("".join(guard["source"]))) == "CONFIRM_UNASSIGN = False"
        assert [c["execution_count"] for c in cells] == list(range(1, count + 1))
        for cell in cells:
            assert not ast.parse("".join(cell["source"])).body
            assert cell["outputs"]


def test_failed_run_retains_three_updates_and_stop_event(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.review_preflight import review

    report = review(RUN / "pack-b-v2")
    assert report == json.loads((RUN / "review/step2-reviewed.json").read_bytes())
    assert report["original_status"] == "FAIL"
    assert len(report["train_losses"]) == report["stop"]["step"] == 3
    assert report["stop"]["stop_reason"] == "max_steps"
