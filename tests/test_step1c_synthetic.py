"""Original procedural fixtures, no pretrained assets or external data."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from smolocr.data import procedural, synthetic
from smolocr.data.schema import sha
from smolocr.data.validate import validate_target
from smolocr.model.tokens import image_layout

POLICY = Path("configs/preprocessing.yaml")


def test_plan_isolates_families_and_covers_every_layout():
    specs = procedural.build_specs()
    assert len(set(s.sample_id for s in specs)) == len(specs) == 1200
    seen = set()
    for name, quota in procedural.SPLIT_QUOTAS.items():
        split = [s for s in specs if s.split == name]
        assert len(split) == quota
        assert sum(s.layout_kind != "single" for s in split) >= quota * 0.30
        for task, families in procedural.FAMILIES.items():
            items = [s for s in split if s.task == task]
            ids = {s.family_id for s in items}
            assert ids == {f["family_id"] for f in families[name]}
            assert not ids & seen
            seen.update(ids)
            assert {s.layout_kind for s in items} == procedural.LAYOUT_SIZES.keys()


def test_deterministic_manifest_and_pixel_linkage(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    a, b = [synthetic.generate_dataset(d, POLICY, max_attempts=30) for d in (first, second)]
    manifest = (first / "manifest.jsonl").read_bytes()
    assert sha(manifest) == a["manifest_sha256"] == b["manifest_sha256"]
    assert a["accepted_total"] == 30
    assert a["rejected_total"] == 0
    assert len(a["tag_examples"]) == 65
    assert sum(c["train"] > 0 for c in a["tag_examples"].values()) == 9
    assert a["splits"]["train"]["multi_tile_fraction"] == 0.5
    tables = []
    for line, spec in zip(
        manifest.splitlines(), procedural.build_specs(max_attempts=30), strict=True
    ):
        row = json.loads(line)
        path = first / row["image_relpath"]
        assert sha(path.read_bytes()) == row["image_sha256"]
        img, target, _ = procedural.render_sample(spec)
        with Image.open(path) as saved:
            assert saved.mode == "RGB" and saved.size == spec.target_wh
            assert saved.tobytes() == img.tobytes()
        validate_target(target, spec.task)
        assert target == row["target"] and sha(target.encode()) == row["target_sha256"]
        tags = [t for t, _ in image_layout(*img.size)[::2]]
        assert row["tags"] == tags and row["emitted"] == len(tags)
        assert row["positions"]["answer"] == len(target.encode())
        if spec.task == "table":
            tables.append("colspan" in target)
    assert any(tables) and not all(tables)
    with pytest.raises(FileExistsError):
        synthetic.generate_dataset(first, POLICY, max_attempts=1)


def test_rejections_and_limits(tmp_path, monkeypatch):
    for kwargs in (
        {"max_attempts": 1201},
        {"max_attempts": 0},
        {"max_wall_seconds": 3601},
        {"max_bytes": 10 * 1024**3 + 1},
        {"max_wall_seconds": float("nan")},
    ):
        with pytest.raises(ValueError):
            synthetic.generate_dataset(tmp_path / "bad", POLICY, **kwargs)
    stats = synthetic.generate_dataset(tmp_path / "small", POLICY, max_attempts=1, max_bytes=1)
    assert stats["stop_reason"] == "disk_limit" and stats["output_bytes"] == 0
    monkeypatch.setattr(
        synthetic, "render_sample", lambda spec: (Image.new("RGB", spec.target_wh), "X", {})
    )
    stats = synthetic.generate_dataset(tmp_path / "blank", POLICY, max_attempts=1)
    assert stats["rejection_reasons"] == {"blank_image": 1}
    assert not list((tmp_path / "blank").rglob("*.png"))
    monkeypatch.setattr(
        synthetic,
        "render_sample",
        lambda spec: (procedural.render_sample(spec)[0], "x" * 4096, {"font": "fixture"}),
    )
    stats = synthetic.generate_dataset(tmp_path / "overflow", POLICY, max_attempts=1)
    assert stats["rejection_reasons"] == {"context_overflow": 1}


def test_reject_duplicate_across_splits(tmp_path, monkeypatch):
    train = procedural.build_specs(max_attempts=1)[0]
    val = replace(train, split="validation", family_id="val_text_library", sample_id="duplicate")
    monkeypatch.setattr(synthetic, "build_specs", lambda *_: [train, val])
    monkeypatch.setattr(synthetic, "render_sample", lambda _: procedural.render_sample(train))
    stats = synthetic.generate_dataset(tmp_path / "duplicate", POLICY)
    assert stats["accepted_total"] == 1 and stats["rejection_reasons"] == {"split_overlap": 1}


def test_font_refuses_clipping():
    with pytest.raises(ValueError, match="text_does_not_fit"):
        procedural.fit_font(["very long line"], 24, 10)


def test_wall_stop_preserves_completed_rows(tmp_path, monkeypatch):
    clock = iter([0, 0, 0, 2, 2])

    monkeypatch.setattr(synthetic, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    out = tmp_path / "partial"
    stats = synthetic.generate_dataset(out, POLICY, max_attempts=3, max_wall_seconds=1)
    assert stats["stop_reason"] == "wall_limit" and stats["attempted_total"] == 1
    assert len((out / "manifest.jsonl").read_bytes().splitlines()) == 1
