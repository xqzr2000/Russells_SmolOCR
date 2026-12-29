"""Offline 6B image contract and audit checks. No model assets needed."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from smolocr.data.schema import digest, sha
from smolocr.preprocessing import Policy
from smolocr.preprocessing.images import geometry, prepare_image

REPORT = Path("results/phase1b-preprocessing/diagnostic.json")


@pytest.fixture
def policy():
    return Policy.load()


def test_frozen_contract(policy):
    assert policy.per_tile == 256
    assert policy.prefixes == {"text": "OCR:\n", "table": "Table:\n", "formula": "Formula:\n"}
    assert policy.local_caps == dict(text=4, table=4, formula=4)
    for changes in [
        dict(local_caps={**policy.local_caps, "text": 0}),
        dict(local_caps={"table": 1}),
        dict(max_side=2049),
        dict(model={**policy.model, "merge": 4}),
        dict(prefixes={**policy.prefixes, "text": "OCR:\\n"}),
        dict(rescale=1.0),
        dict(interpolation="bicubic"),
    ]:
        with pytest.raises(ValueError):
            replace(policy, **changes)


@pytest.mark.parametrize("width,count", [(511, 1), (512, 1), (513, 3), (1024, 3)])
def test_no_forced_enlargement_or_dropped_edge(policy, width, count):
    image = Image.new("RGB", (width, 512), "black")
    image.putpixel((width - 1, 511), (255, 0, 0))
    out = prepare_image(image, "text", policy)
    assert out.audit["scale"] == "1"
    assert out.audit["resized_wh"] == [width, 512]
    assert out.pixels.shape == (count, 3, 512, 512)
    assert out.pixels.dtype == np.float32 and out.pixels.flags.c_contiguous
    assert out.audit["f32_sha256"] == sha(out.pixels.tobytes())
    x = (width - 1) % 512
    assert out.pixels[-1, :, 511, x].tolist() == [1, -1, -1]
    if x < 511:
        assert np.all(out.pixels[-1, :, :, x + 1:] == 1)
    if count == 1:
        assert out.audit["tags"] == ["<|global_image|>"]
        assert out.audit["local_count"] == 0


@pytest.mark.parametrize("color", [(0, 0, 0), (255, 255, 255), (128, 128, 128), (0, 128, 255)])
def test_normalize_overview_locals_and_pad(policy, color):
    out = prepare_image(Image.new("RGB", (1024, 256), color), "table", policy)
    assert out.audit["overview_box"] == [0, 0, 512, 128]
    assert out.audit["padding_ltrb"] == [0, 0, 0, 256]
    for i, h in enumerate((128, 256, 256)):
        for c, value in enumerate(color):
            assert np.allclose(out.pixels[i, c, :h], value / 127.5 - 1, atol=1e-7, rtol=0)
        assert (out.pixels[i, :, h:] == 1).all()


def test_tile_order_and_reconstruction(policy):
    image = Image.new("RGB", (513, 513))
    for i, point in enumerate(((0, 0), (512, 0), (0, 512), (512, 512))):
        image.putpixel(point, (i, 42, 99))
    out = prepare_image(image, "formula", policy)
    assert out.audit["tags"] == [
        "<|global_image|>", "<row_1_col_1>", "<row_1_col_2>", "<row_2_col_1>", "<row_2_col_2>",
    ]
    assert out.rgb[0].tobytes() == image.resize((512, 512), Image.Resampling.BILINEAR).tobytes()
    restored = Image.new("RGB", (1024, 1024))
    for box, tile in zip(out.audit["local_boxes"], out.rgb[1:], strict=True):
        restored.paste(tile, tuple(box))
    assert restored.crop((0, 0, 513, 513)).tobytes() == image.tobytes()
    assert out.audit == prepare_image(image, "formula", policy).audit


def test_per_task_cap_applies_before_context(policy):
    policy = replace(policy, local_caps={"text": 4, "table": None, "formula": 2})
    page = (1024, 1536)
    assert geometry(page, "text", policy) == ((683, 1024), Fraction(2, 3), ["local_cap"])
    assert geometry(page, "table", policy) == (page, 1, [])
    assert geometry(page, "formula", policy) == ((512, 768), Fraction(1, 2), ["local_cap"])
    assert geometry((4096, 32), "text", policy) == ((2048, 16), Fraction(1, 2), ["max_side"])
    assert geometry((1, 4096), "text", policy)[0] == (1, 2048)
    assert geometry((4096, 4096), "text", policy)[2] == ["max_side", "local_cap"]
    for cap in (1, 2, 3, 4, 7, 16):
        cfg = replace(policy, local_caps={**policy.local_caps, "text": cap})
        for w, h in [(33, 92), (513, 1024), (2301, 750), (5000, 4000), (800, 4100)]:
            (x, y), scale, _ = geometry((w, h), "text", cfg)
            assert 1 <= x <= min(w, 2048) and 1 <= y <= min(h, 2048)
            assert ((x + 511) // 512) * ((y + 511) // 512) <= cap
            assert abs(w * scale - x) <= 1 and abs(h * scale - y) <= 1


def test_bilinear_content_survives_page_cap(policy):
    data = np.arange(1536 * 1024 * 3, dtype=np.uint8).reshape((1536, 1024, 3))
    page = Image.fromarray(data)
    out = prepare_image(page, "text", policy)
    resized = page.resize((683, 1024), Image.Resampling.BILINEAR)
    assert out.audit["resized_wh"] == [683, 1024]
    assert out.audit["legibility_risk"]
    assert out.audit["local_count"] == 4
    assert out.audit["overview_box"] == [0, 0, 342, 512]
    assert out.rgb[1].tobytes() == resized.crop((0, 0, 512, 512)).tobytes()
    assert out.rgb[2].crop((0, 0, 171, 512)).tobytes() == resized.crop((512, 0, 683, 512)).tobytes()
    assert np.all(out.pixels[2, :, :, 171:] == 1)


def test_bad_images(policy):
    with pytest.raises(ValueError, match="dimensions"):
        geometry((0, 512), "text", policy)
    with pytest.raises(ValueError, match="RGB"):
        prepare_image(Image.new("RGBA", (1, 1)), "text", policy)
    with pytest.raises(ValueError, match="unknown"):
        prepare_image(Image.new("RGB", (1, 1)), "unknown", policy)


def test_saved_attempts(policy):
    report = json.loads(REPORT.read_bytes())
    assert report["training_cleared"] is False and report["benchmark_coverage"] == "uncleared"
    rows = report["observed_cpu"]["attempts"]
    assert len(rows) == 16
    assert [rows[f"page-{cap}"]["sequence"]["positions"]["total"]
            for cap in ("uncapped", "4", "2")] == [4805, 4291, 3777]
    assert rows["join"]["joined_ids"] != rows["join"]["separate_ids"]
    for row in rows.values():
        info, seq = row["image"], row["sequence"]
        assert info["task"] == seq["task"]
        assert info["policy_sha256"] == seq["policy_sha256"]
        assert row["reference_max_abs_error"] <= 1e-6
        if seq["reason"] in ("empty_target", "reserved_marker"):
            assert seq["positions"] is None
            continue
        counts = seq["positions"]
        assert counts["tags"] == len(info["rgb_sha256"]) == info["emitted"]
        assert counts["placeholders"] == info["emitted"] * policy.per_tile
        assert counts["total"] == sum(counts[k] for k in (
            "bos", "tags", "placeholders", "prefix", "answer", "eos"
        ))
        assert (seq["reason"] == "context_overflow") == (counts["total"] > 4096)
        labels = [i for i, n in row["supervised_runs"] for _ in range(n)]
        # Reconstruct the full input independently, including rejected overflows.
        tags = [49153]
        if info["local_count"]:
            rows_n, cols_n = info["grid_rc"]
            tags += [49154 + 8*r + c for r in range(rows_n) for c in range(cols_n)]
        image_ids = [token for tag in tags for token in [tag] + [49152] * 256]
        ids = [0, *image_ids, *seq["prefix_ids"], *labels]
        assert len(ids) == counts["total"] and digest(ids) == seq["input_sha256"]
        assert len(labels) == counts["answer"] + 1 and labels[-1] == 0
        assert digest([-100] * seq["answer_start"] + labels) == seq["labels_sha256"]


def test_ablation_matches_only_its_configured_width(policy):
    from smolocr.config import load_config

    model = load_config("configs/ablation_360m.yaml")["model"]
    ablation = replace(policy, model=model)
    assert (model["language_model"], model["lm_hidden"]) == ("HuggingFaceTB/SmolLM2-360M", 960)
    assert ablation.fingerprint != policy.fingerprint
    for bad in (
        {**policy.model, "lm_hidden": 960},
        {**model, "lm_hidden": 2048},
        {**model, "language_model": "unreviewed"},
        {**model, "vision_hidden": 768},
    ):
        with pytest.raises(ValueError, match="dimensions or backbone"):
            replace(policy, model=bad)
