"""Regressions from the L4 preflight, using only tiny random weights and local RGB."""

from dataclasses import replace

import pytest
from PIL import Image

from smolocr.model.tiny import StandIn, build, fixture
from smolocr.preprocessing import Policy
from smolocr.preprocessing.images import prepare_image
from smolocr.preprocessing.sequence import Assembler


def test_oversized_prompt_is_audited_but_never_generated_or_batched():
    pytest.importorskip("torch")
    from smolocr.preprocessing.loss import collate

    policy = Policy.load()
    policy = replace(policy, local_caps={**policy.local_caps, "table": None})
    assembler = Assembler(StandIn(), policy)
    image = prepare_image(Image.new("RGB", (2048, 2048)), "table", policy)
    example = assembler.assemble(image, "<table><tr><td>7</td></tr></table>")
    assert example.audit["reason"] == "context_overflow"
    assert example.audit["positions"]["tags"] == 17
    assert example.audit["positions"]["placeholders"] == 4352
    assert example.audit["positions"]["excess"] == len(example.input_ids) - 4096
    with pytest.raises(ValueError, match="no room for generation"):
        assembler.prompt(image)
    with pytest.raises(ValueError, match="rejected"):
        collate([example], policy)


def test_fixed_siglip_receives_nchw_and_trains_only_adapter():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import SiglipVisionConfig, SiglipVisionModel

    model = build(torch.float32)
    model.vision = (
        SiglipVisionModel(
            SiglipVisionConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                image_size=512,
                patch_size=16,
            )
        )
        .requires_grad_(False)
        .eval()
    )
    pixels = fixture(split=True).pixels
    expected = model.vision(pixel_values=torch.from_numpy(pixels)).last_hidden_state
    projected = model.project(pixels)
    assert projected.shape == (3, 256, 32)
    torch.testing.assert_close(projected, model.adapter(expected), atol=0, rtol=0)
    projected.square().mean().backward()
    assert all(p.grad is None for p in model.vision.parameters())
    assert all(p.grad is not None for p in model.adapter.parameters())
    model.vision.config.model_type = "unknown"
    with pytest.raises(ValueError, match="unsupported vision model"):
        model.project(pixels)


def test_review_keeps_failed_status_and_checks_terminal_event(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.review_preflight import review

    env = dict(pinned_sha="a" * 40, actual_sha="a" * 40)
    summary = dict(repo_sha="b" * 64, overall_status="FAIL", smoke_pass_3_steps={"status": "CRASH"})
    (tmp_path / "environment.json").write_text(json.dumps(env))
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    rows = [
        dict(
            step=i,
            examples=i,
            tokens=i,
            tiles=i,
            train_loss=i,
            peak_allocated=i,
            peak_reserved=i + 1,
            saved={"sha256": "c" * 64},
        )
        for i in (1, 2, 3)
    ]
    rows.append(dict(step=3, examples=3, tokens=3, tiles=3, stop_reason="max_steps"))
    log = tmp_path / "smoke_metrics.jsonl"
    log.write_text("\n".join(map(json.dumps, rows)))
    report = review(tmp_path)
    assert report["train_losses"] == [1, 2, 3]
    assert report["original_status"] == "FAIL" and not report["summary_sha_matches"]
    for bad in (
        rows[:3],
        [*rows[:3], dict(rows[3], tokens=1)],
        [rows[0], dict(rows[1], train_loss=None), *rows[2:]],
    ):
        log.write_text("\n".join(map(json.dumps, bad)))
        with pytest.raises(ValueError):
            review(tmp_path)
