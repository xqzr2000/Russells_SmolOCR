"""Offline Step 1A proofs on tiny random models."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from smolocr.model import checkpoint  # noqa: E402
from smolocr.model.runner import Limits, Revisions, Runner  # noqa: E402
from smolocr.model.tiny import build, fixture  # noqa: E402
from smolocr.preprocessing.sequence import IMAGE_ID  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def config(tmp_path):
    values = json.loads(Path("configs/step1a-tiny.json").read_text())
    return Limits(**{**values, "checkpoint_path": str(tmp_path / "snapshot.pt")})


@pytest.fixture
def samples():
    return [(fixture(True), "ab"), (fixture(), "c")]


REV = Revisions("tiny-7", "tiny-7", "stand-in", "a" * 64)


def make(config, samples):
    return Runner(build(torch.float32), samples, [(fixture(color="green"), "d")], config, REV)


def test_resume(config, samples):
    full = make(replace(config, checkpoint_path=config.checkpoint_path + ".full"), samples)
    logs = []
    expected = full.run(emit=logs.append)
    assert expected["stop_reason"] == "max_steps"
    assert logs[1]["validation_loss"] > 0 and logs[1]["peak_reserved"] is None
    first = make(config, samples)
    original = first.model.tags.weight.detach().clone()
    assert first.run(pause_after=1)["stop_reason"] == "paused"
    local = first.model.tags.weight[1:3].detach().clone()
    assert (local != original[1:3]).any(dim=1).all()
    resumed = make(config, samples)
    frozen = {
        k: v.clone()
        for k, v in resumed.model.state_dict().items()
        if k.startswith(("lm.", "vision."))
    }
    actual = resumed.run(resume=True)
    assert actual.pop("wall_seconds") > 0
    expected.pop("wall_seconds")
    assert expected == actual
    assert actual["tiles"] == 5 and actual["tokens"] == 7 and actual["seen"] == [0, 1, 2]
    assert torch.equal(resumed.model.tags.weight[1:3], local)
    assert torch.equal(resumed.model.tags.weight[3:], original[3:])
    for name, param in resumed.model.named_parameters():
        if name in frozen:
            assert param.grad is None and torch.equal(param, frozen[name])
    a, b = checkpoint.load(full.path), checkpoint.load(resumed.path)
    assert not {"vision", "lm"} & b.keys()
    assert a["rng"].pop("numpy") == b["rng"].pop("numpy")
    for key in ("adapter", "tags", "adamw", "sgd", "progress", "rng"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    for image, _ in samples:
        assert torch.equal(full.model.next_scores(image), resumed.model.next_scores(image))


def test_checkpoint_refusals(config, samples):
    run = make(config, samples)
    run.run(pause_after=1)
    with pytest.raises(ValueError, match="incompatible"):
        make(replace(config, tag_lr=0.1), samples).run(resume=True)
    with pytest.raises(ValueError, match="incompatible"):
        Runner(
            build(torch.float32),
            samples,
            run.validation,
            config,
            replace(REV, manifest_sha256="b" * 64),
        ).run(resume=True)
    with pytest.raises(ValueError, match="incompatible"):
        make(config, samples[::-1]).run(resume=True)
    run.path.write_bytes(run.path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="damaged"):
        make(config, samples).run(resume=True)


def test_limits(config, samples):
    with pytest.raises(TypeError):
        Limits()
    for kwargs in (
        dict(max_steps=0),
        dict(max_examples=-1),
        dict(max_wall_seconds=float("nan")),
        dict(max_seq_len=4097),
        dict(accumulation=True),
        dict(checkpoint_path=""),
    ):
        with pytest.raises(ValueError):
            replace(config, **kwargs)
    with pytest.raises(ValueError):
        replace(REV, tokenizer="")
    with pytest.raises(ValueError, match="rejected"):
        make(config, [(fixture(), "")])
    with pytest.raises(ValueError, match="oversized"):
        make(replace(config, max_seq_len=300), samples)
    early = make(replace(config, max_wall_seconds=1e-12), samples)
    assert early.run()["stop_reason"] == "max_wall_seconds"
    assert early.step == 0 and not early.path.exists()
    limited = make(replace(config, accumulation=2), samples)
    result = limited.run()
    assert result["stop_reason"] == "max_examples"
    assert result["examples"] == 2 and result["step"] == 1


@pytest.mark.parametrize("side", ["left", "right"])
def test_generation(side):
    model = build(torch.float32, side)
    image = fixture(policy=model.policy)
    with pytest.raises(ValueError, match="overflow"):
        model.generate(image, max_new_tokens=4096)
    with pytest.raises(ValueError):
        model.next_scores(image, [IMAGE_ID])
    positions = []

    def capture(_, args, kwargs):
        positions.append(kwargs["position_ids"][0, -1].item())
        assert kwargs["attention_mask"].all()

    model.lm.model.register_forward_pre_hook(capture, with_kwargs=True)
    sequence = iter([65, 66, 0, 67, 1])

    def force(_, args, output):
        output.fill_(-1)
        output[0, next(sequence)] = 1

    model.lm.lm_head.register_forward_hook(force)
    assert model.generate(image, max_new_tokens=4) == dict(
        token_ids=[65, 66, 0], text="AB", stop_reason="eos", token_count=3
    )
    assert positions == [262, 263, 264]
    assert model.generate(image, max_new_tokens=1)["stop_reason"] == "max_new_tokens"
    model.assembler.reserved.add(1)
    with pytest.raises(ValueError, match="reserved"):
        model.generate(image, max_new_tokens=1)


def test_layout_and_patches():
    model = build(torch.bfloat16).train()
    assert not model.vision.training and not model.lm.training
    image = fixture()
    pixels = torch.arange(3 * 512 * 512, dtype=torch.float32).reshape(1, 3, 512, 512)

    def capture(_, args, kwargs):
        patches = kwargs["pixel_values"]
        for k in [0, 1, 32, 1023]:
            y, x = divmod(k, 32)
            expected = (
                pixels[0, :, 16 * y : 16 * y + 16, 16 * x : 16 * x + 16].permute(1, 2, 0).flatten()
            )
            assert torch.equal(patches[0, k], expected)
        assert all(t.device == model.device for t in kwargs.values())

    hook = model.vision.register_forward_pre_hook(capture, with_kwargs=True)
    model.project(pixels)
    hook.remove()
    model([image], ["a"])[0].backward()
    assert model.tags.weight.grad.dtype == torch.float32
    model.adapter.half()
    with pytest.raises(ValueError, match="dtype"):
        model.next_scores(image)
    model.adapter.float().to("meta")
    with pytest.raises(ValueError, match="device"):
        model.next_scores(image)


@pytest.mark.parametrize("oom", [False, True])
def test_fatal_error(config, samples, oom):
    runner = make(config, samples)

    def fail(_, args, output):
        if oom:
            raise torch.OutOfMemoryError("simulated")
        return output * float("nan")

    runner.model.adapter.register_forward_hook(fail)
    with pytest.raises(torch.OutOfMemoryError if oom else FloatingPointError):
        runner.run()
    assert not runner.path.exists() and runner.step == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mixed_backbones(dtype):
    model = build(dtype)
    model.vision.to(dtype)
    loss, _ = model([fixture()], ["ab"])
    loss.backward()
    for p in [*model.adapter.parameters(), model.tags.weight]:
        assert p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


def test_accumulation_matches_batch(config, samples):
    together = make(replace(config, batch_size=2), samples)
    split = make(
        replace(config, accumulation=2, checkpoint_path=config.checkpoint_path + ".split"), samples
    )
    together.run()
    split.run()
    for p, q in zip(together.model.parameters(), split.model.parameters(), strict=True):
        if p.requires_grad:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)


def test_interrupted_write_preserves_previous_step(config, samples, monkeypatch):
    runner = make(config, samples)
    runner.run(pause_after=1)

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        make(config, samples).run(resume=True)
    assert checkpoint.load(runner.path)["progress"]["step"] == 1
