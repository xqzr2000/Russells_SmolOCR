"""CPU integration checks. Opt in with a previously verified local PR 6A cache."""

import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from smolocr.preprocessing import Policy
from smolocr.preprocessing.images import prepare_image
from smolocr.preprocessing.sequence import Assembler

torch = pytest.importorskip("torch")

from smolocr.preprocessing.loss import causal_loss, collate, insert_visual  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = os.environ.get("SMOLOCR_PREPROCESSING_CACHE")
pytestmark = pytest.mark.skipif(not CACHE, reason="requires verified offline 6A cache")


@pytest.fixture(scope="module")
def components():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT))
        from scripts.check_preprocessing import local_components

        return local_components(Path(CACHE))


@pytest.fixture(scope="module")
def policy():
    return Policy.load()


@pytest.fixture(scope="module")
def assembler(components, policy):
    return Assembler(components[0], policy)


@pytest.fixture(scope="module")
def image(policy):
    return prepare_image(Image.new("RGB", (512, 512)), "text", policy)


@pytest.mark.parametrize(
    "task,answer,prefix",
    [
        ("text", "café 東京", [7524, 66, 42, 198]),
        ("table", "<table><tr><td>1</td></tr></table>", [8852, 42, 198]),
        ("formula", r"\frac{1}{2}", [8132, 3773, 42, 198]),
    ],
)
def test_segment_ids_and_labels(assembler, policy, task, answer, prefix):
    picture = prepare_image(Image.new("RGB", (1024, 512)), task, policy)
    row = assembler.assemble(picture, answer)
    markers = [i for tag in (49153, 49154, 49155) for i in [tag] + [49152] * 256]
    target = list(assembler.encode(answer))
    context = [0, *markers, *prefix]
    assert list(row.input_ids) == context + target + [0]
    assert list(row.labels) == [-100] * len(context) + target + [0]
    assert row.audit["positions"]["total"] == len(row.input_ids)
    assert row.audit["answer_start"] == len(context)


def test_newline_can_merge(assembler, image):
    row = assembler.assemble(image, "\n A")
    assert assembler.encode("OCR:\n\n A") == (7524, 66, 42, 1116, 330)
    assert row.input_ids[-7:] == (7524, 66, 42, 198, 198, 330, 0)
    assert row.labels[-4:] == (-100, 198, 330, 0)


@pytest.mark.parametrize("answer", [
    "", "  ", "<|image|>", "x<|global_image|>", "<row_8_col_8>", "<row_9_col_1>",
    "<|endoftext|>", "<|im_end|>",
])
def test_invalid_targets_are_auditable(assembler, policy, image, answer):
    row = assembler.assemble(image, answer)
    assert row.audit["answer"] == answer
    assert row.audit["reason"] == ("empty_target" if not answer.strip() else "reserved_marker")
    assert row.audit["positions"] is None
    with pytest.raises(ValueError, match="rejected"):
        collate([row], policy)


def test_exact_limit_and_overflow(assembler, policy, image):
    fit = assembler.assemble(image, " A" * 3833)
    over = assembler.assemble(image, " A" * 3834)
    assert collate([fit], policy).input_ids.shape == (1, 4096)
    assert len(over.input_ids) == len(over.labels) == 4097
    assert over.audit["positions"]["excess"] == 1
    assert over.audit["reason"] == "context_overflow"
    assert over.audit["answer"] == " A" * 3834
    assert over.labels[-3835:] == (330,) * 3834 + (0,)
    with pytest.raises(ValueError, match="rejected"):
        collate([fit, over], policy)


@pytest.mark.parametrize("side", ["left", "right"])
def test_next_token_loss(components, policy, side):
    cfg = replace(policy, padding_side=side)
    a = Assembler(components[0], cfg)
    img = prepare_image(Image.new("RGB", (12, 9)), "text", cfg)
    batch = collate([a.assemble(img, s) for s in ("1", "1+2")], cfg)
    offset = 2 if side == "left" else 0
    assert batch.input_ids[0, offset] == batch.input_ids[0, offset + 263] == 0
    assert batch.attention_mask[0, offset:offset + 264].sum() == 264
    pad = batch.attention_mask == 0
    assert batch.input_ids[pad].tolist() == [0, 0]
    assert batch.labels[pad].tolist() == [-100, -100]
    # The independent oracle includes both EOS predictions. Each of six peaks
    # has probability exp(8)/(exp(8)+63) when placed one slot before its label.
    logits = torch.zeros((2, 266, 64))
    for i, targets in enumerate(([33, 0], [33, 27, 34, 0])):
        for j, token in enumerate(targets):
            logits[i, 261 + (offset if i == 0 else 0) + j, token] = 8
    expected = math.log1p(63 * math.exp(-8))
    assert causal_loss(logits, batch).item() == pytest.approx(expected, abs=1e-6)
    assert causal_loss(logits.roll(1, dims=1), batch) > 4
    logits[:, :260] = 1000
    assert causal_loss(logits, batch) < 0.03
    batch.labels[pad] = 0
    with pytest.raises(ValueError, match="padding"):
        causal_loss(logits, batch)


def test_projection_and_tile_alignment(policy, assembler, image):
    split = prepare_image(Image.new("RGB", (513, 512)), "text", policy)
    batch = collate([assembler.assemble(x, "1") for x in (image, split)], policy)
    base = torch.zeros((*batch.input_ids.shape, 2048))
    one = torch.ones((1, 256, 2048))
    three = torch.arange(2, 5, dtype=torch.float32)[:, None, None].expand(3, 256, 2048)
    result = insert_visual(batch, base, [one, three], policy)
    assert result[1, [2, 259, 516], 0].tolist() == [2, 3, 4]
    assert not result[batch.input_ids != 49152].any()
    for bad in ([three, one], [one, three[:, :64]], [one], [one, three[:, :, :960]]):
        with pytest.raises(ValueError):
            insert_visual(batch, base, bad, policy)
    split.audit["tags"].reverse()
    with pytest.raises(ValueError, match="tile order"):
        assembler.assemble(split, "1")


def test_byte_replay(assert_diagnostic_replay):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.check_preprocessing", CACHE],
        env=dict(os.environ, PYTHONHASHSEED="42", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES=""),
        cwd=ROOT, stdout=subprocess.PIPE, check=True, timeout=180,
    )
    assert_diagnostic_replay(result.stdout, ROOT / "results/phase1b-preprocessing/diagnostic.json")
