"""Offline 6B evidence. Only locally generated images and labels enter this check."""

import argparse
import json
import os
import platform
from dataclasses import replace
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import ImageDraw

from scripts.phase1b_assets import MANIFEST, checked_files, pil_reference
from smolocr.data.schema import file_hash
from smolocr.measurement import mock_image
from smolocr.model.connector import MergeMLPConnector
from smolocr.preprocessing import Policy
from smolocr.preprocessing.images import prepare_image
from smolocr.preprocessing.loss import causal_loss, collate, insert_visual
from smolocr.preprocessing.sequence import MARKERS, Assembler


def local_components(cache):
    """Only verified JSON enters Transformers. No code from the cache is imported."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    files = checked_files(cache)
    from transformers import AutoTokenizer

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for key, data in files.items():
            if key.startswith(("tokenizer/", "vision/")):
                path = root / key
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(data)
        tokenizer = AutoTokenizer.from_pretrained(
            root / "tokenizer", local_files_only=True, trust_remote_code=False,
            use_fast=True, extra_special_tokens=MARKERS,
        )
        tokenizer.pad_token = tokenizer.eos_token
        reference = pil_reference(root / "vision")
    return tokenizer, reference


def fixtures():
    for width in [511, 512, 513]:
        yield f"edge-{width}", "text", (width, 512), "AB", 4
    yield "table", "table", (1024, 512), "<table><tr><td>7</td></tr></table>", 4
    yield "formula", "formula", (280, 96), r"\frac{x^2}{2}", 4
    yield "line", "text", (4096, 32), "Seat 12A", 4
    yield "thin", "text", (1, 4096), "I", 4
    for cap in (None, 4, 2):
        yield f"page-{cap or 'uncapped'}", "text", (1024, 1536), " A" * 3000, cap
    yield "uncapped-square", "table", (2048, 2048), "<table><tr><td>7</td></tr></table>", None
    for name, answer in [
        ("join", "\n A"), ("empty", ""), ("reserved", "<|image|>"),
        ("exact", " A" * 3833), ("over", " A" * 3834),
    ]:
        yield name, "text", (512, 512), answer, 4


def check_examples(policy, tokenizer, reference):
    examples = {}
    assemblers = {}
    for name, task, size, answer, cap in fixtures():
        cfg = replace(policy, local_caps={**policy.local_caps, task: cap})
        if cfg.fingerprint not in assemblers:
            assemblers[cfg.fingerprint] = Assembler(tokenizer, cfg)
        assembler = assemblers[cfg.fingerprint]
        image = prepare_image(mock_image(*size), task, cfg)
        # Force the reference to see the identical 512-square RGB tiles, including padding.
        ref = reference(images=list(image.rgb), return_tensors="np").pixel_values
        diff = float(np.max(np.abs(ref - image.pixels)))
        if diff > 1e-6:
            raise ValueError(f"{name}: SigLIP2 normalization mismatch")
        row = assembler.assemble(image, answer)
        examples[name] = {
            "image": image.audit,
            "reference_max_abs_error": diff,
            "sequence": row.audit,
            "supervised_runs": [
                [token, len(list(group))] for token, group in groupby(row.labels)
                if token != -100
            ],
        }
        if name == "join":
            examples[name]["joined_ids"] = assembler.encode(cfg.prefixes[task] + answer)
            examples[name]["separate_ids"] = assembler.prefixes[task] + assembler.encode(answer)
    return examples


def check_order(policy):
    image = mock_image(1024, 1024)
    draw = ImageDraw.Draw(image)
    for i in range(4):
        draw.point((512 * (i % 2), 512 * (i // 2)), fill=(i + 1, 0, 0))
    prepared = prepare_image(image, "text", policy)
    if [tile.getpixel((0, 0))[0] for tile in prepared.rgb[1:]] != [1, 2, 3, 4]:
        raise ValueError("wrong tile order")
    return prepared.audit


def check_projection(policy, tokenizer):
    """Run the real two-layer connector with numbered synthetic patch features."""
    model = policy.model
    connector = MergeMLPConnector(model["vision_hidden"], model["lm_hidden"], model["merge"])
    captured = []
    connector.proj[0].register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    # A constant channel vector becomes all zeros after the adapter's LayerNorm.
    # Use one distinct peak per patch so the spatial order survives normalization.
    features = torch.eye(1024, model["vision_hidden"]).unsqueeze(0)
    vectors = connector(features)
    groups = captured[0][0].reshape(256, 4, model["vision_hidden"]).argmax(-1).tolist()
    expected = [[i, i + 1, i + 32, i + 33] for i in range(1024) if i % 2 == 0 and i // 32 % 2 == 0]
    if groups != expected:
        raise ValueError("wrong merge order")
    image = prepare_image(mock_image(512, 512), "text", policy)
    batch = collate([Assembler(tokenizer, policy).assemble(image, "1")], policy)
    embeddings = torch.zeros((*batch.input_ids.shape, model["lm_hidden"]))
    replaced = insert_visual(batch, embeddings, [vectors], policy)
    # BOS at 0 and the global tag at 1 stay untouched.
    if (
        not torch.equal(replaced[:, 2:258], vectors)
        or replaced[:, :2].any()
        or replaced[:, 258:].any()
    ):
        raise ValueError("placeholder replacement failed")
    return {
        "input": list(features.shape), "merged": list(captured[0].shape),
        "output": list(vectors.shape), "first_group": groups[0], "last_group": groups[-1],
        "placeholder_slice": [2, 258], "layers": [type(m).__name__ for m in connector.proj],
    }


def check_shift(policy, tokenizer, side):
    """Known next-token logits for two rows. Neither positions nor peaks use batch labels."""
    policy = replace(policy, padding_side=side)
    assembler = Assembler(tokenizer, policy)
    image = prepare_image(mock_image(512, 512), "text", policy)
    batch = collate([assembler.assemble(image, a) for a in ("1+2", "1")], policy)
    # 1 BOS + 257 image + 4 prompt. Index 261 predicts the first digit.
    logits = torch.zeros((*batch.input_ids.shape, 64))
    pairs = []
    for row, targets in enumerate(([33, 27, 34, 0], [33, 0])):
        start = 261 + (4 - len(targets) if side == "left" else 0)
        for offset, target in enumerate(targets):
            logits[row, start + offset, target] = 8
            pairs.append([row, start + offset, target])
    correct = float(causal_loss(logits, batch))
    late = float(causal_loss(logits.roll(1, dims=1), batch))
    if not (correct < 0.03 and late > 4):
        raise ValueError("failed next-token control")
    return {"row_logit_target": pairs, "loss": correct, "one_position_late_loss": late}


@torch.inference_mode()
def report(cache):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    policy = Policy.load()
    tokenizer, reference = local_components(cache)
    packages = "torch numpy pillow tokenizers transformers huggingface-hub PyYAML ImageHash lxml"
    return {
        "base_commit": "5c58f44c520bae28422095d8876dd6174cb98fca",
        "asset_manifest_sha256": MANIFEST,
        "config_sha256": file_hash(Path("configs/preprocessing.yaml")),
        "runtime": {
            "python": platform.python_version(), **{p: version(p) for p in packages.split()}
        },
        "policy": policy.version, "training_cleared": False, "benchmark_coverage": "uncleared",
        "downloads_bytes": 0, "weights_retrieved": False, "paid_compute_usd": 0,
        "observed_cpu": {
            "attempts": check_examples(policy, tokenizer, reference),
            "order_control": check_order(policy),
            "synthetic_projection": check_projection(policy, tokenizer),
            "causal_loss": {s: check_shift(policy, tokenizer, s) for s in ("left", "right")},
        },
        "inferred_configuration": {
            "patch_size": policy.model["patch_size"], "positions_per_tile": policy.per_tile,
            "max_context": policy.model["max_seq_len"],
        },
        "unverified": ["pretrained features", "integrated VLM", "legibility", "real distributions"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(json.dumps(report(parser.parse_args().cache), sort_keys=True, indent=2, allow_nan=False))
