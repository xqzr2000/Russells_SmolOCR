"""Offline PR 6A replay. Run as a module with a local cache of the 12 reviewed files."""

import argparse
import contextlib
import hashlib
import json
import os
import platform
import runpy
import sys
from dataclasses import replace
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import yaml
from PIL import Image, ImageDraw
from torchvision.transforms import functional as tv

from scripts.phase1b_assets import MANIFEST, ROOT, checked_files, pil_reference, pins
from smolocr.data.validate import Rejected, pixel_hash, validate_target
from smolocr.measurement import Positions, mock_image, simulate_tiles
from smolocr.model import tokens
from smolocr.model.connector import MergeMLPConnector

MODEL = yaml.safe_load((ROOT / "configs/model.yaml").read_bytes())
LIMIT = MODEL["max_seq_len"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def upstream(directory):
    """Only these reviewed modules run. Never import the VLM or load a backbone."""
    layout = directory / "layout"
    require("data" not in sys.modules and "data.custom_transforms" not in sys.modules,
            "unexpected data module")
    # Make the upstream absolute import resolve to the private checked copy.
    (layout / "data/__init__.py").touch()
    sys.path.insert(0, str(layout))
    try:
        processor = SimpleNamespace(**runpy.run_path(str(layout / "data/processors.py")))
    finally:
        sys.path.pop(0)
        sys.modules.pop("data.custom_transforms", None)
        sys.modules.pop("data", None)
    config = runpy.run_path(str(layout / "models/config.py"))["VLMConfig"]()
    projector = runpy.run_path(str(layout / "models/modality_projector.py"))["ModalityProjector"]
    collator = runpy.run_path(str(layout / "data/collators.py"))["VQACollator"]
    return processor, config, projector, collator


def encode(tokenizer, text, special=False):
    return tokenizer.encode(text, add_special_tokens=special, truncation=False)


def tokenizer_checks(base, tok, cfg):
    markers = []
    for name, text in cfg.vlm_extra_tokens.items():
        ids = encode(tok, text)
        require(ids == [getattr(tok, name + "_id")], name)
        require(encode(tok, text * 2) == ids * 2, "adjacent markers split")
        markers.append(dict(name=name, text=text, base=encode(base, text), registered=ids))
    require(len({m["registered"][0] for m in markers}) == cfg.extra_token_amount, "marker IDs")

    def settings(t):
        return dict(
            tokenizer=type(t).__name__, size=len(t), bos=t.bos_token_id, eos=t.eos_token_id,
            pad=t.pad_token_id, unk=t.unk_token_id, chat_template=t.chat_template,
        )

    html = "<table><tr><td>7</td></tr></table>"
    latex = r"\frac{x^2}{2}"
    samples = [
        *MODEL["prompts"].values(), "AB", "café 東京", html,
        latex, "", " ", "\n", "<|endoftext|>", "<row_9_col_1>",
    ]
    probes = [
        dict(text=s, utf8_bytes=len(s.encode()), base=encode(base, s),
             base_auto=encode(base, s, True), registered=encode(tok, s),
             registered_auto=encode(tok, s, True))
        for s in samples
    ]
    joins = []
    for prompt, answer in [
        ("OCR:", "AB"), ("OCR:", " AB"), ("OCR: ", "AB"), ("OCR:", ":"),
        ("OCR:", "\ncafé 東京"), ("Table:", html), ("Formula:", latex),
    ]:
        separate = encode(tok, prompt) + encode(tok, answer)
        joined = encode(tok, prompt + answer)
        joins.append(dict(prompt=prompt, answer=answer, separate=separate, joined=joined,
                          changes_ids=separate != joined))
    return dict(base=settings(base), registered=settings(tok), markers=markers,
                probes=probes, joins=joins)


def projectors(cfg, projector):
    """Check the actual grouping before the linear layer and the output dimensions."""
    side = MODEL["tile_size"] // MODEL["patch_size"]
    override = replace(
        cfg, vit_hidden_dim=MODEL["vision_hidden"], lm_hidden_dim=MODEL["lm_hidden"],
        mp_pixel_shuffle_factor=MODEL["merge"], mp_image_token_length=tokens.tokens_per_tile(),
    )
    results = {}
    for name, config, module in [
        ("upstream", cfg, projector(cfg)),
        ("override", override, projector(override)),
        ("smolocr", override, MergeMLPConnector(
            MODEL["vision_hidden"], MODEL["lm_hidden"], MODEL["merge"]
        )),
    ]:
        m = config.mp_pixel_shuffle_factor
        # Distinct channel peaks survive the SmolOCR connector's LayerNorm.
        x = torch.zeros(1, side**2, config.vit_hidden_dim)
        ids = torch.arange(side**2)
        x[0, ids, ids // side] = 1
        x[0, ids, side + ids % side] = 1
        layer = module.proj[0] if name == "smolocr" else module.proj
        captured = []
        layer.register_forward_pre_hook(lambda _, args, dest=captured: dest.append(args[0]))
        output = module(x)
        grouped = captured[0][0].reshape(-1, m * m, config.vit_hidden_dim)
        rows = grouped[..., :side].argmax(-1)
        cols = grouped[..., side:2 * side].argmax(-1)
        groups = (rows * side + cols).tolist()
        expected = [
            [(y + dy) * side + x0 + dx for dy in range(m) for dx in range(m)]
            for y in range(0, side, m) for x0 in range(0, side, m)
        ]
        require(groups == expected, "wrong patch order")
        require(output.shape == (1, config.mp_image_token_length, config.lm_hidden_dim),
                "placeholder count or width mismatch")
        results[name] = dict(merge=m, input=list(x.shape), grouped=list(captured[0].shape),
                             first_group=groups[0], output=list(output.shape))
    return results


def tensor_record(tensor):
    data = tensor.contiguous().numpy().astype("<f4", copy=False).tobytes()
    return dict(shape=list(tensor.shape), sha256=hashlib.sha256(data).hexdigest(),
                minimum=float(tensor.min()), maximum=float(tensor.max()),
                top_left_rgb=tensor[0, :, 0, 0].tolist())


def tiled(image, pipeline, simulated, proc, tok, lengths):
    # Compare the composed transform with direct indexing of the resized image.
    out, (rows, cols) = pipeline(image)
    resize = pipeline.transforms[0]
    resized = resize(image)
    side = MODEL["tile_size"]
    require(resized.size == (cols * side, rows * side), "grid mismatch")
    require(resized.tobytes() == image.resize(resized.size, Image.Resampling.BICUBIC).tobytes(),
            "unexpected interpolation")
    pixels = tv.to_tensor(resized)
    tiles = []
    if rows * cols > 1:
        tiles.append(tv.resize(pixels, [side, side], interpolation=tv.InterpolationMode.BILINEAR))
    for y in range(0, resized.height, side):
        for x in range(0, resized.width, side):
            tiles.append(pixels[:, y:y+side, x:x+side])
    require(torch.equal(out, torch.stack(tiles)), "overview, scaling or local tile order")
    tags = [tag for tag, _ in tokens.image_layout(*resized.size)[::2]]
    require(len(tags) == len(out), "tile count")
    for count in lengths:
        prefix = proc.get_image_string(tok, [(rows, cols)], count)
        expected = "".join(tag + tok.image_token * count for tag in tags)
        ids = encode(tok, prefix)
        expected_ids = [
            value for tag in tags
            for value in [tok.convert_tokens_to_ids(tag), *([tok.image_token_id] * count)]
        ]
        require(prefix == expected and ids == expected_ids, "image string or marker order")
    rgb = [pixel_hash(tv.to_pil_image((tile * 255).round().byte())) for tile in out]
    control = [t["pixel_sha256"] for t in simulated["tiles"]]
    return dict(
        resized_wh=list(resized.size), grid_rc=[rows, cols], tags=tags,
        overview_index=0 if len(out) > 1 else None, tensor=tensor_record(out),
        tile_f32_sha256=[tensor_record(tile[None])["sha256"] for tile in out],
        tile_rgb_matches_simulation=rgb == control,
        matching_rgb_indices=[i for i, pair in enumerate(zip(rgb, control, strict=False))
                              if pair[0] == pair[1]],
        prefix_lengths={str(n): len(out) * (n + 1) for n in lengths},
    )


def images(directory, proc, tok, cfg, lengths):
    siglip = pil_reference(directory / "vision")
    pipelines = {
        "function_default": proc.get_image_processor(cfg.max_img_size, cfg.vit_img_size),
        "config": proc.get_image_processor(cfg.max_img_size, cfg.vit_img_size,
                                           cfg.resize_to_max_side_len),
    }
    results = {}
    for w, h in [(511, 512), (512, 512), (513, 512), (1024, 512), (512, 513),
                 (1024, 1536), (280, 96), (4096, 32), (32, 4096)]:
        image = mock_image(w, h)
        sim = simulate_tiles(image, MODEL)
        direct = siglip(images=image, return_tensors="pt").pixel_values
        side = MODEL["tile_size"]
        square = image.resize((side, side), Image.Resampling.BILINEAR)
        expected = (tv.to_tensor(square)[None] - 0.5) / 0.5
        require(torch.allclose(direct, expected, atol=1e-6, rtol=0), "SigLIP2 preprocessing")
        results[f"{w}x{h}"] = dict(
            original_wh=[w, h], pixel_sha256=pixel_hash(image), siglip=tensor_record(direct),
            simulated=dict(grid_rc=[sim["rows"], sim["cols"]], tiles=len(sim["tiles"])),
            **{name: tiled(image, pipeline, sim, proc, tok, lengths)
               for name, pipeline in pipelines.items()},
        )
    # Local tiles can share identical backgrounds. Mark each region to expose swaps.
    marked = mock_image(1024, 1536)
    draw = ImageDraw.Draw(marked)
    for i in range(6):
        x, y = (i % 2) * 512, (i // 2) * 512
        draw.rectangle((x + 40, y + 40, x + 80, y + 80), fill=(i + 1, 0, 0))
    control = simulate_tiles(marked, MODEL)
    order = tiled(marked, pipelines["function_default"], control, proc, tok, lengths)
    require(len(set(order["tile_f32_sha256"])) == 7, "ambiguous order control")
    require(order["matching_rgb_indices"] == list(range(1, 7)), "local tiles moved")
    return results, order


def runs(ids):
    """Lossless [id, repetitions] pairs, including every overflow position."""
    return [[value, len(list(group))] for value, group in groupby(ids)]


def sequence(tok, proc, collator, grid, count, prompt, answer, task="text"):
    validate_target(answer, task)
    target = encode(tok, answer)
    if set(target).intersection(tok.all_special_ids):
        raise Rejected("reserved_marker")
    image = proc.get_image_string(tok, [tuple(grid)], count)
    prefix = encode(tok, image)
    instruction = encode(tok, prompt)
    # Deliberately concatenate IDs. The joining probes test the alternative.
    ids = [tok.bos_token_id, *prefix, *instruction, *target, tok.eos_token_id]
    labels = [-100] * (len(ids) - len(target) - 1) + target + [tok.eos_token_id]
    visual = ids.count(tok.image_token_id)
    positions = Positions(len(instruction), 2, len(prefix) - visual, visual, len(target))
    stat = positions.report(LIMIT)
    require(stat["total"] == len(ids) and stat["tags"] * count == visual, "bad sequence")
    row = dict(input_ids=torch.tensor(ids), labels=torch.tensor(labels),
               attention_mask=torch.ones(len(ids), dtype=torch.long), images=[])
    batch = collator([row])
    kept = len(batch["input_ids"]) == 1
    require(kept != stat["overflow"], "unexpected collator filter")
    if kept:
        pad = LIMIT - len(ids)
        for key, fill in [("input_ids", tok.pad_token_id), ("labels", -100), ("attention_mask", 0)]:
            require(batch[key][0].tolist() == [fill] * pad + row[key].tolist(), "wrong padding")
    return dict(grid_rc=grid, placeholders_per_tile=count, positions=stat, prompt=prompt,
                input_runs=runs(ids), label_runs=runs(labels), collator_kept=kept)


def sequences(tok, proc, collator, pictures, lengths):
    results = {}
    fixtures = (ROOT / "tests/fixtures/phase1b.jsonl").read_text().splitlines()
    archive = (ROOT / "results/phase1b-fixtures/measurements.jsonl").read_text().splitlines()
    default, proposed = lengths
    for raw, saved in zip(fixtures, archive, strict=True):
        fixture, old = json.loads(raw), json.loads(saved)
        key = fixture["sample"]
        require(key == old["sample"] and old["mode"] == "simulated", "wrong control")
        require(hashlib.sha256(fixture["target"].encode()).hexdigest() == old["target_sha256"],
                "changed target")
        require(old["prompt"] == MODEL["prompts"][old["task"]], "changed prompt")
        image = pictures.get(f"{fixture['width']}x{fixture['height']}")
        try:
            validate_target(fixture["target"], old["task"])
        except Rejected as error:
            results[key] = dict(rejected=str(error), positions=None)
            continue
        require(image["pixel_sha256"] == old["image"]["pixel_sha256"], "changed source pixels")
        results[key] = dict(simulated=old["positions"])
        for path in ("function_default", "config"):
            results[key][path] = sequence(
                tok, proc, collator, image[path]["grid_rc"], proposed,
                old["prompt"], fixture["target"], old["task"],
            )

    try:
        sequence(tok, proc, collator, [1, 1], proposed, "OCR:", "<|image|>")
    except Rejected as error:
        results["reserved"] = dict(rejected=str(error), positions=None)
    else:
        raise ValueError("accepted a placeholder inside the answer")

    grid = pictures["1024x1536"]["function_default"]["grid_rc"]
    prompt = MODEL["prompts"]["text"]
    overhead = len(encode(tok, proc.get_image_string(tok, [tuple(grid)], proposed)))
    overhead += len(encode(tok, prompt)) + 2
    for total in (3000, LIMIT - 1, LIMIT, LIMIT + 1, overhead + 3000):
        answer = " A" * (total - overhead)
        row = sequence(tok, proc, collator, grid, proposed, prompt, answer)
        require(row["positions"]["total"] == total, "stress label retokenized")
        results[f"total_{total}"] = row
    for count in (default, proposed):
        grid = pictures["1024x1536"]["config"]["grid_rc"]
        results[f"resize_to_max_{count}"] = sequence(
            tok, proc, collator, grid, count, prompt, " A" * 3000
        )
    return results


@torch.inference_mode()
def report(directory):
    from transformers import AutoTokenizer

    torch.set_num_threads(1)
    torch.manual_seed(0)
    sources = pins()
    proc, cfg, projector, collator = upstream(directory)
    path = str(directory / "tokenizer")
    # Upstream caches by name only. Load the base independently to avoid a cache hit.
    base = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tok = proc.get_tokenizer(path, cfg.vlm_extra_tokens)
    tokenizer = tokenizer_checks(base, tok, cfg)
    try:
        proc.get_image_string(tok, [(9, 1)], 1)
    except AttributeError as exc:
        require("r9c1" in str(exc), "unexpected missing tag")
        tokenizer["unsupported_grid"] = "9x1 missing r9c1"
    else:
        raise ValueError("unexpected ninth row marker")
    vision = json.loads((directory / "vision/config.json").read_bytes())["vision_config"]
    language = json.loads((directory / "tokenizer/config.json").read_bytes())
    require(vision["image_size"] == cfg.vit_img_size == MODEL["tile_size"]
            and cfg.vit_patch_size == MODEL["patch_size"]
            and vision["hidden_size"] == MODEL["vision_hidden"]
            and language["hidden_size"] == MODEL["lm_hidden"]
            and language["vocab_size"] == len(base), "inconsistent model configuration")
    shapes = projectors(cfg, projector)
    lengths = [shapes[name]["output"][1] for name in ("upstream", "smolocr")]
    pictures, order = images(directory, proc, tok, cfg, lengths)
    rows = sequences(tok, proc, collator(tok, LIMIT), pictures, lengths)
    packages = "transformers tokenizers huggingface-hub torch torchvision numpy pillow einops"
    runtime = {p: version(p) for p in [*packages.split(), "PyYAML", "ImageHash", "lxml"]}
    return {
        "assembly": "BOS + image string + prompt IDs + target IDs + EOS, no chat",
        "stress_answer_unit": " A",
        "transforms": {
            "siglip": "bilinear 512 square, rescale by 1/255, mean and std 0.5",
            "nanoVLM": "bicubic PIL, ToTensor, bilinear overview if split, row-major locals",
            "simulated": "white padding, nearest-neighbor thumbnail",
        },
        "tensor_encoding": "NCHW float32 little-endian",
        "base_commit": "126c4a636cbbd4a180d0e8a78995ba1fbcde3cd7",
        "asset_manifest_sha256": MANIFEST,
        "revisions": {k: sources[k]["revision"] for k in ("tokenizer", "vision", "layout")},
        "runtime": {"python": platform.python_version(), **runtime},
        "scope": "fictional CPU component checks", "training_cleared": False,
        "benchmark_coverage": "uncleared", "weights_retrieved": False,
        "observed_cpu": dict(tokenizer=tokenizer, synthetic_projectors=shapes,
                             images=pictures, order_control=order,
                             hypothetical_sequences=rows),
        "inferred_configuration": dict(
            visual_positions_per_tile=dict(upstream=lengths[0], proposed=lengths[1]),
            max_side=cfg.max_img_size,
            resize_to_max_side_len=cfg.resize_to_max_side_len,
            patch_size_in_vision_json=vision.get("patch_size"), patch_size_used=MODEL["patch_size"],
            upstream_chat_template=cfg.lm_chat_template,
        ),
        "unverified": ["final resize and normalization policy", "production assembly and masking",
                       "pretrained embeddings and replacement", "real overflow rates"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    files = checked_files(args.cache)
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(sys.stderr):
        directory = Path(tmp)
        for key, data in files.items():
            path = directory / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        result = report(directory)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
