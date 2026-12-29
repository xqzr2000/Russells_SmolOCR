"""Bounded CPU generation with an append-only audit trail and no network access."""

import hashlib
import math
import platform
import time
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from smolocr.data.procedural import SPLIT_QUOTAS, build_specs, render_sample
from smolocr.data.schema import Rejected, canonical, digest, sha
from smolocr.data.validate import png, validate_target
from smolocr.model.tiny import StandIn
from smolocr.preprocessing import Policy
from smolocr.preprocessing.images import prepare_image
from smolocr.preprocessing.sequence import IMAGE_ID, MARKERS, Assembler

TAG_IDS = range(IMAGE_ID + 1, IMAGE_ID + len(MARKERS))
MAX_DISK = 10 * 1024**3


def prepare_record(spec, assembler):
    image, target, meta = render_sample(spec)
    if image.mode != "RGB" or image.size != spec.target_wh:
        raise Rejected("bad_render")
    if all(lo == hi for lo, hi in image.getextrema()):
        raise Rejected("blank_image")
    validate_target(target, spec.task)
    prepared = prepare_image(image, spec.task, assembler.policy)
    info = prepared.audit
    if info["legibility_risk"]:
        raise Rejected("downscale")
    example = assembler.assemble(prepared, target)
    if example.audit["reason"]:
        raise Rejected(example.audit["reason"])
    raw = png(image)
    # Keep held-out targets out of previews, including the formula display string.
    row = {
        "source_id": "step1c_procedural",
        "source_sha256": digest(asdict(spec)),
        "target": target if spec.split != "test" else None,
        "target_format": {"text": "plain", "formula": "latex", "table": "html"}[spec.task],
        "target_sha256": sha(target.encode()),
        "image_sha256": sha(raw),
        "image_relpath": f"images/{spec.split}/{spec.sample_id}.png",
        "font": meta["font"],
        "active_tag_ids": [assembler.markers[tag] for tag in info["tags"]],
        "positions": example.audit["positions"],
        "overview_count": 1,
        **{
            k: info[k]
            for k in (
                "policy_sha256",
                "original_wh",
                "resized_wh",
                "grid_rc",
                "emitted",
                "local_count",
                "legibility_risk",
                "scale",
                "tags",
            )
        },
    }
    return row, raw


def generate_dataset(
    out_dir: Path,
    policy_path: Path,
    master_seed=20261228,
    max_attempts=1200,
    *,
    tokenizer=None,
    max_wall_seconds=3600,
    max_bytes=MAX_DISK,
):
    """Write each attempt as it completes. Never resume into a stale output directory."""
    start = time.monotonic()
    if not math.isfinite(max_wall_seconds) or not 0 < max_wall_seconds <= 3600:
        raise ValueError("invalid wall limit")
    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_DISK:
        raise ValueError("invalid disk limit")
    specs = build_specs(master_seed, max_attempts)
    policy = Policy.load(policy_path)
    assembler = Assembler(StandIn() if tokenizer is None else tokenizer, policy)
    mode = "simulated-utf8-bytes-v1" if tokenizer is None else "verified-6a"
    out_dir.mkdir(parents=True, exist_ok=False)
    for split in SPLIT_QUOTAS:
        (out_dir / "images" / split).mkdir(parents=True)
    counts = {s: Counter() for s in SPLIT_QUOTAS}
    tags = {i: Counter() for i in TAG_IDS}
    owners = {}
    rejected = Counter()
    tasks = Counter()
    families = Counter()
    manifest = hashlib.sha256()
    used = 0
    attempted = 0
    stop = "complete"
    with (out_dir / "manifest.jsonl").open("xb") as stream:
        for spec in specs:
            if time.monotonic() - start >= max_wall_seconds:
                stop = "wall_limit"
                break
            row = dict(**asdict(spec), token_mode=mode, rejected_reason=None)
            try:
                details, raw = prepare_record(spec, assembler)
                keys = [spec.family_id, details["target_sha256"], details["image_sha256"]]
                if any(owners.get(key, spec.split) != spec.split for key in keys):
                    raise Rejected("split_overlap")
                row.update(details)
            except Rejected as exc:
                row["rejected_reason"] = str(exc)
                raw = b""
            line = canonical(row) + b"\n"
            if time.monotonic() - start >= max_wall_seconds:
                stop = "wall_limit"
                break
            if used + len(raw) + len(line) > max_bytes:
                stop = "disk_limit"
                break
            split = counts[spec.split]
            if row["rejected_reason"]:
                rejected[row["rejected_reason"]] += 1
                split["rejected"] += 1
            else:
                (out_dir / row["image_relpath"]).write_bytes(raw)
                owners.update(dict.fromkeys(keys, spec.split))
                split["accepted"] += 1
                split["multi_tile"] += int(row["local_count"] > 0)
                tasks[spec.task] += 1
                families[spec.family_id] += 1
                for tag in row["active_tag_ids"]:
                    tags[tag][spec.split] += 1
            stream.write(line)
            stream.flush()
            manifest.update(line)
            used += len(raw) + len(line)
            attempted += 1
    # A grid contains each spatial tag at most once, so counts also count distinct images.
    splits = {}
    for name, c in counts.items():
        splits[name] = {
            "accepted": c["accepted"],
            "rejected": c["rejected"],
            "multi_tile": c["multi_tile"],
            "multi_tile_fraction": c["multi_tile"] / c["accepted"] if c["accepted"] else 0,
        }
    return {
        "schema": "smolocr.step1c.v2",
        "seed": master_seed,
        "token_mode": mode,
        "policy_sha256": policy.fingerprint,
        "manifest_sha256": manifest.hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "pillow": version("pillow"),
            "numpy": version("numpy"),
            "platform": platform.system(),
        },
        "attempted_total": attempted,
        "accepted_total": sum(tasks.values()),
        "rejected_total": sum(rejected.values()),
        "rejection_reasons": dict(rejected),
        "tasks": dict(tasks),
        "families": dict(families),
        "splits": splits,
        "tag_examples": {i: {s: c[s] for s in counts} for i, c in tags.items()},
        "stop_reason": stop,
        "output_bytes": used,
        "elapsed_seconds": time.monotonic() - start,
    }
