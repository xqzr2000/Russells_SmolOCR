"""Local-only OmniDocBench v1.5 ground-truth crop selection and verification."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image

from smolocr.eval.tables import canonical_html

REVISION = "91fe284bbfacfa687959ae3eb00846ca852aa907"
ANNOTATIONS_SHA256 = "90a4cf4628321cf53191bd20e0109b5935032feedc8c6e502a3fa46a9181a51c"
MANIFEST_SHA256 = "d56752e4f1c47742ae9994d8daf4250da9f7d2a070a95143bfe89092eda708ad"
ELEMENT_TYPES = ("text_block", "table", "formula")
FEASIBILITY = {"text_block": 17, "table": 17, "formula": 16}

# Source category -> metric task, reference field, element language field and labels.
_FIELDS = {
    "text_block": ("text_block", "text", "text_language", {"text_english", "text_en"}),
    "table": ("table", "html", "language", {"table_en"}),
    "equation_isolated": ("formula", "latex", "equation_language", {"equation_en"}),
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _box(poly, width, height):
    if (
        not isinstance(poly, list)
        or len(poly) != 8
        or not all(type(v) in (int, float) and math.isfinite(v) for v in poly)
    ):
        raise ValueError("invalid_polygon")
    xs, ys = poly[::2], poly[1::2]
    left, top = max(0, min(xs)), max(0, min(ys))
    right, bottom = min(width, max(xs)), min(height, max(ys))
    if right <= left or bottom <= top:
        raise ValueError("empty_box")
    return [math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)]


def _candidate(info, element):
    task, field, language_key, accepted = _FIELDS[element["category_type"]]
    if element.get("ignore"):
        raise ValueError("ignored")
    language = element.get("attribute", {}).get(language_key)
    if language is None:
        language = info.get("page_attribute", {}).get("language")
        accepted = {"en", "english"}
    if language not in accepted:
        raise ValueError("non_english_or_unknown")
    target = element.get(field)
    if not isinstance(target, str) or not target.strip():
        raise ValueError("missing_reference")
    if task == "table":
        try:
            canonical_html(target)
        except ValueError as exc:
            raise ValueError("invalid_html") from exc
    bbox = _box(element.get("poly"), info["width"], info["height"])
    return {
        "id": f"{info['image_path']}#{element['anno_id']}",
        "image_path": info["image_path"],
        "page_no": info["page_no"],
        "page_size": [info["width"], info["height"]],
        "anno_id": element["anno_id"],
        "category_type": element["category_type"],
        "type": task,
        "bbox": bbox,
        "target_sha256": _sha(target.encode()),
    }, target


def build_manifest(annotations_path, *, revision, quotas=FEASIBILITY, seed=0, image_hashes=None):
    """Return a publishable manifest and a separate local id -> reference mapping.

    A quota of None selects every eligible element of that type. The official data
    has no split field. Treat it as test only and reject repeated pages/IDs.
    """
    raw = Path(annotations_path).read_bytes()
    checksum = _sha(raw)
    if revision == REVISION and checksum != ANNOTATIONS_SHA256:
        raise ValueError("OmniDocBench v1.5 annotation SHA-256 mismatch")
    if (
        not revision
        or set(quotas) != set(ELEMENT_TYPES)
        or any(n is not None and (type(n) is not int or n < 0) for n in quotas.values())
    ):
        raise ValueError("Expected a revision and non-negative per-type quotas")
    candidates = {task: [] for task in ELEMENT_TYPES}
    exclusions = Counter()
    pages = set()
    for page in json.loads(raw):
        info = page["page_info"]
        path = info["image_path"]
        if path in ("", "..") or Path(path).name != path or path in pages:
            raise ValueError(f"Invalid or repeated page across splits: {path}")
        pages.add(path)
        if any(item.get("split", "test") != "test" for item in (page, info)):
            exclusions["other_split_page"] += 1
            continue
        ids = set()
        for element in page["layout_dets"]:
            if element["category_type"] not in _FIELDS:
                exclusions["other_category"] += 1
                continue
            if element.get("split", "test") != "test":
                raise ValueError("Mixed splits on a test page")
            if element["anno_id"] in ids:
                raise ValueError(f"Duplicate annotation on {path}")
            ids.add(element["anno_id"])
            try:
                record, target = _candidate(info, element)
            except ValueError as exc:
                exclusions[str(exc)] += 1
                continue
            rank = _sha(f"{seed}:{record['id']}".encode())
            candidates[record["type"]].append((rank, record, target))

    crops, references = [], {}
    for task, items in candidates.items():
        selected = sorted(items, key=lambda item: item[0])[: quotas[task]]
        exclusions[f"{task}_outside_quota"] = len(items) - len(selected)
        for _, record, target in selected:
            if image_hashes is not None:
                record["image_sha256"] = image_hashes[record["image_path"]]
            crops.append(record)
            references[record["id"]] = target
    return {
        "dataset": "opendatalab/OmniDocBench",
        "revision": revision,
        "annotations_sha256": checksum,
        "split": "test",
        "seed": seed,
        "quotas": dict(quotas),
        "transform": "clipped polygon envelope, floor/ceil xyxy, exclusive right/bottom, RGB",
        "exclusions": dict(exclusions),
        "crops": crops,
    }, references


def build_crop_list(annotations_path: str, per_type: int | None = 1000, seed: int = 0):
    """At most per_type records per task, for local exploration on arbitrary inputs."""
    manifest, _ = build_manifest(
        annotations_path, revision="local", quotas=dict.fromkeys(ELEMENT_TYPES, per_type), seed=seed
    )
    return manifest["crops"]


def feasibility_subset(annotations_path, image_hashes):
    """Require the exact release, all 50 slots and upstream LFS SHA-256s."""
    manifest, targets = build_manifest(
        annotations_path, revision=REVISION, image_hashes=image_hashes
    )
    if Counter(c["type"] for c in manifest["crops"]) != FEASIBILITY:
        raise ValueError("Insufficient eligible crops for Phase 0B")
    for crop in manifest["crops"]:
        digest = crop.get("image_sha256", "")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid image SHA-256")
    return manifest, targets


def load_feasibility(annotations_path, manifest_path):
    """Rebuild all IDs, boxes and targets before using the checked-in manifest."""
    raw = Path(manifest_path).read_bytes()
    if _sha(raw) != MANIFEST_SHA256:
        raise ValueError("Changed feasibility manifest SHA-256")
    expected = json.loads(raw)
    hashes = {c["image_path"]: c["image_sha256"] for c in expected["crops"]}
    manifest, targets = feasibility_subset(annotations_path, hashes)
    if manifest != expected:
        raise ValueError("Changed feasibility manifest")
    return manifest, targets


def load_crop(images_dir, record):
    """Verify encoded page bytes and dimensions before extracting an RGB PIL crop."""
    data = (Path(images_dir) / record["image_path"]).read_bytes()
    if _sha(data) != record["image_sha256"]:
        raise ValueError(f"Image SHA-256 mismatch: {record['id']}")
    with Image.open(BytesIO(data)) as page:
        if list(page.size) != record["page_size"]:
            raise ValueError(f"Image dimension mismatch: {record['id']}")
        return page.crop(tuple(record["bbox"])).convert("RGB")
