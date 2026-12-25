"""Exact exclusions and advisory 64-bit perceptual comparisons."""

import json
import re
from pathlib import Path

from smolocr.eval.crops import ANNOTATIONS_SHA256, MANIFEST_SHA256, REVISION

from .schema import SHA256, digest, file_hash, sha

MAX_PAIRS = 10000


class Index:
    def __init__(self, threshold):
        self.threshold = threshold
        self.protected = {}
        self.ids = set()
        self.pixels = set()
        self.targets = {}
        self.identities = {}
        self.conflicting_ids = set()
        self.conflicting_pixels = set()
        self.neighbors = []
        self.pairs = []
        self.count = 0

    def protect(
        self,
        reason,
        *,
        item=None,
        group=None,
        raw=None,
        pixels=None,
        phash=None,
        ref=None,
        target=None,
    ):
        for key, value in (("item", item), ("group", group), ("image", raw), ("pixel", pixels)):
            if isinstance(value, str) and value:
                self.protected.setdefault((key, value), reason)
        if phash:
            self.neighbors.append((ref, int(phash, 16), target))

    def add_external(self, sample):
        self.protect("split_leakage", pixels=sample["source_pixel_sha256"])
        self.protect(
            "split_leakage", group=json.loads(sample["render_or_crop_metadata"]).get("pdf_sha256")
        )
        self.protect(
            "split_leakage",
            item=sample["source_item_id"],
            group=sample["group_id"],
            raw=sample["raw_image_sha256"],
            pixels=sample["pixel_sha256"],
            phash=sample["phash"],
            ref=sample["sample_id"],
            target=sample["target_sha256"],
        )

    def observe(self, sample):
        """Look for contradictions before any output is committed."""
        sid, pixels = sample["sample_id"], sample["pixel_sha256"]
        if self.identities.setdefault(sid, pixels) != pixels:
            self.conflicting_ids.add(sid)
        target = sample["target_sha256"]
        if self.targets.setdefault(pixels, target) != target:
            self.conflicting_pixels.add(pixels)

    def consider(self, sample):
        sid = sample["sample_id"]
        target = sample["target_sha256"]
        pixels = sample["pixel_sha256"]
        for key, field in (
            ("item", "source_item_id"),
            ("group", "group_id"),
            ("image", "raw_image_sha256"),
            ("image", "image_sha256"),
            ("pixel", "pixel_sha256"),
            ("pixel", "source_pixel_sha256"),
        ):
            reason = self.protected.get((key, sample[field]))
            if reason:
                return reason
        metadata = json.loads(sample["render_or_crop_metadata"])
        for value in (metadata.get("pdf_sha256"), Path(metadata.get("image", "")).name):
            if ("group", value) in self.protected:
                return self.protected["group", value]
        if sid in self.conflicting_ids:
            return "conflicting_id"
        if pixels in self.conflicting_pixels:
            return "conflicting_target"
        if sid in self.ids:
            return "duplicate_id"
        self.ids.add(sid)
        if pixels in self.pixels:
            return "duplicate_image"
        self.pixels.add(pixels)
        value = int(sample["phash"], 16)
        for ref, other, other_target in self.neighbors:
            distance = (value ^ other).bit_count()
            if distance <= self.threshold:
                self.count += 1
                if len(self.pairs) < MAX_PAIRS:
                    self.pairs.append(
                        {
                            "sample_id": sid,
                            "other": ref,
                            "distance": distance,
                            "same_target": target == other_target if other_target else None,
                            "disposition": "pending_review",
                        }
                    )
        self.neighbors.append((sid, value, target))
        return None


def benchmark(index, extra: Path | None, annotations: Path | None):
    """Seed known pages. No index supplied by an operator can self-certify coverage."""
    base = Path(__file__).resolve().parents[3] / "results/phase0a-50.json"
    known = []
    if base.exists():
        if file_hash(base) != MANIFEST_SHA256:
            raise ValueError("changed Phase 0 manifest")
        for row in json.loads(base.read_bytes())["crops"]:
            index.protect(
                "benchmark_overlap",
                item=row["id"],
                group=row["image_path"],
                raw=row["image_sha256"],
            )
            known.append(row["id"])
    pages = 0
    if annotations:
        raw = annotations.read_bytes()
        if sha(raw) != ANNOTATIONS_SHA256:
            raise ValueError("expected pinned OmniDocBench v1.5 annotations")
        for page in json.loads(raw):
            name = page["page_info"]["image_path"]
            index.protect("benchmark_overlap", item=name, group=name)
            for element in page["layout_dets"]:
                if "anno_id" in element:
                    index.protect("benchmark_overlap", item=f"{name}#{element['anno_id']}")
            pages += 1
    entries = []
    if extra:
        with extra.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if (
                    row.get("revision") != REVISION
                    or not all(
                        isinstance(row.get(k), str) and row[k].strip()
                        for k in ("id", "group", "raw", "pixels", "phash")
                    )
                    or not SHA256.fullmatch(row["raw"])
                    or not SHA256.fullmatch(row["pixels"])
                    or not re.fullmatch("[a-f0-9]{16}", row["phash"])
                ):
                    raise ValueError("invalid benchmark index")
                entries.append(row)
        for row in sorted(entries, key=digest):
            index.protect(
                "benchmark_overlap",
                item=row["id"],
                group=row["group"],
                raw=row["raw"],
                pixels=row["pixels"],
                phash=row["phash"],
                ref="omnidocbench:" + row["id"],
            )
    return {
        "revision": REVISION,
        "known_ids": len(known),
        "additional": len(entries),
        "annotation_pages": pages,
        "annotations_sha256": ANNOTATIONS_SHA256 if annotations else None,
        "index_sha256": digest([known, sorted(entries, key=digest)]),
        "coverage": "uncleared",
    }
