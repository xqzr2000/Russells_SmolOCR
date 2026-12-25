"""Versioned wire format and stable identities for local builds."""

import hashlib
import json
import platform
import re
from dataclasses import dataclass, fields
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict

from smolocr.eval import crops, tables

SCHEMA = 1
PREPROCESS = "rgb-png-v1"
SOURCES = {
    "synthetic_lines": ("text", "plain"),
    "synthetic_blocks": ("text", "plain"),
    "olmocr_pages": ("text", "plain"),
    "pubtabnet": ("table", "html"),
    "unimer": ("formula", "latex"),
}
SPLITS = ("train", "validation", "test", "held-out")
SHA256 = re.compile("[0-9a-f]{64}")
MAX_IMAGE = 32 * 1024**2


class Rejected(ValueError):
    """An item-level rejection with a stable reason, never containing target text."""


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def digest(value) -> str:
    return sha(canonical(value))


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment():
    modules = [*Path(__file__).parent.glob("*.py"), Path(tables.__file__), Path(crops.__file__)]
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "code_sha256": digest({p.name: file_hash(p) for p in modules}),
        "packages": {
            k: version(k) for k in ("pillow", "imagehash", "pyarrow", "scipy", "numpy", "lxml")
        },
    }


@dataclass(frozen=True)
class LicenseRecord:
    source_id: str
    source_revision: str
    license_record_id: str
    index_sha256: str
    splits: list[str]
    subset: str
    publisher: str
    provenance: str
    terms: str
    underlying_rights: str
    attribution: str
    storage_limits: str
    reviewer: str
    reviewed_at: str
    decision: str


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    source_id: str
    source_revision: str
    source_item_id: str
    group_id: str
    task: str
    split: str
    target_format: str
    target: str
    target_sha256: str
    image_relpath: str
    image_sha256: str
    raw_image_sha256: str
    source_file_sha256: str
    source_pixel_sha256: str
    pixel_sha256: str
    phash: str
    width: int
    height: int
    image_mode: str
    source_width: int
    source_height: int
    source_mode: str
    render_or_crop_metadata: str
    preprocess_version: str
    license_record_id: str
    build_id: str
    schema_version: int

    @classmethod
    def arrow_schema(cls):
        import pyarrow as pa

        return pa.schema(
            [
                pa.field(f.name, pa.int64() if f.type is int else pa.string(), nullable=False)
                for f in fields(cls)
            ]
        )


class BuildManifest(TypedDict):
    schema_version: int
    build_id: str
    config: dict
    shards: list[dict]
    summary: dict
