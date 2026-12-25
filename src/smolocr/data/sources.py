"""Adapters for reviewed local JSONL exports. All external acquisition is out of scope."""

import json
import re
from dataclasses import asdict
from datetime import date
from html import escape
from pathlib import Path

from .schema import (
    MAX_IMAGE,
    PREPROCESS,
    SCHEMA,
    SHA256,
    SOURCES,
    SPLITS,
    LicenseRecord,
    Rejected,
    SampleRecord,
    canonical,
    digest,
    file_hash,
    sha,
)
from .validate import crop, decode, fingerprints, pixel_hash, png, render, validate_target


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("ambiguous JSON keys")
    return result


def approve(record: dict, source, split):
    try:
        license = LicenseRecord(**record)
        if (
            license.decision != "allowed_for_local_pilot"
            or license.source_id != source
            or source not in SOURCES
            or not isinstance(license.splits, list)
            or split not in license.splits
            or not set(license.splits) <= set(SPLITS)
            or not SHA256.fullmatch(license.index_sha256)
            or not re.fullmatch(
                r"(?:[0-9a-f]{40}|[0-9a-f]{64}|fiction-v1)", license.source_revision
            )
            or license.underlying_rights != "reviewed_local_processing_allowed"
        ):
            raise ValueError
        date.fromisoformat(license.reviewed_at)
        for key, value in record.items():
            if key != "splits" and (
                not isinstance(value, str)
                or value.strip().lower()
                in {"", "unknown", "needs_review", "blocked", "unverified", "none", "tbd"}
            ):
                raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("source_not_approved") from exc
    return license


def read_approval(path: Path, source, split):
    try:
        record = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    except (OSError, ValueError) as exc:
        raise ValueError("source_not_approved") from exc
    return approve(record, source, split)


def asset(root: Path, row, license):
    name = row.get("image")
    if license.source_id == "unimer" and (
        row.get("subset") != "UniMER-1M"
        or "hme100k" in f"{license.subset} {name} {row.get('id')}".lower()
    ):
        raise Rejected("invalid_subset")
    if (
        not isinstance(name, str)
        or not name
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or "\x00" in name
        or len(name) > 4096
        or re.search(r"[\ud800-\udfff]", name)
    ):
        raise Rejected("invalid_path")
    try:
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise Rejected("invalid_path")
        if not path.is_file():
            raise Rejected("missing_image")
        if path.stat().st_size > MAX_IMAGE:
            raise Rejected("image_too_large")
        return path
    except (OSError, RuntimeError) as exc:
        raise Rejected("missing_image") from exc


def load_index(path, license):
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    root = (path if path.is_dir() else path.parent).resolve()
    rows = []
    for file in files:
        if not file.resolve().is_relative_to(root):
            raise ValueError("invalid_path")
        with file.open(encoding="utf8") as stream:
            rows.extend(
                json.loads(line, object_pairs_hook=unique_fields) for line in stream if line.strip()
            )
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("invalid_index")
    rows.sort(key=canonical)
    if digest(rows) != license.index_sha256:
        raise ValueError("source_not_approved: changed input index")
    assets = {}
    for row in rows:
        if (
            row.get("source") != license.source_id
            or row.get("revision") != license.source_revision
            or row.get("split") not in license.splits
        ):
            raise ValueError("source_not_approved: source, revision or split")
    for row in rows:
        if not license.source_id.startswith("synthetic_"):
            try:
                image = asset(root, row, license)
                if row["image"] not in assets:
                    assets[row["image"]] = file_hash(image)
            except Rejected as exc:
                assets[digest(row)] = str(exc)
    return root, rows, digest(assets)


def table_target(row):
    """Convert PubTabNet structure + cell tokens when an HTML target isn't supplied."""
    try:
        html = row["html"]
        tokens = html["structure"]["tokens"]
        if not isinstance(tokens, list) or not isinstance(html["cells"], list):
            raise ValueError
        cells = iter(html["cells"])
        parts = []
        for token in tokens:
            if token == "</td>":
                content = next(cells)["tokens"]
                if not isinstance(content, list):
                    raise ValueError
                parts.extend(
                    t
                    if t in {"<b>", "</b>", "<i>", "</i>", "<sup>", "</sup>", "<sub>", "</sub>"}
                    else escape(t)
                    for t in content
                )
            parts.append(token)
        if list(cells):
            raise ValueError
        return "<table>" + "".join(parts) + "</table>"
    except (KeyError, TypeError, AttributeError, StopIteration, ValueError) as exc:
        raise Rejected("invalid_html") from exc


def identity(row):
    return digest([row["source"], row["revision"], row.get("id")])


def record(root, row, license, build_id):
    source = license.source_id
    task, fmt = SOURCES[source]
    if not all(
        isinstance(row.get(k), str)
        and row[k].strip()
        and len(row[k]) <= 2048
        and not re.search(r"[\ud800-\udfff]", row[k])
        for k in ("id", "group")
    ):
        raise Rejected("missing_identity")
    target = row.get("target")
    if source == "pubtabnet" and "html" in row:
        if "target" in row:
            raise Rejected("ambiguous_target")
        target = table_target(row)
    validate_target(target, task)
    if source.startswith("synthetic_"):
        if "image" in row or "crop" in row:
            raise Rejected("ambiguous_image")
        raw, metadata = render(target, source)
        file_sha = license.index_sha256
        metadata["text_provenance"] = license.provenance
    else:
        raw = asset(root, row, license).read_bytes()
        file_sha = sha(raw)
        if file_sha != row.get("image_sha256"):
            raise Rejected("image_mismatch")
        metadata = {"image": row["image"]}
        if source == "olmocr_pages":
            if (
                type(row.get("page")) is not int
                or row["page"] < 1
                or type(row.get("dpi")) is not int
                or row["dpi"] < 1
                or not isinstance(row.get("pdf_sha256"), str)
                or not SHA256.fullmatch(row["pdf_sha256"])
            ):
                raise Rejected("invalid_page")
            metadata.update(page=row["page"], dpi=row["dpi"], pdf_sha256=row["pdf_sha256"])
    image, mode = decode(raw)
    w, h = image.size
    if "crop" in row:
        original_pixels = pixel_hash(image)
        image = crop(image, row["crop"])
        metadata["crop"] = row["crop"]
    emitted = png(image)
    pixels, phash = fingerprints(image)
    sid = identity(row)
    sample = SampleRecord(
        sample_id=sid,
        source_id=source,
        source_revision=license.source_revision,
        source_item_id=row["id"],
        group_id=row["group"],
        task=task,
        split=row["split"],
        target_format=fmt,
        target=target,
        target_sha256=sha(target.encode()),
        image_relpath=f"{sid}.png",
        image_sha256=sha(emitted),
        raw_image_sha256=sha(raw),
        source_file_sha256=file_sha,
        source_pixel_sha256=original_pixels if "crop" in row else pixels,
        pixel_sha256=pixels,
        phash=phash,
        width=image.width,
        height=image.height,
        image_mode="RGB",
        source_width=w,
        source_height=h,
        source_mode=mode,
        render_or_crop_metadata=canonical(metadata).decode(),
        preprocess_version=PREPROCESS,
        license_record_id=license.license_record_id,
        build_id=build_id,
        schema_version=SCHEMA,
    )
    return asdict(sample), emitted
