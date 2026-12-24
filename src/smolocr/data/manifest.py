"""Seal and independently reload an offline build without extracting any archives."""

import json
import tarfile
from collections import Counter

import pyarrow.parquet as pq

from .schema import (
    MAX_IMAGE,
    PREPROCESS,
    SCHEMA,
    SHA256,
    SOURCES,
    BuildManifest,
    SampleRecord,
    digest,
    file_hash,
    sha,
)
from .shards import info, paths, write, write_json
from .sources import approve
from .validate import decode, fingerprints, validate_target


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def checksums(root):
    files = []
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "symlink in build")
        rel = path.relative_to(root).as_posix()
        if path.is_file() and rel not in ("integrity.sha256", "COMPLETE"):
            files.append(f"{file_hash(path)}  {rel}\n")
    return "".join(files).encode()


def seal(root, manifest: BuildManifest):
    (root / "COMPLETE.partial").unlink(missing_ok=True)
    write_json(root / "manifest.json", manifest)
    write(root / "integrity.sha256", checksums(root))
    verify(root, sealing=True)
    write(root / "COMPLETE", (file_hash(root / "integrity.sha256") + "\n").encode())


def verify_pair(root, i, manifest, license, accepted, offset, collect):
    config = manifest["config"]
    build_id = manifest["build_id"]
    shard = manifest["shards"][i]
    meta, archive = paths(i)
    require(shard == read(root / f"part-{i:05d}.json"), "wrong receipt")
    require(shard["files"] == {p: info(root / p) for p in (meta, archive)}, "invalid shard")
    require(0 < shard["rows"] <= config["shard_rows"], "invalid shard length")
    require((root / archive).stat().st_size <= config["shard_bytes"], "oversized archive")
    table = pq.read_table(root / meta)
    require(
        table.schema == SampleRecord.arrow_schema() and table.num_rows == shard["rows"],
        "invalid parquet",
    )
    with tarfile.open(root / archive, mode="r:") as tar:
        for j, row in enumerate(table.to_pylist()):
            sid = row["sample_id"]
            require(
                sid
                == accepted[offset + j]
                == digest([license.source_id, license.source_revision, row["source_item_id"]]),
                "identity mismatch",
            )
            require(
                row["build_id"] == build_id
                and row["schema_version"] == SCHEMA
                and row["preprocess_version"] == PREPROCESS
                and row["source_id"] == license.source_id
                and row["source_revision"] == license.source_revision
                and row["license_record_id"] == license.license_record_id
                and row["split"] == config["split"]
                and (row["task"], row["target_format"]) == SOURCES[license.source_id]
                and SHA256.fullmatch(row["raw_image_sha256"])
                and SHA256.fullmatch(row["source_pixel_sha256"])
                and SHA256.fullmatch(row["source_file_sha256"]),
                "invalid provenance",
            )
            validate_target(row["target"], row["task"])
            require(sha(row["target"].encode()) == row["target_sha256"], "target mismatch")
            member = tar.next()
            require(
                member
                and member.isfile()
                and member.name == sid + ".png"
                and 0 < member.size <= MAX_IMAGE
                and row["image_relpath"] == f"{archive}/{member.name}",
                "invalid member",
            )
            raw = tar.extractfile(member).read()
            image, mode = decode(raw)
            require(
                sha(raw) == row["image_sha256"]
                and image.size == (row["width"], row["height"])
                and mode == row["image_mode"] == "RGB"
                and fingerprints(image) == (row["pixel_sha256"], row["phash"]),
                "image mismatch",
            )
            if collect:
                collect(row)
        require(tar.next() is None, "extra member")
    return table.num_rows


def verify(root, *, sealing=False, collect=None):
    integrity = root / "integrity.sha256"
    if not sealing:
        require((root / "COMPLETE").read_text() == file_hash(integrity) + "\n", "incomplete build")
    require(checksums(root) == integrity.read_bytes(), "checksum mismatch")
    manifest = read(root / "manifest.json")
    config = manifest["config"]
    require(manifest["schema_version"] == config["schema_version"] == SCHEMA, "unsupported schema")
    require(manifest["build_id"] == digest(config) == read(root / "build.json"), "invalid build")
    permission = read(root / "permissions.json")
    license = approve(permission, config["source"], config["split"])
    require(digest(permission) == config["license_sha256"], "permission mismatch")
    require(
        license.source_revision == config["source_revision"]
        and license.index_sha256 == config["index_sha256"],
        "license mismatch",
    )
    summary = read(root / "validation_summary.json")
    audit = read(root / "audit.json")
    pairs = read(root / "candidates.json")
    accepted = [r["sample_id"] for r in audit if r["reason"] is None]
    reasons = Counter(r["reason"] for r in audit if r["reason"] is not None)
    require(
        summary == manifest["summary"]
        and len(audit) == summary["sampled"]
        and len(accepted) == len(set(accepted)) == summary["accepted"]
        and reasons == summary["rejected"]
        and len(audit) <= config["max_examples"]
        and summary["candidate_pairs"] == len(pairs) + summary["unlisted_pairs"],
        "summary mismatch",
    )
    expected = {
        "build.json",
        "permissions.json",
        "validation_summary.json",
        "audit.json",
        "candidates.json",
        "manifest.json",
        "integrity.sha256",
    }
    if not sealing:
        expected.add("COMPLETE")
    offset = 0
    for i in range(len(manifest["shards"])):
        expected.update((*paths(i), f"part-{i:05d}.json"))
        offset += verify_pair(root, i, manifest, license, accepted, offset, collect)
    require(offset == len(accepted), "wrong total")
    require(
        {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == expected,
        "unexpected or missing files",
    )
    return manifest
