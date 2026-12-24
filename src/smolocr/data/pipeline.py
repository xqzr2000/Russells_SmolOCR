"""Bounded preparation, with one immutable output directory per build."""

import fcntl
import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .dedupe import Index, benchmark
from .manifest import read, require, seal, verify
from .schema import SCHEMA, BuildManifest, Rejected, digest, environment
from .shards import member_size, paths, save_pair, tar_size, write_json
from .sources import identity, load_index, read_approval, record


@contextmanager
def staging(output, build_id, dry_run):
    if dry_run:
        yield None
        return
    stage = output.with_name(output.name + ".partial")
    stage.mkdir(parents=True, exist_ok=True)
    require(
        not stage.is_symlink() and not any(p.is_symlink() for p in stage.rglob("*")),
        "invalid staging path",
    )
    # Lock the directory itself. A process exit releases the lock even after a crash.
    fd = os.open(stage, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = stage / "build.json"
        if marker.exists():
            require(read(marker) == build_id, "changed input or config")
        else:
            require(all(p.name == "build.json.partial" for p in stage.iterdir()), "unknown stage")
            write_json(marker, build_id)
        require(not output.exists(), "output exists")
        yield stage
        stage.rename(output)
    finally:
        os.close(fd)


def screen(root, selected, license, build_id, index, shard_bytes):
    """Keep fingerprints in RAM. Contradictory labels invalidate all copies."""
    audit, valid, accepted = [], [], []
    for row in selected:
        entry = {"sample_id": identity(row), "row_sha256": digest(row), "reason": None}
        audit.append(entry)
        try:
            sample, raw = record(root, row, license, build_id)
            if tar_size(member_size(raw)) > shard_bytes:
                raise Rejected("oversized_member")
            index.observe(sample)
            # Avoid retaining generated HTML and other large labels twice.
            del sample["target"]
            valid.append((entry, row, sample))
        except Rejected as exc:
            entry["reason"] = str(exc)
    for entry, row, sample in valid:
        entry["reason"] = index.consider(sample)
        if entry["reason"] is None:
            accepted.append((row, sample["image_sha256"]))
    return audit, accepted


def emit(root, stage, accepted, license, build_id, shard_rows, shard_bytes):
    """Re-read accepted images in bounded batches and check for mid-build drift."""
    shards, batch = [], []
    packed = 0
    for row, expected in accepted:
        sample, raw = record(root, row, license, build_id)
        require(sample["image_sha256"] == expected, "input changed during build")
        size = member_size(raw)
        if len(batch) >= shard_rows or tar_size(packed + size) > shard_bytes:
            shards.append(save_pair(stage, len(shards), batch))
            batch, packed = [], 0
        sample["image_relpath"] = f"{paths(len(shards))[1]}/{sample['sample_id']}.png"
        batch.append((sample, raw))
        packed += size
    if batch:
        shards.append(save_pair(stage, len(shards), batch))
    return shards


def prepare(
    *,
    source: str,
    input: Path,
    output: Path,
    license_ledger: Path,
    split: str,
    seed: int,
    max_examples: int,
    shard_rows=1024,
    shard_bytes=256 * 1024**2,
    phash_threshold=4,
    benchmark_index=None,
    benchmark_annotations=None,
    exclude_build=(),
    dry_run=False,
):
    require(
        0 <= phash_threshold <= 64 and max_examples > 0 and shard_rows > 0 and shard_bytes >= 10240,
        "invalid limits",
    )
    license = read_approval(license_ledger, source, split)
    root, rows, assets = load_index(input, license)
    index = Index(phash_threshold)
    held_out = benchmark(index, benchmark_index, benchmark_annotations)
    exclusions = []
    for directory in exclude_build:
        previous = verify(directory, collect=index.add_external)
        exclusions.append(previous["build_id"])
    config = dict(
        schema_version=SCHEMA,
        environment=environment(),
        source=source,
        source_revision=license.source_revision,
        split=split,
        seed=seed,
        max_examples=max_examples,
        shard_bytes=shard_bytes,
        shard_rows=shard_rows,
        metadata="parquet-zstd",
        images="ustar-png",
        index_sha256=license.index_sha256,
        assets_sha256=assets,
        license_sha256=digest(asdict(license)),
        phash_algorithm="imagehash.phash-8",
        phash_threshold=phash_threshold,
        benchmark=held_out,
        exclude_build=exclusions,
    )
    build_id = digest(config)
    if output.exists() and not dry_run:
        manifest = verify(output)
        require(manifest["build_id"] == build_id, "changed input or config")
        return manifest

    # Inspect other splits before ranking, including records outside the sample cap.
    other_errors = Counter()
    for row in rows:
        if row["split"] != split:
            index.protect(
                "split_leakage",
                item=row.get("id"),
                group=row.get("group"),
                raw=row.get("image_sha256"),
            )
            try:
                protected, _ = record(root, row, license, build_id)
                index.add_external(protected)
            except Rejected as exc:
                other_errors[str(exc)] += 1
    selected = [r for r in rows if r["split"] == split]
    require(selected, "empty split")
    selected.sort(key=lambda r: digest([seed, identity(r)]))
    shards = []
    with staging(output, build_id, dry_run) as stage:
        if stage and (stage / "COMPLETE").exists():
            manifest = verify(stage)
            require(manifest["build_id"] == build_id, "changed input or config")
            return manifest
        audit, accepted = screen(
            root, selected[:max_examples], license, build_id, index, shard_bytes
        )
        if stage:
            shards = emit(root, stage, accepted, license, build_id, shard_rows, shard_bytes)
        reasons = Counter(r["reason"] for r in audit if r["reason"])
        summary = dict(
            sampled=len(audit),
            accepted=len(audit) - sum(reasons.values()),
            rejected=dict(reasons),
            other_split_errors=dict(other_errors),
            candidate_pairs=index.count,
            unlisted_pairs=index.count - len(index.pairs),
            benchmark_coverage="uncleared",
            training_cleared=False,
        )
        manifest = BuildManifest(
            schema_version=SCHEMA, build_id=build_id, config=config, shards=shards, summary=summary
        )
        if stage:
            write_json(stage / "permissions.json", asdict(license))
            write_json(stage / "audit.json", audit)
            write_json(stage / "candidates.json", index.pairs)
            write_json(stage / "validation_summary.json", summary)
            seal(stage, manifest)
    return manifest
