"""Internal timed subprocess. All generated payloads stay inside the supervisor directory."""

import json
import resource
import sys
import tarfile
from io import BytesIO
from pathlib import Path
from time import monotonic

import pyarrow as pa
import pyarrow.parquet as pq
from imagehash import phash

from smolocr.data.manifest import read, require
from smolocr.data.schema import canonical, digest, file_hash, sha
from smolocr.data.validate import png
from smolocr.measurement import FixtureMeter, mock_image

from .plan import ROOT, Plan, Scope, schedule
from .report import assess, summarize
from .runner import Disk


def measure(meter, stratum, fixture):
    row = meter.measure(fixture)
    image = row["image"]
    row.update(
        stratum=stratum,
        source_item_id=fixture.sample,
        source_file_sha256=row["fixture_sha256"],
        raw_image_sha256=image["png_sha256"],
        image_sha256=image["png_sha256"],
        source_pixel_sha256=image["pixel_sha256"],
        pixel_sha256=image["pixel_sha256"],
        render_or_crop_metadata='{"crop":null}',
        phash=str(phash(mock_image(fixture.width, fixture.height))),
        rights="generated_fixture_only",
    )
    return row


def shard(disk, number, batch):
    """Diagnostic format. Buffer one bounded pair so sizes are known before any write."""
    archive = BytesIO()
    records = []
    with tarfile.open(fileobj=archive, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for row, fixture in batch:
            raw = png(mock_image(fixture.width, fixture.height))
            require(sha(raw) == row["image_sha256"], "image changed")
            require(sha(fixture.target.encode()) == row["target_sha256"], "label changed")
            member = tarfile.TarInfo(row["sample_id"] + ".png")
            member.size = len(raw)
            tar.addfile(member, BytesIO(raw))
            records.append(
                dict(sample_id=row["sample_id"], target=fixture.target, measurement=canonical(row))
            )
    buffer = BytesIO()
    pq.write_table(pa.Table.from_pylist(records), buffer, compression="zstd")
    stem = f"part-{number:03d}"
    sizes = {}
    for ext, stream in (("tar", archive), ("parquet", buffer)):
        name = stem + "." + ext
        payload = stream.getvalue()
        disk.put(name, payload)
        sizes[name] = len(payload)
    return sizes


def execute(root, count, stop):
    config = read(root / "plan.json")["config"]
    args = config["plan"].copy()
    args["scopes"] = tuple(Scope(**s) for s in args["scopes"])
    plan = Plan(**args)
    build_id = digest(config)
    fixtures = list(schedule(plan))
    require(0 <= count < stop <= len(fixtures), "attempt cap")
    meter = FixtureMeter(ROOT / "configs")
    disk = Disk(root, plan.disk_bytes)
    started = monotonic()
    rows = []
    for i, (stratum, fixture) in enumerate(fixtures[:stop]):
        name = f"attempt-{i:03d}.json"
        if i < count:
            row = read(root / name)
        else:
            row = measure(meter, stratum, fixture)
            row["build_id"] = build_id
            disk.put(name, canonical(row) + b"\n")
        rows.append(row)
    measured = monotonic()
    sizes = {}
    if stop == len(fixtures):
        pairs, held_out = assess(rows)
        summary = summarize(rows, len(pairs))
        disk.put("pairs.jsonl", b"".join(canonical(p) + b"\n" for p in pairs))
        with (root / "pairs.jsonl").open("rb") as stream:
            missing = len(pairs) - sum(1 for _ in stream)
        summary.update(benchmark=held_out, unlisted_pairs=missing)
        require(missing == 0, "incomplete review queue")
        disk.put("rows.jsonl", b"".join(canonical(r) + b"\n" for r in rows))
        disk.put("summary.json", json.dumps(summary, indent=2, sort_keys=True).encode() + b"\n")
        screened = monotonic()
        accepted = [
            (r, f) for r, (_, f) in zip(rows, fixtures, strict=True) if r["disposition"] == "kept"
        ]
        for i in range(0, len(accepted), 20):
            sizes.update(shard(disk, i // 20, accepted[i : i + 20]))
    else:
        screened = measured
    packed = monotonic()
    # Test all persisted bytes against the payloads, including empty candidate files.
    for name, expected in disk.hashes.items():
        require(file_hash(root / name) == expected, "write verification failed")
    seconds = monotonic() - packed
    return dict(
        measure_s=measured - started,
        screen_s=screened - measured,
        shard_s=packed - screened,
        checksum_s=seconds,
        shard_bytes=sizes,
        peak_worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    print(json.dumps(execute(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))))
