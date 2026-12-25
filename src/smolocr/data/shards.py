"""Local single-writer staging and portable paired Parquet/USTAR shards."""

import json
import os
import tarfile
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .schema import SampleRecord, canonical, file_hash


def paths(i):
    return (f"metadata/part-{i:05d}.parquet", f"images/part-{i:05d}.tar")


@contextmanager
def atomic(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("wb") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def write(path, value):
    with atomic(path) as stream:
        stream.write(value)


def write_json(path, value):
    write(path, canonical(value) + b"\n")


def info(path):
    return {"bytes": path.stat().st_size, "sha256": file_hash(path)}


def tar_size(packed):
    # USTAR uses 512-byte blocks with two end blocks, padded to a tar record.
    return ((packed + 1024 + 10239) // 10240) * 10240


def member_size(raw):
    return 512 + ((len(raw) + 511) // 512) * 512


def save_pair(stage, i, items):
    meta, archive = paths(i)
    receipt = stage / f"part-{i:05d}.json"
    rows = [row for row, _ in items]
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        if (
            saved["files"] != {p: info(stage / p) for p in (meta, archive)}
            or pq.read_table(stage / meta).to_pylist() != rows
        ):
            raise ValueError("invalid checkpoint")
        return saved
    with (
        atomic(stage / archive) as stream,
        tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as tar,
    ):
        for row, raw in items:
            header = tarfile.TarInfo(row["sample_id"] + ".png")
            header.size = len(raw)
            tar.addfile(header, BytesIO(raw))
    with atomic(stage / meta) as stream:
        table = pa.Table.from_pylist(rows, schema=SampleRecord.arrow_schema())
        pq.write_table(table, stream, compression="zstd", use_dictionary=False)
    entry = {"rows": len(rows), "files": {p: info(stage / p) for p in (meta, archive)}}
    write_json(receipt, entry)
    return entry
