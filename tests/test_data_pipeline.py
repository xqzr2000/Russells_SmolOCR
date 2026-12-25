"""Everything here is generated locally. No real license or benchmark data is required."""

import json
import random
import shutil
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("pyarrow")
pytest.importorskip("imagehash")

from smolocr.data import dedupe, pipeline, shards
from smolocr.data.cli import main, summarize
from smolocr.data.manifest import checksums, read, verify
from smolocr.data.pipeline import prepare
from smolocr.data.schema import canonical, digest, file_hash, sha
from smolocr.data.validate import fingerprints, validate_target

FIXTURE = Path(__file__).parent / "fixtures/data"


def demo(tmp_path):
    return dict(
        source="synthetic_lines",
        input=FIXTURE,
        output=tmp_path / "build",
        seed=0,
        max_examples=20,
        split="train",
        license_ledger=FIXTURE / "permissions.json",
        shard_rows=2,
    )


def make_input(tmp_path, rows, source="unimer"):
    args = demo(tmp_path)
    local = tmp_path / "inputs"
    local.mkdir(exist_ok=True)
    args.update(source=source, input=local, license_ledger=tmp_path / "permissions.json")
    complete = []
    for i, row in enumerate(rows):
        defaults = dict(
            source=source,
            revision="fiction-v1",
            id=str(i),
            group=f"page-{i}",
            split="train",
            target="x^2",
        )
        if not source.startswith("synthetic_"):
            defaults.update(image="image.png", image_sha256=file_hash(local / "image.png"))
        if source == "unimer":
            defaults.update(subset="UniMER-1M")
        complete.append(defaults | row)
    (local / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in complete))
    license = read(FIXTURE / "permissions.json")
    license.update(
        source_id=source,
        splits=["train", "validation", "test", "held-out"],
        index_sha256=digest(sorted(complete, key=canonical)),
    )
    args["license_ledger"].write_text(json.dumps(license))
    return args


@pytest.fixture
def assets(tmp_path):
    local = tmp_path / "inputs"
    local.mkdir()
    for name, color, level in [("image", 128, 0), ("same", 128, 9), ("near", 129, 0)]:
        Image.new("L", (40, 20), color).save(local / f"{name}.png", compress_level=level)
    (local / "bad.png").write_bytes(b"corrupt")

    def row(name):
        return dict(image=name + ".png", image_sha256=file_hash(local / (name + ".png")))

    return row


def test_cli(tmp_path, capsys):
    output = tmp_path / "out"
    args = [
        "prepare",
        "--source",
        "synthetic_lines",
        "--input",
        str(FIXTURE),
        "--license-ledger",
        str(FIXTURE / "permissions.json"),
        "--output",
        str(output),
        "--split",
        "train",
        "--seed",
        "0",
        "--max-examples",
        "20",
    ]
    main([*args, "--dry-run"])
    dry = json.loads(capsys.readouterr().out)
    assert not list(tmp_path.iterdir()) and dry["accepted"] == 3
    assert dry["rejected"] == {"duplicate_image": 1, "empty_target": 1}
    main(args)
    for cmd in ("verify", "summarize"):
        main([cmd, "--output", str(output)])
    assert all(
        json.loads(line)["build_id"] == dry["build_id"]
        for line in capsys.readouterr().out.splitlines()
    )
    with pytest.raises(SystemExit) as error:
        main(["verify", "--output", str(tmp_path / "absent")])
    assert error.value.code != 0


def test_reordered_files_identical_idempotent_and_portable(tmp_path):
    args = demo(tmp_path)
    result = prepare(**args)
    assert prepare(**args) == result
    assert [s["rows"] for s in result["shards"]] == [2, 1]
    local = tmp_path / "reversed"
    local.mkdir()
    for i, line in enumerate(reversed((FIXTURE / "lines.jsonl").read_text().splitlines())):
        (local / f"{i}.jsonl").write_text(line)
    out2 = tmp_path / "second"
    assert prepare(**(args | dict(input=local, output=out2))) == result
    assert checksums(out2) == checksums(args["output"])
    assert verify(shutil.copytree(out2, tmp_path / "staged")) == result
    assert len(read(out2 / "audit.json")) == 5
    _, stats = summarize(out2)
    assert stats["target_characters"]["p50"] == len("Window seat 12A")
    assert stats["target_characters"]["max"] == len("Train 17 leaves at noon")
    assert stats["width_px"]["max"] > 0
    with pytest.raises(ValueError, match="changed input"):
        prepare(**(args | dict(seed=55)))
    assert prepare(**(args | dict(max_examples=2, dry_run=True)))["summary"]["sampled"] == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("decision", "needs_review"),
        ("source_revision", "main"),
        ("source_revision", ""),
        ("terms", "unknown"),
        ("underlying_rights", "blocked"),
        ("source_id", "omnidocbench_v1_5"),
        ("reviewer", None),
        ("splits", ["test"]),
        ("source_revision", "a" * 40),
    ],
)
def test_approval(tmp_path, field, value):
    args = demo(tmp_path)
    license = read(args["license_ledger"])
    license[field] = value
    path = tmp_path / "ledger"
    path.write_text(json.dumps(license))
    with pytest.raises(ValueError, match="source_not_approved"):
        prepare(**(args | dict(license_ledger=path)))
    assert not args["output"].exists()


def test_changed_inputs(tmp_path, assets):
    args = make_input(tmp_path, [{}])
    prepare(**args)
    (args["input"] / "image.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed input"):
        prepare(**args)
    index = args["input"] / "items.jsonl"
    index.write_text(index.read_text().replace("x^2", "changed"))
    with pytest.raises(ValueError, match="source_not_approved"):
        prepare(**args)
    with pytest.raises(ValueError, match="source_not_approved"):
        prepare(**(args | dict(license_ledger=tmp_path / "missing")))


def test_counted_failures(tmp_path, assets):
    (tmp_path / "inputs/link").symlink_to(tmp_path / "outside")
    rows = [
        assets("bad"),
        {"image": "missing.png"},
        {"image": "../escape"},
        {"image": "link"},
        {"image_sha256": "0" * 64},
        {"crop": [0, 0, 41, 20]},
        {"crop": [3, 0, 3, 3]},
        {"target": ""},
        {"target": "x^{"},
        {"subset": "HME100K"},
        {"id": ""},
        {"id": "a"},
        {"id": "a"},
        assets("same"),
    ]
    args = make_input(tmp_path, rows)
    result = prepare(**args)
    assert result["summary"]["accepted"] == 1
    assert result["summary"]["rejected"] == {
        "corrupt_image": 1,
        "missing_image": 1,
        "invalid_path": 2,
        "image_mismatch": 1,
        "invalid_crop": 2,
        "empty_target": 1,
        "invalid_latex": 1,
        "invalid_subset": 1,
        "missing_identity": 1,
        "duplicate_id": 1,
        "duplicate_image": 1,
    }
    verify(args["output"])


@pytest.mark.parametrize("seed", [0, 1, 11])
def test_contradictory_labels_and_ids_reject_both_orders(tmp_path, assets, seed):
    rows = [
        {},
        assets("same") | {"target": "z"},
        assets("near") | {"id": "a"},
        assets("near") | {"id": "a", "crop": [0, 0, 30, 20]},
    ]
    args = make_input(tmp_path, rows)
    result = prepare(**(args | dict(seed=seed)))
    assert result["summary"]["accepted"] == 0
    assert result["summary"]["rejected"] == {"conflicting_target": 2, "conflicting_id": 2}


def test_blocks(tmp_path):
    args = make_input(tmp_path, [{"target": "Item\n7"}, {"target": "\u2603"}], "synthetic_blocks")
    prepare(**args)
    records = []
    assert verify(args["output"], collect=records.append)["summary"]["rejected"] == {
        "unsupported_glyph": 1
    }
    assert records[0]["target"] == "Item\n7"
    assert json.loads(records[0]["render_or_crop_metadata"])["size"] == 20


def test_pages(tmp_path, assets):
    args = make_input(
        tmp_path,
        [dict(page=1, dpi=150, pdf_sha256="a" * 64, crop=[1, 2, 10, 14]), {"page": 0}],
        "olmocr_pages",
    )
    assert prepare(**args)["summary"]["rejected"] == {"invalid_page": 1}
    records = []
    verify(args["output"], collect=records.append)
    row = records[0]
    assert (row["width"], row["height"], row["source_mode"]) == (9, 12, "L")
    assert row["source_pixel_sha256"] != row["pixel_sha256"]
    assert json.loads(row["render_or_crop_metadata"])["page"] == 1


def test_tables(tmp_path, assets):
    html = {
        "structure": {"tokens": ["<tr>", "<td>", "</td>", "</tr>"]},
        "cells": [{"tokens": ["A", "&", "B"]}],
    }
    args = make_input(tmp_path, [{"target": "<table><tr>"}, {"target": None}], "pubtabnet")
    # Replace the second target with PubTabNet's structure/cells representation.
    path = args["input"] / "items.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    del rows[1]["target"]
    rows[1]["html"] = html
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ledger = read(args["license_ledger"])
    ledger.update(index_sha256=digest(sorted(rows, key=canonical)))
    args["license_ledger"].write_text(json.dumps(ledger))
    assert prepare(**args)["summary"]["rejected"] == {"invalid_html": 1}
    records = []
    verify(args["output"], collect=records.append)
    assert records[0]["target"] == "<table><tr><td>A&amp;B</td></tr></table>"


@pytest.mark.parametrize(
    "body",
    [
        "<tr><td rowspan='2'>x</td></tr>",
        "<tr><td>x</td></tr><tr><td colspan='2'>y</td></tr>",
        "<tr><td>unclosed",
    ],
)
def test_bad_tables(body):
    with pytest.raises(ValueError, match="invalid_html"):
        validate_target("<table>" + body + "</table>", "table")


@pytest.mark.parametrize("held", [{"id": "0"}, {"group": "page-0"}, {"image": "same.png"}])
def test_split_leakage(tmp_path, assets, held):
    other = assets("same" if "image" in held else "near")
    args = make_input(tmp_path, [{}, other | held | {"split": "validation"}])
    assert prepare(**args)["summary"]["rejected"] == {"split_leakage": 1}


def test_cross_build_and_phash_collision(tmp_path, assets):
    args = make_input(tmp_path, [{}, assets("near")])
    result = prepare(**args, phash_threshold=0)
    assert result["summary"]["accepted"] == 2
    (pair,) = read(args["output"] / "candidates.json")
    assert pair["distance"] == 0 and pair["disposition"] == "pending_review"
    args2 = make_input(tmp_path, [assets("same") | dict(id="unseen", group="unseen")])
    args2.update(output=tmp_path / "other", exclude_build=[args["output"]])
    assert prepare(**args2)["summary"]["rejected"] == {"split_leakage": 1}


def test_benchmark_exact_and_near(tmp_path, assets):
    args = make_input(tmp_path, [{}, assets("near")])
    pixels, phash = fingerprints(Image.new("RGB", (40, 20), (128, 128, 128)))
    index = tmp_path / "bench.jsonl"
    row = dict(
        revision=dedupe.REVISION,
        id="unseen",
        group="hidden",
        pixels=pixels,
        phash=phash,
        raw="f" * 64,
    )
    index.write_text(json.dumps(row))
    result = prepare(**args, benchmark_index=index)
    assert result["summary"]["rejected"] == {"benchmark_overlap": 1}
    assert result["summary"]["benchmark_coverage"] == "uncleared"
    assert read(args["output"] / "candidates.json")[0]["other"] == "omnidocbench:unseen"
    with pytest.raises(ValueError, match="pinned"):
        prepare(**args, benchmark_annotations=index)


def test_full_annotation_index(tmp_path, monkeypatch):
    args = make_input(tmp_path, [{"id": "private-page#28"}], "synthetic_lines")
    path = tmp_path / "annotation.json"
    path.write_text(
        json.dumps(
            [{"page_info": {"image_path": "private-page"}, "layout_dets": [{"anno_id": 28}]}]
        )
    )
    monkeypatch.setattr(dedupe, "ANNOTATIONS_SHA256", file_hash(path))
    manifest = prepare(**args, benchmark_annotations=path)
    assert manifest["summary"]["rejected"] == {"benchmark_overlap": 1}
    assert manifest["config"]["benchmark"]["annotation_pages"] == 1


@pytest.mark.parametrize(
    "name",
    [
        "manifest.json",
        "metadata/part-00000.parquet",
        "images/part-00000.tar",
        "COMPLETE",
        "integrity.sha256",
        "permissions.json",
        "audit.json",
    ],
)
def test_tampering(tmp_path, name):
    args = demo(tmp_path)
    prepare(**args)
    out = args["output"]
    with (out / name).open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError):
        verify(out)
    with pytest.raises(ValueError):
        prepare(**args)


def test_schema_even_after_rehash(tmp_path):
    args = demo(tmp_path)
    manifest = prepare(**args)
    out = args["output"]
    manifest["schema_version"] = 98
    shards.write_json(out / "manifest.json", manifest)
    (out / "integrity.sha256").write_bytes(checksums(out))
    (out / "COMPLETE").write_text(sha(checksums(out)) + "\n")
    with pytest.raises(ValueError, match="unsupported schema"):
        verify(out)


@pytest.mark.parametrize("damage", [False, True])
def test_interrupted_shard_write(tmp_path, monkeypatch, damage):
    args = demo(tmp_path)
    stage = tmp_path / "build.partial"
    real = shards.pq.write_table

    def fail(table, stream, **kwargs):
        if "00001" in stream.name:
            stream.write(b"unfinished")
            raise OSError("lost disk")
        real(table, stream, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(shards.pq, "write_table", fail)
        with pytest.raises(OSError, match="lost disk"):
            prepare(**args)
    assert not args["output"].exists()
    assert (stage / "metadata/part-00001.parquet.partial").exists()
    with pytest.raises(ValueError, match="changed input"):
        prepare(**(args | dict(seed=1)))
    first = stage / "images/part-00000.tar"
    inode = first.stat().st_ino
    if damage:
        first.write_bytes(b"damaged")
        with pytest.raises(ValueError, match="checkpoint"):
            prepare(**args)
    else:
        result = prepare(**args)
        assert (args["output"] / "images/part-00000.tar").stat().st_ino == inode
        assert result == prepare(**(args | dict(output=tmp_path / "clean")))
        assert not list(args["output"].rglob("*.partial"))


def test_interrupted_publish(tmp_path, monkeypatch):
    args = demo(tmp_path)
    seal = pipeline.seal

    def fail(stage, manifest):
        seal(stage, manifest)
        raise OSError("stop before rename")

    with monkeypatch.context() as m:
        m.setattr(pipeline, "seal", fail)
        with pytest.raises(OSError):
            prepare(**args)
    assert prepare(**args) == verify(args["output"])


def test_byte_bound_and_reject_oversized(tmp_path, assets):
    local = tmp_path / "inputs"

    rng = random.Random(33)
    rows = []
    for i, size in enumerate([40, 40, 200]):
        name = f"noise{i}"
        Image.frombytes("RGB", (size, size), rng.randbytes(size * size * 3)).save(
            local / f"{name}.png"
        )
        rows.append(assets(name))
    args = make_input(tmp_path, rows)
    result = prepare(**args, shard_bytes=10240)
    assert result["summary"]["rejected"] == {"oversized_member": 1}
    assert len(result["shards"]) == 2
    assert all(p.stat().st_size == 10240 for p in (args["output"] / "images").iterdir())


def test_held_out_fixture_is_never_a_training_source(tmp_path):
    known = read(Path(__file__).parents[1] / "results/phase0a-50.json")["crops"][0]
    args = make_input(tmp_path, [{"group": known["image_path"]}], "synthetic_lines")
    assert prepare(**args)["summary"]["rejected"] == {"benchmark_overlap": 1}
    with pytest.raises(ValueError, match="source_not_approved"):
        prepare(**(args | dict(source="omnidocbench_v1_5")))


@pytest.mark.parametrize("case", ["invalid_json", "duplicate_key"])
def test_broken_index_fails_before_build(tmp_path, case):
    args = demo(tmp_path)
    path = tmp_path / "input.jsonl"
    path.write_text('{"id":"one","id":"two"}' if case == "duplicate_key" else "{")
    with pytest.raises(ValueError):
        prepare(**(args | dict(input=path)))
    assert not args["output"].exists()


def test_invalid_target_encoding(tmp_path):
    args = make_input(tmp_path, [{"target": "\ud800"}], "synthetic_lines")
    assert prepare(**args)["summary"]["rejected"] == {"invalid_utf8": 1}


def test_escaped_latex_delimiters():
    validate_target(r"\{a^{2}\}", "formula")
    with pytest.raises(ValueError, match="invalid_latex"):
        validate_target("a}\\{", "formula")


def test_partial_completion_marker(tmp_path, monkeypatch):
    args = demo(tmp_path)
    from smolocr.data import manifest

    def interrupt(path, value):
        if path.name == "COMPLETE":
            path.with_suffix(".partial").write_bytes(b"half")
            raise OSError("crash")
        shards.write(path, value)

    with monkeypatch.context() as m:
        m.setattr(manifest, "write", interrupt)
        with pytest.raises(OSError):
            prepare(**args)
    assert prepare(**args) == verify(args["output"])
