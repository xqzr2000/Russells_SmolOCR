"""Phase 1B arithmetic and labels, independent of any external assets."""

import json
import socket
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("imagehash")

from smolocr.data.schema import canonical, file_hash, sha
from smolocr.data.validate import pixel_hash
from smolocr.measurement import Fixture, FixtureMeter, main, mock_image
from smolocr.model.tokens import sequence_length

FIXTURES = Path("tests/fixtures/phase1b.jsonl")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", fail)
    monkeypatch.setattr(socket.socket, "connect", fail)
    monkeypatch.setattr(socket.socket, "connect_ex", fail)


@pytest.fixture
def meter():
    return FixtureMeter()


@pytest.mark.parametrize(
    "width,height,rows,cols,image_positions",
    [
        (512, 512, 1, 1, 257),
        (513, 512, 1, 2, 771),
        (1024, 512, 1, 2, 771),
        (512, 513, 2, 1, 771),
        (1024, 1536, 3, 2, 1799),
        (2048, 2048, 4, 4, 4369),
        (1, 4096, 8, 1, 2313),
    ],
)
def test_layout(meter, width, height, rows, cols, image_positions):
    row = meter.measure(Fixture("synthetic_lines", "edges", width, height, "AB"))
    image, counts = row["image"], row["positions"]
    assert (image["width"], image["height"]) == (width, height)
    assert (image["processed_width"], image["processed_height"]) == (cols * 512, rows * 512)
    assert (image["rows"], image["cols"]) == (rows, cols)
    assert image["extra_overview"] is (rows * cols > 1)
    tags = ["<|global_image|>"]
    if rows * cols > 1:
        tags += [f"<row_{r}_col_{c}>" for r in range(1, rows + 1) for c in range(1, cols + 1)]
    assert [tile["tag"] for tile in image["tiles"]] == tags
    assert counts["tags"] == len(tags)
    assert counts["visual"] == 256 * len(tags)
    assert counts["total"] == image_positions + 4 + 2 + 2
    assert counts["total"] == sequence_length(width, height, 4, 2) + 2
    assert counts["overflow"] is (image_positions > 4096)


def test_local_pixels_and_overview(meter):
    image = meter.measure(Fixture("synthetic_lines", "pad", 513, 256, "AB"))["image"]
    assert (image["global_content_width"], image["global_content_height"]) == (512, 256)
    original = mock_image(513, 256)
    canvas = Image.new("RGB", (1024, 512), "white")
    canvas.paste(original)
    global_tile = Image.new("RGB", (512, 512), "white")
    global_tile.paste(original.resize((512, 256), Image.Resampling.NEAREST))
    expected = [global_tile, canvas.crop((0, 0, 512, 512)), canvas.crop((512, 0, 1024, 512))]
    assert [t["pixel_sha256"] for t in image["tiles"]] == [pixel_hash(t) for t in expected]


@pytest.mark.parametrize("length", [3832, 3833, 3834, 8192, 256 * 1024])
def test_count_before_truncation(meter, length):
    row = meter.measure(Fixture("synthetic_blocks", "limit", 512, 512, "x" * length))
    p = row["positions"]
    assert p["target"] == length
    assert p["total"] == length + 263
    assert p["limit"] == 4096
    assert p["overflow"] is (length > 3833)
    assert p["excess"] == max(0, length - 3833)


@pytest.mark.parametrize(
    "source,target,reason",
    [
        ("synthetic_lines", " ", "empty_target"),
        ("unimer", "x^{", "invalid_latex"),
        ("pubtabnet", "no grid", "invalid_html"),
        ("synthetic_blocks", "\ud800", "invalid_utf8"),
        ("olmocr_pages", "a" * (256 * 1024 + 1), "invalid_target"),
    ],
)
def test_invalid_is_never_a_short_answer(meter, source, target, reason):
    row = meter.measure(Fixture(source, "bad", 43, 27, target))
    assert row["status"] == "rejected"
    assert row["reason"] == reason
    assert row["positions"] is None


def test_fictional_identity_and_hashes(meter):
    def row(target):
        return meter.measure(Fixture("synthetic_lines", "id", 51, 99, target))

    first, second = row("é"), row("e")
    assert first["positions"]["target"] == 2
    assert first["sample_id"] == second["sample_id"]
    assert first["fixture_sha256"] != second["fixture_sha256"]
    assert first["target_sha256"] == sha("é".encode())
    assert "é" not in json.dumps(first, ensure_ascii=False)
    assert first["image"] == second["image"]
    assert first["stage"] == 1
    pins = first["provenance"]
    assert pins["model_config_sha256"] == (
        "53c43aa9f13b1a3c649922a0d3a6df86753ded63e3f33e2881ed0c09ed260c81"
    )
    path = Path("configs/phase1b-candidates.json")
    assert (
        pins["metadata_only_sha256"]
        == file_hash(path)
        == ("d0d6ae9e2ef2b6968031ffd1f7ca4b1b718977bc39bea87facc713817eacb3e5")
    )
    candidates = json.loads(path.read_bytes())
    assert pins["candidate_revisions"] == {
        name: candidates[name]["revision"] for name in ("tokenizer", "vision", "layout")
    }


def test_cli_replay_and_totals(capsysbinary):
    main([str(FIXTURES)])
    raw = capsysbinary.readouterr().out
    main([str(FIXTURES)])
    assert capsysbinary.readouterr().out == raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert b"".join(canonical(r) + b"\n" for r in rows) == raw
    assert len(rows) == len({r["sample_id"] for r in rows}) == 8
    for r in rows:
        assert r["mode"] == "simulated" and r["schema"] == "smolocr.measurement.v1"
        assert r["source_revision"] == "fiction-v1"
        assert r["benchmark_coverage"] == "uncleared" and r["training_cleared"] is False
        assert (
            r["provenance"]["tokenizer_parity"] == r["provenance"]["vision_parity"] == "unverified"
        )
    assert [(r["prompt"], r["positions"]["prompt"]) for r in rows[2:5]] == [
        ("OCR:", 4),
        ("Table:", 6),
        ("Formula:", 8),
    ]
    combined, answer = rows[5:7]
    assert combined["image"] == answer["image"]
    assert combined["positions"]["total"] == 3000
    assert answer["positions"]["target"] == 3000
    assert answer["positions"]["total"] == 4805
    assert answer["positions"]["excess"] == 709
    assert rows[-1]["reason"] == "empty_target"


@pytest.mark.parametrize("width", [0, -1, True, 512.5, 4097])
def test_invalid_dimensions(width):
    with pytest.raises(ValueError, match="dimensions"):
        Fixture("unimer", "size", width, 512, "a")


def test_cli_ambiguous_inputs(tmp_path, capsys):
    path = tmp_path / "bad.jsonl"
    for data, reason in [
        ('{"width":1,"width":2}', "ambiguous JSON"),
        (FIXTURES.read_text().splitlines(True)[0] * 2, "duplicate fixture"),
    ]:
        path.write_text(data)
        with pytest.raises(SystemExit) as error:
            main([str(path)])
        assert error.value.code == 2
        assert reason in capsys.readouterr().err


def test_metadata_cannot_turn_on_real_measurement(tmp_path):
    base = Path("configs")
    (tmp_path / "model.yaml").write_bytes((base / "model.yaml").read_bytes())
    candidates = "phase1b-candidates.json"
    pins = json.loads((base / candidates).read_bytes())
    pins["status"] = "verified"
    (tmp_path / candidates).write_bytes(canonical(pins))
    with pytest.raises(ValueError, match="incompatible"):
        FixtureMeter(tmp_path)
