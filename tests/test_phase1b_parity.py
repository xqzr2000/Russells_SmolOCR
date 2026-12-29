"""Audit the saved CPU observations without installing training extras or fetching assets."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/phase1b-parity"
REPORT = RESULTS / "diagnostic.json"


@pytest.fixture
def assets(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import phase1b_assets

    return phase1b_assets


@pytest.fixture
def observed():
    return json.loads(REPORT.read_bytes())["observed_cpu"]


def test_audit(assets):
    report = json.loads(REPORT.read_bytes())
    manifest = assets.manifest()
    assert report["asset_manifest_sha256"] == assets.MANIFEST
    assert not report["training_cleared"] and not report["weights_retrieved"]
    assert report["benchmark_coverage"] == "uncleared" and report["unverified"]
    assert len(manifest) == 12
    for key, item in manifest.items():
        kind, file = key.split("/", 1)
        pin = assets.pins()[kind]
        assert report["revisions"][kind] == pin["revision"]
        if file != "models/modality_projector.py":
            assert item["git_blob"] == pin["git_blob_ids"][file]
        assert file.endswith((".py", ".json"))
    record = json.loads((RESULTS / "transfer.json").read_bytes())
    for group in ("assets", "dependencies", "metadata"):
        files = manifest if group == "assets" else record[group]
        assert sum(f["bytes"] for f in files.values()) == record["payload_bytes"][group]
    assert sum(record["payload_bytes"].values()) == record["total_bytes"] <= assets.LIMIT


@pytest.mark.parametrize("used", [-1, 97_859_298, 100_000_000])
def test_budget_stops_before_network(assets, used):
    with pytest.raises(ValueError, match="budget"):
        assets.preflight(None, used)


def test_changed_advertisement_and_damaged_cache(assets, tmp_path):
    fake = SimpleNamespace(head=lambda url: SimpleNamespace(
        status_code=200, headers={"content-length": "1"}
    ))
    with pytest.raises(ValueError, match="size"):
        assets.preflight(fake, 0)
    with pytest.raises(FileNotFoundError):
        assets.checked_files(tmp_path)
    key, row = next(iter(assets.manifest().items()))
    file = tmp_path / key
    file.parent.mkdir(parents=True)
    file.write_bytes(bytes(row["bytes"]))
    with pytest.raises(ValueError, match="SHA-256"):
        assets.checked_files(tmp_path)
    with pytest.raises(ValueError, match="Git object"):
        assets.verify(key, b"x", dict(row, bytes=1, sha256=hashlib.sha256(b"x").hexdigest()))


def test_exact_limit_and_redirect_scope(assets):
    heads = {}
    for key, row in assets.manifest().items():
        kind, file = key.split("/", 1)
        pin = assets.pins()[kind]
        repo, rev = pin["repository"], pin["revision"]
        if kind == "layout":
            url = f"https://raw.githubusercontent.com/{repo}/{rev}/{file}"
        else:
            path = f"/api/resolve-cache/models/{repo}/{rev}/{file}"
            headers = {
                "location": path, "x-repo-commit": rev, "x-linked-etag": row["git_blob"],
                "x-linked-size": str(row["bytes"]),
            }
            heads[f"https://huggingface.co/{repo}/resolve/{rev}/{file}"] = SimpleNamespace(
                status_code=307, headers=headers
            )
            url = "https://huggingface.co" + path
        heads[url] = SimpleNamespace(status_code=200, headers={"content-length": row["bytes"]})
    client = SimpleNamespace(head=heads.__getitem__)
    assert len(assets.preflight(client, 97_859_297)) == 12
    for response in heads.values():
        if response.status_code == 307:
            response.headers["location"] = "https://example.invalid/other"
    with pytest.raises(ValueError, match="redirect"):
        assets.preflight(client, 0)


def test_ids_and_boundaries(observed):
    token = observed["tokenizer"]
    assert token["unsupported_grid"] == "9x1 missing r9c1"
    assert token["base"]["pad"] is None
    assert token["registered"]["pad"] == token["registered"]["eos"] == 0
    assert token["registered"]["chat_template"] is None
    assert all(len(m["base"]) > 1 for m in token["markers"])
    assert [m["registered"] for m in token["markers"]] == [[i] for i in range(49152, 49218)]
    assert all(p["registered"] == p["registered_auto"] == p["base"] == p["base_auto"]
               for p in token["probes"])
    assert token["probes"][0]["base"] == [7524, 66, 42]
    assert {j["prompt"] for j in token["joins"] if j["changes_ids"]} == {
        "OCR:", "OCR: ", "Formula:"
    }


def test_images_and_shapes(observed):
    images = observed["images"]
    edge = images["512x512"]
    assert edge["siglip"]["minimum"] == -1
    assert edge["function_default"]["tensor"]["minimum"] == 0
    assert edge["config"]["tensor"]["shape"] == [17, 3, 512, 512]
    assert [images[f"{w}x512"]["function_default"]["tensor"]["shape"][0]
            for w in (511, 512, 513, 1024)] == [1, 1, 5, 3]
    assert images["513x512"]["simulated"]["tiles"] == 3
    assert images["32x4096"]["config"]["resized_wh"] == [512, 2048]
    assert images["4096x32"]["config"]["resized_wh"] == [2048, 512]
    order = observed["order_control"]
    assert order["matching_rgb_indices"] == list(range(1, 7))
    assert len(set(order["tile_f32_sha256"])) == 7
    assert order["tags"] == ["<|global_image|>"] + [
        f"<row_{r}_col_{c}>" for r in range(1, 4) for c in (1, 2)
    ]
    shapes = observed["synthetic_projectors"]
    assert shapes["upstream"]["output"] == [1, 64, 960]
    assert shapes["override"] == shapes["smolocr"]
    assert shapes["smolocr"]["output"] == [1, 256, 2048]
    assert shapes["smolocr"]["first_group"] == [0, 1, 32, 33]


def test_collator_and_untruncated_labels(observed):
    cases = observed["hypothetical_sequences"]
    assert cases["blank"] == {"rejected": "empty_target", "positions": None}
    assert cases["reserved"] == {"rejected": "reserved_marker", "positions": None}
    assert cases["answer-3000"]["simulated"]["total"] == 4805
    assert cases["answer-3000"]["function_default"]["positions"]["target"] == 375
    assert cases["total_3000"]["positions"]["target"] == 1196
    assert cases["total_4804"]["positions"]["target"] == 3000
    assert cases["resize_to_max_256"]["positions"]["total"] == 6346
    assert cases["resize_to_max_64"]["positions"]["total"] == 3850
    for total in [3000, 4095, 4096, 4097, 4804]:
        case = cases[f"total_{total}"]
        stat = case["positions"]
        assert stat["total"] == total
        assert case["collator_kept"] == (total <= 4096)
        assert stat["excess"] == max(0, total - 4096)
        ids = [i for i, count in case["input_runs"] for _ in range(count)]
        assert len(ids) == total and ids.count(49152) == 7 * 256
        assert case["label_runs"] == [[-100, 1803], [330, total - 1804], [0, 1]]
        assert ids[1803:-1] == [330] * stat["target"]


@pytest.mark.skipif("SMOLOCR_PARITY_CACHE" not in os.environ, reason="needs reviewed local files")
def test_offline_replay(assert_diagnostic_replay):
    cache = os.environ["SMOLOCR_PARITY_CACHE"]
    result = subprocess.run(
        [sys.executable, "-m", "scripts.check_phase1b", cache],
        cwd=ROOT, stdout=subprocess.PIPE, check=True, timeout=180,
        env=dict(os.environ, PYTHONHASHSEED="42", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES=""),
    )
    assert_diagnostic_replay(result.stdout, REPORT)
