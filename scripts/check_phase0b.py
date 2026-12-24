"""CPU audit for the two original Phase 0B ZIP exports. No network or inference."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from smolocr.eval.converters import table_to_html
from smolocr.eval.crops import load_feasibility
from smolocr.eval.evaluator import evaluate
from smolocr.eval.phase0b import unwrap_v1

PIN = "2259a75653cf73296e7581aac14e358dea38dcb9"
QWEN = "qwen3_5_0_8b"
SMOL = "smoldocling_256m_crop"


ROOT = Path(__file__).resolve().parents[1]


def read_archive(path, run_id, count):
    prefix = run_id + "/"
    with ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        assert all(n.startswith(prefix) for n in names)
        assert (
            z.read(prefix + "SHA256SUMS")
            == (ROOT / "results/phase0b" / (run_id + ".sha256")).read_bytes()
        ), f"Manifest changed for {run_id}"
        files = {n.removeprefix(prefix): z.read(n) for n in names}
        assert len(files) == len(names)
    lines = files.pop("SHA256SUMS").decode().splitlines()
    expected = {name: sha for sha, name in (line.split(maxsplit=1) for line in lines)}
    assert len(lines) == len(expected) == count
    assert {k: hashlib.sha256(v).hexdigest() for k, v in files.items()} == expected
    return files


def comparison(meta, summary):
    t, h, f = (summary[k] for k in ("text_block", "table", "formula"))
    tm = meta["timing_and_memory"]
    return dict(
        model_key=meta["model_key"],
        model_id=meta["model_id"],
        model_revision=meta["model_revision"][:12],
        transformers_version=meta["transformers_version"],
        input_mode=meta["input_mode"],
        text_valid=t["valid"],
        text_failed=t["failed"],
        text_ned_lower_better=t["mean"]["normalized_edit_distance"],
        table_valid=h["valid"],
        table_failed=h["failed"],
        table_conversion_rate=h["conversion_rate"],
        table_teds_higher_better=h["mean"]["teds"],
        table_teds_s_higher_better=h["mean"]["teds_s"],
        formula_valid=f["valid"],
        formula_failed=f["failed"],
        formula_latex_ned_fallback=f["mean"]["latex_normalized_edit_distance"],
        elapsed_seconds=tm["elapsed_seconds"],
        peak_vram_alloc_gib=tm["peak_vram_allocated_gib"],
        estimated_cu=meta["estimated_cu_consumed"],
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all evidence checks are active")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu_zip", "gpu_zip", "annotations"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cpu = read_archive(args.cpu_zip, "phase0b_20261224T084134Z", 7)
    gpu = read_archive(args.gpu_zip, "phase0b_20261224T090641Z", 19)
    manifest, targets = load_feasibility(args.annotations, (ROOT / "results/phase0a-50.json"))
    crops = manifest["crops"]
    assert len(crops) == len(targets) == 50
    for source in [cpu, gpu]:
        for name in source:
            if name.startswith("environment"):
                env = json.loads(source[name])
                assert env["pinned_sha"] == PIN and env["omnidoc_revision"] == manifest["revision"]
                if source is gpu:
                    assert env["gpu_name"] == "NVIDIA L4"
    audit = json.loads(cpu["phase0b1_crop_audit.json"])
    for c, a in zip(crops, audit, strict=True):
        assert all(a[k] == c[k] for k in ("id", "type", "bbox", "page_size"))
        x, y, u, v = c["bbox"]
        assert a["crop_size"] == [u - x, v - y]
    pages = json.loads(cpu["phase0b1_image_checksums.json"])
    assert len(pages) == 48
    assert {p["image_path"]: p["sha256"] for p in pages} == {
        c["image_path"]: c["image_sha256"] for c in crops
    }
    rows = list(csv.DictReader(io.StringIO(gpu["summary_comparison.csv"].decode())))
    assert len(rows) == 4
    assert {r["model_key"] for r in rows} == {QWEN, SMOL, "paddleocr_vl", "paddleocr_vl_1_6"}
    out = {
        "inference_commit": PIN,
        "diagnostic_version": "unwrap_v1",
        "runs": {},
        "manifest_sha256": hashlib.sha256(
            (ROOT / "results/phase0a-50.json").read_bytes()
        ).hexdigest(),
        "original": {},
        "diagnostic": {},
        "pass_a_details": [],
    }
    tables = {}
    for row, recorded in zip(rows, json.loads(gpu["summary_comparison.json"]), strict=True):
        key = row["model_key"]
        meta = json.loads(gpu[key + "/run_meta.json"])
        raw = list(map(json.loads, gpu[key + "/raw_predictions.jsonl"].splitlines()))
        assert len(raw) == 50 and all(r["format"] == "auto" for r in raw)
        assert meta["decoding"] == dict(do_sample=False, max_new_tokens=2048, dtype="bfloat16")
        result = evaluate(manifest, targets, raw)
        assert result == json.loads(gpu[key + "/report.json"]), key
        assert result["manifest_sha256"] == meta["manifest_sha256"] == out["manifest_sha256"]
        assert result["summary"] == meta["summary"]
        computed = comparison(meta, result["summary"])
        assert computed == recorded
        assert {k: "" if v is None else str(v) for k, v in computed.items()} == row
        out["original"][key] = computed
        out["runs"][key] = {
            field: meta[field]
            for field in ("model_revision", "prompts", "decoding", "timing_and_memory")
        }
        if key not in (QWEN, SMOL):
            tables[key] = {r["id"]: r["scores"] for r in result["samples"] if r["type"] == "table"}
            continue
        adapted = []
        for pred, c in zip(raw, crops, strict=True):
            assert pred["id"] == c["id"]
            adapted.append(dict(pred, raw=unwrap_v1(key, c["type"], pred["raw"])))
        check = evaluate(manifest, targets, adapted)
        tables[key] = {
            r["id"]: r["scores"]
            for r in check["samples"]
            if r["type"] == "table" and r["scores"] is not None
        }
        out["diagnostic"][key] = {}
        for task in ["table"] if key == QWEN else ["table", "formula"]:
            out["diagnostic"][key][task] = check["summary"][task]
            for i, (a, b) in enumerate(zip(result["samples"], check["samples"], strict=True), 1):
                if b["type"] == task:
                    out["pass_a_details"].append(
                        dict(
                            model=key,
                            line=i,
                            id=b["id"],
                            task=task,
                            original_error=a["error"],
                            wrapper_removed=a["raw"] != b["raw"],
                            diagnostic_error=b["error"],
                            diagnostic_scores=b["scores"],
                        )
                    )
    common = sorted(set.intersection(*(set(d) for d in tables.values())))
    out["common_tables_diagnostic"] = {
        "count": len(common),
        "ids": common,
        "means": {
            k: {metric: fmean(d[i][metric] for i in common) for metric in ("teds", "teds_s")}
            for k, d in tables.items()
        },
    }
    # Page regions are never substituted into crop results.
    probes = list(map(json.loads, gpu["smoldocling_page_probe/full_page_probe.jsonl"].splitlines()))
    assert len(probes) == 5
    out["separate_page_probe"] = []
    for page in probes:
        (crop,) = [c for c in crops if c["image_path"] == page["image_path"]]
        tags = page["raw_doctags"]
        regions = re.findall(r"<otsl>.*?</otsl>", tags, re.S)
        info = dict(
            id=crop["id"],
            crop_type=crop["type"],
            tables=len(regions),
            formulas=tags.count("<formula>"),
        )
        if len(regions) == 1 and crop["type"] == "table":
            info["isolated_region_converts"] = bool(table_to_html(regions[0]))
            locs = re.findall(r"<loc_(\d+)>", regions[0])[:4]
            box = [int(t) * s / 500 for t, s in zip(locs, crop["page_size"] * 2, strict=True)]
            a, b, c, d = box
            e, f, g, h = crop["bbox"]
            overlap = max(0, min(c, g) - max(a, e)) * max(0, min(d, h) - max(b, f))
            info.update(
                box_assuming_500=box,
                manifest_box=crop["bbox"],
                iou_assuming_500=overlap / ((c - a) * (d - b) + (g - e) * (h - f) - overlap),
            )
        out["separate_page_probe"].append(info)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
