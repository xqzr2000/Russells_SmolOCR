import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from smolocr.eval.crops import (
    ANNOTATIONS_SHA256,
    FEASIBILITY,
    MANIFEST_SHA256,
    REVISION,
    build_crop_list,
    build_manifest,
    load_crop,
    load_feasibility,
)

FIXED = Path(__file__).parents[1] / "results/phase0a-50.json"


def page(name="page.png"):
    poly = [-1, 1.1, 8.2, 1, 8, 15, 0, 12]
    return {
        "page_info": {"image_path": name, "page_no": 0, "height": 10, "width": 20},
        "layout_dets": [
            {
                "category_type": "text_block",
                "anno_id": 0,
                "text": "private target",
                "attribute": {"text_language": "text_english"},
                "poly": poly,
            },
            {
                "category_type": "table",
                "anno_id": 1,
                "attribute": {"language": "table_en"},
                "html": "<table><tr><td>x</td></tr></table>",
                "poly": poly,
            },
            {
                "category_type": "equation_isolated",
                "anno_id": 2,
                "latex": "$x$",
                "attribute": {"equation_language": "equation_en"},
                "poly": poly,
            },
        ],
    }


def write(tmp_path, pages):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(pages))
    return path


def test_balanced_deterministic_and_order_independent(tmp_path):
    pages = [page(f"{i}.png") for i in range(20)]
    path = write(tmp_path, pages)
    m, refs = build_manifest(path, revision="fixture")
    assert Counter(c["type"] for c in m["crops"]) == FEASIBILITY
    assert m["annotations_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(refs) == 50 and "private target" not in json.dumps(m)
    assert build_manifest(path, revision="fixture") == (m, refs)
    for p in pages:
        p["layout_dets"].reverse()
    write(tmp_path, pages[::-1])
    reordered, _ = build_manifest(path, revision="fixture")
    assert reordered["crops"] == m["crops"]
    assert build_crop_list(path, 2, seed=1) != build_crop_list(path, 2, seed=0)
    assert len(build_crop_list(path, None)) == 60


def test_clipping_crop_and_source_integrity(tmp_path):
    path = write(tmp_path, [page()])
    source = tmp_path / "page.png"
    Image.new("L", (20, 10), 128).save(source)
    hashes = {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}
    manifest, _ = build_manifest(path, revision="fixture", image_hashes=hashes)
    crop = manifest["crops"][0]
    assert crop["bbox"] == [0, 1, 9, 10]
    image = load_crop(tmp_path, crop)
    assert image.mode == "RGB" and image.size == (9, 9)
    with pytest.raises(ValueError, match="dimension"):
        load_crop(tmp_path, dict(crop, page_size=[10, 20]))
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_crop(tmp_path, crop)


def test_exclusions(tmp_path):
    p = page()
    elem, table, formula = p["layout_dets"]
    p["layout_dets"] += [
        dict(elem, anno_id=3, ignore=True),
        dict(elem, anno_id=4, poly=[0.2, 3] * 4),
        dict(elem, anno_id=5, poly=[-1, 1, -2, 1, -2, 5, -1, 5]),
        dict(elem, anno_id=6, poly=[1, 2]),
        dict(table, anno_id=7, html="bad"),
        dict(formula, anno_id=8, latex=" "),
        dict(elem, anno_id=9, attribute={"text_language": "text_en_ch_mixed"}),
        dict(formula, anno_id=10, category_type="equation_inline"),
    ]
    path = write(tmp_path, [p, dict(page("excluded.png"), split="train")])
    m, refs = build_manifest(path, revision="fixture")
    assert len(refs) == 3
    assert +Counter(m["exclusions"]) == Counter(
        ignored=1,
        empty_box=2,
        invalid_polygon=1,
        invalid_html=1,
        missing_reference=1,
        non_english_or_unknown=1,
        other_category=1,
        other_split_page=1,
    )


def test_no_split_leakage_or_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="splits"):
        build_crop_list(write(tmp_path, [page(), dict(page(), split="train")]))
    p = page()
    p["layout_dets"][1]["split"] = "train"
    with pytest.raises(ValueError, match="Mixed"):
        build_crop_list(write(tmp_path, [p]))
    p = page()
    p["layout_dets"].append(p["layout_dets"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        build_crop_list(write(tmp_path, [p]))


def test_fixed_subset_and_release_guard(tmp_path):
    assert hashlib.sha256(FIXED.read_bytes()).hexdigest() == MANIFEST_SHA256
    m = json.loads(FIXED.read_bytes())
    assert (m["revision"], m["annotations_sha256"]) == (REVISION, ANNOTATIONS_SHA256)
    assert Counter(c["type"] for c in m["crops"]) == FEASIBILITY
    assert len({c["id"] for c in m["crops"]}) == 50
    assert len({c["image_path"] for c in m["crops"]}) == 48
    with pytest.raises(ValueError, match="annotation SHA"):
        load_feasibility(write(tmp_path, [page()]), FIXED)
    m["crops"][0]["image_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manifest SHA"):
        load_feasibility(FIXED, write(tmp_path, m))
